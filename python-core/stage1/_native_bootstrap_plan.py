"""Freeze one native decomposition per site; never re-run an extension at a gate."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
import json
from operator import eq
import os
import struct
from types import MappingProxyType

from .._native.inspect_cache import active_scope
from ..cache import canonical_json
from ..mlir import ir
from . import _cpp_stage1 as cpp
from ._native_bootstrap import BootstrapSite, _body
from ._native_bootstrap_strategy import BootstrapContract, BootstrapProposal
from ._native_contracts import DEFAULT_CUSTOM_CALLS
from ._native_data import CryptoContext, Profile, feasible, require, scale_bits
from ._native_keyswitch_plan import primitive
from ._native_mlir import crypto_attr, info, unpack
from ._native_s2c_first import S2CFirst
from ._native_sse import SparseLift
from .nonlinear import DEFAULT_RECIPES, digest

PLAN_BINDING = 'hefra.bootstrap_plan_sha256'


def _state(t):
    return t['level'], scale_bits(t['scale']), t['ncomp']


def input_origins(block, *, module=None):
    """Bind a private refresh to its actual incoming DAG, not only a port type."""
    if module is None:
        return _input_origins_python(block)

    def native():
        report = cpp.run('analyze', module, b'HFT1origins')
        if report is not None:
            return [(k, args) for k, args in json.loads(report)]

    return cpp.dispatch(cpp.backend(), native, lambda: _input_origins_python(block), eq, 'bootstrap origin')


def _input_origins_python(block):
    values = {v: digest(['input', i, str(v.type)]) for i, v in enumerate(block.arguments)}
    calls = []
    for view in block.operations:
        op = view.operation
        inputs = [values[v] for v in op.operands]
        if op.name == 'func.call':
            calls.append((unpack(op.attributes['callee']), inputs))
        attrs = sorted((k, str(v)) for k, v in op.attributes.items())
        for i, result in enumerate(op.results):
            values[result] = digest([op.name, attrs, inputs, i, str(result.type)])
    return calls


def _inspect(module, ctx, split=False):
    def native():
        report = cpp.run('analyze', module, b'HFT1split' if split else b'HFT1single')
        if report is not None:
            ideal, schedule, keys, boundary = json.loads(report)
            return (tuple(map(tuple, ideal)) if split else tuple(ideal), tuple(map(tuple, schedule)),
                    tuple(map(tuple, keys)), boundary)

    return cpp.dispatch(cpp.backend(), native, lambda: _inspect_python(module, ctx, split), eq, 'bootstrap inspection')


def _inspect_python(module, ctx, split=False):
    """Separate ideal semantics from the exact (rounding-sensitive) schedule.

    Label each value by (expression, pending cyclic shift). Sharing and
    rotation composition preserve the first proof, but not the second hash.
    """
    b = module.body.operations[0].regions[0].blocks[0]
    labels = {v: (digest(['arg', i, str(v.type)]), 0) for i, v in enumerate(b.arguments)}
    schedule, keys = [], []
    *ops, ret = [v.operation for v in b.operations]
    require(ret.name == 'func.return' and not ret.attributes and len(ret.operands) == (2 if split else 1),
            'invalid bootstrap terminator')
    allowed = {'add', 'sub', 'square', 'mul', 'mul_plain', 'add_plain', 'rescale_next', 'mod_drop',
               'relin', 'rotate', 'conjugate'}
    for op in ops:
        k = op.name.removeprefix('fhe.')
        fields = {'rotate': {'step'}, 'mod_drop': {'target_level'}}.get(k, set())
        require(op.name.startswith('fhe.') and k in allowed and set(op.attributes) == fields and
                not op.regions and len(op.results) == 1 and list(op.result.uses),
                'unexpected or dead bootstrap operation')
        t = info(op.result.type)
        schedule.append(_state(t))
        args = [labels[v] for v in op.operands]
        if k == 'rotate':
            step = unpack(op.attributes['step']) % (ctx.N//2)
            expression, shift = args[0]
            labels[op.result] = expression, (shift+step) % (ctx.N//2)
        else:
            labels[op.result] = digest([k, args, str(op.result.type)]), 0
        if key := primitive(op, ctx):
            keys.append((*key, t['level']))
    require(ops and all(list(v.uses) for v in b.arguments) and ret.operands[-1] == ops[-1].result,
            'incomplete bootstrap decomposition')
    boundary = 0
    ideal = labels[ret.operands[-1]]
    if split:
        low, final = ret.operands
        args = [v for v in b.arguments if info(v.type)['kind'] == 'fhe.ct']
        require(len(args) == 2 and isinstance(low, ir.OpResult), 'invalid pre-raise signature')
        boundary = ops.index(low.owner.operation)+1
        # Neither half may read the other CT argument or bypass the lift.
        for segment, source in ((ops[:boundary], args[0]), (ops[boundary:], args[1])):
            values = {source}
            for op in segment:
                require(all(v in values or info(v.type)['kind'] == 'fhe.pt' for v in op.operands),
                        'bootstrap crossed the lift boundary')
                values.add(op.result)
        require(0 < boundary < len(ops), 'missing bootstrap half')
        ideal = (labels[low], labels[final])
    return ideal, tuple(schedule), tuple(keys), boundary


def _constants(literals):
    # One exact immutable template per compilation, never a digest keyed by
    # object address, symbol, shape or float equality (+0 and -0 differ).
    scope = active_scope()
    mode = cpp.backend()
    if (scope is None or mode == 'python' or type(literals) not in (tuple, list) or
            not all(type(z) in (bytes, float, complex) for z in literals)):
        return _constants_python(literals)
    key = tuple((0, z) if type(z) is bytes else (1, struct.pack('<dd', z.real, z.imag)) for z in literals)
    cached = scope.pt_refs.get(_constants)
    if cached is not None and cached[0] == key:
        if mode == 'shadow':
            require(cached[1] == _constants_python(literals), 'bootstrap constants shadow mismatch')
        return cached[1]
    result = _constants_python(literals)
    scope.pt_refs[_constants] = key, result
    return result


def _constants_python(literals):
    h = sha256()
    for row in literals:
        if isinstance(row, bytes):  # immutable little-endian complex128 diagonal
            h.update(struct.pack('<Q', len(row)//16))
            h.update(row)
            continue
        if isinstance(row, (float, complex)):
            row = (row,)
        h.update(struct.pack('<Q', len(row)))
        for v in row:
            h.update(struct.pack('<dd', v.real, v.imag))
    return h.hexdigest()


def _snapshot(module):
    data = BytesIO()
    module.operation.write_bytecode(data)
    return data.getvalue()


def _s2c_template(contract, ctx, internal, port, target):
    """Reuse only L0 construction. Never hand a strategy another site's IR."""
    scope = active_scope()
    profile = contract.profile
    args = ctx, internal, port, target, contract.lift
    if (scope is None or os.environ.get('HEFRA_E1_REUSE') == '0' or cpp.backend() != 'native' or
            type(contract) is not BootstrapContract or type(contract.proposal) is not BootstrapProposal or
            type(profile) is not S2CFirst or type(contract.lift) is not SparseLift or
            type(ctx) is not CryptoContext or type(internal) is not Profile or type(target) is not int or
            (scope.ctx is not None and scope.ctx is not ir.Context.current) or ir.Location.current != ir.Location.unknown()):
        return profile.build(*args)

    # Bind the entire ordered catalogue, port (including scale bits), internal
    # policy, proposal/build identity, lift and L0 recipe. No caller SSA, site
    # symbol, strategy output, region binding or switch scope belongs here.
    key = canonical_json(['s2c-first/pre-rewrite@1', ctx.to_dict(), port, target, internal.manifest(),
                          asdict(contract), profile.fingerprint()])
    cached = scope.pt_refs.get(_s2c_template)
    if cached is not None and cached[0] == key:
        from ._native_analysis import _hard_gate
        profile.check(ctx, port, target, contract.lift)
        module = ir.Module.parse(cached[1])
        _hard_gate(module, ctx, internal, DEFAULT_CUSTOM_CALLS, False, DEFAULT_RECIPES)
        return module, cached[2]

    module, literals = profile.build(*args)
    literals = tuple(literals)
    # One entry, even during automatic-target search. Snapshot before rewrite
    # and keep only immutable payloads shared with the plans themselves.
    if all(type(z) in (bytes, float, complex) for z in literals):
        scope.pt_refs[_s2c_template] = key, _snapshot(module), literals
    return module, literals


@dataclass(frozen=True)
class BootstrapPlan:
    symbol: str
    contract: BootstrapContract
    context_id: str
    keyset: str
    input_scale_bits: str
    target: int
    body: bytes
    literals: tuple
    constants_sha256: str
    ideal: tuple
    schedule: tuple
    keys: tuple
    pre_steps: int
    regions: tuple = ()

    @classmethod
    def freeze(cls, symbol, contract, ctx, numeric, x, target):
        port = info(x.type)
        internal = contract.internal_profile(numeric)
        if contract.pre_transform:
            module, literals = _s2c_template(contract, ctx, internal, port, target)
        else:
            module, literals = _body(BootstrapSite(contract.profile, target), ctx, internal, port, contract.lift)
        signature = dict(module.body.operations[0].attributes.items())
        ideal = _inspect(module, ctx, contract.pre_transform)[0]
        contract.rewrite(module)
        require(set(module.operation.attributes) == {'fhe.crypto_context'} and
                module.operation.attributes['fhe.crypto_context'] == crypto_attr(ctx) and
                len(module.body.operations) == 1 and module.body.operations[0].operation.name == 'func.func' and
                dict(module.body.operations[0].attributes.items()) == signature and
                len(module.body.operations[0].regions[0].blocks) == 1, 'bootstrap strategy changed signature or context')
        actual, schedule, keys, pre_steps = _inspect(module, ctx, contract.pre_transform)
        require(actual == ideal, 'bootstrap strategy changed the ideal template expression')
        return cls(symbol, contract, ctx.context_id, port['keyset'], scale_bits(port['scale']), target,
                   _snapshot(module), tuple(literals), _constants(literals), ideal, schedule, keys, pre_steps)

    def materialize(self, port, ctx, numeric):
        from ._native_analysis import _hard_gate
        self.contract.profile.check(ctx, port, self.target, self.contract.lift)
        require(ctx.context_id == self.context_id and port['keyset'] == self.keyset and
                scale_bits(port['scale']) == self.input_scale_bits, 'bootstrap plan input mismatch')
        module = ir.Module.parse(self.body)
        _hard_gate(module, ctx, self.contract.internal_profile(numeric), DEFAULT_CUSTOM_CALLS, False, DEFAULT_RECIPES,
                   validate_only=True)
        frozen = self.ideal, self.schedule, self.keys, self.pre_steps
        require(_inspect(module, ctx, self.contract.pre_transform) == frozen and
                _constants(self.literals) == self.constants_sha256, 'bootstrap frozen decomposition mismatch')
        for region in self.regions:
            region.replay(ctx, module.body.operations[0].regions[0].blocks[0])
        return module, self.literals

    def manifest(self):
        p = self.contract.proposal
        prefix = dict(pre_steps=self.pre_steps) if self.pre_steps else {}
        if self.contract.real_projection:
            prefix['real_projection'] = True
        schedule, keys = self.schedule, self.keys
        if self.regions:
            prefix['region_calls'] = [dict(site_scope=self.symbol, region_id=r.spec.region_id, definition_id=r.symbol)
                                      for r in self.regions]
            # Work backwards at transient FHE coordinates. One state per
            # call; the ordinary rescale following each cut stays intact.
            for r in reversed(self.regions):
                start, level = r.start, r.spec.level
                schedule = schedule[:start] + schedule[start+r.spec.extent-1:]
                i = next(i for i, k in enumerate(keys) if k[2] == level)
                rotations = tuple(('rot', g, level) for _, g in r.spec.anchors)
                keys = keys[:i] + rotations + keys[i+len(rotations):]
        return dict(**prefix, site_id=self.symbol, proposal=asdict(p), strategy_sha256=self.contract.fingerprint(),
                    context_id=self.context_id, keyset=self.keyset,
                    input_scale_bits=self.input_scale_bits, target_level=self.target, schedule=schedule,
                    key_requirements=keys, constants_sha256=self.constants_sha256,
                    decomposition_sha256=sha256(self.body).hexdigest())


@dataclass(frozen=True)
class BootstrapBindings:
    plans: tuple[BootstrapPlan, ...]
    input_digest: str | None = None

    def __post_init__(self):
        by_symbol = {p.symbol: p for p in self.plans}
        require(len(by_symbol) == len(self.plans), 'duplicate bootstrap symbol')
        # Derived, not a dataclass field: replace rebuilds it; asdict omits it.
        object.__setattr__(self, '_by_symbol', MappingProxyType(by_symbol))

    def definitions(self):
        unique = {}
        for plan in self.plans:
            for r in plan.regions:
                prior = unique.setdefault(r.symbol, r)
                require(prior.record == r.record and prior.implementation == r.implementation,
                        'conflicting C2S definition')
        return tuple(unique.values())

    def region_manifest(self):
        definitions = [r.record for r in self.definitions()]
        if definitions:
            return dict(version=1, definitions=definitions)

    def origins(self, block, *, module=None):
        return digest([(k, args) for k, args in input_origins(block, module=module) if k in self._by_symbol])

    def resolve(self, symbol):
        plan = self._by_symbol.get(symbol)
        require(plan is not None, 'unverified bootstrap declaration: no frozen site')
        return BootstrapSite(plan.contract.profile, plan.target, plan)


class BootstrapTrial:
    """Mutable only while solving one isolated (context, strategy, targets) tuple."""
    def __init__(self, contract, choices):
        self.contract = contract
        self.choices = choices
        self.automatic = []
        self.plans = []

    def emit(self, builder, x, requested, *, real_projection=False):
        c = self.contract
        feasible(c.real_projection is real_projection, 'bootstrap real_projection and strategy disagree')
        level = c.proposal.input_level
        feasible(info(x.type)['level'] == level, f'bootstrap requires a two-component level {level} ciphertext')
        if level and not c.pre_transform:
            feasible(builder.subset(level, 0), 'bootstrap pre-raise projection is not a subset')
            x = builder.emit('mod_drop', [x], target_level=0)
        if requested is None:
            # A mismatch in the input scale or prime family cannot be fixed
            # by changing this site's output projection.
            c.profile.check(builder.ctx, info(x.type), c.max_target, c.lift)
            i = len(self.automatic)
            requested = self.choices[i] if i < len(self.choices) else c.max_target
            self.automatic.append(requested)
        symbol = builder.private_symbol()
        plan = BootstrapPlan.freeze(symbol, c, builder.ctx, builder.p, x, requested)
        self.plans.append(plan)
        return BootstrapSite(c.profile, requested, plan).emit(builder.fn, symbol, x, builder.ctx, builder.p)

    def next_choices(self):
        # Depth-first, largest first; only sites reached before failure can
        # affect it. Do not enumerate cross-products of per-site strategies.
        for i in reversed(range(len(self.automatic))):
            if self.automatic[i] > 1:
                return (*self.automatic[:i], self.automatic[i]-1)
        return None
