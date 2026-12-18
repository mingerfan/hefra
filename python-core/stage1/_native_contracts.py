"""Inert, versioned custom-call contracts for the native Stage 1 pipeline.

The data and fingerprints match the reference contracts. No reference IR (or
provider implementation) is imported; infer replays rules on actual MLIR types.
"""
from dataclasses import asdict, dataclass, replace
import json
from types import MappingProxyType

from ..cache import canonical_json
from ..dsl.native import logical_data, logical_id
from .nonlinear import digest


@dataclass(frozen=True)
class EVKRequirement:
    input_index: int
    kind: str
    step: int | None = None

    def __post_init__(self):
        if (type(self.input_index) is not int or self.input_index < 0 or self.kind not in ('relin', 'rot', 'conj')
                or not (type(self.step) is int and -(1 << 31) <= self.step < 1 << 31
                        if self.kind == 'rot' else self.step is None)):
            raise ValueError('invalid EVK requirement')


@dataclass(frozen=True)
class InputRule:
    """Strict catalogue level and scale for a port, or equality to another port."""
    same_as: int | None = None
    level: int | None = None
    scale_bits: str | None = None

    @classmethod
    def exact(cls, level, scale):
        from ._native_data import scale_bits
        return cls(level=level, scale_bits=scale_bits(scale))

    def __post_init__(self):
        from ._native_data import scale_from_bits
        if self.same_as is not None:
            if type(self.same_as) is not int or self.same_as < 0 or self.level is not None or self.scale_bits is not None:
                raise ValueError('invalid input reference')
        else:
            if type(self.level) is not int or self.level < 0:
                raise ValueError('invalid exact input level')
            scale_from_bits(self.scale_bits)


@dataclass(frozen=True)
class OutputRule:
    input_index: int = 0
    levels: int = 0
    level_rule: str = 'preserve'
    ncomp: int = 2
    scale_bits: str | None = None

    @classmethod
    def exact(cls, level, scale, *, ncomp=2, input_index=0):
        """A fixed catalogue level and exact binary64 scale (no implied arithmetic)."""
        from ._native_data import scale_bits
        return cls(input_index, level, 'exact', ncomp, scale_bits(scale))

    def __post_init__(self):
        if (type(self.input_index) is not int or self.input_index < 0 or type(self.levels) is not int
                or self.levels < 0 or self.level_rule not in ('preserve', 'rescale', 'project', 'exact')
                or (self.level_rule == 'exact') != (self.scale_bits is not None)
                or self.level_rule != 'exact' and (self.level_rule == 'preserve') != (self.levels == 0)
                or type(self.ncomp) is not int or self.ncomp not in (1, 2, 3)):
            raise ValueError('invalid custom call output rule')
        if self.scale_bits is not None:
            from ._native_data import scale_from_bits
            scale_from_bits(self.scale_bits)


@dataclass(frozen=True)
class NumericalTransfer:
    doublings: int
    evidence: str = 'canonical componentwise integer self-add'

    def __post_init__(self):
        if (type(self.doublings) is not int or not 0 <= self.doublings <= 1023
                or self.evidence != 'canonical componentwise integer self-add'):
            raise ValueError('invalid numerical transfer')


def _basis_attr(ids):
    from ..mlir import ir
    return ir.Attribute.parse(f'#rns.basis<ids = {list(ids)}>')


@dataclass(frozen=True)
class CustomContract:
    semantic_id: str
    inputs: tuple[str, ...] = ('ct2',)
    outputs: tuple[OutputRule, ...] = (OutputRule(),)
    required_evks: tuple[EVKRequirement, ...] = ()
    numerical_transfer: NumericalTransfer | None = None
    input_rules: tuple[InputRule | None, ...] = ()
    params_json: str | None = None

    def specialize(self, **params):
        """Bind ordered logical parameters (e.g. steps) to this static signature."""
        return replace(self, params_json=canonical_json(params).decode())

    def check_params(self, params):
        if self.params_json is not None and canonical_json(params).decode() != self.params_json:
            raise ValueError(f'{self.semantic_id}: static parameters do not match specialized contract')

    def __post_init__(self):
        if (not logical_id(self.semantic_id) or type(self.inputs) is not tuple or not self.inputs
                or any(i not in ('ct2', 'ct3', 'pt') for i in self.inputs) or type(self.outputs) is not tuple
                or not self.outputs or any(type(r) is not OutputRule or r.input_index >= len(self.inputs)
                                          or (r.ncomp != 1 and self.inputs[r.input_index] == 'pt') for r in self.outputs)
                or type(self.required_evks) is not tuple
                or any(type(e) is not EVKRequirement or e.input_index >= len(self.inputs)
                       or self.inputs[e.input_index] == 'pt' for e in self.required_evks)
                or len(set(self.required_evks)) != len(self.required_evks)):
            raise ValueError('invalid #fhe.custom_contract')
        if type(self.input_rules) is not tuple or (self.input_rules and len(self.input_rules) != len(self.inputs)):
            raise ValueError('input rules must match the port list')
        for i, rule in enumerate(self.input_rules):
            if rule is not None and (type(rule) is not InputRule or rule.same_as is not None
                                     and (rule.same_as == i or rule.same_as >= len(self.inputs))):
                raise ValueError('invalid input rule')
        if self.params_json is not None:
            params = json.loads(self.params_json)
            if type(params) is not dict or not logical_data(params):
                raise ValueError('expected logical static parameters')
            self.check_params(params)
        if self.numerical_transfer is not None and (type(self.numerical_transfer) is not NumericalTransfer
                or self.inputs not in (('ct2',), ('ct3',)) or self.required_evks
                or self.outputs != (OutputRule(ncomp=int(self.inputs[0][-1])),)):
            raise ValueError('numerical transfer does not match custom contract')

    def manifest(self):
        record = asdict(self)
        if not self.input_rules:
            del record['input_rules']
        if self.params_json is None:
            del record['params_json']
        # Keep the canonical byte representation (and all historic digests)
        # of relative rules unchanged, including inside old Route A templates.
        for rule in record['outputs']:
            if rule['scale_bits'] is None:
                del rule['scale_bits']
        return record

    @classmethod
    def from_manifest(cls, data):
        if type(data) is not dict or set(data) - {'input_rules', 'params_json'} != {
                'semantic_id', 'inputs', 'outputs', 'required_evks', 'numerical_transfer'}:
            raise ValueError('invalid #fhe.custom_contract manifest')
        t = data['numerical_transfer']
        return cls(data['semantic_id'], tuple(data['inputs']), tuple(OutputRule(**r) for r in data['outputs']),
                   tuple(EVKRequirement(**e) for e in data['required_evks']), None if t is None else NumericalTransfer(**t),
                   tuple(None if r is None else InputRule(**r) for r in data.get('input_rules', ())), data.get('params_json'))

    @property
    def sha256(self):
        return digest(self.manifest())

    def _input_ports(self, operands):
        """Check structure even when a deferred FHE encode has no level or scale yet."""
        from ._native_data import require
        from ._native_mlir import info

        ports = [info(ty) or {} for ty in operands]
        require(len(ports) == len(self.inputs), 'custom contract input arity mismatch')
        rns = ports[0].get('kind') in ('rns.ct', 'rns.pt')
        prefix = 'rns.' if rns else 'fhe.'
        for p, kind in zip(ports, self.inputs, strict=True):
            require(p.get('kind') == prefix + kind[:2] and (kind == 'pt' or p['ncomp'] == int(kind[-1])),
                    f'{self.semantic_id}: custom contract input kinds mismatch')
        require(len({p['ctx'] for p in ports}) == 1 and len({p['keyset'] for p in ports if 'keyset' in p}) <= 1,
                'all ports must share a context and all ciphertexts a keyset')
        return ports, rns

    def infer(self, operands, context, *, planning=False):
        """Only trial planning can retry input level/scale mismatches; frozen FHE and RNS replay is strict."""
        from ..mlir import ir
        from ._native_data import feasible, require, positive, scale_bits, scale_from_bits
        from ._native_mlir import ct_type, pt_type

        operands = tuple(operands)
        ports, rns = self._input_ports(operands)
        ls = context.basis_at_level
        levels = []
        for p in ports:
            positive(p['scale'])
            if rns:
                basis = tuple(p['basis'])
                require(p['domain'] == 'ntt' and basis in ls, 'custom call requires NTT operands on catalogue bases')
                levels.append(ls.index(basis))
            else:
                require(type(p['level']) is int and 0 <= p['level'] < len(ls), 'custom call needs a planned FHE level')
                levels.append(p['level'])
        check_rule = feasible if planning else require
        for i, rule in enumerate(self.input_rules):
            if rule is None:
                continue
            j = rule.same_as
            expected = (levels[j], scale_bits(ports[j]['scale'])) if j is not None else (rule.level, rule.scale_bits)
            check_rule((levels[i], scale_bits(ports[i]['scale'])) == expected,
                       f'{self.semantic_id}: input {i} level or scale mismatch')
        feasible(not self.required_evks or context.ordered_P, 'key switching requires a nonempty auxiliary basis P')
        results = []
        with operands[0].context:
            for rule in self.outputs:
                p, src = ports[rule.input_index], levels[rule.input_index]
                dst, scale = src - rule.levels, p['scale']
                if rule.level_rule == 'exact':
                    dst, scale = rule.levels, scale_from_bits(rule.scale_bits)
                feasible(0 <= dst < len(ls), 'custom contract exhausts the level chain')
                if rule.level_rule == 'project':
                    require(set(ls[dst]) < set(ls[src]), 'custom contract projection needs a strict subset')
                elif rule.level_rule == 'rescale':
                    for l in range(src, dst, -1):
                        scale = positive(scale / context.divisor(l))
                if rule.ncomp == 1:
                    if rns:
                        ctx = ir.FlatSymbolRefAttr.get(p['ctx'])
                        ty = ir.Type.parse(f'!rns.pt<ctx={ctx}, basis={_basis_attr(ls[dst])}, '
                                           f'domain=ntt, scale={ir.FloatAttr.get_f64(scale)}>')
                    else:
                        ty = pt_type(ctx=p['ctx'], level=dst, scale=scale)
                elif rns:
                    ctx, ks = (ir.FlatSymbolRefAttr.get(p[k]) for k in ('ctx', 'keyset'))
                    ty = ir.Type.parse(f'!rns.ct<ctx={ctx}, keyset={ks}, ncomp={rule.ncomp}, basis={_basis_attr(ls[dst])}, '
                                       f'domain=ntt, scale={ir.FloatAttr.get_f64(scale)}>')
                else:
                    ty = ct_type(ctx=p['ctx'], keyset=p['keyset'], ncomp=rule.ncomp, level=dst, scale=scale)
                results.append(ty)
        return tuple(results)


@dataclass(frozen=True)
class SelfAddTemplate:
    doublings: int

    def __post_init__(self):
        NumericalTransfer(self.doublings)

    @property
    def sha256(self):
        return digest({'template': 'rns-self-add-v1', 'doublings': self.doublings})


@dataclass(frozen=True)
class TemplateType:
    """A frozen input/output/EVK port, or its polynomial type in a chosen domain."""
    port: str
    index: int
    domain: str | None = None

    def __post_init__(self):
        if (self.port not in ('input', 'output', 'evk') or type(self.index) is not int or self.index < 0
                or self.domain not in (None, 'coeff', 'ntt')):
            raise ValueError('invalid custom template type reference')

    def resolve(self, operands, results, evks):
        from ..mlir import ir
        from ._native_mlir import info

        ports = {'input': operands, 'output': results, 'evk': evks}[self.port]
        if self.index >= len(ports):
            raise ValueError('custom template type refers to a missing port')
        t = ports[self.index]
        if self.domain is None:
            return t
        d = info(t)
        with t.context:
            return ir.Type.parse(f"!rns.poly<ctx={ir.FlatSymbolRefAttr.get(d['ctx'])}, basis={_basis_attr(d['basis'])}, "
                                 f'domain={self.domain}>')


_TEMPLATE_OPS = frozenset({'poly_add', 'poly_sub', 'poly_neg', 'poly_mul', 'poly_madd', 'ntt', 'intt', 'drop_limbs',
                           'rescale_basis', 'rescale_last', 'mod_up', 'key_switch_inner', 'mod_down', 'automorphism',
                           'ct_pack', 'ct_unpack', 'pt_unpack'})


@dataclass(frozen=True)
class TemplateStep:
    op: str
    operands: tuple[int, ...]
    results: tuple[TemplateType, ...]
    attrs: tuple[tuple[str, object], ...] = ()

    def __post_init__(self):
        if (self.op not in _TEMPLATE_OPS or type(self.operands) is not tuple or type(self.results) is not tuple
                or not self.results or not all(type(x) is TemplateType for x in self.results)
                or type(self.attrs) is not tuple or any(type(pair) is not tuple or len(pair) != 2 for pair in self.attrs)):
            raise ValueError('invalid standard RNS template step')
        keys = set()
        for k, v in self.attrs:
            if (not logical_id(k) or k in keys or not logical_data(v)
                    or not (type(v) in (int, float, bool, str) or type(v) is tuple and all(type(x) is int for x in v))):
                raise ValueError('template attributes must be immutable and inert')
            keys.add(k)


@dataclass(frozen=True)
class RnsTemplate:
    """Isolated SSA, indexed from logical inputs followed by required EVKs."""
    steps: tuple[TemplateStep, ...]
    returns: tuple[int, ...]

    def __post_init__(self):
        if type(self.steps) is not tuple or not all(type(x) is TemplateStep for x in self.steps) or type(self.returns) is not tuple:
            raise ValueError('invalid standard RNS template')

    def check_indices(self, arity, outputs):
        for step in self.steps:
            if any(type(i) is not int or not 0 <= i < arity for i in step.operands):
                raise ValueError('RNS template must be isolated static SSA')
            arity += len(step.results)
        if len(self.returns) != outputs or any(type(i) is not int or not 0 <= i < arity for i in self.returns):
            raise ValueError('invalid RNS template return indices')

    @property
    def sha256(self):
        return digest({'template': 'rns-template-v1', 'contents': asdict(self)})


@dataclass(frozen=True)
class CustomCall:
    contract: CustomContract
    route: str = 'A'
    template: SelfAddTemplate | RnsTemplate | None = None

    def __post_init__(self):
        if type(self.contract) is not CustomContract or self.route not in ('A', 'B'):
            raise ValueError('invalid custom call registration')
        c = self.contract
        if self.route == 'A':
            if type(self.template) is RnsTemplate:
                if c.numerical_transfer is not None:
                    raise ValueError('only the audited SelfAddTemplate can certify this numerical transfer')
                self.template.check_indices(len(c.inputs) + len(c.required_evks), len(c.outputs))
            elif (type(self.template) is not SelfAddTemplate or c.inputs not in (('ct2',), ('ct3',))
                    or c.outputs != (OutputRule(ncomp=int(c.inputs[0][-1])),) or c.required_evks
                    or (c.numerical_transfer and c.numerical_transfer.doublings != self.template.doublings)):
                raise ValueError('Route A template does not implement the declared contract')
        elif self.template is not None:
            raise ValueError('Route B registration identifies only a logical import, not its provider')

    def fingerprint(self, allow_research):
        c = self.contract
        result = dict(semantic_id=c.semantic_id, route=self.route, contract_sha256=c.sha256,
                      numerical_transfer_sha256=None if c.numerical_transfer is None else digest(asdict(c.numerical_transfer)),
                      authorization_policy={'allow_research': allow_research})
        if self.route == 'A':
            result['rns_template_sha256'] = self.template.sha256
        else:
            result['logical_import'] = c.semantic_id
        return result


class CustomRegistry:
    def __init__(self, calls=()):
        entries = {}
        for call in calls:
            if type(call) is not CustomCall:
                raise ValueError('expected an immutable custom call registration')
            key = call.contract.semantic_id
            if key in entries and entries[key] != call:
                raise ValueError(f'conflicting custom contract: {key}')
            entries[key] = call
        self._entries = MappingProxyType(entries)

    def resolve(self, name):
        if not logical_id(name) or name not in self._entries:
            raise ValueError(f'unregistered custom contract: {name!r}')
        return self._entries[name]


DEFAULT_CUSTOM_CALLS = CustomRegistry()
