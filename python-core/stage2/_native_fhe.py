"""Select on frozen FHE SSA *before* erasing its semantics.

After Gate 1A, freeze each selected site as a temporary Route B call with
its own checked signature. This lets both Gate 1B and the native PortConverter
run unmodified; compiler-only contracts never appear on disk.
"""
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from types import SimpleNamespace

from ..mlir import inspect_type, ir
from ..stage1._native_artifact import _scan
from ..stage1._native_contracts import CustomCall, CustomContract, CustomRegistry, OutputRule
from ..stage1._native_mlir import attr, unpack
from ..stage1.native import convert_fhe_to_rns
from ._native_external import KernelCall, NATIVE, select_site
from ._native_math import require
from ._native_mlir import _block, _host
from ._sync_host import LinkedHostEntry


@dataclass(frozen=True)
class _Builtin:
    name: str

    @property
    def key(self):
        # Bump the version if the checked meaning or static attributes change.
        return self.name, sha256(('hefra:planned-ckks:v1:' + self.name).encode()).hexdigest()


_OPS = ('add', 'sub', 'neg', 'square', 'mul', 'mul_plain', 'add_plain', 'sub_plain',
        'mod_drop', 'rescale_next', 'relin', 'rotate', 'conjugate')
_BUILTINS = {'fhe.' + op: _Builtin('fhe.' + op) for op in _OPS}
ckks = SimpleNamespace(**{op: _BUILTINS['fhe.' + op] for op in _OPS})


def _port(value, ctx):
    fields = inspect_type(value.type)
    level = fields.pop('level')
    return fields | dict(basis=list(ctx.basis_at_level[level]), domain='ntt',
                         kind=fields['kind'].replace('fhe.', 'rns.'))


def lower_planned(artifact, target, selectors, allow_research):
    """Run selectors outside pattern rewriting, exactly once per matched site."""
    if selectors is not None and not isinstance(selectors, Mapping):
        raise TypeError('kernel_bindings must map (semantic_id, contract_sha256) to selectors')
    selectors = {} if selectors is None else selectors
    if artifact.manifest['version'] == 1:
        require(not any(op.key in selectors for op in _BUILTINS.values()),
                'FHE bindings need a planned artifact; compile_stage1(..., preserve_fhe=True)')
        return None
    module, ctx = artifact.module, artifact.context
    host = module.body.operations[0].operation
    manifest = artifact.manifest
    contracts = {r['callee']: artifact.custom_calls.resolve(r['callee']).contract for r in manifest['imports']}
    slots = []
    for view in list(_block(host).operations):
        op = view.operation
        builtin = _BUILTINS.get(op.name)
        if op.name == 'fhe.custom_call':
            symbol = ir.FlatSymbolRefAttr(op.attributes['callee']).value
            key = symbol, contracts[symbol].sha256
            params = unpack(op.attributes['params']) if 'params' in op.attributes else {}
        elif builtin is not None and builtin.key in selectors:
            key = builtin.key
            params = {k: unpack(v) for k, v in op.attributes.items()}
        else:
            continue
        call = KernelCall(*key, params, ctx.N, ctx.context_id, tuple(_port(v, ctx) for v in op.operands),
                          tuple(_port(v, ctx) for v in op.results))
        impl = select_site(call, target, selectors, native=builtin is not None)
        if impl is NATIVE:
            continue
        require(allow_research is True, f'{op.name}: external kernels require research opt-in')
        if builtin is None:
            slots.append((symbol, call, impl))
            continue
        symbol = f'__hefra_external_site_{len(slots)}'
        while symbol in contracts:
            symbol += '_'
        slots.append((symbol, call, impl))
        inputs = tuple('ct' + str(t['ncomp']) if t['kind'] == 'rns.ct' else 'pt' for t in call.inputs)
        outputs = tuple(OutputRule.exact(t['level'], t['scale'], ncomp=t['ncomp'])
                        for t in map(inspect_type, (v.type for v in op.results)))
        contract = contracts[symbol] = CustomContract(symbol, inputs=inputs, outputs=outputs)
        module.operation.attributes['hefra.research_opaque'] = attr(True)
        new = ir.Operation.create('fhe.custom_call', operands=list(op.operands), results=[v.type for v in op.results],
                                  attributes={'callee': ir.FlatSymbolRefAttr.get(symbol),
                                              'contract_sha256': attr(contract.sha256)},
                                  loc=op.location, ip=ir.InsertionPoint(op))
        for old, value in zip(op.results, new.results, strict=True):
            old.replace_all_uses_with(value)
        op.erase()
    registry = CustomRegistry(CustomCall(c, 'B') for c in contracts.values())
    convert_fhe_to_rns(module, ctx, custom_calls=registry, allow_research=allow_research)
    face = manifest['interface']
    # Replay the same source/digit/direction and catalogue checks as a v1
    # disk reload. This in-memory pass is not a provider approval.
    _scan(module, ctx, face['input_names'], face['input_bounds'], contracts, [False] * len(slots), allow_research)
    return slots


def requirements(artifact, target, calls, externals):
    """Detached client input. Never attribute an external key to native ParamStore."""
    evks, selected, digests = [], [], {}
    for view in _block(_host(artifact.module)).operations:
        op = view.operation
        if op.name == 'rns.evk_ref':
            ty = inspect_type(op.result.type)
            evks.append(dict(key_name=op.attributes['key_name'].value, kind=ty['evk_kind'], ctx=ty['ctx'],
                             keyset=ty['keyset'], galois_elt=ty['galois_elt'], basis=ty['basis'],
                             active_digits=ty['active_digits'], src=ty['src'], dst=ty['dst'],
                             dir=ty['src']+'->'+ty['dst']))
    for call, key in calls:
        impl = externals[key]
        if impl.image and impl.image not in digests:
            digests[impl.image] = sha256(impl.image).hexdigest()
        item = dict(asdict(call), entry=impl.entry, image_sha256=digests.get(impl.image))
        if isinstance(impl, LinkedHostEntry):
            item.update(symbol=impl.symbol, abi=3 if impl.v3 else 2 if impl.buffers else 1)
            if impl.v3:
                item['params_hex'] = impl.params.hex()
        selected.append(item)
    return dict(version=1, stage1_sha256=artifact.root_digest, context_id=artifact.context.context_id,
                backend=target.backend, word_bytes=target.width, devices=list(target.devices), sm=target.sm,
                evks=evks, external_calls=selected)
