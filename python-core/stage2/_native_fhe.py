"""Select on frozen FHE SSA *before* erasing its semantics.

After Gate 1A, freeze each selected site as a temporary Route B call with
its own checked signature. This lets both Gate 1B and the native PortConverter
run unmodified; compiler-only contracts never appear on disk.
"""
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
from types import SimpleNamespace

from ..cache import canonical_json
from ..mlir import inspect_type, ir
from ..stage1._native_artifact import _json, _scan
from ..stage1._native_contracts import CustomCall, CustomContract, CustomRegistry, OutputRule
from ..stage1._native_data import Profile
from ..stage1._native_keyswitch_plan import KS_BINDING, plan_keyswitches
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
    calls = [CustomCall(c, 'B') for c in contracts.values()]
    registry = CustomRegistry(calls)
    # V2 lists logical requirements, including operations now externalized.
    # Freeze only the remaining switches and explicit contract key operands.
    profile = Profile.from_manifest(manifest['profile'])
    keys = plan_keyswitches(module, ctx, registry, None, profile, allow_research=allow_research)
    convert_fhe_to_rns(module, ctx, custom_calls=registry, allow_research=allow_research,
                       profile=profile, keyswitches=keys)
    face = manifest['interface']
    # Replay the v1 gate on actual RNS SSA before CSE. The selected contract
    # table and fixed plan are transient, never additions to the v2 artifact.
    selected = dict(custom_contracts=[dict(contract=c.contract.manifest(), fingerprint=c.fingerprint(allow_research))
                                      for c in calls])
    if keys.sites:
        record = canonical_json(keys.manifest())
        selected['keyswitch'] = _json(record)
        module.operation.attributes[KS_BINDING] = attr(sha256(record).hexdigest())
    derived = _scan(module, ctx, face['input_names'], face['input_bounds'], contracts, [False] * len(slots),
                    allow_research, selected)
    require(bool(derived['evks']) == bool(keys.sites), 'KeySwitch plan/EVK presence mismatch')
    return slots


def requirements(artifact, target, calls, externals, *, flow=None):
    """Live EVKs come from the selected Flow; storage comes from the verified handoff."""
    evks, selected, digests = [], [], {}
    for view in _block(_host(artifact.module if flow is None else flow)).operations:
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
    request = dict(version=1, stage1_sha256=artifact.root_digest, context_id=artifact.context.context_id,
                   backend=target.backend, word_bytes=target.width, devices=list(target.devices), sm=target.sm,
                   evks=evks, external_calls=selected)
    # A dead use may have widened a still-live key's immutable source. Keep
    # live work and frozen coverage separate; never lend out manifest objects.
    live = {ref['key_name'] for ref in evks}
    sources = [ref for ref in artifact.manifest['evks'] if ref['key_name'] in live]
    storage = {ref['key_name']: ref['storage'] for ref in sources if 'storage' in ref}
    if storage:
        request['evk_sources'] = deepcopy(sources)
        for ref in evks:
            if ref['key_name'] in storage:
                ref['storage'] = deepcopy(storage[ref['key_name']])
    return request
