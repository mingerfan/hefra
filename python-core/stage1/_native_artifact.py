"""Portable native Stage 1 handoff. Gate 1B reads controls, never payloads.

The manifest identifies the exact bytecode; conversely a module attribute binds
all the logical metadata, including assertions (e.g. the Gate 1A conclusion)
which cannot be recovered from RNS SSA. These are content identities, not a
signature from a trusted compiler. Payloads belong to an immutable content
store; mutable source files and their filesystem StatIndex stay on the producer.
"""
from contextlib import nullcontext
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile

from ..cache import ContentStore, PackWriter, _open_regular, canonical_json, stage1_root_digest
from ..mlir import create_context, ir, passmanager
from ._native_bootstrap import BOOTSTRAP_RECIPES, S2C_RECIPES
from ._native_bootstrap_plan import PLAN_BINDING
from ._native_bootstrap_strategy import BootstrapProposal, C2S_BASE, check_strategy
from ._cpp_stage1 import qp_handles, verify_qp_store
from ._native_c2s import REGION_BINDING, checked_layers, layers
from ._native_c2s_verify import CheckedDefinitions, verify_chain
from ._native_s2c_first import SIGNED_RECIPE, SMALL_RECIPE
from ._native_contracts import CustomContract, CustomRegistry, DEFAULT_CUSTOM_CALLS, logical_data, logical_id
from ._native_data import (CryptoContext, Profile, Stage1Error, _fields, _host_manifest,
                           _nonnegative, _real_sequence, require, scale_bits, scale_from_bits)
from ._native_keyswitch_plan import KS_BINDING
from ._native_keyswitch_scheme import KeySwitchScheme, variant
from ._native_keyswitch_verify import inner_sources, verify_keyswitches, verify_switch_events
from ._native_mlir import attr, info, unpack
from ._raw_store import StoredRaw, read_literal


__all__ = ['serialize_stage1_artifact', 'verify_rns_artifact', 'VerifiedNativeArtifact']

_PROGRAM = 'program.rns.mlirbc'
_MANIFEST = 'manifest.json'
_INDEX = 'stat-index.json'
_BINDING = 'hefra.handoff_sha256'
_RESEARCH = 'hefra.research_opaque'
_CONTEXT = 'rns.crypto_context'


@dataclass(frozen=True)
class VerifiedNativeArtifact:
    module: ir.Module
    root: Path
    context: CryptoContext
    manifest: dict
    root_digest: str
    cache_hit: bool = False
    # Reconstituted Route B registrations for a planned (v2) handoff. V1 has
    # already consumed its registry in FHE -> RNS conversion.
    custom_calls: CustomRegistry = DEFAULT_CUSTOM_CALLS


def _sha(data):
    return sha256(data).hexdigest()


def _digest(s):
    return type(s) is str and re.fullmatch('[0-9a-f]{64}', s) is not None


def _same(a, b):
    # In particular, reject bool vs int substitutions and negative zero edits.
    return canonical_json(a) == canonical_json(b)


def _control(root, name):
    path = root / name
    require(stat.S_ISREG(path.lstat().st_mode), f'{name}: expected regular control file')
    return path.read_bytes()


def _json(data):
    obj = json.loads(data)
    # Also excludes duplicate keys, NaNs, trailing bytes and non-UTF-8 inputs.
    require(canonical_json(obj) == data, 'expected canonical JSON control file')
    return obj


def _contracts(records, allow_research):
    require(type(records) is list, 'expected custom contract list')
    opaque, seen = {}, set()
    for rec in records:
        require(_fields(rec, ('fingerprint', 'contract')), 'invalid custom contract record')
        c = CustomContract.from_manifest(rec['contract'])
        fp = rec['fingerprint']
        require(_same(c.manifest(), rec['contract']) and c.semantic_id not in seen,
                'noncanonical or duplicate custom contract')
        seen.add(c.semantic_id)
        route = fp['route']
        impl = 'rns_template_sha256' if route == 'A' else 'logical_import'
        require(route in ('A', 'B') and _fields(fp, ('route', impl, 'semantic_id', 'contract_sha256',
                                                     'numerical_transfer_sha256', 'authorization_policy'))
                and fp['contract_sha256'] == c.sha256 and fp['semantic_id'] == c.semantic_id,
                'custom contract fingerprint mismatch')
        tx = c.manifest()['numerical_transfer']
        require(fp['numerical_transfer_sha256'] == (None if tx is None else _sha(canonical_json(tx))),
                'numerical transfer digest mismatch')
        policy = fp['authorization_policy']
        require(_fields(policy, ('allow_research',)) and type(policy['allow_research']) is bool,
                'invalid custom contract authorization policy')
        if route == 'A':
            require(_digest(fp[impl]), 'invalid RNS template digest')
            if tx is not None:
                from ._native_contracts import SelfAddTemplate
                require(fp[impl] == SelfAddTemplate(tx['doublings']).sha256,
                        'RNS template digest does not implement the certified transfer')
        else:
            require(allow_research is True and policy['allow_research'], 'opaque import requires research opt-in')
            require(fp[impl] == c.semantic_id, 'invalid logical import')
            opaque[c.semantic_id] = c
    return opaque


def _check_metadata(m, *, version=1):
    fields = ('version', 'cache_key', 'context_id', 'crypto_context', 'profile', 'interface',
              'recipes', 'custom_contracts', 'host_pipeline', 'research', 'imports', 'evks',
              'raw_blobs', 'pt_blobs', 'numerical_status', 'diagnostic', 'conditional_status', 'stat_index_sha256')
    optional = ('bootstrap', 'keyswitch', 'evk_storage', 'regions') if version == 1 else ()
    if version == 2:
        fields += ('rns_islands',)
    require(_fields(m, fields, optional) and _same(m['version'], version), 'invalid Stage 1 manifest schema')
    require('evk_storage' not in m or m['evk_storage'] == 'compact', 'invalid EVK storage marker')
    for plan in m.get('bootstrap', {}).get('plans', ()):
        require('region' not in plan, 'retired flat plan.region artifact; recompile with explicit C2S Regions')
        require(('region_calls' in plan) == ('regions' in m), 'missing C2S Region inventory or calls')
    if 'regions' in m:
        require(type(m['regions']) is dict and m.get('bootstrap', {}).get('plans') and
                m.get('keyswitch', {}).get('version') == 2 and m.get('evk_storage') == 'compact' and
                not m['custom_contracts'], 'invalid C2S Region handoff')
    require(m['cache_key'] is None or _digest(m['cache_key']), 'invalid Stage 1 cache key')
    ctx = CryptoContext.from_dict(m['crypto_context'])
    ctx.security_check()
    require(ctx.context_id == m['context_id'], 'crypto context digest mismatch')
    require(_same(Profile.from_manifest(m['profile']).manifest(), m['profile']), 'invalid numerical profile')
    _host_manifest(m['host_pipeline'])
    require(type(m['recipes']) is list, 'expected recipe fingerprints')
    hashes = ('recipe_sha256', 'coefficients_sha256', 'template_sha256', 'evidence_sha256')
    for r in m['recipes']:
        require(_fields(r, ('recipe_id', *hashes)) and type(r['recipe_id']) is str
                and all(map(logical_id, r['recipe_id'].split(':'))) and all(_digest(r[k]) for k in hashes),
                'invalid recipe fingerprint')
    status, diag, conditional = m['numerical_status'], m['diagnostic'], m['conditional_status']
    if any(r['recipe_id'] in BOOTSTRAP_RECIPES for r in m['recipes']):
        bootstrap_ids = {r['recipe_id'] for r in m['recipes']} & BOOTSTRAP_RECIPES
        wide = bool(bootstrap_ids & S2C_RECIPES) and bootstrap_ids.isdisjoint((SMALL_RECIPE, SIGNED_RECIPE))
        if bootstrap_ids & S2C_RECIPES:
            require('bootstrap' in m and len(bootstrap_ids) == 1, 'missing S2C-first plan')
        require(ctx.security_profile == ('128-bit-ternary' if wide else 'test-only-ternary') and
                status == conditional == 'Unknown',
                'experimental bootstrap cannot certify accuracy or deployment security')
    require(status in ('Unknown', 'Verified') and conditional in ('Unknown', 'Verified')
            and (diag is None) == (status == 'Verified') and (diag is None or type(diag) is str and
            re.fullmatch(r'%[A-Za-z0-9_.#-]+: [A-Za-z0-9 ._-]+', diag)), 'invalid numerical summary')
    require(type(m['research']) is bool and type(m['imports']) is list and m['research'] == bool(m['imports'])
            and (status == 'Unknown' if m['research'] else status == conditional), 'invalid opaque numerical status')
    return ctx


def _check_inputs(names, bounds, arity):
    require(type(names) is list and len(names) == arity and all(map(logical_id, names))
            and len(set(names)) == arity, 'invalid input names')
    require(type(bounds) is list and len(bounds) == arity, 'invalid input bound count')
    for b in bounds:
        require((_fields(b, ('max_abs_bound', 'error')) and _nonnegative(b['max_abs_bound']) or
                 _fields(b, ('real_interval', 'error')) and _real_sequence(b['real_interval'], 2)
                 and b['real_interval'][0] <= b['real_interval'][1]) and _nonnegative(b['error']),
                'invalid input bounds')


def _port(ty, ctx, *, region=False):
    """Validate *every* SSA type relative to the catalog, not just the ABI."""
    if isinstance(ty, ir.RankedTensorType):
        dims, dtype = list(ty.shape), str(ty.element_type)
        require(dims and all(i > 0 for i in dims) and ty.encoding is None, 'expected plain static tensor')
        if dtype == 'f64':
            require(len(dims) == 1 and dims[0] <= ctx.N//2, 'raw tensor exceeds slot capacity')
        else:
            require(dtype in ('i32', 'ui32', 'i64', 'ui64'), 'unsupported RNS tensor type')
        return dict(kind='tensor', shape=dims, dtype=dtype)
    d = info(ty)
    require(d and d['kind'] in ('rns.poly', 'rns.ct', 'rns.pt', 'rns.evk') and d['ctx'] == 'ctx0',
            'unexpected RNS port type or context')
    d = dict(d)
    b = tuple(d['basis'])
    require(b and b == tuple(i for i in ctx.working_prime_universe + ctx.ordered_P if i in b),
            'invalid ordered RNS basis')
    if 'keyset' in d:
        require(logical_id(d['keyset']), 'invalid RNS keyset')
    if d['kind'] == 'rns.evk':
        # A type does not identify a digit partition. Check the active IDs
        # against the defining EVK reference below, including equal-type keys.
        _split(b, ctx)
        kind, g, direction = d['evk_kind'], d['galois_elt'], (d['src'], d['dst'])
        require((kind == 'cross' and g is None and d['src'] == d['keyset'] and logical_id(d['dst']) and
                 d['dst'] != d['src']) or (kind == 'relin' and g is None and direction == ('s^2', 's')) or
                (direction == ('s', 'inv_sigma_s') and type(g) is int and 0 < g < 2*ctx.N
                 and (kind == 'rot' and g % 4 == 1 or kind == 'conj' and g == 2*ctx.N-1)),
                'invalid EVK kind, direction or Galois element')
    elif d['kind'] in ('rns.ct', 'rns.pt'):
        qp = region and d['kind'] == 'rns.pt' and any(b == q+ctx.ordered_P for q in ctx.basis_at_level[-3:])
        require(d['domain'] == 'ntt' and (b in ctx.basis_at_level or qp), 'invalid aggregate domain or working level')
        d['scale_bits'] = scale_bits(d.pop('scale'))
    return d


_NO_ATTRS = ('poly_add', 'poly_sub', 'poly_neg', 'poly_mul', 'poly_madd', 'ntt', 'intt',
             'rescale_basis', 'rescale_last', 'mod_raise', 'mod_down', 'ct_pack', 'ct_unpack', 'pt_unpack', 'encode_ckks',
             'embed_p')
_OP_ATTRS = {k: () for k in _NO_ATTRS} | {
    'drop_limbs': ('target_basis',), 'mod_up': ('digit_idx', 'hefra.digit_width'),
    'key_switch_inner': ('active_digit_ids',),
    'automorphism': ('galois_elt',), 'mod_reduce': ('basis',),
    'evk_ref': ('key_name', 'kind', 'dir', 'basis', 'active_digits', 'galois_elt'),
    'raw_ref': ('raw_id', 'shape', 'dtype', 'sha256', 'byte_len'), 'pt_ref': ('pt_id', 'sha256', 'byte_len'),
    'opaque_call': ('callee', 'contract_sha256', 'params'),
}


def _rescale(src, dst):
    return set(dst) < set(src) and len(set(src)-set(dst)) in (1, 2)


def _opaque(op, ins, ctx, contracts):
    callee = unpack(op.attributes['callee'])
    c = contracts.get(callee)
    require(c is not None and unpack(op.attributes['contract_sha256']) == c.sha256,
            'unknown opaque import or contract digest mismatch')
    params = unpack(op.attributes['params']) if 'params' in op.attributes else {}
    require(type(params) is dict and logical_data(params) and
            ('params' not in op.attributes or op.attributes['params'] == attr(params)), 'non-logical opaque parameters')
    c.check_params(params)
    n = len(c.inputs)
    require(len(ins) == n + len(c.required_evks), 'opaque operand/EVK count mismatch')
    outputs = c.infer(tuple(v.type for v in op.operands[:n]), ctx)
    require(tuple(outputs) == tuple(v.type for v in op.results), 'opaque result contract mismatch')
    for rule in c.outputs:
        if rule.level_rule == 'rescale':
            levels = ctx.basis_at_level
            src = levels.index(tuple(ins[rule.input_index]['basis']))
            require(all(_rescale(levels[i], levels[i-1]) for i in range(src, src-rule.levels, -1)),
                    'unsupported opaque rescale transition')
    for e, key in zip(c.required_evks, ins[n:], strict=True):
        x = ins[e.input_index]
        g = (pow(5, e.step % (ctx.N//2), 2*ctx.N) if e.kind == 'rot' else
             2*ctx.N-1 if e.kind == 'conj' else None)
        require(key['kind'] == 'rns.evk' and key['evk_kind'] == e.kind and key['keyset'] == x['keyset']
                and key['galois_elt'] == g and tuple(key['basis']) == tuple(x['basis']) + ctx.ordered_P,
                'opaque EVK requirement mismatch')
    return dict(callee=callee, contract_sha256=c.sha256, params=params, approval='pending')


def _function(module):
    ops = list(module.body.operations)
    require(len(ops) == 1 and ops[0].operation.name == 'func.func' and len(ops[0].regions[0].blocks) == 1,
            'expected one single-block Stage 1 entry point')
    return ops[0].operation


def _rns_layout(module, regions):
    """Only the v1 RNS path may retain checked CT-to-CT definitions."""
    binding = module.operation.attributes.get(REGION_BINDING)
    if regions is None:
        require(binding is None, 'unexpected C2S Region binding')
        return _function(module), []
    require(binding == attr(_sha(canonical_json(regions))), 'C2S Region binding mismatch')
    main, *private = [v.operation for v in module.body.operations]
    records = regions['definitions']
    require(private and len(private) == len(records) and all(fn.name == 'func.func' and
            len(fn.regions[0].blocks) == 1 for fn in [main, *private]), 'C2S Region function layout')
    for fn, rec in zip(private, records, strict=True):
        a = fn.attributes
        require(set(a) == {'sym_name', 'sym_visibility', 'function_type', 'hefra.region_policy', 'hefra.region_id'} and
                a['sym_name'] == attr(rec['definition_id']) and a['sym_visibility'] == attr('private') and
                a['hefra.region_policy'] == attr(rec['policy']) and a['hefra.region_id'] == attr(rec['region_id']),
                'C2S private definition binding mismatch')
    return main, private


def _hash_function(digest, op, quoted):
    # Keep the original generic printer. Escape by Unicode character chunks:
    # canonical_json uses compact UTF-8 and escapes each character independently.
    # Strip only the encoder's surrounding quotes, never an escape in the text.
    text = op.get_asm(print_generic_op_form=True, enable_debug_info=False)
    if quoted:
        digest.update(b'"')
    for start in range(0, len(text), 1 << 20):
        part = text[start:start + (1 << 20)]
        digest.update(memoryview(canonical_json(part))[1:-1] if quoted else part.encode())
    if quoted:
        digest.update(b'"')


def _bootstrap_record(fn, plans):
    # Hash one function at a time, without materializing all the assembly,
    # escaped JSON and encoded bytes together. Single-function v1 is raw UTF-8.
    functions = fn.parent.regions[0].blocks[0].operations
    array = len(functions) != 1
    digest = sha256()
    if array:
        digest.update(b'[')
    for i, view in enumerate(functions):
        if i:
            digest.update(b',')
        _hash_function(digest, view.operation, array)
    if array:
        digest.update(b']')
    return dict(plans=plans, expansion_sha256=digest.hexdigest())


def _component_sources(parts, readers):
    """Recover a real two-component CT, not just two polynomials of the right type.

    The native converter unpacks an external CT but reuses the components of
    an existing pack directly. Multiple packs may alias the same components.
    Only a definition preceding both reads can witness their provenance.
    """
    if len(parts) != 2 or parts[0] == parts[1]:
        return
    a, b = (v.owner.operation for v in parts)
    if (a.name == b.name == 'rns.ct_unpack' and len(a.results) == 2 and a.operands[0] == b.operands[0] and
            a.results[0] == parts[0] and b.results[1] == parts[1]):
        yield a.operands[0]
    for use in parts[0].uses:
        pack = use.owner
        if (pack.name == 'rns.ct_pack' and tuple(pack.operands) == parts and
                all(pack.is_before_in_block(op) for op in readers)):
            yield pack.result


def _rescale_pairs(segment, ports, ctx):
    """Match INTT -> rescale -> NTT edges by result pack, independent of op order."""
    drops = {op for op in segment if op.name in ('rns.rescale_last', 'rns.rescale_basis')}
    matched, pairs = set(), {}
    for pack in segment:
        if pack.name != 'rns.ct_pack' or len(pack.operands) != 2:
            continue
        forwards = [v.owner.operation for v in pack.operands]
        if not all(op.name == 'rns.ntt' for op in forwards):
            continue
        pair = tuple(op.operands[0].owner.operation for op in forwards)
        if not all(op in drops for op in pair):
            continue
        inv = [op.operands[0].owner.operation for op in pair]
        require(pair[0] != pair[1] and matched.isdisjoint(pair) and pair[0].name == pair[1].name and
                all(op.name == 'rns.intt' for op in inv), 'invalid S2C-first paired rescale')
        parts = tuple(op.operands[0] for op in inv)
        out = ports[pack.result]
        level = ctx.basis_at_level.index(tuple(out['basis'])) + 1
        divisor = ctx.divisor(level)
        source = next((v for v in _component_sources(parts, inv) if ports[v]['keyset'] == out['keyset'] and
                       scale_bits(info(v.type)['scale'] / divisor) == out['scale_bits']), None)
        require(source is not None, 'invalid S2C-first rescale component provenance or scale')
        pairs[pack] = source
        matched.update(pair)
    require(matched == drops, 'unpaired S2C-first rescale')
    return pairs


def _s2c_boundary(ops, ports, end, first, low, prefix, ctx, prefix_gain):
    # The compiler materializes all public PT refs just before the two-sided
    # body. Recover the prefix from the real lift, not a user-supplied offset.
    start = first
    while start > end and ops[start-1].name != 'rns.pt_ref':
        start -= 1
    require(end < start < first and ops[start].name == 'rns.ct_unpack' and
            ops[first-1].name == 'rns.ct_pack' and ops[first-1].result == low,
            'missing S2C-first transform')
    # Only the controlled PT refs actually used by the template belong
    # to it; an unrelated outer pt_ref may immediately precede these.
    refs = set()
    i = start
    while i > end and ops[i-1].name == 'rns.pt_ref':
        i -= 1
        refs.add(ops[i].result)
    require([use.owner for use in low.uses] == [ops[first]], 'S2C-first bottom ciphertext escaped')
    segment = ops[start:first]
    packs = [op for op in segment if op.name == 'rns.ct_pack']
    require(type(prefix) is int and len(packs) == prefix and not any(op.name == 'rns.drop_limbs' for op in segment),
            'invalid S2C-first prefix schedule')
    pairs = _rescale_pairs(segment, ports, ctx)
    require([len(ports[op.result]['basis']) for op in pairs] == [5, 4, 2] and segment[-1] in pairs,
            'S2C-first requires three real paired component rescales')
    source = ops[start].operands[0]
    scale = info(source.type)['scale']
    targets = (2.**49, 2.**60, math.prod(ctx.basis_at_level[0])/prefix_gain)
    for level, target, pack in zip((3, 2, 1), targets, pairs, strict=True):
        divisor = ctx.divisor(level)
        scale = scale * (divisor * target / scale) / divisor
        require(ports[pack.result]['scale_bits'] == scale_bits(scale), 'S2C-first phase scale mismatch')
    return source, segment, refs


def _closed_half(segment, src, refs, ctx):
    live = {src, *refs}
    region = set(segment)
    for op in segment:
        require(op.name not in ('rns.opaque_call', 'rns.raw_ref', 'rns.encode_ckks', 'rns.pt_ref') and
                all(x in live for x in op.operands), 'S2C-first bypassed lift boundary')
        if op.name == 'rns.pt_unpack':
            pt = op.operands[0]
            require(pt in refs, 'unexpected S2C-first plaintext')
            attrs = pt.owner.attributes
            require(unpack(attrs['pt_id']) == 'planner_pt_'+unpack(attrs['sha256']) and
                    unpack(attrs['byte_len']) == 8*ctx.N*len(info(pt.type)['basis']),
                    'invalid S2C-first plaintext binding')
        live.update(op.results)
        if op != segment[-1]:
            require(all(use.owner in region for v in op.results for use in v.uses), 'S2C-first intermediate escaped')
    require(segment[-1].name == 'rns.ct_pack' and any(use.owner in region for use in src.uses),
            'S2C-first half is disconnected')


def _verify_real_projection(suffix, ports, ctx, profile, keys, pairs, recovery):
    """Recover the real split and terminal sine from pre-CSE component SSA."""
    from ._native_s2c_first import _constant
    packs = [op for op in suffix if op.name == 'rns.ct_pack']
    conjugates = [op for op in packs if len(op.operands) == 2 and all(
        v.owner.operation.name == 'rns.automorphism' and
        unpack(v.owner.attributes['galois_elt']) == 2*ctx.N-1 for v in op.operands)]
    require(len(conjugates) == 2, 'missing real S2C-first conjugation')

    def projection(q, name):
        # Each real projection is fed by a unique rescale at its basis.
        # Check both component edges; KeySwitch replay independently checks
        # the high component and residual against its frozen source CT.
        sources = [op for op in pairs if len(ports[op.result]['basis']) == q]
        conj = next((op for op in conjugates if len(ports[op.result]['basis']) == q), None)
        require(len(sources) == 1 and conj is not None, 'missing real S2C-first projection basis')
        src, = sources
        residual = conj.operands[0].owner.operands[0].owner.operation
        require(residual.name == 'rns.poly_add' and residual.operands[0] == src.operands[0] and
                ports[src.result] == ports[conj.result], 'invalid real S2C-first projection source')
        for pair in packs:
            if ports[pair.result] != ports[src.result]:
                continue
            if all(v.owner.operation.name == name and tuple(v.owner.operands) == (src.operands[j], conj.operands[j])
                   for j, v in enumerate(pair.operands)):
                return pair
        raise Stage1Error('invalid real S2C-first projection wiring')

    split = projection(39, 'rns.poly_add')
    sine = projection(25, 'rns.poly_sub')
    # Cut the dataflow at the real split. Independent PT/EVK preparation is
    # legal on either side; no pre-split complex value may bypass the cut.
    upstream = set(split.operands)
    for op in reversed(suffix):
        if any(v in upstream for v in op.results):
            upstream.update(op.operands)
    live = set(split.operands)
    for op in suffix:
        if op.name == 'rns.pt_unpack' or all(v in live for v in op.operands):
            live.update(op.results)
        else:
            # Unpacking is elided for intermediate ct_pack results, so the
            # aggregate itself need not be used even when its parts are.
            require(any(v in upstream for v in op.results) or
                    op.name == 'rns.ct_pack' and all(v in upstream for v in op.operands),
                    'bypassed real S2C-first projection')
    require(sine.result in live, 'disconnected real S2C-first projection')
    scale = _real_recovery(ctx, profile, keys, info(split.result.type)['scale'], info(sine.result.type)['scale'])
    basis = ctx.basis_at_level[22]
    product = pairs[recovery].owner.operation
    require(product.name == 'rns.ct_pack', 'missing real recovery product')
    for j, part in enumerate(product.operands):
        mul = part.owner.operation
        require(mul.name == 'rns.poly_mul' and mul.operands[0] == sine.operands[j] and
                mul.operands[1].owner.operation.name == 'rns.pt_unpack', 'invalid real recovery multiplication')
        pt = mul.operands[1].owner.operands[0]
        if not j:
            unit = pt
            require(info(pt.type)['scale'] == scale and
                    unpack(pt.owner.attributes['sha256']) == _sha(_constant(basis, ctx.N, scale, -1j)),
                    'invalid real recovery monomial')
        require(pt == unit, 'mismatched real recovery plaintext')


def _real_recovery(ctx, profile, keys, split, sine):
    from collections import Counter
    from ._native_s2c_first import REAL_DROPS
    # The degree-22 balanced tree prunes four zero high products. Both
    # trees use five polynomial stages and three double angles, not two channels.
    expected = {36: 1, 33: 7, 31: 4, 30: 2, 28: 1, 27: 1, 25: 1, 24: 1}
    if profile.degree == 30:
        expected.update({33: 9, 31: 5, 30: 3})
    require(Counter(l for k, _, l in keys if k == 'relin') == expected and
            [l for k, _, l in keys if k == 'conj'] == [36, 22], 'invalid real EvalMod ladder')
    level, delta = 36, split
    for count in REAL_DROPS:
        delta *= delta
        for _ in range(count):
            delta /= ctx.divisor(level)
            level -= 1
    require(level == 22 and sine == delta, 'invalid real EvalMod scale')
    return ctx.divisor(level)*profile.output_scale/delta


def _observed_site(ctx, contract, plan, definitions, expected, recipe, obs, ports):
    """Policy/number replay over SSA facts recovered by BootstrapReplay.cpp."""
    src = ports[obs['source']]
    t = dict(src, scale=scale_from_bits(src['scale_bits']))
    profile = contract.profile
    if contract.pre_transform:
        require(type(plan['pre_steps']) is int and plan['pre_steps'] == obs['pre_steps'],
                'invalid S2C-first prefix schedule')
        scale = t['scale']
        targets = (2.**49, 2.**60, math.prod(ctx.basis_at_level[0])/profile.recovery)
        for level, target, actual in zip((3, 2, 1), targets, obs['prefix'], strict=True):
            divisor = ctx.divisor(level)
            scale = scale * (divisor * target / scale) / divisor
            require(actual == scale_bits(scale), 'S2C-first phase scale mismatch')
        require(_same(expected, recipe), 'S2C-first coefficient fingerprint mismatch')
    profile.check(ctx, t, plan['target_level'], contract.lift)
    require(t['keyset'] == plan['keyset'] and t['scale_bits'] == plan['input_scale_bits'],
            'bootstrap plan input mismatch')
    specs = layers(ctx, len(definitions), t['scale']) if definitions else ()
    keys = []
    for key in obs['keys']:
        if type(key) is int:
            require(-len(specs) <= key < 0, 'unplanned C2S call')
            spec = specs[-key-1]
            keys.extend(('rot', g, spec.level) for _, g in spec.anchors)
        else:
            keys.append(key)
    if contract.pre_transform:
        require(obs['output'] == scale_bits(profile.output_scale), 'S2C-first output scale mismatch')
        if contract.real_projection:
            from ._native_s2c_first import _constant
            split, sine, unit, digest = obs['real']
            scale = _real_recovery(ctx, profile, keys, scale_from_bits(split), scale_from_bits(sine))
            require(unit == scale_bits(scale) and digest == _sha(_constant(ctx.basis_at_level[22], ctx.N, scale, -1j)),
                    'invalid real recovery monomial')
    schedule = obs['schedule']
    require(schedule and schedule[-1][0] == plan['target_level'] and schedule[-1][2] == 2 and
            _same(schedule, plan['schedule']) and _same(keys, plan['key_requirements']),
            'bootstrap RNS schedule or key requirements mismatch')


def _verify_bootstrap(fn, ops, ports, ctx, manifest, allow_research, *, evidence=None):
    lifts = ([i for i, op in enumerate(ops) if op.name == 'rns.mod_raise'] if evidence is None
             else range(evidence['raises']))
    if lifts:
        require(manifest['numerical_status'] == manifest['conditional_status'] == 'Unknown',
                'uncertified centered lift cannot certify accuracy')
    from ._native_sse import SparseLift, verify_lifts
    if evidence is None:
        regions = verify_lifts(ops, ports, ctx, manifest, allow_research)
    else:
        # Native replay independently found and closed both cross switches,
        # the lift and the exit, including the standalone primitive boundary.
        regions = {}
        if evidence['sse']:
            require(allow_research is True and manifest.get('keyswitch', {}).get('version') == 2 and
                    manifest.get('evk_storage') == 'compact' and not manifest['imports'] and
                    manifest['numerical_status'] == manifest['conditional_status'] == 'Unknown', 'invalid SSE handoff')
            for weight in evidence['sse']:
                SparseLift(weight).check(ctx)
            if 'bootstrap' not in manifest:
                require(len(manifest['interface']['inputs']) == 1, 'invalid standalone SSE boundary')
    scopes, called = {}, []
    if 'bootstrap' not in manifest:  # B4.1 lifts and pre-strategy v1 artifacts
        return scopes
    definitions = manifest.get('regions', {}).get('definitions', ())
    record = manifest['bootstrap']
    plans = record['plans']
    recipes = [r for r in manifest['recipes'] if r['recipe_id'] in BOOTSTRAP_RECIPES]
    require(type(plans) is list and plans and len(plans) == len(recipes) and len(lifts) == 2*len(plans) and
            _same(record, _bootstrap_record(fn, plans)), 'bootstrap expansion binding mismatch')
    end, seen = 0, set()
    levels = ctx.basis_at_level
    for i, (plan, recipe) in enumerate(zip(plans, recipes, strict=True)):
        require(_fields(plan, ('site_id', 'proposal', 'context_id', 'keyset', 'target_level', 'input_scale_bits',
                               'schedule', 'key_requirements', 'strategy_sha256', 'constants_sha256',
                               'decomposition_sha256'), ('pre_steps', 'real_projection', 'region_calls')) and
                plan['context_id'] == ctx.context_id and
                _digest(plan['constants_sha256']) and _digest(plan['decomposition_sha256']) and
                logical_id(plan['site_id']) and plan['site_id'] not in seen and
                _same(plan['proposal'], plans[0]['proposal']), 'invalid bootstrap plan')
        seen.add(plan['site_id'])
        p = BootstrapProposal(**plan['proposal'])
        check_strategy(p.strategy, allow_research)
        contract = p.contract(ctx)
        if definitions:
            expected_calls = [dict(site_scope=plan['site_id'], region_id=d['region_id'], definition_id=d['definition_id'])
                              for d in definitions]
            require(allow_research is True and contract.real_projection and contract.profile.k == 17 and
                    plan['keyset'] == 'ks0' and _same(plan['region_calls'], expected_calls),
                    'invalid C2S Region calls or authorization')
        else:
            require(p.strategy != C2S_BASE and recipe['recipe_id'] not in (SMALL_RECIPE, SIGNED_RECIPE),
                    'missing C2S Region control')
        require(('pre_steps' in plan) == contract.pre_transform, 'unexpected bootstrap pre-transform')
        require(('real_projection' in plan) == contract.real_projection and
                plan.get('real_projection', False) is contract.real_projection, 'bootstrap projection mismatch')
        expected = contract.profile.fingerprint()
        require(plan['strategy_sha256'] == contract.fingerprint(recipe) and
                all(expected[k] == recipe[k] for k in expected if k != 'coefficients_sha256'),
                'bootstrap strategy fingerprint mismatch')
        if evidence is not None:
            _observed_site(ctx, contract, plan, definitions, expected, recipe, evidence['bootstrap'][i], evidence['ports'])
            continue
        start = lifts[2*i]-2
        require(start >= end and lifts[2*i+1] == start+5 and
                [op.name for op in ops[start:start+8]] == ['rns.ct_unpack'] +
                ['rns.intt', 'rns.mod_raise', 'rns.ntt']*2 + ['rns.ct_pack'], 'invalid bootstrap lift')
        unpack_ct, *parts, pack = ops[start:start+8]
        for j in range(2):
            inv, lift, fwd = parts[3*j:3*j+3]
            require(inv.operands[0] == unpack_ct.results[j] and lift.operands[0] == inv.result and
                    fwd.operands[0] == lift.result and pack.operands[j] == fwd.result, 'bootstrap lift wiring mismatch')
        src = unpack_ct.operands[0]
        finish = start+8
        if contract.lift:
            require(start in regions, 'missing bootstrap SSE lift')
            lift, first, finish, enter, leave = regions.pop(start)
            require(first >= end and lift == contract.lift, 'bootstrap SSE contract mismatch')
            scopes[enter] = scopes[leave] = plan['site_id']
            src, pack = ops[first].operands[0], ops[finish-1]
        prefix = []
        lifted_bits = ports[src]['scale_bits']
        if contract.pre_transform:
            src, prefix, refs = _s2c_boundary(ops, ports, end, first, src, plan['pre_steps'], ctx,
                                              contract.profile.recovery)
            _closed_half(prefix, src, refs, ctx)
            require(_same(expected, recipe), 'S2C-first coefficient fingerprint mismatch')
        t = info(src.type)
        contract.profile.check(ctx, t, plan['target_level'], contract.lift)
        require(t['keyset'] == plan['keyset'] and scale_bits(t['scale']) == plan['input_scale_bits'],
                'bootstrap plan input mismatch')
        if p.input_level and not contract.pre_transform:
            require(isinstance(src, ir.OpResult) and src.owner.operation.name == 'rns.ct_pack',
                    'missing bootstrap pre-raise projection')
            drops = [v.owner.operation for v in src.owner.operands]
            require(all(drop.name == 'rns.drop_limbs' for drop in drops), 'missing bootstrap pre-raise drop')
            parts = tuple(drop.operands[0] for drop in drops)
            require(any(tuple(ports[v]['basis']) == levels[p.input_level] and
                        ports[v]['keyset'] == plan['keyset'] and ports[v]['ncomp'] == 2 and
                        ports[v]['scale_bits'] == plan['input_scale_bits']
                        for v in _component_sources(parts, drops)), 'bootstrap pre-raise projection mismatch')

        def state(v):
            port = ports[v]
            require(port['keyset'] == plan['keyset'], 'bootstrap changed keyset')
            return levels.index(tuple(port['basis'])), port['scale_bits'], port['ncomp']
        require(state(pack.result) == (len(levels)-1, lifted_bits, 2), 'bootstrap raised type mismatch')
        specs = layers(ctx, len(definitions), t['scale']) if definitions else ()
        by_symbol = {d['definition_id']: s for d, s in zip(definitions, specs, strict=True)}
        end = finish
        schedule, keys = [], []

        def collect(op):
            if op.name in ('rns.ct_pack', 'func.call'):
                schedule.append(state(op.result))
                if op.name == 'func.call':
                    spec = by_symbol[unpack(op.attributes['callee'])]
                    keys.extend(('rot', g, spec.level) for _, g in spec.anchors)
            elif op.name == 'rns.key_switch_inner':
                scopes[op] = plan['site_id']
            elif op.name == 'rns.evk_ref':
                key = ports[op.result]
                require(key['keyset'] == plan['keyset'], 'bootstrap EVK keyset mismatch')
                work, _ = _split(key['basis'], ctx)
                keys.append((key['evk_kind'], key['galois_elt'], levels.index(work)))

        for op in prefix:
            collect(op)
        while end < len(ops) and len(schedule) < len(plan['schedule']):
            collect(ops[end])
            end += 1
        if contract.pre_transform:
            require(end > finish and ops[end-1].name == 'rns.ct_pack', 'missing S2C-first suffix')
            suffix = ops[finish:end]
            _closed_half(suffix, pack.result, refs, ctx)
            region = set(suffix)
            require(all(use.owner in region for use in pack.result.uses), 'S2C-first lifted ciphertext escaped')
            pairs = _rescale_pairs(suffix, ports, ctx)
            if definitions:
                verify_chain(ctx, specs, definitions, suffix, pack, pairs)
                called.extend(op for op in suffix if op.name == 'func.call')
            drops = [len(ports[op.result]['basis']) for op in pairs]
            projections = [op for op in suffix if op.name == 'rns.drop_limbs']
            last = len(levels[contract.max_target])
            inverse = [len(levels[-j]) for j in (2, 3, 4)]
            require(drops[:3] == inverse and drops.count(last) == 1 and
                    len(projections) == (0 if plan['target_level'] == contract.max_target else 2),
                    'invalid S2C-first inverse transform or final drop')
            recovery = next(op for op in pairs if len(ports[op.result]['basis']) == last)
            result = suffix[-1]
            if projections:
                require(len(result.operands) == 2 and all(
                    part.owner.operation in projections and part.owner.operands[0] == recovery.operands[j]
                    for j, part in enumerate(result.operands)), 'invalid S2C-first recovery projection')
            else:
                require(result == recovery, 'invalid S2C-first recovery output')
            require(info(result.result.type)['scale'] == info(recovery.result.type)['scale'] == contract.profile.output_scale,
                    'S2C-first output scale mismatch')
            if contract.real_projection:
                _verify_real_projection(suffix, ports, ctx, contract.profile, keys, pairs, recovery)
        require(schedule and schedule[-1][0] == plan['target_level'] and schedule[-1][2] == 2 and
                _same(schedule, plan['schedule']) and _same(keys, plan['key_requirements']),
                'bootstrap RNS schedule or key requirements mismatch')
    require(not regions, 'unplanned bootstrap SSE lift')
    if evidence is None:
        require(called == [op for op in ops if op.name == 'func.call'], 'unplanned C2S call')
    return scopes


def _split(basis, ctx):
    q = tuple(p for p in basis if p in ctx.working_prime_universe)
    p = tuple(basis[len(q):])
    require(q in ctx.basis_at_level and p and p == ctx.ordered_P[:len(p)], 'invalid B || P transition')
    return q, p


def _plan_bindings(a, manifest):
    plans = manifest.get('bootstrap', {}).get('plans')
    require((PLAN_BINDING in a) == bool(plans) and
            (not plans or a[PLAN_BINDING] == attr(_sha(canonical_json(plans)))), 'bootstrap plan binding mismatch')
    require((KS_BINDING in a) == ('keyswitch' in manifest), 'missing KeySwitch plan binding')
    if KS_BINDING in a:
        require(a[KS_BINDING] == attr(_sha(canonical_json(manifest['keyswitch']))), 'KeySwitch plan digest mismatch')


def _verify_portable(module):
    # Replay the registered C++ dialect verifiers before inspecting any assumed
    # operand arities or properties. C++ does not have the disk manifest.
    try:
        pm = passmanager.PassManager.parse('builtin.module(hefra-verify-rns-artifact)')
        pm.run(module.operation)
    except Exception as exc:
        raise Stage1Error(f'native Gate 1B rejected the RNS module: {exc}') from exc


def _scan_python(module, ctx, names, bounds, contracts, proofs, allow_research, manifest=None, *,
                 compact=False, variable=False, regions=None):
    _verify_portable(module)
    a = module.operation.attributes
    require(set(a) <= {_CONTEXT, _BINDING, _RESEARCH, PLAN_BINDING, KS_BINDING, REGION_BINDING} and
            _same(unpack(a[_CONTEXT]), ctx.to_dict()),
            'module crypto context or attributes mismatch')
    research = unpack(a[_RESEARCH]) if _RESEARCH in a else False
    require(type(research) is bool, 'invalid module research authorization')
    if manifest is not None:
        regions = manifest.get('regions')
    fn, private = _rns_layout(module, regions)
    require(not private or allow_research is True, 'C2S requires research opt-in')
    specs = checked_layers(ctx, regions) if private else ()
    name = unpack(fn.attributes['sym_name'])
    require(logical_id(name) and set(fn.attributes) <= {'sym_name', 'function_type'}, 'invalid function metadata')
    b = fn.regions[0].blocks[0]
    ops = [v.operation for v in b.operations]
    unknown = ir.Location.unknown()
    require(module.operation.location == fn.location == unknown and all(v.location == unknown for v in b.arguments)
            and all(op.location == unknown for op in ops), 'nonportable debug locations in bytecode')
    require(ops and ops[-1].name == 'func.return' and not ops[-1].attributes and len(ops[-1].operands),
            'expected nonempty static returns')
    # Type identity is interned in this MLIR context. Catalog checks need only
    # run once per distinct type, even for very large arithmetic programs.
    types = {}
    def port(v, spec=None):
        ty = v.type
        if ty not in types:
            types[ty] = _port(ty, ctx, region=spec is not None)
        t = types[ty]
        if t['kind'] == 'rns.pt' and tuple(t['basis']) not in ctx.basis_at_level:
            require(spec and tuple(t['basis']) == spec.qp(ctx) and isinstance(v, ir.OpResult) and
                    v.owner.operation.name == 'rns.pt_ref', 'uncontrolled QP PT')
        return t

    inputs = [port(v) for v in b.arguments]
    require(all(t['kind'] in ('rns.ct', 'rns.pt', 'tensor') for t in inputs), 'invalid function input type')
    _check_inputs(names, bounds, len(inputs))
    ports = dict(zip(b.arguments, inputs, strict=True))
    evks, raw, pt, imports = [], [], [], []
    raw_ids = {}
    # Track which returned values depend on each pending provider approval.
    dependencies = {}
    # A key switch must use *the original digit IDs of the same source*;
    # matching the count and the common extended polynomial type is not enough.
    digits, roles, switched = {}, {}, {}
    if manifest is not None:
        compact = manifest.get('evk_storage') == 'compact'
        variable = manifest.get('keyswitch', {}).get('version') == 2
    # Immutable source coordinates cover every reference before Stage 2 CSE.
    # A provider ABI has no way to consume a different stride: retain full
    # storage for the entire key if even one opaque port needs it.
    coverage, schemes, widths, opaque_keys = {}, {}, {}, set()
    variable_ups, variable_downs = set(), set()
    fixed = KeySwitchScheme.fixed(ctx) if private or any(op.name == 'rns.evk_ref' for op in ops) else None
    private_ops = []

    def functions():
        # An MLIR Value has function-local identity. Never seed the next
        # function's live set from the preceding body. The global maps below
        # retain per-Value evidence for later KS checks and the union of EVKs.
        for function, spec in zip([fn, *private], [None, *specs], strict=True):
            block = function.regions[0].blocks[0]
            live = set(block.arguments)
            if spec:
                require(function.location == unknown and all(v.location == unknown for v in live),
                        'nonportable C2S function location')
                ports.update((v, port(v, spec)) for v in live)
            for view in block.operations:
                op = view.operation
                require(op.location == unknown and all(v in live for v in op.operands), 'invalid function-local RNS SSA')
                if op.name == 'func.return':
                    continue
                if spec:
                    private_ops.append(op)
                yield op, spec
                live.update(op.results)

    for op, spec in functions():
        k = op.name.removeprefix('rns.')
        attrs = op.attributes
        if op.name == 'func.call':
            require(private and spec is None and set(attrs) == {'callee'}, 'unexpected C2S call')
        else:
            require(op.name.startswith('rns.') and k in _OP_ATTRS and not op.regions and set(attrs) <= set(_OP_ATTRS[k]),
                    f'unexpected Stage 1 operation or attributes: {op.name}')
        xs, ys = list(op.operands), list(op.results)
        ins, outs = [ports[v] for v in xs], [port(v, spec) for v in ys]
        ports.update(zip(ys, outs, strict=True))
        out = outs[0]
        dep = set().union(*(dependencies.get(v, ()) for v in xs))
        if k == 'opaque_call':
            require(research and allow_research is True, 'opaque call requires research opt-in')
            record = _opaque(op, ins, ctx, contracts)
            opaque_keys.update(unpack(v.owner.attributes['key_name']) for v in xs if ports[v]['kind'] == 'rns.evk')
            dep.add(len(imports))
            imports.append(record)
        elif k in ('raw_ref', 'pt_ref'):
            rec = {key: unpack(attrs[key]) for key in attrs}
            if k == 'raw_ref':
                require(logical_id(rec['raw_id']) and rec['dtype'] == out['dtype'] and tuple(rec['shape']) == tuple(out['shape'])
                        and rec['byte_len'] == 8*math.prod(out['shape']), 'raw reference type mismatch')
                require(raw_ids.setdefault(rec['raw_id'], rec) == rec, 'conflicting raw_id references')
                raw.append(rec)
            else:
                words = ctx.N * len(out['basis'])
                require(logical_id(rec['pt_id']) and (rec['byte_len'] == 8*words or
                        rec['byte_len'] == 4*words and max(out['basis']) < 2**32), 'pt reference type mismatch')
                pt.append(dict(rec, port=out))
        elif k == 'evk_ref':
            g, kind = out['galois_elt'], out['evk_kind']
            base = out['keyset'] + '.' + kind + ('' if g is None else '.' + str(g))
            if kind == 'cross':
                require(allow_research is True and compact and variable, 'SSE requires research opt-in and compact v2')
                base += '.' + out['dst']
            key_name = unpack(attrs['key_name'])
            work, p = _split(out['basis'], ctx)
            width = 0
            if key_name != base:
                match = re.fullmatch(re.escape(base) + rf'\.p{len(p)}\.w([1-9][0-9]*)', key_name)
                require(variable and match, 'EVK logical key name mismatch')
                width = int(match[1])
            scheme = variant(fixed, len(p), width)
            require(list(scheme.active(work)) == out['active_digits'], 'EVK basis/active digit mismatch')
            require(schemes.setdefault(key_name, scheme) == scheme, 'conflicting EVK scheme')
            coverage.setdefault(key_name, set()).update(work)
            widths[ys[0]] = width
            # C++ has compared every other op attribute to this exact type.
            evks.append(dict(ctx=out['ctx'], keyset=out['keyset'], key_name=key_name, kind=kind, galois_elt=g,
                             basis=out['basis'], active_digits=out['active_digits'], src=out['src'], dst=out['dst'],
                             dir=out['src']+'->'+out['dst']))
        elif k == 'embed_p':
            require(spec and tuple(ins[0]['basis']) == ctx.basis_at_level[spec.level] and
                    tuple(out['basis']) == spec.qp(ctx), 'unplanned or invalid C2S EmbedP')
        elif k == 'mod_raise':
            # A lift uses every bottom limb and no auxiliary primes. It must
            # never acquire the owner-only digit provenance of a KS ModUp.
            require(tuple(ins[0]['basis']) == ctx.basis_at_level[0] and
                    tuple(out['basis']) == ctx.basis_at_level[-1],
                    'mod_raise requires bottom to top working basis')
        elif k in ('mod_up', 'mod_down'):
            short, long = (ins[0], out) if k == 'mod_up' else (out, ins[0])
            work = tuple(short['basis'])
            actual, p = _split(long['basis'], ctx)
            require(work == actual and (p == ctx.ordered_P or variable), 'invalid B || P transition')
            if k == 'mod_up':
                j = unpack(attrs['digit_idx'])
                width = 0
                if 'hefra.digit_width' in attrs:
                    width = unpack(attrs['hefra.digit_width'])
                    require(variable and type(width) is int and width > 0 and attrs['hefra.digit_width'] == attr(width),
                            'invalid KeySwitch ModUp digit width')
                if width or p != ctx.ordered_P:
                    require(fixed is not None and width, 'missing KeySwitch ModUp scheme')
                    active = variant(fixed, len(p), width).active(work)
                    variable_ups.add(ys[0])
                else:
                    active = ctx.active_digits(work)
                require(j in active, 'inactive mod_up digit')
                digits[ys[0]] = (xs[0], j, width)
            elif p != ctx.ordered_P:
                variable_downs.add(xs[0])
        elif k == 'key_switch_inner':
            key = ins[-1]
            entries = [digits.get(v) for v in xs[:-1]]
            require(all(entries) and [e[1] for e in entries] == key['active_digits']
                    and len({e[0] for e in entries}) == 1, 'key switch digit source/order mismatch')
            require(all(e[2] == widths[xs[-1]] for e in entries), 'KeySwitch digit partition mismatch')
            src = entries[0][0]
            if src in roles:
                require((key['keyset'], 2 if key['evk_kind'] == 'relin' else 1) in roles[src],
                        'EVK source component or keyset mismatch')
            if key['evk_kind'] in ('rot', 'conj'):
                switched.update((v, key['galois_elt']) for v in ys)
        elif k in ('rescale_basis', 'rescale_last'):
            levels = ctx.basis_at_level
            src, dst = tuple(ins[0]['basis']), tuple(out['basis'])
            require(src in levels and levels.index(src) > 0 and levels[levels.index(src)-1] == dst
                    and _rescale(src, dst), 'unsupported RNS rescale transition')
        elif k == 'mod_reduce':
            require(math.prod(ins[0]['shape']) == ctx.N * len(out['basis']), 'mod_reduce accumulator size mismatch')
        if k == 'ntt' and xs[0] in digits:
            digits[ys[0]] = digits[xs[0]]
        if k in ('ct_pack', 'ct_unpack'):
            parts, ct = (xs, out) if k == 'ct_pack' else (ys, ins[0])
            for i, v in enumerate(parts):
                if k == 'ct_pack' and v in roles:
                    require(any(key == ct['keyset'] for key, _ in roles[v]),
                            'ct_pack cannot change a ciphertext keyset')
                roles.setdefault(v, set()).add((ct['keyset'], i))
        elif k in ('ntt', 'intt', 'drop_limbs', 'mod_raise') and xs[0] in roles:
            roles[ys[0]] = roles[xs[0]].copy()
        labels = {switched[v] for v in xs if v in switched}
        if k == 'automorphism':
            g = unpack(attrs['galois_elt'])
            require(0 < g < 2*ctx.N and (not labels or labels == {g}), 'invalid switch-first automorphism')
        elif labels:
            require(k in ('ntt', 'intt', 'mod_down', 'poly_add') and len(labels) == 1, 'unresolved EVK direction')
            switched[ys[0]] = labels.pop()
        if dep:
            dependencies.update((v, dep) for v in ys)
    # Variable projections only exist as part of a planned switch. Do not
    # let a v2 (even fixed-only) table authorize stray CRT transitions.
    if variable_ups or variable_downs:
        require(allow_research is True, 'experimental KeySwitch strategy requires research opt-in')
        for v in variable_ups:
            uses = list(v.uses)
            require(len(uses) == 1 and uses[0].owner.name == 'rns.ntt', 'unbound variable KeySwitch ModUp')
            readers = list(uses[0].owner.result.uses)
            require(readers and all(u.owner.name == 'rns.key_switch_inner' and
                                    u.operand_number < len(u.owner.operands)-1 for u in readers),
                    'unbound variable KeySwitch ModUp')
        for v in variable_downs:
            require(v.owner.operation.name == 'rns.intt' and
                    v.owner.operation.operands[0].owner.operation.name == 'rns.key_switch_inner',
                    'unbound variable KeySwitch ModDown')
    if manifest is not None:
        checked = None
        if private:
            checked = CheckedDefinitions()
            for function, spec, record in zip(private, specs, regions['definitions'], strict=True):
                checked.add(ctx, function, spec, record)
        scopes = _verify_bootstrap(fn, ops, ports, ctx, manifest, allow_research)
        _plan_bindings(a, manifest)
        if KS_BINDING in a:
            verify_keyswitches(fn, ops, ports, digits, ctx, manifest, scopes, allow_research, checked, private_ops)
    if compact:
        layouts = {k: schemes[k].storage(work) for k, work in coverage.items() if k not in opaque_keys}
        for key in evks:
            if key['key_name'] in layouts:
                key['storage'] = layouts[key['key_name']]
    returns = list(ops[-1].operands)
    outputs = [ports[v] for v in returns]
    require(all(t['kind'] in ('rns.ct', 'rns.pt') for t in outputs), 'invalid function output type')
    require(research == bool(imports) and set(contracts) == {r['callee'] for r in imports},
            'opaque import declarations or research authorization do not match bytecode')
    for i, (rec, proven) in enumerate(zip(imports, proofs, strict=True)):
        require(type(proven) is bool and (not proven or contracts[rec['callee']].numerical_transfer is not None),
                'invalid opaque call site proof')
        rec.update(call_site_proven=proven, dependent_outputs=[j for j,v in enumerate(returns)
                                                               if i in dependencies.get(v, ())])
    return dict(interface=dict(function=name, inputs=inputs, outputs=outputs, input_names=names, input_bounds=bounds),
                raw_blobs=raw, pt_blobs=pt, evks=evks, imports=imports, research=bool(imports))


def _scan_control(ctx, manifest, allow_research, compact, variable, specs):
    # Internal ABI v1: no planner offsets, SSA identities or inferred ports.
    # The only numeric wire values are nonnegative integers and binary64 hex.
    sources = plans = None
    divisors = []
    if manifest is not None:
        compact = manifest.get('evk_storage') == 'compact'
        variable = manifest.get('keyswitch', {}).get('version') == 2
        if 'keyswitch' in manifest:
            sources = inner_sources(manifest['keyswitch'], ctx)
        if 'bootstrap' in manifest:
            require(type(manifest['bootstrap']['plans']) is list and manifest['bootstrap']['plans'],
                    'bootstrap expansion binding mismatch')
            plans = []
            for p in manifest['bootstrap']['plans']:
                proposal = BootstrapProposal(**p['proposal'])
                check_strategy(proposal.strategy, allow_research)
                contract = proposal.contract(ctx)
                if contract.pre_transform and not divisors:
                    divisors = [scale_bits(ctx.divisor(i)) for i in range(1, len(ctx.basis_at_level))]
                plans.append([len(p['schedule']), proposal.input_level,
                              contract.max_target if contract.pre_transform else 0,
                              contract.lift.weight if contract.lift else 0, int(contract.real_projection),
                              int(p['target_level'] != contract.max_target)])
    regions = [[s.level, *map(scale_bits, s.scales)] for s in specs]
    return canonical_json([1, allow_research is True, compact, variable, ctx.N, ctx.working_prime_universe,
                           ctx.ordered_P, ctx.basis_at_level, ctx.digit_partition, regions,
                           sources, plans, divisors])


def _check_definitions(ctx, specs, records, report):
    """Apply the trusted, signed layer policy to native SSA observations."""
    from collections import Counter
    checked = CheckedDefinitions()
    qp_handles(ctx, specs, report['pt_blobs'])
    for spec, record, evidence in zip(specs, records, report['definitions'], strict=True):
        terms, order, ordered, fingerprint = evidence
        rotations = spec.by_galois

        def step(g, role):
            if g == 1:
                return 0
            require(g in rotations, 'C2S Galois orientation')
            require(rotations[g][0] == role, 'C2S switch role')
            return rotations[g][1]

        recovered = Counter()
        for baby, giant, literal in terms:
            b, g = step(baby, 'baby'), step(giant, 'giant')
            recovered['input', (b+g) % spec.slots, literal, g % spec.slots] += 1
        require(recovered == spec.terms('input'), 'C2S Reference terms differ')
        require(ordered and order == list(rotations), 'C2S Witness/inner mismatch')
        require(fingerprint == record['implementation_sha256'], 'C2S implementation fingerprint mismatch')
        checked.bases[record['definition_id']] = ctx.basis_at_level[spec.level]
    return checked


def _scan_native(module, ctx, names, bounds, contracts, proofs, allow_research, manifest=None, *,
                 compact=False, variable=False, regions=None):
    from ._cpp_stage1 import run
    if manifest is not None:
        regions = manifest.get('regions')
    try:
        fn, private = _rns_layout(module, regions)
        require(not private or allow_research is True, 'C2S requires research opt-in')
        specs = checked_layers(ctx, regions) if private else ()
        control = _scan_control(ctx, manifest, allow_research, compact, variable, specs)
    except Stage1Error:
        # Malformed controls cannot be sent to the batch. Preserve the
        # registered verifier's diagnostic priority even on this path;
        # neither outcome can turn a failed policy check into acceptance.
        _verify_portable(module)
        raise
    data = run('derive' if manifest is None else 'replay', module, control)
    if data is None:
        return None
    r = json.loads(data)
    require(type(r) is dict and type(r.get('version')) is int and r['version'] == 1, 'invalid Gate 1B scan report')
    a = module.operation.attributes
    require(_same(unpack(a[_CONTEXT]), ctx.to_dict()), 'module crypto context or attributes mismatch')
    ports = r['ports']
    inputs = [ports[i] for i in r['inputs']]
    outputs = [ports[i] for i in r['outputs']]
    _check_inputs(names, bounds, len(inputs))
    for ref in r['pt_blobs']:
        ref['port'] = ports[ref['port']]
    if r['evks'] or private:
        fixed = KeySwitchScheme.fixed(ctx)
        layouts = {name: variant(fixed, count, width).storage(work) for name, count, width, work in r['layouts']}
        for key in r['evks']:
            if key['key_name'] in layouts:
                key['storage'] = layouts[key['key_name']]
    imports = []
    if r['opaques']:
        # Only actual provider calls need the custom contract's Python infer
        # method. The native traversal already computed all output reachability.
        ops = fn.regions[0].blocks[0].operations
        for pos, _ in r['opaques']:
            op = ops[pos].operation
            require(op.name == 'rns.opaque_call', 'invalid native opaque call ordinal')
            imports.append(_opaque(op, [_port(v.type, ctx) for v in op.operands], ctx, contracts))
    if manifest is not None:
        checked = _check_definitions(ctx, specs, regions['definitions'], r) if private else None
        _verify_bootstrap(fn, None, None, ctx, manifest, allow_research, evidence=r)
        _plan_bindings(a, manifest)
        if KS_BINDING in a:
            verify_switch_events(ctx, manifest, allow_research, checked, specs, r, imports)
    require(set(contracts) == {rec['callee'] for rec in imports},
            'opaque import declarations or research authorization do not match bytecode')
    for rec, proven, (_, dependent) in zip(imports, proofs, r['opaques'], strict=True):
        require(type(proven) is bool and (not proven or contracts[rec['callee']].numerical_transfer is not None),
                'invalid opaque call site proof')
        rec.update(call_site_proven=proven, dependent_outputs=dependent)
    return dict(interface=dict(function=r['function'], inputs=inputs, outputs=outputs, input_names=names,
                               input_bounds=bounds), raw_blobs=r['raw_blobs'], pt_blobs=r['pt_blobs'],
                evks=r['evks'], imports=imports, research=bool(imports))


def _scan(module, ctx, names, bounds, contracts, proofs, allow_research, manifest=None, *,
          compact=False, variable=False, regions=None):
    from ._cpp_stage1 import backend, dispatch
    args = (module, ctx, names, bounds, contracts, proofs, allow_research, manifest)
    kwargs = dict(compact=compact, variable=variable, regions=regions)
    return dispatch(backend(), lambda: _scan_native(*args, **kwargs),
                    lambda: _scan_python(*args, **kwargs), _same, 'Gate 1B')


def _index(refs):
    # This is a portable projection, NOT a trusted source-path-to-digest memo.
    return {'version': 1, 'entries': [dict(raw_id=r['raw_id'], sha256=r['sha256'], size=r['byte_len'],
                                          dtype=r['dtype'], shape=r['shape']) for r in refs]}


def _stores(m):
    yield 'raw', 'raw_id', m['raw_blobs']
    if m['pt_blobs']:
        yield 'pt', 'pt_id', m['pt_blobs']


def _check_files(root, m, *, program=_PROGRAM):
    require({p.name for p in root.iterdir()} == {_MANIFEST, program, _INDEX, *(s for s, _, _ in _stores(m))},
            'missing or unexpected Stage 1 artifact files')
    for directory, _, refs in _stores(m):
        store = ContentStore(root / directory)
        require(stat.S_ISDIR(store.directory.lstat().st_mode), f'{directory} is not a blob directory')
        store.check_inventory((ref['sha256'], ref['byte_len']) for ref in refs)


def verify_pinned_payloads(artifact, expected):
    """Additional opt-in evidence for a pinned handoff, including dead inputs.

    The just-reopened artifact already bound the complete inventory, lengths
    and ranges to its controls. Check actual bytes here, not just the files
    ultimately consumed by this target. Ordinary Gate 1B stays metadata-only.
    """
    from concurrent.futures import ThreadPoolExecutor
    from hashlib import file_digest
    from .._native.compile_limits import read_compile_limits
    from ..cache import _open_regular

    require(type(expected) is str and artifact.root_digest == expected, 'Stage 1 root digest mismatch')
    limits = read_compile_limits()
    for directory, _, refs in _stores(artifact.manifest):
        store = ContentStore(artifact.root / directory)
        packed = store.packed_ranges()
        workers = max(1, limits.worker_budget(len(refs), 2 << 20))
        store.verify_all_shards(workers)
        loose = {r['sha256']: r['byte_len'] for r in refs if r['sha256'] not in packed}

        def check(item):
            digest, size = item
            with _open_regular(store.path(digest), size) as f:
                require(file_digest(f, 'sha256').hexdigest() == digest, 'Stage 1 payload digest mismatch')

        if loose:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for _ in pool.map(check, loose.items()):
                    pass


def verify_rns_artifact(root, *, allow_research=False):
    """Reopen an immutable directory in a fresh registered MLIR context."""
    root = Path(root)
    try:
        require(type(allow_research) is bool, 'research authorization must be boolean')
        require(stat.S_ISDIR(root.lstat().st_mode), 'expected regular artifact directory')
        controls = {name: _control(root, name) for name in (_MANIFEST, _INDEX, _PROGRAM)}
        program = controls[_PROGRAM]
        manifest = _json(controls[_MANIFEST])
        require(type(manifest) is dict, 'expected a Stage 1 manifest object')
        m = manifest.copy()
        require(program.startswith(b'ML\xefR') and m.pop('program_sha256') == _sha(program), 'bytecode digest mismatch')
        ctx = _check_metadata(m)
        require(m['stat_index_sha256'] == _sha(controls[_INDEX]) and
                _same(_json(controls[_INDEX]), _index(m['raw_blobs'])), 'stat-index/raw reference mismatch')
        contracts = _contracts(m['custom_contracts'], allow_research)
        with create_context(), ir.Location.unknown():
            module = ir.Module.parse(program)
            binding = module.operation.attributes.get(_BINDING)
            require(isinstance(binding, ir.StringAttr) and binding.value == _sha(canonical_json(m)),
                    'bytecode/manifest metadata digest mismatch')
            face = m['interface']
            derived = _scan(module, ctx, face['input_names'], face['input_bounds'], contracts,
                            [r['call_site_proven'] for r in m['imports']], allow_research, m)
            require(all(_same(m[k], v) for k, v in derived.items()), 'manifest/program interface or metadata mismatch')
            require(m['conditional_status'] != 'Verified' or all(r['call_site_proven'] for r in derived['imports']),
                    'unproven opaque numerical condition')
        _check_files(root, m)
        h = stage1_root_digest(control_artifacts=controls, blob_refs=[
            dict(sha256=r['sha256'], shape=r['shape'], dtype=r['dtype'], size=r['byte_len']) for r in m['raw_blobs']])
        return VerifiedNativeArtifact(module, root, ctx, manifest, h)
    except Exception as exc:
        raise Stage1Error(f'Gate 1B: {exc}') from exc


def _pack_threshold():
    value = os.environ.get('HEFRA_PACK_THRESHOLD', '64')
    if value.lower() == 'off':
        return None
    if not value.isascii() or not value.isdecimal():
        raise ValueError('HEFRA_PACK_THRESHOLD must be off or a nonnegative integer')
    return int(value)


def _pack_writer(directory, *, durable=False):
    value = os.environ.get('HEFRA_PACK_SHARD_MIB', '128')
    if not value.isascii() or not value.isdecimal() or int(value) not in range(64, 129):
        raise ValueError('HEFRA_PACK_SHARD_MIB must be 64..128')
    return PackWriter(directory, int(value) << 20, durable=durable)


def _use_pack(scope, unique):
    threshold = _pack_threshold()
    if not unique or threshold is None or len(unique) < threshold:
        return False
    # Existing small PT libraries are also standalone per-key oracle inputs.
    # In auto mode keep sub-shard PT libraries loose; an explicit count
    # always wins, independently of ring size or the selected backend.
    return (scope != 'pt' or 'HEFRA_PACK_THRESHOLD' in os.environ or
            sum(r['byte_len'] for r in unique.values()) >= 64 << 20)


def _collect(directory, m, sources, staged, staged_pt=None):
    checked_pt = False
    for subdir, id_key, refs in _stores(m):
        dest = directory / subdir
        dest.mkdir()
        if not refs:
            continue
        pool = staged_pt if subdir == 'pt' and staged_pt is not None else staged
        unique = {r['sha256']: r for r in refs}
        pack = _use_pack(subdir, unique)
        if isinstance(pool, PackWriter):
            if pack and pool.entries.keys() <= unique.keys() and (not pool._closed or len(pool.entries) == len(unique)):
                # Planning may introduce literals after the DSL trace. Append
                # those before sealing; never export dead or host-only weights.
                for h, ref in unique.items():
                    if h not in pool.entries:
                        _ingest(pool, sources[ref[id_key]], h, ref['byte_len'])
                hashed = pool.link_into(dest)
                if subdir == 'pt':
                    checked_pt = hashed
                continue
            pool.close()
            pool = ContentStore(pool.directory, durable=False)
        target = (_pack_writer(dest, durable=pool is None or pool.durable) if pack else
                  nullcontext(ContentStore(dest, durable=pool is None or pool.durable)))
        with target as store:
            for h, ref in unique.items():
                size = ref['byte_len']
                if pool is not None and h in pool:
                    src = pool.validate(h, size)
                    if not pack and isinstance(src, Path):
                        os.link(src, store.path(h), follow_symlinks=False)
                        if subdir == 'raw' and type(sources.get(ref[id_key])) is StoredRaw:
                            # Unlike a sealed private pack, a loose CAS has
                            # no publication stamp. Check the actual link.
                            read_literal(store, h, size)
                    else:
                        with _open_regular(src, size) if isinstance(src, Path) else src.open('rb') as f:
                            store.put(f, expected_sha256=h, expected_size=size)
                else:
                    _ingest(store, sources[ref[id_key]], h, size)
    return checked_pt


def _ingest(store, source, digest, size):
    require(type(source) is not StoredRaw, 'constant content mismatch')
    if isinstance(source, bytes):
        store.put_bytes(source, expected_sha256=digest, expected_size=size)
    else:
        with Path(source).open('rb') as f:
            store.put(f, expected_sha256=digest, expected_size=size)


def serialize_stage1_artifact(module, root, *, context, profile, analysis, raw_sources, staged=None,
                              input_names, input_records, recipes, custom_contracts, host_pipeline=None,
                              allow_research=False, cache_key=None, bootstrap_plans=(), keyswitches=None,
                              evk_storage='full', staged_pt=None, regions=None):
    """Publish only after a fresh bytecode reload and stat-only Gate 1B."""
    root = Path(root)
    require(type(allow_research) is bool, 'research authorization must be boolean')
    require(not root.exists() and not root.is_symlink(), 'artifact destination already exists')
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.s1-', dir=root.parent) as tmp:
        dest = Path(tmp) / 'artifact'
        dest.mkdir()
        contracts = _contracts(custom_contracts, allow_research)
        with module.context, ir.Location.unknown() as loc:
            attrs = module.operation.attributes
            if 'hefra.recipes' in attrs:
                require(_same(unpack(attrs['hefra.recipes']), recipes), 'module recipe fingerprints mismatch')
            for key in ('hefra.recipe_selectors', 'hefra.recipes'):
                if key in attrs:
                    del attrs[key]  # source-only anchors/selectors, not the RNS ABI
            fn, private = _rns_layout(module, regions)
            if _RESEARCH in attrs and not contracts:
                del attrs[_RESEARCH]  # a portable program needs no standing research authorization
            module.operation.location = loc
            for function in [fn, *private]:
                function.location = loc
                block = function.regions[0].blocks[0]
                for v in block.arguments:
                    v.set_location(loc)
                for op in block.operations:
                    op.operation.location = loc
            require(evk_storage in ('full', 'compact'), 'expected full or compact EVK storage')
            derived = _scan(module, context, list(input_names), list(input_records), contracts,
                            list(analysis.pending.values()), allow_research, compact=evk_storage == 'compact',
                            variable=keyswitches is not None and keyswitches.selection is not None,
                            regions=regions)
            index = canonical_json(_index(derived['raw_blobs']))
            m = dict(version=1, cache_key=cache_key, context_id=context.context_id, crypto_context=context.to_dict(),
                     profile=profile.manifest(), recipes=recipes, custom_contracts=custom_contracts,
                     host_pipeline=[] if host_pipeline is None else host_pipeline, numerical_status=analysis.conclusion,
                     diagnostic=analysis.diagnostic, conditional_status=analysis.conditional_conclusion,
                     stat_index_sha256=_sha(index), **derived)
            if evk_storage == 'compact':
                m['evk_storage'] = evk_storage
            if bootstrap_plans:
                m['bootstrap'] = _bootstrap_record(fn, bootstrap_plans)
            if regions is not None:
                m['regions'] = regions
            if keyswitches is not None:
                require(bool(keyswitches.sites) == bool(derived['evks']), 'KeySwitch plan/EVK presence mismatch')
                if keyswitches.sites:
                    m['keyswitch'] = keyswitches.manifest()
                    attrs[KS_BINDING] = attr(_sha(canonical_json(m['keyswitch'])))
            _check_metadata(m)
            attrs[_BINDING] = ir.StringAttr.get(_sha(canonical_json(m)))
            with (dest / _PROGRAM).open('wb') as f:
                module.operation.write_bytecode(f)
        checked_pt = _collect(dest, m, raw_sources, staged, staged_pt)
        (dest / _INDEX).write_bytes(index)
        (dest / _MANIFEST).write_bytes(canonical_json(dict(m, program_sha256=_sha((dest / _PROGRAM).read_bytes()))))
        artifact = verify_rns_artifact(dest, allow_research=allow_research)
        # Replay above bound the ordered QP handles to the certified roots.
        # Only the just-hashed, sealed private pack has already checked every
        # payload. Shared CAS hits and external stores still require a read.
        if not checked_pt:
            verify_qp_store(artifact)
        dest.rename(root)
        return replace(artifact, root=root)
