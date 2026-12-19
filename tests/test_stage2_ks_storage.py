"""EVK source coordinates, independently of Stage 1 planning and client key generation."""
from collections import Counter
from hashlib import sha256
import json
import os
import struct
import subprocess
from types import SimpleNamespace

import pytest

from oracle import rns_math as rns
from oracle.crypto_context import CryptoContext as OracleContext
from test_m0_golden import BUILTINS, U32, U64, _evk_blob, _flatten
from test_m2_multigpu_golden import _async_hds, _decode_hcg, _m2_target
from test_stage2_multigpu import OFFLINE, _require_sm70, _verify, cubin_cache

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
N = 8
Q = (97, 113, 193, 241, 257, 337)
P = (65537, 114689, 147457)
LEVELS = tuple(Q[:i] for i in range(1, len(Q)+1))
PARTITION = ((Q[0], Q[2]), Q[4:], (Q[1], Q[3]))
# name -> stored Q count, P count, optional global chunk width. At Q4,
# two/three/large have *identical EVK types*. Two and three even share bytes.
KEYS = {'legacy': (6, 3, None), 'compact': (4, 3, None), 'two': (4, 2, 2),
        'three': (4, 2, 3), 'large': (5, 2, 3), 'one': (4, 1, 1)}
USES = [('legacy', 4), ('compact', 4), ('two', 4), ('three', 4), ('large', 4), ('two', 2), ('one', 4)]


def _context():
    from hefra.stage1._native_data import CryptoContext
    return CryptoContext(N, Q, P, LEVELS, PARTITION, security_profile='test-only-ternary')


def _storage(ctx, work, special, partition):
    info = dict(context_id=ctx.context_id, storage_Q=list(work), ordered_P=list(special),
                digit_partition=list(map(list, partition)))
    scheme = dict(info, storage_Q=list(Q), gadget='hybrid-crt-idempotent')
    digest = sha256(json.dumps(scheme, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(info, version=1, scheme_id=digest,
                digit_ids=[d for d, row in enumerate(partition) if set(work).intersection(row)])


def test_sparse_source_projection():
    from hefra.stage2._native_params import project_evk
    ctx = _context()
    # Non-nested live uses, noncontiguous physical columns and original rows.
    storage = _storage(ctx, Q[:2]+Q[4:], P[:1], (Q[:2], Q[2:4], Q[4:]))
    uses = [((Q[0], Q[4], P[0]), (0, 2)), ((Q[1], P[0]), (0,))]
    a, b, c = project_evk(ctx, 4, 3, uses, storage)
    assert (a.digits, a.basis, a.spans) == ((0,), Q[:2]+(Q[4], P[0]), ((0, 192, 0), (256, 64, 192)))
    assert not b.digits and not b.spans and b.size == 0
    assert (c.digits, c.basis, c.spans) == ((2,), uses[0][0], ((320, 64, 0), (448, 64, 64), (576, 64, 128)))
    assert project_evk(ctx, 4, 3, reversed(uses), storage) == (a, b, c)
    for bad in (dict(digit_ids=[0]), dict(digit_ids=[2, 0]), dict(storage_Q=[Q[1], Q[0], Q[4]]),
                dict(ordered_P=[P[1]]), dict(ordered_P=list(P)), dict(context_id='0'*64),
                dict(storage_Q=[Q[0], Q[4]]), dict(digit_partition=[list(Q), [Q[0]]])):
        with pytest.raises(ValueError, match='EVK|ordered P'):
            project_evk(ctx, 4, 3, uses, storage | bad)


def test_mod_up_chunks_global_catalog_before_intersection():
    from hefra.mlir import create_context, ir
    from hefra.stage2._native_kernels import _crt_indices, scratch_count
    work = (Q[0], *Q[3:])
    with create_context():
        module = ir.Module.parse(f'''!src = !rns.poly<ctx=@ctx, basis=#rns.basis<ids={list(work)}>, domain=coeff>
            !dst = !rns.poly<ctx=@ctx, basis=#rns.basis<ids={list(work+P[:1])}>, domain=coeff>
            module {{ func.func @lift(%x: !src) -> !dst {{
              %y = rns.mod_up %x {{digit_idx=2:i32, hefra.digit_width=2:i64}} : (!src) -> !dst
              return %y : !dst }} }}''')
        up = module.body.operations[0].regions[0].blocks[0].operations[0].operation
        assert _crt_indices(up, _context()) == (2, 3) and scratch_count(up, _context()) == 2
        up.attributes['digit_idx'] = ir.Attribute.parse('1:i32')
        assert _crt_indices(up, _context()) == (1,)
        up.attributes['hefra.digit_width'] = ir.Attribute.parse('0:i64')
        with pytest.raises(ValueError, match='width'):
            _crt_indices(up, _context())


def test_conflicting_source_refs():
    from hefra.stage2._native_params import ParamPlanner
    ctx = _context()
    ref = dict(key_name='ks.relin')
    compact = dict(ref, storage=_storage(ctx, Q[:4], P, PARTITION))
    for conflict in (ref, dict(ref, storage=_storage(ctx, Q, P, PARTITION))):
        artifact = SimpleNamespace(context=ctx, manifest={'evks': [compact, conflict]})
        with pytest.raises(ValueError, match='conflicting EVK storage'):
            ParamPlanner(artifact, 8, 'auto', None)


def _key(name):
    """Full synthetic NTT rows give the oracle a file-independent coordinate system."""
    _, p, width = KEYS[name]
    partition = tuple(Q[i:i+width] for i in range(0, len(Q), width)) if width else PARTITION
    ctx = OracleContext(N, Q, P[:p], LEVELS, partition)
    basis = ctx.extended_basis

    def part(d, c):
        limbs = tuple(tuple((43*d + 29*c + 11*i + 17*j*j + 5) % q for j in range(N))
                      for i, q in enumerate(basis))
        return rns.Poly(basis, limbs, 'ntt', ctx)
    return SimpleNamespace(ctx=ctx, rows=[(part(d, 0), part(d, 1)) for d in range(len(partition))])


def _oracle():
    source = rns.Poly(Q, tuple(tuple((i*35 + 23*j*j + 41) % q for j in range(N)) for i, q in enumerate(Q)))
    expected = []
    for name, k in USES:
        evk, work = _key(name), Q[:k]
        ctx = evk.ctx
        x = rns.drop_limbs(source, work)
        digits = {d: rns.ntt(rns.mod_up(x, work, d, ctx)) for d in ctx.active_digits(work)}
        outputs = rns.key_switch_inner(digits, evk, digits)
        expected.append(_flatten(rns.ntt(rns.mod_down(rns.intt(y), work, ctx)) for y in outputs))
    return [0]*(2*N*len(Q)) + _flatten([rns.ntt(source)]), tuple(expected)


def _mock_artifact(tmp_path, monkeypatch, fmt):
    """Only mock the Stage 1 handoff. Run real MLIR CSE, outlining, HAL, AOT and bundle emission."""
    from hefra.mlir import create_context, dialect_module, ir
    from hefra.stage1._native_contracts import _basis_attr
    from hefra.stage1._native_mlir import attr
    from hefra.stage2 import native
    ctx = _context()
    keys, blobs, refs = {}, {}, []
    for name, (k, _, _) in KEYS.items():
        evk = keys[name] = _key(name)
        basis = Q[:k] + evk.ctx.ordered_P
        rows = [tuple(rns.drop_limbs(x, basis) for x in evk.rows[d]) for d in evk.ctx.active_digits(Q[:k])]
        blobs[name] = _evk_blob(SimpleNamespace(rows=rows), fmt)

    def ct(basis, parts=2):
        return ir.Type.parse(f'!rns.ct<ctx=@ctx, keyset=@ks, basis={_basis_attr(basis)}, '
                             f'ncomp={parts}, domain=ntt, scale=1024.0:f64>')

    def poly(basis, domain):
        return ir.Type.parse(f'!rns.poly<ctx=@ctx, basis={_basis_attr(basis)}, domain={domain}>')

    with create_context(), ir.Location.unknown():
        func, ops = dialect_module('func'), dialect_module('rns')
        module = ir.Module.create()
        module.operation.attributes['rns.crypto_context'] = attr(ctx.to_dict())
        with ir.InsertionPoint(module.body):
            fn = func.FuncOp('mixed', ([ct(Q, 3)], [ct(Q[:k]) for _, k in USES]))
            block = fn.add_entry_block()
        with ir.InsertionPoint(block):
            high = ops.ct_unpack([poly(Q, 'ntt')]*3, block.arguments[0])[2]
            results = []
            # The last, dead switch raises the frozen coverage to Q5. CSE/DCE
            # may shrink the device view of 'large' to Q4, never the file.
            for name, k in [*USES, ('large', 5)]:
                stored, p, width = KEYS[name]
                scheme, work = keys[name].ctx, Q[:k]
                ext = work + P[:p]
                ids = list(scheme.active_digits(work))
                ref = dict(key_name=name, basis=list(ext), active_digits=ids)
                if name != 'legacy':
                    ref['storage'] = _storage(ctx, Q[:stored], P[:p], scheme.digit_partition)
                refs.append(ref)
                evk = ir.Type.parse('!rns.evk<ctx=@ctx, keyset=@ks, kind=relin, src="s^2", dst="s", '
                                    f'basis={_basis_attr(ext)}, active_digits={ids}>')
                key = ops.evk_ref(evk, name, 'relin', 's^2->s', ids, _basis_attr(ext))
                x = ops.drop_limbs(poly(work, 'ntt'), high, _basis_attr(work))
                x = ops.intt(poly(work, 'coeff'), x)
                digits = []
                for d in ids:
                    up = ops.mod_up(poly(ext, 'coeff'), x, d)
                    if width:
                        up.owner.attributes['hefra.digit_width'] = attr(width)
                    digits.append(ops.ntt(poly(ext, 'ntt'), up))
                active = ir.Attribute.parse(f'dense<{ids}> : tensor<{len(ids)}xi32>')
                parts = ops.key_switch_inner(poly(ext, 'ntt'), poly(ext, 'ntt'), digits, key, active)
                down = [ops.mod_down(poly(work, 'coeff'), ops.intt(poly(ext, 'coeff'), v)) for v in parts]
                results.append(ops.ct_pack(ct(work), [ops.ntt(poly(work, 'ntt'), v) for v in down]))
            func.ReturnOp(results[:len(USES)])
        assert module.operation.verify()
    artifact = SimpleNamespace(root=tmp_path/'mock.s1', module=module, context=ctx,
                               root_digest='0'*64, manifest=dict(version=1, imports=[], host_pipeline=None,
                                                               numerical_status='Unknown', evks=refs))
    monkeypatch.setattr(native, 'verify_stage1_artifact', lambda *args, **kwargs: artifact)
    ids = {name: sha256(data).hexdigest() for name, data in blobs.items()}
    return artifact.root, ids, blobs


def test_provision_distinguishes_live_use_from_frozen_file(tmp_path, monkeypatch):
    from hefra.stage2 import compile_stage2_cpu
    s1, ids, _ = _mock_artifact(tmp_path, monkeypatch, U32)
    requests = []

    def provision(request):
        requests.append(request)
        live, = [r for r in request['evks'] if r['key_name'] == 'large']
        frozen = [r for r in request['evk_sources'] if r['key_name'] == 'large']
        assert tuple(live['basis']) == Q[:4] + P[:2]
        assert [tuple(r['basis']) for r in frozen] == [Q[:4] + P[:2], Q[:5] + P[:2]]
        assert live['storage']['storage_Q'] == list(Q[:5])
        live['storage']['storage_Q'].clear()
        assert frozen[0]['storage']['storage_Q'] == list(Q[:5])
        frozen[0]['storage']['storage_Q'].clear()  # must not mutate ParamPlanner's copy
        return ids

    compile_stage2_cpu(s1, tmp_path/'model', residue_format=U32, evk_content_ids=provision)
    assert len(requests) == 1


@pytest.mark.parametrize('fmt', [U32, U64])
def test_mixed_cpu_sources(tmp_path, monkeypatch, fmt):
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    s1, ids, blobs = _mock_artifact(tmp_path, monkeypatch, fmt)
    store = tmp_path/'store'
    path = compile_stage2_cpu(s1, tmp_path/'mixed.hefra', residue_format=fmt, evk_content_ids=ids, param_store_dir=store)
    (store/'evk').mkdir()
    for name, digest in ids.items():
        (store/'evk'/(digest+'.bin')).write_bytes(blobs[name])
    source, expected = _oracle()
    assert expected[0] == expected[1] and expected[2] != expected[3] == expected[4]
    policy = dict(residue_format=fmt, allowlist=BUILTINS, param_store_dir=store,
                  bundle_sha256=sha256(path.read_bytes()).digest())
    actual, _, stats = run_cpu_bundle(path, source, **policy)
    assert actual == expected and stats.live_allocations == 0
    catalog = json.loads((store/'manifest.json').read_bytes())
    desc = {p['evk']['key_name']: p['descriptor'] for p in catalog['parameters']}
    assert ids['two'] == ids['three'] and desc['two']['gadget'] != desc['three']['gadget']
    assert desc['three']['gadget'] == desc['large']['gadget']
    assert desc['three']['level'] == 3 and desc['large']['level'] == 4
    assert desc['legacy']['gadget'] == 'hybrid-crt-idempotent'
    desc['two']['gadget'] = desc['legacy']['gadget']
    (store/'manifest.json').write_text(json.dumps(catalog))
    with pytest.raises(RuntimeError, match='descriptor'):
        run_cpu_bundle(path, source, **policy)


@pytest.mark.parametrize('code,output,skip', [(0, 'sm_70\nsm_80', False), (0, 'sm_75\nsm_80', True),
                                             (1, 'sm_80', False), (0, '', False), (0, 'unknown', False)])
def test_sm70_capability_probe(monkeypatch, code, output, skip):
    def probe(argv, **kwargs):
        assert argv == ['selected-nvcc', '--list-gpu-code']
        return subprocess.CompletedProcess(argv, code, output)
    monkeypatch.setenv('HEFRA_NVCC', 'selected-nvcc')
    monkeypatch.setattr(subprocess, 'run', probe)
    if skip:
        with pytest.raises(pytest.skip.Exception, match='sm_70'):
            _require_sm70()
    else:
        _require_sm70()


@OFFLINE
@pytest.mark.parametrize('sm,ranks,transport,fmt,mode', [
    (70, 1, None, U32, 'streaming'), (80, 1, None, U64, 'auto'), (70, 2, 'p2p', U64, 'streaming'),
    (80, 3, 'host_staged', U32, 'resident'), (80, 8, 'p2p', U32, 'auto')])
def test_mixed_cuda_sources(tmp_path, monkeypatch, cubin_cache, sm, ranks, transport, fmt, mode):
    if sm == 70:
        _require_sm70()
    from hefra.stage2 import compile_stage2_cuda, inspect_bundle
    s1, ids, blobs = _mock_artifact(tmp_path, monkeypatch, fmt)
    store = tmp_path/'store'
    async_mode = ranks > 1 or sm == 80
    path = compile_stage2_cuda(s1, tmp_path/'mixed.hefra', residue_format=fmt, evk_content_ids=ids, param_store_dir=store,
                               hw_query=_m2_target(tmp_path, sm, ranks, transport), cache_dir=cubin_cache,
                               async_queues=async_mode, num_slots=None if mode == 'resident' else 2,
                               parameter_residency=mode, fuse_pointwise_nvptx=False)
    image = path.read_bytes()
    _verify(image, fmt)
    report = inspect_bundle(path)
    plan, = report['plans'].values()
    entries = plan['param_index']['entries']
    parameters = json.loads((store/'manifest.json').read_bytes())['parameters']
    assert len(entries) == len(parameters) == len(KEYS)
    for record, entry in zip(parameters, entries, strict=True):
        name = record['evk']['key_name']
        evk = _key(name)
        ctx = evk.ctx
        stored = Q[:KEYS[name][0]]
        assert entry['digit_ids'] == list(ctx.active_digits(stored))
        assert entry['ordered_prime_ids'] == [(Q+P).index(q) for q in stored+ctx.ordered_P]
        assert int(entry['byte_length']) == len(blobs[name]) and entry['content_id'] == ids[name]
        work = Q[:max(k for n, k in USES if n == name)]
        spans = [entry['spans']] if ranks == 1 else entry['rank_spans']
        assert len(spans) == ranks
        for rank, slices in enumerate(spans):
            data = bytearray()
            for span in slices:
                start, size = int(span['src_byte_offset']), int(span['byte_length'])
                assert int(span['dst_byte_offset']) == len(data)
                data += blobs[name][start:start+size]
            rows = [tuple(rns.drop_limbs(x, work+ctx.ordered_P) for x in evk.rows[d])
                    for d in ctx.active_digits(work) if d % ranks == rank]
            assert data == _evk_blob(SimpleNamespace(rows=rows), fmt)
    if not async_mode:
        return
    meta = plan['metadata']
    sections = {r['id']: image[r['offset']:r['offset']+r['length']] for r in report['toc']}
    _, desc, order = _async_hds(sections[meta['dispatch_table_id']], ranks)
    sites = [desc[i] for i in order]
    switches = Counter()
    for s in sites:
        if not s.name.startswith('hefra_key_switch_inner_'):
            continue
        stride, packed, acc = struct.unpack('<4Q', s.record[-32:])[1:]
        width = int(s.name.split('_d')[1].split('_')[0]) if '_d' in s.name else 1
        for t in range(width):
            orig = (packed >> (16*t)) & 0xffff if width > 1 else packed
            switches[s.rank, stride, orig, int(acc or t > 0)] += 1
    expected, scatter, reduce = Counter(), Counter(), Counter()
    lifts, down = set(), Counter()
    for name, k in USES:
        ctx = _key(name).ctx
        digits = ctx.active_digits(Q[:k])
        p = len(ctx.ordered_P)
        stride = max(n for key, n in USES if key == name) + p
        owners = {d % ranks for d in digits}
        for rank in owners:
            for i, d in enumerate(d for d in digits if d % ranks == rank):
                expected[rank, stride, i, int(i != 0)] += 1
                lifts.add((rank, k+p, len(digits[d])))
        for rank in range(min(k, ranks)):
            down[rank, len(Q[rank:k:ranks]), p] += 2
        if len(owners) > 1:
            scatter[k, k+p, sum(1 << r for r in owners)] += 1
            reduce[2*(k+p)] += 1
    assert switches == expected

    def crt_shape(site):
        # HDS1 grid.y is the output limb count; the last constant counts CRT radices.
        return site.rank, struct.unpack_from('<I', site.record, 20)[0], struct.unpack('<Q', site.record[-8:])[0]

    # Repeated lifts may be CSE'd. Both ModDown results must still be computed on every nonempty Q shard.
    fused_down = Counter(crt_shape(s) for s in sites if s.name.startswith('hefra_ntt_crt_correct'))
    assert not fused_down or ranks == 1
    assert {crt_shape(s) for s in sites if s.name.startswith('hefra_mod_up_')} == lifts | {
        shape for shape in fused_down if shape[2] > 1}
    assert Counter(crt_shape(s) for s in sites if s.name.startswith('hefra_mod_down_')) + fused_down == down
    if ranks > 1:
        row = dict(ranks=ranks, N=N, residue_format=fmt, transport=2 if transport == 'p2p' else 1,
                   root_bytes=[int(meta['resources'][k]) for k in ('arena_bytes', 'workspace_bytes')])
        records = _decode_hcg(sections[meta['collective_table_id']], plan['collective_groups'], row)
        scatters = Counter((r.q, r.limbs, r.contributors) for r in records if r.op == 6)
        assert scatters == (scatter if transport == 'p2p' else {})
        assert Counter(r.limbs for r in records if r.op == 3) == (reduce if transport == 'host_staged' else {})
