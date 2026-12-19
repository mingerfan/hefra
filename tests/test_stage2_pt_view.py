"""PT aliases: CPU integer results and offline, post-placement CUDA wire audits."""
from collections import Counter
from hashlib import sha256
import json
import os
import struct

import pytest

from oracle import ckks
from test_m0_golden import BUILTINS, U32, U64, _flatten
from test_m2_multigpu_golden import _async_hds, _m2_calls, _m2_target, _m2_trace
from test_stage1_native import SLOTS, _catalog, _evaluate
from test_stage2_cuda import PERSISTENT, ROOT, TARGET, _hck, _wire_contract
from test_stage2_external_cuda import _read_bundle, _verify
from test_stage2_multigpu import OFFLINE, _require_sm70

pytestmark = pytest.mark.skipif(os.getenv('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def _fanout(root, fmt):
    """Two independent outlined trees capture the same PTs in opposite orders."""
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Profile, compile_stage1
    ctx, oracle = _catalog(fmt == U32)
    profile = Profile(bottom_scale=float(2**(58 if fmt == U32 else 40)))

    @fhe_func(logN=3, input_bounds={'x': .5, 'y': .5})
    def model(x: fhe.Ciphertext, y: fhe.Ciphertext):
        weights = [fhe.encode([(i+1)/64.] * 4) for i in range(8)]
        for w in weights:
            x = x + w
        for w in reversed(weights):
            y = y + w
        return x + weights[0], y - weights[-1]

    artifact = compile_stage1(model, root/'input', context=ctx, profile=profile)
    sk = ckks.keygen(oracle, 11)
    scale = ctx.ladder(profile.bottom_scale)[-1]
    inputs = [ckks.encrypt(slots, oracle.basis_at_level[-1], scale, sk, oracle, seed)
              for slots, seed in ((SLOTS, 12), (SLOTS[::-1], 13))]
    expected = tuple(_flatten(v.components) for v in _evaluate(artifact, inputs))
    return artifact, [_flatten(v.components) for v in inputs], expected


@pytest.mark.parametrize('fmt', [U32, U64])
@pytest.mark.parametrize('route', ['coeff', 'raw'])
def test_arena_closed_intervals_and_bit_exact(tmp_path, fmt, route):
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    artifact, inputs, expected = _fanout(tmp_path, fmt)
    store = tmp_path/'params'
    submissions = []
    for mode in ('off', 'arena', 'auto'):
        path = compile_stage2_cpu(artifact, tmp_path/'cpu', residue_format=fmt, encode_route=route,
                                  param_store_dir=store, ir_dump_dir=tmp_path, stage2_fusions={'pt_view': mode})
        flow = (tmp_path/'logical.flow.mlir').read_text()
        stream = (tmp_path/'logical.stream.mlir').read_text()
        assert flow.count('rns.pt_unpack') == 8 and flow.count('flow.dispatch') == 2
        assert ('rns.pt_unpack' in stream) == (mode == 'off')
        actual, _, stats = run_cpu_bundle(path, *inputs, residue_format=fmt, param_store_dir=store,
                                           allowlist=BUILTINS, bundle_sha256=sha256(path.read_bytes()).digest())
        assert actual == expected  # both components, every limb and coefficient, not approximate slots
        submissions.append(stats.dispatch_submissions)
    assert submissions[0] - 8 == submissions[1] == submissions[2]


def _audit(path, ir_dir, sm, fmt=U32, ranks=1, *, research=False):
    """Decode the emitted HCK1/HDS1, not a pre-rebind planner object or a kernel-name grep."""
    from hefra.mlir import create_context, ir
    from hefra.stage2._native_wire import features
    data, _, section, plan = _read_bundle(path)
    _verify(data, features(fmt, research=research))
    meta = plan['metadata']
    images = {}
    for eid in meta['exec_meta_ids']:
        exe = json.loads(section(eid, 'EXEC_META'))
        images[eid] = _hck(section(exe['cuda_meta_id'], 'RODATA'), sm)
    _, descriptors, order = _async_hds(section(meta['dispatch_table_id'], 'RODATA'), ranks)
    sites = []
    for index in order:
        d = descriptors[index]
        eid, ordinal, _, _, *_, shared, c, n, flags = struct.unpack_from('<14I', d.record)
        k = images[eid][ordinal]
        assert (d.name, c, n) == (k['name'], k['constants'], len(k['access'])) and shared <= k['shared']
        bindings = [struct.unpack_from('<IIQQ', d.record, 56+48*j) for j in range(n)]
        for j, (r, form, off, length) in enumerate(bindings):
            assert form == k['formats'][j] and off % k['aligns'][j] == 0 and length > 0
            if k['access'][j]:
                assert r < 2 or (r == PERSISTENT and flags & 1)
                assert all(rr != r or o+l <= off or off+length <= o for rr, _, o, l in bindings[:j])
        sites.append((d.name, bindings))
    code, him = section(meta['vm_code_id'], 'VM_CODE'), section(meta['imports_id'], 'IMPORTS')
    init, infer = [[args[:3] for op, args in _m2_calls(code, him, initializer=initial)
                    if op.startswith('param.load_slot')] for initial in (True, False)]
    permanent = {(r, s): p for r, p, s in init}
    with create_context():
        for name in ('logical.flow', 'logical.stream', 'scheduled.stream', 'scheduled.hal'):
            module = ir.Module.parse((ir_dir/(name+'.mlir')).read_text())
            assert module.operation.verify()
            if not name.startswith('scheduled'):
                continue
            fn, = module.body.operations
            covered = []
            for op in fn.regions[0].blocks[0].operations:
                a = op.attributes
                if 'hefra.first' not in a:
                    continue
                first, count = int(a['hefra.first']), int(a['hefra.count'])
                covered.extend(range(first, first+count))
                slots = sorted({r-2 for _, bs in sites[first:first+count] for r, *_ in bs if 2 <= r < PERSISTENT})
                assert list(a['hefra.read_slots']) == slots
                if not infer:
                    rank = descriptors[order[first]].rank
                    assert list(a['hefra.read_params']) == [permanent[rank, s] for s in slots]
            assert covered == [i for i, d in enumerate(order) if not descriptors[d].flags & 1]
    return sites, init, infer


def _cuda(root, artifact, sm, mode, *, route='pt', residency='resident', packed=True, ranks=1, **options):
    from hefra.stage2 import compile_stage2_cuda
    if sm == 70:
        _require_sm70()
    target = TARGET[sm] if ranks == 1 else _m2_target(root, sm, ranks, 'p2p')
    path = compile_stage2_cuda(artifact, root/'cuda', hw_query=target, async_queues=True, pack_slabs=packed,
                               encode_route=route, parameter_residency=residency, fuse_pointwise_nvptx=False,
                               param_store_dir=root/'store', ir_dump_dir=root, residue_format=U32,
                               stage2_fusions=None if mode is None else {'pt_view': mode}, **options)
    return _audit(path, root, sm, ranks=ranks)


@OFFLINE
@pytest.mark.parametrize('sm', [70, 80])
@pytest.mark.parametrize('route', ['raw', 'coeff'])
def test_cuda_arena(tmp_path, sm, route):
    s1 = tmp_path/'input'
    _m2_trace(s1, U32, overlap=True)
    for mode in ('off', 'arena', 'resident'):
        sites, *_ = _cuda(tmp_path, s1, sm, mode, route=route)
        counts = Counter(name for name, _ in sites)
        assert counts['hefra_pt_unpack_u32'] == (7 if mode == 'off' else 0)
        assert counts['hefra_coeff_to_ntt_u32'] == counts['hefra_ntt_rows_u32'] - 2 == 7


@OFFLINE
@pytest.mark.parametrize('sm', [70, 80])
@pytest.mark.parametrize('packed', [False, True])
def test_resident_slice_identity_and_flow_fanout(tmp_path, sm, packed):
    artifact, *_ = _fanout(tmp_path, U32)
    # A typed [7,8] item is 224 B, aligned to 256 B. Three items per slab,
    # including distinct offsets 256 and 512, and a short last slab.
    def compile(mode):
        return _cuda(tmp_path, artifact, sm, mode, packed=packed, slot_bytes=736)

    baseline, init, infer = compile(None)
    legacy = (tmp_path/'cuda').read_bytes()
    assert compile('off') == (baseline, init, infer) and (tmp_path/'cuda').read_bytes() == legacy
    assert compile('arena') == (baseline, init, infer)
    assert not infer and len(init) == (3 if packed else 8)
    copies = [bs[0] for name, bs in baseline if name == 'hefra_pt_unpack_u32']
    assert copies == [(2+i//3, 1, 256*(i%3), 224) if packed else (2+i, 1, 0, 224) for i in range(8)]
    expected = [*copies, copies[0], *reversed(copies), copies[-1]]
    for mode in ('resident', 'auto'):
        sites, now, loads = compile(mode)
        assert now == init and not loads
        assert [name for name, _ in sites] == [name for name, _ in baseline if name != 'hefra_pt_unpack_u32']
        assert (tmp_path/'logical.flow.mlir').read_text().count('flow.dispatch') == 2
        assert [b for _, bs in sites for b in bs if 2 <= b[0] < PERSISTENT] == expected


@OFFLINE
@pytest.mark.parametrize('sm', [70, 80])
def test_signed512_d3_qp_views(tmp_path, monkeypatch, sm):
    """Use the real three Q||P regions. Scale only the slab cap with N."""
    monkeypatch.syspath_prepend(str(ROOT))
    from hefra.stage2 import _native_params
    from test_region_c2s_exec import _ids, build_signed
    if sm == 70:
        _require_sm70()
    artifact = build_signed(tmp_path)
    assert artifact.context.N == 512
    monkeypatch.setattr(_native_params, 'SLAB_MAX_BYTES', 512 << 10)
    options = dict(evk_content_ids=_ids, allow_research=True)
    legacy, init, infer = _cuda(tmp_path, artifact, sm, 'off', **options)
    sites, now, loads = _cuda(tmp_path, artifact, sm, 'resident', **options)
    assert init == now and not infer and not loads
    copies = [bs[0] for name, bs in legacy if name == 'hefra_pt_unpack_u32']
    assert len(copies) == len(set(copies)) == 357 and len({b[0] for b in copies}) == 49
    assert sum(bool(b[2]) for b in copies) == 308
    assert [name for name, _ in sites] == [name for name, _ in legacy if name != 'hefra_pt_unpack_u32']
    reads = Counter(b for name, bs in sites if name != 'hefra_key_switch_inner_u32'
                    for b in bs if 2 <= b[0] < PERSISTENT)
    assert set(reads) == set(copies)
    assert Counter(reads.values()) == {1: 20, 2: 334, 4: 1, 8: 1, 16: 1}
    assert {b[3] for b in reads} >= {rows*512*4 for rows in (52, 53, 54)}


@OFFLINE
def test_streaming_and_auto_placement_are_not_logical_residency(tmp_path):
    artifact, *_ = _fanout(tmp_path, U32)
    for residency, mode in [('streaming', 'auto'), ('auto', 'resident'), ('auto', 'auto')]:
        opts = dict(residency=residency, num_slots=1, slot_bytes=736)
        baseline = _cuda(tmp_path, artifact, 80, 'off', **opts)
        sites, init, infer = _cuda(tmp_path, artifact, 80, mode, **opts)
        assert (sites, init, infer) == baseline and not init
        assert infer == [(0, p, 0) for p in range(3)]
        assert sum(name == 'hefra_pt_unpack_u32' for name, _ in sites) == 8
    # Mixed placement may forward only the initializer's actual occupant.
    sites, init, infer = _cuda(tmp_path, artifact, 80, 'resident', residency='auto', num_slots=2, slot_bytes=736)
    (_, _, fixed), = init
    assert infer and all(s != fixed for _, _, s in infer)
    for name, bindings in sites:
        for r, *_ in bindings:
            if 2 <= r < PERSISTENT:
                assert (r == fixed+2) == (name != 'hefra_pt_unpack_u32')


def test_madd_simultaneous_slices_and_missing_reader():
    from hefra.stage2._native_async_schedule import schedule
    from hefra.stage2._native_cuda_kernels import Launch
    from test_stage2_async_stream import params, target
    mods = (PERSISTENT, 0, 0, 16)
    inputs = ((2, 1, 0, 32), (2, 1, 64, 32), (3, 1, 64, 32))
    arena = tuple((0, 1, k*32, 32) for k in range(4))

    def launch(name, spans, readers=0):
        site = Launch(0, name, (1, 1, 1), (256, 1, 1), 0, spans, (0,)*(len(spans)-1)+(1,),
                      (4,)*len(spans), (8,), pt_readers=readers)
        return [('launch', 0, site)]

    groups = [launch('hefra_pt_unpack_u32', (src, mods, dst), 1) for src, dst in zip(inputs, arena)]
    groups.append(launch('hefra_poly_madd_u32', (*arena[:3], mods, arena[3])))
    # Physical slots intentionally differ from the parameter ordinals.
    mappings = [{1: 0}, {1: 0}, {0: 1}, {}]
    options = dict(target=target(), parameters=params(2, 96), caps=[96, 96], hcg=[],
                   initialized={(0, 0): 1, (0, 1): 0})
    tasks, _, sites, _ = schedule(groups, [], mappings, **options)
    assert len(sites) == len(tasks) == 1 and sites[0][1].bindings == (*inputs, mods, arena[3])
    assert tasks[0].slots == {0: 1, 1: 0}
    with pytest.raises(ValueError, match='missing resident plaintext readers'):
        schedule(groups[:-1], [], mappings[:-1], **options)


@OFFLINE
def test_sole_mount_logical_view_single_queue_and_ranked(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Profile, compile_stage1
    from hefra.stage2 import compile_stage2_cuda
    ctx, _ = _catalog(True)

    @fhe_func(logN=3, input_bounds={'x': .5})
    def model(x: fhe.Ciphertext):
        return x * .25

    artifact = compile_stage1(model, tmp_path/'input', context=ctx, profile=Profile(bottom_scale=2.**58))
    path = compile_stage2_cuda(artifact, tmp_path/'v2', hw_query=TARGET[80], residue_format=U32,
                               async_queues=False, parameter_residency='auto', num_slots=1,
                               stage2_fusions={'pt_view': 'resident'}, fuse_pointwise_nvptx=False)
    _, _, _, sync = _wire_contract(path, 80, U32)
    assert [name for name, _, _, bs in sync if any(r == 2 for r, *_ in bs)] == ['hefra_poly_mul_u32'] * 2
    sites, init, infer = _cuda(tmp_path, artifact, 80, 'resident', ranks=2, num_slots=1)
    assert 'rns.pt_unpack' not in (tmp_path/'logical.stream.mlir').read_text()
    assert len(init) == 2 and not infer
    # Seven rows, rank 0 then rank 1 in the raw cyclic mount, read by both components.
    assert Counter(b for name, bs in sites for b in bs if b[0] == 2) == {(2, 1, 0, 128): 2, (2, 1, 128, 96): 2}


def test_same_width_pt_ref_must_actually_be_canonical(tmp_path):
    from types import SimpleNamespace
    from hefra.mlir import create_context, ir
    from hefra.stage2._native_params import ParamPlanner
    from hefra.stage2._native_stream import _canonical_pt
    ctx, _ = _catalog(True)
    artifact = SimpleNamespace(root=tmp_path, context=ctx, manifest={'crypto_context': ctx.to_dict()})
    params = ParamPlanner(artifact, 4, 'pt', None)
    (tmp_path/'pt').mkdir()
    basis = ctx.basis_at_level[0]
    with create_context(), ir.Location.unknown():
        ty = ir.Type.parse(f'!rns.pt<ctx=@ctx0, basis=#rns.basis<ids={list(basis)}>, domain=ntt, scale=1.0:f64>')
        for delta in (0, 1):
            data = b''.join(struct.pack('<8I', *([0, 1, q//2, q-1+delta]*2)) for q in basis)
            key = sha256(data).hexdigest()
            (tmp_path/'pt'/(key+'.bin')).write_bytes(data)
            op = ir.Operation.create('rns.pt_ref', results=[ty], attributes={
                'pt_id': ir.StringAttr.get('weight'), 'sha256': ir.StringAttr.get(key),
                'byte_len': ir.IntegerAttr.get(ir.IntegerType.get_signless(64), len(data))})
            index = params.external(op)
            assert _canonical_pt(op.result, params, index) == (delta == 0)
            params.parameters[index]['descriptor']['ordered_prime_ids'].reverse()
            assert not _canonical_pt(op.result, params, index)


@OFFLINE
def test_ranked_slot_views_conservatively_materialize(tmp_path):
    s1 = tmp_path/'input'
    _m2_trace(s1, U32, overlap=True)
    legacy = _cuda(tmp_path, s1, 80, 'off', ranks=2)
    assert _cuda(tmp_path, s1, 80, 'resident', ranks=2) == legacy
    assert sum(name == 'hefra_pt_unpack_u32' for name, _ in legacy[0]) == 14


@OFFLINE
def test_buffer_call_borrows_only_materialized_arena(tmp_path):
    from test_stage2_sideway import _compile, _plain_graph
    ctx, _ = _catalog()
    model, contract = _plain_graph(ctx, reuse_slot=True)
    path, hosts = _compile(tmp_path, model, ctx, [contract], None, cuda=True, hw_query=TARGET[80],
                           encode_route='pt', parameter_residency='resident', pack_slabs=True,
                           fuse_pointwise_nvptx=False, stage2_fusions={'pt_view': 'resident'})
    sites, init, infer = _audit(path, tmp_path/'ir', 80, U64, research=True)
    assert len(hosts) == 2 and len(init) == 1 and not infer
    copies = [bs for name, bs in sites if name == 'hefra_pt_unpack_u64']
    # Each original PT also feeds ordinary arithmetic, which *can* read the
    # slot. Each callback-produced PT is untrusted and still needs unpack.
    assert len(copies) == 4 and sum(bs[0][0] == 0 for bs in copies) == 2
    borrowed = [bs for bs in copies if bs[0][0] == 2]
    assert [bs[0] for bs in borrowed] == [(2, 2, 0, 192), (2, 2, 192, 192)]
    assert [bs[-1] for bs in borrowed] == [(0, 2, int(s['inputs'][2]['offset']), 192) for s in hosts]
    assert [b for name, bs in sites if name == 'hefra_poly_add_u64' for b in bs if b[0] == 2] == [
        bs[0] for bs in borrowed]
