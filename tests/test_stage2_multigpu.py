"""S3c acceptance: placement, real offline CUDA bundles, and opt-in execution.

HEFRA_TEST_NATIVE=1 with nvcc (or HEFRA_NVCC) exercises emission and native
bundle verification; it needs no CUDA driver. HEFRA_TEST_CUDA_STAGE2=1 runs
async execution on a V100 or A800 and the 2/3-rank matrix when enough
matching V100s are visible. Execution requires a
standalone CUDA HEFRA_RUNTIME_LIB. No driver calls during collection.
"""
from array import array
from collections import Counter
import ctypes as ct
from dataclasses import dataclass
from hashlib import sha256
import math
import os
from pathlib import Path
import shutil
import struct
import sys

import pytest

from hefra.hw import HwQuery
from oracle.crypto_context import CryptoContext as OracleContext
from test_m0_golden import BUILTINS, U32, U64, WEIGHTS, _catalog, _divisor, _evk_blob, _flatten
from test_stage2_cuda import GPU, ROOT, TARGET, _vm_functions, gpu


MESHES = [(r, t) for r in (2, 3) for t in ('p2p', 'host_staged')]
OFFLINE = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1' or
                             not shutil.which(os.environ.get('HEFRA_NVCC', 'nvcc')),
                             reason='requires HEFRA_TEST_NATIVE=1 and real offline nvcc')


def _mesh(ranks, transport):
    suffix = '_staged' if transport == 'host_staged' else ''
    return ROOT / 'targets' / f'{ranks}x_v100_pcie{suffix}.toml'


@pytest.fixture
def select(monkeypatch):
    from hefra.stage2._native_hw import select_target
    # Same query interface as the native snapshot, no DSO required.
    monkeypatch.setattr(HwQuery, 'to_native', lambda self: self)
    ctx = OracleContext(*_catalog(U32))
    return lambda path, **kw: select_target(path, ctx, 4, **kw)


@pytest.mark.parametrize('ranks,transport', [*MESHES, (4, 'p2p')])
def test_select_domain(select, ranks, transport):
    path = _mesh(ranks, transport)
    target = select(path)
    assert target == select(path, backend='cuda', collective_domain='gpu_mesh')
    assert (target.device, target.backend, target.sm, target.width) == ('gpu0', 'cuda', 70, 4)
    assert target.devices == tuple(f'gpu{i}' for i in range(ranks))
    assert (target.domain_id, target.transport, target.limits.queues) == ('gpu_mesh', transport, 3)


def test_explicit_domain_order(select, tmp_path):
    path = tmp_path / 'ordered.toml'
    path.write_text(_mesh(2, 'p2p').read_text().replace('["gpu0", "gpu1"]', '["gpu1", "gpu0"]'))
    assert select(path, collective_domain='gpu_mesh').devices == ('gpu1', 'gpu0')


@pytest.mark.parametrize('invalid,match', [
    ('nccl', '(?i)nccl'), ('no_peer', 'peer_access'), ('no_host_link', 'missing directed link'),
    ('no_host', 'host CPU'), ('no_domain', 'collective domain'), ('unknown_domain', 'collective domain'),
])
def test_reject_illegal_domain(select, tmp_path, invalid, match):
    text = _mesh(2, 'p2p').read_text()
    # Remove entire TOML records rather than passing dangling IDs that would
    # fail schema loading and never reach Stage 2 selection.
    blocks = text.strip().split('\n\n')
    if invalid == 'nccl':
        text = text.replace('transport = "p2p"', 'transport = "nccl"')
    elif invalid == 'no_peer':
        text = text.replace('peer_access = true', 'peer_access = false', 1)
    elif invalid == 'no_host_link':
        text = '\n\n'.join(b for b in blocks if 'src = "cpu"\ndst = "gpu1"' not in b)
    elif invalid == 'no_host':
        text = '\n\n'.join(b for b in blocks if '"cpu"' not in b)
    elif invalid == 'no_domain':
        text = '\n\n'.join(b for b in blocks if '[[collective_domains]]' not in b)
    path = tmp_path / 'invalid.toml'
    path.write_text(text)
    with pytest.raises(ValueError, match=match):
        select(path, backend='cuda', collective_domain='absent' if invalid == 'unknown_domain' else None)


def test_explicit_device_is_single_gpu(select):
    two = _mesh(2, 'p2p')
    device = select(two, device='gpu1')
    assert (device.devices, device.transport, device.domain_id) == (('gpu1',), None, None)
    with pytest.raises(ValueError, match='collective'):
        select(two, device='gpu1', collective_domain='gpu_mesh')


@pytest.mark.parametrize('transport', ['pcie', 'nvlink'])
def test_reject_noncollective_transport(select, tmp_path, transport):
    p = tmp_path/'transport.toml'
    p.write_text(_mesh(2, 'p2p').read_text().replace('transport = "p2p"', f'transport = "{transport}"'))
    with pytest.raises(ValueError, match='transport'):
        select(p)


def test_ambiguous_domain(select, tmp_path):
    p = tmp_path/'ambiguous.toml'
    text = _mesh(2, 'p2p').read_text()
    p.write_text(text + '\n[[collective_domains]]\nid = "other"\nordered_members = ["gpu1", "gpu0"]\n'
                 'transport = "host_staged"\n')
    with pytest.raises(ValueError, match='unique collective domain'):
        select(p)
    assert select(p, collective_domain='other').devices == ('gpu1', 'gpu0')


@pytest.mark.parametrize('limbs,ranks', [(1, 3), (5, 3), (7, 2)])
def test_padded_views_preserve_component_stride(limbs, ranks):
    from hefra.stage2._native_runtime import _ShardLayout
    n, comps = 8, 3
    flat = array('Q', range(1, 1 + n*limbs*comps))
    layout = _ShardLayout(len(flat), comps, n, ranks)
    parts = layout.split(flat)
    padded = (limbs + ranks - 1)//ranks
    for r, part in enumerate(parts):
        assert len(part) == comps*padded*n
        for c in range(comps):
            expected = [x for k in range(r, limbs, ranks) for x in flat[(c*limbs+k)*n:(c*limbs+k+1)*n]]
            assert list(part[c*padded*n:(c+1)*padded*n]) == expected + [0]*(padded*n-len(expected))
    assert layout.join(parts) == list(flat)


def test_prefetch_waits_only_on_the_previous_reader():
    from types import SimpleNamespace
    from hefra.stage2._native_multigpu import schedule_async
    t = SimpleNamespace(limits=SimpleNamespace(shared_mem_per_block=0))
    def reads(slot):
        return [('launch', r, SimpleNamespace(bindings=[(2+slot, 2, 0, 64)], shared=0)) for r in (0, 1)]
    # Read A in slot 0; load B into free slot 1; read A again; only now
    # may the copy queue overwrite slot 0 with C. Both ranks must signal.
    _, _, cmds = schedule_async([reads(0), reads(1), reads(0), reads(0)], [],
                                 [{10: 0}, {11: 1}, {10: 0}, {12: 0}], t)
    dispatch = [i for i, c in enumerate(cmds) if c[0] == 'hal.dispatch_range_async']
    loads = [(i, c) for i, c in enumerate(cmds) if c[0] == 'param.load_slot_async']
    assert len(dispatch) == 3 and len(loads) == 6
    for i, (_, rank, param, slot, wait, sig) in loads:
        assert sig and rank in (0, 1)
        if param == 11:
            assert dispatch[0] < i < dispatch[1] and slot == 1 and wait == 0
        elif param == 12:
            assert dispatch[1] < i < dispatch[2] and slot == 0 and wait == 1
    assert not any(c[0] == 'hal.fence_await' for c in cmds)
    assert ('hal.fence_join', 1, 1, 4) in cmds  # compute waits for both ranks' B load


@pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native Stage 1 artifact')
def test_param_copy_queue_rejects_invalid_targets(tmp_path):
    from hefra.stage2 import compile_stage2
    from test_m2_multigpu_golden import _m2_trace
    s1, out = tmp_path / 'm.s1', tmp_path / 'm.hefra'
    _m2_trace(s1, U64, overlap=True)
    for kwargs in (dict(backend='cpu', param_copy_queue=0),
                   dict(hw_query=_mesh(2, 'p2p'), param_copy_queue=1),
                   dict(hw_query=TARGET[70], async_queues=False, param_copy_queue=0),
                   *(dict(hw_query=TARGET[70], param_copy_queue=q) for q in (-1, True, 3))):
        with pytest.raises(ValueError, match='param_copy_queue'):
            compile_stage2(s1, out, **kwargs)
        assert not out.exists()


def test_async_builtin_policies():
    from hefra.stage2 import CUDA_ASYNC_BUILTINS, MULTIGPU_BUILTINS
    # These are caller-supplied allowlists. In particular a single-rank
    # approval must not implicitly grant the collective builtin.
    assert isinstance(CUDA_ASYNC_BUILTINS, tuple) and isinstance(MULTIGPU_BUILTINS, tuple)
    assert 'hal.collective_async' not in CUDA_ASYNC_BUILTINS
    assert set(MULTIGPU_BUILTINS) == {*CUDA_ASYNC_BUILTINS, 'hal.collective_async'}
    assert {'hal.dispatch_range_async', 'param.load_slot_async', 'hal.upload_rank',
            'hal.download_like_rank'} <= set(CUDA_ASYNC_BUILTINS)


@pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires Stage 2 parameter planner')
def test_slab_item_order_alignment_and_capacity(tmp_path):
    from types import SimpleNamespace
    from hefra.stage2._native_params import ParamPlanner
    ctx = SimpleNamespace(N=8, working_prime_universe=(97, 113, 193), ordered_P=(), context_id='ctx')
    store = tmp_path/'store'
    p = ParamPlanner(SimpleNamespace(context=ctx, root=tmp_path/'artifact'), 4, 'auto', store, slot_bytes=160)
    def add(scope, data, desc):
        return p._add(scope, sha256(data).hexdigest(), len(data), desc, data)
    rows = [bytes([k])*32 for k in (1, 2, 3)]
    pt = add('pt', b''.join(rows), {'ordered_prime_ids': [0, 1, 2]})
    raw = add('raw', struct.pack('<d', .5), {'dtype': 'f64_le', 'shape': [1]})
    coeff = add('coeff', bytes(64), {})
    # First-use order differs from discovery order. PT would cross 160 B
    # in the first slab; the final coeff also needs a fresh aligned slot.
    order, slices = p.finalize_cuda([raw, pt, raw, coeff], 3, True)
    assert len(p.parameters) == 3 and [order[i] for i in (raw, pt, coeff)] == [0, 1, 2]
    assert slices[pt] == [(0, 32), (64, 32), (128, 32)] and slices[raw] == [(0, 8)]*3
    p.publish()
    blobs = []
    for rec in p.parameters:
        assert rec['scope'] == 'raw' and rec['descriptor'] == {} and rec['byte_length'] <= 160
        data = (store/'raw'/(rec['key']+'.bin')).read_bytes()
        assert sha256(data).hexdigest() == rec['key'] and len(data) == rec['byte_length']
        blobs.append(data)
    assert blobs[1] == rows[0] + bytes(32) + rows[1] + bytes(32) + rows[2]


def _verify(image, fmt):
    """Use the native CPU runtime verifier, NOT a session_open or a driver probe."""
    from hefra.stage2 import _native_runtime as rt
    lib, handle = rt._library(), rt._Handle()
    try:
        rt._check(lib.hefra_bundle_verify(rt._byte_ptr(image), len(image), rt.wire.features(fmt),
                                          ct.byref(handle)), 'hefra_bundle_verify')
        assert handle
    finally:
        if handle:
            lib.hefra_bundle_destroy(handle)


def _vm_counts(code, him):
    """Count real instructions and import *calls*, not import declarations or code bytes."""
    assert him[:4] == b'HIM1'
    imports, off = [], 5
    for _ in range(him[4]):
        length = him[off]
        name = him[off+1:off+1+length].decode('ascii')
        off += 1 + length
        ni, nr, oi, ore = him[off:off+4]
        imports.append((name, ni + nr + oi + ore))
        off += 4 + nr + ore  # signature and reference tags
        for _ in range(nr + ore):  # dtype, ndim and i64 dimensions
            off += 2 + 8 * him[off+1]
    assert off == len(him)
    functions, init = _vm_functions(code)
    assert len(functions) == 2 and init in (0, 1)
    assert functions[init][:2] == (0, (0, 0, 0, 0)) and functions[1-init][0] == 1
    count, calls = 0, Counter()
    for _, (_, _, oi, ore), body in functions:
        pc = 0
        while pc < len(body):
            opcode = body[pc]
            if opcode == 15:  # CALL_IMPORT: ordinal, registers per HIM1 signature
                name, regs = imports[body[pc+1]]
                calls[name] += 1
                pc += 2 + regs
            elif opcode == 1:  # CONST_I64
                pc += 10
            elif opcode == 9:  # RELEASE
                pc += 2
            else:
                assert opcode == 16  # RETURN with the function's result registers
                pc += 1 + oi + ore
                assert pc == len(body)
            count += 1
        assert pc == len(body)
    return count, calls


def _collective_ops(data, ranks, groups):
    assert struct.unpack_from('<4sIII', data) == (b'HCG1', 1, 0, groups)
    off, ops = 16, set()
    for _ in range(groups):
        op, root, limbs, reserved, coeffs = struct.unpack_from('<4IQ', data, off)
        assert root < ranks and limbs and not reserved and coeffs
        ops.add(op)
        off += 24 + (8*limbs if op == 3 else 0) + 24*ranks
    assert off == len(data)
    return ops


def _check_small_sites(data, count, fmt, ranks):
    off, compute_ranks, kernels = 24, set(), set()
    for _ in range(count):
        rank, queue = struct.unpack_from('<II', data, off + 8)
        constants, bindings, flags = struct.unpack_from('<III', data, off + 44)
        assert rank < ranks and queue == 0
        assert not constants or flags & 2  # no HVM1 dynamic constant traffic
        off += 56 + 48*bindings
        length = data[off]
        if not flags & 1:  # inference, not just an initializer replicated to idle ranks
            kernels.add(data[off+1:off+1+length].decode('ascii'))
            compute_ranks.add(rank)
        off += 1 + length + (8*constants if flags & 2 else 0)
    assert off == len(data) and compute_ranks == set(range(ranks))
    suffix = 'u32' if fmt == U32 else 'u64'
    assert {f'hefra_{name}_{suffix}' for name in ('key_switch_inner', 'mod_up', 'intt_rows', 'ntt_rows')} <= kernels
    assert any('mod_down' in name for name in kernels)
    assert f"hefra_rescale_{'basis' if fmt == U32 else 'last'}_{suffix}" in kernels


def _audit(path, fmt, sm, ranks, transport, *, small=True):
    from hefra.stage2 import CUDA_ASYNC_BUILTINS, MULTIGPU_BUILTINS, inspect_bundle
    image = path.read_bytes()
    _verify(image, fmt)
    report = inspect_bundle(path)
    plan, = report['plans'].values()
    meta = plan['metadata']
    sections = {row['id']: row for row in report['toc']}

    def section(key):
        row = sections[meta[key]]
        return image[row['offset']:row['offset']+row['length']]

    res = meta['resources']
    assert (res['device_kind'], res['target_sm'], res['queue_count'], meta['residue_format']) == ('cuda', sm, 3, fmt)
    kinds = {s['kind'] for s in sections.values()}
    assert 'CUDA_CUBIN' in kinds and 'CPU_ELF' not in kinds
    assert (plan['vm_format'], plan['dispatch_format'], plan['dispatch_version']) == ('HVM1', 'HDS1', 3)
    assert (plan['logical_ranks'], plan['transport']) == (list(range(ranks)), transport)
    count = plan['dispatch_sites']
    hds = section('dispatch_table_id')
    assert struct.unpack_from('<4sIIIQ', hds) == (b'HDS1', 3, 0, count, 0)
    assert 0 < count <= 262144
    if small:
        _check_small_sites(hds, count, fmt, ranks)
    insns, calls = _vm_counts(section('vm_code_id'), section('imports_id'))
    assert 0 < insns <= 8192
    load = 'param.load_slot_async_on' if ranks == 1 else 'param.load_slot_async'
    assert calls['hal.dispatch_range_async'] and calls[load]
    assert calls['hal.upload_rank'] == calls['hal.download_like_rank'] == ranks
    if ranks == 1:
        assert calls.keys() <= set(CUDA_ASYNC_BUILTINS)
        assert (plan['collective_format'], plan['collective_groups']) == (None, 0)
        assert 'collective_table_id' not in meta
    else:
        assert calls.keys() <= set(MULTIGPU_BUILTINS) and calls['hal.collective_async']
        assert plan['collective_format'] == 'HCG1' and plan['collective_groups'] > 0
        # A broadcast (rescale), gather and exact modular reduction (full EVK
        # switch); a mere replicated single-device plan cannot pass.
        assert _collective_ops(section('collective_table_id'), ranks, plan['collective_groups']) == {1, 2, 3}
    params = plan['param_index']['entries']
    scopes = {p['scope'] for p in params}
    assert 'evk' in scopes and scopes & {'raw', 'coeff', 'pt'}
    return count, insns, calls, params


@dataclass
class Weighted:
    fmt: str
    s1: Path
    ids: dict
    mounts: dict
    inputs: list
    expected: list


@pytest.fixture(scope='module', params=[U32, U64], ids=['u32', 'u64'])
def weighted(request, tmp_path_factory):
    # Consume two complete levels so even a two-rank u64 plan ends with
    # an empty shard. Independent non-diagonal relin and rotation keys.
    from dataclasses import replace
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1.native import CryptoContext, Profile, compile_stage1
    from oracle import ckks
    from oracle.rns_math import poly_add
    fmt = request.param
    root = tmp_path_factory.mktemp('weighted')
    s1 = root/'program.s1'
    fields = _catalog(fmt)
    ctx = OracleContext(*fields)
    levels = ctx.basis_at_level
    bottom = _divisor(levels, 1)

    @fhe_func(logN=3, input_bounds={'x': .5})
    def circuit(x: fhe.Ciphertext):
        mask = fhe.const_raw('mask', data=struct.pack('<4d', *WEIGHTS), shape=(4,))
        return fhe.add_plain(fhe.mul_plain(fhe.rotate(x**2, -1), mask), mask)

    native_ctx = CryptoContext(*fields, 'dual' if fmt == U32 else 'single', 'test-only-ternary')
    compile_stage1(circuit, s1, context=native_ctx, profile=Profile(bottom_scale=bottom))
    sk = ckks.keygen(ctx, 17)
    scale = math.sqrt(_divisor(levels, 2) * math.sqrt(_divisor(levels, 1)*bottom))
    x = ckks.encrypt((-.25+.0625j, .125j, -.1875j, .0625-.125j), levels[2], scale, sk, ctx, 23)
    relin, rot = ckks.evk_gen_relin(sk, ctx, 31), ckks.evk_gen_rot(-1, sk, ctx, 37)
    z = ckks.rotate(ckks.rescale_next(ckks.relin(ckks.mul(x, x), relin)), -1, rot)
    scale = _divisor(levels, 1)*bottom/z.scale
    z = ckks.rescale_next(ckks.mul_plain(z, ckks.encode_pt(WEIGHTS, z.basis, scale, ctx=ctx), scale))
    bias = ckks.encode_pt(WEIGHTS, z.basis, z.scale, ctx=ctx)
    result = replace(z, components=(poly_add(z.components[0], bias), z.components[1]))
    inputs, expected = [_flatten(x.components)], _flatten(result.components)
    ids, mounts = {}, {}
    for key in (relin, rot):
        blob = _evk_blob(key, fmt)  # independent, full [digit, Q||P, b/a, N] keys
        digest = sha256(blob).hexdigest()
        ids[f'ks0.{key.kind}' + (f'.{key.galois_elt}' if key.galois_elt is not None else '')] = digest
        file = mounts['evk', digest] = root / digest
        file.write_bytes(blob)
    return Weighted(fmt, s1, ids, mounts, inputs, expected)


@pytest.fixture(scope='module')
def cubin_cache(tmp_path_factory):
    # Compile each target SM with the real toolkit; reuse only across these tests.
    return tmp_path_factory.mktemp('cubin-cache')


def _compile_weighted(w, root, cache, sm, ranks, transport, *, fuse=True, route='pt', slots=None):
    from hefra.stage2 import compile_stage2
    target = TARGET[sm] if ranks == 1 else _mesh(ranks, transport)
    return compile_stage2(w.s1, root/'gpu.hefra', hw_query=target, residue_format=w.fmt,
                          async_queues=True if ranks == 1 else None, pack_slabs=True,
                          encode_route=route, evk_content_ids=w.ids, param_store_dir=root/'params', cache_dir=cache,
                          num_slots=slots, fuse_pointwise_nvptx=fuse)


@OFFLINE
@pytest.mark.parametrize('ranks,transport', [(1, None), *MESHES])
def test_offline_async_bundle(tmp_path, monkeypatch, weighted, cubin_cache, ranks, transport):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.setitem(sys.modules, 'hefra.runtime_bridge', None)  # any attempted import fails
    sm = 80 if ranks == 1 else 70
    path = _compile_weighted(weighted, tmp_path, cubin_cache, sm, ranks, transport)
    _audit(path, weighted.fmt, sm, ranks, transport)


@OFFLINE
@pytest.mark.parametrize('name,ranks', [('b1', 1), ('b1', 2), ('stage3b', 2)])
def test_full_n32768_scaling(tmp_path, cubin_cache, name, ranks):
    from benchmarks._native_dsl_engine import compile_benchmark_stage1
    from hefra.stage2 import compile_stage2
    slots = 16384
    if name == 'b1':
        from benchmarks.bsgs_conv_block.model import seeded_fixture
        fn, *_ = seeded_fixture((16, 32, 32), slots, degree=7)
    else:
        from benchmarks.resnet20_staged.resnet20_arch import seeded_resnet20
        fn, = (s for s in seeded_resnet20().compile(slots) if s.name == 'stage3b')
    s1 = tmp_path/'model.s1'
    artifact, ctx, _, trace = compile_benchmark_stage1(fn, s1, slots=slots, depth=fn.depth, name=name)
    assert ctx.N == 32768 and trace['plaintext_count'] >= (140 if name == 'b1' else 4500)
    # Offline compilation takes identities, never key payloads. Unique IDs
    # prevent distinct rotations from accidentally sharing a mount.
    ids = {k['key_name']: sha256(k['key_name'].encode()).hexdigest() for k in artifact.manifest['evks']}
    del artifact, fn
    sm, transport = (80, None) if ranks == 1 else (70, 'p2p')
    path = compile_stage2(s1, tmp_path/'full.hefra', hw_query=TARGET[sm] if ranks == 1 else _mesh(ranks, transport),
                          residue_format=U64, evk_content_ids=ids,  # auto-select both v3 and slabs
                          cache_dir=cubin_cache, param_store_dir=tmp_path/'params')
    sites, insns, calls, entries = _audit(path, U64, sm, ranks, transport, small=False)
    slabs = [p for p in entries if p['scope'] != 'evk']
    assert slabs and all(0 < int(p['byte_length']) <= 64 << 20 for p in slabs)
    assert len(slabs) <= (4 if name == 'b1' else 64)
    assert sites > (1000 if name == 'b1' else 16384)
    assert calls['hal.dispatch_range_async'] < sites and insns < 6500 and sites < 65536
    assert all(p['scope'] == 'raw' and 'dtype' not in p and 'shape' not in p for p in slabs)
    print(f'{name}, {ranks} ranks: {sites} HDS1 sites, {insns} HVM1 instructions, {len(slabs)} plaintext mounts')


@pytest.fixture(scope='module')
def cpu_words(weighted, tmp_path_factory):
    from hefra.stage2 import compile_stage2, run_cpu_bundle
    root = tmp_path_factory.mktemp('cpu-reference')
    store = root/'params'
    path = compile_stage2(weighted.s1, root/'cpu.hefra', backend='cpu', residue_format=weighted.fmt,
                          evk_content_ids=weighted.ids, encode_route='pt', param_store_dir=store)
    words, _, _ = run_cpu_bundle(path, *weighted.inputs, residue_format=weighted.fmt, allowlist=BUILTINS,
                                 bundle_sha256=sha256(path.read_bytes()).digest(), output_words=len(weighted.expected),
                                 mounts=weighted.mounts, param_store_dir=store)
    assert words == weighted.expected
    return words


def _run_gpu(w, reference, root, cache, sm, ranks, transport, uuids=None, *, fuse=True):
    from hefra.stage2 import CUDA_ASYNC_BUILTINS, MULTIGPU_BUILTINS, run_multigpu_bundle
    path = _compile_weighted(w, root, cache, sm, ranks, transport, fuse=fuse)
    sites, _, calls, _ = _audit(path, w.fmt, sm, ranks, transport)
    words, stats = run_multigpu_bundle(path, *w.inputs, cuda_uuids=uuids, residue_format=w.fmt,
                                       allowlist=CUDA_ASYNC_BUILTINS if ranks == 1 else MULTIGPU_BUILTINS,
                                       bundle_sha256=sha256(path.read_bytes()).digest(), output_words=len(w.expected),
                                       mounts=w.mounts, param_store_dir=root/'params', poly_degree=8)
    assert words == reference == w.expected  # exact residue, limb, component and coefficient order
    assert stats.device_kind == 2 and stats.invocations_completed == 1
    assert (stats.rank_count, stats.transport) == (ranks, {None: 0, 'host_staged': 1, 'p2p': 2}[transport])
    load = 'param.load_slot_async_on' if ranks == 1 else 'param.load_slot_async'
    assert (stats.dispatch_submissions, stats.parameter_loads) == (sites, calls[load])
    assert min(stats.reserved_vram_bytes, stats.h2d_bytes, stats.d2h_bytes, stats.file_bytes_read) > 0
    assert stats.current_vram_bytes == stats.live_allocations == stats.validation_bytes_read == 0
    assert stats.collective_cpu_copy_bytes == 0
    assert (stats.collective_p2p_bytes > 0) == (transport == 'p2p')
    assert (stats.collective_local_d2d_bytes > 0) == (transport == 'p2p')
    assert (stats.collective_d2h_bytes > 0) == (transport == 'host_staged')
    assert (stats.collective_h2d_bytes > 0) == (transport == 'host_staged')


@GPU
@pytest.mark.parametrize('fuse', [False, True])
def test_single_gpu_async(tmp_path, gpu, weighted, cpu_words, cubin_cache, fuse):
    sm, uuid = gpu
    _run_gpu(weighted, cpu_words, tmp_path, cubin_cache, sm, 1, None, (uuid,), fuse=fuse)


@GPU
@pytest.mark.parametrize('ranks,transport', MESHES)
def test_multigpu_oracle(tmp_path, weighted, cpu_words, cubin_cache, ranks, transport):
    from hefra.stage2._native_runtime import _discover_cuda_uuids
    try:
        uuids = _discover_cuda_uuids(70, ranks)
    except RuntimeError as error:
        if 'visible CUDA device(s)' not in str(error):
            raise
        pytest.skip(str(error))
    _run_gpu(weighted, cpu_words, tmp_path, cubin_cache, 70, ranks, transport, uuids)
