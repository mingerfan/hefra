"""S3c acceptance: placement, real offline CUDA bundles, and opt-in execution.

HEFRA_TEST_NATIVE=1 with nvcc (or HEFRA_NVCC) exercises emission and native
bundle verification; it needs no CUDA driver. Run with -s -k scaling to see
compiler capacity metrics, including the synthetic BSGS cases (not model data).
Stage 1 includes tracing. Stage 2 shares the cubin cache within this module;
select one test ID for a cold compile. Neither timer includes the bundle audit.

HEFRA_TEST_CUDA_STAGE2=1 runs async execution on a V100 or A800 and the
2/3-rank matrix when enough matching V100s are visible. Execution requires
a standalone CUDA HEFRA_RUNTIME_LIB. No driver calls during collection.
"""
from array import array
from collections import Counter
import ctypes as ct
from dataclasses import dataclass
from functools import reduce
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from time import perf_counter

import pytest

from hefra.hw import HwQuery
from oracle.crypto_context import CryptoContext as OracleContext
from test_m0_golden import BUILTINS, U32, U64, WEIGHTS, _catalog, _divisor, _evk_blob, _flatten
from test_stage2_cuda import GPU, ROOT, TARGET, _vm_functions, gpu


MESHES = [(r, t) for r in (2, 3) for t in ('p2p', 'host_staged')]
OFFLINE = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1' or
                             not shutil.which(os.environ.get('HEFRA_NVCC', 'nvcc')),
                             reason='requires HEFRA_TEST_NATIVE=1 and real offline nvcc')


def _require_sm70():
    nvcc = os.environ.get('HEFRA_NVCC', 'nvcc')
    probe = subprocess.run([nvcc, '--list-gpu-code'], capture_output=True, text=True)
    # An inconclusive probe (older nvcc or wrapper) must still try the real build.
    codes = set(re.findall(r'\bsm_[0-9]+[af]?\b', probe.stdout))
    if probe.returncode == 0 and codes and 'sm_70' not in codes:
        pytest.skip(f'{nvcc} does not support sm_70')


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
    ('nccl', '(?i)nccl'), ('no_host_link', 'missing directed link'), ('no_return_link', 'missing directed link'),
    ('no_host', 'host CPU'), ('no_domain', 'collective domain'), ('unknown_domain', 'collective domain'),
])
def test_reject_illegal_domain(select, tmp_path, invalid, match):
    text = _mesh(2, 'p2p').read_text()
    # Remove entire TOML records rather than passing dangling IDs that would
    # fail schema loading and never reach Stage 2 selection.
    blocks = text.strip().split('\n\n')
    if invalid == 'nccl':
        text = text.replace('transport = "p2p"', 'transport = "nccl"')
    elif invalid in ('no_host_link', 'no_return_link'):
        src, dst = ('cpu', 'gpu1') if invalid == 'no_host_link' else ('gpu1', 'cpu')
        text = '\n\n'.join(b for b in blocks if f'src = "{src}"\ndst = "{dst}"' not in b)
    elif invalid == 'no_host':
        text = '\n\n'.join(b for b in blocks if '"cpu"' not in b)
    elif invalid == 'no_domain':
        text = '\n\n'.join(b for b in blocks if '[[collective_domains]]' not in b)
    path = tmp_path / 'invalid.toml'
    path.write_text(text)
    with pytest.raises(ValueError, match=match):
        select(path, backend='cuda', collective_domain='absent' if invalid == 'unknown_domain' else None)


@pytest.mark.parametrize('missing', [False, True], ids=['disabled', 'absent'])
def test_deferred_peer_access(select, tmp_path, missing):
    from hefra.stage2._native_async_schedule import schedule
    from hefra.stage2._native_communication import Transfer
    text = _mesh(2, 'p2p').read_text().replace('["gpu0", "gpu1"]', '["gpu1", "gpu0"]')
    if missing:
        text = '\n\n'.join(b for b in text.split('\n\n') if 'src = "gpu0"\ndst = "gpu1"' not in b)
    else:
        text = text.replace('peer_access = true', 'peer_access = false', 1)
    path = tmp_path / 'one-way.toml'
    path.write_text(text)
    target = select(path)
    assert target.devices == ('gpu1', 'gpu0')

    def submit(src, dst):
        t = Transfer(src, dst, (0, 0, 8, 32), (1, 0, 0, 32))
        return schedule([[('transfer', 0)]], [], [{}], target, [], [], [t])

    # The destination stream accesses the sender, in domain rank order.
    tasks, *_ = submit(1, 0)
    assert [t.kind for t in tasks] == ['transfer']
    with pytest.raises(ValueError, match='peer_access gpu0->gpu1'):
        submit(0, 1)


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
    assert sum(len(range(r, limbs, ranks)) * comps * n for r in range(ranks)) == len(flat)


def test_prefetch_waits_only_on_the_previous_reader():
    from types import SimpleNamespace
    from hefra.stage2._native_async_schedule import schedule
    from hefra.stage2._native_cuda_kernels import Launch
    t = SimpleNamespace(devices=('gpu0', 'gpu1'), limits=SimpleNamespace(shared_mem_per_block=0))
    def reads(slot):
        read = Launch(0, 'read', (1, 1, 1), (32, 1, 1), 0, ((2+slot, 2, 0, 64),), (0,), (8,), ())
        return [('launch', r, read) for r in (0, 1)]
    # Read A in slot 0; load B into free slot 1; read A again; only now
    # may the copy queue overwrite slot 0 with C. Both ranks must signal.
    tasks, terminal, _, _ = schedule([reads(0), reads(1), reads(0), reads(0)], [],
                                     [{10: 0}, {11: 1}, {10: 0}, {12: 0}], t,
                                     [dict(byte_length=64)]*13, [64, 64], [])
    for rank in (0, 1):
        load_a, a, load_b, ba, load_c, c = [task for task in tasks if task.rank == rank]
        assert [load.args for load in (load_a, load_b, load_c)] == [(0, 10), (1, 11), (0, 12)]
        assert not load_a.waits and not load_b.waits and load_c.waits == (ba,)
        assert a.waits == (None, load_a) and ba.waits == (a, load_b) and ba.args[1] == 2
        assert c.waits == (ba, load_c) and c in terminal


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
    import test_m2_multigpu_golden as golden
    # Neither class of communication is implicitly authorized on a single GPU.
    assert isinstance(CUDA_ASYNC_BUILTINS, tuple) and isinstance(MULTIGPU_BUILTINS, tuple)
    comm = {'hal.collective_async', 'hal.transfer_async'}
    assert comm.isdisjoint(CUDA_ASYNC_BUILTINS)
    assert set(MULTIGPU_BUILTINS) == {*CUDA_ASYNC_BUILTINS, *comm}
    assert set(golden.CUDA_ASYNC_BUILTINS) == set(CUDA_ASYNC_BUILTINS)
    assert set(golden.MULTIGPU_BUILTINS) == set(MULTIGPU_BUILTINS)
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


def _check_small_sites(sites, fmt, ranks):
    compute_ranks, kernels = set(), set()
    for site in sites:
        assert not site.nconst or site.flags & 2  # no HVM1 dynamic constant traffic
        if not site.flags & 1:  # inference, not just an initializer replicated to idle ranks
            kernels.add(site.name)
            compute_ranks.add(site.rank)
    assert compute_ranks == set(range(ranks))
    suffix = 'u32' if fmt == U32 else 'u64'
    assert {f'hefra_{name}_{suffix}' for name in ('mod_up', 'intt_rows', 'ntt_rows')} <= kernels
    assert any(name.startswith('hefra_key_switch_inner_') and name.endswith('_'+suffix) for name in kernels)
    if ranks == 1:
        assert any('mod_down' in name or 'ntt_crt_correct' in name for name in kernels)
    else:
        assert any('mod_down' in name for name in kernels)
    assert f"hefra_rescale_{'basis' if fmt == U32 else 'last'}_{suffix}" in kernels


def _check_dispatch(hds, plan, fmt, ranks, *, small):
    from test_m2_multigpu_golden import _async_hds
    version, descriptors, order = _async_hds(hds, ranks)
    count = len(order)
    assert (plan['dispatch_version'], plan['dispatch_sites'], plan['dispatch_descriptors'],
            plan['dispatch_bytes']) == (version, count, len(descriptors), len(hds))
    if small:
        _check_small_sites((descriptors[i] for i in order), fmt, ranks)

    # Compare layouts for this exact physical schedule without materializing a flat copy.
    unique = {d.record for d in descriptors}
    indexed = 32 + sum(map(len, unique)) + 4*count
    if version == 4:
        flat = 24 + sum(len(descriptors[i].record) for i in order)
        assert len(unique) == len(descriptors) and indexed == len(hds)
        assert indexed < flat or count > 262144
    else:
        flat = len(hds)
        assert flat <= indexed
    metrics = dict(hds1_version=version, hds1_sites=count, hds1_descriptors=len(descriptors),
                   hds1_bytes=len(hds), hds1_v3_bytes=flat, hds1_savings_pct=round(100*(flat-len(hds))/flat, 2))
    return metrics, descriptors, order


def _audit(path, fmt, sm, ranks, transport, *, degree=8):
    from hefra.stage2 import CUDA_ASYNC_BUILTINS, MULTIGPU_BUILTINS, inspect_bundle
    from test_m2_multigpu_golden import (_check_arithmetic, _m2_calls, _output_layouts, _plan_hcg,
                                          _result_prefix)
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
    assert (plan['vm_format'], plan['dispatch_format']) == ('HVM1', 'HDS1')
    assert (plan['logical_ranks'], plan['transport']) == (list(range(ranks)), transport)
    dispatch, descriptors, order = _check_dispatch(section('dispatch_table_id'), plan, fmt, ranks, small=degree == 8)
    code, him = section('vm_code_id'), section('imports_id')
    insns, calls = _vm_counts(code, him)
    assert 0 < insns <= 262144 and max(len(code), len(him)) <= 64 << 20
    load = 'param.load_slot_async_on' if ranks == 1 else 'param.load_slot_async'
    assert calls['hal.dispatch_range_async'] and calls[load]
    assert calls['hal.upload_rank'] == ranks
    assert calls['hal.download_like_rank'] == int(ranks == 1)
    assert calls['hal.download_results'] == int(ranks > 1)
    if ranks == 1:
        assert calls.keys() <= set(CUDA_ASYNC_BUILTINS)
        assert (plan['collective_format'], plan['collective_version'], plan['collective_groups'],
                plan['transfer_count']) == (None, None, 0, 0)
        assert 'collective_table_id' not in meta
    else:
        assert calls.keys() <= set(MULTIGPU_BUILTINS) and calls['hal.collective_async']
        output, = res['output_spans']
        limbs, rem = divmod(int(output['byte_length']), 2 * degree * (4 if fmt == U32 else 8))
        assert not rem
        row = dict(N=degree, ranks=ranks, residue_format=fmt, output_limbs=limbs, output_spans=[output],
                   transport=2 if transport == 'p2p' else 1,
                   root_bytes=[int(res[k]) for k in ('arena_bytes', 'workspace_bytes')])
        inference = list(_m2_calls(code, him))
        records = _plan_hcg(plan, section('collective_table_id'), row, inference)
        prefix = _result_prefix(records, row, _output_layouts(row))
        if degree == 8:
            _, q, p, levels, digits = _catalog(fmt)
            row.update(special_limbs=len(p), digit_rows=[[q.index(x) for x in digit] for digit in digits])
            assert set(_check_arithmetic(prefix, row, descriptors, order, inference)) == {len(b) for b in levels[:-1]}
        else:
            # Nonlinear graphs can revisit a higher level. Require actual
            # ModUp/KS and rescale kernels as well as the corresponding traffic.
            kernels = {d.name for d in descriptors if not d.flags & 1}
            for stem in ('mod_up', 'key_switch_inner', 'rescale'):
                assert any(name.startswith(f'hefra_{stem}_') for name in kernels)
            assert any(r.op in (3, 6) for r in prefix)
            # These deep two-rank workloads rescale at levels with both
            # shards live. A digit transfer or a KS broadcast cannot count.
            assert any(r.op == 1 and r.limbs == 1 for r in prefix)
    params = plan['param_index']['entries']
    scopes = {p['scope'] for p in params}
    assert 'evk' in scopes and scopes & {'raw', 'coeff', 'pt'}
    if degree != 8:
        # Decode actual inference operands: repeated loads can target a different
        # slot or rank, but every published ordinal must be used and fit.
        loaded = set()
        for op, args in (inference if ranks > 1 else _m2_calls(code, him)):
            if op == load:
                rank, ordinal, slot = args[:3]
                assert 0 <= rank < ranks and 0 <= ordinal < len(params)
                assert 0 <= slot < len(res['slot_bytes'])
                entry = params[ordinal]
                spans = entry['rank_spans'][rank] if 'rank_spans' in entry else entry['spans']
                used = sum(int(s['byte_length']) for s in spans)
                assert 0 < used <= int(entry['slot_bytes']) <= int(res['slot_bytes'][slot])
                loaded.add(ordinal)
        assert loaded == set(range(len(params)))
    return dispatch, insns, calls, params, len(code), len(him)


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
    if sm == 70:
        _require_sm70()
    path = _compile_weighted(weighted, tmp_path, cubin_cache, sm, ranks, transport)
    _, _, _, entries, *_ = _audit(path, weighted.fmt, sm, ranks, transport)
    # Check the actual bytes gathered from independently generated keys. The
    # rotation is after the first rescale, not at the level of the relin key.
    n, q, p, levels, digits = _catalog(weighted.fmt)
    pair = 2*n*(4 if weighted.fmt == U32 else 8)
    for e in entries:
        if e['scope'] != 'evk':
            continue
        src = weighted.mounts['evk', e['content_id']].read_bytes()
        assert int(e['byte_length']) == len(src) and e['digit_ids'] == list(range(len(digits)))
        work = levels[2 if e['evk_direction'] == 's2-to-s' else 1]
        spans = [e['spans']] if ranks == 1 else e['rank_spans']
        assert len(spans) == ranks
        lengths = []
        for r, slices in enumerate(spans):
            packed = bytearray()
            for s in slices:
                start, size = int(s['src_byte_offset']), int(s['byte_length'])
                assert int(s['dst_byte_offset']) == len(packed)
                packed.extend(src[start:start+size])
            expected = [d*len(q+p)+j for d in range(r, len(digits), ranks) if set(digits[d]) & set(work)
                        for j, prime in enumerate(q+p) if prime in work+p]
            assert packed == b''.join(src[i*pair:(i+1)*pair] for i in expected)
            lengths.append(len(packed))
        assert max(lengths) == int(e['slot_bytes']) <= len(src)
        if work != q:
            assert sum(lengths) < len(src)


@pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires Stage 2 parameter planner')
def test_sparse_evk_projection():
    from types import SimpleNamespace
    from hefra.stage2._native_params import project_evk
    ctx = SimpleNamespace(N=8, working_prime_universe=(11, 13, 17, 19), ordered_P=(23, 29),
                          digit_partition=((19,), (17,), (11,), (13,)))
    uses = [((11, 23, 29), (2,)), ((11, 13, 23, 29), (2, 3))]
    a, b, c = project_evk(ctx, 4, 3, uses)
    assert a.digits == (3,) and c.digits == (2,) and not b.spans and b.size == 0
    assert a.basis == c.basis == (11, 13, 23, 29)
    assert c.spans == ((12*64, 128, 0), (16*64, 128, 128))
    assert project_evk(ctx, 4, 3, reversed(uses)) == (a, b, c)


def _op_counts(module, prefix):
    # These graphs have one straight-line function. Count source FHE and
    # verified Stage 1 RNS operations, excluding func.return in both cases.
    fn, = module.body.operations
    block, = fn.regions[0].blocks
    return Counter(name for op in block.operations if (name := op.operation.name).startswith(prefix))


def _scaling_metrics(tmp_path, cache, fn, name, ranks, slots, depth, *, security_profile=None):
    from benchmarks._native_dsl_engine import make_benchmark_context, trace_benchmark_callable
    from hefra.stage1.native import compile_stage1
    from hefra.stage2 import compile_stage2
    from hefra.stage2._native_wire import parameter_entry, parameter_identity
    s1, store = tmp_path/'model.s1', tmp_path/'params'
    # Trace only once. compile_stage1 preserves the input trace and returns
    # the reloaded RNS artifact. Bounds on a traced pair are positional.
    start = perf_counter()
    ctx, profile = make_benchmark_context(2*slots, depth, security_profile=security_profile)
    model, trace = trace_benchmark_callable(fn, slots, name=name)
    source = model.trace()
    artifact = compile_stage1(source, s1, context=ctx, profile=profile, input_bounds={0: model.input_bounds['x']})
    stage1_s = perf_counter() - start
    fhe = _op_counts(source[0], 'fhe.')
    rns = _op_counts(artifact.module, 'rns.')
    # Count arithmetic conservatively: no constants, encodes, rotations or
    # ciphertext management operations contribute to this workload threshold.
    arithmetic = sum(fhe['fhe.' + op] for op in ('add', 'sub', 'neg', 'mul', 'square',
                                                 'mul_plain', 'add_plain', 'sub_plain'))
    assert rns.total() and arithmetic and fhe['fhe.rotate'] == trace['rotation_count']
    # Offline compilation takes identities, never key payloads. Unique IDs
    # prevent distinct rotations from accidentally sharing a mount.
    ids = {k['key_name']: sha256(k['key_name'].encode()).hexdigest() for k in artifact.manifest['evks']}
    del source, artifact, model
    sm, transport = (80, None) if ranks == 1 else (70, 'p2p')
    start = perf_counter()
    path = compile_stage2(s1, tmp_path/'full.hefra', hw_query=TARGET[sm] if ranks == 1 else _mesh(ranks, transport),
                          residue_format=U64, evk_content_ids=ids,  # auto-select async dispatch and slabs
                          cache_dir=cache, param_store_dir=store)
    stage2_s = perf_counter() - start
    dispatch, insns, calls, entries, code_bytes, imports_bytes = _audit(path, U64, sm, ranks, transport, degree=ctx.N)
    # PARAM_INDEX and the ordered post-packing manifest represent physical
    # mounts, not logical encodes or the number of times slots are refreshed.
    manifest = json.loads((store/'manifest.json').read_bytes())
    assert (manifest['version'], manifest['context_id'], manifest['word_bytes']) == (1, ctx.context_id, 8)
    params = manifest['parameters']
    assert [parameter_identity(e) for e in entries] == [
        parameter_identity(parameter_entry(p, p['byte_length'])) for p in params]
    slabs = [p for p in params if p['scope'] != 'evk']
    assert slabs and calls['hal.dispatch_range_async'] < dispatch['hds1_sites']
    for p in params:
        blob = store/p['scope']/(p['key']+'.bin')
        if p['scope'] == 'evk':
            assert p['key'] == ids[p['evk']['key_name']] and not blob.exists()
        else:
            assert p['scope'] == 'raw' and p['descriptor'] == {}
            assert 0 < p['byte_length'] == blob.stat().st_size <= 64 << 20
            with blob.open('rb') as f:
                assert file_digest(f, 'sha256').hexdigest() == p['key']
    metrics = dict(name=name, N=ctx.N, ranks=ranks, fhe_ops=fhe.total(), fhe_arithmetic_ops=arithmetic,
                   plaintext_uses=trace['plaintext_count'], unique_raw_blobs=trace['unique_raw_blobs'],
                   rns_ops=rns.total(), logical_encodes=rns['rns.encode_ckks'], **dispatch,
                   dispatch_range_calls=calls['hal.dispatch_range_async'], collective_calls=calls['hal.collective_async'],
                   transfer_calls=calls['hal.transfer_async'],
                   hvm1_instructions=insns, vm_code_bytes=code_bytes, imports_bytes=imports_bytes,
                   code_plus_imports_bytes=code_bytes + imports_bytes, param_store_entries=len(params),
                   plaintext_slabs=len(slabs), evk_mounts=len(params)-len(slabs),
                   load_calls=calls['param.load_slot_async'] + calls['param.load_slot_async_on'],
                   stage1_s=round(stage1_s, 3), stage2_s=round(stage2_s, 3))
    print('offline capacity:', json.dumps(metrics, sort_keys=True))
    return metrics


@OFFLINE
@pytest.mark.parametrize('name,ranks', [('b1', 1), ('b1', 2), ('stage3b', 2)])
def test_full_n32768_scaling(tmp_path, cubin_cache, name, ranks):
    if ranks > 1:  # The multi-rank scaling targets are V100 meshes.
        _require_sm70()
    slots = 16384
    if name == 'b1':
        from benchmarks.bsgs_conv_block.model import seeded_fixture
        fn, *_ = seeded_fixture((16, 32, 32), slots, degree=7)
    else:
        from benchmarks.resnet20_staged.resnet20_arch import seeded_resnet20
        fn, = (s for s in seeded_resnet20().compile(slots) if s.name == 'stage3b')
    m = _scaling_metrics(tmp_path, cubin_cache, fn, name, ranks, slots, fn.depth)
    assert m['N'] == 32768 and m['plaintext_uses'] >= (140 if name == 'b1' else 4500)
    assert m['plaintext_slabs'] <= (4 if name == 'b1' else 64)
    assert (1000 if name == 'b1' else 16384) < m['hds1_sites'] < 65536
    assert m['hvm1_instructions'] < 6500
    if name == 'stage3b':
        assert m['hds1_version'] == 4 and m['hds1_descriptors'] < m['hds1_sites']
        assert m['hds1_bytes'] < m['hds1_v3_bytes']


@OFFLINE
@pytest.mark.parametrize('width,depth', [(8, 2), (32, 8)], ids=['smoke', 'large'])
def test_synthetic_dense_bsgs_scaling(tmp_path, cubin_cache, width, depth):
    """Synthetic linear maps, not a model trace or a secure CKKS profile.

    The large case composes eight dense 1024x1024 maps: 8192 distinct
    diagonals and 8184 additions before counting any rotations or rescales.
    """
    import numpy as np
    slots = width**2

    def linear(e, x):
        rng = np.random.default_rng(42)
        for _ in range(depth):
            babies = [x] + [e.rotate(x, i) for i in range(1, width)]
            blocks = []
            for giant in range(0, slots, width):
                # Sample each diagonal directly in its pre-rotated layout.
                # Every cyclic shift contributes a distinct, nonzero vector.
                terms = (e.mul_plain(b, rng.uniform(.5, 1., slots)/slots) for b in babies)
                block = reduce(e.add, terms)
                blocks.append(e.rotate(block, giant) if giant else block)
            x = e.rescale(reduce(e.add, blocks))
        return x

    m = _scaling_metrics(tmp_path, cubin_cache, linear, 'synthetic_dense_bsgs', 1, slots, depth,
                         security_profile='test-only-ternary')
    assert m['fhe_arithmetic_ops'] == depth * (2*slots - 1)
    assert m['unique_raw_blobs'] == m['logical_encodes'] == depth * slots
    assert m['plaintext_slabs'] < m['logical_encodes'] and m['evk_mounts'] == 2*(width-1)
    if width == 32:
        assert m['fhe_arithmetic_ops'] > 15000 and m['hds1_sites'] > 16384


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
    dispatch, _, calls, *_ = _audit(path, w.fmt, sm, ranks, transport)
    words, stats = run_multigpu_bundle(path, *w.inputs, cuda_uuids=uuids, residue_format=w.fmt,
                                       allowlist=CUDA_ASYNC_BUILTINS if ranks == 1 else MULTIGPU_BUILTINS,
                                       bundle_sha256=sha256(path.read_bytes()).digest(), output_words=len(w.expected),
                                       mounts=w.mounts, param_store_dir=root/'params', poly_degree=8)
    assert words == reference == w.expected  # exact residue, limb, component and coefficient order
    assert stats.device_kind == 2 and stats.invocations_completed == 1
    assert (stats.rank_count, stats.transport) == (ranks, {None: 0, 'host_staged': 1, 'p2p': 2}[transport])
    load = 'param.load_slot_async_on' if ranks == 1 else 'param.load_slot_async'
    assert (stats.dispatch_submissions, stats.parameter_loads) == (dispatch['hds1_sites'], calls[load])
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
