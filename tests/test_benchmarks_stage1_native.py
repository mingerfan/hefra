"""S3b: directed V100 meshes and native CKKS Stage 1 handoffs for B1–B3."""
from hashlib import sha256
from itertools import permutations
import math
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from hefra.hw import load_query

TARGETS = Path(__file__).resolve().parents[1] / 'targets'
native = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


@pytest.mark.parametrize('n', (2, 3))
@pytest.mark.parametrize('staged', (False, True))
def test_v100_mesh(n, staged):
    name = f'{n}x_v100_pcie' + ('_staged' if staged else '')
    query = load_query(TARGETS / (name + '.toml'), TARGETS / 'default_profile.toml')
    target = query.normalized['target']
    assert target['name'] == name and target['spmd_multi_node'] is False
    members = [f'gpu{i}' for i in range(n)]
    transport = 'host_staged' if staged else 'p2p'
    assert target['collective_domains'] == [dict(id='gpu_mesh', ordered_members=members, transport=transport)]
    cpu, *gpus = query.devices()
    assert (cpu.id, cpu.backend, cpu.profile, cpu.limits.queues) == ('cpu', 'cpu', 'xeon_8480', 2)
    assert [g.id for g in gpus] == members
    for gpu in gpus:
        assert (gpu.backend, gpu.exec_targets, gpu.profile) == ('cuda', ('cuda-sm70',), 'v100_sxm2')
        limits = gpu.limits
        assert (limits.memory_bytes, limits.compute_units, limits.shared_mem_per_block, limits.queues) == (
            34_359_738_368, 80, 98_304, 3)
    for src, dst in permutations(['cpu', *members], 2):
        link = query.query_link(src, dst)
        expected = (('pcie', False, 'pcie3_x16') if 'cpu' in (src, dst) else
                    ('host_staged', False, 'host_staged') if staged else ('pcie', True, 'pcie3_pix_x16'))
        assert (link.transport, link.peer_access, link.profile_key) == expected
        assert math.isfinite(query.estimate_move_us(src, dst, 4096))
    assert math.isfinite(query.estimate_collective_us('gpu_mesh', 'broadcast', 4096))


def _ops(module, name):
    fn, = module.body.operations
    return [op for op in fn.regions[0].blocks[0].operations if op.operation.name == name]


@native
@pytest.mark.parametrize('catalog', ('single', 'dual'))
def test_audited_catalog(catalog):
    from benchmarks._native_dsl_engine import make_benchmark_context
    n, depth = 32768, 12
    ctx, profile = make_benchmark_context(n, depth, catalog)
    assert (ctx, profile) == make_benchmark_context(n, depth, catalog)
    single = catalog == 'single'
    base = ctx.basis_at_level[0]
    q = ctx.working_prime_universe[len(base):]
    p = ctx.ordered_P
    drop = 1 if single else 2
    assert [v.bit_length() for v in base] == ([55] if single else [27]*3)
    assert [v.bit_length() for v in q] == [45 if single else 27]*(depth*drop)
    assert [v.bit_length() for v in p] == ([55]*2 if single else [29]*4)
    assert ctx.basis_at_level == tuple(base + q[:drop*i] for i in range(depth+1))
    assert ctx.digit_partition == (base,) + tuple(q[i:i+2*drop] for i in range(0, len(q), 2*drop))
    assert math.prod(p) > max(map(math.prod, ctx.digit_partition))
    assert profile.bottom_scale == 2**(45 if single else 54) and profile.drift_band == 2.0
    # Larger degrees do not implicitly waive security for an oversized chain.
    with pytest.raises(ValueError, match='security'):
        make_benchmark_context(n, 17, catalog)


@native
@pytest.mark.parametrize('tree', (True, False), ids=('bsgs', 'ordinary'))
def test_deferred_rescale(tmp_path, tree):
    from benchmarks._native_dsl_engine import make_benchmark_context, trace_benchmark_callable
    from hefra.mlir import inspect_type
    from hefra.stage1.native import compile_stage1, fhe_level_and_scale_plan

    def kernel(e, x):
        w = np.linspace(-.25, .25, e.slots)
        p = e.mul_plain(x, w)
        if not tree:
            return (p,)  # No explicit rescale: unchanged automatic level consumption.
        q, r, s = [e.mul_plain(x, factor*w) for factor in (2, 3, 4)]
        return e.rescale(e.add(e.add(p, q), e.rotate(e.add(r, s), 1)))

    fn, _ = trace_benchmark_callable(kernel, 256)
    ctx, profile = make_benchmark_context(512, 1)
    module, raw = fn.trace()
    fhe_level_and_scale_plan(module, ctx, profile, raw_sources=raw)
    rescale, = _ops(module, 'fhe.rescale_next')
    after = inspect_type(rescale.result.type)
    assert (after['level'], after['scale']) == (0, profile.bottom_scale)
    products = _ops(module, 'fhe.mul_plain')
    assert len(products) == (4 if tree else 1)
    for op in products + _ops(module, 'fhe.rotate') + _ops(module, 'fhe.add'):
        t = inspect_type(op.result.type)
        assert (t['level'], t['scale']) == (1, ctx.divisor(1)*after['scale'])
    artifact = compile_stage1(fn, tmp_path/'model.s1', context=ctx, profile=profile)
    # One logical rescale: RNS lowers it componentwise on c0 and c1.
    assert len(_ops(artifact.module, 'rns.rescale_last')) == 2


@native
def test_defer_does_not_cross_steady_operand_or_return_use():
    from benchmarks._native_dsl_engine import make_benchmark_context, trace_benchmark_callable
    from hefra.mlir import inspect_type
    from hefra.stage1.native import fhe_level_and_scale_plan

    def mixed(e, x):
        product = e.mul_plain(x, np.ones(e.slots))
        return e.rescale(e.add(x, product))

    def observed(e, x):
        p = e.mul_plain(x, np.ones(e.slots))
        q = e.mul_plain(x, np.ones(e.slots))
        return e.rescale(e.add(p, q)), p

    ctx, profile = make_benchmark_context(512, 2)
    for fn in (mixed, observed):
        model, _ = trace_benchmark_callable(fn, 256)
        module, sources = model.trace()
        fhe_level_and_scale_plan(module, ctx, profile, raw_sources=sources)
        add, = _ops(module, 'fhe.add')
        assert all(inspect_type(v.type)['level'] == 1 for v in add.operands)


@native
def test_trace_local_raw_dedup_and_observation(tmp_path):
    from benchmarks._native_dsl_engine import compile_benchmark_stage1, trace_benchmark_callable

    def observe(e, x):
        w = np.arange(32, dtype='>f8')[::2]  # endian and strides do not define content identity
        conv = e.rescale(e.mul_plain(x, w))
        return e.add_plain(e.rotate(conv, 15), w.copy()), conv

    model, stats = trace_benchmark_callable(observe, 16, name='observed')
    for _ in range(2):  # fresh SSA/cache and no double counting on a second trace
        module, raw = model.trace()
        op, = _ops(module, 'fhe.const_raw')
        data = np.arange(0, 32, 2, dtype='<f8').tobytes()
        assert raw == {f'pt_{sha256(data).hexdigest()[:16]}': data}
        assert all(enc.operands[0] == op.result for enc in _ops(module, 'fhe.encode'))
        assert len(_ops(module, 'func.return')[0].operands) == 2
        assert stats == dict(plaintext_count=2, unique_raw_blobs=1, rotation_count=1, rotation_steps={-1})

    for hit in (False, True):
        artifact, _, _, compiled = compile_benchmark_stage1(observe, tmp_path/f'observed-{hit}.s1', slots=16,
                                                           depth=1, name='observed', cache_dir=tmp_path/'cache')
        assert artifact.cache_hit == hit and len(artifact.manifest['raw_blobs']) == 1
        assert len(artifact.manifest['interface']['outputs']) == 2
        assert {k: compiled[k] for k in stats} == stats


def _check_stage1(fn, out, slots, catalog, name):
    from benchmarks._native_dsl_engine import compile_benchmark_stage1
    from hefra.stage1.native import verify_rns_artifact
    artifact, ctx, profile, stats = compile_benchmark_stage1(fn, out, slots=slots, depth=fn.depth,
                                                             catalog=catalog, name=name)
    with (out/'program.rns.mlirbc').open('rb') as f:
        assert f.read(4) == b'ML\xefR'
    fresh = verify_rns_artifact(out)
    assert fresh.module.context != artifact.module.context and fresh.root_digest == artifact.root_digest
    assert fresh.context == ctx and fresh.module.operation.verify()
    ports = fresh.manifest['interface']
    assert ports['function'] == name
    assert ports['inputs'][0]['basis'] == list(ctx.basis_at_level[-1])
    assert ports['outputs'][0]['basis'] == list(ctx.basis_at_level[0])
    rotations = fn.required_rotations()
    assert {rec['galois_elt'] for rec in fresh.manifest['evks'] if rec['kind'] == 'rot'} == {
        pow(5, step % slots, 4*slots) for step in rotations}
    assert stats['rotation_steps'] == rotations and stats['rotation_count'] >= len(rotations)
    assert stats['plaintext_count'] >= stats['unique_raw_blobs'] > 0
    assert stats['compile_s'] > 0
    return fresh, ctx, profile, stats


def _m0(tmp, artifact, ctx, profile, packed, expected, steps):
    """Independent seeded RLWE input/keys; decrypt only the HVM1 return buffer."""
    from hefra.stage2.native import compile_stage2, run_cpu_bundle
    from oracle import ckks
    from oracle.crypto_context import CryptoContext as OracleContext
    from oracle.rns_math import Poly
    from test_m0_golden import BUILTINS, U32, U64, _evk_blob, _flatten

    oracle = OracleContext(ctx.N, ctx.working_prime_universe, ctx.ordered_P, ctx.basis_at_level, ctx.digit_partition)
    sk = ckks.keygen(oracle, 31)
    ct = ckks.encrypt(packed, oracle.basis_at_level[-1], ctx.ladder(profile.bottom_scale)[-1], sk, oracle, 32)
    fmt = U32 if ctx.catalog == 'dual' else U64
    store, ids, mounts = tmp/'params', {}, {}
    keys = [ckks.evk_gen_rot(step, sk, oracle, i) for i, step in enumerate(sorted(steps))]
    if any(k['kind'] == 'relin' for k in artifact.manifest['evks']):
        keys.append(ckks.evk_gen_relin(sk, oracle, 301))
    for key in keys:
        blob = _evk_blob(key, fmt)
        digest = sha256(blob).hexdigest()
        name = 'ks0.' + key.kind + ('' if key.galois_elt is None else f'.{key.galois_elt}')
        ids[name] = digest
        path = mounts['evk', digest] = tmp/digest
        path.write_bytes(blob)
    bundle = compile_stage2(artifact.root, tmp/'model.hefra', backend='cpu', residue_format=fmt,
                            evk_content_ids=ids, param_store_dir=store)
    port, = artifact.manifest['interface']['outputs']
    basis = tuple(port['basis'])
    nwords = port['ncomp'] * len(basis) * ctx.N
    words, _, counters = run_cpu_bundle(bundle, _flatten(ct.components), output_words=nwords,
                                        bundle_sha256=sha256(bundle.read_bytes()).digest(), residue_format=fmt,
                                        allowlist=BUILTINS, mounts=mounts, param_store_dir=store)
    assert counters.live_allocations == counters.validation_bytes_read == 0
    limbs = iter(words[i:i+ctx.N] for i in range(0, nwords, ctx.N))
    components = tuple(Poly(basis, tuple(next(limbs) for _ in basis), 'ntt', oracle) for _ in range(port['ncomp']))
    scale, = struct.unpack('>d', bytes.fromhex(port['scale_bits']))
    actual = ckks.decrypt(ckks.Ciphertext(components, scale, sk.keyset), sk, oracle)
    error = float(np.max(np.abs(actual - expected)))  # complex magnitude across *all* slots
    print(f"{artifact.manifest['interface']['function']} {ctx.catalog}: M0 max_abs_error={error:.3g}")
    assert error < 1e-7


@native
@pytest.mark.parametrize('catalog', ('single', 'dual'))
def test_small_b1_m0(tmp_path, catalog):
    from benchmarks.bsgs_conv_block import model as b1
    block, x, w, bias = b1.seeded_fixture((4, 8, 8), 256, degree=7)
    layout = block.conv.layout
    artifact, ctx, profile, stats = _check_stage1(block, tmp_path/'model.s1', 256, catalog, 'b1')
    engine = b1.PlaintextFheEngine(256)
    packed = layout.pack(x)
    expected = layout.pack(x + block.act(b1.conv2d(x, w, bias, pad=1)))
    np.testing.assert_allclose(block(engine, packed), expected, rtol=0, atol=1e-12)
    assert (stats['rotation_count'], stats['plaintext_count']) == (engine.rotation_count, engine.plaintext_count)
    assert artifact.manifest['numerical_status'] == 'Verified'
    _m0(tmp_path, artifact, ctx, profile, packed, expected, block.required_rotations())


@native
def test_small_b2(tmp_path):
    from benchmarks.resnet20_stage.model import seeded_fixture
    stage, _ = seeded_fixture(blocks=1, slots=256, width=4, degree=3)
    _check_stage1(stage, tmp_path/'model.s1', 256, 'single', 'b2')


@native
@pytest.mark.parametrize('catalog', ('single', 'dual'))
def test_small_b3_segments(tmp_path, catalog):
    from benchmarks.resnet20_staged.poly_act import recipe
    from benchmarks.resnet20_staged.resnet20_arch import seeded_resnet20
    from benchmarks.resnet20_staged.run import _compile  # only the --small layout fixture
    net = seeded_resnet20()
    segments = _compile(net, 256, recipe(degree=3), 4)
    assert len(segments) == 7
    for seg in segments:
        artifact, ctx, profile, _ = _check_stage1(seg, tmp_path/seg.name, 256, catalog, seg.name)
        if catalog == 'single' and seg.name == 'head':
            x = np.random.default_rng(37).uniform(-1, 1, seg.input.shape)
            logits = net.fc_weights @ x.mean(axis=(1, 2)) + net.fc_bias
            assert artifact.manifest['numerical_status'] == 'Verified'
            _m0(tmp_path, artifact, ctx, profile, seg.input.pack(x), seg.output.pack(logits), seg.required_rotations())


@native
@pytest.mark.parametrize('catalog', ('single', 'dual'))
def test_full_n32768_stage1_b1_b2_b3(tmp_path, catalog):
    from benchmarks.bsgs_conv_block import model as b1
    from benchmarks.resnet20_stage import model as b2
    from benchmarks.resnet20_staged.resnet20_arch import seeded_resnet20
    slots = 16384
    block, *_ = b1.seeded_fixture((16, 32, 32), slots, degree=7)
    stage, _ = b2.seeded_fixture(slots=slots, blocks=2, degree=3)
    segments = seeded_resnet20().compile(slots)
    assert len(segments) == 7
    cases = [('b1', block), ('b2', stage)] + [(s.name, s) for s in segments]
    for name, fn in cases:
        # Do not retain hundreds of MiB of raw masks per handoff between cases.
        with TemporaryDirectory(dir=tmp_path) as directory:
            artifact, ctx, _, _ = _check_stage1(fn, Path(directory)/'model.s1', slots, catalog, name)
            assert ctx.security_profile == '128-bit-ternary'
            assert math.prod(ctx.working_prime_universe + ctx.ordered_P).bit_length() <= 881
            del artifact
