"""Native CKKS oracles and hardware tests. No GPU simulator or mock transport."""

from contextlib import ExitStack
import ctypes
from dataclasses import replace
from math import prod
import os

import numpy as np
import pytest

from benchmarks.bsgs_conv_block.run import main as b1
from benchmarks.resnet20_stage.run import main as b2
from benchmarks.resnet20_staged.run import main as b3
from hefra.runtime_bridge import (
    BackendUnavailable, RuntimeFheEngine, RuntimeStageEngine, _Cuda,
    decode_coeff_fast, default_catalog_for_backend, encode_coeff_fast,
    find_runtime_library, generate_prime_catalog, runtime_library_candidates,
)
from tests.oracle import ckks, rns_math as rns
from tests.oracle.crypto_context import CryptoContext, scale_bits

CATALOGS = ("single", "dual")
SEED = 19


@pytest.fixture(scope="session")
def cpu_lib():
    path = find_runtime_library()
    try:
        ctypes.CDLL(path)
    except OSError as exc:
        if os.environ.get("HEFRA_RUNTIME_LIB"):
            pytest.fail(f"cannot load HEFRA_RUNTIME_LIB: {exc}")
        pytest.skip("build libhefra_runtime.so or set HEFRA_RUNTIME_LIB to run native tests")
    return path


@pytest.fixture(scope="session")
def gpu_lib(cpu_lib):
    override = os.environ.get("HEFRA_CUDA_RUNTIME_LIB")
    options = [override] if override else [cpu_lib, *map(str, runtime_library_candidates())]
    for path in dict.fromkeys(options):
        try:
            with RuntimeFheEngine(16, 1, backend="cuda", lib_path=path) as engine:
                return path, _Cuda(engine._rt.lib).count()
        except BackendUnavailable:
            continue
    pytest.skip("no CUDA RNS build for a visible GPU (set HEFRA_CUDA_RUNTIME_LIB if needed)")


def _on_gpu(stack, gpu_lib, backend, ranks, *args, **kwargs):
    path, count = gpu_lib
    if ranks > count:
        pytest.skip(f"{backend} requires {ranks} visible GPUs; found {count}")
    try:
        return stack.enter_context(RuntimeFheEngine(*args, lib_path=path, backend=backend,
                                                   num_gpus=ranks, **kwargs))
    except BackendUnavailable as exc:
        # Only hardware/transport admission can skip; all execution failures fail.
        pytest.skip(str(exc))


def _context(spec):
    return CryptoContext(spec.N, spec.working_prime_universe, spec.ordered_P,
                         spec.basis_at_level, spec.digit_partition)


def _slots(n):
    rng = np.random.default_rng(29)
    return rng.uniform(-0.45, 0.45, n//2) + 1j*rng.uniform(-0.2, 0.2, n//2)


def test_default_catalog_by_backend():
    assert default_catalog_for_backend("cpu") == "single"
    for gpu_backend in ("cuda", "cuda_multi_p2p", "cuda_multi_staged"):
        assert default_catalog_for_backend(gpu_backend) == "dual"


@pytest.mark.parametrize("catalog", CATALOGS)
def test_prime_catalog(catalog):
    for n in (2, 512, 65536):
        spec = generate_prime_catalog(n, 18, catalog, num_special=3)
        ctx = _context(spec)  # independently checks primality, disjointness, and digit partition
        assert spec == generate_prime_catalog(n, 18, catalog, num_special=3)
        assert len(ctx.ordered_P) == 3
        assert max(ctx.extended_basis) < 2**(30 if catalog == "dual" else 60)
        assert all(b[:len(a)] == a and len(b) - len(a) == (2 if catalog == "dual" else 1)
                   for a, b in zip(ctx.basis_at_level, ctx.basis_at_level[1:]))


@pytest.mark.parametrize(("slots", "scale"), [
    ([0.5], 5.0), ([-0.5], 7.0), ([0.5 + 1.5j] * 8, 1.0),
    ([1 + 2j, -2j], np.nextafter(2**43, np.inf)),
    (_slots(64), np.nextafter(2**57, np.inf)),
    ([1e300, -1e300, 0.75], 1e-282),
])
def test_fft_embedding_matches_exact_oracle(slots, scale):
    n = max(16, 2*len(slots))
    expected = ckks.encode_coeff(slots, scale, N=n)
    got = encode_coeff_fast(slots, scale, n)
    assert got.dtype == np.int64
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_allclose(decode_coeff_fast(got, scale, n), ckks.decode_coeff(expected, scale),
                               atol=3e-14 * max(1, np.max(np.abs(slots))), rtol=3e-14)


def _encoding_contract(engine):
    ctx = _context(engine.spec)
    level = engine.depth
    basis = ctx.basis_at_level[level]
    slots = _slots(ctx.N)
    scale = np.nextafter(engine.input_scale, np.inf)
    offline = ckks.encode_pt(slots, basis, scale, ctx=ctx)
    coeff = encode_coeff_fast(slots, scale, ctx.N)
    from_coeff = engine.encode_coeff_ntt(coeff, level=level)
    np.testing.assert_array_equal(from_coeff, offline.limbs)
    online_coeff, online_ntt = engine.encode_online(slots, scale, level=level)
    np.testing.assert_array_equal(online_ntt, from_coeff)
    np.testing.assert_array_equal(online_coeff, ckks.encode_coeff(slots, scale, N=ctx.N))
    e_enc = np.max(np.abs(decode_coeff_fast(online_coeff, scale, ctx.N) - slots))
    e_enc_allow = 1e-9  # Stage 1 encoding contract default
    assert e_enc <= e_enc_allow
    # Also check the geometric coefficient-rounding bound (plus decode roundoff).
    assert e_enc <= ctx.N / (2 * scale) + 2**-52
    ties, _ = engine.encode_online(np.full(ctx.N//2, -1.5 + 2.5j), 1.0)
    assert ties[0] == -2 and ties[ctx.N//2] == 2
    assert np.count_nonzero(ties) == 2


def _reference_evk(ctx, sk, g, dtype):
    """Reproduce the benchmark's *random samples*, not its RNS arithmetic."""
    basis = ctx.extended_basis
    s = rns.ntt(rns.Poly.from_coeffs(sk.coeffs, basis, ctx))
    src = s if g else rns.poly_mul(s, s)
    dst = rns.automorphism(s, pow(g, -1, 2*ctx.N), "ntt") if g else s
    p = prod(ctx.ordered_P)
    rows = []
    for d, digit in enumerate(ctx.digit_partition):
        a = rns.Poly(basis, tuple(np.random.default_rng((SEED, 2, g, d, i)).integers(q, size=ctx.N, dtype=dtype)
                                  for i, q in enumerate(basis)), "ntt", ctx)
        noise = np.random.default_rng((SEED, 3, g, d)).integers(-1, 2, ctx.N, dtype=np.int64)
        err = rns.ntt(rns.Poly.from_coeffs(noise, basis, ctx))
        message = rns.Poly(basis, tuple(tuple(p*x % q for x in limb) if q in digit else (0,)*ctx.N
                                        for q, limb in zip(basis, src.limbs, strict=True)), "ntt", ctx)
        b = rns.poly_sub(rns.poly_add(message, err), rns.poly_mul(a, dst))
        # Nonzero off-diagonal rows: a fake diagonal-only switch cannot pass.
        assert all(any(a.limbs[i]) and any(b.limbs[i]) for i, q in enumerate(basis) if q not in digit)
        rows.append((b, a))
    return ckks.EvaluationKey(ctx, sk.keyset, "rot" if g else "relin", g or None, tuple(rows))


def _equal(engine, got, expected):
    assert got.basis == expected.basis
    assert scale_bits(got.scale) == scale_bits(expected.scale)
    for actual, ref in zip(engine.export_ciphertext(got), expected.components, strict=True):
        np.testing.assert_array_equal(actual, ref.limbs)


@pytest.mark.parametrize("catalog", CATALOGS)
def test_m0_real_ckks_against_oracle(cpu_lib, catalog):
    with RuntimeFheEngine(32, 4, lib_path=cpu_lib, catalog=catalog, seed=SEED) as engine:
        _encoding_contract(engine)
        ctx = _context(engine.spec)
        sk = ckks.SecretKey(ctx, tuple(map(int, np.random.default_rng(SEED).integers(-1, 2, ctx.N))), SEED)
        dtype = np.uint32 if catalog == "dual" else np.uint64
        x = _slots(ctx.N)
        a = ckks.encrypt(x, ctx.working_prime_universe, engine.input_scale, sk, ctx, 37)
        got = engine.import_ciphertext([p.limbs for p in a.components], a.scale)
        np.testing.assert_allclose(engine.decrypt(got), ckks.decrypt(a, sk, ctx), atol=1e-13, rtol=0)
        np.testing.assert_allclose(engine.decrypt(engine.encrypt(x)), x, atol=2e-11, rtol=0)
        a2, t2 = ckks.mul(a, a), engine.tensor_product(got, got)
        _equal(engine, t2, a2)
        _equal(engine, engine.add(got, got), ckks.add(a, a))
        _equal(engine, engine.sub(got, got), ckks.sub(a, a))
        vec = x[::-1] / 2
        pt = ckks.encode_pt(vec, a.basis, a.scale, ctx=ctx)
        _equal(engine, engine.add_plain(got, vec),
               replace(a, components=(rns.poly_add(a.components[0], pt), a.components[1])))
        _equal(engine, engine.mul_plain(got, vec, scale=a.scale), ckks.mul_plain(a, pt, a.scale))
        relin = _reference_evk(ctx, sk, 0, dtype)
        a2 = ckks.relin(a2, relin)
        t2 = engine.relin(t2)
        _equal(engine, t2, a2)
        a2, t2 = ckks.rescale_next(a2), engine.rescale(t2)
        _equal(engine, t2, a2)
        for step in (-3, 5):
            g = pow(5, step, 2*ctx.N)
            evk = _reference_evk(ctx, sk, g, dtype)
            _equal(engine, engine.rotate(t2, step), ckks.rotate(a2, step, evk))
        a4 = ckks.rescale_next(ckks.relin(ckks.mul(a2, a2), relin))
        t4 = engine.rescale(engine.square(t2))
        _equal(engine, t4, a4)
        # Force a real cross-depth scale repair, even for near-identical primes.
        mismatched = np.nextafter(1.125*a.scale, np.inf)
        a = replace(a, scale=mismatched)
        got = engine.import_ciphertext([p.limbs for p in a.components], a.scale)
        prev = ctx.basis_at_level[t4.level+1]
        d = float(prod(prev[len(t4.basis):]))
        u = d * a4.scale / a.scale
        a = ckks.mod_drop(a, prev)
        a = ckks.rescale_next(ckks.mul_plain(a, ckks.encode_pt(np.ones(32), prev, u, ctx=ctx), u))
        target = max(a.scale, a4.scale)
        _equal(engine, engine.align_add(got, t4), ckks.add(replace(a, scale=target), replace(a4, scale=target)))
        # Polynomial test without the deliberate reinterpretation above.
        xct = engine.encrypt(x)
        t2 = engine.rescale(engine.square(xct))
        out = engine.align_add(xct, engine.rescale(engine.square(t2)))
        np.testing.assert_allclose(engine.decrypt(out), x**4 + x, atol=2e-11, rtol=0)
        assert not any(engine.metrics()[k] for k in ("h2d_bytes", "d2h_bytes", "p2p_bytes", "peak_vram_bytes"))


def _gpu_work(engine):
    x = _slots(engine.N)
    a = engine.encrypt(x)
    b = engine.encrypt(x[::-1])
    first = engine.metrics()
    c = engine.sub(engine.add(a, b), b)
    dropped = engine.mod_drop(c, 1)
    local = engine.metrics()
    assert local["d2h_bytes"] == first["d2h_bytes"]
    assert local["p2p_bytes"] == first["p2p_bytes"]
    u = engine.mul_plain(a, np.full(engine.slots, 0.75))
    v = engine.rescale(u)
    after_rescale = engine.metrics()
    product = engine.mul(a, b)
    square = engine.rescale(engine.square(a))
    positive, negative = engine.rotate(a, 3), engine.rotate(square, -5)
    out = engine.align_add(a, engine.rescale(engine.square(square)))
    before_export = engine.metrics()
    values = (a, b, c, dropped, u, v, product, square, positive, negative, out)
    return (values, first, local, after_rescale, before_export)


@pytest.mark.parametrize("catalog", CATALOGS)
@pytest.mark.parametrize(("backend", "ranks"), [("cuda", 1)] + [
    (f"cuda_multi_{transport}", ranks) for ranks in (2, 3, 4) for transport in ("p2p", "staged")
])
def test_gpu_bit_exact_against_m0(cpu_lib, gpu_lib, backend, ranks, catalog):
    with ExitStack() as stack:
        gpu = _on_gpu(stack, gpu_lib, backend, ranks, 64, 5, catalog=catalog, seed=SEED)
        cpu = stack.enter_context(RuntimeFheEngine(64, 5, catalog=catalog, lib_path=cpu_lib, seed=SEED))
        if ranks > 1 and catalog == "dual":
            # Both sequential rescale owners must differ, not just two logical limbs on one GPU.
            *_, q1, q2 = gpu.spec.working_prime_universe
            shards = gpu.shards(gpu.spec.working_prime_universe)
            assert next(i for i, s in enumerate(shards) if q1 in s) != next(i for i, s in enumerate(shards) if q2 in s)
        # Bit-exact comparisons include a switch of a truncated digit and a
        # switch at the bottom, where one or more ranks own zero digits.
        _encoding_contract(gpu)
        gv, _, local, rescaled, gpu_m = _gpu_work(gpu)
        cv, *_ = _gpu_work(cpu)
        for engine in (gpu, cpu):
            at_bottom = engine.mod_drop((gv if engine is gpu else cv)[0], engine.depth)
            rotated = engine.rotate(at_bottom, -1)
            if engine is gpu:
                bottom = gpu.export_ciphertext(rotated)
            else:
                np.testing.assert_array_equal(cpu.export_ciphertext(rotated), bottom)
        for a, b in zip(gv, cv, strict=True):
            assert a.basis == b.basis and scale_bits(a.scale) == scale_bits(b.scale)
            for actual, expected in zip(gpu.export_ciphertext(a), cpu.export_ciphertext(b), strict=True):
                assert actual.dtype == expected.dtype
                assert actual.tobytes() == expected.tobytes()
        assert gpu_m["peak_vram_bytes"] > 0 and gpu_m["h2d_bytes"] > 0
        one_limb = gpu.N * (4 if catalog == "dual" else 8)
        drops = 2 if catalog == "dual" else 1
        if backend == "cuda_multi_p2p":
            assert gpu_m["d2h_bytes"] == local["d2h_bytes"]
            assert rescaled["p2p_bytes"] - local["p2p_bytes"] == 2*drops*(ranks - 1)*one_limb
            assert gpu_m["p2p_bytes"] > rescaled["p2p_bytes"]
        elif backend == "cuda_multi_staged":
            assert gpu_m["p2p_bytes"] == 0
            assert rescaled["d2h_bytes"] - local["d2h_bytes"] == 2*drops*one_limb
            assert gpu_m["d2h_bytes"] > rescaled["d2h_bytes"]
        else:
            assert gpu_m["d2h_bytes"] == local["d2h_bytes"] and gpu_m["p2p_bytes"] == 0


def test_p2p_admission_is_fail_closed(gpu_lib):
    path, count = gpu_lib
    if count >= 2:
        with RuntimeFheEngine(16, 1, backend="cuda", lib_path=path) as engine:
            cuda = _Cuda(engine._rt.lib, peer=True)
            pairs = []
            for i, j in ((0, 1), (1, 0)):
                can = ctypes.c_int()
                cuda.call("DeviceCanAccessPeer", ctypes.byref(can), i, j)
                pairs.append(can.value)
        if all(pairs):
            pytest.skip("visible GPUs admit peer access")
    with pytest.raises(BackendUnavailable):
        RuntimeFheEngine(16, 1, backend="cuda_multi_p2p", num_gpus=2, lib_path=path)


def _verify_cli(capsys, main, path, backend, catalog, *extra):
    assert main(["--backend", backend, "--catalog", catalog, "--lib-path", path, *extra]) == 0
    output = capsys.readouterr().out
    for marker in (f"backend={backend}", "catalog=u32" if catalog == "dual" else "catalog=u64", "num_gpus=",
                   "max_abs_error=", "cold_start_ms=", "steady_exec_ms=", "peak_vram_bytes=",
                   "h2d_bytes=", "d2h_bytes=", "p2p_bytes="):
        assert marker in output
    return output


@pytest.mark.parametrize("catalog", CATALOGS)
def test_b1_real_cpu(cpu_lib, capsys, catalog):
    assert "N=512" in _verify_cli(capsys, b1, cpu_lib, "cpu", catalog, "--small")


@pytest.mark.parametrize(("slots", "catalog"), [(256, "single"), (1024, "dual")])
def test_b2_real_cpu(cpu_lib, capsys, slots, catalog):
    out = _verify_cli(capsys, b2, cpu_lib, "cpu", catalog, "--slots", str(slots))
    assert f"N={2*slots}" in out and "depth=12" in out


def test_b3_host_refresh_and_all_layers(cpu_lib, capsys):
    with RuntimeStageEngine(32, 3, lib_path=cpu_lib, catalog="dual") as engine:
        a = engine.rescale(engine.square(engine.encrypt(_slots(64))))
        refreshed = engine.refresh_stage(a, "next")
        assert refreshed.level == engine.depth and refreshed.basis != a.basis
        assert refreshed.scale == engine.input_scale
        np.testing.assert_allclose(engine.decrypt(refreshed), engine.decrypt(a), atol=2e-13, rtol=0)
        # Refresh is a new RLWE sample even for identical decoded slots.
        again = engine.refresh_stage(a, "next")
        assert not np.array_equal(engine.export_ciphertext(refreshed)[1], engine.export_ciphertext(again)[1])
    out = _verify_cli(capsys, b3, cpu_lib, "cpu", "dual", "--slots", "64")
    assert "test-driver refresh; interactive" in out and "stage3b:" in out and "head:" in out


@pytest.mark.parametrize("backend", ["cuda", "cuda_multi_p2p", "cuda_multi_staged"])
@pytest.mark.parametrize("catalog", CATALOGS)
def test_b1_real_gpu(gpu_lib, capsys, backend, catalog):
    ranks = 1 if backend == "cuda" else 2
    with ExitStack() as stack:
        _on_gpu(stack, gpu_lib, backend, ranks, 16, 1, catalog=catalog)
    out = _verify_cli(capsys, b1, gpu_lib[0], backend, catalog, "--small", "--num-gpus", str(ranks))
    assert "N=512 S=256" in out and f"num_gpus={ranks}" in out