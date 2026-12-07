"""B4-toy acceptance: noisy RLWE, nontrivial carries, evaluator has only EVKs."""
import ctypes
import os
from pathlib import Path

import numpy as np
import pytest

from hefra.boot import BootstrapKeys, BootstrapProfile, bootstrap, rns_mod_raise
from hefra.boot.bootstrap import build_program
from hefra.boot.runtime import runtime_boot_keys
from hefra.runtime_bridge import (BackendUnavailable, RuntimeFheEngine, find_runtime_library,
                                  generate_prime_catalog, runtime_library_candidates)
from oracle import ckks, rns_math as rns
from oracle.boot import PublicEvaluator
from oracle.crypto_context import CryptoContext


X = np.array([-.5, .37, -.16, .49])
SCALE = float(2**45)


@pytest.fixture(scope='module')
def oracle_case():
    n = 16
    profile = BootstrapProfile(len(X), SCALE, packing='periodic')
    spec = generate_prime_catalog(n, profile.depth(n)+2)
    ctx = CryptoContext(n, spec.working_prime_universe, spec.ordered_P, spec.basis_at_level, spec.digit_partition)
    sk = ckks.keygen(ctx, 17)
    p = build_program(n, ctx.basis_at_level, profile)
    steps = {op.attrs['step'] for op in p.ops if op.name == 'fhe.rotate'}
    server = PublicEvaluator(ctx, ckks.evk_gen_relin(sk, ctx, 23),
                             {k: ckks.evk_gen_rot(k, sk, ctx, 24+k) for k in steps},
                             ckks.evk_gen_conj(sk, ctx, 83))
    ct = ckks.encrypt(np.resize(X, n//2), spec.working_prime_universe, SCALE, sk, ctx, 35)
    while ct.basis != ctx.basis_at_level[0]:
        q = ct.basis[-1]
        pt = ckks.encode_pt([1.]*(n//2), ct.basis, q, ctx=ctx)
        ct = ckks.rescale_next(ckks.mul_plain(ct, pt, q))
    return ct, BootstrapKeys(profile, server), sk


def test_oracle_bootstrap(oracle_case, monkeypatch):
    ct, keys, sk = oracle_case
    ctx = ct.ctx
    values = np.resize(X, ctx.N//2)
    assert ct.basis == ctx.basis_at_level[0]
    # ModRaise alone is NOT a refresh. Check the component lifts themselves,
    # including their sign, and witness a nonzero carry on a retained coefficient.
    before = keys.evaluator.intt_components(ct)
    raised = rns_mod_raise(before, ctx.basis_at_level[-1], keys.evaluator)
    for a, b in zip(before, raised, strict=True):
        assert rns.centered_crt(a, a.basis) == rns.centered_crt(b, b.basis)
    up = keys.evaluator.pack_ntt(raised, ct)
    def phase(x):  # client-side test witness only
        s = rns.ntt(rns.Poly.from_coeffs(sk.coeffs, x.basis, ctx))
        return rns.centered_crt(rns.intt(rns.poly_madd(x.components[1], s, x.components[0])), x.basis)
    diff = np.array(phase(up), dtype=object) - phase(ct)
    assert all(diff % ct.basis[0] == 0) and any(diff[::ctx.N//(2*len(X))])
    with monkeypatch.context() as m:
        for name in ('encrypt', 'decrypt', 'keygen', '_evk_gen'):
            m.setattr(ckks, name, lambda *args: pytest.fail('oracle used client capability'))
        refreshed = bootstrap(ct, keys)
    assert refreshed.basis == ctx.basis_at_level[2]
    np.testing.assert_allclose(ckks.decrypt(refreshed, sk, ctx), values, atol=1e-3, rtol=0)
    sq = ckks.rescale_next(ckks.relin(ckks.mul(refreshed, refreshed), keys.evaluator.relin))
    np.testing.assert_allclose(ckks.decrypt(sq, sk, ctx), values**2, atol=1e-3, rtol=0)


def test_stage1_decomposition(oracle_case, tmp_path):
    from hefra.stage1 import (CryptoContext as S1Context, NumericWarning, Profile, Stage1Error,
                              compile_stage1, evaluate_artifact)
    from hefra.stage1.ir import Builder, FheCT
    from hefra.stage1.passes import (fhe_expand_and_inline, fhe_level_and_scale_plan,
                                    verify_fhe_crypto_contract)
    from dataclasses import replace

    ct, keys, _ = oracle_case
    c = ct.ctx
    ctx = S1Context(c.N, c.working_prime_universe, c.ordered_P, c.basis_at_level, c.digit_partition,
                    security_profile='test-only-ternary')
    b = Builder('refresh', (FheCT(level=0, scale=SCALE),))
    source = b.finish(b.emit('fhe.bootstrap', b.args, (FheCT(),), {'target_level': 2}))
    prof = Profile(bottom_scale=SCALE)
    with pytest.raises(Stage1Error, match='unverified'):
        compile_stage1(source, tmp_path/'denied', context=ctx, profile=prof)
    planned = fhe_level_and_scale_plan(fhe_expand_and_inline(source, ctx, bootstrap_profile=keys.profile), ctx, prof)
    with pytest.raises(Stage1Error, match='unverified'):
        verify_fhe_crypto_contract(planned, ctx, prof)
    with pytest.raises(Stage1Error, match='standalone'):
        verify_fhe_crypto_contract(replace(planned, boot_sites=()), ctx, prof, bootstrap_profile=keys.profile)
    ops = planned.program.ops
    i = next(i for i, o in enumerate(ops) if o.name == 'fhe.rotate')
    forged = ops[:i] + (replace(ops[i], attrs={'step': -1}),) + ops[i+1:]
    with pytest.raises(Stage1Error, match='bootstrap attributes'):
        verify_fhe_crypto_contract(replace(planned, program=replace(planned.program, ops=forged)), ctx, prof,
                                   bootstrap_profile=keys.profile)
    with pytest.warns(NumericWarning, match='Unknown'):
        artifact = compile_stage1(source, tmp_path/'boot', context=ctx, profile=prof, bootstrap_profile=keys.profile)
    names = [o.name for o in artifact.program.ops]
    assert names.count('rns.mod_raise') == 2 and all(n.startswith('rns.') and n != 'rns.opaque_call' for n in names)
    impl = keys.evaluator
    evks = {'ks.relin': impl.relin, f'ks.conj.{2*c.N-1}': impl.conj,
            **{f'ks.rot.{k.galois_elt}': k for k in impl.rotations.values()}}
    actual, = evaluate_artifact(artifact.root, [ct], evks=evks)
    ref = bootstrap(ct, keys)
    assert actual.scale == ref.scale and actual.basis == ref.basis
    assert [p.limbs for p in actual.components] == [p.limbs for p in ref.components]

    # Planning only: inspect Stage 2 placement without claiming a two-GPU run.
    from hefra.stage2 import inject_topology, lower_to_flow
    from hefra.stage2.pipeline import _adapt
    targets = Path(__file__).resolve().parents[1] / 'targets'
    query = inject_topology(targets/'2x_h100_nvlink.toml', targets/'default_profile.toml')
    logical, _ = _adapt(artifact, 8)
    flow = lower_to_flow(logical, query)
    lifts = [op for op in flow.ops if op.attrs.get('kernel') == 'mod_raise']
    assert len(lifts) == 4 and len({op.device for op in lifts}) == 2
    assert {q for op in lifts for q in op.outputs[0].basis} == set(c.working_prime_universe)


@pytest.mark.parametrize('backend', ['cpu', 'cuda', 'cuda_multi_p2p', 'cuda_multi_staged'])
def test_runtime_bootstrap(backend, monkeypatch):
    n = 1024
    values = np.pad(X, (0, n//2-len(X)))  # v0 compact, NOT periodic
    profile = BootstrapProfile(len(X), SCALE)
    paths = [find_runtime_library()]
    override = os.environ.get('HEFRA_CUDA_RUNTIME_LIB' if backend != 'cpu' else 'HEFRA_RUNTIME_LIB')
    if override:
        paths = [override]
    elif backend != 'cpu':
        paths += list(map(str, runtime_library_candidates()))
    for lib in dict.fromkeys(paths):
        try:
            ctypes.CDLL(lib)
            engine = RuntimeFheEngine(n//2, profile.depth(n)+2, backend=backend, lib_path=lib, seed=19)
            break
        except BackendUnavailable:
            continue  # e.g. a single visible device or no peer link
        except OSError:
            if override:
                raise
    else:
        pytest.skip(f'no native {backend} RNS backend')
    with engine:
        ct = engine.encrypt(values, SCALE)
        while ct.level:
            ct = engine.rescale(engine.mul_plain(ct, np.ones(n//2), scale=ct.basis[-1]))
        assert ct.level == 0
        keys = runtime_boot_keys(engine, profile, post_relin_levels=(2, 1))
        assert not {'_secret', '_secret_ntt', '_seed'}.intersection(vars(keys.evaluator))
        def forbidden(*args, **kwargs):
            pytest.fail('client-only operation called during bootstrap')
        with monkeypatch.context() as m:
            for method in ('encrypt', 'decrypt', '_eval_key', '_secret_poly', 'export_ciphertext'):
                m.setattr(RuntimeFheEngine, method, forbidden)
            refreshed = bootstrap(ct, keys)
            server = keys.evaluator
            sq = server.rescale(server.square(refreshed))
            fourth = server.rescale(server.square(sq))
        for level, out, wanted in ((2, refreshed, values), (1, sq, values**2), (0, fourth, values**4)):
            assert out.level == level
            np.testing.assert_allclose(engine.decrypt(out), wanted, atol=1e-2, rtol=0)
