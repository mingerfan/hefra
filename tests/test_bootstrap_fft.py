"""B4.4 full-slot radix-2 refresh. Tiny rings use an independent integer oracle;
large rings check client-side complex error and export exact CPU ciphertexts.
No key or client is passed to the compiled computation except public EVKs.
"""
from dataclasses import replace
from hashlib import sha256
from itertools import count, islice
import math
import os
from pathlib import Path
from random import Random
from time import perf_counter

import pytest

from oracle import bootstrap, ckks
from oracle.crypto_context import CryptoContext, _is_prime
from test_bootstrap_native import _context, _check_cpu
from test_m0_golden import BUILTINS, U64
from test_stage1_native import _evaluate, _exact, _ops, _reload

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
SCALE = 2.**51


def _catalog(n):
    # Public, reproducible test primes. This Q||P is NOT a safe parameter set.
    def primes(bits, length):
        return tuple(islice(filter(_is_prime, count(2**bits-2*n+1, -2*n)), length))

    depth = 2*(n.bit_length()-2) + bootstrap.DEGREE + bootstrap.doublings(n)
    high = primes(59, depth+7)
    q = primes(60, 1) + primes(51, 2) + high[:depth]
    return CryptoContext(n, q, high[depth:], tuple(q[:k+1] for k in range(len(q))),
                         tuple(q[k:k+6] for k in range(0, len(q), 6)))


def _compile(root, ctx, *, again=False, named=False):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import BootstrapProfile, NumericWarning, Profile, compile_stage1
    logn = ctx.N.bit_length()-1
    bp = BootstrapProfile(slots=ctx.N//2, transform='radix2')
    assert bp.depth == len(ctx.basis_at_level)-3

    @fhe_func(logN=logn, input_bounds={'x': 1.})
    def graph(x: fhe.Ciphertext):
        y = fhe.bootstrap(x, target_level=None if named else 2)
        w = y**4
        if again:
            return y, w, fhe.bootstrap(w, target_level=1)
        return y, w

    with pytest.warns(NumericWarning, match='bootstrap'):
        if named:
            compile_stage1(graph, root, context=_context(ctx), profile=Profile(bottom_scale=SCALE),
                           bootstrap_passes=['hefra-bootstrap-dense', 'hefra-bootstrap-radix2'])
        else:
            compile_stage1(graph, root, context=_context(ctx), profile=Profile(bottom_scale=SCALE, drift_band=8.1),
                           bootstrap_profile=bp)
    artifact = _reload(root)
    m = artifact.manifest
    sites = 2 if again else 1
    assert m['recipes'] == [bp.fingerprint()]*sites and m['numerical_status'] == m['conditional_status'] == 'Unknown'
    assert not m['imports'] and not m['custom_contracts'] and not m['raw_blobs'] and not m['research']
    assert len(_ops(artifact.module, 'rns.mod_raise')) == 2*sites
    steps = {sign*(1 << j) % bp.slots for sign in (-1, 1) for j in range(logn-1)}
    assert {r['galois_elt'] for r in m['evks'] if r['kind'] == 'rot'} == {pow(5, k, 2*ctx.N) for k in steps}
    assert {r['kind'] for r in m['evks']} == {'rot', 'relin', 'conj'}
    assert all(v['keyset'] == m['interface']['inputs'][0]['keyset'] for v in (*m['interface']['outputs'], *m['evks']))
    return artifact


def _values(n, seed):
    rng = Random(seed)
    return [complex(rng.uniform(-.5, .5), rng.uniform(-.5, .5)) for _ in range(n//2)]


def test_radix2_admission(tmp_path):
    from hefra.stage1 import BootstrapProfile, Profile, Stage1Error, compile_stage1
    from test_bootstrap_contract import _model
    bp = BootstrapProfile(4, transform='radix2')
    dense = BootstrapProfile(4)
    for key in ('recipe_id', 'recipe_sha256', 'template_sha256'):
        assert bp.fingerprint()[key] != dense.fingerprint()[key]
    for slots, transform in ((512, 'dense'), (1024, 'radix2'), (4, 'fft'), (4, True)):
        with pytest.raises(Stage1Error, match='unsupported'):
            BootstrapProfile(slots, transform=transform)
    assert [BootstrapProfile(s, transform='radix2').depth for s in (512, 2048)] == [41, 47]

    ctx = _context(_catalog(8))
    profile = Profile(bottom_scale=SCALE, drift_band=8.1)
    # Keep a valid nested prime chain, but swap the last work and first
    # refresh primes. A check of only q0 or the total bit count would miss it.
    q = ctx.working_prime_universe
    q = q[:2] + (q[3], q[2]) + q[4:]
    swapped = replace(ctx, working_prime_universe=q, basis_at_level=tuple(q[:i+1] for i in range(len(q))))
    for catalog, numeric, message in (
        (swapped, profile, '51-bit work'),
        (ctx, replace(profile, bottom_scale=SCALE/2), '51-bit work'),
        (ctx, replace(profile, drift_band=2.), 'drift band'),
        (ctx, replace(profile, b_min=52.), 'below b_min'),
    ):
        with pytest.raises(Stage1Error, match=message):
            compile_stage1(_model(), tmp_path/'bad.s1', context=catalog, profile=numeric, bootstrap_profile=bp)
        assert not (tmp_path/'bad.s1').exists()


@pytest.mark.parametrize('n', (8, 16))
def test_radix2_against_integer_oracle(tmp_path, n):
    ctx = _catalog(n)
    artifact = _compile(tmp_path/'model.s1', ctx)
    sk = ckks.keygen(ctx, 17)
    values = _values(n, 41)
    x = ckks.encrypt(values, ctx.basis_at_level[0], SCALE, sk, ctx, 23)
    relin, conj = ckks.evk_gen_relin(sk, ctx, 29), ckks.evk_gen_conj(sk, ctx, 31)
    rotations = {k: ckks.evk_gen_rot(k, sk, ctx, 37+k) for k in range(1, n//2)}
    y = bootstrap.refresh_radix2(x, relin=relin, rotations=rotations, conj=conj)
    w = y
    for _ in range(2):
        w = ckks.rescale_next(ckks.relin(ckks.mul(w, w), relin))
    keys = {(k.kind, k.galois_elt): k for k in (relin, conj, *rotations.values())}
    evks = {r['key_name']: keys[r['kind'], r['galois_elt']] for r in artifact.manifest['evks']}
    for got, want, power in zip(_evaluate(artifact, [x], evks), (y, w), (1, 4), strict=True):
        _exact(got, want)
        assert ckks.decrypt(got, sk, ctx) == pytest.approx([v**power for v in values], rel=0, abs=1e-5)
    _check_cpu(tmp_path, artifact, x, evks, (y, w))

    from hefra.cache import canonical_json
    from hefra.stage1 import Stage1Error, verify_rns_artifact
    fake = dict(artifact.manifest, numerical_status='Verified', conditional_status='Verified', diagnostic=None)
    (artifact.root/'manifest.json').write_bytes(canonical_json(fake))
    with pytest.raises(Stage1Error, match='cannot certify'):
        verify_rns_artifact(artifact.root)


def _large(root, n, *, again=False):
    from benchmarks._ckks_client import CkksClient
    from hefra.stage1 import scale_from_bits
    from hefra.stage2 import compile_stage2_cpu, inspect_bundle, run_cpu_bundle
    ctx = _catalog(n)
    t = perf_counter()
    artifact = _compile(root/'model.s1', ctx, again=again, named=True)
    m = artifact.manifest
    print(f'N={n}: Stage 1 + reload {perf_counter()-t:.2f}s; {len(m["pt_blobs"])} plaintexts, '
          f'{sum(r["byte_len"] for r in m["pt_blobs"])} PT bytes', flush=True)
    client = CkksClient(ctx, U64, seed=17)
    try:
        ids, mounts = client.provision_evks(m['evks'], root/'evks', workers=1)
        t = perf_counter()
        store = root/'params'
        path = compile_stage2_cpu(artifact.root, root/'cpu.hefra', residue_format=U64,
                                  param_store_dir=store, evk_content_ids=ids)
        print(f'N={n}: Stage 2 CPU {perf_counter()-t:.2f}s; {len(ids)} EVKs, '
              f'{sum(Path(p).stat().st_size for p in mounts.values())} EVK bytes', flush=True)
        plan, = inspect_bundle(path)['plans'].values()
        assert plan['vm_format'] == 'HVM1' and plan['metadata']['numerical_status'] == 'Unknown'
        values = _values(n, 41)
        x = client.encrypt(values, ctx.basis_at_level[0], SCALE, nonce=23)
        results, _, stats = run_cpu_bundle(path, x, allowlist=BUILTINS, residue_format=U64,
                                           bundle_sha256=sha256(path.read_bytes()).digest(),
                                           param_store_dir=store, mounts=mounts)
        assert stats.invocations_completed == 1 and stats.live_allocations == 0
        errors = []
        checks = [(2, 1), (0, 4)]
        if again:
            checks.append((1, 4))
        for out, port, (level, power) in zip(results, m['interface']['outputs'], checks, strict=True):
            assert tuple(port['basis']) == ctx.basis_at_level[level]
            scale = scale_from_bits(port['scale_bits'])
            if level == 0:
                assert scale != SCALE  # second refresh must consume this drifted input
            got = client.decrypt(out, port['basis'], scale)
            err = [abs(a-b**power) for a, b in zip(got, values, strict=True)]
            assert all(map(math.isfinite, err))
            errors.append(max(err))
        print(f'N={n}: CPU max complex errors {errors}', flush=True)
        assert max(errors) < 1e-5
        return artifact, x, results, ids, mounts
    finally:
        client.close()


@pytest.mark.skipif(os.environ.get('HEFRA_TEST_BOOTSTRAP_LARGE') != '1', reason='large CKKS integration fixtures')
@pytest.mark.parametrize('n', (1024, 4096))
def test_large_radix2(tmp_path, n):
    named, *_ = _large(tmp_path, n, again=True)
    legacy = _compile(tmp_path/'legacy.s1', _catalog(n), again=True)
    for key in ('interface', 'evks', 'recipes', 'pt_blobs'):
        assert named.manifest[key] == legacy.manifest[key]
    assert named.manifest['bootstrap']['expansion_sha256'] == legacy.manifest['bootstrap']['expansion_sha256']
