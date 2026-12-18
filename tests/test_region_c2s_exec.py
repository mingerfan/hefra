"""Step 6e: direct RNS ABI, authorized Flow lowering, CPU Golden and offline HDS1."""
from array import array
from collections import Counter
from contextlib import closing
import ctypes as ct
from dataclasses import replace
from functools import reduce
from hashlib import sha256
from math import prod
import os
from pathlib import Path
import shutil
import struct

import numpy as np
import pytest

from test_s2c_real import _ctx
from test_stage2_multigpu import OFFLINE, _require_sm70, _verify, cubin_cache
from test_m2_multigpu_golden import _async_hds

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
FORMATS = ('canonical_u32_le', 'canonical_u64_le')


@pytest.mark.parametrize('word,primes', [
    (ct.c_uint32, (4267442177, 4293918721, 1073479681, 2147352577, 4266393601)),
    (ct.c_uint64, (1152921504598720513, 1125899903827969, 1152921504606584833,
                   288230376147386369, 1152921504595968001)),
])
def test_embed_p_abi(word, primes):
    from benchmarks._ckks_client import _Call, _Runtime
    assert ct.sizeof(_Call) == 80 and _Call.indices.offset == 24
    lib, ctx = _Runtime(None), ct.c_void_p()
    n, l, w = 64, len(primes), ct.sizeof(word)
    assert lib.create(n, l, (ct.c_uint64*l)(*primes), w//4, ct.byref(ctx)) == 0
    try:
        for d in range(1, l):
            # Exactly adjacent input/output spans in one allocation. No P input.
            a = (word*((2*l-d)*n))()
            x = [(q-1-j if j else 0) for q in primes[:-d] for j in range(n)]
            a[:len(x)] = x
            a[len(x):] = [1]*(l*n)
            p = ct.addressof(a)
            args = dict(abi=1, size=80, op=17, arg=d, a=p, out=p+w*len(x), scale=float('nan'))
            assert lib.run(ctx, ct.byref(_Call(**args))) == 0
            assert a[:len(x)] == x
            assert a[len(x):] == [z*prod(primes[-d:]) % primes[i//n] for i, z in enumerate(x)] + [0]*(d*n)
            for bad in [dict(abi=2), dict(size=79), dict(size=81), dict(op=18), dict(arg=0), dict(arg=l),
                        dict(arg=2**32-1), dict(count=1), dict(indices=p), dict(b=p), dict(c=p), dict(out1=p),
                        dict(a=None), dict(out=None), dict(a=p+1), dict(out=p+1), dict(out=args['out']-w),
                        dict(a=2**64-w), dict(out=2**64-w)]:
                assert lib.run(ctx, ct.byref(_Call(**(args | bad)))) == 1, bad
    finally:
        lib.destroy(ctx)


@pytest.fixture(scope='module')
def small(tmp_path_factory):
    from benchmarks.ckks_bootstrap.c2s_layer0_double_exec import build_region
    from hefra.stage1 import NumericWarning
    with pytest.warns(NumericWarning, match='Unknown'):
        return build_region(replace(_ctx(), N=64, security_profile='test-only-ternary'),
                            tmp_path_factory.mktemp('region')/'small.s1')


def _reference(x):
    """Five inverse butterflies, not the diagonal builder or the BSGS evaluator."""
    y = x.copy()
    for h in (16, 8, 4, 2, 1):
        for j in range(h):
            w = np.exp(-1j*np.pi*pow(5, j, 8*h)/(4*h))
            for k in range(j, 32, 2*h):
                a, b = y[k], y[k+h]
                y[k], y[k+h] = a+b, (a-b)*w
    return y


def _oracle(a, f):
    """Replay 6b with actual N=64 ciphertext, QP tables and noisy EVKs.

    Python integer CRT and the independent limb NTT; no Hefra arithmetic.
    Deliberately decompose afresh rather than sharing the baby digits.
    """
    from oracle import ckks, rns_math as r
    from oracle.crypto_context import CryptoContext
    c = a.context
    q, p = c.working_prime_universe, c.ordered_P
    ctx = CryptoContext(64, q, p, c.basis_at_level, c.digit_partition)
    qp = q+p

    def poly(rows, basis=qp):
        return r.Poly(basis, rows, 'ntt', ctx)

    def embed(rows):
        return poly([[(int(z)*prod(p)) % m for z in row] for m, row in zip(q, rows, strict=True)] +
                    [[0]*64]*len(p))

    def switch(u, high, step):
        g = pow(5, step, 128)
        rows = np.fromfile(f.files[f'ks0.rot.{g}'], '<u4').reshape(4, 54, 2, 64)
        key = ckks.EvaluationKey(ctx, 0, 'rot', g, tuple((poly(d[:, 0]), poly(d[:, 1])) for d in rows))
        digits = {i: r.ntt(r.mod_up(high, q, i, ctx)) for i in range(4)}
        b, v = r.key_switch_inner(digits, key, tuple(digits))
        return tuple(r.automorphism(x, g, 'ntt') for x in (r.poly_add(u, b), v))

    def project(v):
        return r.mod_down(r.intt(v), q, ctx)

    x, y = np.asarray(f.x).reshape(2, 43, 64)
    babies = [(embed(x), embed(y))]+[switch(embed(x), r.intt(poly(y, q)), i) for i in range(1, 8)]
    buckets = []
    for g in range(0, 32, 8):
        pts = [poly(np.fromfile(f.files[g+i], '<u4').reshape(54, 64)) for i in range(8)]
        u, v = (reduce(r.poly_add, (r.poly_mul(b[k], pt) for b, pt in zip(babies, pts, strict=True)))
                for k in (0, 1))
        buckets.append(switch(u, project(v), g) if g else (u, v))
    return [z for parts in zip(*buckets, strict=True) for row in r.ntt(project(reduce(r.poly_add, parts))).limbs for z in row]


def test_region_dual_and_6b_oracle(small, tmp_path):
    from benchmarks.ckks_bootstrap import c2s_layer0_double_exec as bench
    x = bench.q34.samples(41)[:32]
    left, right = (bench.cpu_d(tmp_path/fmt, tmp_path, small, fmt, x, _reference(x)) for fmt in FORMATS)
    assert left.row['max_abs_error'] == right.row['max_abs_error'] < 1e-8
    assert array('Q', left.x) == right.x and array('Q', left.y) == right.y
    assert left.y.tolist() == _oracle(small, left)
    for key in left.files:
        bench.wide._check_files(left.files[key], right.files[key])


def test_full_bootstrap_dual(small, tmp_path):
    from benchmarks.ckks_bootstrap import c2s_layer0_double_exec as bench
    from hefra.stage1 import scale_from_bits
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    m = small.manifest
    src, = m['interface']['inputs']
    dst, = m['interface']['outputs']
    x = bench.q34.samples(41)[:32]
    results = []
    for fmt in FORMATS:
        store = tmp_path/fmt
        with closing(bench.CkksClient(small.context, fmt, seed=17)) as client:
            ids, mounts = client.provision_evks(m['evks'], tmp_path/'evk', workers=1)
            cipher = client.encrypt(x, src['basis'], scale_from_bits(src['scale_bits']), nonce=43)
            path = compile_stage2_cpu(small, tmp_path/(fmt+'.hefra'), residue_format=fmt, allow_research=True,
                                      evk_content_ids=ids, param_store_dir=store)
            words, _, stats = run_cpu_bundle(path, cipher, bundle_sha256=sha256(path.read_bytes()).digest(),
                                              residue_format=fmt, allowlist=bench.CPU_BUILTINS, mounts=mounts,
                                              param_store_dir=store, output_words=128*len(dst['basis']), allow_research=True)
            assert not stats.live_allocations
            y = array(cipher.typecode, words)
            decoded = client.decrypt(y, dst['basis'], scale_from_bits(dst['scale_bits']))
            assert max(abs(x.real-decoded)) < 1e-3  # includes R32 sine curvature and imaginary leakage
            results.append(y)
    assert array('Q', results[0]) == results[1]


def _ids(request):
    return {r['key_name']: sha256(r['key_name'].encode()).hexdigest() for r in request['evks']}


@pytest.mark.parametrize('fmt', FORMATS)
def test_consumption_rejects_corruption(small, tmp_path, fmt):
    from hefra.stage1 import Stage1Error, verify_rns_artifact
    from hefra.stage2 import compile_stage2_cpu
    src = tmp_path/'copy'
    shutil.copytree(small.root, src)
    rec = next(r for r in small.manifest['pt_blobs'] if r['pt_id'].startswith('c2s0_31_'))
    path = src/'pt'/(rec['sha256']+'.bin')
    data = path.read_bytes()
    path.chmod(0o600)
    path.write_bytes(data[:-1]+bytes([data[-1]^1]))
    a = verify_rns_artifact(src, allow_research=True)  # control-only verification still passes
    out = tmp_path/'bad.hefra'
    with pytest.raises(Stage1Error, match='research'):
        compile_stage2_cpu(a, out, c2s0_only=True)
    with pytest.raises(Stage1Error, match='QP PT'):
        compile_stage2_cpu(a, out, c2s0_only=True, residue_format=fmt, allow_research=True, evk_content_ids=_ids)
    assert not out.exists()


def test_no_path_reread(small, tmp_path, monkeypatch):
    from hefra import stage1
    from hefra.stage2 import compile_stage2_cpu
    src, store = tmp_path/'copy', tmp_path/'params'
    shutil.copytree(small.root, src)
    consume, seen = stage1.consume_qp_plaintexts, []

    def once(a):
        for name, data in consume(a):
            h = sha256(data).hexdigest()
            path = src/'pt'/(h+'.bin')
            path.chmod(0o600)
            path.write_bytes(bytes(len(data)))
            seen.append(h)
            yield name, data

    monkeypatch.setattr(stage1, 'consume_qp_plaintexts', once)
    compile_stage2_cpu(src, tmp_path/'ok.hefra', c2s0_only=True, allow_research=True, evk_content_ids=_ids,
                       param_store_dir=store, residue_format=FORMATS[1])
    assert len(seen) == 32
    assert all(sha256((store/'pt'/(h+'.bin')).read_bytes()).hexdigest() == h for h in seen)


def test_no_cross_boundary_cse(small, tmp_path, monkeypatch):
    from hefra.stage2 import native
    simplify = native.simplify_rns

    def escape(module, params):
        simplify(module, params)
        ops = [v.operation for v in native._block(native._host(module)).operations]
        embed = next(op for op in ops if op.name == 'rns.embed_p')
        # Leak an interior Q limb through an otherwise type-correct tail INTT.
        tail = next(op for op in ops[ops.index(embed):] if op.name == 'rns.rescale_last')
        tail.operands[0].owner.operands[0] = embed.operands[0]
        assert module.operation.verify()

    monkeypatch.setattr(native, 'simplify_rns', escape)
    with pytest.raises(ValueError, match='cross-region'):
        native.compile_stage2_cpu(small, tmp_path/'bad.hefra', allow_research=True, evk_content_ids=_ids)


@OFFLINE
@pytest.mark.parametrize('sm', (70, 80))
@pytest.mark.parametrize('fmt', FORMATS)
def test_offline(sm, fmt, small, tmp_path, cubin_cache):
    from hefra.stage2 import compile_stage2_cuda, inspect_bundle
    if sm == 70:
        _require_sm70()
    target = '1x_v100_pcie.toml' if sm == 70 else '1x_a800_pcie.toml'
    path = compile_stage2_cuda(small, tmp_path/'model.hefra', hw_query=Path(__file__).parents[1]/'targets'/target,
                               residue_format=fmt, async_queues=True, parameter_residency='resident',
                               cache_dir=cubin_cache, evk_content_ids=_ids, c2s0_only=True, allow_research=True)
    image = path.read_bytes()
    _verify(image, fmt)
    report = inspect_bundle(path)
    plan, = report['plans'].values()
    meta = plan['metadata']
    assert meta['resources']['target_sm'] == sm
    sections = {r['id']: image[r['offset']:r['offset']+r['length']] for r in report['toc']}
    _, desc, order = _async_hds(sections[meta['dispatch_table_id']], 1)
    sites = [desc[i] for i in order if not desc[i].flags & 1]
    counts = Counter(s.name for s in sites)
    suffix = fmt.split('_')[1]
    assert [counts[f'hefra_{op}_{suffix}'] for op in ('embed_p', 'mod_up', 'mod_down', 'ct_pack')] == [2, 16, 5, 1]
    for s in sites:
        if s.name == f'hefra_embed_p_{suffix}':
            assert (s.nbind, s.nconst) == (4, 2) and struct.unpack('<2Q', s.record[-16:]) == (64, 11)
            w = 4 if fmt == FORMATS[0] else 8
            spans = [struct.unpack_from('<IIQQ', s.record, 56+48*i) for i in range(4)]
            assert [z[3] for z in spans] == [43*64*w, 54*4*w, 43*11*2*w, 54*64*w]
            a, out = spans[0], spans[-1]
            assert a[0] == out[0] == 0 and (a[2]+a[3] <= out[2] or out[2]+out[3] <= a[2])


def test_legacy_nonregion_bundle(tmp_path):
    from benchmarks._single_track_driver import CPU_BUILTINS
    from hefra.dsl import fhe_func
    from hefra.stage1 import compile_stage1
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle

    @fhe_func(logN=6, input_bounds={'x': .5}, input_types={
        'x': '!fhe.ct<ctx=@ctx0, keyset=@ks0, level=3, ncomp=2, scale=1.099511627776e12:f64>'})
    def double(x):
        return x+x

    ctx = replace(_ctx(), N=64, security_profile='test-only-ternary')
    a = compile_stage1(double, tmp_path/'legacy.s1', context=ctx)
    with pytest.raises(ValueError, match='verified C2S'):
        compile_stage2_cpu(a, tmp_path/'bad', c2s0_only=True, allow_research=True)
    path = compile_stage2_cpu(a, tmp_path/'model.hefra', residue_format=FORMATS[0])
    shutil.rmtree(a.root)
    image = path.read_bytes()
    assert image[:4] == b'HFR0' and b'HVM1' in image and b'embed_p' not in image
    x = array('I', range(128*6))
    words, _, _ = run_cpu_bundle(path, x, bundle_sha256=sha256(image).digest(), allowlist=CPU_BUILTINS,
                                 residue_format=FORMATS[0])
    assert list(words) == [2*v for v in x]
