"""Stage 1 golden loop: lower, discard sources, reload, compare exact residues."""
from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from hefra import dsl
from hefra.dsl import fhe, host
from hefra.stage1 import (CryptoContext, NumericWarning, PrimeCatalog, Profile, Stage1Error,
                          compile_stage1, evaluate_artifact, scale_bits, verify_rns_artifact)
from hefra.stage1.custom_call import (CustomCall, CustomContract, CustomRegistry, NumericalTransfer,
                                      SelfAddTemplate)
from hefra.stage1.evaluator import encode_coeff
from hefra.stage1.ir import Builder, FheCT, RnsPoly, parse_mlir, print_mlir
from hefra.stage1.passes import fhe_expand_and_inline, fhe_level_and_scale_plan
from oracle import ckks, rns_math as rns
from oracle.crypto_context import CryptoContext as OracleContext
from test_oracle import Q64, P64, Q32, P32


def catalog(dual=False, N=8):
    q, p, sizes = (Q32, P32, [3, 5, 7]) if dual else (Q64, P64, [1, 2, 3])
    return CryptoContext(N, q, p, tuple(q[:s] for s in sizes), tuple(q[i:i+2] for i in range(0, len(q), 2)),
                         'dual' if dual else 'single', 'test-only-ternary')


def oracle_context(ctx):
    return OracleContext(ctx.N, ctx.working_prime_universe, ctx.ordered_P, ctx.basis_at_level, ctx.digit_partition)


def profile_for(ctx):
    return Profile(bottom_scale=float(2**58 if ctx.catalog == 'dual' else 2**40))


def exact(a, b):
    assert scale_bits(a.scale) == scale_bits(b.scale)
    assert a.keyset == b.keyset and a.basis == b.basis and len(a.components) == len(b.components)
    assert tuple(p.limbs for p in a.components) == tuple(p.limbs for p in b.components)


def keys(c, sk):
    return {'ks.relin': ckks.evk_gen_relin(sk, c, 7),
            'ks.rot.5': ckks.evk_gen_rot(1, sk, c, 8),
            f'ks.rot.{pow(5, -1, 2*c.N)}': ckks.evk_gen_rot(-1, sk, c, 9),
            f'ks.conj.{2*c.N-1}': ckks.evk_gen_conj(sk, c, 10)}


@pytest.mark.parametrize('dual', [False, True], ids=['single64', 'dual32'])
def test_reload_without_frontend_or_weights(tmp_path, monkeypatch, dual):
    ctx = catalog(dual)
    profile = profile_for(ctx)
    s = ctx.ladder(profile.bottom_scale)[-1]
    frontend, raw = tmp_path/'frontend.py', tmp_path/'weights.f64'
    raw.write_bytes(struct.pack('<4d', .5, -.25, .375, .75))
    frontend.write_text('from hefra import dsl\nfrom hefra.dsl import fhe\n'
                        '@dsl.fhe_func(logN=3, input_bounds={"x": .5})\n'
                        'def model(x: fhe.Ciphertext):\n'
                        '  q = fhe.square(x)\n'
                        '  l = fhe.rotate(q, 1)\n'
                        '  r = fhe.rotate(q, -1)\n'
                        f'  w = fhe.const_raw("weight", path={str(raw)!r}, shape=(4,))\n'
                        '  return l, r, fhe.conjugate(l+r)*w\n')
    spec = importlib.util.spec_from_file_location('fixture', frontend)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path/'model.s1'
    # External-file slot ranges are unspecified, so the numerical gate warns.
    with pytest.warns(NumericWarning, match='Unknown'):
        a = compile_stage1(module.model, root, context=ctx, profile=profile)
    del module
    frontend.unlink()
    raw.unlink()
    assert len(list((root/'raw_blobs').glob('*.bin'))) == 1
    mlir = (root/'program.rns.mlir').read_text()
    assert 'fhe.' not in mlir and 'flow.' not in mlir and str(tmp_path) not in mlir
    assert print_mlir(parse_mlir(mlir)) == mlir
    assert '!rns.poly<ctx=@ctx0, basis=#rns.basis<ids=[' in mlir
    for line in mlir.splitlines():
        assert 'residue_format' not in line
    byte_count = 0
    original = Path.open

    def count_payload(p, *args, **kwargs):
        nonlocal byte_count
        if p.suffix == '.bin':
            byte_count += 1
        return original(p, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', count_payload)
    assert verify_rns_artifact(root).root_digest == a.root_digest
    assert byte_count == 0
    c = oracle_context(ctx)
    sk = ckks.keygen(c, 32)
    evks = keys(c, sk)
    slots = [.125+.0625j, -.1875, .25-.125j, .375+.125j]
    x = ckks.encrypt(slots, c.basis_at_level[-1], s, sk, c, 21)
    q = ckks.rescale_next(ckks.relin(ckks.mul(x, x), evks['ks.relin']))
    l, r = ckks.rotate(q, 1, evks['ks.rot.5']), ckks.rotate(q, -1, evks['ks.rot.13'])
    z = ckks.conjugate(ckks.add(l, r), evks['ks.conj.15'])
    u = (ctx.divisor(1)*profile.bottom_scale)/z.scale
    expected = ckks.rescale_next(ckks.mul_plain(z, ckks.encode_pt([.5, -.25, .375, .75], z.basis, u, ctx=c), u))
    got = evaluate_artifact(root, [x], evks=evks)
    assert byte_count == 1
    for g, e in zip(got, (l, r, expected), strict=True):
        exact(g, e)
    wanted = [(slots[(i+1)%4]**2+slots[(i-1)%4]**2).conjugate()*w for i, w in enumerate([.5, -.25, .375, .75])]
    assert ckks.decrypt(got[-1], sk, c) == pytest.approx(wanted, abs=1e-7)

    # Fresh Python process, with neither the DSL module nor source/weight paths.
    oracle_path = Path(__file__).resolve().parent
    script = '''
import sys
sys.path.insert(0, sys.argv[2])
from oracle import ckks
from oracle.crypto_context import CryptoContext
from hefra.stage1 import verify_rns_artifact, evaluate_artifact
root = sys.argv[1]
a = verify_rns_artifact(root)
c = a.context
c = CryptoContext(c.N, c.working_prime_universe, c.ordered_P, c.basis_at_level, c.digit_partition)
k = ckks.keygen(c, 32)
x = ckks.encrypt([.125+.0625j, -.1875, .25-.125j, .375+.125j], a.program.args[0].type.basis,
                 a.program.args[0].type.scale, k, c, 21)
import json
evks = {'ks.relin': ckks.evk_gen_relin(k, c, 7), 'ks.rot.5': ckks.evk_gen_rot(1, k, c, 8),
        'ks.rot.13': ckks.evk_gen_rot(-1, k, c, 9), 'ks.conj.15': ckks.evk_gen_conj(k, c, 10)}
print(json.dumps([[p.limbs for p in out.components] for out in evaluate_artifact(root, [x], evks=evks)]))
'''
    payload = subprocess.check_output([sys.executable, '-c', script, str(root), str(oracle_path)], cwd=tmp_path)
    assert json.loads(payload) == json.loads(json.dumps([[p.limbs for p in v.components] for v in got]))


@pytest.mark.parametrize('dual', [False, True])
@pytest.mark.parametrize('large', [False, True])
def test_x4_plus_x_confluence(tmp_path, dual, large):
    ctx = catalog(dual)
    profile = profile_for(ctx)
    f1, f2 = ctx.divisor(1), ctx.divisor(2)
    guess = math.exp((math.log(f1)+2*math.log(f2))/3)
    if large:
        s = guess * 1.02
    else:
        s = next(guess+i*math.ulp(guess) for i in range(-128, 129)
                 if 0 < abs((((guess+i*math.ulp(guess))**2/f2)**2/f1)/(guess+i*math.ulp(guess))-1) <= 4*2**-52)

    @dsl.fhe_func(logN=3, input_types={'x': FheCT(scale=s)}, input_bounds={'x': [-.5, .5]})
    def graph(x):
        q = fhe.square(fhe.square(x))
        return q+x, x, q

    p = fhe_level_and_scale_plan(fhe_expand_and_inline(graph.trace(), ctx), ctx, profile)
    ops = [op for op in p.program.ops if op.name == 'fhe.reinterpret_scale']
    if large:
        plain, = [op for op in p.program.ops if op.name == 'fhe.mul_plain']
        assert scale_bits(plain.operands[1].type.scale) == scale_bits((f1*p.program.returns[2].type.scale)/s)
        assert len([o for o in p.program.ops if o.name == 'fhe.rescale_next']) == 3
    else:
        assert len(ops) == 1 and not any(op.name == 'fhe.mul_plain' for op in p.program.ops)
        assert ops[0].operands[0].type.scale < ops[0].results[0].type.scale
    a = compile_stage1(graph, tmp_path/'model.s1', context=ctx, profile=profile)
    c = oracle_context(ctx)
    sk = ckks.keygen(c, 3)
    evks = keys(c, sk)
    values = [-.25, .125, .375, -.4375]
    x = ckks.encrypt(values, c.basis_at_level[-1], s, sk, c, 54)
    oracle_square = lambda x: ckks.rescale_next(ckks.relin(ckks.mul(x, x), evks['ks.relin']))
    q = oracle_square(oracle_square(x))
    if large:
        z = ckks.mod_drop(x, c.basis_at_level[1])
        u = (f1*q.scale)/s
        z = ckks.rescale_next(ckks.mul_plain(z, ckks.encode_pt([1.]*4, z.basis, u, ctx=c), u))
    else:
        z = ckks.mod_drop(x, q.basis)
    t = max(q.scale, z.scale)
    y = ckks.add(replace(q, scale=t), replace(z, scale=t))
    got = evaluate_artifact(a.root, [x], evks=evks)
    for g, e in zip(got, (y, x, q), strict=True):
        exact(g, e)
    assert ckks.decrypt(got[0], sk, c) == pytest.approx([i**4+i for i in values], abs=1e-7)


def test_real_chebyshev_and_numeric_states(tmp_path):
    ctx = catalog()
    profile = Profile(b_min=0, E_max=.1)
    # Four squares for T16; use a distinct ~40 bit prime at each level.
    q = Q64 + primes_below(2**40-3000, 2, 8)
    ctx = replace(ctx, working_prime_universe=q, basis_at_level=tuple(q[:i] for i in range(1,6)),
                  digit_partition=tuple((m,) for m in q))

    @dsl.fhe_func(logN=3, input_bounds={'x': [-1, 1]})
    def t16(x: fhe.Ciphertext):
        return fhe.poly_eval(x, [0.]*16+[1.], basis='chebyshev', domain=[-1, 1])

    a = compile_stage1(t16, tmp_path/'t16', context=ctx, profile=profile)
    assert a.interface['numerical']['conclusion'] == 'Proven Safe'
    assert a.program.returns[0].type.basis == q[:1]

    @dsl.fhe_func(logN=3, input_bounds={'x': {'real_interval': [-1, 1], 'error': 1e-6}})
    def t3(x: fhe.Ciphertext):
        return fhe.poly_eval(x, [0., 0., 0., 1.], basis='chebyshev')

    # Bottom headroom ~2: T3 stays in [-1,1], but the interval proof loses correlation.
    b = primes_below(2**42+400, 1, 8)[0]
    qs = (b, *q[1:3])
    c = replace(ctx, working_prime_universe=qs, basis_at_level=(qs[:1], qs[:2], qs), digit_partition=(qs,))
    with pytest.warns(NumericWarning, match='Unknown'):
        assert compile_stage1(t3, tmp_path/'t3', context=c, profile=profile).interface['numerical']['conclusion'] == 'Unknown'

    @dsl.fhe_func(logN=3, input_bounds={'x': {'real_interval': [0., 0.], 'error': 1e-6}})
    def repeated(x: fhe.Ciphertext):
        for _ in range(20):
            x = x+x
        return x

    with pytest.warns(NumericWarning, match='output error budget'):
        a = compile_stage1(repeated, tmp_path/'unknown', context=c, profile=profile)
    assert a.interface['numerical']['conclusion'] == 'Unknown'

    @dsl.fhe_func(logN=3, input_types={'x': FheCT(level=0, scale=1.)})
    def broken(x):
        z = (x-x)+float(b//3)
        return z+z

    with pytest.raises(Stage1Error, match='Proven Broken'):
        compile_stage1(broken, tmp_path/'broken', context=c, profile=profile)


def primes_below(start, count, n):
    from oracle.crypto_context import _is_prime
    m = ((start-1)//(2*n))*(2*n)+1
    primes = []
    while len(primes) < count:
        if _is_prime(m):
            primes.append(m)
        m -= 2*n
    return tuple(primes)


def test_nonlinear_anchors_and_host_boundary(tmp_path):
    ctx = catalog()

    @dsl.fhe_func(logN=3, input_bounds={'x': [-.75, .75]})
    def model(x: fhe.Ciphertext):
        return fhe.relu(x+.125)-.25

    @dsl.host_pipeline
    def pipeline(x, metadata):
        return model(x), host.ext_call('bench_summary', metadata, side_effect='io')

    assert pipeline.trace()['ops'][1]['op'] == 'ext_call'
    a = compile_stage1(model, tmp_path/'model.s1', context=ctx, host_pipeline=pipeline)
    assert a.interface['numerical']['conclusion'] == 'Proven Safe'
    assert a.interface['host_pipeline']['ops'][1]['callee'] == 'bench_summary'
    c = oracle_context(ctx)
    sk = ckks.keygen(c, 5)
    values = [-.5, .25, .375, -.625]
    x = ckks.encrypt(values, c.basis_at_level[-1], a.program.args[0].type.scale, sk, c, 9)
    result, = evaluate_artifact(a.root, [x], evks=keys(c, sk))
    assert ckks.decrypt(result, sk, c) == pytest.approx([.5*(v+.125)+.5*(v+.125)**2-.25 for v in values], abs=1e-7)

    @dsl.fhe_func(logN=3, input_bounds={'x': [0., 0.]})
    def nested(x: fhe.Ciphertext):
        return fhe.relu(fhe.relu(x), profile='hefra.relu.positive@1')

    @dsl.fhe_func(logN=3)
    def unregistered(x: fhe.Ciphertext):
        return fhe.relu(x, profile='missing@1')

    with pytest.raises(Stage1Error, match='domain violation'):
        compile_stage1(nested, tmp_path/'nested', context=ctx)
    with pytest.raises(ValueError, match='unregistered nonlinear'):
        compile_stage1(unregistered, tmp_path/'missing', context=ctx)


@pytest.mark.parametrize('doublings', [2, 20])
def test_custom_routes_and_input_error(tmp_path, doublings):
    ctx = catalog()
    c = oracle_context(ctx)
    sk = ckks.keygen(c, 127)
    contract = CustomContract('test.self_add@1', numerical_transfer=NumericalTransfer(doublings))
    routes = [CustomRegistry([CustomCall(contract, 'A', SelfAddTemplate(doublings))]),
              CustomRegistry([CustomCall(contract, 'B')])]

    @dsl.fhe_func(logN=3, input_bounds={'x': {'real_interval': [0., 0.], 'error': 1e-6}})
    def model(x: fhe.Ciphertext):
        return fhe.custom_call('test.self_add@1', x)

    a = compile_stage1(model, tmp_path/'a', context=ctx, custom_calls=routes[0]) if doublings == 2 else None
    if a is None:
        with pytest.warns(NumericWarning, match='output error budget'):
            a = compile_stage1(model, tmp_path/'a', context=ctx, custom_calls=routes[0])
        assert a.interface['numerical']['conclusion'] == 'Unknown'
    else:
        assert a.interface['numerical']['conclusion'] == 'Proven Safe'
    with pytest.raises(Stage1Error, match='research opt-in'):
        compile_stage1(model, tmp_path/'disabled', context=ctx, custom_calls=routes[1])
    with pytest.warns(NumericWarning, match='awaits Stage 2' if doublings == 2 else 'output error budget'):
        b = compile_stage1(model, tmp_path/'b', context=ctx, custom_calls=routes[1], allow_research=True)
    assert b.interface['numerical']['conclusion'] == 'Unknown'
    assert b.interface['numerical']['conditional_conclusion'] == ('Proven Safe' if doublings == 2 else 'Unknown')
    with pytest.raises(Stage1Error, match='research opt-in'):
        verify_rns_artifact(b.root)
    x = ckks.encrypt([0.] * 4, c.basis_at_level[-1], a.program.args[0].type.scale, sk, c, 9)

    def provider(xs, params):
        out, = xs
        for _ in range(doublings):
            out = ckks.add(out, out)
        return out

    y, = evaluate_artifact(a.root, [x])
    z, = evaluate_artifact(b.root, [x], allow_research=True, providers={(contract.semantic_id, contract.sha256): provider})
    exact(y, z)
    path = b.root/'interface.json'
    m = json.loads(path.read_text())
    next(iter(m['imports'].values()))['contract']['numerical_transfer']['doublings'] += 1
    path.write_text(json.dumps(m))
    with pytest.raises(Stage1Error, match='digest mismatch'):
        verify_rns_artifact(b.root, allow_research=True)


def test_25_squares_and_one_ulp_ports(tmp_path):
    ctx = catalog()
    q = (Q64[0],) + primes_below(2**40, 25, 8)
    ctx = replace(ctx, working_prime_universe=q, basis_at_level=tuple(q[:i] for i in range(1, 27)),
                  digit_partition=tuple(q[i:i+3] for i in range(0, 26, 3)))

    @dsl.fhe_func(logN=3, input_bounds={'x': [-.25, .25]})
    def model(x: fhe.Ciphertext):
        for _ in range(25):
            x = fhe.square(x)
        return x

    p = fhe_level_and_scale_plan(fhe_expand_and_inline(model.trace(), ctx), ctx)
    s = ctx.ladder(2**40)[-1]
    scales = []
    for j in range(25, 0, -1):
        s = (s*s)/ctx.divisor(j)
        scales.append(scale_bits(s))
    assert [scale_bits(op.results[0].type.scale) for op in p.program.ops if op.name == 'fhe.rescale_next'] == scales
    assert all(len(x) == 16 for x in scales)
    a = compile_stage1(model, tmp_path/'model.s1', context=ctx)
    c = oracle_context(ctx)
    sk = ckks.keygen(c, 1)
    scale = a.program.args[0].type.scale
    x = ckks.encrypt([.125]*4, q, scale, sk, c, 3)
    k = ckks.evk_gen_relin(sk, c, 5)
    y, = evaluate_artifact(a.root, [x], evks={'ks.relin': k})
    for _ in range(25):
        x = ckks.rescale_next(ckks.relin(ckks.mul(x, x), k))
    exact(y, x)
    x = ckks.encrypt([.125]*4, q, math.nextafter(scale, math.inf), sk, c, 3)
    with pytest.raises(ValueError, match='bit-for-bit'):
        evaluate_artifact(a.root, [x], evks={'ks.relin': k})


def test_dynamic_plain_dedup_and_raw_cloning(tmp_path):
    ctx = catalog()

    @dsl.fhe_func(logN=3, input_bounds={'x': [-.25,.25], 'a': [-.125,.125], 'b': [-.125,.125]})
    def model(x: fhe.Ciphertext, a: fhe.Plaintext, b: fhe.Plaintext):
        w = fhe.encode([.125]*4)
        return x+w, fhe.square(x)+w, x+a+b

    artifact = compile_stage1(model, tmp_path/'model.s1', context=ctx)
    es = [o for o in artifact.program.ops if o.name == 'rns.encode_ckks']
    assert len(es) == 4 and es[0].operands == es[1].operands and es[0].results[0].type != es[1].results[0].type
    assert es[2].operands != es[3].operands
    assert len(list((artifact.root/'raw_blobs').glob('*.bin'))) == 1
    c = oracle_context(ctx)
    sk = ckks.keygen(c, 21)
    x = ckks.encrypt([.0625]*4, c.basis_at_level[-1], artifact.program.args[0].type.scale, sk, c, 43)
    out = evaluate_artifact(artifact.root, [x, [.125]*4, [-.0625]*4], evks=keys(c, sk))
    assert ckks.decrypt(out[-1], sk, c) == pytest.approx([.125]*4, abs=1e-7)


def test_mod_drop_rational_fail_closed_and_gate_1b_domains(tmp_path):
    ctx = CryptoContext(4, (41, 17, 73), (), ((41, 73), (41, 17)), ((41,), (17,73)),
                        'rational', 'test-only-ternary')
    p = Profile(bottom_scale=1., b_min=0, drift_band=8.)
    b = Builder('drop', (FheCT(level=1, scale=1.),))
    result = b.emit('fhe.mod_drop', b.args, (FheCT(),), {'target_level':0})
    with pytest.raises(Stage1Error, match='strict subset'):
        compile_stage1(b.finish(result), tmp_path/'bad_drop', context=ctx, profile=p)
    b = Builder('rescale', (FheCT(level=1, scale=1.),))
    result = b.emit('fhe.rescale_next', b.args, (FheCT(),))
    with pytest.warns(NumericWarning), pytest.raises(Stage1Error, match='rational/unsupported rescale'):
        compile_stage1(b.finish(result), tmp_path/'bad_rescale', context=ctx, profile=p)
    # Reserved rational formula, including the negative correction on the new limb.
    cs = [1, -1, 9, -9]
    v = rns.Poly.from_coeffs(cs, (41,17))
    assert rns.rescale_basis(v, (41,17), (41,73)).limbs[1] == tuple(
        (-rns.center(73*x,17)*pow(17,-1,73))%73 for x in cs)

    # An independent structural check must reject multiplication of coefficient polys.
    ctx = catalog()

    @dsl.fhe_func(logN=3)
    def sq(x: fhe.Ciphertext):
        return fhe.square(x)

    art = compile_stage1(sq, tmp_path/'sq', context=ctx)
    m = art.root/'program.rns.mlir'
    text = m.read_text()
    m.write_text(text.replace('"rns.intt"', '"flow.intt"', 1))
    with pytest.raises(Stage1Error, match='dialect whitelist'):
        verify_rns_artifact(art.root)
    m.write_text(text.replace('domain=ntt>', 'domain=coeff>'))
    with pytest.raises(Stage1Error, match='domain|types'):
        verify_rns_artifact(art.root)
    m.write_text(text.replace('domain=ntt>', 'domain=ntt, width=64>', 1))
    with pytest.raises(Stage1Error, match='unexpected.*field'):
        verify_rns_artifact(art.root)


def test_exact_encoder_regressions_and_catalog_choice(tmp_path):
    assert encode_coeff([32771]*2, float(2**40+1), N=4) == [32771*(2**40+1), 0, 0, 0]
    assert int(float(32771)*float(2**40+1)) - encode_coeff([32771]*2, float(2**40+1), N=4)[0] == -3
    assert encode_coeff([64.]*4, float(2**58), N=8)[0] > 2**63-1
    v = rns.Poly.from_coeffs([1]*4, (41,17))
    assert rns.rescale_last(v, v.basis).limbs == ((0,0,0,0),)
    ctx = catalog()
    small = replace(ctx, working_prime_universe=Q64[:1], basis_at_level=(Q64[:1],), digit_partition=(Q64[:1],))

    @dsl.fhe_func(logN=3)
    def square(x: fhe.Ciphertext):
        return fhe.square(x)

    a = compile_stage1(square, tmp_path/'model.s1', context=PrimeCatalog((small, ctx)))
    assert a.context == ctx


def test_stage1_stat_index_hits_and_same_tick_misses(tmp_path, monkeypatch):
    from hefra import cache

    ctx = catalog()
    raw = tmp_path/'weights.f64'
    raw.write_bytes(struct.pack('<4d', .5, .25, .75, .125))

    @dsl.fhe_func(logN=3)
    def model(x: fhe.Ciphertext):
        return x + fhe.const_raw('w', path=raw, shape=(4,))

    def build(name):
        return compile_stage1(model, tmp_path/name, context=ctx, cache_dir=tmp_path/'cache')

    metadata = {'dev': 17, 'ino': 51, 'size': 32, 'mtime_ns': 25, 'ctime_ns': 25}
    monkeypatch.setattr(cache, '_snapshot', lambda _: metadata.copy())
    monkeypatch.setattr(cache, '_mount_scope', lambda _: 'fixture-fs')
    monkeypatch.setattr(cache.time, 'time_ns', lambda: 25)
    with pytest.warns(NumericWarning):
        old = build('old')
    raw.write_bytes(struct.pack('<4d', .625, .25, .75, .125))
    monkeypatch.setattr(cache.time, 'time_ns', lambda: 2_000_000_100)
    with pytest.warns(NumericWarning):
        new = build('new')
    assert not new.cache_hit and new.root_digest != old.root_digest
    monkeypatch.setattr(cache, '_stream_digest', lambda *a, **kw: pytest.fail('read raw on stable cache hit'))
    hit = build('hit')
    assert hit.cache_hit and hit.root_digest == new.root_digest


def test_dual_prime_one_exact_centered_division(tmp_path):
    from hefra.stage1.passes import Analysis, Lowered, serialize_stage1_artifact

    ctx = catalog(True)
    src, dst = ctx.basis_at_level[1], ctx.basis_at_level[0]
    intermediate = src[:-1]
    p = RnsPoly('ctx0', src, 'coeff')
    b = Builder('dual_rounding', (p,))
    x, = b.args
    whole, = b.emit('rns.rescale_basis', (x,), (replace(p, basis=dst),))
    half, = b.emit('rns.rescale_last', (x,), (replace(p, basis=intermediate),))
    second, = b.emit('rns.rescale_last', (half,), (replace(p, basis=dst),))
    lowered = Lowered(b.finish((whole, second)), {}, {})
    profile = profile_for(ctx)
    a = serialize_stage1_artifact(lowered, tmp_path/'dual', context=ctx, profile=profile,
                                  analysis=Analysis('Proven Safe', None, {}, {}, 'Proven Safe'),
                                  input_names=('x',), input_records=[{'error': profile.E_init, 'max_abs_bound': 1.}])
    c = oracle_context(ctx)
    f = math.prod(src[-2:])
    poly = rns.Poly.from_coeffs((f//2, f//2+1, -f//2, -f//2-1, -f*3-1, f*3+1, 0, f), src, c)
    expected = rns.rescale_basis(poly, src, dst)
    assert expected == rns.rescale_last(rns.rescale_last(poly, src), intermediate)
    a, b = evaluate_artifact(a.root, [poly])
    assert a.limbs == b.limbs == expected.limbs


def test_fhe_region_isolated_round_trip_and_inline(tmp_path):
    ctx = catalog()

    @dsl.fhe_func(logN=3)
    def isolated(x: fhe.Ciphertext):
        return fhe.region(lambda y: fhe.rescale_next(fhe.relin(fhe.square(y))), x, depth_cost=1)

    text = print_mlir(isolated.trace())
    assert '#fhe.region_contract<' in text and '"fhe.yield"' in text
    p = parse_mlir(text)
    assert print_mlir(p) == text
    a = compile_stage1(p, tmp_path/'region', context=ctx)
    assert a.program.returns[0].type.basis == ctx.basis_at_level[-2]
    assert len(a.interface['required_evks']) == 1

    @dsl.fhe_func(logN=3)
    def capture(x: fhe.Ciphertext):
        return fhe.region(lambda y: x+y, x)

    with pytest.raises(ValueError, match='SSA value'):
        capture.trace()


def test_abi_valid_provider_replacement_is_not_numerically_approved(tmp_path):
    import ctypes as C
    from hashlib import sha256
    import platform
    import shutil

    from hefra import cache
    from test_cache import KERNEL, PLAN

    cc = shutil.which('cc')
    if cc is None or sys.platform != 'linux' or C.sizeof(C.c_void_p) != 8:
        pytest.skip('requires a native Linux C compiler for the Dispatch ABI fixture')
    include = Path(__file__).resolve().parents[1]/'include'
    library = tmp_path/'provider.so'
    code = r'''
#include "hefra/DispatchABI.h"
static int32_t run(const HefraCpuDispatchState *d, const HefraCpuWorkgroupState *g) {
  if (d->abi_version != HEFRA_DISPATCH_ABI_VERSION || d->struct_size != sizeof(*d) ||
      g->struct_size != sizeof(*g) || d->binding_count != 2 || d->constant_count != 1 ||
      d->binding_lengths[0] != d->binding_lengths[1]) return 1;
  const uint64_t *src = d->binding_ptrs[0];
  uint64_t *dst = d->binding_ptrs[1], m = d->constants[0];
  for (size_t i=0; i<d->binding_lengths[0]/8; ++i) {
    uint64_t x = src[i];
    for (unsigned round=0; round<ROUNDS; ++round) x = (x+x)%m;
    dst[i] = x;
  }
  return 0;
}
static const uint8_t access[] = {HEFRA_BINDING_RO, HEFRA_BINDING_RW};
static const uint8_t format[] = {HEFRA_FORMAT_CANONICAL_U64_LE, HEFRA_FORMAT_CANONICAL_U64_LE};
static const uint32_t alignment[] = {8, 8};
static const HefraCpuKernelMeta entry = {"run", run, 2, 1, access, format, alignment, {1,1,1}, 0, 1, 0, 0};
static const HefraCpuExportTable exports = {1, sizeof(exports), 0, 1, 0, &entry};
const HefraCpuExportTable *hefra_cpu_executable_query_v1(void) { return &exports; }
int fixture_eval(uint64_t *src, uint64_t *dst, uint64_t size, uint64_t prime) {
  const HefraCpuExportTable *t = hefra_cpu_executable_query_v1();
  void *pointers[2] = {src, dst};
  uint64_t lengths[2] = {size*8, size*8};
  HefraCpuDispatchState d = {1, sizeof(d), {1,1,1}, {1,1,1}, 2, 1, pointers, lengths, &prime};
  HefraCpuWorkgroupState g = { .struct_size = sizeof(g) };
  return t->kernels[0].fn(&d, &g);
}
'''

    def compile_kernel(rounds):
        new = tmp_path/'replacement.so'
        subprocess.run([cc, '-x', 'c', '-', '-shared', '-fPIC', '-O2', f'-DROUNDS={rounds}', '-I', str(include),
                        '-o', str(new)], input=code.encode(), check=True, capture_output=True)
        new.replace(library)
        return library.read_bytes()

    ctx = catalog()
    contract = CustomContract('test.approved@1', numerical_transfer=NumericalTransfer(2))
    route_b = CustomRegistry((CustomCall(contract, 'B'),))
    route_a = CustomRegistry((CustomCall(contract, 'A', SelfAddTemplate(2)),))

    @dsl.fhe_func(logN=3, input_bounds={'x': [-.25,.25]})
    def model(x: fhe.Ciphertext):
        return fhe.custom_call('test.approved@1', x)

    a = compile_stage1(model, tmp_path/'standard', context=ctx, custom_calls=route_a)
    k1 = compile_kernel(2)
    with pytest.warns(NumericWarning, match='awaits Stage 2'):
        b = compile_stage1(model, tmp_path/'research', context=ctx, custom_calls=route_b,
                           allow_research=True, cache_dir=tmp_path/'cache')
    lib = C.CDLL(str(library))
    word_ptr = C.POINTER(C.c_uint64)
    lib.fixture_eval.argtypes = [word_ptr, word_ptr, C.c_uint64, C.c_uint64]
    lib.fixture_eval.restype = C.c_int

    def provider(xs, _):
        ct, = xs
        rows = []
        for component in ct.components:
            limbs = []
            for prime, limb in zip(component.basis, component.limbs, strict=True):
                vec = C.c_uint64*len(limb)
                src, dst = vec(*limb), vec()
                assert lib.fixture_eval(src, dst, len(limb), prime) == 0
                limbs.append(tuple(dst))
            rows.append(replace(component, limbs=tuple(limbs)))
        return replace(ct, components=tuple(rows))

    c = oracle_context(ctx)
    sk = ckks.keygen(c, 22)
    x = ckks.encrypt([-.125,.0625,.125,.25], c.basis_at_level[-1], b.program.args[0].type.scale, sk, c, 47)
    expected, = evaluate_artifact(a.root, [x])
    actual, = evaluate_artifact(b.root, [x], allow_research=True, providers={(contract.semantic_id, contract.sha256): provider})
    exact(actual, expected)

    k2 = compile_kernel(3)  # Same entry, argument layout, and target; different executable bytes.
    assert k1 != k2
    hit = compile_stage1(model, tmp_path/'hit', context=ctx, custom_calls=route_b,
                         allow_research=True, cache_dir=tmp_path/'cache')
    assert hit.cache_hit and b.root_digest == hit.root_digest
    sidecar = b'{"entry":"run","dispatch_abi":1,"binding_format":["canonical_u64_le","canonical_u64_le"]}'
    binding = dict(provider_id=contract.semantic_id, entry='run', contract_sha256=contract.sha256,
                   numerical_transfer_sha256=route_b.resolve(contract.semantic_id).fingerprint(True)['numerical_transfer_sha256'],
                   static_parameters={}, catalog_sha256=ctx.context_id,
                   ports=b.interface['inputs']+b.interface['outputs'], target={'platform': platform.machine()},
                   binding_format=KERNEL['binding_format'])
    approvals = {cache.provider_approval_subject(kernel_bytes=k1, sidecar_bytes=sidecar, binding=binding): {'status':'approved'}}
    identity = lambda binary: cache.provider_plan_identity(
        kernel_bytes=binary, sidecar_bytes=sidecar, binding=binding, trusted_approvals=approvals,
        approval_policy_sha256=sha256(b'trusted-policy').hexdigest(),
        callsite_conclusion=b.interface['numerical']['conditional_conclusion'])
    approved, replacement = map(identity, (k1, k2))
    assert approved['numerical_conclusion'] == 'Proven Safe'
    assert replacement['numerical_conclusion'] == 'Unknown'
    kernel = lambda binary: cache.kernel_key(**(KERNEL | {'kernel_bytes': binary, 'sidecar_bytes': sidecar}))
    assert kernel(k1) != kernel(k2)
    plan = lambda binary, record: cache.plan_key(**(PLAN | {'stage1_root_sha256': b.root_digest,
                                                             'kernel_refs': [kernel(binary)], 'providers':[record]}))
    assert plan(k1, approved) != plan(k2, replacement)
