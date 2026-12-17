"""S1c: test the native SSA and on-disk bytecode, not the reference compiler.

The test interpreter follows MLIR operand/result identity. Only the independent
integer oracle knows how to operate on a limb or an evaluation key here.
"""
from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from oracle import ckks, rns_math as rns
from oracle.crypto_context import CryptoContext as OracleContext, scale_bits
from test_oracle import Q32, P32, Q64, P64

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
FORBIDDEN = {'hefra.stage1.ir', 'hefra.stage2.ir', 'hefra.dsl._reference', 'hefra.runtime_bridge'}
SLOTS = (-.25, .125, .375, -.4375)


def _catalog(dual=False):
    from hefra.stage1.native import CryptoContext
    q, p, sizes = (Q32, P32, (3, 5, 7)) if dual else (Q64, P64, (1, 2, 3))
    levels = tuple(q[:n] for n in sizes)
    digits = tuple(q[i:i+2] for i in range(0, len(q), 2))
    return (CryptoContext(8, q, p, levels, digits, 'dual' if dual else 'single', 'test-only-ternary'),
            OracleContext(8, q, p, levels, digits))


def _divisor(ctx, level):
    src, dst = map(set, (ctx.basis_at_level[level], ctx.basis_at_level[level-1]))
    return math.prod(src-dst) / math.prod(dst-src)


def _ladder(ctx, bottom):
    scales = [bottom]
    for level in range(1, len(ctx.basis_at_level)):
        scales.append(math.sqrt(scales[-1] * _divisor(ctx, level)))
    return scales


def _block(module):
    fn, = (op for op in module.body.operations if op.operation.name == 'func.func')
    block, = fn.regions[0].blocks
    return block


def _ops(module, name):
    return [op for op in _block(module).operations if op.operation.name == name]


def _exact(actual, expected):
    assert scale_bits(actual.scale) == scale_bits(expected.scale)
    assert actual.keyset == expected.keyset
    assert actual.basis == expected.basis
    assert actual.components == expected.components  # domain, context, length, every integer residue


def _raw_values(path, digest):
    data = (path / 'raw' / f'{digest}.bin').read_bytes()
    assert sha256(data).hexdigest() == digest
    return [x for x, in struct.iter_unpack('<d', data)]


def _evaluate(artifact, inputs, evks=None):
    """Evaluate just the RNS ops used by these fixtures; unknown ops fail closed."""
    from hefra.cache import ContentStore
    from hefra.mlir import inspect_type, ir
    block = _block(artifact.module)
    env = dict(zip(block.arguments, inputs, strict=True))
    ctx, keyset = inputs[0].ctx, inputs[0].keyset
    for arg, ct in env.items():
        port = inspect_type(arg.type)
        assert (tuple(port['basis']), port['ncomp'], scale_bits(port['scale'])) == (
            ct.basis, len(ct.components), scale_bits(ct.scale))
    pointwise = {f'rns.{f.__name__}': f for f in
                 (rns.poly_add, rns.poly_neg, rns.poly_sub, rns.poly_mul, rns.poly_madd, rns.ntt, rns.intt)}
    for op in block.operations:
        name, attrs = op.operation.name, op.attributes
        args = tuple(env[v] for v in op.operands)
        if name == 'func.return':
            return args
        ty = inspect_type(op.results[0].type)
        if name == 'rns.ct_unpack':
            outputs = args[0].components
        elif name == 'rns.ct_pack':
            outputs = (ckks.Ciphertext(args, ty['scale'], keyset),)
        elif name == 'rns.pt_unpack':
            outputs = args  # encoded plaintext represented by its single NTT polynomial
        elif name in pointwise:
            outputs = (pointwise[name](*args),)
        elif name == 'rns.raw_ref':
            outputs = (_raw_values(artifact.root, attrs['sha256'].value),)
        elif name == 'rns.pt_ref':
            digest, length = attrs['sha256'].value, attrs['byte_len'].value
            assert length == 8 * ctx.N * len(ty['basis'])  # U64, already in bit-reversed NTT order
            data = ContentStore(artifact.root / 'pt').validate(digest, length).read_bytes()
            assert sha256(data).hexdigest() == digest
            limbs = tuple(struct.iter_unpack(f'<{ctx.N}Q', data))
            outputs = (rns.Poly(ty['basis'], limbs, 'ntt', ctx),)
        elif name == 'rns.encode_ckks':
            outputs = (ckks.encode_pt(args[0], ty['basis'], ty['scale'], ctx=ctx),)
        elif name == 'rns.evk_ref':
            key = evks[attrs['key_name'].value]
            assert (key.src, key.dst, key.galois_elt) == (ty['src'], ty['dst'], ty['galois_elt'])
            outputs = (key,)
        elif name == 'rns.mod_raise':
            p, = args
            outputs = (rns.Poly.from_coeffs(rns.centered_crt(p, p.basis), ty['basis'], ctx),)
        elif name == 'rns.mod_up':
            outputs = (rns.mod_up(args[0], args[0].basis, int(attrs['digit_idx']), ctx),)
        elif name == 'rns.key_switch_inner':
            ids = list(ir.DenseIntElementsAttr(attrs['active_digit_ids']))
            outputs = rns.key_switch_inner(dict(zip(ids, args[:-1], strict=True)), args[-1], ids)
        elif name == 'rns.mod_down':
            outputs = (rns.mod_down(args[0], ty['basis'], ctx),)
        elif name == 'rns.automorphism':
            outputs = (rns.automorphism(args[0], int(attrs['galois_elt']), args[0].domain),)
        elif name == 'rns.drop_limbs':
            outputs = (rns.drop_limbs(args[0], ty['basis']),)
        elif name == 'rns.rescale_last':
            outputs = (rns.rescale_last(args[0], args[0].basis),)
        elif name == 'rns.rescale_basis':
            outputs = (rns.rescale_basis(args[0], args[0].basis, ty['basis']),)
        else:
            raise AssertionError(f'unexpected native opcode: {name}')
        for result, out in zip(op.results, outputs, strict=True):
            fields = inspect_type(result.type)
            if fields and fields['kind'] in ('rns.ct', 'rns.pt', 'rns.poly'):
                assert out.basis == tuple(fields['basis'])
            env[result] = out
    raise AssertionError('missing func.return')


def _reload(root, **kw):
    from hefra.mlir import ir
    from hefra.stage1.native import verify_rns_artifact
    assert (root / 'program.rns.mlirbc').read_bytes().startswith(b'ML\xefR')
    artifact = verify_rns_artifact(root, **kw)
    assert isinstance(artifact.module, ir.Module) and artifact.module.operation.verify()
    assert artifact.root == root
    manifest = (root / 'manifest.json').read_bytes()
    assert artifact.manifest == json.loads(manifest)
    assert manifest == json.dumps(artifact.manifest, sort_keys=True, separators=(',', ':'),
                                  ensure_ascii=False, allow_nan=False).encode()
    assert {'crypto_context', 'profile', 'numerical_status', 'evks', 'raw_blobs', 'interface',
            'recipes', 'custom_contracts'} <= artifact.manifest.keys()
    assert all(op.operation.name.startswith('rns.') or op.operation.name == 'func.return'
               for op in _block(artifact.module).operations)
    return artifact


def _near_fixed_point_bottom(ctx):
    # Solve s^3 = F1*F2^2 for x^4 and x to arrive at almost, but not
    # identically, the same scale. Select a deterministic RN64 witness.
    f1, f2 = _divisor(ctx, 1), _divisor(ctx, 2)
    center = math.exp((math.log(f1) + 2*math.log(f2))/3)
    for i in range(-256, 257):
        b = center + i*math.ulp(center)
        s = _ladder(ctx, b)[-1]
        z = (s*s)/f2
        t = (z*z)/f1
        if 0 < abs(t-s)/max(t,s) <= 4*2**-52:
            return b
    raise AssertionError('no near-equal scale witness in test catalog')


def _x4_model():
    from hefra.dsl.native import fhe, fhe_func

    @fhe_func(logN=3, input_bounds={'x': [-.5, .5]})
    def polynomial(x: fhe.Ciphertext):
        q = x**4
        return q+x, q, x

    return polynomial


def _produce_x4(root):
    from hefra.mlir import ir, inspect_type, passmanager
    from hefra.stage1.native import Profile, compile_stage1, fhe_expand_and_inline, fhe_level_and_scale_plan
    for dual in (False, True):
        ctx, oracle = _catalog(dual)
        graph = _x4_model()
        for repair in ('view', 'multiply'):
            bottom = _near_fixed_point_bottom(oracle) * (1.02 if repair == 'multiply' else 1.)
            profile = Profile(bottom_scale=bottom)
            module, raw = graph.trace()
            assert isinstance(module, ir.Module) and module.operation.verify() and raw == {}
            src = inspect_type(_block(module).arguments[0].type)
            assert src['kind'] == 'fhe.ct' and src['level'] is src['scale'] is None
            fhe_expand_and_inline(module, ctx, raw_sources=raw)
            fhe_level_and_scale_plan(module, ctx, profile, raw_sources=raw)
            with module.context:
                passmanager.PassManager.parse('builtin.module(hefra-verify-fhe-crypto-contract)').run(module.operation)
            assert len(_ops(module, 'fhe.relin')) == 2
            assert _ops(module, 'fhe.mod_drop')
            if repair == 'view':
                view, = _ops(module, 'fhe.reinterpret_scale')
                assert inspect_type(view.operands[0].type)['scale'] < inspect_type(view.results[0].type)['scale']
                assert not _ops(module, 'fhe.mul_plain')
            else:
                assert len(_ops(module, 'fhe.mul_plain')) == 1
            target = root / f'x4-{dual}-{repair}'
            artifact = compile_stage1(graph, target, context=ctx, profile=profile)
            assert artifact.manifest['numerical_status'] == 'Verified'
            assert not artifact.cache_hit


def _check_x4(root):
    from hefra.mlir import passmanager
    for dual in (False, True):
        _, c = _catalog(dual)
        sk = ckks.keygen(c, 5)
        rk = ckks.evk_gen_relin(sk, c, 11)
        for repair in ('view', 'multiply'):
            artifact = _reload(root / f'x4-{dual}-{repair}')
            with artifact.module.context:
                gate = passmanager.PassManager.parse('builtin.module(hefra-verify-rns-artifact)')
                gate.run(artifact.module.operation)
            chosen, excluded = ('basis', 'last') if dual else ('last', 'basis')
            assert _ops(artifact.module, 'rns.rescale_'+chosen)
            assert not _ops(artifact.module, 'rns.rescale_'+excluded)
            bottom = _near_fixed_point_bottom(c) * (1.02 if repair == 'multiply' else 1.)
            s = _ladder(c, bottom)[-1]
            x = ckks.encrypt(SLOTS, c.basis_at_level[-1], s, sk, c, 19)
            q = x
            for _ in range(2):
                q = ckks.rescale_next(ckks.relin(ckks.mul(q, q), rk))
            if repair == 'view':
                z = ckks.mod_drop(x, q.basis)
            else:
                z = ckks.mod_drop(x, c.basis_at_level[1])
                u = (_divisor(c, 1)*q.scale)/x.scale
                pt = ckks.encode_pt([1.]*4, z.basis, u, ctx=c)
                z = ckks.rescale_next(ckks.mul_plain(z, pt, u))
            t = max(z.scale, q.scale)
            y = ckks.add(replace(z, scale=t), replace(q, scale=t))
            got = _evaluate(artifact, [x], {'ks0.relin': rk})
            for actual, expected in zip(got, (y, q, x), strict=True):
                _exact(actual, expected)
            assert ckks.decrypt(got[0], sk, c) == pytest.approx([v**4+v for v in SLOTS], abs=1e-7)


def _child(command, root):
    subprocess.run([sys.executable, str(Path(__file__).resolve()), command, str(root)], check=True, cwd=root)


def test_x4_compile_and_reload_in_independent_processes(tmp_path):
    _child('produce-x4', tmp_path)
    _child('check-x4', tmp_path)


@pytest.mark.parametrize('dual', (False, True), ids=['single64', 'dual32'])
def test_switch_first_and_raw_plaintext(tmp_path, dual):
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import Profile, compile_stage1
    ctx, c = _catalog(dual)
    profile = Profile(bottom_scale=float(2**(58 if dual else 40)))
    weights = (.5, -.25, .375, .75)
    path = tmp_path / 'external.f64'
    path.write_bytes(struct.pack('<4d', *weights))

    @fhe_func(logN=3, input_bounds={'x': .5})
    def graph(x: fhe.Ciphertext):
        w = fhe.const_raw('w', path=path, shape=(4,))
        q = fhe.square(x)
        rot = fhe.rotate(q, -1)
        conj = fhe.conjugate(rot)
        return rot, conj, fhe.mul_plain(conj, w), fhe.add_plain(conj, w)

    module, raw = graph.trace()
    assert raw == {'w': path} and str(path) not in str(module)
    raw_op, = _ops(module, 'fhe.const_raw')
    assert raw_op.attributes['sha256'].value == sha256(path.read_bytes()).hexdigest()
    root = tmp_path/'rotation.s1'
    compile_stage1(graph, root, context=ctx, profile=profile)
    path.unlink()  # evaluator and verifier may see only the artifact
    artifact = _reload(root)
    assert str(tmp_path) not in str(artifact.module)
    assert len(artifact.manifest['evks']) == 3 and len(artifact.manifest['raw_blobs']) == 1
    s = _ladder(c, profile.bottom_scale)[-1]
    slots = [-.25+.125j, .125-.25j, .0625, -.1875j]
    sk = ckks.keygen(c, 3)
    x = ckks.encrypt(slots, c.basis_at_level[-1], s, sk, c, 29)
    rk = ckks.evk_gen_relin(sk, c, 7)
    rot_key = ckks.evk_gen_rot(-1, sk, c, 8)
    conj_key = ckks.evk_gen_conj(sk, c, 9)
    q = ckks.rescale_next(ckks.relin(ckks.mul(x, x), rk))
    r = ckks.rotate(q, -1, rot_key)
    z = ckks.conjugate(r, conj_key)
    u = (_divisor(c, 1)*profile.bottom_scale)/z.scale
    times = ckks.rescale_next(ckks.mul_plain(z, ckks.encode_pt(weights, z.basis, u, ctx=c), u))
    addend = ckks.encode_pt(weights, z.basis, z.scale, ctx=c)
    plus = replace(z, components=(rns.poly_add(z.components[0], addend), z.components[1]))
    evks = {'ks0.relin': rk, 'ks0.rot.13': rot_key, 'ks0.conj.15': conj_key}
    for actual, expected in zip(_evaluate(artifact, [x], evks), (r, z, times, plus), strict=True):
        _exact(actual, expected)


def _planned_polynomial(module, raw, x, key):
    """High-level CKKS oracle for a *specified evaluation order*.

    Algebraic refactorings of a polynomial are not residue-equivalent across
    rounded rescales. Independently replay the planned polynomial with CKKS
    primitives, then check its actual slot function against the source below.
    No RNS instructions, RNS return types or emitted payloads are consulted.
    """
    from hefra.mlir import inspect_type
    block = _block(module)
    arg, = block.arguments
    env = {arg: x}
    for op in block.operations:
        name = op.operation.name
        xs = [env[v] for v in op.operands]
        if name == 'func.return':
            return xs
        out, = op.results
        ty = inspect_type(out.type)
        if name == 'fhe.const_raw':
            val = [v for v, in struct.iter_unpack('<d', raw[op.attributes['raw_id'].value])]
        elif name == 'fhe.encode':
            val = (ckks.encode_pt(xs[0], x.ctx.basis_at_level[ty['level']], ty['scale'], ctx=x.ctx), ty['scale'])
        elif name == 'fhe.square':
            val = ckks.mul(xs[0], xs[0])
        elif name in ('fhe.mul', 'fhe.add', 'fhe.sub'):
            val = getattr(ckks, name[4:])(*xs)
        elif name == 'fhe.neg':
            val = replace(xs[0], components=tuple(map(rns.poly_neg, xs[0].components)))
        elif name == 'fhe.relin':
            val = ckks.relin(xs[0], key)
        elif name == 'fhe.rescale_next':
            val = ckks.rescale_next(xs[0])
        elif name == 'fhe.mod_drop':
            val = ckks.mod_drop(xs[0], x.ctx.basis_at_level[ty['level']])
        elif name == 'fhe.reinterpret_scale':
            val = replace(xs[0], scale=ty['scale'])
        elif name == 'fhe.mul_plain':
            val = ckks.mul_plain(xs[0], *xs[1])
        elif name in ('fhe.add_plain', 'fhe.sub_plain'):
            op_fn = rns.poly_add if name == 'fhe.add_plain' else rns.poly_sub
            pt, s = xs[1]
            assert s == xs[0].scale
            c0, *rest = xs[0].components
            val = replace(xs[0], components=(op_fn(c0, pt), *rest))
        else:
            raise AssertionError(f'unexpanded or unexpected FHE polynomial op: {name}')
        env[out] = val
    raise AssertionError('missing func.return')


def _polynomial_slots(artifact, module, raw, c, profile, slots):
    sk = ckks.keygen(c, 53)
    x = ckks.encrypt(slots, c.basis_at_level[-1], _ladder(c, profile.bottom_scale)[-1], sk, c, 27)
    rk = ckks.evk_gen_relin(sk, c, 15)
    expected = _planned_polynomial(module, raw, x, rk)
    decoded = []
    for actual, want in zip(_evaluate(artifact, [x], {'ks0.relin': rk}), expected, strict=True):
        _exact(actual, want)
        decoded.append(ckks.decrypt(actual, sk, c))
    return decoded


def test_recipes_polynomials_and_isolated_region(tmp_path):
    from hefra.dsl.native import fhe, fhe_func, host, host_pipeline
    from hefra.stage1.native import Profile, compile_stage1, fhe_expand_and_inline, fhe_level_and_scale_plan
    ctx, c = _catalog()
    profile = Profile()

    @fhe_func(logN=3, input_bounds={'x': [-.5, .5]})
    def graph(x: fhe.Ciphertext):
        return (fhe.relu(x), fhe.silu(x), fhe.gelu(x),
                fhe.poly_eval(x, [.125, 0., 0., 1.], basis='monomial'),
                fhe.region(lambda y: fhe.poly_eval(y, [0., 0., 1.], basis='chebyshev'), x, depth_cost=1))

    @host_pipeline
    def pipeline(x, metadata):
        out = graph(x)
        return out[0], host.ext_call('bench_summary', metadata, side_effect='io')

    module, raw = graph.trace()
    region, = _ops(module, 'fhe.region')
    assert region.regions[0].blocks[0].operations[-1].operation.name == 'fhe.yield'
    assert len(_ops(module, 'fhe.nonlinear')) == 3
    fhe_expand_and_inline(module, ctx, raw_sources=raw)
    for name in ('region', 'nonlinear', 'poly_eval'):
        assert not _ops(module, 'fhe.'+name)
    fhe_level_and_scale_plan(module, ctx, profile, raw_sources=raw)
    root = tmp_path/'recipes.s1'
    compile_stage1(graph, root, context=ctx, profile=profile, host_pipeline=pipeline)
    artifact = _reload(root)
    assert artifact.manifest['numerical_status'] == 'Verified'
    assert len(artifact.manifest['recipes']) == 3
    assert artifact.manifest['host_pipeline'] == json.loads(json.dumps(pipeline.trace()))
    host_call = artifact.manifest['host_pipeline']['ops'][-1]
    assert (host_call['op'], host_call['callee'], host_call['side_effect']) == ('ext_call', 'bench_summary', 'io')
    polys = [lambda t: .5*t+.5*t*t, lambda t: .5*t+.25*t*t, lambda t: .5*t+.4*t*t,
             lambda t: .125+t**3, lambda t: 2*t*t-1]
    for actual, poly in zip(_polynomial_slots(artifact, module, raw, c, profile, SLOTS), polys, strict=True):
        assert actual == pytest.approx([poly(t) for t in SLOTS], abs=1e-7)


def test_custom_exp_and_inv_sqrt_recipes(tmp_path):
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import (Profile, Recipe, RecipeRegistry, RecipeStep, compile_stage1,
                                     fhe_expand_and_inline, fhe_level_and_scale_plan)
    ctx, c = _catalog()
    profile = Profile()
    exp = Recipe('hefra.exp@1', 'test.taylor2@1', (-.5, .5), .035,
                 (RecipeStep('poly_eval', (0,), ('monomial', (1., 1., .5))),), 'Taylor remainder <= exp(.5)/48')
    inv = Recipe('hefra.inv_sqrt@1', 'test.tangent@1', (.5, 1.5), .165,
                 (RecipeStep('poly_eval', (0,), ('monomial', (1.5, -.5))),),
                 'Convex; worst tangent error at x=.5 is sqrt(2)-1.25')
    recipes = RecipeRegistry((exp, inv))

    @fhe_func(logN=3, input_bounds={'x': exp.domain})
    def graph(x: fhe.Ciphertext):
        return fhe.exp(x, profile=exp.profile, domain=exp.domain), fhe.inv_sqrt(x+1., profile=inv.profile)

    module, raw = graph.trace()
    fhe_expand_and_inline(module, ctx, recipes=recipes, raw_sources=raw)
    assert not _ops(module, 'fhe.nonlinear') and not _ops(module, 'fhe.poly_eval')
    fhe_level_and_scale_plan(module, ctx, profile, raw_sources=raw)
    artifact = _reload(compile_stage1(graph, tmp_path/'custom', context=ctx, recipes=recipes).root)
    assert artifact.manifest['numerical_status'] == 'Verified'
    assert artifact.manifest['recipes'] == [exp.fingerprint(), inv.fingerprint()]
    e, r = _polynomial_slots(artifact, module, raw, c, profile, SLOTS)
    assert e == pytest.approx([1+t+.5*t*t for t in SLOTS], abs=1e-7)
    assert r == pytest.approx([1-.5*t for t in SLOTS], abs=1e-7)
    assert e == pytest.approx([math.exp(t) for t in SLOTS], abs=exp.approx_error)
    assert r == pytest.approx([1/math.sqrt(t+1) for t in SLOTS], abs=inv.approx_error)
    with pytest.warns(UserWarning, match='error budget'):
        tight = compile_stage1(graph, tmp_path/'tight', context=ctx, recipes=recipes, profile=Profile(E_max=.1))
    assert tight.manifest['numerical_status'] == 'Unknown'

    @fhe_func(logN=3, input_bounds={'x': exp.domain})
    def wrong_input(x: fhe.Ciphertext):
        return fhe.inv_sqrt(x, profile=inv.profile)

    with pytest.raises(ValueError, match='nonlinear domain violation'):
        compile_stage1(wrong_input, tmp_path/'outside', context=ctx, recipes=recipes)
    for fn, recipe, source in ((fhe.exp, exp, graph), (fhe.inv_sqrt, inv, wrong_input)):
        with pytest.raises(TypeError, match='profile'):
            fn(None)
        with pytest.raises(ValueError, match='unregistered nonlinear recipe'):
            compile_stage1(source, tmp_path/'missing', context=ctx)
        with pytest.raises(ValueError, match='domain conflicts'):
            recipes.resolve(recipe.fn, recipe.profile, domain=(-1., 1.))


@pytest.mark.parametrize('fn, domain', [
    ('hefra.exp@1', (-math.inf, 1.)), ('hefra.exp@1', (1., 1.)), ('hefra.exp@1', (2., 1.)),
    ('hefra.inv_sqrt@1', (1., math.nan)), ('hefra.inv_sqrt@1', (0., 1.)), ('hefra.inv_sqrt@1', (-1., 1.)),
])
def test_invalid_nonlinear_recipe_domain(fn, domain):
    from hefra.stage1.native import Recipe, RecipeStep
    with pytest.raises(ValueError, match='domain'):
        Recipe(fn, 'test.fit@1', domain, .1, (RecipeStep('square', (0,)),), 'test only')


def test_normalized_polynomials_ckks_and_depth(tmp_path):
    import numpy as np
    from hefra.dsl.native import fhe, fhe_func
    from hefra.mlir import inspect_type
    from hefra.stage1.native import CryptoContext, Profile, compile_stage1, fhe_expand_and_inline, fhe_level_and_scale_plan
    # Four squarings for T16, plus one level for the affine multiply.
    q = Q64 + (1099511625409, 1099511624993, 1099511624161)
    levels = tuple(q[:i] for i in range(1, len(q)+1))
    digits = tuple(q[i:i+2] for i in range(0, len(q), 2))
    ctx = CryptoContext(8, q, P64, levels, digits, 'single', 'test-only-ternary')
    c = OracleContext(8, q, P64, levels, digits)
    profile = Profile()
    domain, slots = (1., 5.), (1., 1.75, 3.625, 5.)
    mono = (.125, 1., 1.)
    cheb = (.125, 1.) + (0.,)*14 + (1.,)

    @fhe_func(logN=3, input_bounds={'x': domain})
    def graph(x: fhe.Ciphertext):
        return (fhe.poly_eval(x, mono, domain=domain),
                fhe.poly_eval(x, mono, domain=domain, normalize_domain=True),
                fhe.poly_eval(x, cheb, basis='chebyshev', domain=domain, normalize_domain=True))

    module, raw = graph.trace()
    direct, *mapped = _ops(module, 'fhe.poly_eval')
    assert direct.operands[0] == _block(module).arguments[0]
    assert tuple(v.value for v in direct.attributes['domain']) == domain
    assert all(tuple(v.value for v in op.attributes['domain']) == (-1., 1.) for op in mapped)
    fhe_expand_and_inline(module, ctx, raw_sources=raw)
    short = replace(ctx, working_prime_universe=q[:-1], basis_at_level=levels[:-1],
                    digit_partition=tuple((p,) for p in q[:-1]))
    with pytest.raises(ValueError, match='UNSAT'):
        fhe_level_and_scale_plan(module, short, profile, raw_sources=raw)
    fhe_level_and_scale_plan(module, ctx, profile, raw_sources=raw)
    assert [inspect_type(v.type)['level'] for v in _block(module).operations[-1].operands] == [4, 3, 0]
    artifact = _reload(compile_stage1(graph, tmp_path/'normalized', context=ctx, profile=profile).root)
    assert artifact.manifest['numerical_status'] == 'Verified'
    xs = np.asarray(slots)
    ts = 2*(xs-domain[0])/(domain[1]-domain[0])-1
    expected = (np.polynomial.polynomial.polyval(xs, mono), np.polynomial.polynomial.polyval(ts, mono),
                np.polynomial.chebyshev.chebval(ts, cheb))
    for actual, want in zip(_polynomial_slots(artifact, module, raw, c, profile, slots), expected, strict=True):
        np.testing.assert_allclose(actual, want, rtol=0, atol=1e-7)


@pytest.mark.parametrize('domain, literals', [
    (None, ()), ((-1., 1.), ()), ((1., 3.), (-2.,)), ((-2., 2.), (.5,)), ((-2., 4.), (1/3, -1/3)),
])
def test_normalized_poly_eval_only_needed_literals(domain, literals):
    from hefra.dsl.native import fhe, fhe_func

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext):
        return (fhe.poly_eval(x, (0., 1.), domain=domain, normalize_domain=True),
                fhe.poly_eval(x, (.5, 0.), domain=domain, normalize_domain=True))

    module, raw = graph.trace()
    assert list(raw.values()) == [struct.pack('<d', v)*4 for v in literals]
    assert len(_ops(module, 'fhe.mul_plain')) + len(_ops(module, 'fhe.add_plain')) == len(literals)


@pytest.mark.parametrize('domain, coeffs', [
    ((0.,), (1.,)), ((math.nan, 1.), (1.,)), ((0., math.inf), (1.,)), ((1., 1.), (1.,)),
    ((2., 1.), (1.,)), ((0., math.ulp(0.)), (1.,)), ((-1e308, 1e308), (1.,)),
    ((1e308, 1.5e308), (1.,)), (None, ()), (None, (math.nan,)), (None, (math.inf,)), (None, (10**400,)),
])
def test_invalid_normalized_poly_eval(domain, coeffs):
    from hefra.dsl.native import fhe, fhe_func

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext):
        return fhe.poly_eval(x, coeffs, domain=domain, normalize_domain=True)

    with pytest.raises(ValueError, match='domain|coefficients'):
        graph.trace()


def test_custom_call_routes(tmp_path):
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import (CustomCall, CustomContract, CustomRegistry, NumericalTransfer,
                                     SelfAddTemplate, compile_stage1, verify_rns_artifact)
    ctx, c = _catalog()
    contract = CustomContract('test.self_add@1', numerical_transfer=NumericalTransfer(2))
    route_a = CustomRegistry([CustomCall(contract, 'A', SelfAddTemplate(2))])
    route_b = CustomRegistry([CustomCall(contract, 'B')])

    @fhe_func(logN=3, input_bounds={'x': [-.5,.5]})
    def graph(x: fhe.Ciphertext):
        return fhe.custom_call(contract.semantic_id, x)

    a = compile_stage1(graph, tmp_path/'a', context=ctx, custom_calls=route_a)
    assert a.manifest['numerical_status'] == 'Verified'
    assert not _ops(a.module, 'rns.opaque_call') and len(_ops(a.module, 'rns.poly_add')) == 4
    sk = ckks.keygen(c, 32)
    x = ckks.encrypt(SLOTS, c.basis_at_level[-1], _ladder(c, 2.**40)[-1], sk, c, 21)
    y = ckks.add(x, x)
    actual, = _evaluate(_reload(a.root), [x])
    _exact(actual, ckks.add(y, y))
    with pytest.raises(ValueError, match='(?i)research|opt-in'):
        compile_stage1(graph, tmp_path/'denied', context=ctx, custom_calls=route_b)
    b = compile_stage1(graph, tmp_path/'b', context=ctx, custom_calls=route_b, allow_research=True)
    assert b.manifest['numerical_status'] == 'Unknown'
    assert b.manifest['custom_contracts']
    with pytest.raises(ValueError, match='(?i)research|opt-in'):
        verify_rns_artifact(b.root)
    call, = _ops(_reload(b.root, allow_research=True).module, 'rns.opaque_call')
    assert call.attributes['contract_sha256'].value == contract.sha256
    assert call.attributes['callee'].value == contract.semantic_id


def test_general_route_a_template_and_uncertified_route_b(tmp_path):
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import (CustomRegistry, CustomContract, CustomCall, EVKRequirement,
                                     RnsTemplate, TemplateStep, TemplateType, compile_stage1)
    ctx, _ = _catalog()
    contract = CustomContract('test.flipsign@1')
    poly = TemplateType('input', 0, 'ntt')
    template = RnsTemplate((TemplateStep('ct_unpack', (0,), (poly, poly)),
                            TemplateStep('poly_neg', (1,), (poly,)),
                            TemplateStep('poly_neg', (2,), (poly,)),
                            TemplateStep('ct_pack', (3,4), (TemplateType('output', 0),))), (5,))

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext):
        return fhe.custom_call(contract.semantic_id, x, params={'width': 1})

    route_a = CustomRegistry([CustomCall(contract, 'A', template)])
    with pytest.warns(UserWarning, match='Unknown'):
        a = compile_stage1(graph, tmp_path/'standard', context=ctx, custom_calls=route_a)
    assert not _ops(a.module, 'func.call') and not _ops(a.module, 'rns.opaque_call')
    assert len(_ops(a.module, 'rns.poly_neg')) == 2
    # Unlike the audited SelfAddTemplate, a generic unchecked numerical
    # transfer cannot acquire a Verified conclusion by avoiding opaque calls.
    assert a.manifest['numerical_status'] == 'Unknown' and not a.manifest['research']

    needs_rotation = replace(contract, required_evks=(EVKRequirement(0, 'rot', -1),))
    route_b = CustomRegistry([CustomCall(needs_rotation, 'B')])
    with pytest.warns(UserWarning, match='Unknown'):
        b = compile_stage1(graph, tmp_path/'research', context=ctx, custom_calls=route_b, allow_research=True)
    assert b.manifest['imports'][0]['call_site_proven'] is False and b.manifest['conditional_status'] == 'Unknown'
    call, = _ops(b.module, 'rns.opaque_call')
    assert call.operands[-1].owner.operation.name == 'rns.evk_ref'
    assert len(b.manifest['evks']) == 1 and b.manifest['evks'][0]['galois_elt'] == 13


def test_source_and_orchestration_boundaries(tmp_path):
    from hefra.dsl.native import fhe, fhe_func, host, host_pipeline
    from hefra.stage1.native import compile_stage1
    ctx, _ = _catalog()

    @fhe_func(logN=3)
    def captures(x: fhe.Ciphertext):
        return fhe.region(lambda y: y + x, x)

    @fhe_func(logN=3, input_bounds={'x': [-.5, .5]})
    def wrong_domain(x: fhe.Ciphertext):
        return fhe.relu(x, profile='hefra.relu.positive@1')

    @host_pipeline
    def illegal_host_transfer(x):
        return host.ext_call('bench_summary', wrong_domain(x))

    with pytest.raises(ValueError, match='(?i)SSA|captur|isolat'):
        captures.trace()
    with pytest.raises(TypeError, match='(?i)host'):
        illegal_host_transfer.trace()
    with pytest.raises(ValueError, match='(?i)domain'):
        compile_stage1(wrong_domain, tmp_path/'wrong-domain', context=ctx)


def test_numerical_unknown_and_unsafe_are_distinct(tmp_path):
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import Profile, compile_stage1
    ctx, _ = _catalog()

    @fhe_func(logN=3, input_bounds={'x': {'real_interval': [0.,0.], 'error': 1e-6}})
    def uncertain(x: fhe.Ciphertext):
        for _ in range(20):
            x = x+x
        return x

    with pytest.warns(UserWarning, match='(?i)unknown|error budget'):
        a = compile_stage1(uncertain, tmp_path/'uncertain', context=ctx)
    assert _reload(a.root).manifest['numerical_status'] == 'Unknown'

    @fhe_func(logN=3)
    def wrap(x: fhe.Ciphertext):
        return (x-x) + 2.**200  # exact constant; a witness, not merely a lost bound

    with pytest.raises(ValueError, match='(?i)unsafe|broken|centered modulus'):
        compile_stage1(wrap, tmp_path/'wrap', context=ctx, profile=Profile())
    assert not (tmp_path/'wrap'/'manifest.json').exists()


def test_reject_bootstrap_and_exhausted_level_chain(tmp_path):
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import PrimeCatalog, compile_stage1
    ctx, _ = _catalog()

    @fhe_func(logN=3)
    def bootstrap(x: fhe.Ciphertext):
        return fhe.bootstrap(x, target_level=1)

    with pytest.raises(ValueError, match='(?i)bootstrap'):
        compile_stage1(bootstrap, tmp_path/'bootstrap', context=ctx)
    small = replace(ctx, working_prime_universe=Q64[:1], basis_at_level=(Q64[:1],), digit_partition=(Q64[:1],))
    with pytest.raises(ValueError, match='(?i)level|UNSAT'):
        compile_stage1(_x4_model(), tmp_path/'short', context=small)
    a = compile_stage1(_x4_model(), tmp_path/'catalog', context=PrimeCatalog((small, ctx)))
    assert a.manifest['crypto_context']['basis_at_level'] == [list(row) for row in ctx.basis_at_level]


def test_explicit_scale_view_and_dynamic_pt_consumers(tmp_path):
    import numpy as np
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import compile_stage1
    from hefra.mlir import inspect_type
    ctx, _ = _catalog()
    s = ctx.ladder(2.**40)[-1]
    target = math.nextafter(s, math.inf)

    @fhe_func(logN=3, input_types={'x': 'fhe.Ciphertext', 'p': 'fhe.Plaintext'})
    def graph(x, *, p):
        pt = fhe.encode(p)
        return fhe.reinterpret_scale(x, target), p-x, np.array([1., 0.])-x, x+pt, x**2+pt

    a = compile_stage1(graph, tmp_path/'views', context=ctx)
    args = _block(a.module).arguments
    assert inspect_type(args[0].type)['scale'] == s
    assert a.manifest['interface']['outputs'][0]['scale_bits'] == scale_bits(target)
    # The same dynamic slot array is encoded at both consumer levels; the raw
    # argument never becomes an external, fixed-level, encoded PT parameter.
    enc = [op for op in _ops(a.module, 'rns.encode_ckks') if op.operands[0] == args[1]]
    assert len({tuple(inspect_type(op.results[0].type)['basis']) for op in enc}) == 2

    @fhe_func(logN=3)
    def far_view(x: fhe.Ciphertext):
        return fhe.reinterpret_scale(x, 2*s)

    with pytest.raises(ValueError, match='rel_tol'):
        compile_stage1(far_view, tmp_path/'bad-view', context=ctx)


def test_mod_drop_cannot_introduce_limbs(tmp_path):
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import CryptoContext, Profile, compile_stage1
    # The next lower level is not a subset. Treating level as a limb count
    # would incorrectly accept a projection to a basis containing a new prime.
    ctx = CryptoContext(4, (41, 17, 73), (97,), ((41, 73), (41, 17)), ((41,), (17, 73)),
                        'rational', 'test-only-ternary')

    @fhe_func(logN=2)
    def graph(x: fhe.Ciphertext):
        return fhe.mod_drop(x, 0)

    profile = Profile(bottom_scale=1., b_min=0., drift_band=8.)
    with pytest.raises(ValueError, match='(?i)subset'):
        compile_stage1(graph, tmp_path/'bad-drop', context=ctx, profile=profile)

    from hefra.stage1.native import fhe_expand_and_inline, fhe_level_and_scale_plan, verify_fhe_crypto_contract, convert_fhe_to_rns
    from hefra.mlir import inspect_type

    @fhe_func(logN=2)
    def rational(x: fhe.Ciphertext):
        return fhe.rescale_next(x)

    module, raw = rational.trace()
    fhe_expand_and_inline(module, ctx, raw_sources=raw)
    fhe_level_and_scale_plan(module, ctx, profile, raw_sources=raw)
    op, = _ops(module, 'fhe.rescale_next')
    scale = inspect_type(op.operands[0].type)['scale']
    assert scale_bits(inspect_type(op.results[0].type)['scale']) == scale_bits(scale / (17/73))
    verify_fhe_crypto_contract(module, ctx, profile, warn=False)
    with pytest.raises(ValueError, match='unsupported rescale'):
        convert_fhe_to_rns(module, ctx)


def test_trace_with_precomputed_digest_and_content_validation(tmp_path, monkeypatch):
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import compile_stage1
    path = tmp_path/'external.f64'
    data = struct.pack('<4d', *SLOTS)
    digest = sha256(data).hexdigest()
    path.write_bytes(data)

    @fhe_func(logN=3)
    def model(x: fhe.Ciphertext):
        return x + fhe.const_raw('weight', shape=(4,), path=path, sha256=digest)

    with monkeypatch.context() as m:
        m.setattr('hefra.dsl.native._file_digest', lambda *args: pytest.fail('unexpected payload read in trace'))
        module, sources = model.trace()
    assert sources == {'weight': path} and str(path) not in str(module)
    path.write_bytes(bytes(32))
    with pytest.raises(ValueError, match='raw source changed'):
        compile_stage1((module, sources), tmp_path/'bad', context=_catalog()[0])


@pytest.mark.parametrize('preserve_fhe', [False, True])
def test_catalog_retries_post_rescale_drift_before_selecting_context(tmp_path, preserve_fhe):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import PlanningUnsat, PrimeCatalog, compile_stage1

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext):
        return fhe.square(x)

    valid, _ = _catalog()
    q = Q32[:3]
    drift = replace(valid, working_prime_universe=q, basis_at_level=(q[:1], q[:2], q),
                    digit_partition=(q[:2], q[2:]))
    with pytest.raises(PlanningUnsat, match='drift band'):
        compile_stage1(graph, tmp_path/'bad', context=drift, preserve_fhe=preserve_fhe)
    a = compile_stage1(graph, tmp_path/'good', context=PrimeCatalog((drift, valid)), preserve_fhe=preserve_fhe)
    assert a.context == valid and a.manifest['version'] == (2 if preserve_fhe else 1)


def test_stat_index_cache_and_zero_payload_io(tmp_path, monkeypatch):
    import builtins
    import io
    from hefra import cache
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import compile_stage1, verify_rns_artifact
    ctx, _ = _catalog()
    path = tmp_path/'fixture.f64'
    path.write_bytes(struct.pack('<4d', *SLOTS))

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext):
        return x + fhe.const_raw('weight', path=path, shape=(4,))

    def build(name):
        return compile_stage1(graph, tmp_path/name, context=ctx, cache_dir=tmp_path/'cache')

    # Deterministically exercise a racy same-size edit and a subsequent stable
    # hit, independent of the host filesystem's timestamp granularity.
    metadata = {'dev': 17, 'ino': 51, 'size': 32, 'mtime_ns': 25, 'ctime_ns': 25}
    monkeypatch.setattr(cache, '_snapshot', lambda _: metadata.copy())
    monkeypatch.setattr(cache, '_mount_scope', lambda _: 'fixture-fs')
    monkeypatch.setattr(cache.time, 'time_ns', lambda: 25)
    a = build('a')
    assert not a.cache_hit
    before = path.read_bytes()
    path.write_bytes(struct.pack('<4d', *reversed(SLOTS)))
    monkeypatch.setattr(cache.time, 'time_ns', lambda: 3_000_000_025)
    b = build('b')
    assert not b.cache_hit
    digest = sha256(path.read_bytes()).hexdigest()
    blob = b.root/'raw'/f'{digest}.bin'
    assert blob.read_bytes() == path.read_bytes() != before
    assert a.manifest != b.manifest
    assert (b.root/'stat-index.json').is_file()

    def guarded(fn):
        def open_(file, *args, **kwargs):
            if isinstance(file, (str, bytes, os.PathLike)):
                p = Path(os.fsdecode(file))
                assert p != path and p.suffix != '.bin', f'unexpected payload open: {p}'
            return fn(file, *args, **kwargs)
        return open_

    with monkeypatch.context() as m:
        # StatIndex may open its source fd to fstat. It must NOT stream the
        # contents; ordinary Python path opens must not bypass the index.
        m.setattr(cache, '_stream_digest', lambda *a, **kw: pytest.fail('rehash on stable cache hit'))
        m.setattr(builtins, 'open', guarded(builtins.open))
        m.setattr(io, 'open', guarded(io.open))
        hit = build('hit')
        assert hit.cache_hit and hit.manifest == b.manifest
        assert (hit.root/'raw'/blob.name).samefile(blob)
        # Gate 1B only validates metadata and byte lengths. Disallow even an
        # os.open of a raw payload (including the external source) on reload.
        m.setattr(os, 'open', guarded(os.open))
        assert verify_rns_artifact(hit.root).manifest == b.manifest

    # Even two valid, same-shaped RNS programs cannot be swapped between
    # manifests. Replace the link, not the shared immutable cache object.
    swapped = a.root/'program.rns.mlirbc'
    swapped.unlink()
    swapped.write_bytes((b.root/'program.rns.mlirbc').read_bytes())
    with pytest.raises(ValueError):
        verify_rns_artifact(a.root)

    # Gate 1B still rejects a missing payload, without reading any bytes.
    (hit.root/'raw'/blob.name).unlink()
    with pytest.raises(ValueError, match='(?i)blob|raw'):
        verify_rns_artifact(hit.root)


def _check_l2(root):
    from hefra._native.loader import is_packaged_install
    if not is_packaged_install():
        # Select the non-shipping extension before anything imports hefra.mlir.
        from hefra._build.build import build_native

        build_native(dialects='func,arith', passes='none', extensions='benchmarks/single_track_neg_opt')
    from hefra.bench.single_track_neg_opt import register_passes
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import compile_stage1
    register_passes()
    ctx, c = _catalog()

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext, y: fhe.Ciphertext):
        return -(-x) + (-y)

    variants = [('baseline', (), {'rns.poly_neg': 6, 'rns.poly_add': 2}),
                ('folded', ('bench-single-track-neg-opt-fold',), {'rns.poly_sub': 2})]
    sk = ckks.keygen(c, 21)
    xs = [ckks.encrypt(SLOTS, c.basis_at_level[-1], _ladder(c, 2.**40)[-1], sk, c, seed) for seed in (7, 11)]
    expected = ckks.sub(*xs)
    for name, pipeline, counts in variants:
        artifact = compile_stage1(graph, root/name, context=ctx, extra_passes=pipeline, cache_dir=root/'cache')
        assert not artifact.cache_hit  # stage1_key must distinguish the L2 pipeline
        reloaded = _reload(artifact.root)
        ops = [op.operation.name for op in _block(reloaded.module).operations if op.operation.name.startswith('rns.poly_')]
        assert {n: ops.count(n) for n in set(ops)} == counts
        result, = _evaluate(reloaded, xs)
        _exact(result, expected)


def test_real_l2_fold_changes_persisted_program(tmp_path):
    _child('check-l2', tmp_path)


def _check_imports(root):
    # Check the front end independently before importing any Stage 1 package.
    from hefra.dsl.native import fhe, fhe_func

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext):
        return fhe.relu(x) + .125

    graph.trace()
    assert not FORBIDDEN.intersection(sys.modules), sorted(FORBIDDEN.intersection(sys.modules))
    from hefra.stage1.native import compile_stage1, verify_rns_artifact
    artifact = compile_stage1(_x4_model(), root/'isolated', context=_catalog()[0])
    verify_rns_artifact(artifact.root)
    assert not FORBIDDEN.intersection(sys.modules), sorted(FORBIDDEN.intersection(sys.modules))


def test_native_import_isolation(tmp_path):
    _child('check-imports', tmp_path)


if __name__ == '__main__':
    mode, directory = sys.argv[1:]
    {'produce-x4': _produce_x4, 'check-x4': _check_x4, 'check-l2': _check_l2,
     'check-imports': _check_imports}[mode](Path(directory))
