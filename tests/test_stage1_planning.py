"""Application planning on real native FHE graphs, without an L2 extension."""
from collections import Counter
import os

import pytest

from test_stage1_native import _block, _catalog, _ops

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def _port(ctx, level=2):
    scale = ctx.ladder(2.**40)[level]
    return f'!fhe.ct<ctx=@ctx0, keyset=@ks0, ncomp=2, level={level}, scale={scale:.17e}:f64>'


def _inspect(monkeypatch):
    """Keep ordinary data, not borrowed wrappers over the subsequently lowered module."""
    from hefra.stage1 import native
    before = native.convert_fhe_to_rns
    ops = Counter()

    def record(module, *args, **kw):
        assert module.operation.verify()
        ops.update(op.operation.name for op in _block(module).operations)
        return before(module, *args, **kw)

    monkeypatch.setattr(native, 'convert_fhe_to_rns', record)
    return ops


def test_no_implicit_management_in_manual_trace(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Planning, compile_stage1, verify_rns_artifact
    ctx, _ = _catalog()

    @fhe_func(logN=3, input_types=[_port(ctx)])
    def chain(x):
        return (x*x)*x

    m, _ = chain.trace()
    assert m.operation.verify() and len(_ops(m, 'fhe.relin')) == 1
    with pytest.raises(ValueError, match='explicit fhe.relin'):
        compile_stage1(chain, tmp_path/'missing', context=ctx, planning=Planning(scale='strict'))
    assert not (tmp_path/'missing').exists()

    @fhe_func(logN=3, input_types=[_port(ctx)])
    def delayed(x):
        p = fhe.square(x)
        return fhe.rescale_next(fhe.relin(p + p))

    m, _ = delayed.trace(manual=True)
    assert m.operation.verify()
    assert [o.operation.name for o in _block(m).operations] == [
        'fhe.square', 'fhe.add', 'fhe.relin', 'fhe.rescale_next', 'func.return']
    result = compile_stage1(delayed, tmp_path/'full', context=ctx, planning=Planning(scale='strict', boot='strict'))
    assert verify_rns_artifact(result.root).root_digest == result.root_digest
    assert len(result.manifest['interface']['outputs'][0]['basis']) == 2


def test_types_are_derived_not_guessed(tmp_path, monkeypatch):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Planning, compile_stage1
    ctx, _ = _catalog()
    strict = Planning(scale='strict')

    @fhe_func(logN=3)
    def no_input(x: fhe.Ciphertext):
        return x

    @fhe_func(logN=3, input_types=[_port(ctx)])
    def no_scale(x):
        return fhe.rescale_next(x * fhe.encode(.375))

    @fhe_func(logN=3, input_types=[_port(ctx)])
    def bad_join(x):
        return x + fhe.mod_drop(x, 1)

    for i, (graph, reason) in enumerate(((no_input, 'input level'), (no_scale, 'encode needs'),
                                          (bad_join, 'automatic alignment disabled'))):
        path = tmp_path/f'bad-{i}'
        with pytest.raises(ValueError, match=reason):
            compile_stage1(graph, path, context=ctx, planning=strict)
        assert not path.exists()

    @fhe_func(logN=3, input_types=[_port(ctx)])
    def precise(x):
        # No choice of encoding level, since x has a fixed level. No trailing rescale requested.
        return x * fhe.encode(.375, scale=2.**40)

    ops = _inspect(monkeypatch)
    compile_stage1(precise, tmp_path/'precise', context=ctx, planning=strict)
    assert ops['fhe.rescale_next'] == 0 and ops['fhe.encode'] == 1


def test_mixed_uses_do_not_steal_the_shared_product(tmp_path, monkeypatch):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Planning, compile_stage1
    ctx, _ = _catalog()

    @fhe_func(logN=3)
    def mixed(x: fhe.Ciphertext, y: fhe.Ciphertext):
        left, right = x * .25, y * .5
        return fhe.rescale_next(left + right), left

    ops = _inspect(monkeypatch)
    a = compile_stage1(mixed, tmp_path/'mixed', context=ctx, planning=Planning())
    assert ops['fhe.rescale_next'] == 2 and ops['fhe.mul_plain'] == 2
    left, right = a.manifest['interface']['outputs']
    assert left['basis'] == right['basis'] and len(left['basis']) == 2
    assert left['scale_bits'] == right['scale_bits']


def test_shared_ct3_and_managed_return_use_the_same_product(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Planning, compile_stage1, verify_rns_artifact
    from oracle import ckks
    from test_stage1_native import _evaluate, _exact, SLOTS
    ctx, reference = _catalog()

    @fhe_func(logN=3, input_types=[_port(ctx)], input_bounds={'x': .5})
    def split(x):
        p = fhe.square(x)
        return fhe.rescale_next(fhe.relin(p+p)), p

    # Give the pass the two raw uses, before ordinary DSL normalization.
    graph = split.trace(manual=True)
    a = compile_stage1(graph, tmp_path/'mixed', context=ctx, input_bounds={0: .5},
                       planning=Planning(passes=['cse']), allow_research=True)
    loaded = verify_rns_artifact(a.root)
    sk = ckks.keygen(reference, 13)
    rk = ckks.evk_gen_relin(sk, reference, 14)
    x = ckks.encrypt(SLOTS, reference.basis_at_level[2], ctx.ladder(2.**40)[2], sk, reference, 15)
    # Both Relin sites bind the same logical key, not necessarily one EVK record.
    assert {e['key_name'] for e in loaded.manifest['evks']} == {'ks0.relin'}
    delayed, ordinary = _evaluate(loaded, [x], {'ks0.relin': rk})
    p = ckks.mul(x, x)
    _exact(delayed, ckks.rescale_next(ckks.relin(ckks.add(p, p), rk)))
    _exact(ordinary, ckks.rescale_next(ckks.relin(p, rk)))


def test_explicit_drop_is_not_an_alignment_shortcut(tmp_path, monkeypatch):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Planning, compile_stage1
    ctx, _ = _catalog()

    @fhe_func(logN=3, input_types=[_port(ctx)])
    def join(x):
        # Same level, deliberately different scales. Both sides need repair
        # at level 0; rewinding the explicit drop would instead end at 1.
        left = fhe.mod_drop(x, 1)
        right = fhe.rescale_next(x * fhe.encode(.25, scale=2.**39))
        return left + right

    ops = _inspect(monkeypatch)
    result = compile_stage1(join, tmp_path/'residual', context=ctx, planning=Planning())
    assert ops['fhe.mod_drop'] == 1 and ops['fhe.rescale_next'] == 3
    assert len(result.manifest['interface']['outputs'][0]['basis']) == 1


def test_trace_and_expansion_mark_only_inferred_management(tmp_path, monkeypatch):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Planning, compile_stage1
    from hefra.stage1._planning import AuthorPipeline
    ctx, _ = _catalog()

    @fhe_func(logN=3, input_types=[_port(ctx)])
    def graph(x):
        p = x*x
        return p+p, p, fhe.poly_eval(x, (0., 0., 1.)), fhe.rescale_next(fhe.relin(x*x))

    with pytest.raises(ValueError, match='explicit expansion'):
        compile_stage1(graph, tmp_path/'manual', context=ctx, planning=Planning(scale='strict'))
    handoff = AuthorPipeline._check

    def inspect(self, module):
        for name in ('fhe.relin', 'fhe.rescale_next'):
            ops = _ops(module, name)
            assert ['hefra.inferred' in op.attributes for op in ops] == [True, True, False]
            assert ['hefra.pin' in op.attributes for op in ops] == [False, False, True]
        ret, = _ops(module, 'func.return')
        assert ret.operands[1] == _ops(module, 'fhe.rescale_next')[0].result
        return handoff(self, module)

    monkeypatch.setattr(AuthorPipeline, '_check', inspect)
    a = compile_stage1(graph, tmp_path/'author', context=ctx, allow_research=True,
                       planning=Planning(passes=['canonicalize'], scale='strict'))
    assert len(a.manifest['interface']['outputs']) == 4


def test_authorization_and_identity(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Planning, compile_stage1
    ctx, _ = _catalog()
    for kw in (dict(scale='manual'), dict(boot=True), dict(passes='cse'), dict(passes=[' ']), dict(passes=[None])):
        with pytest.raises(ValueError):
            Planning(**kw)

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext):
        return x * .25

    opts = dict(context=ctx, cache_dir=tmp_path/'cache')
    passes = ['cse']
    p = Planning(passes=passes)
    passes.clear()
    assert p.passes == ('cse',)
    with pytest.raises(ValueError, match='research opt-in'):
        compile_stage1(graph, tmp_path/'denied', planning=p, **opts)
    with pytest.raises(ValueError, match='Planning'):
        compile_stage1(graph, tmp_path/'invalid', planning={'passes': ['cse']}, **opts)
    assert not (tmp_path/'cache').exists()
    original = graph.trace()
    source = str(original[0])
    seen = set()
    for i, policy in enumerate((None, Planning(), p, Planning(passes=('cse',), boot='strict'))):
        a, b = [compile_stage1(original, tmp_path/f'{i}-{j}', planning=policy, allow_research=True, **opts)
                for j in range(2)]
        assert not a.cache_hit and b.cache_hit and a.root_digest == b.root_digest
        assert a.manifest['cache_key'] not in seen
        seen.add(a.manifest['cache_key'])
        assert str(original[0]) == source


def test_assist_keeps_fixed_encode_and_splits_only_free_encodes(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Planning, PlanningUnsat, compile_stage1
    ctx, _ = _catalog()
    s = ctx.ladder(2.**40)[-1]

    @fhe_func(logN=3, input_types=[_port(ctx), 'fhe.Plaintext'])
    def two_levels(x, weights):
        p = fhe.encode(weights)
        return x+p, fhe.mod_drop(x, 1)+p

    a = compile_stage1(two_levels, tmp_path/'split', context=ctx, planning=Planning())
    assert len(_ops(a.module, 'rns.encode_ckks')) == 2
    with pytest.raises(PlanningUnsat, match='explicit encode conflicts'):
        compile_stage1(two_levels, tmp_path/'conflict', context=ctx, planning=Planning(scale='strict'))

    @fhe_func(logN=3, input_types=[_port(ctx)])
    def fixed(x):
        return x * fhe.encode(.25, scale=s / 2)

    a = compile_stage1(fixed, tmp_path/'fixed', context=ctx, planning=Planning())
    from hefra.stage1 import scale_bits
    assert a.manifest['interface']['outputs'][0]['scale_bits'] == scale_bits((s*(s/2))/ctx.divisor(2))


@pytest.mark.parametrize('fault', ['erase_pin', 'projection', 'change_target', 'bad_pin'])
def test_author_handoff_rejects_invalid_commitments(tmp_path, monkeypatch, fault):
    from hefra.dsl import fhe, fhe_func
    from hefra.mlir import ir
    from hefra.stage1 import Planning, Stage1Error, compile_stage1
    from hefra.stage1._planning import AuthorPipeline
    from test_bootstrap_strategy import DENSE, _options

    @fhe_func(logN=3, input_bounds={'x': .5})
    def graph(x: fhe.Ciphertext):
        return fhe.bootstrap(x, target_level=1)

    check = AuthorPipeline._check

    def inject(self, module):
        op, = _ops(module, 'fhe.bootstrap')
        if fault == 'erase_pin':
            del op.attributes['hefra.pin']
        elif fault == 'projection':
            op.attributes['real_projection'] = ir.BoolAttr.get(True)
        elif fault == 'change_target':
            op.attributes['target_level'] = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 2)
        else:
            op.attributes['hefra.pin'] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), 123)
        assert module.operation.verify()  # all four mutations are MLIR-legal
        return check(self, module)

    monkeypatch.setattr(AuthorPipeline, '_check', inject)
    out = tmp_path/'denied'
    with pytest.raises(Stage1Error, match='projection changed|fixed fhe.bootstrap|explicit source|source pin'):
        compile_stage1(graph, out, planning=Planning(passes=['cse']), allow_research=True, **_options(DENSE))
    assert not out.exists()


def test_zero_hit_does_not_manufacture_bootstrap_or_keys(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Planning, compile_stage1
    from test_bootstrap_strategy import DENSE, _options

    @fhe_func(logN=3)
    def identity(x: fhe.Ciphertext):
        return x

    opts = _options(DENSE)
    a = compile_stage1(identity, tmp_path/'nohit', planning=Planning(passes=['cse'], boot='strict'),
                       allow_research=True, **opts)
    baseline = compile_stage1(identity, tmp_path/'base', **opts)
    assert not a.manifest['evks'] and not a.manifest.get('bootstrap')
    assert a.root_digest == baseline.root_digest


def test_automatic_exit_obeys_preencoded_plaintext_in_strict_scale(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import NumericWarning, Planning, compile_stage1, scale_from_bits
    from test_bootstrap_strategy import DENSE, _options, _plans
    opts = _options(DENSE, remaining=2)
    scale = opts['profile'].bottom_scale
    ct = f'!fhe.ct<ctx=@ctx0, keyset=@ks0, ncomp=2, level=0, scale={scale:.17e}:f64>'

    @fhe_func(logN=3, input_types=[ct], input_bounds={'x': .5})
    def reference(x):
        return fhe.bootstrap(x, target_level=1)

    with pytest.warns(NumericWarning):
        a = compile_stage1(reference, tmp_path/'fixed', **opts)
    actual = scale_from_bits(a.manifest['interface']['outputs'][0]['scale_bits'])
    pt = f'!fhe.pt<ctx=@ctx0, level=1, scale={actual:.17e}:f64>'

    @fhe_func(logN=3, input_types=[ct, pt], input_bounds={'x': .5, 'bias': .125})
    def graph(x, bias):
        return fhe.bootstrap(x) + bias

    with pytest.warns(NumericWarning):
        b = compile_stage1(graph, tmp_path/'auto', planning=Planning(scale='strict'), **opts)
    assert _plans(b)[0]['target_level'] == 1
    assert a.manifest['interface']['outputs'] == b.manifest['interface']['outputs']


def test_target_search_does_not_replay_planning_passes(tmp_path, monkeypatch):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Planning, NumericWarning, compile_stage1
    from hefra.stage1._planning import AuthorPipeline
    from test_bootstrap_strategy import DENSE, _options, _plans

    opts = _options(DENSE, remaining=3)
    scale = opts['profile'].bottom_scale
    port = f'!fhe.ct<ctx=@ctx0, keyset=@ks0, ncomp=2, level=0, scale={scale:.17e}:f64>'

    @fhe_func(logN=3, input_types=[port], input_bounds={'x': .5})
    def model(x):
        y = fhe.bootstrap(x)
        w = y**4
        return y, w, fhe.bootstrap(w, target_level=1)

    with pytest.raises(ValueError, match='strict boot'):
        compile_stage1(model, tmp_path/'missing', planning=Planning(boot='strict'), **opts)
    calls = []
    run = AuthorPipeline.run

    def record(self, *args):
        calls.append(1)
        return run(self, *args)

    monkeypatch.setattr(AuthorPipeline, 'run', record)
    with pytest.warns(NumericWarning, match='bootstrap'):
        a = compile_stage1(model, tmp_path/'auto', planning=Planning(passes=('builtin.module(cse)',), scale='strict'),
                           allow_research=True, **opts)
    assert calls == [1]
    assert [p['target_level'] for p in _plans(a)] == [2, 1]
    assert a.manifest['numerical_status'] == a.manifest['conditional_status'] == 'Unknown'
