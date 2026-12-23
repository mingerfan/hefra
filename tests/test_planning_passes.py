"""Run via HEFRA_TEST_NATIVE=1 uv run --locked --with pytest hefra
--extra-ext benchmarks/planning_demo tests/test_planning_passes.py --allow-research.
The loaded native profile, not a mocked PassManager, runs both author passes.
"""
import os
from pathlib import Path
import sys

import pytest

from _rns_demo_oracle import CASES, SCALE, check_stage1
from test_bootstrap_strategy import DENSE, FFT, _options, _plans
from test_stage1_native import _evaluate, _exact, _ops

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_PLANNING_DEMO') != '1',
                                reason='requires the opt-in planning_demo profile')


@pytest.fixture(scope='module', autouse=True)
def register_demo():
    from hefra.bench.planning_demo import register_passes
    register_passes()


@pytest.mark.parametrize('case', CASES)
def test_scale_pass_matches_independent_hand_plan(tmp_path, case):
    from benchmarks.rns_fusion_demo.model import build as handwritten
    from hefra.bench.planning_demo.model import build, SCALE as pipeline
    from hefra.stage1 import Planning, compile_stage1, verify_rns_artifact
    graph, ctx, profile = build()
    model, _, _ = handwritten(case)
    baseline = compile_stage1(model, tmp_path/'hand', context=ctx, profile=profile)
    source = graph.trace()
    before = str(source[0])
    # Supplying a trace instead of a callable does not carry the DSL bounds.
    bounds = {0: .5, 1: .5}
    for mode in ('strict', 'assist'):
        policy = Planning(passes=(f'{pipeline}{{policy={case}}}',), scale=mode, boot='strict')
        result = compile_stage1(graph, tmp_path/mode, context=ctx, profile=profile, planning=policy,
                                allow_research=True)
        reopened = verify_rns_artifact(result.root)
        assert check_stage1(reopened, case)['scale'] == SCALE[case]
        assert reopened.root_digest == result.root_digest == baseline.root_digest
    via_module = compile_stage1(source, tmp_path/'module', context=ctx, profile=profile, input_bounds=bounds,
                                planning=policy, allow_research=True)
    assert check_stage1(via_module, case)['scale'] == SCALE[case]
    assert str(source[0]) == before


def test_integer_reference_detects_arithmetic_change_after_planning(tmp_path, monkeypatch):
    from hefra.bench.planning_demo.model import build, SCALE as pipeline
    from hefra.mlir import ir
    from hefra.stage1 import Planning, compile_stage1
    from hefra.stage1._planning import AuthorPipeline
    from _rns_demo_oracle import CTX, Q, TOP, inputs, slot_error
    from oracle import ckks
    graph, ctx, profile = build()
    check = AuthorPipeline._check

    def subtract(self, module):
        # A legal new program, but not the author's claimed weighted sum.
        add, = _ops(module, 'fhe.add')
        with ir.InsertionPoint(add):
            sub = ir.Operation.create('fhe.sub', operands=list(add.operands), results=[add.result.type])
        add.result.replace_all_uses_with(sub.result)
        add.erase()
        assert module.operation.verify()
        return check(self, module)

    monkeypatch.setattr(AuthorPipeline, '_check', subtract)
    a = compile_stage1(graph, tmp_path/'different', context=ctx, profile=profile, allow_research=True,
                       planning=Planning(passes=[pipeline], scale='strict'))
    assert a.manifest['numerical_status'] == 'Verified'
    _, expected, plain, sk = inputs('late', 0)
    x = ckks.encrypt((.125, .25, -.375, -.0625), Q, TOP, sk, CTX, 23)
    y = ckks.encrypt((-.3125, .375, .25, .1875), Q, TOP, sk, CTX, 29)
    got, = _evaluate(a, [x, y])
    with pytest.raises(AssertionError):
        _exact(got, expected)
    with pytest.raises(AssertionError, match='slot errors'):
        slot_error(ckks.decrypt(got, sk, CTX), plain)


def test_pass_failure_is_not_unsat_or_default_fallback(tmp_path):
    from hefra.bench.planning_demo.model import build, SCALE as pipeline
    from hefra.stage1 import Planning, PlanningUnsat, compile_stage1
    from hefra.mlir import ir
    graph, ctx, profile = build()
    for case, error, reason in [('invalid', ir.MLIRError, 'policy'),
                                ('too_low', PlanningUnsat, 'outside drift band')]:
        policy = Planning(passes=[f'{pipeline}{{policy={case}}}'], scale='strict')
        with pytest.raises(error, match=reason):
            compile_stage1(graph, tmp_path/case, context=ctx, profile=profile, planning=policy, allow_research=True)
        assert not (tmp_path/case).exists()


def test_place_first_bootstrap_on_return_and_check_integer_oracle(tmp_path):
    from hefra.bench.planning_demo.model import REFRESH
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import NumericWarning, Planning, compile_stage1, verify_rns_artifact
    from oracle import bootstrap, ckks
    from test_bootstrap_oracle import SCALE as entry_scale, toy_context

    @fhe_func(logN=3, input_bounds={'x': 1.})
    def graph(x: fhe.Ciphertext):
        return x

    opts = _options(FFT, DENSE)
    policy = Planning(passes=('cse', REFRESH+'{target=2}'), boot='strict')
    with pytest.warns(NumericWarning, match='bootstrap'):
        a = compile_stage1(graph, tmp_path/'first', planning=policy, allow_research=True, **opts)
    loaded = verify_rns_artifact(a.root)
    assert loaded.root_digest == a.root_digest and loaded.module.operation.verify()
    plan, = _plans(loaded)
    assert plan['target_level'] == 2 and plan['proposal']['strategy'] == DENSE
    assert loaded.manifest['numerical_status'] == loaded.manifest['conditional_status'] == 'Unknown'
    assert len(_ops(loaded.module, 'rns.mod_raise')) == 2
    ctx = toy_context(8, remaining=2)
    sk = ckks.keygen(ctx, 13)
    slots = [(-1)**j*(j+1)/8 + 1j*(2-j)/8 for j in range(4)]
    x = ckks.encrypt(slots, ctx.basis_at_level[0], entry_scale, sk, ctx, 14)
    relin = ckks.evk_gen_relin(sk, ctx, 15)
    conj = ckks.evk_gen_conj(sk, ctx, 16)
    rotations = {k: ckks.evk_gen_rot(k, sk, ctx, 16+k) for k in range(1, 4)}
    keys = {(key.kind, key.galois_elt): key for key in (relin, conj, *rotations.values())}
    evks = {r['key_name']: keys[r['kind'], r['galois_elt']] for r in loaded.manifest['evks']}
    actual, = _evaluate(loaded, [x], evks)
    _exact(actual, bootstrap.refresh(x, relin=relin, conj=conj, rotations=rotations))
    assert ckks.decrypt(actual, sk, ctx) == pytest.approx(slots, rel=0, abs=1e-5)
    with pytest.raises(ValueError, match='without a decomposition'):
        compile_stage1(graph, tmp_path/'unknown', context=opts['context'], profile=opts['profile'],
                       planning=policy, allow_research=True)


def test_existing_placement_and_author_continuation_share_one_trial(tmp_path):
    from hefra.bench.planning_demo.model import REFRESH
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import NumericWarning, Planning, PlanningUnsat, compile_stage1

    def graph(target):
        @fhe_func(logN=3, input_bounds={'x': .5})
        def chain(x: fhe.Ciphertext):
            y = fhe.bootstrap(x, target_level=target)
            return y, y**4
        return chain

    opts = _options(DENSE, remaining=3)
    policy = Planning(passes=[REFRESH+'{target=1}'])
    with pytest.raises(PlanningUnsat, match='level 0'):
        compile_stage1(graph(3), tmp_path/'fixed', planning=policy, allow_research=True, **opts)
    with pytest.warns(NumericWarning, match='bootstrap'):
        a = compile_stage1(graph(None), tmp_path/'auto', planning=policy, allow_research=True, **opts)
    assert [p['target_level'] for p in _plans(a)] == [2, 1]
    assert not (tmp_path/'fixed').exists()


def test_joint_planner_declines_short_candidate_and_matches_full_manual(tmp_path):
    from hefra.bench.planning_demo.model import REFRESH
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import NumericWarning, Planning, PrimeCatalog, compile_stage1
    options = _options(DENSE, remaining=2)
    ctx = options['context']
    options['context'] = PrimeCatalog((_options(DENSE, remaining=1)['context'], ctx))

    @fhe_func(logN=3, input_bounds={'x': .5})
    def joint(x: fhe.Ciphertext):
        return x*x

    strict = Planning(passes=[REFRESH+'{target=2}'], scale='strict', boot='strict')
    with pytest.warns(NumericWarning, match='bootstrap'):
        result = compile_stage1(joint, tmp_path/'joint', planning=strict, allow_research=True, **options)
    assert result.context == ctx and len(result.manifest['interface']['inputs'][0]['basis']) == 2
    assert _plans(result)[0]['target_level'] == 2
    scale = ctx.ladder(options['profile'].bottom_scale)[1]
    port = f'!fhe.ct<ctx=@ctx0, keyset=@ks0, ncomp=2, level=1, scale={scale:.17e}:f64>'

    @fhe_func(logN=3, input_types=[port], input_bounds={'x': .5})
    def joint(x):
        return fhe.bootstrap(fhe.rescale_next(fhe.relin(x*x)), target_level=2)

    options['context'] = ctx
    with pytest.warns(NumericWarning, match='bootstrap'):
        expected = compile_stage1(joint, tmp_path/'manual', planning=Planning(scale='strict', boot='strict'), **options)
    assert result.root_digest == expected.root_digest


def test_intentional_empty_edge_in_mixed_mode(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Planning, compile_stage1
    from test_stage1_native import _catalog
    ctx, _ = _catalog()

    @fhe_func(logN=3, input_bounds={'x': .5})
    def two_uses(x: fhe.Ciphertext):
        p = x * fhe.encode(.125, scale=2.**40)
        return p, p

    a = compile_stage1(two_uses, tmp_path/'edge', context=ctx, allow_research=True,
                       planning=Planning(passes=['bench-planning-demo-keep']))
    early, ordinary = a.manifest['interface']['outputs']
    assert [len(early['basis']), len(ordinary['basis'])] == [3, 2]
    assert len(_ops(a.module, 'rns.rescale_last')) == 2
    assert 'hefra.seal' not in str(a.module)


if __name__ == '__main__':
    if sys.argv[1:] != ['--allow-research'] or os.environ.get('HEFRA_TEST_NATIVE') != '1' or not __debug__:
        raise SystemExit(__doc__)
    os.environ['HEFRA_TEST_PLANNING_DEMO'] = '1'
    raise SystemExit(pytest.main(['-q', '-rs', str(Path(__file__).resolve())]))
