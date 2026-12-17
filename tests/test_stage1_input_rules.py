"""Custom-call constraints during candidate selection and frozen port replay."""
from dataclasses import replace
import math
import os

import pytest

from test_bootstrap_strategy import DENSE, _options, _plans
from test_stage1_native import _catalog, _ops

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def _compile(graph, root, contract, **options):
    from hefra.stage1 import CustomCall, CustomRegistry, compile_stage1
    calls = CustomRegistry([CustomCall(contract, 'B')])
    return compile_stage1(graph, root, allow_research=True, custom_calls=calls, **options)


def test_auto_bootstrap_backtracks_for_exact_custom_input(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import CustomContract, InputRule, NumericWarning, PlanningUnsat, scale_from_bits

    def run(name, target, contract):
        @fhe_func(logN=3, input_bounds={'x': .5})
        def graph(x: fhe.Ciphertext):
            return fhe.custom_call(contract.semantic_id, fhe.bootstrap(x, target_level=target))

        return _compile(graph, tmp_path/name, contract, **_options(DENSE, remaining=2))

    # Use the actual binary64 exit scale, not the nominal profile scale.
    base = CustomContract('test.consume_refresh@1')
    with pytest.warns(NumericWarning):
        reference = run('reference', 1, base)
    bits = _plans(reference)[0]['schedule'][-1][1]
    contract = replace(base, input_rules=(InputRule.exact(1, scale_from_bits(bits)),))
    with pytest.raises(PlanningUnsat, match='input 0 level or scale mismatch'):
        run('fixed', 2, contract)
    assert not (tmp_path/'fixed').exists()
    with pytest.warns(NumericWarning):
        artifact = run('auto', None, contract)
    plan, = _plans(artifact)
    assert plan['target_level'] == 1 and plan['schedule'][-1] == [1, bits, 2]
    assert artifact.manifest['imports'][0]['contract_sha256'] == contract.sha256
    assert artifact.module.operation.verify()


@pytest.mark.parametrize('planned, name', [(True, 'fhe.custom_call'), (False, 'rns.opaque_call')])
def test_only_trial_planning_can_retry_a_scale_mismatch(tmp_path, planned, name):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import CustomContract, InputRule, NumericWarning, OutputRule, PlanningUnsat, Stage1Error
    ctx = _catalog()[0]
    scale = ctx.ladder(2.**40)[-1]
    base = CustomContract('test.check_scale@1', ('ct2', 'pt'))

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext):
        return fhe.custom_call(base.semantic_id, x, fhe.encode(1., level=2, scale=math.nextafter(scale, math.inf)))

    with pytest.warns(NumericWarning):
        artifact = _compile(graph, tmp_path/'valid', base, context=ctx, preserve_fhe=planned)
    op, = _ops(artifact.module, name)
    for rule in (InputRule.exact(2, scale), InputRule(same_as=0)):
        strict = replace(base, input_rules=(None, rule))
        with pytest.raises(PlanningUnsat, match='input 1 level or scale mismatch'):
            _compile(graph, tmp_path/'invalid', strict, context=ctx, preserve_fhe=planned)
        with pytest.raises(Stage1Error, match='input 1 level or scale mismatch') as exc:
            strict.infer(tuple(v.type for v in op.operands), ctx)
        assert not isinstance(exc.value, PlanningUnsat)

    # A malformed result signature is not a reason to try another candidate,
    # even when the input scales also disagree.
    wrong = replace(base, outputs=(OutputRule(ncomp=1),), input_rules=(None, InputRule(same_as=0)))
    with pytest.raises(Stage1Error, match='result kind mismatch') as exc:
        _compile(graph, tmp_path/'wrong-result', wrong, context=ctx, preserve_fhe=planned)
    assert not isinstance(exc.value, PlanningUnsat)


@pytest.mark.parametrize('forward', [False, True])
def test_deferred_pt_matches_shared_raw_product_edge(tmp_path, forward):
    from hefra.dsl import fhe, fhe_func
    from hefra.mlir import inspect_type
    from hefra.stage1 import CustomContract, InputRule, NumericWarning, OutputRule
    kinds = ('pt', 'pt', 'ct3') if forward else ('ct3', 'pt')
    rules = (InputRule(same_as=1), InputRule(same_as=2), None) if forward else (None, InputRule(same_as=0))
    output = OutputRule.exact(0, 2.**40, input_index=kinds.index('ct3'))
    contract = CustomContract('test.consume_product@1', kinds, (output,), input_rules=rules)

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext):
        p = fhe.square(x)
        args = (fhe.encode(1.), fhe.encode(2.), p) if forward else (p, fhe.encode(1.))
        return fhe.custom_call(contract.semantic_id, *args), p

    with pytest.warns(NumericWarning):
        a = _compile(graph, tmp_path/'shared', contract, context=_catalog()[0], preserve_fhe=True)
    assert a.module.operation.verify()
    square, = _ops(a.module, 'fhe.square')
    call, = _ops(a.module, 'fhe.custom_call')
    ret, = _ops(a.module, 'func.return')
    assert call.operands[kinds.index('ct3')] == square.result
    raw, managed = (inspect_type(v.type) for v in (square.result, ret.operands[1]))
    assert (raw['ncomp'], raw['level']) == (3, 2)
    assert (managed['ncomp'], managed['level']) == (2, 1)
    for v in call.operands:
        port = inspect_type(v.type)
        assert (port['level'], port['scale']) == (raw['level'], raw['scale'])

    with pytest.warns(NumericWarning):
        lowered = _compile(graph, tmp_path/'rns', contract, context=_catalog()[0])
    opaque, = _ops(lowered.module, 'rns.opaque_call')
    ct = inspect_type(opaque.operands[kinds.index('ct3')].type)
    assert ct['ncomp'] == 3 and ct['scale'] == raw['scale']
    for v in opaque.operands:
        port = inspect_type(v.type)
        assert (port['basis'], port['scale']) == (ct['basis'], ct['scale'])


def test_deferred_equality_cycle_needs_anchors_and_valid_port_kinds(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.mlir import inspect_type
    from hefra.stage1 import CustomContract, InputRule, NumericWarning, PlanningUnsat, Stage1Error
    c = CustomContract('test.cycle@1', ('ct2', 'pt', 'pt'),
                       input_rules=(None, InputRule(same_as=2), InputRule(same_as=1)))

    def run(name, level, contract=c):
        @fhe_func(logN=3)
        def graph(x: fhe.Ciphertext):
            return fhe.custom_call(c.semantic_id, x, fhe.encode(1., level=level), fhe.encode(2., scale=2.**40))

        return _compile(graph, tmp_path/name, contract, context=_catalog()[0], preserve_fhe=True)

    with pytest.warns(NumericWarning):
        a = run('anchored', 1)
    call, = _ops(a.module, 'fhe.custom_call')
    for v in call.operands[1:]:
        port = inspect_type(v.type)
        assert (port['level'], port['scale']) == (1, 2.**40)
    with pytest.raises(Stage1Error, match='encode needs') as exc:
        run('missing', None)
    assert not isinstance(exc.value, PlanningUnsat)
    with pytest.raises(Stage1Error, match='input kinds mismatch') as exc:
        run('wrong-kind', None, replace(c, inputs=('ct2', 'ct2', 'pt')))
    assert not isinstance(exc.value, PlanningUnsat)
