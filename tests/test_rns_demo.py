"""D0: the existing, post-outline Flow hook, including its timing controls."""
import math

import pytest

from _rns_demo_oracle import (
    CASES, CONTRACT, FIRST, ISOLATE, U64, _flatten, block, check_flow_report, check_status,
    check_trials, counts, demo_fixture as demo_fixture, early_flow, inputs, read_ir, slot_error, snapshot,
    trace, wire, word_digest,
)

FALLBACK = 'func.func(hefra-rns-contract-madd{mode=static allow-unplaced=true})'
VARIANTS = {
    'off': ('off', (), '--'),
    'author': ('off', (CONTRACT,), 'RR'),
    'builtin': ('static', (), 'LL'),
}
ORDER = {
    'post_on': ('static', (FIRST,), 'LL'),
    'post_off': ('off', (FIRST,), 'R-'),
    'post_explicit': ('off', (FIRST, FALLBACK), 'RL'),
}


def test_too_low_is_refused(experiment):
    from benchmarks.rns_fusion_demo.model import build
    from hefra.stage1 import compile_stage1
    model, ctx, profile = build('too_low')
    dest = experiment.out/'too_low.s1'
    with pytest.raises(ValueError, match='outside drift band'):
        compile_stage1(model, dest, context=ctx, profile=profile)
    assert not dest.exists()


@pytest.mark.parametrize('options,reason', [
    (dict(extra_passes=(CONTRACT,)), 'research opt-in'),
    (dict(expected_stage1_sha256='0'*64), 'root digest mismatch'),
])
def test_compile_denials(experiment, tmp_path, options, reason):
    from hefra.stage2 import compile_stage2_cpu
    source = experiment.artifacts['late']
    before = snapshot(source)
    with pytest.raises(ValueError, match=reason):
        compile_stage2_cpu(source, tmp_path/'bad.hefra', param_store_dir=tmp_path/'params', **options)
    assert not (tmp_path/'bad.hefra').exists() and not (tmp_path/'params/manifest.json').exists()
    assert before == snapshot(source)


@pytest.mark.parametrize('backend', ['cpu', 'sm80'])
def test_original_defaults(experiment, backend):
    """Retain the real original default-path bytes for a same-toolchain comparison."""
    directory, report = experiment.compile('late', backend, f'default/{backend}', research=False)
    check_flow_report(report)
    with experiment.artifacts['late'].module.context:
        assert trace(read_ir(directory, 'logical.flow.mlir')) == 'LL'


def test_matrix_and_order_controls(experiment):
    programs = {}
    for case in CASES:
        for backend in ('cpu', 'sm80'):
            variants = VARIANTS | ORDER if (case, backend) == ('late', 'cpu') else VARIANTS
            for tag, (madd, extra, sides) in variants.items():
                name = f'{case}/{backend}-{tag}'
                directory, report = experiment.compile(
                    case, backend, name, research=bool(extra), isolated=True, residue_format=U64,
                    encode_route='coeff', stage2_fusions=dict(ISOLATE, madd=madd),
                    extra_passes=extra, allow_research=bool(extra))
                check_flow_report(report, extra, extra)
                fused = 0 if case == 'early' else 2 - sides.count('-')
                wanted = [4-fused, 2-fused, fused]
                with experiment.artifacts[case].module.context:
                    flow = read_ir(directory, 'logical.flow.mlir')
                    if case == 'early':
                        evidence = early_flow(flow)
                    else:
                        evidence = dict(sides=trace(flow), counts=counts(block(flow)))
                        assert evidence == dict(sides=sides, counts=wanted), (name, evidence)
                if backend == 'sm80':
                    evidence.update(wire(directory/'model.hefra', wanted, 29 if case == 'early' else 21-fused))
                else:
                    programs[name] = bool(extra)
                experiment.log('flow', name=name, **evidence)
    assert len(programs) == 12
    experiment.replay(programs)


# Isolated pattern tests complement, never replace, the real publisher above.
@pytest.mark.parametrize('tail', [
    '%out = rns.poly_add %p, %p : (!p,!p) -> !p',
    '%q = rns.poly_neg %p : (!p) -> !p\n%out = rns.poly_add %p, %q : (!p,!p) -> !p',
    '%q = rns.poly_add %p, %c : (!p,!p) -> !p\n%out = rns.poly_add %q, %p : (!p,!p) -> !p',
    '%out = rns.poly_add %p, %c {demo.unknown="no"} : (!p,!p) -> !p',
], ids=['double-use', 'fork', 'two-consumers', 'annotated-add'])
def test_no_unsafe_contraction(experiment, tail):
    _unchanged('%p = rns.poly_mul %a, %b : (!p,!p) -> !p\n' + tail)


def _unchanged(body, *, private=False):
    from hefra.mlir import create_context, ir, passmanager
    from test_stage2_madd import _module
    with create_context():
        module = _module(body)
        if private:
            module.body.operations[0].attributes['sym_visibility'] = ir.StringAttr.get('private')
        assert module.operation.verify()
        before = str(module)
        for pipeline in (CONTRACT, FIRST):
            passmanager.PassManager.parse(f'builtin.module({pipeline})').run(module.operation)
            assert module.operation.verify() and str(module) == before


def test_private_and_incompatible_placement(experiment):
    _unchanged('''
      %p = rns.poly_mul %a, %b : (!p,!p) -> !p
      %out = rns.poly_add %p, %c : (!p,!p) -> !p''', private=True)
    _unchanged('''
      %p = rns.poly_mul %a, %b {affinity=#flow.device_affinity<@gpu0,[0]>} : (!p,!p) -> !p
      %out = rns.poly_add %p, %c {flow.affinity=#flow.device_affinity<@gpu1,[1]>} : (!p,!p) -> !p''')
    _unchanged('''
      %p = rns.poly_mul %a, %b {demo.unknown=1:i64} : (!p,!p) -> !p
      %out = rns.poly_add %c, %p : (!p,!p) -> !p''')


@pytest.mark.parametrize('pair', ['%p, %c', '%c, %p'])
def test_either_side_and_all_result_users(experiment, pair):
    from hefra.mlir import create_context, passmanager
    from test_stage2_madd import _module
    with create_context():
        module = _module(f'''
          %p = rns.poly_mul %a, %b : (!p,!p) -> !p
          %s = rns.poly_add {pair} : (!p,!p) -> !p
          %out = rns.poly_sub %s, %s : (!p,!p) -> !p''')
        assert module.operation.verify()
        passmanager.PassManager.parse(f'builtin.module({CONTRACT})').run(module.operation)
        body = block(module)
        madd, sub, ret = body.operations
        assert counts(body) == [0, 0, 1] and tuple(madd.operands) == tuple(body.arguments)
        assert tuple(sub.operands) == (madd.result, madd.result) and ret.operands[0] == sub.result


@pytest.mark.parametrize('shared', ['left', 'right'])
def test_shared_product_is_retained(experiment, shared):
    from hefra.mlir import create_context, passmanager
    from test_stage2_madd import _module
    with create_context():
        module = _module(f'''
          %left = rns.poly_mul %a, %b : (!p,!p) -> !p
          %right = rns.poly_mul %b, %c : (!p,!p) -> !p
          %s = rns.poly_add %left, %right : (!p,!p) -> !p
          %out = rns.poly_sub %s, %{shared} : (!p,!p) -> !p''')
        assert module.operation.verify()
        passmanager.PassManager.parse(f'builtin.module({CONTRACT})').run(module.operation)
        body = block(module)
        a, b, c = body.arguments
        kept, fused, sub, _ = body.operations
        assert counts(body) == [1, 0, 1]
        assert tuple(kept.operands) == ((a, b) if shared == 'left' else (b, c))
        assert tuple(fused.operands) == ((b, c, kept.result) if shared == 'left' else (a, b, kept.result))
        assert tuple(sub.operands) == (fused.result, kept.result)


@pytest.mark.parametrize('case', CASES)
def test_independent_checker_rejects_false_greens(case):
    name = case + '/cpu-author'
    rows = {}
    for trial in (0, 1):
        words = _flatten(inputs(case, trial)[1].components)
        rows[f'{name}/{trial}'] = dict(words=words, live=0, sha=word_digest(words))
    assert len(check_trials([name], rows)) == 2
    first = name+'/0'
    with pytest.raises(AssertionError, match='incomplete'):
        check_trials([name], {name+'/1': rows[name+'/1']})
    with pytest.raises(AssertionError, match='digest'):
        check_trials([name], rows | {first: dict(rows[first], sha='f'*64)})
    with pytest.raises(AssertionError, match='leak'):
        check_trials([name], rows | {first: dict(rows[first], live=1)})
    # A single corrupt u64, with its digest recomputed and the last trial intact.
    rows[first]['words'][17] ^= 1
    rows[first]['sha'] = word_digest(rows[first]['words'])
    with pytest.raises(AssertionError, match='u64 mismatch'):
        check_trials([name], rows)


@pytest.mark.parametrize('bad', [math.nan, math.inf, 1e-7])
def test_noninitial_nonfinite_or_boundary_error(bad):
    with pytest.raises(AssertionError, match='slot errors'):
        slot_error([0, 0, bad, 0], [0]*4)


def test_mislabelled_reports_and_metadata():
    with pytest.raises(AssertionError, match='research_passes'):
        check_flow_report(dict(extra_passes=[CONTRACT], research_passes=[FIRST]), (CONTRACT,), (CONTRACT,))
    with pytest.raises(AssertionError, match='feature bit'):
        check_status(dict(numerical_status='Unknown', feature_bits=0, residue_format=U64), True)
    with pytest.raises(AssertionError, match='numerical status'):
        check_status(dict(numerical_status='Proven Safe', feature_bits=4, residue_format=U64), True)
