"""D1 integration: real pre-fusion authorship, disabled-path parity and refusal boundaries.

Use the authorized demo driver with --baseline pointing at the D0 acceptance
output and a separate --pins approval for the three new CPU programs. No
PassManager substitution, manual rerun of built-in passes or package edits.
"""
import argparse
import ast
from pathlib import Path
import subprocess
import sys

import pytest

from _rns_demo_oracle import (
    CASES, FIRST, ISOLATE, block, check_flow_report, counts, demo_fixture as demo_fixture,
    early_flow, files, ops, read_ir, snapshot, trace, wire,
)


ROOT = Path(__file__).resolve().parents[1]
BACKENDS = ('cpu', 'sm80')


def test_new_keyword_is_present_even_without_the_demo_profile():
    # Fail on a D0-only checkout even when collection cannot import native MLIR.
    tree = ast.parse((ROOT/'python-core/stage2/native.py').read_text())
    entry, = (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'compile_stage2')
    defaults = {arg.arg: value for arg, value in zip(entry.args.kwonlyargs, entry.args.kw_defaults, strict=True)}
    assert 'rns_passes' in defaults, 'missing compile_stage2(..., *, rns_passes=())'
    assert ast.literal_eval(defaults['rns_passes']) == ()


@pytest.mark.parametrize('backend', BACKENDS)
def test_disabled_matches_original_bytes(experiment, backend):
    baseline = experiment.options.baseline
    assert baseline is not None, 'NOT_RUN: --baseline must be a D0 run made before the core change'
    original = baseline/'default'/backend
    assert files(baseline/'late/model.s1') == files(experiment.artifacts['late'].root)
    params = files(original/'params')
    assert any(name.endswith('.bin') for name in params)
    for tag, options in [('omitted', {}), ('list', dict(rns_passes=[])), ('tuple', dict(rns_passes=())),
                         ('permission', dict(allow_research=True))]:
        directory, report = experiment.compile('late', backend, f'disabled/{backend}-{tag}',
                                                research=False, **options)
        check_flow_report(report)
        assert 'rns_passes' not in report and not list((directory/'ir').glob('rns.*'))
        assert {p.name for p in (directory/'ir').iterdir()} == {p.name for p in (original/'ir').iterdir()}
        assert (directory/'model.hefra').read_bytes() == (original/'model.hefra').read_bytes()
        assert files(directory/'params') == params
        for file in params:
            assert (directory/'params'/file).read_bytes() == (original/'params'/file).read_bytes()
        with experiment.artifacts['late'].module.context:
            assert trace(read_ir(directory, 'logical.flow.mlir')) == 'LL'


def _boundary(module):
    """Check the demo's unchanged typed resources in the *observed* hook dumps.

    Compare attributes and types interned in the same context. In particular,
    two equal-typed encodes swapping raw sources must not pass as a multiset.
    """
    host, = module.body.operations
    body = block(module)

    def descriptor(op):
        return (op.name, dict(op.attributes.items()), tuple(x.type for x in op.operands),
                tuple(x.type for x in op.results))

    refs = [descriptor(v.operation) for v in body.operations if v.operation.name in ('rns.raw_ref', 'rns.pt_ref')]
    encodes = [(descriptor(op), descriptor(op.operands[0].owner.operation)) for op in ops(body, 'rns.encode_ckks')]
    assert len(refs) == len(encodes) == 2 and all(src[0] == 'rns.raw_ref' for _, src in encodes)
    return descriptor(module.operation), descriptor(host.operation), refs, encodes


def test_boundary_observer_catches_equal_type_rebinding(experiment):
    # Negative control for the observer only, never used as an input to compilation.
    from hefra.mlir import ir
    source = experiment.artifacts['early'].module
    with source.context:
        copy = ir.Module.parse(str(source))
        before = _boundary(copy)
        x, y = ops(block(copy), 'rns.encode_ckks')
        a, b = x.operands[0], y.operands[0]
        assert a != b and a.type == b.type and x.result.type == y.result.type
        x.operands[0], y.operands[0] = b, a
        # Restore dominance if the second constant originally followed x.
        if not b.owner.operation.is_before_in_block(x):
            b.owner.operation.move_before(x)
        after = _boundary(copy)
        assert before[-1] != after[-1]


def _stage(module, case):
    body = block(module)
    assert len(module.body.operations) == 1 and not ops(body, 'flow.dispatch')
    assert len(ops(body, 'rns.rescale_last')) == (4 if case == 'early' else 2)
    # In the uncleaned handoff the intermediate ct_packs keep products live.
    assert all(len(list(op.result.uses)) == 1 for op in ops(body, 'rns.poly_mul'))
    if case == 'early':
        assert counts(body) == [4, 2, 0]
        for add in ops(body, 'rns.poly_add'):
            assert all(x.owner.operation.name == 'rns.ntt' for x in add.operands)
        return dict(host_adds=2, dispatches=0)
    return trace(module)


def _published(experiment, case, backend, name, pipelines, *, extra=(), isolate=False, flow_only=False):
    """Inspect both real hook dumps *during supply*, then the actual logical Flow."""
    artifact = experiment.artifacts[case]
    dest = experiment.out/name
    supply = []

    def provide(request):
        assert request['version'] == 1 and request['stage1_sha256'] == artifact.root_digest
        assert request['context_id'] == artifact.context.context_id
        assert request['backend'] == ('cpu' if backend == 'cpu' else 'cuda')
        assert request['word_bytes'] == 8 and len(request['devices']) == 1
        assert not request['evks'] and not request['external_calls'] and not supply
        assert not (dest/'ir/logical.flow.mlir').exists()
        assert not (dest/'model.hefra').exists() and not (dest/'params/manifest.json').exists()
        with artifact.module.context:
            start = read_ir(dest, 'rns.before.mlir')
            end = read_ir(dest, 'rns.after.mlir')
            assert _boundary(start) == _boundary(end)
            before, after = _stage(start, case), _stage(end, case)
        if case == 'early':
            assert before == after == dict(host_adds=2, dispatches=0)
        else:
            assert before == '--' and after == ('R-' if FIRST in pipelines else '--')
        experiment.log('supply', name=name, request=request, before=before, after=after)
        supply.append(request)
        return {}

    options = {}
    if isolate:
        # Keep the normal MADD setting except for a dedicated Flow single-run control.
        policy = dict(ISOLATE, madd='off') if flow_only else ISOLATE
        options = dict(encode_route='coeff', stage2_fusions=policy)
    directory, report = experiment.compile(
        case, backend, name, research=True, isolated=isolate, rns_passes=pipelines,
        allow_research=True, evk_content_ids=provide, extra_passes=extra, **options)
    assert len(supply) == 1 and report['rns_passes'] == list(pipelines)
    check_flow_report(report, extra, tuple(p for p in extra if p == FIRST))
    with artifact.module.context:
        flow = read_ir(directory, 'logical.flow.mlir')
        if case == 'early':
            result = early_flow(flow, isolated=isolate or backend == 'cpu')
            wanted = [4, 2, 0]
        else:
            result = dict(sides=trace(flow), counts=counts(block(flow)))
            sides = 'R-' if flow_only else ('RL' if FIRST in pipelines else 'LL')
            wanted = [3, 1, 1] if flow_only else [2, 0, 2]
            assert result == dict(sides=sides, counts=wanted), (name, result)
    if backend == 'sm80' and isolate:
        result.update(wire(directory/'model.hefra', wanted, 29 if case == 'early' else 20 if flow_only else 19))
    experiment.log('published', name=name, pipelines=report['rns_passes'], extra=list(extra), **result)


def test_real_default_fusion_and_execution(experiment):
    # No fusion settings, explicit fallback, Flow intervention or prebuilt inputs.
    for case in CASES:
        for backend in BACKENDS:
            _published(experiment, case, backend, f'{case}/{backend}-first', (FIRST,))
    experiment.replay({f'{case}/cpu-first': True for case in CASES})


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('case', CASES)
def test_rns_then_builtin_then_flow(experiment, backend, case):
    # FIRST twice at RNS would leave RR, FIRST after the built-in alone LL.
    # In early both host adds are still present at supply, neither at Flow.
    _published(experiment, case, backend, f'{case}/{backend}-both', [FIRST, 'builtin.module(cse)'],
               extra=(FIRST,), isolate=True)


@pytest.mark.parametrize('backend', BACKENDS)
def test_cse_itself_is_research_and_flow_first_runs_once(experiment, backend):
    _published(experiment, 'late', backend, f'late/{backend}-cse', ('cse',), isolate=True)
    _published(experiment, 'late', backend, f'late/{backend}-trusted-flow', (FIRST,), extra=('cse',), isolate=True)
    # Two sites survive to Flow in this control. No invocation gives --;
    # exactly one gives R-; a duplicate invocation would give RR.
    _published(experiment, 'late', backend, f'late/{backend}-flow', ('cse',), extra=(FIRST,),
               isolate=True, flow_only=True)


def _reject(experiment, dest, source, passes, *, errors, match, cuda=False, **options):
    from hefra.stage2 import compile_stage2_cpu, compile_stage2_cuda
    run = compile_stage2_cuda if cuda else compile_stage2_cpu
    before = snapshot(source)
    supplied = []

    def supply(request):
        supplied.append(request)
        return {}

    with pytest.raises(errors, match=match) as exc:
        run(source, dest/'rejected.hefra', rns_passes=passes, param_store_dir=dest/'params',
            ir_dump_dir=dest/'ir', evk_content_ids=supply, **options)
    assert 'unexpected keyword' not in str(exc.value)
    assert not supplied and not (dest/'rejected.hefra').exists() and not (dest/'params/manifest.json').exists()
    assert before == snapshot(source) and source.module.operation.verify()
    experiment.log('rejected', test=dest.name, error=type(exc.value).__name__, diagnostic=str(exc.value))


@pytest.mark.parametrize('invalid', [None, False, FIRST, (FIRST, 2), ('',), (' \t',), [None],
                                     lambda: None, [lambda: None], {FIRST}, {FIRST: True}])
def test_bad_requests(experiment, tmp_path, invalid):
    _reject(experiment, tmp_path, experiment.artifacts['late'], invalid, allow_research=True,
            errors=(TypeError, ValueError), match=r'(?i)rns|pipeline|pass')


@pytest.mark.parametrize('case,passes', [('late', ('cse',)), ('late', (FIRST,)), ('early', [FIRST])])
@pytest.mark.parametrize('permission', [{}, dict(allow_research=False), dict(allow_research=1)])
def test_requires_explicit_boolean_true(experiment, tmp_path, case, passes, permission):
    _reject(experiment, tmp_path, experiment.artifacts[case], passes, errors=(ValueError, TypeError),
            match=r'(?i)research', **permission)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('case,pipelines,reason', [
    ('late', (FIRST, 'missing-rns-pipeline'), r'missing-rns-pipeline|does not refer to a registered pass'),
    # This real native pass outlines both early adds, creating executable
    # definitions, casts and Flow dispatches outside the supported subset.
    ('early', ('hefra-flow-fuse-pointwise',), r'(?i)rns|flow|module|function|host|whitelist|executable'),
    # Native adapter reporting writes hefra.c3_counts to the module or host.
    # These are refusal probes only: even without arithmetic matches, reject
    # the first pipeline's attribute change *before* the failing second one.
    ('late', ('hefra-flow-outline-mac{width=4 report=true}', 'convert-fhe-to-rns'),
     r'(?is)^(?!.*fhe\.crypto_context).*(rns|module|attribute|c3_counts)'),
    ('late', ('func.func(hefra-rns-cancel-inverse{mode=auto report=true})', 'convert-fhe-to-rns'),
     r'(?is)^(?!.*fhe\.crypto_context).*(rns|host|function|attribute|c3_counts)'),
], ids=['unknown', 'outline', 'module-attribute', 'host-attribute'])
def test_real_pipeline_refusals(experiment, tmp_path, backend, case, pipelines, reason):
    from hefra.mlir import ir
    from test_stage2_cuda import TARGET
    cuda = backend == 'sm80'
    _reject(experiment, tmp_path, experiment.artifacts[case], pipelines, allow_research=True,
            cuda=cuda, hw_query=TARGET[80] if cuda else None,
            errors=(ValueError, RuntimeError, ir.MLIRError), match=reason)


@pytest.mark.parametrize('kind', ['planned', 'evk', 'boot', 'region', 'imports', 'binding',
                                  'mesh', 'batch', 'override'])
def test_unsupported_before_authors_and_supply(experiment, tmp_path, kind):
    from hefra.stage1 import compile_stage1, verify_stage1_artifact
    from hefra.stage2.native import KernelOverride
    from test_stage2_cuda import TARGET
    source = experiment.artifacts['late']
    path = tmp_path/'other.s1'
    options = {}
    cuda = kind in ('mesh', 'batch', 'override')
    if kind == 'planned':
        from hefra.dsl import fhe, fhe_func

        @fhe_func(logN=3, input_bounds={'x': .5})
        def graph(x: fhe.Ciphertext):
            return x + x

        source = compile_stage1(graph, path, context=source.context, preserve_fhe=True)
        assert source.manifest['version'] == 2 and not source.manifest['evks']
    elif kind == 'evk':
        from test_stage1_planned import _graph
        source = compile_stage1(_graph(), path, context=source.context)
        assert source.manifest['evks'] and ops(block(source.module), 'rns.key_switch_inner')
    elif kind == 'boot':
        from test_bootstrap_native import _compile, toy_context
        source = _compile(path, toy_context(8, remaining=2))
        assert source.manifest['bootstrap']
    elif kind == 'region':
        from test_region_c2s_lowering import _compile
        with pytest.warns(UserWarning, match='Unknown'):
            source = _compile(path)
        assert source.manifest['regions']['definitions']
    elif kind in ('imports', 'binding'):
        def forbidden(*args):
            pytest.fail('selector invoked before rejecting unsupported combination')

        if kind == 'imports':
            from test_stage2_external_cpu import _stage1
            a, b, _ = _stage1(path, False)
            source = verify_stage1_artifact(path, allow_research=True)
            assert source.manifest['imports']
            options['kernel_bindings'] = {(c.semantic_id, c.sha256): forbidden for c in (a, b)}
        else:
            options['kernel_bindings'] = {('test.unused@1', 'b'*64): forbidden}
    elif kind in ('mesh', 'batch'):
        from hefra.stage2._native_hw import select_target
        from test_stage2_arthas_hooks import BATCH, _query
        placement = f'[placements.x]\n{BATCH}rank_map = [[0], [1]]\n' if kind == 'batch' else ''
        query = _query(tmp_path, 2, placement)
        target = select_target(query, source.context, 8, backend='cuda', values={'x': {'role': 'input'}})
        assert len(target.replicas if kind == 'batch' else target.devices) == 2
        options['hw_query'] = query
    else:
        options['hw_query'] = TARGET[80]
        # A well-shaped request; rejection must precede kernel image lookup.
        options['kernel_overrides'] = {'hefra_poly_mul_u64': KernelOverride(tmp_path/'never.cubin', 'unused',
                                                                          tmp_path/'never.json')}
    # A registered pass guaranteed to fail on ordinary RNS. Its own diagnostic
    # would prove it was allowed to run, rather than the combination rejected.
    _reject(experiment, tmp_path, source, ('convert-fhe-to-rns',), cuda=cuda, allow_research=True,
            errors=ValueError, match=r'(?is)^(?!.*fhe\.crypto_context).*(rns|hook)', **options)
    assert not (tmp_path/'ir/rns.after.mlir').exists()


def test_native_execution_failure_exits_nonzero(experiment, tmp_path):
    source = experiment.artifacts['late']
    before = snapshot(source)
    # Use the same source profile, serially. An import/build/argument failure
    # is not a pass failure: require the native conversion diagnostic itself.
    command = [sys.executable, '-B', '-m', 'hefra', '--extra-ext', 'benchmarks/rns_fusion_demo',
               str(Path(__file__).resolve()), '--allow-research', str(source.root), str(tmp_path)]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    experiment.log('native_failure', exit=result.returncode, stderr=result.stderr)
    assert result.returncode > 0 and 'conversion requires module fhe.crypto_context' in result.stderr
    assert not (tmp_path/'called').exists() and not (tmp_path/'rejected.hefra').exists()
    assert not (tmp_path/'params/manifest.json').exists() and before == snapshot(source)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--allow-research', action='store_true', required=True)
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    from hefra.stage2 import compile_stage2_cpu

    def provide(request):
        (args.dest/'called').touch()
        return {}

    compile_stage2_cpu(args.source, args.dest/'rejected.hefra', param_store_dir=args.dest/'params',
                       rns_passes=('convert-fhe-to-rns',), allow_research=args.allow_research,
                       evk_content_ids=provide)
