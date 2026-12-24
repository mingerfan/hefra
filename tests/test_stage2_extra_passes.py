"""Author passes on the Stage 2 flow program: research opt-in, artifact status and runtime authorization.

``swap`` below keeps the interface but changes the result (x + y becomes x + x),
so the signature check alone cannot catch it. It is a Python stand-in for a
registered C++ pass: only the pipeline lookup is replaced.
"""
from hashlib import sha256
import os
import shutil

import pytest

from hefra.stage2._pass_policy import research_passes
from test_m0_golden import BUILTINS, U64, _catalog

NATIVE = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
NVCC = pytest.mark.skipif(not shutil.which(os.environ.get('HEFRA_NVCC', 'nvcc')), reason='requires offline nvcc')
CUSTOM = 'arthas-swap'
RESEARCH = 1 << 2


@pytest.mark.parametrize('text', ['cse', 'canonicalize', 'builtin.module(cse)', 'builtin.module(cse,canonicalize)',
                                  ' cse , canonicalize ', 'builtin.module( canonicalize )'])
def test_only_plain_upstream_cleanups_are_trusted(text):
    assert research_passes([text]) == ()


@pytest.mark.parametrize('text', ['arthas-swap', 'cse,arthas-swap', 'builtin.module(cse,arthas-swap)', 'cse-arthas',
                                  'func.func(cse)', 'builtin.module(func.func(cse))', 'canonicalize{max-iterations=1}',
                                  'builtin.module(cse', 'cse)', 'cse,', '', 'inline', 'any(cse)', 'CSE'])
def test_everything_else_is_research(text):
    assert research_passes(['cse', text]) == (text,)


@pytest.fixture
def swap(monkeypatch):
    """Register ``arthas-swap``; the returned list records each run."""
    from hefra.stage2 import native
    real, ran = native.passmanager.PassManager, []

    class Swap:
        def run(self, module):
            host, = (v.operation for v in module.regions[0].blocks[0].operations if v.operation.name == 'func.func')
            x, y = (v.operation for v in host.regions[0].blocks[0].operations if v.operation.name == 'rns.ct_unpack')
            y.operands[0] = x.operands[0]
            ran.append(CUSTOM)

    class PassManager:
        @staticmethod
        def parse(text, *args, **kw):
            return Swap() if CUSTOM in text else real.parse(text, *args, **kw)
    monkeypatch.setattr(native, 'passmanager', type('passmanager', (), {'PassManager': PassManager}))
    return ran


@pytest.fixture(scope='module')
def model(tmp_path_factory):
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import CryptoContext, compile_stage1
    path = tmp_path_factory.mktemp('add') / 'model.s1'
    ctx = CryptoContext(*_catalog(U64), 'single', 'test-only-ternary')

    @fhe_func(logN=3, input_bounds={'x': .25, 'y': .25})
    def graph(x: fhe.Ciphertext, y: fhe.Ciphertext):
        return x + y

    artifact = compile_stage1(graph, path, context=ctx)
    assert artifact.manifest['numerical_status'] != 'Unknown'
    primes = ctx.basis_at_level[-1]
    x, y = ([(k * (i + 3)) % q for _ in range(2) for q in primes for i in range(ctx.N)] for k in (5, 11))
    return path, x, y, [q for _ in range(2) for q in primes for _ in range(ctx.N)]


def _compile(path, out, backend, **options):
    from hefra.stage2 import compile_stage2_cpu, compile_stage2_cuda
    from test_stage2_cuda import TARGET
    if backend == 'cpu':
        return compile_stage2_cpu(path, out, **options)
    return compile_stage2_cuda(path, out, hw_query=TARGET[80], **options)


def _status(bundle):
    from hefra.stage2 import inspect_bundle
    plan, = inspect_bundle(bundle)['plans'].values()
    return plan['metadata']['numerical_status'], int(plan['metadata']['feature_bits'])


BACKENDS = pytest.mark.parametrize('backend', ['cpu', pytest.param('cuda', marks=NVCC)])


@NATIVE
@BACKENDS
def test_custom_pass_needs_opt_in_and_marks_the_plan(model, swap, tmp_path, backend):
    path, *_ = model
    with pytest.raises(ValueError, match='arthas-swap.*research opt-in'):
        _compile(path, tmp_path / 'denied.hefra', backend, extra_passes=(CUSTOM,))
    assert not swap and not (tmp_path / 'denied.hefra').exists()
    report = {}
    bundle = _compile(path, tmp_path / 'research.hefra', backend, extra_passes=('cse', CUSTOM), allow_research=True,
                      report=report)
    assert swap == [CUSTOM] and _status(bundle) == ('Unknown', RESEARCH)
    assert report['extra_passes'] == ['cse', CUSTOM] and report['research_passes'] == [CUSTOM]


@NATIVE
@BACKENDS
def test_default_and_trusted_passes_are_unchanged(model, tmp_path, backend):
    path, *_ = model
    base = _compile(path, tmp_path / 'base.hefra', backend)
    allowed = _compile(path, tmp_path / 'allowed.hefra', backend, allow_research=True)  # permission alone marks nothing
    report = {}
    trusted = _compile(path, tmp_path / 'cse.hefra', backend, extra_passes=('cse', 'builtin.module(canonicalize)'),
                       report=report)
    assert _status(base) == _status(trusted) == ('Proven Safe', 0)
    assert base.read_bytes() == allowed.read_bytes() == trusted.read_bytes()
    assert report['extra_passes'] and 'research_passes' not in report


@NATIVE
def test_runtime_refuses_the_changed_program_without_opt_in(model, swap, tmp_path):
    from hefra.stage2 import run_cpu_bundle
    path, x, y, primes = model

    def run(bundle, **kw):
        out, _, stats = run_cpu_bundle(bundle, x, y, bundle_sha256=sha256(bundle.read_bytes()).digest(),
                                       residue_format=U64, allowlist=BUILTINS, **kw)
        assert not stats.live_allocations
        return list(out)

    total = [(a + b) % q for a, b, q in zip(x, y, primes, strict=True)]
    double = [(a + a) % q for a, q in zip(x, primes, strict=True)]
    assert total != double
    assert run(_compile(path, tmp_path / 'base.hefra', 'cpu')) == total
    changed = _compile(path, tmp_path / 'changed.hefra', 'cpu', extra_passes=(CUSTOM,), allow_research=True)
    with pytest.raises(RuntimeError):
        run(changed)
    assert run(changed, allow_research=True) == double  # same interface, different arithmetic


@NATIVE
def test_custom_pass_is_refused_with_external_kernels(swap, tmp_path):
    from hefra.stage2 import compile_stage2_cpu
    from test_stage2_external_cpu import _stage1
    _stage1(tmp_path / 'model.s1', False)

    def select(call, target):
        pytest.fail('must refuse before binding kernels')
    with pytest.raises(ValueError, match='cannot be combined with external kernels'):
        compile_stage2_cpu(tmp_path / 'model.s1', tmp_path / 'x.hefra', allow_research=True, extra_passes=(CUSTOM,),
                           kernel_bindings={})
    assert not swap and not (tmp_path / 'x.hefra').exists()
