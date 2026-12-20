"""F0/F2 internal contracts. No GPU, encoder, or large-ring fixtures."""

from array import array
import gc
import os
from pathlib import Path
import subprocess
import sys
import tomllib
import weakref

import pytest

from hefra._native import compile_limits as limits, compiler_abi as abi

_NATIVE = pytest.mark.skipif(os.getenv('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
_GIB = 1 << 30


@pytest.fixture
def clean_env(monkeypatch):
    for name in ('HEFRA_JOBS', 'HEFRA_COMPILE_MEMORY_MIB', 'HEFRA_COMPILER_BACKEND'):
        monkeypatch.delenv(name, raising=False)


def test_install_safe_imports(clean_env, tmp_path):
    subprocess.run([sys.executable, '-I', '-c', '''
import sys
from hefra._native import compile_limits, compiler_abi
assert compile_limits.read_compile_limits().jobs in (1, 2)
assert compiler_abi.compiler_backend() == 'python'
assert not any(name.startswith(('hefra._build', 'hefra._mlir')) for name in sys.modules)
'''], cwd=tmp_path, check=True)


def test_cgroup_ancestors_affinity_and_memory(monkeypatch, clean_env, tmp_path):
    proc, root = tmp_path / 'proc', tmp_path / 'cgroup'
    monkeypatch.setattr(limits, '_PROC', proc)
    monkeypatch.setattr(limits, '_CGROUP', root)
    monkeypatch.setattr(os, 'sched_getaffinity', lambda _: set(range(6)), raising=False)
    (proc / 'self').mkdir(parents=True)
    (proc / 'self/cgroup').write_text('0::/parent/child\n')
    (proc / 'meminfo').write_text('MemAvailable: 33554432 kB\n')
    parent, child = root / 'parent', root / 'parent/child'
    child.mkdir(parents=True)
    (child / 'cpu.max').write_text('max 100000')
    (child / 'memory.max').write_text('max')
    assert limits.read_compile_limits() == limits.CompileLimits(2, 8 * _GIB, 2)
    monkeypatch.setenv('HEFRA_JOBS', '128')
    assert limits.read_compile_limits().jobs == 6
    (parent / 'cpu.max').write_text('350000 100000')
    (parent / 'memory.max').write_text(str(10 * _GIB))
    (parent / 'memory.current').write_text(str(4 * _GIB))
    assert limits.read_compile_limits() == limits.CompileLimits(3, 3 * _GIB, 2)
    (child / 'cpu.max').write_text('50000 100000')
    (proc / 'meminfo').write_text('MemAvailable: 2048 kB\n')
    assert limits.read_compile_limits() == limits.CompileLimits(1, 1 << 20, 1)
    (parent / 'memory.current').write_text(str(11 * _GIB))
    with pytest.raises(MemoryError):
        limits.read_compile_limits()
    monkeypatch.setenv('HEFRA_COMPILE_MEMORY_MIB', '17')
    assert limits.read_compile_limits().memory_bytes == 17 << 20


def test_resource_probe_fallbacks(monkeypatch, clean_env, tmp_path):
    monkeypatch.setattr(limits, '_PROC', tmp_path)
    monkeypatch.setattr(limits, '_CGROUP', tmp_path)
    monkeypatch.delattr(os, 'sched_getaffinity', raising=False)
    monkeypatch.setattr(os, 'cpu_count', lambda: None)
    monkeypatch.setattr(os, 'sysconf', lambda key: -1, raising=False)
    assert limits.read_compile_limits() == limits.CompileLimits(1, 2 * _GIB)
    monkeypatch.setattr(os, 'sysconf', {'SC_PAGE_SIZE': 4096, 'SC_AVPHYS_PAGES': 10}.__getitem__)
    assert limits.read_compile_limits().memory_bytes == 20480
    (tmp_path / 'self').mkdir()
    (tmp_path / 'self/cgroup').write_text('2:cpu,cpuacct:/\n3:memory:/\n')
    for controller in ('cpu', 'memory'):
        (tmp_path / controller).mkdir()
    (tmp_path / 'cpu/cpu.cfs_quota_us').write_text('200000')
    (tmp_path / 'cpu/cpu.cfs_period_us').write_text('100000')
    (tmp_path / 'memory/memory.limit_in_bytes').write_text('4000')
    (tmp_path / 'memory/memory.usage_in_bytes').write_text('1000')
    monkeypatch.setattr(os, 'cpu_count', lambda: 8)
    monkeypatch.setenv('HEFRA_JOBS', '4')
    assert limits.read_compile_limits() == limits.CompileLimits(2, 1500, 2)
    (tmp_path / 'cpu').rename(tmp_path / 'cpu,cpuacct')
    assert limits.read_compile_limits().jobs == 2
    monkeypatch.setenv('HEFRA_JOBS', '1')
    assert limits.read_compile_limits() == limits.CompileLimits(1, 1500, 1)


@pytest.mark.parametrize('name', ['HEFRA_JOBS', 'HEFRA_COMPILE_MEMORY_MIB'])
@pytest.mark.parametrize('bad', ['', '0', '-1', '1.2', '1_0', 'x', ' 2', '2\n', '９'])
def test_bad_environment(monkeypatch, clean_env, name, bad):
    monkeypatch.setenv(name, bad)
    with pytest.raises(ValueError, match=name):
        limits.read_compile_limits()


def test_limits_ranges_and_worker_admission(monkeypatch, clean_env):
    monkeypatch.setenv('HEFRA_COMPILE_MEMORY_MIB', str(1 << 44))
    with pytest.raises(ValueError, match='HEFRA_COMPILE_MEMORY_MIB'):
        limits.read_compile_limits()
    for args in ((0, 1), (True, 1), (1 << 32, 1), (1, -1), (1, 1 << 64), (1, 1, 0), (1, 1, 1 << 32)):
        with pytest.raises(ValueError):
            limits.CompileLimits(*args)
    budget = limits.CompileLimits(4, 100, 2)
    monkeypatch.setattr(limits, 'read_compile_limits', lambda: budget)
    assert limits.worker_budget(0, 1) == 0
    assert limits.worker_budget(2, 1) == 2
    assert limits.worker_budget(10, 1) == 4
    assert limits.worker_budget(8, 25, 15, 10) == 3
    assert limits.worker_budget(8, 25, 15, 11) == 2
    assert budget.worker_budget(8, 101) == budget.worker_budget(1, 1, 100, 10) == 0
    for args in ((-1, 2), (1, 0), (1, 1.5), (1, True), (1, 1, -1), (1, 1, 0, -1)):
        with pytest.raises(ValueError):
            budget.worker_budget(*args)


def test_backend_and_error_families(monkeypatch, clean_env):
    assert abi.compiler_backend() == 'python'
    for value in ('python', 'shadow', 'native'):
        monkeypatch.setenv('HEFRA_COMPILER_BACKEND', value)
        assert abi.compiler_backend() == value
    for bad in ('', 'auto', 'NATIVE', 'native '):
        monkeypatch.setenv('HEFRA_COMPILER_BACKEND', bad)
        with pytest.raises(ValueError, match='HEFRA_COMPILER_BACKEND'):
            abi.compiler_backend()
    for status in list(abi.CompilerStatus)[1:]:
        with pytest.raises(abi.CompilerNativeError) as error:
            abi._raise_native_error(status.value, 'first cause')
        assert error.value.status is status and error.value.diagnostic == 'first cause'
        assert isinstance(error.value, abi.CompilerUnsupportedError) == (status is abi.CompilerStatus.UNSUPPORTED)


@_NATIVE
def test_batch_stubs_and_lifetimes(tmp_path):
    from hefra import mlir

    reg = mlir._registration
    expected_caps = (abi.CompilerCapability.STAGE1_ANALYZE
                     | abi.CompilerCapability.STAGE1_GATE1B
                     | abi.CompilerCapability.OFFLINE_ENCODE
                     | abi.CompilerCapability.PHYSICAL_PLAN
                     | abi.CompilerCapability.MULTITHREAD)
    assert abi.compiler_capabilities() == reg._compiler_capabilities_v1() == expected_caps
    budget = limits.CompileLimits(1, 1 << 20)

    def run():
        with mlir.create_context() as context, (tmp_path / 'output').open('wb') as out:
            m = mlir.ir.Module.parse('module {}')
            ref = weakref.ref(context)
            for phase in ('plan', 'expand', 'analyze'):
                with pytest.raises(abi.CompilerUnsupportedError, match='Stage 1') as error:
                    reg._s1_run_v1(phase, m, b'{}', [b'\x00', memoryview(b'abc')], budget)
                assert error.value.status is abi.CompilerStatus.UNSUPPORTED
            for phase in ('derive', 'replay'):
                with pytest.raises(abi.CompilerNativeError) as error:
                    reg._s1_run_v1(phase, m, b'{}', [b'\x00', memoryview(b'abc')], budget)
                assert error.value.status is abi.CompilerStatus.INVALID_ARGUMENT
            with pytest.raises(ValueError, match='phase'):
                reg._s1_run_v1('unknown', m, b'', (), budget)
            with pytest.raises(abi.CompilerNativeError) as error:
                reg._physical_begin_v1(m, b'', (), budget)
            assert error.value.status is abi.CompilerStatus.INVALID_ARGUMENT
            for func, args in ((reg._physical_bind_v1, (b'',)), (reg._physical_finish_v1, (b'', b'')),
                               (reg._physical_release_v1, ())):
                with pytest.raises(TypeError):
                    func(1, *args)  # A raw address is never a plan.
            with pytest.raises(TypeError):
                reg._PhysicalPlanV1()
            for _ in range(128):
                data = bytearray(b'raw')
                with pytest.raises(abi.CompilerUnsupportedError, match='Offline'):
                    reg._offline_run_v1(data, [data], [(out.fileno(), 0, 3)], budget)
                data.extend(b'!')  # no outstanding Py_buffer exports
            assert out.tell() == 0
            assert m.operation.verify() and not list(m.body.operations)
            return ref

    ref = run()
    gc.collect()
    assert ref() is None


@_NATIVE
def test_batch_rejects_bad_buffers_and_limits():
    from hefra import mlir

    run = mlir._registration._offline_run_v1
    budget = limits.CompileLimits(2, 4096)
    with pytest.raises(TypeError, match='CompileLimits'):
        run(b'', [], [], {})
    for bad in ('str', 1, memoryview(b'abc')[::2], array('I', [0]), (3, 0), (-1, 0, 0), (2, 0, 1 << 64)):
        with pytest.raises((TypeError, ValueError, BufferError)):
            run(b'', [bad], [], budget)
    with pytest.raises(abi.CompilerNativeError, match='buffer 0') as error:
        run(b'', [], [(1, (1 << 63) - 1, 1)], budget)
    assert error.value.status is abi.CompilerStatus.INVALID_ARGUMENT


@_NATIVE
def test_batch_snapshot_budget():
    from hefra import mlir

    run = mlir._registration._offline_run_v1
    budget = limits.CompileLimits(1, 8)
    with pytest.raises(abi.CompilerUnsupportedError):
        run(b'control', b'immutable input', (), budget)  # borrowed, not copied
    data = bytearray(5)
    with pytest.raises(abi.CompilerNativeError, match='snapshots') as error:
        run(bytearray(4), memoryview(data).toreadonly(), (), budget)
    assert error.value.status is abi.CompilerStatus.MEMORY_LIMIT
    with pytest.raises(abi.CompilerNativeError, match='no working memory'):
        run(bytearray(3), data, (), budget)
    data.extend(b'!')


@_NATIVE
def test_c_abi_v1(tmp_path):
    """Compile as C and use the actual exported symbols, not a Python mirror."""
    from hefra import mlir

    root = Path(__file__).resolve().parents[1]
    version = tomllib.loads((root / 'deps.lock').read_text())['llvm']['version']
    mlir_headers = root / '.deps' / f'llvm-project-{version}' / 'mlir/include'
    libs = Path(mlir._registration.__file__).parent
    exe = tmp_path / 'batch-c'
    subprocess.run(['cc', '-std=c11', '-I', root / 'include', '-I', root / 'src/Bindings', '-I', mlir_headers,
                    '-x', 'c', '-', '-L', libs, f'-Wl,-rpath,{libs}', '-lHefraPythonCAPI', '-o', exe],
                   check=True, text=True, input=r'''
#include "CompilerCAPI.h"
#include <assert.h>
#include <string.h>

static void check(HefraCompilerResultHandle *result, HefraCompilerStatus status, const char *message) {
  HefraCompilerResultViewV1 v = {2, sizeof(v)};
  assert(hefraCompilerResultViewV1(result, &v) == HEFRA_COMPILER_INVALID_ARGUMENT);
  v.abi_version = 1;
  --v.struct_size;
  assert(hefraCompilerResultViewV1(result, &v) == HEFRA_COMPILER_INVALID_ARGUMENT);
  ++v.struct_size;
  assert(hefraCompilerResultViewV1(result, &v) == HEFRA_COMPILER_OK);
  assert(v.status == status && v.diagnostic.length >= strlen(message));
  assert(!memcmp(v.diagnostic.data, message, strlen(message)));
  assert(!v.report.length && !v.requests.length && !v.module_bytecode.length);
  hefraCompilerReleaseV1(result);
}

static void invalid(HefraCompilerRequestV1 r) {
  HefraCompilerResultHandle *result = NULL;
  assert(hefraCompilerRunV1(&r, &result) == HEFRA_COMPILER_INVALID_ARGUMENT);
  check(result, HEFRA_COMPILER_INVALID_ARGUMENT, "");
}

int main(void) {
  assert(HEFRA_COMPILER_ABI_VERSION == 1 &&
         hefraCompilerCapabilitiesV1() ==
             (HEFRA_COMPILER_CAP_STAGE1_ANALYZE | HEFRA_COMPILER_CAP_STAGE1_GATE1B |
              HEFRA_COMPILER_CAP_OFFLINE_ENCODE | HEFRA_COMPILER_CAP_PHYSICAL_PLAN |
              HEFRA_COMPILER_CAP_MULTITHREAD));
  HefraCompilerResultHandle *out = NULL;
  HefraCompilerRequestV1 r = {1, sizeof(r), HEFRA_COMPILER_OFFLINE_ENCODE};
  r.limits = (HefraCompilerLimitsV1){1, sizeof(r.limits), 1, 1, 4096};
  assert(hefraCompilerRunV1(&r, NULL) == HEFRA_COMPILER_INVALID_ARGUMENT);
  assert(hefraCompilerRunV1(&r, &out) == HEFRA_COMPILER_UNSUPPORTED);
  check(out, HEFRA_COMPILER_UNSUPPORTED, "Offline");
  #define BAD(field, value) do { HefraCompilerRequestV1 bad = r; bad.field = (value); invalid(bad); } while (0)
  BAD(abi_version, 0); BAD(struct_size, sizeof(r)-1); BAD(flags, 1); BAD(phase, 99);
  BAD(limits.abi_version, 2); BAD(limits.struct_size, 0); BAD(limits.jobs, 0);
  BAD(limits.memory_bytes, 0); BAD(limits.io_depth, 0); BAD(control.length, 1);
  BAD(buffer_count, 1); BAD(output_count, 1); BAD(phase, HEFRA_COMPILER_STAGE1_PLAN);
  HefraCompilerBufferV1 b = {1, sizeof(b), HEFRA_COMPILER_BYTES, -1};
  r.buffers = &b; r.buffer_count = 1;
  BAD(buffer_count, HEFRA_COMPILER_MAX_BUFFERS + 1);
  b.abi_version = 2; invalid(r); b.abi_version = 1;
  b.struct_size = 0; invalid(r); b.struct_size = sizeof(b);
  b.size = 1; invalid(r); b.size = 0;
  MlirContext ctx = mlirContextCreateWithThreading(false);
  r.module = mlirModuleCreateEmpty(mlirLocationUnknownGet(ctx));
  invalid(r); // offline does not accept IR
  r.phase = HEFRA_COMPILER_SUBPROGRAM;
  assert(hefraCompilerRunV1(&r, &out) == HEFRA_COMPILER_UNSUPPORTED);
  check(out, HEFRA_COMPILER_UNSUPPORTED, "Subprogram");
  r.phase = HEFRA_COMPILER_PHYSICAL_BEGIN;
  invalid(r); // wrong entry point
  HefraPhysicalPlanHandle *plan = NULL;
  assert(hefraPhysicalBeginV1(&r, &plan, &out) == HEFRA_COMPILER_INVALID_ARGUMENT && !plan);
  check(out, HEFRA_COMPILER_INVALID_ARGUMENT, "");
  MlirStringRef empty = {0};
  assert(hefraPhysicalBindV1(plan, empty, &out) == HEFRA_COMPILER_INVALID_ARGUMENT);
  check(out, HEFRA_COMPILER_INVALID_ARGUMENT, "missing");
  assert(hefraPhysicalFinishV1(plan, empty, empty, &out) == HEFRA_COMPILER_INVALID_ARGUMENT);
  check(out, HEFRA_COMPILER_INVALID_ARGUMENT, "missing");
  hefraPhysicalReleaseV1(plan);
  hefraCompilerReleaseV1(NULL);
  mlirModuleDestroy(r.module);
  mlirContextDestroy(ctx);
  return 0;
}
''')
    subprocess.run([exe], check=True)


@_NATIVE
def test_stage2_passes_are_opt_in_and_preserve_pointwise():
    from hefra import mlir

    source = '''!p = !rns.poly<ctx=@ctx, basis=#rns.basis<ids=[97,17]>, domain=ntt>
    module { func.func @f(%x: !p) -> !p {
      %a = rns.poly_mul %x, %x : (!p,!p) -> !p
      %b = rns.poly_add %a, %x : (!p,!p) -> !p
      return %b : !p
    } }'''
    with mlir.create_context():
        module = mlir.ir.Module.parse(source)
        original = str(module)

        def run(pipeline):
            pm = mlir.passmanager.PassManager.parse(f'builtin.module({pipeline})')
            pm.run(module.operation)
            assert module.operation.verify()

        run('func.func(hefra-rns-cancel-inverse,hefra-rns-contract-madd),'
            'hefra-flow-outline-ntt-crt,hefra-flow-outline-mac')
        for cancel, madd, down, rescale, width in [('on', 'static', 'plain', 'last', 4),
                                                  ('off', 'off', 'off', 'off', 0),
                                                  ('auto', 'auto', 'add', 'auto', 8)]:
            run(f'func.func(hefra-rns-cancel-inverse{{mode={cancel}}},hefra-rns-contract-madd{{mode={madd}}}),'
                f'hefra-flow-outline-ntt-crt{{mod-down={down} rescale={rescale}}},hefra-flow-outline-mac{{width={width}}}')
            assert str(module) == original
        for bad in ('func.func(hefra-rns-cancel-inverse{mode=static})', 'func.func(hefra-rns-contract-madd{mode=on})',
                    'hefra-flow-outline-ntt-crt{mod-down=bad}', 'hefra-flow-outline-ntt-crt{rescale=bad}',
                    'hefra-flow-outline-mac{width=5}'):
            with pytest.raises(mlir.ir.MLIRError, match='invalid'):
                run(bad)
            assert str(module) == original
        run('hefra-flow-fuse-pointwise')
        assert str(module).count('flow.dispatch') == 1
