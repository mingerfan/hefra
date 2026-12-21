"""Physical C2 differential tests. CUDA compilation is offline (real sm_80 CUBIN)."""
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
from random import Random
import shutil
from struct import pack
from time import perf_counter

import pytest

pytestmark = pytest.mark.skipif(os.getenv('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def test_arena_closed_first_fit(monkeypatch):
    from hefra import mlir
    from hefra._native.compiler_abi import CompilerCapability
    from hefra.stage2 import _cpp_physical as cpp, _native_schedule as schedule
    assert mlir._registration._compiler_capabilities_v1() & CompilerCapability.PHYSICAL_PLAN
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    assert cpp.backend() == 'native'

    def check(rows):
        sizes, starts, ends = {}, {}, {}
        for i, (start, end, size) in enumerate(rows):
            key = f'v{len(rows)-i}'  # insertion order, NOT lexical order
            sizes[key], starts[key], ends[key] = size, start, end
        expected = schedule._python_pack(sizes, starts, ends)
        actual = cpp.pack(sizes, starts, ends)
        assert actual == expected and list(actual[0]) == list(expected[0])
        assert schedule.pack(sizes, starts, ends) == actual

    check([])
    check([(-1, 0, 4), (0, 0, 4), (0, 1, 4), (1, 1, 8)])
    check([(-1, -1, 1 << 34), (-1, 0, 4), (0, 1, 1 << 33)])
    # Alternating holes followed by requests which fit only on the right;
    # release the intervening spans, coalesce both neighbors and split again.
    check([(0, i % 2 + 1, 4 * (i % 19 + 1)) for i in range(3000)] +
          [(2, 3, 76) for _ in range(150)] + [(3, 5, 128) for _ in range(100)] + [(6, 6, 8192)])
    rng = Random(0xC221)
    for _ in range(256):
        rows = []
        for _ in range(rng.randrange(1, 320)):
            start = rng.randrange(-1, 80)
            rows.append((start, rng.randrange(start, start + 16), 4 * rng.randrange(1, 129)))
        check(rows)
    for size, end in [(0, 0), (-4, 1), (6, 0), (4, -1)]:
        with pytest.raises(ValueError, match='invalid arena interval'):
            cpp.pack({'x': size}, {'x': 0}, {'x': end})
    with pytest.raises(ValueError, match='overflow'):
        cpp.pack({1: 1 << 63, 2: 1 << 63}, {1: 0, 2: 0}, {1: 0, 2: 0})


def test_checked_tables_and_ownership():
    from hefra import mlir
    from hefra._native.compile_limits import CompileLimits
    from hefra._native.compiler_abi import CompilerNativeError, CompilerStatus
    from hefra.stage2 import _cpp_physical as cpp
    reg = mlir._registration
    with mlir.create_context(), mlir.ir.Location.unknown():
        m = mlir.ir.Module.create()
        limits = CompileLimits(1, 1 << 20)
        for data in (b'', b'C2A1', b'C2A1'+pack('<I', 0xffffffff), b'C2A1'+bytes(5), b'C2L1', b'C2R1'):
            with pytest.raises(CompilerNativeError) as err:
                reg._physical_begin_v1(m, data, (), limits)
            assert err.value.status == CompilerStatus.INVALID_ARGUMENT
        # The packed input fits, but space for live entries and holes does not.
        intervals = pack('<4sI', b'C2A1', 8192) + pack('<qqQ', 0, 0, 4)*8192
        with pytest.raises(CompilerNativeError) as err:
            reg._physical_begin_v1(m, intervals, (), limits)
        assert err.value.status == CompilerStatus.MEMORY_LIMIT
        schema = bytearray(pack('<4sII', b'C2D1', 1, 0))
        handle, _ = reg._physical_begin_v1(m, schema, (), limits)
        schema[:] = bytes(len(schema))
        assert reg._physical_finish_v1(handle, pack('<I', 5)+b'owned', b'')[0][24:] == b'owned'
        with pytest.raises(CompilerNativeError):
            reg._physical_finish_v1(handle, b'', b'')
        reg._physical_release_v1(handle)
        with pytest.raises(ValueError, match='count mismatch'):
            cpp.hds([b'one'], 2)
        with pytest.raises(ValueError, match='missing CUDA site bindings'):
            cpp._run(b'C2C1'+bytes(8))
        with pytest.raises(ValueError, match='invalid CUDA expansion'):
            cpp._run(b'C2C1'+bytes(8), layouts=b'')


def test_dictionary_exact_threshold_and_first_use(monkeypatch):
    from hefra import mlir
    from hefra.stage2 import _cpp_physical as cpp, _hds
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'shadow')
    assert cpp.backend() == 'shadow'
    for n in (15, 16, 17, 256):  # two entries: v4 costs exactly 16 extra bytes
        rows = [b'a'*n]*2
        table = _hds.encode_static(rows, 2)
        assert table == cpp.hds(rows, 2) == _hds._encode_static(rows, 2)
        assert table[4] == (3 if n <= 16 else 4)
    rng = Random(880)
    pool = [rng.randbytes(rng.randrange(58, 512)) for _ in range(53)]
    rows = [rng.choice(pool) for _ in range(12000)]
    assert cpp.hds(rows, len(rows)) == _hds._encode_static(rows, len(rows))
    assert mlir._registration._compiler_capabilities_v1()


def test_cuda_whole_ports_and_sliced_relocations():
    from hefra.stage2 import _cpp_physical as cpp
    # Two RO ports can coincide at one site and diverge at the next. Slice
    # the SECOND port, and keep the output disjoint from BOTH whole inputs.
    schema = (pack('<4s5I', b'C2C1', 1, 2, 3, 2, 1) + pack('<IQ', 1, 64)*3 + pack('<I', 2) +
              pack('<IIQQIII', 0, 1, 16, 48, 1, 4, 0) + pack('<IIQQIII', 0, 1, 0, 64, 2, 4, 1))

    def span(off):
        return pack('<IIQQ', 0, 1, off, 64)

    first = pack('<I', 0) + span(0)*2 + span(64)

    def bind(out):
        second = pack('<I', 0) + span(128) + span(256) + span(out)
        return cpp._run(schema, layouts=first + second)[0]

    assert bind(0) == (pack('<IIQQ', 0, 1, 16, 48) + span(64) + pack('<IIQQ', 0, 1, 272, 48) + span(0))
    for out in (128, 208, 256):
        with pytest.raises(ValueError, match='overlapping logical CUDA output'):
            bind(out)
    with pytest.raises(ValueError, match='format or extent'):
        cpp._run(schema, layouts=first + first[:-1])


def test_scheduled_capture_replay(monkeypatch):
    from hefra.mlir import create_context, ir
    from hefra.stage2._native_async_stream import scheduled_stream
    from hefra.stage2._native_async_hal import lower_schedule
    from hefra.stage2._native_mlir import _block, _host
    from test_stage2_async_stream import launch, target, params
    cmd = launch('packed', (2, 1, 8, 16), (2, 1, 8, 16), (0, 1, 0, 64), constants=(2**64 - 1,))
    with create_context(), ir.Location.unknown():
        monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'shadow')
        module, sites, _ = scheduled_stream([[cmd]*256], [], [{0: 0}], target(), params(1), [64])
        monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
        kwargs = dict(queue_count=3, target=target(), launches=sites, hcg=[])
        assert lower_schedule(module, **kwargs)[0].operation.verify()
        execute, = (v.operation for v in _block(_host(module)).operations if v.operation.name == 'stream.cmd_execute')
        execute.attributes['hefra.read_slots'] = ir.DenseI32ArrayAttr.get([])
        with pytest.raises(ValueError, match='actual dispatch slot reads'):
            lower_schedule(module, **kwargs)
        execute.attributes['hefra.read_slots'] = ir.DenseI32ArrayAttr.get([0])
        _block(execute).operations[-1].attributes['binding_access'] = ir.DenseI8ArrayAttr.get([1, 0, 0])
        with pytest.raises(ValueError, match='read-only parameter slot'):
            lower_schedule(module, **kwargs)


@pytest.fixture(scope='module')
def signed(tmp_path_factory):
    from test_region_c2s_lowering import build_signed
    result = build_signed(tmp_path_factory.mktemp('c2-signed'))
    assert result.context.N == 512 and len(result.manifest['regions']['definitions']) == 3
    return result


@pytest.mark.skipif(not shutil.which(os.getenv('HEFRA_NVCC', 'nvcc')), reason='requires offline nvcc')
@pytest.mark.parametrize('fmt', ['canonical_u32_le', 'canonical_u64_le'])
def test_signed512_d3_bundle(signed, fmt, tmp_path, monkeypatch):
    from hefra import mlir
    from hefra.stage2 import _cpp_physical as cpp, _hds, _native_multigpu, native
    from test_region_c2s_exec import _ids
    from test_stage2_multigpu import _verify
    times, batches = Counter(), Counter()
    run = cpp._run

    def observe(control, *a, **kw):
        batches[bytes(control[:4])] += 1
        return run(control, *a, **kw)

    monkeypatch.setattr(cpp, '_run', observe)

    def time_call(mod, name):
        original = getattr(mod, name)

        def timed(*a, **kw):
            start = perf_counter()
            value = original(*a, **kw)
            times[name] += perf_counter() - start
            return value
        monkeypatch.setattr(mod, name, timed)

    for mod, name in ((native, 'to_stream'), (native, 'to_hal'), (native, '_resolve'),
                      (_native_multigpu, 'plan_cuda_sites'), (_hds, 'encode_static')):
        time_call(mod, name)
    keys = {b'C2L1', b'C2H1', b'C2R1', b'C2C1', b'C2S1', b'C2V1', b'C2D1'}
    reference = None
    measurements = {}
    for dump in (False, True):
        # Alternate order; include a complete independent shadow pass too.
        for mode in (('python', 'native') if not dump else ('native', 'python', 'shadow')):
            monkeypatch.setenv('HEFRA_COMPILER_BACKEND', mode)
            times.clear()
            batches.clear()
            calls = []

            def evks(req):
                calls.append(1)
                return _ids(req)

            directory = tmp_path / f'{mode}-ir' if dump else None
            path = native.compile_stage2_cuda(
                signed, tmp_path/f'{mode}-{dump}.hefra', allow_research=True, evk_content_ids=evks,
                hw_query=Path(__file__).parents[1]/'targets/1x_a800_pcie.toml',
                cache_dir=tmp_path/'cache', residue_format=fmt, async_queues=True, pack_slabs=True,
                encode_route='coeff', parameter_residency='resident', fuse_pointwise_nvptx=False,
                ir_dump_dir=directory)
            assert len(calls) == 1
            if mode == 'python':
                assert not batches
            else:
                assert all(batches[k] == 1 for k in keys), batches
            assert len(times) == 5
            image = path.read_bytes()
            _verify(image, fmt)
            if reference is None:
                reference = image
            assert sha256(image).digest() == sha256(reference).digest() and image == reference
            if dump:
                with mlir.create_context():
                    for name in ('logical.flow', 'logical.stream', 'scheduled.stream', 'scheduled.hal'):
                        text = (directory / f'{name}.mlir').read_text()
                        assert mlir.ir.Module.parse(text).operation.verify()
            measurements[mode, dump] = times.copy()
        py, cpp_time = (measurements[m, dump] for m in ('python', 'native'))
        print(fmt, 'dump=', dump, 'sha256=', sha256(reference).hexdigest(),
              'python=', dict(py), 'native=', dict(cpp_time), 'speedup=', py.total()/cpp_time.total())
