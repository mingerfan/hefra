"""S2 native batch ABI, certified encodings, trusted CAS and portable parity."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import os
import struct
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from hefra._native import offline
from hefra._native.compile_limits import CompileLimits
from hefra._native.compiler_abi import (CompilerCapability, CompilerNativeError, CompilerStatus,
                                        compiler_capabilities)
from hefra._native.offline import OfflineTask, run_batch
from hefra.cache import ContentStore

native = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires CPU RNS and MLIR')
Q = (12289, 40961, 65537, 998244353, 2013265921)
P = (469762049,)
LARGE = 576460752303436801


def _scalar(z, scale=1., n=64, q=Q, width=8):
    return OfflineTask('scalar', n, q, scale, struct.pack('<dd', z.real, z.imag), word_bytes=width)


def _coeff(values, n=64, scale=1., width=8):
    return OfflineTask('coeff', n, Q[:1], scale, np.asarray(values, dtype='<f8').tobytes(), word_bytes=width)


def _tasks(n, width):
    rng = np.random.default_rng(317)
    real, imag = rng.uniform(-.5, .5, size=(2, n//2))
    data = (real + 1j*imag).astype('<c16').tobytes()
    complex_task = OfflineTask('wide', n, Q, 2.**45, data, word_bytes=width, complex_slots=True)
    return [complex_task, replace(complex_task, p=P), replace(complex_task, replay=True),
            replace(complex_task, complex_slots=False, data=real.astype('<f8').tobytes()),
            _scalar(-.5+1.5j, 1., n, Q, width), _scalar(.25-.125j, 2.**76, n, Q, width),
            _coeff([0., -.0], n, 2.**40, width), _coeff(real[:7], n, 2.**35, width),
            _scalar(0j, 1., n, Q, width), replace(complex_task, data=bytes(n*8)), complex_task]


def test_adapter_import_and_backend(tmp_path, monkeypatch):
    monkeypatch.delenv('HEFRA_COMPILER_BACKEND', raising=False)
    subprocess.run([sys.executable, '-I', '-c', '''
import sys
from hefra._native import offline
assert offline.offline_backend() == 'native'
assert not any(k.startswith(('hefra._build', 'hefra._mlir')) for k in sys.modules)
'''], cwd=tmp_path, check=True)
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'bad')
    with pytest.raises(ValueError, match='HEFRA_COMPILER_BACKEND'):
        run_batch([])


@native
@pytest.mark.parametrize('n', [64, 512])
@pytest.mark.parametrize('width', [4, 8])
def test_shadow_widths_and_determinism(monkeypatch, n, width):
    from hefra.mlir import _registration
    from hefra.stage2._native_params import _CoeffEncoder
    caps = CompilerCapability.MULTITHREAD | CompilerCapability.OFFLINE_ENCODE
    assert compiler_capabilities() & caps == caps
    tasks = _tasks(n, width)
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'python')
    expected = run_batch(tasks)
    assert expected[7].data == _CoeffEncoder(n, Q[0], width)(tasks[7].data, tasks[7].scale)
    assert [r.ordinal for r in expected if r.is_zero] == [6, 8, 9]
    assert expected[0].data == expected[2].data
    assert expected[-1].first == 0 and expected[-1].data == expected[0].data
    assert expected[1].data.startswith(expected[0].data)
    raw = None
    for jobs in (1, 2, 4):
        monkeypatch.setenv('HEFRA_JOBS', str(jobs))
        monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'shadow' if jobs == 2 else 'native')
        actual = run_batch(tasks)
        assert actual == expected
        for row, task in zip(actual, tasks, strict=True):
            assert row.size == len(row.data) == task.size and sha256(row.data).hexdigest() == row.sha256
            if task.kind != 'coeff':
                rows = np.frombuffer(row.data, dtype=f'<u{width}').reshape(-1, n)
                assert all(int(r.max()) < q for r, q in zip(rows, task.q + task.p, strict=True))
        current = _registration._offline_run_v1(offline._control(tasks), [t.data for t in tasks],
                                                [b'']*len(tasks), CompileLimits(jobs, 8 << 20))
        if raw is not None:
            assert current == raw  # includes the report, bitmap and every memory byte
        raw = current
    assert offline._HEADER.unpack_from(raw[0]) == (b'HORP', 1, len(tasks), len(tasks)-1)
    assert raw[0][16:18] == b'@\x03'


@native
def test_exact_scalars_and_proof_failures():
    q = (LARGE, *Q)
    cases = [_scalar(z, scale, q=q) for z, scale in (
        (-.5+1.5j, 1), (2.5-3.5j, 1), (-1j, 2**63), (2**21-1, 2**42+2**21+1),
        (1.5-.75j, 2**105), (5e-324, sys.float_info.max), (sys.float_info.max, 5e-324))]
    assert run_batch(cases, backend='shadow') == run_batch(cases, backend='python')
    neg = _coeff([-1.]*32, scale=2**63)
    assert struct.unpack_from('<q', run_batch([neg], backend='shadow')[0].data)[0] == -(1 << 63)
    for t, message in [(_scalar(6145, q=Q[:1]), 'centered capacity'),
                       (_scalar(sys.float_info.max, sys.float_info.max), 'centered capacity'),
                       (replace(neg, data=struct.pack('<32d', *([1.]*32))), 'signed i64'),
                       (OfflineTask('wide', 64, Q[:1], 1., struct.pack('<32d', *([6145.]*32))), 'centered capacity'),
                       (OfflineTask('wide', 64, Q[:1], 1., bytes(256), p=P), 'QP plaintext capacity'),
                       (OfflineTask('wide', 64, Q, 1., struct.pack('<32d', *([3.]*32)), p=P), 'QP PT coefficient'),
                       (_coeff([float('nan')]), 'finite CKKS'), (_scalar(float('inf')), 'finite CKKS')]:
        with pytest.raises(CompilerNativeError, match=message):
            run_batch([t], backend='native')
    with pytest.raises(ValueError, match='modulus'):
        _scalar(1j, q=q, width=4)


@native
def test_fd_spans_and_single_flight(tmp_path):
    t = _coeff([.75, -.25], scale=2**20)
    expected = run_batch([t], backend='python')[0]
    src = tmp_path/'src'
    src.write_bytes(b'header' + t.data)
    with src.open('rb') as f, (tmp_path/'dest').open('w+b') as out:
        out.write(b'x'*(2*t.size+5))
        out.flush()
        file_task = replace(t, data=(f.fileno(), 6, len(t.data)))
        outputs = [(out.fileno(), t.size+3, t.size), b'', (out.fileno(), 3, t.size)]
        rows = run_batch([t, file_task, file_task], outputs=outputs, backend='shadow')
        assert [r.first for r in rows] == [0, 0, 0]
        assert all(r.sha256 == expected.sha256 and r.size == t.size for r in rows)
        assert rows[0].data is rows[2].data is None and rows[1].data == expected.data
        assert f.tell() == 0 and out.tell() == 2*t.size+5
        assert os.pread(out.fileno(), out.tell(), 0) == b'xxx'+expected.data*2+b'xx'
        dup = os.dup(out.fileno())
        try:
            for tasks, bad in [([t, t], [outputs[2], (dup, 4, t.size)]),
                               ([replace(t, data=(dup, 0, 8))], [outputs[2]]),
                               ([file_task], [(f.fileno(), 0, t.size)]),
                               ([replace(t, data=(f.fileno(), 7, len(t.data)))], [b''])]:
                with pytest.raises(CompilerNativeError, match='range'):
                    run_batch(tasks, outputs=bad, backend='native')
        finally:
            os.close(dup)
    with (tmp_path/'dest').open('ab') as out, pytest.raises(CompilerNativeError, match='range'):
        run_batch([t], outputs=[(out.fileno(), 0, t.size)], backend='native')


@native
def test_malformed_tables_and_budget(monkeypatch):
    from hefra.mlir import _registration
    run = _registration._offline_run_v1
    task = _scalar(1.)
    control = offline._control([task])
    limits = CompileLimits(4, 1 << 20)
    for data in [b'', b'HOFF', control[:-1], control+b'x', b'FAIL'+control[4:]]:
        with pytest.raises(CompilerNativeError):
            run(data, [task.data], [b''], limits)
    for offset, value in [(4, 2), (8, 0xffffffff), (12, 0xffffffff), (16, 1), (20, 0), (24, 3),
                          (24, 0x80000000), (28, 5), (32, 0xffffffff), (36, 0xffffffff), (40, 0x80),
                          (44, 0xffffffff), (52, 0x7ff00000), (56, Q[1]), (56, 129)]:
        bad = bytearray(control)
        struct.pack_into('<I', bad, offset, value)
        with pytest.raises(CompilerNativeError) as error:
            run(bytes(bad), [task.data], [b''], limits)
        assert error.value.status == CompilerStatus.INVALID_ARGUMENT
    for inputs, outputs in [([], []), ([task.data], []), ([b''], [b'']), ([task.data], [b'x'])]:
        with pytest.raises(CompilerNativeError):
            run(control, inputs, outputs, limits)
    with pytest.raises(CompilerNativeError, match='working bytes') as error:
        run(control, [task.data], [b''], CompileLimits(4, 1024))
    assert error.value.status == CompilerStatus.MEMORY_LIMIT
    with pytest.raises(MemoryError, match='working bytes'):
        run_batch([task], limits=CompileLimits(4, 1024))
    observed = []

    def capture(*args):
        observed.append(args[-1].jobs)
        return run(*args)

    monkeypatch.setattr(_registration, '_offline_run_v1', capture)
    tasks = [_scalar(i) for i in range(5)]
    assert run_batch(tasks, backend='native', limits=CompileLimits(4, 100000)) == run_batch(
        tasks, backend='native', limits=limits)
    assert observed == [1, 4]


@native
def test_smallest_failure_and_shadow_mismatch(monkeypatch):
    tasks = _tasks(512, 8)
    tasks[1] = replace(tasks[1], data=struct.pack('<512d', *([4.]*512)))
    tasks[3] = _scalar(float('nan'))
    for jobs in (1, 2, 4):
        with pytest.raises(CompilerNativeError, match='ordinal 1: QP PT coefficient bound'):
            run_batch(tasks, backend='native', limits=CompileLimits(jobs, 4 << 20))
    original = offline._native
    for field in ('data', 'sha256'):
        def corrupt(*args):
            row, = original(*args)
            return replace(row, **{field: bytes(row.size) if field == 'data' else '0'*64}),
        monkeypatch.setattr(offline, '_native', corrupt)
        with pytest.raises(AssertionError, match='shadow mismatch'):
            run_batch([_scalar(1.)], backend='shadow')


@native
def test_cas_spool_race_and_corruption(tmp_path, monkeypatch):
    from hefra.stage1 import _native_offline as stage
    from hefra.stage1._native_data import Stage1Error
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    monkeypatch.setenv('HEFRA_COMPILE_MEMORY_MIB', '1')
    ctx = SimpleNamespace(context_id='test')
    tasks = [_scalar(i+1, n=512) for i in range(12)]
    store = ContentStore(tmp_path/'pt')
    calls = []
    encode = offline.run_batch

    def count(tasks, **options):
        calls.append((len(tasks), options['outputs'] is not None))
        return encode(tasks, **options)

    monkeypatch.setattr(offline, 'run_batch', count)

    def run(batch):
        return stage.stage_templates(ctx, ContentStore(store.directory), batch, recipe='test-v1')

    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(run, [tasks + [tasks[0]], tasks[::-1]])
    assert calls == [(len(tasks), True)]
    assert a[0] == a[-1] and a[:-1] == b[::-1] == run(tasks)
    assert len(calls) == 1
    for task, (h, size) in zip(tasks, a[:-1], strict=True):
        data = store.validate(h, size).read_bytes()
        assert sha256(data).hexdigest() == h and data == encode([task], backend='python')[0].data
    assert run([replace(tasks[0], scale=2.)]) == [a[1]]
    assert len(calls) == 2
    path = store.path(a[0][0])
    saved = path.read_bytes()
    path.chmod(0o644)
    path.write_bytes(bytes(len(saved)))
    path.chmod(0o444)
    with pytest.raises(Stage1Error, match='digest mismatch'):
        run(tasks)
    path.unlink()
    path.symlink_to(store.path(a[1][0]))
    with pytest.raises(ValueError, match='regular blob'):
        run(tasks)
    path.unlink()
    path.write_bytes(saved)
    path.chmod(0o444)
    entry = store.directory/'.offline-v1'/stage._key(ctx, tasks[0], 'test-v1')
    entry.chmod(0o644)
    entry.write_bytes(bytes(104))
    entry.chmod(0o444)
    with pytest.raises(Stage1Error, match='index binding'):
        run(tasks)
    assert len(calls) == 2


@native
def test_qp_root_before_publication(tmp_path, monkeypatch):
    from hefra.stage1 import _native_offline as stage
    from hefra.stage1._native_data import Stage1Error
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    store = ContentStore(tmp_path/'pt')
    with pytest.raises(Stage1Error, match='QP PT derivation'):
        stage.stage_templates(SimpleNamespace(context_id='test'), store, [_tasks(64, 8)[1]],
                              recipe='test', expected='0'*64)
    assert not list(store.directory.glob('*.bin'))
    assert not [p for p in store.directory.rglob('*') if p.is_file()]


@native
def test_small64_reuse_across_different_stage1_keys(tmp_path, monkeypatch):
    from hefra.mlir import _registration
    from hefra.stage1 import NumericWarning
    from test_region_c2s_lowering import _compile
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    with pytest.warns(NumericWarning):
        first = _compile(tmp_path/'first', cache_dir=tmp_path/'cache')
    monkeypatch.setattr(_registration, '_offline_run_v1', lambda *_: pytest.fail('re-encoded a warm literal'))
    with pytest.warns(NumericWarning):
        second = _compile(tmp_path/'second', input_bounds={'x': .25}, cache_dir=tmp_path/'cache')
    assert not first.cache_hit and not second.cache_hit
    assert first.manifest['cache_key'] != second.manifest['cache_key']
    assert first.manifest['pt_blobs'] == second.manifest['pt_blobs']
    for path in (first.root/'pt').iterdir():
        assert path.is_file() and path.samefile(second.root/'pt'/path.name)


@native
def test_signed512_d3_all_files(tmp_path, monkeypatch):
    from test_region_c2s_lowering import build_signed
    from hefra.stage1 import verify_rns_artifact
    from hefra.mlir import _registration
    native = _registration._offline_run_v1
    counts = []

    def counted(*args):
        counts.append(len(args[1]))
        return native(*args)

    monkeypatch.setattr(_registration, '_offline_run_v1', counted)
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'python')
    ref = build_signed(tmp_path)
    assert not counts
    paths = {p.relative_to(ref.root) for p in ref.root.rglob('*') if p.is_file()}
    for jobs, backend in [(1, 'native'), (2, 'shadow'), (4, None)]:
        counts.clear()
        monkeypatch.setenv('HEFRA_JOBS', str(jobs))
        if backend is None:
            monkeypatch.delenv('HEFRA_COMPILER_BACKEND')
        else:
            monkeypatch.setenv('HEFRA_COMPILER_BACKEND', backend)
        artifact = build_signed(tmp_path)
        assert sorted(counts) == [32, 63, 63, 199]
        assert artifact.module.operation.verify() and artifact.root_digest == ref.root_digest
        assert verify_rns_artifact(artifact.root, allow_research=True).root_digest == ref.root_digest
        assert {p.relative_to(artifact.root) for p in artifact.root.rglob('*') if p.is_file()} == paths
        for name in paths:
            a, b = (root.joinpath(name).read_bytes() for root in (ref.root, artifact.root))
            assert a == b and sha256(a).digest() == sha256(b).digest(), name
