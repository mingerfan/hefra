"""Uncached Stage 2 coefficient snapshots, private ranges, and publication."""
from contextlib import contextmanager
from hashlib import sha256
import os
from threading import Barrier, Event, Lock

import pytest

from hefra._native.compile_limits import CompileLimits
from hefra._native.compiler_abi import CompilerNativeError, CompilerStatus
from hefra.cache import BlobRange, PackWriter
from test_cpp_s2_stage2 import N, Q, _encode, _planner

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
SIZE = N * 8


@pytest.fixture
def params(monkeypatch):
    from hefra.stage2 import _native_params
    monkeypatch.setattr(_native_params, 'inspect_type', lambda t: t)
    monkeypatch.setattr(_native_params, '_CUDA_SPOOL_BYTES', 1)
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    return _native_params


def _inputs(root, width=4, *, packed=False):
    planner = _planner(root, width)
    ops = [_encode(planner, str(i), [i/16]) for i in range(10)]
    # Different derivations, but identical i64 bytes to ordinals 1 and 0.
    ops.extend([_encode(planner, 'alias', [.125], 2.**29), _encode(planner, 'zero', [0.], 2.**29)])
    if packed:
        raw = planner.artifact.root/'raw'
        with PackWriter(raw, shard_bytes=16) as writer:
            for path in sorted(raw.glob('*.bin')):
                writer.put_bytes(path.read_bytes(), expected_sha256=path.stem)
                path.unlink()
        planner = _planner(root, width)  # snapshot the packed inventory
    planner._limits = CompileLimits(2, 8 << 20, 1)
    return planner, ops


@pytest.mark.parametrize('width,packed,slab', [(4, True, False), (8, False, False), (8, True, True), (4, False, True)])
def test_one_private_fd_per_window_and_exact_mounts(tmp_path, params, monkeypatch, width, packed, slab):
    planner, ops = _inputs(tmp_path, width, packed=packed)
    raw = [planner._constant_spec(op)[3].read_bytes() for op in ops]
    expected = [params.encode_constant(data, planner._constant_spec(op)[4]['scale'], Q, planner.ctx, width, 'coeff')
                for data, op in zip(raw, ops, strict=True)]
    calls = []
    run = params.offline.run_batch

    def capture(tasks, **options):
        start = sum(calls)
        assert all(type(t.data) is bytes for t in tasks)
        assert [t.data for t in tasks] == raw[start:start+len(tasks)]
        outputs = options['outputs']
        fd = outputs[0][0]
        assert outputs == [(fd, i*SIZE, SIZE) for i in range(len(tasks))]
        calls.append(len(tasks))
        return run(tasks, **options)

    with monkeypatch.context() as guard:
        guard.setattr(params, 'MAX_BATCH', 9)
        guard.setattr(params.resource, 'getrlimit', lambda _: (8, 8))
        guard.setattr(params.offline, 'run_batch', capture)
        guard.setattr(os, 'link', lambda *args, **kw: pytest.fail('per-result spool link'))
        planner.preencode_coeffs([*ops, ops[1]])
        planner.preencode_coeffs(reversed(ops))
    assert calls == [9, 3] and not planner.parameters
    spans = [planner._constant(op)[-1] for op in ops]
    assert all(isinstance(s, BlobRange) for s in spans)
    assert spans[-2] is spans[1] and spans[-1] is spans[0]
    assert [s.read_bytes() for s in spans] == expected
    assert [planner.encodes_zero(op) for op in ops] == [i in (0, 11) for i in range(len(ops))]
    shards = list(planner._spool().directory.iterdir())
    assert sorted(p.stat().st_size for p in shards) == [3*SIZE, 9*SIZE]
    assert all(not p.stat().st_mode & 0o222 for p in shards)
    # Mount order follows use, not batch order. Keep distinct descriptors for
    # distinct scales even when they refer to the same physical payload.
    indices = [planner.encode(ops[i])[1] for i in (9, 1, 10)]
    assert indices == [0, 1, 2]
    if slab:
        order, slices = planner.finalize_cuda([2, 0, 1], 1, True)
        assert order == {2: 0, 0: 0, 1: 0} and slices[1] == slices[2]
    planner.publish()
    assert not any(p.exists() for p in shards)
    payloads = [expected[1]+expected[9]] if slab else [expected[1], expected[9]]
    store = tmp_path/'params'/('raw' if slab else 'coeff')
    assert {p.stem: p.read_bytes() for p in store.glob('*.bin')} == {sha256(x).hexdigest(): x for x in payloads}


def test_ordered_sha_failures_outside_io_credit(tmp_path, params, monkeypatch):
    planner, ops = _inputs(tmp_path, packed=True)
    first, second = (planner._constant_spec(op)[3].read_bytes() for op in ops[:2])
    readers, rendezvous, later = Lock(), Barrier(2), Event()
    original = params.blob_reader

    @contextmanager
    def exclusive():
        assert readers.acquire(blocking=False), 'exceeded IO depth of one'
        try:
            with original() as read:
                yield read
        finally:
            readers.release()

    def fail(data):
        if data not in (first, second):
            return sha256(data)
        rendezvous.wait(5)  # both workers must be hashing, even with io_depth=1
        if data == first:
            assert later.wait(5)
            raise ValueError('ordinal zero')
        later.set()
        raise ValueError('ordinal one')

    monkeypatch.setattr(params, 'blob_reader', exclusive)
    monkeypatch.setattr(params, 'sha256', fail)
    with pytest.raises(ValueError, match='ordinal zero'):
        planner.preencode_coeffs(ops[:10])
    assert not planner._encodes and not list(planner._spool().directory.iterdir())


@pytest.mark.parametrize('damage', ['raw', 'raw-length', 'cpu', 'slab', 'shard-length'])
def test_recheck_inputs_and_final_payloads(tmp_path, params, damage):
    planner, ops = _inputs(tmp_path, packed=True)
    raw = damage.startswith('raw')
    if raw:
        span = planner._constant_spec(ops[4])[3]
    else:
        planner.preencode_coeffs(ops)
        _, index = planner.encode(ops[4])
        span = planner._sources[index]
    span.path.chmod(0o600)
    with span.path.open('r+b') as f:
        if damage.endswith('length'):
            f.truncate(span.shard_size-1)
        else:
            f.seek(span.offset)
            f.write(b'\xff')
    with pytest.raises(ValueError, match='length|digest'):
        if raw:
            planner.preencode_coeffs(ops)
        elif damage == 'cpu':
            planner.publish()
        else:
            planner.finalize_cuda([index], 1, True)
    assert not planner._finalized and not (tmp_path/'params/manifest.json').exists()
    if raw:
        assert not planner._encodes


def test_failed_pack_replay_is_atomic_and_replaces_every_extent(tmp_path, params, monkeypatch):
    planner, ops = _inputs(tmp_path)
    replayed = []
    serial = planner._serial_encoding

    def refuse(tasks, **options):
        for fd, off, size in options['outputs']:
            assert os.pwrite(fd, b'x'*size, off) == size
        raise CompilerNativeError(CompilerStatus.DIAGNOSTIC,
                                  'Offline ordinal 3: cannot certify CKKS rounding to signed i64')

    def replay(*args, exact):
        assert exact
        if fail and len(replayed) == 3:
            raise ValueError('bad exact result')
        replayed.append(serial(*args, exact=True))
        return replayed[-1]

    monkeypatch.setattr(params.offline, 'run_batch', refuse)
    monkeypatch.setattr(planner, '_serial_encoding', replay)
    fail = True
    with pytest.raises(ValueError, match='bad exact result'):
        planner.preencode_coeffs(ops)
    assert not planner._encodes and not planner._coeff_zero and not list(planner._spool().directory.iterdir())
    fail = False
    replayed.clear()
    planner.preencode_coeffs(ops)
    shard, = planner._spool().directory.iterdir()
    assert len(replayed) == len(ops) and shard.read_bytes() == b''.join(replayed)
    assert planner.encodes_zero(ops[0]) and not planner.encodes_zero(ops[1])


@pytest.mark.parametrize('fault,error,match', [
    ('shadow', AssertionError, 'shadow mismatch at ordinal 5'),
    ('truncate', ValueError, 'pack length'),
    ('replace', ValueError, 'identity mismatch'),
    ('memory', MemoryError, 'Offline ordinal 5'),
    ('write', ValueError, 'Offline ordinal 5'),
])
def test_incomplete_or_divergent_pack_is_never_visible(tmp_path, params, monkeypatch, fault, error, match):
    planner, ops = _inputs(tmp_path)
    run = params.offline.run_batch
    if fault == 'shadow':
        monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'shadow')

    def corrupt(tasks, **options):
        assert options['backend'] == 'native'
        rows = run(tasks, **options)
        fd, off, size = options['outputs'][5]
        if fault == 'shadow':
            os.pwrite(fd, bytes(size), off)
        elif fault == 'truncate':
            os.ftruncate(fd, off)
        elif fault == 'replace':
            path, = planner._spool().directory.iterdir()
            path.unlink()
            path.write_bytes(bytes(len(tasks)*size))
        else:
            status = CompilerStatus.MEMORY_LIMIT if fault == 'memory' else CompilerStatus.DIAGNOSTIC
            raise CompilerNativeError(status, f'Offline ordinal 5: {fault} failed')
        return rows

    monkeypatch.setattr(params.offline, 'run_batch', corrupt)
    with pytest.raises(error, match=match):
        planner.preencode_coeffs(ops)
    assert not planner._encodes and not planner._coeff_zero and not list(planner._spool().directory.iterdir())
