"""Pinned Stage 1 handoff, cross-target coefficient packs and bounded QP reads."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from threading import Barrier

import pytest

from hefra.cache import BlobRange, CacheError
from test_cpp_s2_stage2 import N, Q, _encode, _planner

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


@pytest.fixture
def params(monkeypatch):
    from hefra.stage2 import _native_params
    monkeypatch.setattr(_native_params, 'inspect_type', lambda ty: ty)
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    return _native_params


def test_partial_hits_reordered_across_widths(tmp_path, monkeypatch, params):
    cache = tmp_path/'cache'
    calls = []
    run = params.offline.run_batch

    def capture(tasks, **options):
        outputs = options['outputs']
        calls.append([t.word_bytes for t in tasks])
        if tasks[0].word_bytes == 8:  # two cached inputs remain live
            assert options['limits'].memory_bytes == second._limits.memory_bytes - 2*(4096 + 8)
        assert len({fd for fd, _, _ in outputs}) == 1
        assert len({off for _, off, _ in outputs}) == len(tasks)
        return run(tasks, **options)

    monkeypatch.setattr(params.offline, 'run_batch', capture)
    first = _planner(tmp_path, cache_dir=cache, publish=False)
    a, b = _encode(first, 'a', [.125]), _encode(first, 'b', [0.])
    first.preencode_coeffs([a, b, a])
    assert first.encodes_zero(b) and not first.encodes_zero(a)
    second = _planner(tmp_path, 8, cache_dir=cache)
    c = _encode(second, 'c', [.125], scale=2.**31)
    d = _encode(second, 'd', [.125], basis=Q[:1])
    second.preencode_coeffs([b, c, d])
    assert calls == [[4, 4], [8]] and second.encodes_zero(b)
    assert second._constant(d) == first._constant(a)
    assert second._constant(d)[1] != second._constant(c)[1]
    second.encode(d)
    second.encode(c)
    expected = b''.join(second._constant(x)[-1].read_bytes() for x in (c, d))
    order, _ = second.finalize_cuda([1, 0], 1, True)
    assert order == {1: 0, 0: 0}
    second.publish()
    assert (tmp_path/'params/raw'/(sha256(expected).hexdigest()+'.bin')).read_bytes() == expected
    for backend in ('shadow', 'python'):
        monkeypatch.setenv('HEFRA_COMPILER_BACKEND', backend)
        monkeypatch.setattr(params.offline, 'run_batch', run)
        planner = _planner(tmp_path, cache_dir=cache)
        monkeypatch.setattr(params, 'CoeffCache', lambda *a: pytest.fail('oracle used cache'))
        planner.preencode_coeffs([b, c, d])
        assert planner.encodes_zero(b) and planner._constant(d)[1] == first._constant(a)[1]


@pytest.mark.parametrize('damage', ['raw', 'index', 'zero', 'live', 'truncated', 'symlink'])
def test_hit_rechecks_raw_index_and_payload(tmp_path, params, damage):
    cache = tmp_path/'cache'
    first = _planner(tmp_path, cache_dir=cache)
    zero = _encode(first, 'zero', [0.])
    live = _encode(first, 'live', [.75])
    first.preencode_coeffs([zero, live])
    span = first._constant(zero)[-1]
    assert isinstance(span, BlobRange)
    path = span.path
    if damage == 'symlink':
        path.symlink_to(path.rename(path.with_suffix('.bak')))
    else:
        if damage == 'raw':
            path = first._constant_spec(zero)[3]
        path.chmod(0o600)
        data = bytearray(path.read_bytes())
        if damage == 'truncated':
            del data[-1:]
        else:
            data[{'raw': 0, 'index': 32, 'zero': span.offset, 'live': -1}[damage]] ^= 1
        path.write_bytes(data)
        path.chmod(0o400)
    planner = _planner(tmp_path, cache_dir=cache)
    with pytest.raises(ValueError, match='coefficient pack|Stage 1 digest'):
        planner.preencode_coeffs([zero, live])
    assert not planner.parameters and not planner._encodes
    if damage == 'live':
        first.encode(live)
        with pytest.raises(ValueError, match='length or digest'):
            first.finalize_cuda([0], 1, True)


def test_failed_batch_retry_and_exact_replay(tmp_path, params, monkeypatch):
    from hefra._native.compiler_abi import CompilerNativeError, CompilerStatus
    cache = tmp_path/'cache'
    planner = _planner(tmp_path, cache_dir=cache)
    a, b = _encode(planner, 'a', [.125]), _encode(planner, 'b', [.25])
    planner.preencode_coeffs([a])
    current = _planner(tmp_path, cache_dir=cache)

    def fail(tasks, **options):
        assert len(tasks) == 1
        fd, offset, size = options['outputs'][0]
        os.pwrite(fd, b'x'*size, offset)
        raise CompilerNativeError(CompilerStatus.DIAGNOSTIC, 'Offline ordinal 0: '+reason)

    monkeypatch.setattr(params.offline, 'run_batch', fail)
    reason = 'cannot write private offline output'
    with pytest.raises(ValueError, match='Offline ordinal 1: cannot write'):
        current.preencode_coeffs([a, b])
    assert not current._encodes and len(list(cache.rglob('*.pack'))) == 1
    assert not list(cache.rglob('.partial-*'))
    (planner._constant(a)[-1].path.parent/'.partial-1').write_bytes(b'interrupted')
    reason = 'cannot certify CKKS rounding to signed i64'
    current.preencode_coeffs([a, b])
    expected = params.encode_constant(current._constant_spec(b)[3].read_bytes(), 2.**30, Q, current.ctx, 4, 'coeff')
    assert current._constant(b)[-1].read_bytes() == expected
    assert len(list(cache.rglob('*.pack'))) == 2 and not list(cache.rglob('.partial-*'))


def test_pipelined_sync_error_does_not_expose_any_result(tmp_path, params, monkeypatch):
    from hefra._native.compile_limits import CompileLimits
    from threading import Event
    planner = _planner(tmp_path, cache_dir=tmp_path/'cache')
    planner._limits = CompileLimits(4, 1 << 24, 2)
    monkeypatch.setattr(params, 'MAX_BATCH', 1)
    ops = [_encode(planner, str(i), [i/4]) for i in range(2)]
    next_batch = Event()
    run = params.offline.run_batch

    def capture(tasks, **kwargs):
        if kwargs['limits'].jobs == 3:
            assert kwargs['limits'].io_depth == 1
            next_batch.set()
        return run(tasks, **kwargs)

    def fail(fd):
        assert next_batch.wait(5), 'sync did not overlap the next batch'
        raise OSError('test sync failed')

    monkeypatch.setattr(params.offline, 'run_batch', capture)
    monkeypatch.setattr(os, 'fsync', fail)
    with pytest.raises(OSError, match='test sync failed'):
        planner.preencode_coeffs(ops)
    assert not list((tmp_path/'cache').rglob('*.pack')) and not list(tmp_path.rglob('.partial-*'))
    assert not planner._encodes and not planner._coeff_zero


def test_concurrent_cache_misses_and_invalid_publication(tmp_path, params):
    ctx = _planner(tmp_path).ctx
    barrier, writes = Barrier(2), []
    data = bytes(N*8)
    digest = sha256(data).hexdigest()

    def encode(ordinals, outputs):
        writes.append(len(ordinals))
        for fd, offset, size in outputs:
            assert os.pwrite(fd, data, offset) == size
        return [digest]*len(ordinals)

    def writer(i):
        with params.CoeffCache(tmp_path, ctx, overlap=True) as cache:
            barrier.wait(timeout=5)
            return cache.resolve(['a'*64, str(i)*64], encode, 2, 1)

    with ThreadPoolExecutor(max_workers=2) as pool:
        x, y = pool.map(writer, [1, 2])
    assert writes == [2, 1] and x[0] == y[0] and x[1] != y[1]
    cache = params.CoeffCache(tmp_path, ctx)
    with pytest.raises(CacheError, match='incomplete'), cache:
        cache.resolve(['b'*64], lambda *args: [digest], 1, 1)
    assert len(list(cache.directory.iterdir())) == 2
    cache.directory.chmod(0o755)
    with pytest.raises(CacheError, match='private'):
        params.CoeffCache(tmp_path, ctx)


@pytest.mark.parametrize('packed,planned', [(True, False), (False, False), (True, True)])
def test_pin_reopens_and_checks_even_unconsumed_payloads(tmp_path, monkeypatch, packed, planned):
    from hefra.stage1 import Stage1Error, compile_stage1
    from hefra.stage2 import native
    from test_pack_storage import _weights
    monkeypatch.setenv('HEFRA_PACK_THRESHOLD', '1' if packed else 'off')
    graph, ctx = _weights(3)
    a = compile_stage1(graph, tmp_path/'model.s1', context=ctx, preserve_fhe=planned)
    out = tmp_path/'model.hefra'

    class Checked(Exception):
        pass

    def stop(*args, **kwargs):
        raise Checked

    monkeypatch.setattr(native, 'select_target', stop)
    with pytest.raises(Stage1Error, match='root digest mismatch'):
        native.compile_stage2(a, out, expected_stage1_sha256='0'*64)
    with pytest.raises(Checked):
        native.compile_stage2(a.root, out, expected_stage1_sha256=a.root_digest)
    path = next((a.root/'raw').glob('*.pack' if packed else '*.bin'))
    path.chmod(0o600)
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    with pytest.raises((Stage1Error, CacheError), match='digest|SHA|changed|mismatch'):
        native.compile_stage2(a, out, expected_stage1_sha256=a.root_digest)
    assert not out.exists()


def test_qp_prefetch_limits_and_order(tmp_path, monkeypatch):
    from hefra._native.compile_limits import CompileLimits
    from hefra.stage1 import _cpp_stage1 as cpp, _native_c2s as c2s, Stage1Error
    from hefra.cache import ContentStore
    from types import SimpleNamespace
    size = 1 << 20
    assert c2s.qp_prefetch_workers(CompileLimits(3, 32*size), size) == 0
    assert c2s.qp_prefetch_workers(CompileLimits(16, 7*size), size) == 0
    assert c2s.qp_prefetch_workers(CompileLimits(16, 8*size), size) == 2
    store = ContentStore(tmp_path/'pt')
    handles = [(str(i), store.put_bytes(bytes([i])*size), size) for i in range(7)]
    monkeypatch.setattr(cpp, '_limits', lambda: CompileLimits(8, 32*size, 2))
    monkeypatch.setattr(cpp, 'qp_handles', lambda *args: handles)
    monkeypatch.setattr(c2s, 'checked_layers', lambda *args: [])
    artifact = SimpleNamespace(root=tmp_path, context=None, manifest={'regions': [], 'pt_blobs': []})
    assert [(name, data[0]) for name, data in c2s.consume_qp_plaintexts(artifact)] == [(str(i), i) for i in range(7)]
    path = store.path(handles[1][1])
    path.chmod(0o600)
    path.write_bytes(bytes(size))
    it = c2s.consume_qp_plaintexts(artifact)
    assert next(it)[0] == '0'
    with pytest.raises(Stage1Error, match='QP PT payload'):
        next(it)
