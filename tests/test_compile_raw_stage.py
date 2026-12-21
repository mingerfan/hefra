"""Immutable DSL snapshots and ordered private raw staging (not shared CAS)."""
from hashlib import sha256
from io import BytesIO
import os
from threading import Barrier, Event, get_ident

import numpy as np
import pytest

from hefra._native.compile_limits import CompileLimits
from hefra.cache import CacheError, ContentStore, PackWriter

native = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
PARALLEL = CompileLimits(2, 8 << 20, io_depth=1)


def _files(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}


def _hash(data):
    return sha256(data).hexdigest()


def _bytecode(module):
    assert module.operation.verify()
    buf = BytesIO()
    module.operation.write_bytecode(buf)
    return buf.getvalue()


@native
def test_d3_map_ordered_raw_trace(tmp_path, monkeypatch):
    from benchmarks.resnet20_native.packing import Map
    from hefra.dsl import native as dsl
    from hefra import cache
    from hefra.mlir import ir
    # Exercise actual mask preparation and interleaved BSGS ops. Repeat a
    # group across the 32-row lookahead boundary to check first occurrence.
    groups = {g: {b: [(np.arange(17), 10 * (g % 4) + b)] for b in range(8)} for g in range(5)}
    mapping = Map(256, (-8,), groups)

    @dsl.fhe_func(logN=9)
    def graph(x: dsl.fhe.Ciphertext):
        dsl.fhe.const_raw('literal_0', data=bytes(8), shape=(1,))
        return mapping.apply(x, 8, dsl.fhe)

    def trace(name, limits):
        with PackWriter(tmp_path/name, shard_bytes=5*2048) as writer:
            with writer._stage_raw(limits):
                module, raw = graph.trace(store=writer)
            assert writer._raw_batch is None and not writer._hashed_inputs
            assert list(writer.entries) == list(dict.fromkeys(map(_hash, raw.values())))
            assert list(raw) == [f'literal_{i}' for i in range(41)]
            assert not (writer.directory/'pack-index.json').exists()
            writer.put_bytes(b'planner')  # the last partial shard must still be appendable
        ContentStore(writer.directory).verify_all_shards(workers=2)
        return _bytecode(module), raw, _files(writer.directory)

    expected = trace('serial', CompileLimits(1, 8 << 20))
    owner, workers, shards, seen = get_ident(), set(), set(), []
    original_const, original_copy = dsl.fhe.const_raw, cache._write_raw_shard
    barrier = Barrier(2, timeout=5)

    def digest(data):
        assert type(data) is bytes
        if len(data) == 2048:
            workers.add(get_ident())
            barrier.wait()
        return sha256(data)

    def copy(*args):
        shards.add(get_ident())
        return original_copy(*args)

    def emit(name, **kwargs):
        assert get_ident() == owner
        value = original_const(name, **kwargs)
        # A callback can inspect every op immediately, not just after trace().
        attrs = value.value.owner.attributes
        assert ir.StringAttr(attrs['sha256']).value == _hash(kwargs['data'])
        seen.append(name)
        return value

    monkeypatch.setattr(dsl, '_sha256', digest)
    monkeypatch.setattr(cache, '_write_raw_shard', copy)
    monkeypatch.setattr(dsl._Fhe, 'const_raw', staticmethod(emit))
    assert trace('parallel', PARALLEL) == expected
    assert len(workers) == 2 and owner not in workers
    assert shards and owner not in shards and seen == list(expected[1])


@native
def test_mutable_snapshots_identity_scope_and_explicit_digest(tmp_path):
    from hefra.dsl import fhe, fhe_func
    slots = np.zeros(512, dtype='>f4')
    produced = []

    def rows():
        for i in range(37):
            slots.fill(i + .25)
            produced.append(i)
            yield i, slots[::-2]

    @fhe_func(logN=9)
    def graph(x: fhe.Ciphertext):
        for i, data in fhe._prepare_literals(rows()):
            assert type(data) is bytes and len(produced) - i <= 32
            if i == 0:
                with pytest.raises(ValueError, match='declared sha256'):
                    fhe.const_raw('bad', data=data, sha256='0'*64)
                with pytest.raises(TypeError, match='real scalar'):
                    fhe.encode(bytes(bytearray(data)))  # equal, not the prepared object
                with pytest.raises(TypeError, match='real scalar'):
                    fhe.region(lambda y: y + data, x)  # a different insertion block
                captured = data
            x = x + data
        with pytest.raises(TypeError, match='real scalar'):
            fhe.encode(captured)  # expired, even in the original block
        return x

    with PackWriter(tmp_path/'raw', shard_bytes=5*2048) as writer, writer._stage_raw(PARALLEL):
        module, raw = graph.trace(store=writer)
    assert module.operation.verify() and len(raw) == 37
    for i, snapshot in enumerate(raw.values()):
        assert snapshot == np.full(256, i + .25, dtype='<f8').tobytes()
    ContentStore(writer.directory).verify_all_shards(workers=2)


@native
@pytest.mark.parametrize('host_only', [False, True])
def test_stream_boundaries_host_and_planner_collection(tmp_path, monkeypatch, host_only):
    from hefra.dsl import fhe, fhe_func, host_pipeline
    from hefra.stage1 import _native_artifact as artifact
    monkeypatch.setenv('HEFRA_PACK_THRESHOLD', '0')
    monkeypatch.setattr(artifact, '_pack_writer', lambda d, **kw: PackWriter(d, shard_bytes=48, **kw))
    path = tmp_path/'source'
    path.write_bytes(b'filedata' * 2)

    @fhe_func(logN=9)
    def graph(x: fhe.Ciphertext):
        data = bytearray(b'a'*24)
        fhe.const_raw('a', data=memoryview(data), shape=(3,))
        data[:] = b'b'*24
        with pytest.raises(ValueError, match='conflicting'):
            fhe.const_raw('a', data=data, shape=(3,))
        fhe.const_raw('file', path=path, shape=(2,), sha256=_hash(path.read_bytes()))
        fhe.const_raw('b', data=data, shape=(3,))
        fhe.const_raw('a', data=b'a'*24, shape=(3,))
        fhe.const_raw('oversized', data=bytes(56), shape=(7,))
        return fhe.region(lambda y: y + [1., -0.], x)

    @fhe_func(logN=9)
    def aux(x: fhe.Ciphertext):
        return x + [7.]

    @host_pipeline
    def host(x):
        return aux(x)

    def collect(name, limits):
        dest = tmp_path/name
        dest.mkdir()
        with PackWriter(tmp_path/(name+'-stage'), shard_bytes=48) as writer:
            with writer._stage_raw(limits):
                module, raw = graph.trace(store=writer)
            assert raw['a'] == b'a'*24 and raw['b'] == b'b'*24
            if host_only:
                host.trace(module.context, store=writer)
                assert _hash(np.array([7.], dtype='<f8').tobytes()) in writer.entries
            raw['planner'] = b'new-data'
            blobs = {k: v if type(v) is bytes else v.read_bytes() for k, v in raw.items()}
            refs = [dict(raw_id=k, sha256=_hash(v), byte_len=len(v)) for k, v in blobs.items()]
            artifact._collect(dest, dict(raw_blobs=refs, pt_blobs=[]), raw, writer)
        store = ContentStore(dest/'raw')
        store.check_inventory((_hash(data), len(data)) for data in blobs.values())
        store.verify_all_shards(workers=2)
        return _bytecode(module), _files(dest)

    assert collect('serial', CompileLimits(1, 8 << 20)) == collect('parallel', PARALLEL)


@native
@pytest.mark.parametrize('fault', ['conflict', 'sha', 'shape', 'complex', 'worker'])
def test_raw_rejection_before_publication(tmp_path, monkeypatch, fault):
    from hefra.dsl import native as dsl
    writer = PackWriter(tmp_path/'raw', shard_bytes=2048)
    if fault == 'worker':
        barrier, later = Barrier(2, timeout=5), Event()

        def fail(data):
            barrier.wait()
            if data == bytes(2048):
                assert later.wait(5)
                raise OSError('earlier literal')
            later.set()
            raise OSError('later literal')

        monkeypatch.setattr(dsl, '_sha256', fail)

    @dsl.fhe_func(logN=9)
    def graph(x: dsl.fhe.Ciphertext):
        if fault == 'conflict':
            dsl.fhe.const_raw('w', data=bytes(2048))
            dsl.fhe.const_raw('w', data=b'a'*2048)
        if fault == 'sha':
            dsl.fhe.const_raw('w', data=bytes(2048), sha256='0'*64)
        rows = {'shape': ((np.ones((16, 16)),),), 'complex': (([1j],),)}
        for data, in dsl.fhe._prepare_literals(rows.get(fault, ((0.,), (1.,)))):
            x = x + data
        return x

    match = {'conflict': 'conflicting', 'sha': 'declared sha256', 'shape': 'one dimensional',
             'complex': 'real numbers', 'worker': 'earlier literal'}[fault]
    with pytest.raises((OSError, TypeError, ValueError), match=match), writer, writer._stage_raw(PARALLEL):
        graph.trace(store=writer)
    assert not writer.entries and not list(writer.directory.glob('*'))
    with pytest.raises(CacheError, match='aborted'):
        writer.link_into(tmp_path)


@native
@pytest.mark.parametrize('fault', ['source', 'shape', 'hash'])
def test_lookahead_cannot_preempt_an_earlier_dsl_error(tmp_path, monkeypatch, fault):
    from hefra.dsl import native as dsl

    def rows():
        yield (0.,)
        if fault == 'source':
            raise IndexError('later producer')
        yield (np.ones((2, 2)) if fault == 'shape' else 1.,)

    def digest(data):
        if any(data):
            raise OSError('later hash')
        return _hash(data)

    monkeypatch.setattr(dsl, '_literal_digest', digest)

    @dsl.fhe_func(logN=9)
    def graph(x: dsl.fhe.Ciphertext):
        for data, in dsl.fhe._prepare_literals(rows()):
            dsl.fhe.encode(data)
            raise ValueError('earlier DSL operation')
        return x

    writer = PackWriter(tmp_path/'raw')
    with pytest.raises(ValueError, match='earlier DSL operation'), writer, writer._stage_raw(PARALLEL):
        graph.trace(store=writer)
    assert not writer.entries and not list(writer.directory.glob('*'))


@pytest.mark.parametrize('fault', ['write', 'stamp', 'workers'])
def test_raw_shard_failure_is_ordered_and_never_seals(tmp_path, monkeypatch, fault):
    from hefra import cache
    writer = PackWriter(tmp_path/'raw', shard_bytes=8)
    write, stamp = cache._write_raw_shard, writer._stamp
    barrier, later = Barrier(2, timeout=5), Event()

    def checked(f, whole, spans, io_slots):
        data = spans[0][1]
        if fault == 'workers':
            barrier.wait()
            if data == bytes(8):
                assert later.wait(5)
                raise OSError('earlier shard')
            later.set()
            raise OSError('later shard')
        if fault == 'write' and data == b'\3'*8:
            f.write = lambda data: 1
        return write(f, whole, spans, io_slots)

    def checked_stamp(name):
        if fault == 'stamp' and name == 'shard-003.pack':
            raise OSError('stamp failure')
        return stamp(name)

    monkeypatch.setattr(cache, '_write_raw_shard', checked)
    monkeypatch.setattr(writer, '_stamp', checked_stamp)
    with pytest.raises(OSError, match='short|stamp|earlier shard'), writer, writer._stage_raw(PARALLEL):
        for i in range(4):
            data = bytes([i])*8
            writer._stage_literal(data, _hash(data))
    assert not writer.entries and not list(writer.directory.glob('*'))
    with pytest.raises(CacheError, match='aborted'):
        writer.link_into(tmp_path)


@native
def test_compile_private_only_same_artifact(tmp_path, monkeypatch):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import _native_offline, native as stage
    from test_pack_storage import _weights
    _, ctx = _weights(1)
    prepared = []

    @fhe_func(logN=9, input_bounds={'x': .5})
    def graph(x: fhe.Ciphertext):
        for data, in fhe._prepare_literals(((i/2**20,) for i in range(8))):
            prepared.append(type(data) is bytes)
            x = x + data
        return x

    monkeypatch.setattr(stage, '_pack_writer', lambda d: PackWriter(d, shard_bytes=4096))
    monkeypatch.setenv('HEFRA_PACK_THRESHOLD', '0')
    monkeypatch.setattr(_native_offline, '_limits', lambda: CompileLimits(1, 8 << 20))
    serial = stage.compile_stage1(graph, tmp_path/'serial', context=ctx)
    monkeypatch.setattr(_native_offline, '_limits', lambda: PARALLEL)
    parallel = stage.compile_stage1(graph, tmp_path/'parallel', context=ctx)
    assert serial.root_digest == parallel.root_digest and _files(serial.root) == _files(parallel.root)
    assert len(list((parallel.root/'raw').glob('*.pack'))) == 4
    shared = stage.compile_stage1(graph, tmp_path/'shared', context=ctx, cache_dir=tmp_path/'cache')
    assert not shared.cache_hit
    monkeypatch.setenv('HEFRA_PACK_THRESHOLD', 'off')
    loose = stage.compile_stage1(graph, tmp_path/'loose', context=ctx)
    assert len(list((loose.root/'raw').glob('*.bin'))) == 8
    assert prepared == [False]*8 + [True]*8 + [False]*16

    # Failed raw staging must not publish a destination or a partial index.
    def fail(*args):
        raise OSError('raw shard failure')

    monkeypatch.setenv('HEFRA_PACK_THRESHOLD', '0')
    monkeypatch.setattr('hefra.cache._write_raw_shard', fail)
    with pytest.raises(OSError, match='raw shard failure'):
        stage.compile_stage1(graph, tmp_path/'failed', context=ctx)
    assert not (tmp_path/'failed').exists() and not list(tmp_path.glob('.stage1-*'))
