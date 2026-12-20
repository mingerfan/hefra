"""Storage is physical: never change the Stage 1 or Stage 2 content contracts."""
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import resource
import shutil
from time import perf_counter
import tracemalloc

import pytest

from benchmarks._ckks_client import pack_evk_mounts, unpack_evk_mounts
from hefra.cache import CacheError, ContentStore, PackWriter, canonical_json

native = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def _hash(data):
    return sha256(data).hexdigest()


def _pack(path):
    items = [b'12', b'345', b'6789', b'0'*12, b'abcd', b'xy']
    with PackWriter(path, shard_bytes=6) as pack:
        for data in items:
            assert pack.put_bytes(data) == _hash(data)
        assert pack.put(BytesIO(items[0]), expected_size=2) == _hash(items[0])
    return items


def test_ranges_rollover_and_mixed_store(tmp_path, monkeypatch):
    items = _pack(tmp_path)
    raw = (tmp_path/'pack-index.json').read_bytes()
    index = json.loads(raw)
    assert raw == canonical_json(index) and index['version'] == 1
    assert [s['byte_len'] for s in index['shards']] == [5, 4, 12, 6]
    store = ContentStore(tmp_path)
    store.verify_all_shards(workers=3)
    for data in items:
        key, size = _hash(data), len(data)
        assert store.read_bytes(key, size) == data
        path, offset, length = store.open_range(key, size)
        with path.open('rb') as f:
            assert os.pread(f.fileno(), length, offset) == data
        with store.validate(key, size).open('rb', buffering=0) as f:
            assert f.read(size+1) == data and not f.read(1)
        with pytest.raises(CacheError, match='length'):
            store.validate(key, size+1)
    loose = store.put_bytes(items[0])
    assert store.open_range(loose, 2) == (store.path(loose), 0, 2)
    assert store.read_bytes(loose, 2) == items[0]
    original = os.open

    def no_payload(path, *args, **kwargs):
        assert str(path).endswith('pack-index.json')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, 'open', no_payload)
    store = ContentStore(tmp_path)
    store.validate(_hash(items[1]), 3, offset=3, length=0)
    with pytest.raises(CacheError, match='bounds'):
        store.validate(_hash(items[1]), 3, offset=2, length=2)


def test_pack_streaming_working_set_and_rollback(tmp_path):
    # Reuse one input chunk. Retaining a shard (let alone the whole library)
    # would exceed this independent bound on traced Python allocations.
    block = bytes(1 << 20)
    tracemalloc.start()
    try:
        with PackWriter(tmp_path, shard_bytes=8 << 20) as writer:
            for i in range(32):
                writer.put_bytes(bytes([i]) + block[1:])
                if i % 8 == 7:
                    assert len(list(tmp_path.glob('*.pack'))) == (i+1)//8
            with pytest.raises(CacheError, match='length'):
                writer.put(BytesIO(b'bad'), expected_size=4)
            with pytest.raises(CacheError, match='digest'):
                writer.put(BytesIO(b'wrong'), expected_size=5, expected_sha256='0'*64)
            writer.put(BytesIO(b'end'))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 6 << 20
    store = ContentStore(tmp_path)
    store.verify_all_shards(workers=2)
    assert store.read_bytes(_hash(b'end'), 3) == b'end'
    assert not list(tmp_path.glob('.pack-*'))


@pytest.mark.parametrize('fault', ['flip', 'truncate', 'shard-link', 'index-link', 'index-space',
                                   'traversal', 'length', 'overlap', 'bounds', 'shard-sha', 'swap'])
def test_pack_rejects_damage(tmp_path, fault):
    root = tmp_path/'raw'
    first, second, *_ = _pack(root)
    index, shard = root/'pack-index.json', root/'shard-000.pack'
    doc = json.loads(index.read_bytes())
    a, b = (doc['entries'][_hash(x)] for x in (first, second))
    if fault.endswith('-link'):
        path = index if fault == 'index-link' else shard
        path.symlink_to(path.rename(tmp_path/'moved'))
    elif fault in ('flip', 'truncate'):
        shard.chmod(0o600)
        shard.write_bytes(b'xx345' if fault == 'flip' else b'1234')
    else:
        if fault == 'traversal':
            doc['shards'][0]['name'] = a['shard'] = b['shard'] = '../other'
        elif fault == 'length':
            a['size'] = True
        elif fault == 'overlap':
            b['offset'] = 1
        elif fault == 'bounds':
            a['offset'] = 1 << 63
        elif fault == 'shard-sha':
            doc['shards'][0]['sha256'] = '0'*64
        elif fault == 'swap':
            a['offset'], b['offset'] = 3, 0
        index.chmod(0o600)
        index.write_bytes(canonical_json(doc) + (b' ' if fault == 'index-space' else b''))
    store = ContentStore(root)
    with pytest.raises(ValueError):
        store.verify_all_shards(workers=2)
    if fault != 'shard-sha':
        with pytest.raises(ValueError):
            store.read_bytes(_hash(first), len(first))


def _keys(root):
    root.mkdir()
    (root/'.index').mkdir()
    (root/'never-ship').write_bytes(b'private')
    mounts = {}
    for i in range(9):
        data = bytes([i])*17
        path = root/f'local-{i}'
        path.write_bytes(data)
        mounts['evk', _hash(data)] = path
    return mounts


def test_client_evk_roundtrip_and_scope(tmp_path):
    original = _keys(tmp_path/'private')
    pack = pack_evk_mounts(original, tmp_path/'transfer', shard_bytes=40)
    assert len(list(pack.glob('shard-*.pack'))) == 5
    assert all(not p.stat().st_mode & 0o222 for p in pack.iterdir())
    assert b'private' not in (pack/'evk.pack').read_bytes()
    restored = unpack_evk_mounts(pack, tmp_path/'mounts')
    assert restored.keys() == original.keys()
    for identity, path in restored.items():
        assert Path(path).read_bytes() == original[identity].read_bytes()
        assert not Path(path).stat().st_mode & 0o222
    with pytest.raises(ValueError):
        unpack_evk_mounts(pack, tmp_path/'mounts')
    with pytest.raises(ValueError):
        pack_evk_mounts({('raw', '0'*64): tmp_path/'private/never-ship'}, tmp_path/'bad')
    with pytest.raises(ValueError, match='digest'):
        pack_evk_mounts({('evk', '0'*64): tmp_path/'private/never-ship'}, tmp_path/'bad')
    assert not (tmp_path/'bad').exists()


@pytest.mark.parametrize('fault', ['key', 'shard', 'size', 'traversal', 'symlink', 'truncated', 'payload'])
def test_client_evk_rejects_damage_before_publication(tmp_path, fault):
    pack = pack_evk_mounts(_keys(tmp_path/'private'), tmp_path/'pack', shard_bytes=34)
    index = pack/'evk.pack'
    doc = json.loads(index.read_bytes())
    record = doc['shards'][-1]
    shard = pack/record['name']
    if fault == 'symlink':
        shard.symlink_to(shard.rename(tmp_path/'moved'))
    elif fault in ('payload', 'truncated'):
        shard.chmod(0o600)
        shard.write_bytes(b'X' * (17 if fault == 'payload' else 16))
    else:
        if fault == 'key':
            record['keys'][0]['sha256'] = '0'*64
        elif fault == 'shard':
            record['sha256'] = '0'*64
        elif fault == 'size':
            record['keys'][0]['size'] += 1
        else:
            record['name'] = '../escape'
        index.chmod(0o600)
        index.write_bytes(canonical_json(doc))
    with pytest.raises(ValueError):
        unpack_evk_mounts(pack, tmp_path/'out')
    assert not (tmp_path/'out').exists()


def _weights(count):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import CryptoContext
    from test_cpu_multicore import _context
    from test_m0_golden import U64

    @fhe_func(logN=9, input_bounds={'x': .5})
    def model(x: fhe.Ciphertext):
        for i in range(count):
            x = fhe.add_plain(x, (i+1)/2**20)
        return x

    return model, CryptoContext(*_context(512, U64), 'single', 'test-only-ternary')


def _equal_controls(a, b):
    assert a.root_digest == b.root_digest
    for path in ('manifest.json', 'stat-index.json', 'program.rns.mlirbc'):
        assert (a.root/path).read_bytes() == (b.root/path).read_bytes()
    assert a.module.operation.verify() and b.module.operation.verify()


@native
def test_borrowed_raw_range_and_planned_handoff(tmp_path, monkeypatch):
    from dataclasses import replace
    from hefra._native.offline import run_batch
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import NumericWarning, compile_stage1, verify_stage1_artifact
    from test_cpp_s2_offline import _coeff
    from test_stage1_native import _catalog
    task = _coeff([.125, .25, -.5, .25], scale=2.**20)
    path = tmp_path/'weights'
    path.write_bytes(task.data)

    @fhe_func(logN=3, input_bounds={'x': .5})
    def graph(x: fhe.Ciphertext):
        return x + .125 + fhe.const_raw('w', path=path)

    monkeypatch.setenv('HEFRA_PACK_THRESHOLD', '0')
    with pytest.warns(NumericWarning):
        a = compile_stage1(graph, tmp_path/'planned', context=_catalog()[0], preserve_fhe=True)
    path.unlink()
    assert verify_stage1_artifact(a.root).root_digest == a.root_digest
    packed, off, n = ContentStore(a.root/'raw').open_range(_hash(task.data), len(task.data))
    assert off == 32 and n == 32
    with packed.open('rb') as src:
        borrowed = replace(task, data=(src.fileno(), off, n))
        assert run_batch([borrowed], backend='shadow') == run_batch([task], backend='native')
        assert src.tell() == 0


@native
def test_warm_cache_obeys_storage_policy_without_rekeying(tmp_path, monkeypatch):
    from hefra.stage1 import compile_stage1
    graph, ctx = _weights(64)
    monkeypatch.delenv('HEFRA_PACK_THRESHOLD', raising=False)
    first = compile_stage1(graph, tmp_path/'first', context=ctx, cache_dir=tmp_path/'cache')
    assert len(list((first.root/'raw').glob('*.pack'))) == 1
    monkeypatch.setenv('HEFRA_PACK_THRESHOLD', 'off')
    hit = compile_stage1(graph, tmp_path/'hit', context=ctx, cache_dir=tmp_path/'cache')
    assert hit.cache_hit and len(list((hit.root/'raw').glob('*.bin'))) == 64
    _equal_controls(first, hit)
    ContentStore(first.root/'raw').verify_all_shards()


@native
def test_qp_single_snapshot_and_pack_tamper(tmp_path, monkeypatch):
    from hefra.stage1 import Stage1Error, consume_qp_plaintexts, verify_rns_artifact
    from hefra.stage1._cpp_stage1 import verify_qp_store
    from hefra.stage2._native_params import ParamPlanner
    from test_region_c2s_lowering import build_signed
    monkeypatch.setenv('HEFRA_PACK_THRESHOLD', '1')
    a = build_signed(tmp_path)
    planner = ParamPlanner(a, 8, 'pt', tmp_path/'s2')
    opened = []
    original = os.open

    def count(path, *args, **kwargs):
        if str(path).endswith('.pack'):
            opened.append(path)
        return original(path, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(os, 'open', count)
        verify_rns_artifact(a.root, allow_research=True)
        assert not opened
        planner.stage_qp_plaintexts()
        assert len(opened) == 1
    assert len(planner._qp) == 158
    assert not list(planner._spool().directory.iterdir())
    ref = next(r for r in a.manifest['pt_blobs'] if r['pt_id'].startswith('c2s1_'))
    path, off, _ = ContentStore(a.root/'pt').open_range(ref['sha256'], ref['byte_len'])
    path.chmod(0o600)
    with path.open('r+b') as f:
        f.seek(off)
        byte = f.read(1)[0]
        f.seek(off)
        f.write(bytes([byte ^ 1]))
    # Gate 1B remains stat-only, but neither external consumer trusts the
    # index or a prior successful verification. The staged copy is independent.
    light = verify_rns_artifact(a.root, allow_research=True)
    with pytest.raises(Stage1Error, match='QP PT payload'):
        verify_qp_store(light)
    with pytest.raises(Stage1Error, match='QP PT payload'):
        list(consume_qp_plaintexts(light))
    snapshot = planner._qp[ref['pt_id']][-1]
    assert _hash(snapshot.read_bytes()) == ref['sha256']
    planner.publish()
    assert snapshot.spool.file.closed


@native
def test_1000_weights_trace_and_serialize(tmp_path, monkeypatch):
    from hefra.stage1 import native as stage
    graph, ctx = _weights(1000)
    results, times = [], []

    def timed(fn):
        def measure(*args, **kw):
            start = perf_counter()
            result = fn(*args, **kw)
            times.append(perf_counter()-start)
            return result
        return measure

    monkeypatch.setattr(graph, 'trace', timed(graph.trace))
    monkeypatch.setattr(stage, 'serialize_stage1_artifact', timed(stage.serialize_stage1_artifact))
    for threshold in ('off', '1'):
        monkeypatch.setenv('HEFRA_PACK_THRESHOLD', threshold)
        artifact = stage.compile_stage1(graph, tmp_path/threshold, context=ctx)
        results.append(artifact)
        raw = artifact.root/'raw'
        print(f'1000 raw threshold={threshold}: trace={times[-2]:.6f}s serialize={times[-1]:.6f}s '
              f'total={sum(times[-2:]):.6f}s files={len(list(raw.iterdir()))}')
    loose, packed = results
    _equal_controls(loose, packed)
    assert len(list((loose.root/'raw').glob('*.bin'))) == 1000
    assert sorted(os.listdir(packed.root/'raw')) == ['pack-index.json', 'shard-000.pack']
    ContentStore(packed.root/'raw').verify_all_shards()


@pytest.fixture(params=['signed512-d3', 'many'])
def pair(request, tmp_path, monkeypatch):
    from hefra.stage1 import compile_stage1
    from test_region_c2s_lowering import build_signed
    signed = request.param == 'signed512-d3'
    if not signed:
        graph, ctx = _weights(128)
    artifacts = []
    for mode in ('off', '1'):
        monkeypatch.setenv('HEFRA_PACK_THRESHOLD', mode)
        a = build_signed(tmp_path) if signed else compile_stage1(graph, tmp_path/mode, context=ctx)
        artifacts.append(a)
    _equal_controls(*artifacts)
    scope = 'pt' if signed else 'raw'
    loose, packed = (a.root/scope for a in artifacts)
    assert len(list(loose.glob('*.bin'))) >= 100
    assert sorted(os.listdir(packed)) == ['pack-index.json', 'shard-000.pack']
    print(request.param, 'root', artifacts[0].root_digest, 'loose', len(os.listdir(loose)),
          'packed', len(os.listdir(packed)), 'shard bytes', (packed/'shard-000.pack').stat().st_size)
    return signed, artifacts


@native
def test_cpu_outputs_and_low_fd_limit(tmp_path, pair):
    from benchmarks._ckks_client import CkksClient
    from benchmarks._single_track_driver import CPU_BUILTINS
    from hefra.stage1 import scale_from_bits
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    from test_m0_golden import U32, U64
    signed, artifacts = pair
    ctx, manifest = artifacts[0].context, artifacts[0].manifest
    fmt = U32 if signed else U64
    port, = manifest['interface']['inputs']
    out, = manifest['interface']['outputs']
    with closing(CkksClient(ctx, fmt, seed=17)) as client:
        ids, mounts = client.provision_evks(manifest['evks'], tmp_path/'evk', workers=1)
        cipher = client.encrypt([.125, -.25], port['basis'], scale_from_bits(port['scale_bits']))
    expected = None
    for route in (('pt',) if signed else ('raw', 'coeff', 'pt')):
        for i, a in enumerate(artifacts):
            store = tmp_path/f'{route}-{i}'
            path = compile_stage2_cpu(a, store.with_suffix('.hefra'), param_store_dir=store,
                                      evk_content_ids=ids, encode_route=route, allow_research=signed, residue_format=fmt)
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            try:
                if i:
                    resource.setrlimit(resource.RLIMIT_NOFILE, (min(soft, 64), hard))
                actual, _, stats = run_cpu_bundle(path, cipher, bundle_sha256=sha256(path.read_bytes()).digest(),
                                                  residue_format=fmt, allowlist=CPU_BUILTINS, mounts=mounts,
                                                  param_store_dir=store, allow_research=signed,
                                                  output_words=2*ctx.N*len(out['basis']) if signed else None)
            finally:
                resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
            assert not stats.live_allocations and not stats.validation_bytes_read
            if expected is None:
                expected = actual
            assert actual == expected
            if i and route == 'raw':
                # A caller can also supply a trusted packed CPU ParamStore.
                # The ABI receives the individual ranges, not whole shards.
                directory = store/'raw'
                with PackWriter(directory) as pack:
                    for blob in directory.glob('*.bin'):
                        pack.put_bytes(blob.read_bytes(), expected_sha256=blob.stem)
                        blob.unlink()
                mapped, _, stats = run_cpu_bundle(path, cipher, bundle_sha256=sha256(path.read_bytes()).digest(),
                                                  residue_format=fmt, allowlist=CPU_BUILTINS, param_store_dir=store)
                assert mapped == expected and not stats.validation_bytes_read


@native
@pytest.mark.skipif(not shutil.which(os.environ.get('HEFRA_NVCC', 'nvcc')), reason='requires offline nvcc')
def test_sm80_bundle_and_slab_bytes(tmp_path, pair):
    from hefra.stage2 import compile_stage2_cuda
    from test_cpp_s2_stage2 import _files
    from test_m0_golden import U32, U64
    from test_region_c2s_exec import _ids
    from test_stage2_cuda import TARGET
    from test_stage2_multigpu import _verify
    signed, artifacts = pair
    fmt = U32 if signed else U64
    results = []
    for i, artifact in enumerate(artifacts):
        root = tmp_path/f'cuda-{i}'
        root.mkdir()
        path = compile_stage2_cuda(artifact, root/'model.hefra', hw_query=TARGET[80], async_queues=True,
                                   cache_dir=tmp_path/'cache', allow_research=signed, evk_content_ids=_ids,
                                   param_store_dir=root/'params', encode_route='coeff', residue_format=fmt,
                                   pack_slabs=True, fuse_pointwise_nvptx=False)
        _verify(path.read_bytes(), fmt)
        results.append(_files(root))
    assert results[0] == results[1]


@native
def test_slab_env_and_default(tmp_path, monkeypatch):
    from hefra.stage2 import _native_params as params
    from test_cpp_s2_stage2 import _planner
    assert params.SLAB_MAX_BYTES == 128 << 20
    for mib, count in [('1', 2), ('2', 1)]:
        monkeypatch.setenv('HEFRA_SLAB_MAX_MIB', mib)
        p = _planner(tmp_path/mib)
        for i in range(2):
            data = bytes([i]) * (768 << 10)
            p._add('raw', _hash(data), len(data), {}, data)
        p.finalize_cuda([0, 1], 1, True)
        assert len(p.parameters) == count
        p.publish()
