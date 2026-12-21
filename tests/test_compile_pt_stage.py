"""Ordinary PT prefetch: only the verified Flow host can request conversions."""
from hashlib import sha256
import os
from threading import Barrier, Event, get_ident
from types import SimpleNamespace

import numpy as np
import pytest

from hefra._native.compile_limits import CompileLimits
from hefra.cache import ContentStore, PackWriter

pytestmark = pytest.mark.skipif(os.getenv('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')

N = 8
A, B, P = (97, 113), (97, 193), (241,)


def _data(value, width=8):
    return np.array([[1]*N, [value]*N], dtype=f'<u{width}').tobytes()


def _artifact(root, values, *, loose=(), rational=False):
    from hefra.stage1 import CryptoContext
    ctx = (CryptoContext(N, (97, 113, 193), P, (A, B), ((97, 113, 193),), 'rational', 'test-only-ternary')
           if rational else CryptoContext(N, A, P, (A,), (A,), security_profile='test-only-ternary'))
    with PackWriter(root/'pt') as pack:
        for data in values:
            pack.put_bytes(data)
    for data in loose:
        ContentStore(root/'pt').put_bytes(data)
    return SimpleNamespace(context=ctx, root=root, root_digest='0'*64, manifest=dict(
        crypto_context=ctx.to_dict(), version=1, imports=[], evks=[], host_pipeline=None, numerical_status='Unknown'))


def _flow(artifact, specs, *, dead=()):
    """A real host block. Equal-length bases need not have the same primes."""
    from hefra.mlir import dialect_module, ir
    from hefra.stage1._native_mlir import attr
    func, rns = dialect_module('func'), dialect_module('rns')
    module = ir.Module.create()
    module.operation.attributes['rns.crypto_context'] = attr(artifact.context.to_dict())
    ct = ir.Type.parse(f'!rns.ct<ctx=@ctx, keyset=@ks, basis=#rns.basis<ids={list(A)}>, '
                       'ncomp=2, domain=ntt, scale=1.0:f64>')
    refs = []
    with ir.InsertionPoint(module.body):
        block = func.FuncOp('host', ([ct], [ct])).add_entry_block()
    with ir.InsertionPoint(block):
        poly = ir.Type.parse(f'!rns.poly<ctx=@ctx, basis=#rns.basis<ids={list(A)}>, domain=ntt>')
        x, y = rns.ct_unpack([poly, poly], block.arguments[0])
        for i, (data, basis, scale) in enumerate(specs):
            port = f'ctx=@ctx, basis=#rns.basis<ids={list(basis)}>, domain=ntt'
            ty = ir.Type.parse(f'!rns.pt<{port}, scale={scale}.0:f64>')
            op = ir.Operation.create('rns.pt_ref', results=[ty], attributes={
                'pt_id': attr(f'pt{i}'), 'sha256': attr(sha256(data).hexdigest()), 'byte_len': attr(len(data))})
            refs.append(op)
            if i not in dead:
                item = rns.pt_unpack(ir.Type.parse(f'!rns.poly<{port}>'), op.result)
                if basis == A:
                    x = rns.poly_add(x, item)
        func.ReturnOp([rns.ct_pack(ct, [x, y])])
    assert module.operation.verify()
    return module, refs


@pytest.fixture(autouse=True)
def mlir_context():
    from hefra.mlir import create_context, ir
    with create_context(), ir.Location.unknown():
        yield


def _files(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}


def test_order_aliases_and_rank_layout(tmp_path, monkeypatch):
    from hefra.stage2 import _native_params as params
    a, b, dead, loose, same = (_data(2), _data(3), _data(128), _data(5), _data(6, 4))
    artifact = _artifact(tmp_path/'s1', [a, b, dead, same], loose=[loose], rational=True)
    flow, refs = _flow(artifact, [(b, A, 1), (a, A, 1), (a, A, 2), (a, B, 1), (a, A, 1),
                                  (dead, A, 1), (loose, A, 1), (same, A, 1)], dead={5})
    main, later = get_ident(), Event()
    read, append = params._NarrowPT.read, params._SnapshotSpool.append
    reads, writes = [], []

    def convert(source, **kwargs):
        assert get_ident() != main and kwargs['io_slots'] is not None
        if source.digest == sha256(b).hexdigest():
            assert later.wait(5), 'conversion workers did not overlap'
        data = read(source, **kwargs)
        reads.append((source.digest, source.basis))
        later.set()
        return data

    def write(spool, data, digest):
        assert get_ident() == main and sha256(data).hexdigest() == digest
        writes.append(data)
        return append(spool, data, digest)

    states = []
    for jobs in (1, 2):
        directory = tmp_path/str(jobs)
        planner = params.ParamPlanner(artifact, 4, 'pt', directory)
        planner._limits = CompileLimits(jobs, 1 << 20, 1)
        with monkeypatch.context() as guard:
            guard.setattr(params._NarrowPT, 'read', convert)
            guard.setattr(params._SnapshotSpool, 'append', write)
            planner.stage_packed_plaintexts(flow)
            planner.stage_packed_plaintexts(flow)
        assert not planner.parameters and not planner._indices and not planner._payloads
        if jobs == 1:
            assert not reads and not writes and not planner._narrowed
        else:
            assert writes == [_data(3, 4), _data(2, 4), _data(2, 4)]
            assert len(reads) == 3 and len(set(reads)) == 3 and reads[0][0] == sha256(a).hexdigest()
            # Stage 1 no longer supplies the checked, private u32 snapshots.
            _damage(planner, a)
        order = [planner.external(op) for i, op in enumerate(refs) if i != 5]
        assert order == [0, 1, 2, 3, 1, 4, 5]
        logical = planner.parameters
        assert logical[1]['descriptor']['scale_bits'] != logical[2]['descriptor']['scale_bits']
        assert logical[3]['descriptor']['ordered_prime_ids'] == [0, 2]
        mapping, slices = planner.finalize_cuda([2, 3, 4, 0, 1, 5, 0], 2, True)
        assert slices[2] == slices[3] == slices[1] and slices[2][0][0] == 0
        planner.publish()
        states.append((logical, mapping, slices, planner.parameters, _files(directory)))
    assert states[0] == states[1]


def _damage(planner, data):
    source = planner._ranges['pt'][sha256(data).hexdigest()]
    source.path.chmod(0o600)
    with source.path.open('r+b') as f:
        f.seek(source.offset)
        f.write(b'\0')  # Same length and still canonical, but different SHA.


@pytest.mark.parametrize('failure', ['digest', 'residue', 'write'])
def test_delayed_errors_and_per_reference_checks(tmp_path, monkeypatch, failure):
    from hefra.mlir import dialect_module, ir
    from hefra.stage1._native_mlir import attr
    from hefra.stage2 import _native_params as params
    # The same bytes are legal on B, but not on A. A digest-only conversion
    # cache would miss the noncanonical residue at the later reference.
    a, b = _data(128), _data(7)
    artifact = _artifact(tmp_path/'s1', [a, b], rational=True)
    flow, refs = _flow(artifact, [(a, B, 1), (b, A, 1), (a, A, 1)])
    planner = params.ParamPlanner(artifact, 4, 'pt', tmp_path/'out')
    planner._limits = CompileLimits(2, 1 << 20, 1)
    if failure == 'digest':
        _damage(planner, b)
    if failure == 'write':
        append = planner._snapshot

        def fail(data, digest):
            if data == _data(7, 4):
                raise OSError('snapshot failed')
            return append(data, digest)
        monkeypatch.setattr(planner, '_snapshot', fail)
    planner.stage_packed_plaintexts(flow)
    assert not planner.parameters and planner._narrowed
    evk = ir.Type.parse('!rns.evk<ctx=@ctx, keyset=@ks, kind=relin, src="s^2", dst="s", '
                        'basis=#rns.basis<ids=[97,113,241]>, active_digits=[0]>')
    key = dialect_module('rns').evk_ref(evk, 'earlier', 'relin', 's^2->s', [0],
                                         ir.Attribute.parse('#rns.basis<ids=[97,113,241]>'))
    with pytest.raises(ValueError, match='earlier: missing EVK'):
        planner.external(key.owner)
    assert planner.external(refs[0]) == 0
    # Even a prefetched source is not an authorization to skip _reference.
    refs[1].attributes['byte_len'] = attr(len(b)-8)
    with pytest.raises(ValueError, match='packed parameter length mismatch'):
        planner.external(refs[1])
    refs[1].attributes['byte_len'] = attr(len(b))
    if failure == 'residue':
        assert planner.external(refs[1]) == 1
        with pytest.raises(ValueError, match='noncanonical u64 residue'):
            planner.external(refs[2])
    elif failure == 'write':
        with pytest.raises(OSError, match='snapshot failed'):
            planner.external(refs[1])
    else:
        with pytest.raises(ValueError, match='immutable u64 source length or digest mismatch'):
            planner.external(refs[1])
    assert not (tmp_path/'out/manifest.json').exists()


def test_io_credit_does_not_serialize_either_digest(tmp_path, monkeypatch):
    from hefra.stage2 import _native_params as params
    data = [_data(4), _data(5)]
    artifact = _artifact(tmp_path/'s1', data)
    flow, refs = _flow(artifact, [(d, A, 1) for d in data])
    planner = params.ParamPlanner(artifact, 4, 'pt', None)
    planner._limits = CompileLimits(2, 1 << 20, io_depth=1)
    pair = Barrier(2, timeout=5)
    main = get_ident()

    class Hash:
        def __init__(self, payload=b''):
            assert get_ident() != main
            self.digest = sha256(payload)
            if payload:  # target SHA
                pair.wait()

        def update(self, row):
            pair.wait()  # source SHA
            self.digest.update(row)

        def hexdigest(self):
            return self.digest.hexdigest()

    with monkeypatch.context() as guard:
        guard.setattr(params, 'sha256', Hash)
        planner.stage_packed_plaintexts(flow)
    assert len(planner._narrowed) == 2 and [planner.external(op) for op in refs] == [0, 1]
    planner.publish()


def test_qp_handles_are_not_ordinary_conversions(tmp_path):
    from hefra.stage1 import scale_bits
    from hefra.stage2 import _native_params as params
    a, b, qp = _data(7), _data(8), _data(9) + bytes(N*8)
    artifact = _artifact(tmp_path/'s1', [a, b, qp])
    flow, refs = _flow(artifact, [(a, A, 1), (b, A, 1), (qp, A+P, 1), (a, A, 1)])
    planner = params.ParamPlanner(artifact, 4, 'pt', None)
    planner._limits = CompileLimits(2, 1 << 20)
    packed = _data(9, 4) + bytes(N*4)
    handle = A+P, scale_bits(1.), sha256(qp).hexdigest(), sha256(packed).hexdigest(), packed
    planner._qp.update(pt2=handle, pt3=handle)
    planner.stage_packed_plaintexts(flow)
    assert len(planner._narrowed) == 2
    assert planner.external(refs[2]) == 0 and planner._sources[0] is packed
    with pytest.raises(ValueError, match='C2S QP handle changed'):
        planner.external(refs[3])
    planner.publish()


def test_first_error_by_reference_not_worker_completion(tmp_path, monkeypatch):
    from hefra.stage2 import _native_params as params
    data = [_data(4), _data(5)]
    artifact = _artifact(tmp_path/'s1', data)
    flow, refs = _flow(artifact, [(d, A, 1) for d in data])
    planner = params.ParamPlanner(artifact, 4, 'pt', None)
    planner._limits = CompileLimits(2, 1 << 20)
    later = Event()

    def fail(source, **kwargs):
        if source.digest == sha256(data[0]).hexdigest():
            assert later.wait(5)
            raise ValueError('first reference')
        later.set()
        raise OSError('second reference')

    monkeypatch.setattr(params._NarrowPT, 'read', fail)
    planner.stage_packed_plaintexts(flow)
    assert later.is_set() and not planner.parameters
    with pytest.raises(ValueError, match='first reference'):
        planner.external(refs[0])


@pytest.mark.parametrize('reason', ['jobs', 'memory', 'retained', 'fd', 'u64', 'singleton', 'loose'])
def test_legacy_fallback(tmp_path, monkeypatch, reason):
    from hefra.stage2 import _native_params as params
    data = [_data(7), _data(8)]
    artifact = (_artifact(tmp_path/'s1', [], loose=data) if reason == 'loose' else _artifact(tmp_path/'s1', data))
    flow, refs = _flow(artifact, [(d, A, 1) for d in (data[:1] if reason == 'singleton' else data)])
    width = 8 if reason == 'u64' else 4
    planner = params.ParamPlanner(artifact, width, 'pt', None)
    planner._limits = CompileLimits(1 if reason == 'jobs' else 2, 1 << (12 if reason == 'memory' else 20))
    if reason == 'fd':
        monkeypatch.setattr(params.resource, 'getrlimit', lambda _: (8, 8))
    if reason == 'retained':
        planner._payloads['coeff'] = bytes((1 << 20)-4096)
    monkeypatch.setattr(params, '_ordered_map', lambda *a: pytest.fail('unexpected prefetch'))
    planner.stage_packed_plaintexts(flow)
    assert not planner._narrowed and planner._snapshots is None
    for i, op in enumerate(refs):
        assert planner.external(op) == i
        assert planner.parameters[i]['key'] == sha256(_data(7+i, width)).hexdigest()
    planner.publish()


def test_spool_damage_is_not_a_cache_hit(tmp_path):
    from hefra.stage2 import _native_params as params
    data = [_data(7), _data(8)]
    artifact = _artifact(tmp_path/'s1', data)
    flow, refs = _flow(artifact, [(d, A, 1) for d in data])
    planner = params.ParamPlanner(artifact, 4, 'pt', tmp_path/'out')
    planner._limits = CompileLimits(2, 1 << 20)
    planner.stage_packed_plaintexts(flow)
    planner.external(refs[0])
    os.ftruncate(planner._snapshots.file.fileno(), 1)
    with pytest.raises(ValueError, match='private parameter spool changed'):
        planner.publish()
    assert not (tmp_path/'out/manifest.json').exists()


@pytest.mark.parametrize('slab', [False, True])
def test_same_length_spool_change_with_matching_stamp(tmp_path, slab):
    from hefra.stage2 import _native_params as params
    data = [_data(7), _data(8)]
    artifact = _artifact(tmp_path/'s1', data)
    flow, refs = _flow(artifact, [(d, A, 1) for d in data])
    planner = params.ParamPlanner(artifact, 4, 'pt', tmp_path/'out')
    planner._limits = CompileLimits(2, 1 << 20)
    planner.stage_packed_plaintexts(flow)
    idx = planner.external(refs[1])
    span = planner._sources[idx]
    assert os.pwrite(span.spool.file.fileno(), _data(9, 4), span.offset) == span.size
    span.spool.stamp = span.spool.snapshot()  # simulate coarse filesystem timestamps
    with pytest.raises(ValueError, match='digest mismatch'):
        if slab:
            planner.finalize_cuda([idx], 1, True)
        else:
            planner.publish()
    assert not (tmp_path/'out/manifest.json').exists()


def test_compile_hook_after_provider_and_dce(tmp_path, monkeypatch):
    from hefra.stage2 import _native_params as params, native
    data = [_data(7), _data(8), _data(128)]
    artifact = _artifact(tmp_path/'s1', data)
    monkeypatch.setattr(native, 'verify_stage1_artifact', lambda *a, **kw: artifact)
    calls = []
    original = native.to_stream

    def provider(request):
        calls.append('provider')
        return {}

    def stream(flow, ctx, width, planner, *args, **kwargs):
        assert calls == ['provider'] and not planner.parameters and flow.operation.verify()
        assert len(planner._narrowed) == (2 if jobs == 2 else 0)
        calls.append('stream')
        return original(flow, ctx, width, planner, *args, **kwargs)

    monkeypatch.setattr(native, 'to_stream', stream)
    states = []
    for jobs in (1, 2):
        calls.clear()
        artifact.module, _ = _flow(artifact, [(d, A, 1) for d in data], dead={2})
        monkeypatch.setattr(params, 'read_compile_limits', lambda: CompileLimits(jobs, 1 << 20))
        store = tmp_path/str(jobs)
        path = native.compile_stage2_cpu(artifact.root, store.with_suffix('.hefra'), evk_content_ids=provider,
                                         param_store_dir=store, residue_format='canonical_u32_le')
        assert calls == ['provider', 'stream']
        states.append((path.read_bytes(), _files(store)))
    assert states[1] == states[0]


def test_shadow_stream_does_not_replay_parameter_work(tmp_path, monkeypatch):
    from hefra.mlir import ir
    from hefra.stage2 import _cpp_physical, _native_params as params, native
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'shadow')
    assert _cpp_physical.backend() == 'shadow'
    data = [_data(7), _data(8)]
    artifact = _artifact(tmp_path/'s1', data)
    flow, refs = _flow(artifact, [(d, A, 1) for d in data])
    flow.operation.attributes['flow.affinity'] = ir.Attribute.parse('#flow.device_affinity<@gpu0, [0]>')
    assert flow.operation.verify()
    planner = params.ParamPlanner(artifact, 4, 'pt', None)
    planner._limits = CompileLimits(2, 1 << 20)
    planner.stage_packed_plaintexts(flow)
    original, linked = planner.external, []

    def link(op):
        linked.append(op)
        return original(op)

    monkeypatch.setattr(planner, 'external', link)
    monkeypatch.setattr(params._NarrowPT, 'read', lambda *a, **kw: pytest.fail('narrowed twice'))
    stream = native.to_stream(flow, artifact.context, 4, planner, None, None, reusable_slots=True)
    assert stream.operation.verify() and linked == refs
    planner.publish()
