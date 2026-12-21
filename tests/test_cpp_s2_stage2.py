"""Stage 2 coefficient batches, bounded QP -> slab packing and CUDA byte parity."""
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
import shutil
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from hefra._native import offline
from hefra._native.compile_limits import CompileLimits
from hefra._native.compiler_abi import CompilerNativeError, CompilerStatus
from hefra.cache import ContentStore

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
Q = (12289, 40961, 65537)
P = (469762049, 998244353)
N = 64


def _planner(root, width=4, route='coeff', *, publish=True, **options):
    from hefra.stage1 import CryptoContext
    from hefra.stage2._native_params import ParamPlanner
    ctx = CryptoContext(N, Q, P, (Q[:1], Q[:2], Q), (Q[:2], Q[2:]), security_profile='test-only-ternary')
    artifact = SimpleNamespace(context=ctx, root=root/'graph.s1', manifest={'crypto_context': ctx.to_dict()})
    return ParamPlanner(artifact, width, route, root/'params' if publish else None, **options)


def _encode(planner, name, values, scale=2.**30, basis=Q):
    raw = np.asarray(values, dtype='<f8').tobytes()
    key = ContentStore(planner.artifact.root/'raw').put_bytes(raw)
    attrs = {k: SimpleNamespace(value=v) for k, v in dict(raw_id=name, byte_len=len(raw), sha256=key).items()}
    owner = SimpleNamespace(operation=SimpleNamespace(name='rns.raw_ref', attributes=attrs))
    result = SimpleNamespace(type=dict(scale=scale, basis=basis))
    return SimpleNamespace(operation=SimpleNamespace(name='rns.encode_ckks', operands=[SimpleNamespace(owner=owner)],
                                                      results=[result]))


@pytest.mark.parametrize('backend', ['python', 'native', 'shadow'])
@pytest.mark.parametrize('mode', ['memory', 'spool', 'planning'])
def test_coeff_batch(tmp_path, monkeypatch, backend, mode):
    from hefra.stage2 import _native_params as params
    monkeypatch.setattr(params, 'inspect_type', lambda t: t)
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', backend)
    monkeypatch.setattr(params, '_CUDA_SPOOL_BYTES', 3*N*8 + (mode == 'memory'))
    planner = _planner(tmp_path, route={'pt': 'pt', 'raw': 'raw'}, prefer_coeff=True, publish=mode != 'planning')
    raw = _encode(planner, 'raw', [.125])
    wide = _encode(planner, 'pt', [1.]*32, 2.**63)
    zero = _encode(planner, 'zero', [1.e-20])
    a = _encode(planner, 'a', [.75, -.25])
    other_level = _encode(planner, 'a', [.75, -.25], basis=Q[:1])
    b = _encode(planner, 'a', [.75, -.25], 2.**31)
    ops = [raw, zero, a, wide, a, other_level, b]
    calls = []
    run = offline.run_batch

    def capture(tasks, **options):
        calls.append(len(tasks))
        assert all(t.kind == 'coeff' and t.q == Q[:1] for t in tasks)
        assert bool(options['outputs']) == (mode == 'spool')
        return run(tasks, **options)

    monkeypatch.setattr(offline, 'run_batch', capture)
    planner.preencode_coeffs(ops)
    planner.preencode_coeffs(reversed(ops))
    assert calls == ([] if backend == 'python' else [3])
    assert not planner.parameters and len(planner._encodes) == 3
    assert (planner._coeff_encoder is not None) == (backend == 'shadow')
    assert [planner.encodes_zero(op) for op in ops] == [False, True, False, False, False, False, False]
    assert planner._constant(raw)[0] == 'raw'
    assert planner._constant(wide)[0] == 'pt'  # The same value cannot use an i64 transfer.
    for op in (zero, a, b):
        _, _, _, path, pt = planner._constant_spec(op)
        data = params.encode_constant(path.read_bytes(), pt['scale'], Q, planner.ctx, 4, 'coeff')
        route, digest, size, _, source = planner._constant(op)
        assert (route, digest, size) == ('coeff', sha256(data).hexdigest(), N*8)
        assert isinstance(source, Path if mode == 'spool' else bytes)
        assert (source.read_bytes() if mode == 'spool' else source) == data
    assert planner.encode(b) == ('coeff', 0)
    assert planner.encode(a) == planner.encode(other_level) == ('coeff', 1)
    assert planner.parameters[0]['descriptor'] != planner.parameters[1]['descriptor']
    first, second = (planner._constant(op)[-1] for op in (a, b))
    want = b''.join(x.read_bytes() if isinstance(x, Path) else x for x in (first, second))
    order, _ = planner.finalize_cuda([1, 0], 1, True)
    assert order == {1: 0, 0: 0} and planner.parameters[0]['key'] == sha256(want).hexdigest()
    planner.publish()
    assert planner._slab_tmp is None
    if mode == 'planning':
        assert not (tmp_path/'params').exists()
    else:
        slab, = (tmp_path/'params/raw').glob('*.bin')
        assert slab.read_bytes() == want


@pytest.mark.parametrize('field', ['data', 'is_zero', 'sha256'])
def test_coeff_shadow_mismatch(tmp_path, monkeypatch, field):
    from hefra.stage2 import _native_params as params
    monkeypatch.setattr(params, 'inspect_type', lambda t: t)
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'shadow')
    planner = _planner(tmp_path)
    run = offline.run_batch

    def corrupt(*args, **kwargs):
        row, = run(*args, **kwargs)
        return replace(row, **{field: {'data': bytes(row.size), 'is_zero': True, 'sha256': '0'*64}[field]}),

    monkeypatch.setattr(offline, 'run_batch', corrupt)
    with pytest.raises(AssertionError, match='shadow mismatch'):
        planner.preencode_coeffs([_encode(planner, 'a', [.5])])
    assert not planner.parameters and not planner._encodes


def test_coeff_rejections_and_exact_replay(tmp_path, monkeypatch):
    from hefra.stage2 import _native_params as params
    monkeypatch.setattr(params, 'inspect_type', lambda t: t)
    monkeypatch.setattr(params, '_CUDA_SPOOL_BYTES', 1)
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    planner = _planner(tmp_path)
    for x, message in [(1., 'exceeds signed i64'), (float('nan'), 'invalid CKKS')]:
        with pytest.raises(ValueError, match=message):
            planner.preencode_coeffs([_encode(planner, 'bad', [x]*32, 2.**63)])
    assert not list(planner._spool().directory.iterdir())
    op = _encode(planner, 'a', [.125])

    def fail(*args, **kw):
        raise CompilerNativeError(CompilerStatus.DIAGNOSTIC, 'Offline ordinal 0: ' + diagnostic)

    monkeypatch.setattr(offline, 'run_batch', fail)
    diagnostic = 'cannot write private offline output'
    with pytest.raises(ValueError, match='cannot write'):
        planner.preencode_coeffs([op])
    diagnostic = 'cannot certify CKKS rounding to signed i64'
    planner.preencode_coeffs([op])
    assert not planner.encodes_zero(op)
    corrupt = _encode(planner, 'b', [.25])
    path = planner._constant_spec(corrupt)[3]
    path.chmod(0o600)
    path.write_bytes(bytes(8))
    with pytest.raises(ValueError, match='Stage 1 digest'):
        planner.preencode_coeffs([corrupt])


def test_memory_and_fd_bounded_batches(tmp_path, monkeypatch):
    from hefra.stage2 import _native_params as params
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    monkeypatch.setattr(params, 'inspect_type', lambda t: t)
    monkeypatch.setattr(params.resource, 'getrlimit', lambda _: (8, 8))
    planner = _planner(tmp_path)
    planner._limits = CompileLimits(4, 1 << 16)
    ops = [_encode(planner, f'weight{i}', [i/16]) for i in range(11)]
    calls = []
    run = offline.run_batch

    def capture(tasks, **options):
        assert options['limits'] == planner._limits
        outputs = options['outputs']
        assert len(outputs) == len(tasks) <= 2
        calls.append(len(outputs))
        return run(tasks, **options)

    monkeypatch.setattr(offline, 'run_batch', capture)
    planner.preencode_coeffs(ops)
    assert sum(calls) == len(ops) and len(calls) > 1
    assert all(isinstance(record[-1], Path) for record in planner._encodes.values())
    assert all(p.suffix == '.bin' for p in planner._spool().directory.iterdir())
    planner.publish()
    assert planner._slab_tmp is None


def test_capacity_routing_does_not_read_raw_or_batch_pt(tmp_path, monkeypatch):
    from hefra.stage2 import _native_params as params
    monkeypatch.setattr(params, 'inspect_type', lambda t: t)
    planner = _planner(tmp_path, route='auto', slot_bytes=8*N)
    coeff = _encode(planner, 'c', [.25])
    pt = _encode(planner, 'p', [1.]*32, 2.**63, basis=Q[:1])
    planner.preencode_coeffs([coeff, pt])
    assert len(planner._encodes) == 1
    assert [planner._constant(op)[0] for op in (coeff, pt)] == ['coeff', 'pt']
    small = _planner(tmp_path, route='auto', slot_bytes=8)
    monkeypatch.setattr(small, '_raw_bytes', lambda *args: pytest.fail('read a raw-route operand'))
    small.preencode_coeffs([coeff])
    assert not small.encodes_zero(coeff) and not small._encodes


def _qp(planner, monkeypatch, *, invalid=None):
    from hefra import stage1
    basis = Q + P
    entries, snapshots = [], []
    for i in range(5):
        rows = np.array([[q-1-i]*N for q in basis], dtype='<u8')
        if invalid is not None and i == 1:
            rows[-1, -1] = invalid
        data = rows.tobytes()
        name = f'pt{5-i}'
        entries.append(dict(pt_id=name, port=dict(basis=basis, scale_bits='4090000000000000'),
                            sha256=sha256(data).hexdigest(), byte_len=len(data)))
        snapshots.append((name, data))
    planner.artifact.manifest['pt_blobs'] = entries
    monkeypatch.setattr(stage1, 'consume_qp_plaintexts', lambda a: iter(snapshots))
    return snapshots


@pytest.mark.parametrize('width', [4, 8])
def test_parallel_qp_rank_slices_and_mounts(tmp_path, monkeypatch, width):
    from hefra.stage2 import _native_params as params
    monkeypatch.setattr(params, '_CUDA_SPOOL_BYTES', 1)
    baseline = None
    for jobs in (1, 2, 4):
        planner = _planner(tmp_path/str(jobs), width, slot_bytes=N*width*5+64)
        planner._limits = CompileLimits(jobs, 1 << 20, min(2, jobs))
        inputs = _qp(planner, monkeypatch)
        planner.stage_qp_plaintexts()
        assert list(planner._qp) == [name for name, _ in inputs]
        items, expected = [], []
        for name, data in inputs:
            basis, scale, digest, key, path = planner._qp[name]
            rows = np.frombuffer(data, '<u8').reshape(5, N).astype(f'<u{width}')
            assert path.read_bytes() == rows.tobytes() and key == sha256(rows).hexdigest()
            assert digest == sha256(data).hexdigest()
            desc = dict(ordered_prime_ids=list(range(5)), scale_bits=scale)
            items.append(planner._add('pt', key, rows.nbytes, desc, path))
            expected.append(rows[[0, 3, 1, 4, 2]].tobytes())
        alias = planner._add('pt', key, rows.nbytes, dict(desc, scale_bits='4090000000000001'), path)
        raw = planner._add('raw', sha256(b'abc').hexdigest(), 3, {}, b'abc')
        order, slices = planner.finalize_cuda([raw, *reversed(items), alias, raw], 3, True)
        assert order[alias] == order[raw] == order[items[-1]] == 0
        assert slices[alias] == slices[items[-1]] == [(64, 2*N*width), (64+2*N*width, 2*N*width),
                                                       (64+4*N*width, N*width)]
        expected[-1] = b'abc' + bytes(61) + expected[-1]
        assert [src.read_bytes() for src in planner._sources.values()] == expected[::-1]
        planner.publish()
        state = order, slices, planner.parameters, planner._indices, _files(tmp_path/str(jobs)/'params')
        if baseline is None:
            baseline = state
        assert state == baseline


@pytest.mark.parametrize('invalid', [P[-1], (1 << 32) + 1, (1 << 64) - 1])
def test_qp_rejects_noncanonical(tmp_path, monkeypatch, invalid):
    planner = _planner(tmp_path)
    planner._limits = CompileLimits(4, 1 << 20)
    _qp(planner, monkeypatch, invalid=invalid)
    with pytest.raises(ValueError, match='noncanonical C2S QP residue'):
        planner.stage_qp_plaintexts()
    assert not planner._qp and not (tmp_path/'params/manifest.json').exists()


@pytest.mark.parametrize('phase', ['qp', 'slab'])
def test_earliest_error_wins(tmp_path, monkeypatch, phase):
    from hefra.stage2 import _native_params as params
    planner = _planner(tmp_path, 8, slot_bytes=64)
    planner._limits = CompileLimits(2, 1 << 20, 2)
    monkeypatch.setattr(params, '_CUDA_SPOOL_BYTES', 1)
    if phase == 'qp':
        snapshots = _qp(planner, monkeypatch)
        first = snapshots[0][1]
        run = planner.stage_qp_plaintexts
    else:
        first = bytes(64)
        for data in (first, bytes([1])*64):
            planner._add('coeff', sha256(data).hexdigest(), len(data), {}, data)
        evk = planner._add('evk', 'a'*64, 128, {'level': 1}, evk={})
        planner.parameters[evk]['_layouts'] = (params.EvkLayout(Q, (0,), ((0, 64, 0),), 64),)

        def run():
            planner.finalize_cuda([0, evk, 1], 1, True)
    later = Event()

    def fail(self, data, **options):
        if data == first:
            assert later.wait(5), 'workers did not overlap'
            raise ValueError('ordinal zero')
        later.set()
        raise ValueError('ordinal one')

    monkeypatch.setattr(ContentStore, 'put_bytes', fail)
    with pytest.raises(ValueError, match='ordinal zero'):
        run()
    assert not planner._qp and not planner._finalized and not (tmp_path/'params/manifest.json').exists()


def test_earlier_worker_error_precedes_later_snapshot_failure(tmp_path, monkeypatch):
    from hefra import stage1
    planner = _planner(tmp_path)
    planner._limits = CompileLimits(4, 1 << 20)
    snapshots = _qp(planner, monkeypatch, invalid=P[-1])

    def fail_read(artifact):
        yield from snapshots[:2]
        raise ValueError('later snapshot failed')

    monkeypatch.setattr(stage1, 'consume_qp_plaintexts', fail_read)
    with pytest.raises(ValueError, match='noncanonical C2S QP residue'):
        planner.stage_qp_plaintexts()
    assert not planner._qp


@pytest.mark.parametrize('delta', [0, -1, 1])
@pytest.mark.parametrize('cuda', [False, True])
def test_private_spool_corruption(tmp_path, monkeypatch, delta, cuda):
    from hefra.stage2 import _native_params as params
    monkeypatch.setattr(params, '_CUDA_SPOOL_BYTES', 1)
    monkeypatch.setattr(params, 'inspect_type', lambda t: t)
    planner = _planner(tmp_path)
    op = _encode(planner, 'a', [.75])
    planner.preencode_coeffs([op])
    _, index = planner.encode(op)
    path = planner._sources[index]
    path.chmod(0o600)
    path.write_bytes(bytes(N*8+delta))
    with pytest.raises(ValueError, match='length or digest'):
        if cuda:
            planner.finalize_cuda([index], 1, True)
        else:
            planner.publish()
    assert not (tmp_path/'params/manifest.json').exists()


def test_no_worker_fits(tmp_path, monkeypatch):
    planner = _planner(tmp_path)
    planner._limits = CompileLimits(4, 128)
    _qp(planner, monkeypatch)
    with pytest.raises(MemoryError, match='QP staging'):
        planner.stage_qp_plaintexts()
    data = bytes(256)
    planner._add('raw', sha256(data).hexdigest(), len(data), {}, data)
    with pytest.raises(MemoryError, match='CUDA parameter packing'):
        planner.finalize_cuda([0], 1, True)
    assert planner._slab_tmp is None


def _files(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}


def _many_encodes(root):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import CryptoContext, compile_stage1
    from test_cpu_multicore import _context
    from test_m0_golden import U64
    from test_stage1_native import _ops
    ctx = CryptoContext(*_context(512, U64), 'single', 'test-only-ternary')

    @fhe_func(logN=9, input_bounds={'x': .5})
    def model(x: fhe.Ciphertext):
        for i in range(40):
            x = fhe.add_plain(x, (i+1)/256)
        return fhe.add_plain(x, 1.e-20)  # nonzero compact slots, exactly zero after rounding

    artifact = compile_stage1(model, root/'many.s1', context=ctx)
    assert len(_ops(artifact.module, 'rns.encode_ckks')) == 41
    return artifact


@pytest.mark.skipif(not shutil.which(os.environ.get('HEFRA_NVCC', 'nvcc')), reason='requires real offline nvcc')
@pytest.mark.parametrize('signed', [True, False], ids=['signed512-d3', 'many-encodes'])
def test_cuda_bundle_and_every_slab(tmp_path, monkeypatch, signed):
    from hefra.stage2 import compile_stage2_cuda, _native_params as params
    from test_m0_golden import U32, U64
    from test_region_c2s_exec import _ids
    from test_region_c2s_lowering import build_signed
    from test_stage2_cuda import TARGET
    from test_stage2_multigpu import _verify
    artifact = build_signed(tmp_path) if signed else _many_encodes(tmp_path)
    assert artifact.module.operation.verify()
    fmt = U32 if signed else U64
    monkeypatch.setattr(params, 'SLAB_MAX_BYTES', 2 << 20 if signed else 4*512*8)
    monkeypatch.setattr(params, '_CUDA_SPOOL_BYTES', 32 << 10)
    calls = []
    run = offline.run_batch

    def capture(tasks, **kwargs):
        calls.append(len(tasks))
        return run(tasks, **kwargs)

    monkeypatch.setattr(offline, 'run_batch', capture)
    baseline = None
    for backend in ('python', 'native'):
        for jobs in (1, 2, 4):
            calls.clear()
            monkeypatch.setenv('HEFRA_COMPILER_BACKEND', backend)
            monkeypatch.setenv('HEFRA_JOBS', str(jobs))
            directory = tmp_path/f'{backend}-{jobs}'
            directory.mkdir()
            bundle = compile_stage2_cuda(artifact, directory/'model.hefra', hw_query=TARGET[80],
                                         allow_research=signed, evk_content_ids=_ids, param_store_dir=directory/'params',
                                         cache_dir=tmp_path/'cache', encode_route='coeff', pack_slabs=True,
                                         async_queues=True, residue_format=fmt, fuse_pointwise_nvptx=False)
            _verify(bundle.read_bytes(), fmt)
            files = _files(directory)
            slabs = [path for path in files if path.suffix == '.bin']
            assert len(slabs) > 1 and all(sha256(files[path]).hexdigest() == path.stem for path in slabs)
            if not signed:
                # The first native run fills the shared coeff cache. Later
                # processes/worker counts must not issue another encoder batch.
                assert calls == ([41] if backend == 'native' and jobs == 1 else [])
                assert sum(len(files[p]) for p in slabs) == 40*512*8
            if baseline is None:
                baseline = files
            assert files.keys() == baseline.keys()
            for path, data in files.items():
                assert sha256(data).digest() == sha256(baseline[path]).digest() and data == baseline[path], path
