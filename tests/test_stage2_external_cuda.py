"""Trusted AOT selectors -> standalone exact-SM CUDA bundles. Never launch a structural ELF."""
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess

import pytest

from _cuda_fixtures import cubin_fixture
from test_m0_golden import BUILTINS, U32, U64, _catalog
from test_stage2_cuda import GPU, TARGET, _hck, _vm_functions, gpu
from test_stage2_multigpu import _mesh

NATIVE = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
ENTRY = 'transform'
# Same export name in three different images. Calls 0, 3 and 4 select the
# same CUBIN via different file paths; only call-site data varies.
IMAGE = (0, 1, 2, 0, 0)
GRIDS = ((2, 1, 1), (1, 2, 3), (4, 1, 1), (3, 1, 2), (2, 1, 1))
SHARED = (0, 0, 0, 96, 0)
CONSTANTS = ((0x123456789abcdef0,), (), (21, 22, 23, 24), (0x23456789abcdef01,), (0xfedcba9876543210,))


def _stage1(path, fmt=U64, *, needs_evk=False, calls=1, mixed=False, one_limb=False, drop_after_add=False):
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import (CryptoContext, CustomCall, CustomContract, CustomRegistry,
                                     EVKRequirement, Profile, compile_stage1)

    fields = _catalog(fmt)
    if one_limb:
        assert fmt == U64  # dual-prime contexts need at least two bottom primes
        n, q, p, _, _ = fields
        fields = n, q[:1], p, (q[:1],), (q[:1],)
    ctx = CryptoContext(*fields, 'dual' if fmt == U32 else 'single', 'test-only-ternary')
    contract = CustomContract('test.cuda_unary@1', required_evks=(EVKRequirement(0, 'rot', -1),) if needs_evk else ())

    @fhe_func(logN=3, input_bounds={'x': .5})
    def graph(x: fhe.Ciphertext):
        y = fhe.mod_drop(x + x, 0) if drop_after_add else x
        for i in range(calls):
            y = fhe.custom_call(contract.semantic_id, y, params={'variant': i})
        return y + x if mixed else y

    registry = CustomRegistry([CustomCall(contract, 'B')])
    with pytest.warns(UserWarning, match='Unknown'):
        options = {'profile': Profile(bottom_scale=4096., b_min=0., drift_band=8.)} if drop_after_add else {}
        artifact = compile_stage1(graph, path, context=ctx, custom_calls=registry, allow_research=True, **options)
    assert artifact.module.operation.verify() and artifact.manifest['numerical_status'] == 'Unknown'
    return (contract.semantic_id, contract.sha256), 2 * ctx.N * len(ctx.basis_at_level[-1])


def _sidecar(directory, fmt, constants, **changes):
    kernel = dict(entry_name=ENTRY, binding_count=2, constant_count=constants, binding_access=['RO', 'RW'],
                  binding_format=[fmt] * 2, binding_min_align=[4 if fmt == U32 else 8] * 2,
                  fixed_block_dim=[32, 1, 1], max_dynamic_shared_bytes=0, in_place_pairs=[])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/'external_cuda_unary.meta.json'
    path.write_text(json.dumps(dict(schema_version=1, source='external_cuda_unary.cu', kernels=[kernel | changes])))
    return path


def _verify(data, features):
    """The wheel's CPU runtime can verify CUDA metadata without loading any image."""
    from hefra.stage2 import _native_runtime as rt
    lib, handle = rt._library(), rt._Handle()
    try:
        status = lib.hefra_bundle_verify(rt._byte_ptr(data), len(data), features, ct.byref(handle))
        rt._check(status, 'hefra_bundle_verify')
        assert handle
    finally:
        if handle:
            lib.hefra_bundle_destroy(handle)


def _vm_calls(code, him):
    """Read the exported function's actual import calls and integer arguments."""
    assert him[:4] == b'HIM1'
    imports, pos = [], 5
    for _ in range(him[4]):
        n = him[pos]
        name = him[pos+1:pos+1+n].decode('ascii')
        ni, nr, oi, rr = him[pos+1+n:pos+5+n]
        imports.append((name, ni, ni+nr+oi+rr))
        pos += 5+n+nr+rr
        for _ in range(nr+rr):
            pos += 2 + 8*him[pos+1]
    assert pos == len(him)
    functions, _ = _vm_functions(code)
    (sig, body), = [(sig, body) for exported, sig, body in functions if exported]
    pc, regs, calls = 0, {}, []
    while pc < len(body):
        if body[pc] == 1:  # CONST_I64; packed constant slots are raw u64s
            regs[body[pc+1]], = struct.unpack_from('<Q', body, pc+2)
            pc += 10
        elif body[pc] == 15:  # CALL_IMPORT
            name, ni, n = imports[body[pc+1]]
            calls.append((name, tuple(regs[r] for r in body[pc+2:pc+2+ni])))
            pc += 2+n
        elif body[pc] == 9:  # RELEASE
            pc += 2
        else:
            assert body[pc] == 16 and pc+1+sum(sig[2:]) == len(body)  # RETURN result views
            break
    return calls


def _read_bundle(bundle):
    from hefra.stage2 import inspect_bundle
    report = inspect_bundle(bundle)
    data = bundle.read_bytes()
    toc = {row['id']: row for row in report['toc']}

    def section(i, kind):
        row = toc[i]
        assert row['kind'] == kind
        return data[row['offset']:row['offset']+row['length']]

    plan, = report['plans'].values()
    return data, toc, section, plan


def _check_bundle(bundle, sm, fmt, nwords, images):
    data, toc, section, plan = _read_bundle(bundle)
    meta = plan['metadata']
    dual = int(fmt == U32)
    width = 4 if dual else 8
    features = (1 << 2) | dual
    assert (int(meta['feature_bits']), meta['numerical_status'], meta['residue_format']) == (features, 'Unknown', fmt)
    _verify(data, features)
    with pytest.raises(RuntimeError, match='disabled metadata feature'):
        _verify(data, dual)
    if dual:
        with pytest.raises(RuntimeError, match='disabled metadata feature'):
            _verify(data, 1 << 2)  # research permission doesn't authorize dual primes
    res = meta['resources']
    assert (res['device_kind'], res['target_sm'], res['queue_count']) == ('cuda', sm, 1)
    assert plan['logical_ranks'] == [0] and plan['param_index'] is None
    assert [s['kind'] for s in toc.values()].count('CUDA_CUBIN') == len(images)
    assert not any(s['kind'] == 'CPU_ELF' for s in toc.values())

    by_eid = {}
    for eid in meta['exec_meta_ids']:
        exe = plan['executables'][str(eid)]
        idx = images.index(section(exe['image_id'], 'CUDA_CUBIN'))  # exact original bytes
        count = len(CONSTANTS[IMAGE.index(idx)])
        k, = _hck(section(exe['cuda_meta_id'], 'RODATA'), sm)
        assert k == dict(name=ENTRY, access=(0, 1), formats=((1 if dual else 2),)*2, aligns=(width, width),
                         constants=count, block=(32, 1, 1), shared=128 if idx == 0 else 0, aliases=[])
        by_eid[eid] = idx
    assert sorted(by_eid.values()) == list(range(len(images)))

    hds = section(meta['dispatch_table_id'], 'RODATA')
    assert struct.unpack_from('<4sIIIQ', hds) == (b'HDS1', 2, 0, len(IMAGE), 0)
    assert (plan['dispatch_version'], plan['dispatch_sites'], plan['dispatch_descriptors'],
            plan['dispatch_bytes']) == (2, len(IMAGE), len(IMAGE), len(hds))
    pos, size = 24, nwords * width
    for i, idx in enumerate(IMAGE):
        eid, ordinal, rank, queue, gx, gy, gz, bx, by, bz, shared, nc, nb, flags = struct.unpack_from('<14I', hds, pos)
        assert (by_eid[eid], ordinal, rank, queue, flags) == (idx, 0, 0, 0, 0)
        assert (gx, gy, gz) == GRIDS[i]
        assert (bx, by, bz, shared, nc, nb) == (32, 1, 1, SHARED[i], len(CONSTANTS[i]), 2)
        pos += 56
        offsets = []
        for _ in range(nb):
            root, f, off, length, base, stride, ci, reserved = struct.unpack_from('<IIQQQQII', hds, pos)
            pos += 48
            assert (root, f, length, base, stride, ci, reserved) == (0, 1 if dual else 2, size, size, 0, 0, 0)
            assert off % width == 0 and off+size <= int(res['arena_bytes'])
            offsets.append(off)
        assert abs(offsets[1]-offsets[0]) >= size  # output cannot overwrite its RO operand
        n = hds[pos]
        assert hds[pos+1:pos+1+n].decode('ascii') == ENTRY
        pos += n+1
    assert pos == len(hds)
    calls = _vm_calls(section(meta['vm_code_id'], 'VM_CODE'), section(meta['imports_id'], 'IMPORTS'))
    dispatches = [c for c in calls if c[0].startswith('hal.dispatch')]
    assert dispatches == [(f'hal.dispatch_c{len(cs)}' if cs else 'hal.dispatch', (i, *cs)) for i, cs in enumerate(CONSTANTS)]


@NATIVE
@pytest.mark.parametrize('sm,fmt', [(80, U64), (70, U32)])
def test_offline_external_cuda(tmp_path, monkeypatch, sm, fmt):
    from hefra.stage2 import native
    from hefra.stage2.native import CudaKernel, compile_stage2_cuda
    author = tmp_path/'author'
    s1 = author/'program.s1'
    key, words = _stage1(s1, fmt, calls=len(IMAGE))
    images, pairs = [], []
    for i, cs in enumerate(CONSTANTS[:3]):
        sidecar = _sidecar(author/str(i), fmt, len(cs), max_dynamic_shared_bytes=128 if i == 0 else 0)
        image = sidecar.parent/'external_cuda_unary.cu.cubin'
        images.append(cubin_fixture(sm, 7, [(ENTRY, 2+len(cs))]))
        image.write_bytes(images[-1])
        pairs.append((image, sidecar))
    twin = author/'copied.cubin'
    shutil.copyfile(pairs[0][0], twin)
    calls = []

    def select(call, target):
        assert (call.semantic_id, call.contract_sha256) == key
        assert (target.backend, target.sm, target.devices) == ('cuda', sm, ('gpu0',))
        port, = call.inputs
        assert call.outputs == (port,) and port['kind'] == 'rns.ct'
        assert call.ring_degree == 8 and call.ring_degree * len(port['basis']) * port['ncomp'] == words
        variant = call.params['variant']
        calls.append(variant)
        image, sidecar = pairs[IMAGE[variant]]
        return CudaKernel(image=twin if variant >= 3 else image, entry=ENTRY, sidecar=sidecar,
                          grid=GRIDS[variant], constants=CONSTANTS[variant], shared_bytes=SHARED[variant])

    monkeypatch.setattr(native, '_static_cuda', lambda *args: pytest.fail('pure external compilation invoked nvcc SDK'))
    bundle = compile_stage2_cuda(s1, tmp_path/'deploy.hefra', hw_query=TARGET[sm], residue_format=fmt,
                                 allow_research=True, kernel_bindings={key: select})  # no kernel_dir or nvcc
    assert calls == list(range(len(IMAGE)))
    shutil.rmtree(author)  # inspect and native verify with only the bundle available
    _check_bundle(bundle, sm, fmt, words, images)


@NATIVE
@pytest.mark.parametrize('case,match', [
    ('sm', '(?i)SM'), ('format', '(?i)format'), ('packed', '(?i)parameter|slot'), ('access', '(?i)RO|RW|access'),
    ('shared', '(?i)shared'), ('entry', '(?i)entry|export'), ('research', '(?i)research|opt-in'),
    ('key', '(?i)binding|selector'), ('evk', '(?i)EVK|ciphertext'),
])
def test_external_cuda_rejections(tmp_path, case, match):
    from hefra.stage2.native import CudaKernel, compile_stage2_cuda
    s1 = tmp_path/'program.s1'
    key, _ = _stage1(s1, needs_evk=case == 'evk')
    sidecar = _sidecar(tmp_path, U32 if case == 'format' else U64, 0,
                       **({'binding_access': ['RW', 'RO']} if case == 'access' else {}))
    image = tmp_path/'external_cuda_unary.cu.cubin'
    image.write_bytes(cubin_fixture(70 if case == 'sm' else 80, 7, [(ENTRY, 3 if case == 'packed' else 2)]))

    def select(call, target):
        assert case not in ('research', 'key', 'evk'), 'selector called for unapproved or unsupported import'
        return CudaKernel(image=image, entry='absent' if case == 'entry' else ENTRY, sidecar=sidecar,
                          grid=(1, 1, 1), shared_bytes=1 if case == 'shared' else 0)

    path = tmp_path/'denied.hefra'
    with pytest.raises(ValueError, match=match):
        compile_stage2_cuda(s1, path, hw_query=TARGET[80],
                            residue_format=U64, kernel_bindings={(key[0], '0'*64) if case == 'key' else key: select},
                            async_queues=case == 'async', allow_research=case != 'research')
    assert not path.exists()


@NATIVE
def test_external_cuda_async_single_gpu(tmp_path):
    """Opt-in async queues on one GPU: the G=1 ranked planner takes external sites (HDS1 v3)."""
    from hefra.stage2 import inspect_bundle
    from hefra.stage2.native import CudaKernel, compile_stage2_cuda
    s1 = tmp_path/'program.s1'
    key, _ = _stage1(s1, calls=2)  # external only: no static library, no nvcc
    sidecar = _sidecar(tmp_path, U64, 0)
    image = tmp_path/'external_cuda_unary.cu.cubin'
    image.write_bytes(cubin_fixture(80, 7, [(ENTRY, 2)]))

    def select(call, target):
        return CudaKernel(image=image, entry=ENTRY, sidecar=sidecar, grid=(1, 1, 1))

    queued = compile_stage2_cuda(s1, tmp_path/'queued.hefra', hw_query=TARGET[80], allow_research=True,
                                 kernel_bindings={key: select}, async_queues=True)
    single = compile_stage2_cuda(s1, tmp_path/'single.hefra', hw_query=TARGET[80], allow_research=True,
                                 kernel_bindings={key: select})
    (q,), (s,) = (inspect_bundle(b)['plans'].values() for b in (queued, single))
    assert q['metadata']['resources']['queue_count'] == 3 and s['metadata']['resources']['queue_count'] == 1


def _ordered_mesh(directory):
    # Rank 0 owns the only working limb, regardless of its logical device ID.
    path = directory/'reordered.toml'
    path.write_text(_mesh(2, 'p2p').read_text().replace('["gpu0", "gpu1"]', '["gpu1", "gpu0"]'))
    return path


@NATIVE
@pytest.mark.parametrize('one_limb', [False, True], ids=['split-input', 'wrong-device'])
def test_rank_local_external_cuda_rejections(tmp_path, one_limb):
    from hefra.stage2.native import CudaKernel, compile_stage2_cuda
    s1 = tmp_path/'program.s1'
    # On a single limb the first call is legal. Its image and launch spec
    # must not mask the second call's request for a different device.
    last_site = 1 if one_limb else 0
    key, _ = _stage1(s1, one_limb=one_limb, calls=last_site+1)
    sidecar = _sidecar(tmp_path, U64, 0)
    image = tmp_path/'external_cuda_unary.cu.cubin'
    image.write_bytes(cubin_fixture(70, 7, [(ENTRY, 2)]))  # valid ABI and exact SM; only placement fails

    def select(call, target):
        assert target.devices == ('gpu1', 'gpu0')
        assert len(call.inputs[0]['basis']) == (1 if one_limb else 3)
        device = target.devices[call.params['variant']]
        return CudaKernel(image=image, entry=ENTRY, sidecar=sidecar, grid=(1, 1, 1), device=device)

    path = tmp_path/'denied.hefra'
    with pytest.raises(ValueError) as exc:
        compile_stage2_cuda(s1, path, hw_query=_ordered_mesh(tmp_path), allow_research=True,
                            kernel_bindings={key: select})
    diagnostic = str(exc.value)
    assert key[0] in diagnostic and 'input[0]' in diagnostic
    assert f'site {last_site}' in diagnostic and ('gpu1', 'gpu0')[last_site] in diagnostic
    assert not path.exists()


def _check_rank_local_bundle(bundle, image, words):
    data, toc, section, plan = _read_bundle(bundle)
    meta = plan['metadata']
    assert (plan['logical_ranks'], plan['transport']) == ([0, 1], 'p2p')
    assert (plan['collective_format'], plan['collective_groups']) == (None, 0)
    assert 'collective_table_id' not in meta and plan['param_index'] is None
    assert (int(meta['feature_bits']), meta['numerical_status']) == (1 << 2, 'Unknown')
    _verify(data, 1 << 2)
    with pytest.raises(RuntimeError, match='disabled metadata feature'):
        _verify(data, 0)

    eid, = meta['exec_meta_ids']
    exe = plan['executables'][str(eid)]
    assert [s['kind'] for s in toc.values()].count('CUDA_CUBIN') == 1
    assert section(exe['image_id'], 'CUDA_CUBIN') == image
    k, = _hck(section(exe['cuda_meta_id'], 'RODATA'), 70)
    assert (k['name'], k['access'], k['formats'], k['constants'], k['aliases']) == (ENTRY, (0, 1), (2, 2), 2, [])

    hds = section(meta['dispatch_table_id'], 'RODATA')
    # The two launches have distinct bindings and static deltas. Indexing cannot save bytes.
    assert struct.unpack_from('<4sIIIQ', hds) == (b'HDS1', 3, 0, 2, 0)
    assert (plan['dispatch_version'], plan['dispatch_sites'], plan['dispatch_descriptors'],
            plan['dispatch_bytes']) == (3, 2, 2, len(hds))
    pos, previous_result = 24, None
    size = words * 8
    for delta in (1, 2):
        # Executable ID, image-local export, rank, queue; then launch and static ABI
        assert struct.unpack_from('<14I', hds, pos) == (eid, 0, 0, 0, 1, 1, 1, 32, 1, 1, 0, 2, 2, 2)
        pos += 56
        offsets = []
        for _ in range(2):
            root, fmt, offset, length, base, stride, ci, reserved = struct.unpack_from('<IIQQQQII', hds, pos)
            assert (root, fmt, length, base, stride, ci, reserved) == (0, 2, size, size, 0, 0, 0)
            offsets.append(offset)
            pos += 48
        src, dst = offsets
        assert abs(src - dst) >= size  # separate whole-CT RO/RW spans on the owner
        if previous_result is not None:
            assert src == previous_result  # consumer binds producer directly, no copy
        previous_result = dst
        n = hds[pos]
        assert hds[pos+1:pos+1+n].decode('ascii') == ENTRY
        pos += 1+n
        assert struct.unpack_from('<2Q', hds, pos) == (words, delta)
        pos += 16
    assert pos == len(hds)

    calls = _vm_calls(section(meta['vm_code_id'], 'VM_CODE'), section(meta['imports_id'], 'IMPORTS'))
    assert not {'hal.collective_async', 'hal.copy_rank', 'hal.copy'} & {name for name, _ in calls}
    assert sorted(args[0] for name, args in calls if name == 'hal.upload_rank') == [0, 1]
    assert [name for name, _ in calls if name.startswith('hal.download')] == ['hal.download_results']
    assert meta['resources']['output_spans'] == [dict(rank=0, offset=str(previous_result), byte_length=str(size))]
    sites = []
    for name, args in calls:
        if name == 'hal.dispatch_range_async':
            sites.extend(range(args[0], args[0]+args[1]))
        elif name == 'hal.dispatch_async':
            sites.append(args[0])
    assert sites == [0, 1]


def _v100_pair():
    from hefra.stage2._native_runtime import _discover_cuda_uuids
    try:
        return _discover_cuda_uuids(70, 2)
    except RuntimeError as error:
        if 'visible CUDA device(s)' not in str(error):
            raise
        pytest.skip(str(error))


@pytest.mark.parametrize('live', [pytest.param(False, marks=NATIVE, id='offline'),
                                  pytest.param(True, marks=GPU, id='live-sm70')])
def test_rank_local_external_cuda(tmp_path, monkeypatch, live):
    """Live mode: set HEFRA_TEST_CUDA_STAGE2=1, expose two V100s, and point
    HEFRA_RUNTIME_LIB at the standalone CUDA runtime. HEFRA_NVCC/HEFRA_PTXAS
    choose the exact-SM toolchain; offline mode uses no CUDA tools or driver.
    """
    from hefra.stage2 import native
    from hefra.stage2.native import CudaKernel, compile_stage2_cuda
    if live:
        uuids = _v100_pair()
    author = tmp_path/'author'
    s1 = author/'program.s1'
    key, words = _stage1(s1, calls=2, one_limb=True)
    assert words == 16  # 2 components x 1 active limb x 8 coefficients
    sidecar = _sidecar(author, U64, 2)
    image = author/'external_cuda_unary.cu.cubin'
    if live:
        _build_author_image(image, 70)
    else:
        image.write_bytes(cubin_fixture(70, 7, [(ENTRY, 4)]))
    image_bytes = image.read_bytes()
    seen = []

    def select(call, target):
        assert (target.backend, target.sm, target.device, target.devices) == ('cuda', 70, 'gpu1', ('gpu1', 'gpu0'))
        assert call.inputs == call.outputs and len(call.inputs[0]['basis']) == 1
        variant = call.params['variant']
        seen.append(variant)
        # The first site defaults to target.device; the second requests that ID explicitly.
        return CudaKernel(image=image, entry=ENTRY, sidecar=sidecar, grid=(1, 1, 1), constants=(words, variant+1),
                          device='gpu1' if variant else None)

    monkeypatch.setattr(native, '_static_cuda', lambda *args: pytest.fail('rank-local graph requested static SDK'))
    bundle = compile_stage2_cuda(s1, tmp_path/'model.hefra', hw_query=_ordered_mesh(tmp_path), allow_research=True,
                                 kernel_bindings={key: select})
    assert seen == [0, 1]
    shutil.rmtree(author)
    _check_rank_local_bundle(bundle, image_bytes, words)
    if live:
        from hefra.stage2.native import CUDA_ASYNC_BUILTINS, run_multigpu_bundle
        # No permission for collectives or device-to-device copies. N cannot
        # be inferred from a built-in modulus initializer in an author-only graph.
        policy = dict(cuda_uuids=uuids, bundle_sha256=sha256(bundle.read_bytes()).digest(), poly_degree=8,
                      allowlist=tuple(op for op in CUDA_ASYNC_BUILTINS if op != 'hal.copy_rank'), residue_format=U64)
        inputs = list(range(words))
        out, stats = run_multigpu_bundle(bundle, inputs, allow_research=True, **policy)
        assert out == [x + 3 for x in inputs]
        assert (stats.rank_count, stats.dispatch_submissions, stats.invocations_completed) == (2, 2, 1)
        assert stats.collective_local_d2d_bytes == stats.collective_p2p_bytes == stats.collective_cpu_copy_bytes == 0
        assert stats.collective_h2d_bytes == stats.collective_d2h_bytes == 0


@GPU
def test_rank_local_after_distributed_add(tmp_path):
    """Both ranks compute x+x; an explicit level drop makes the call's input local."""
    from hefra.stage2 import CudaKernel, CUDA_ASYNC_BUILTINS, compile_stage2_cuda, run_multigpu_bundle
    uuids = _v100_pair()
    author = tmp_path/'author'
    key, words = _stage1(author/'model.s1', drop_after_add=True)
    sidecar = _sidecar(author, U64, 2)
    image = author/'transform.cubin'
    _build_author_image(image, 70)
    def select(call, target):
        assert len(call.inputs[0]['basis']) == 1 and len(target.devices) == 2
        return CudaKernel(image, ENTRY, sidecar, (1, 1, 1), (16, 3))
    path = compile_stage2_cuda(author/'model.s1', tmp_path/'model.hefra', hw_query=_ordered_mesh(tmp_path),
                               kernel_bindings={key: select}, allow_research=True)
    shutil.rmtree(author)
    x = list(range(words))
    y, stats = run_multigpu_bundle(path, x, cuda_uuids=uuids, output_words=16, allow_research=True,
                                   allowlist=CUDA_ASYNC_BUILTINS, residue_format=U64,
                                   bundle_sha256=sha256(path.read_bytes()).digest())
    assert y == [2*w+3 for w in (*x[:8], *x[words//2:words//2+8])]
    assert (stats.rank_count, stats.invocations_completed, stats.collective_p2p_bytes) == (2, 1, 0)


def _build_author_image(image, sm):
    """Only for opted-in live cases: assemble real code for this exact SM."""
    source = Path(__file__).parent/'fixtures/external_cuda_unary.cu'
    nvcc = os.environ.get('HEFRA_NVCC', 'nvcc')
    if assembler := os.environ.get('HEFRA_PTXAS'):
        # Some older nvcc-bundled assemblers generate incorrect ELF links.
        ptx = image.with_suffix('.ptx')
        subprocess.run([nvcc, '--ptx', f'-arch=compute_{sm}', '-O3', source, '-o', ptx], check=True)
        subprocess.run([assembler, f'-arch=sm_{sm}', '-O3', ptx, '-o', image], check=True)
    else:
        subprocess.run([nvcc, '--cubin', f'-arch=sm_{sm}', '-O3', source, '-o', image], check=True)


@GPU
@pytest.mark.parametrize('mixed', [False, True], ids=['external-only', 'with-builtin-add'])
def test_external_cuda_exact_sm_execution(tmp_path, gpu, mixed):
    """Runs only on an explicitly enabled supported device using a real author-built CUBIN."""
    from hefra.stage2.native import CudaKernel, compile_stage2_cuda, run_cuda_bundle
    sm, uuid = gpu
    author = tmp_path/'author'
    s1 = author/'program.s1'
    key, words = _stage1(s1, calls=2, mixed=mixed)
    sidecar = _sidecar(author, U64, 2)
    image = author/'external_cuda_unary.cu.cubin'
    _build_author_image(image, sm)

    def select(call, target):
        return CudaKernel(image=image, entry=ENTRY, sidecar=sidecar, grid=((words+31)//32, 1, 1),
                          constants=(words, call.params['variant']+1))

    path = compile_stage2_cuda(s1, tmp_path/'model.hefra', hw_query=TARGET[sm], allow_research=True,
                               residue_format=U64, kernel_bindings={key: select})
    shutil.rmtree(author)
    inputs = list(range(words))
    policy = dict(cuda_uuid=uuid, bundle_sha256=sha256(path.read_bytes()).digest(),
                  residue_format=U64, allowlist=BUILTINS)
    with pytest.raises((RuntimeError, ValueError), match=r'(?i)research|feature|hefra_bundle_verify'):
        run_cuda_bundle(path, inputs, **policy)
    result, stats = run_cuda_bundle(path, inputs, allow_research=True, **policy)
    assert result == [x+3 + (x if mixed else 0) for x in inputs]
    assert (stats.dispatch_submissions > 2) if mixed else (stats.dispatch_submissions == 2)
