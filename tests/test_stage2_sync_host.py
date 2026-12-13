"""Function-body, synchronous ciphertext imports; not the top-level f64 summary ABI.

HEFRA_TEST_NATIVE=1 exercises CPU AOT and offline failures. Live CUDA tests
use HEFRA_TEST_CUDA_STAGE2=1, HEFRA_RUNTIME_LIB and the existing exact-SM GPU fixture.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys

import pytest

from test_m0_golden import BUILTINS, U32, U64, _catalog
from test_stage2_cuda import GPU, TARGET, gpu
from test_stage2_external_cpu import _build_image as _build_cpu_dispatch
from test_stage2_external_cuda import ENTRY, NATIVE, _build_author_image, _read_bundle, _sidecar, _vm_calls

ROOT = Path(__file__).resolve().parents[1]
SYMBOL = 'ext_test_sync_unary'
# Pre-registration (unlike a bundled image) is restricted to selected
# extension prefixes in the CPU wheel. The default packaged profile includes
# hefra_host_summary; this test symbol is NOT the package's f64 implementation.
REGISTERED = 'ext_hefra_host_summary_test_sync_unary'
TRANSFERS = ('hal.rns_download.0', 'hal.rns_upload.0')
FLATTEN = 'hal.rns_flatten.0'  # terminal host result -> public flat residue vector


def _host_so(directory, *flags):
    cc = os.environ.get('CC', 'cc')
    baseline = {'x86_64': 'x86-64', 'aarch64': 'armv8-a'}.get(platform.machine())
    if sys.platform != 'linux' or not baseline or not shutil.which(cc):
        pytest.skip('requires a Linux baseline ELF64 C toolchain')
    directory.mkdir(parents=True, exist_ok=True)
    so = directory/'sync_host.so'
    subprocess.run([cc, '-std=c11', '-O2', '-shared', '-fPIC', '-fvisibility=hidden', '-Wl,-z,defs',
                    f'-march={baseline}', *flags, '-I', ROOT/'runtime/include', ROOT/'tests/fixtures/sync_host_unary.c',
                    '-o', so], check=True)
    return so


def _stage1(path, fmt, *, mixed):
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import CryptoContext, CustomCall, CustomContract, CustomRegistry, compile_stage1

    ctx = CryptoContext(*_catalog(fmt), 'dual' if fmt == U32 else 'single', 'test-only-ternary')
    contract = CustomContract('test.sync_unary@1')

    @fhe_func(logN=3, input_bounds={'x': .5})
    def graph(x: fhe.Ciphertext):
        y = x + x if mixed else x
        for i in range(2):
            y = fhe.custom_call(contract.semantic_id, y, params={'variant': i})
        return y + x if mixed else y

    registry = CustomRegistry([CustomCall(contract, 'B')])
    with pytest.warns(UserWarning, match='Unknown'):
        artifact = compile_stage1(graph, path, context=ctx, custom_calls=registry, allow_research=True)
    assert artifact.module.operation.verify() and artifact.manifest['numerical_status'] == 'Unknown'
    return (contract.semantic_id, contract.sha256), 2 * ctx.N * len(ctx.basis_at_level[-1])


def _binding(call, fmt, image=None, symbol=SYMBOL, **changes):
    from hefra.stage2 import SyncHostFunction
    port, = call.inputs
    assert call.outputs == (port,) and port['kind'] == 'rns.ct'
    basis = tuple(port['basis'])
    spec = dict(symbol=symbol, residue_format=fmt, basis=basis, shape=(port['ncomp'], len(basis), call.ring_degree))
    if image is not None:
        spec.update(image=image, entry='run')
    return SyncHostFunction(**(spec | changes))


def _compile(s1, bundle, key, selector, *, fmt=U64, sm=None, **opts):
    from hefra.stage2 import compile_stage2_cpu, compile_stage2_cuda
    options = dict(kernel_bindings={key: selector}, allow_research=True, residue_format=fmt, cache_dir=s1.parent/'cache')
    if sm is None:
        return compile_stage2_cpu(s1, bundle, **(options | opts))
    return compile_stage2_cuda(s1, bundle, **(options | {'hw_query': TARGET[sm]} | opts))


def _inspect(bundle, backend, fmt, symbol, *, host_sites=2, device_ops=True, image=None):
    _, toc, section, plan = _read_bundle(bundle)
    meta = plan['metadata']
    assert (meta['resources']['device_kind'], meta['residue_format'], meta['numerical_status']) == (backend, fmt, 'Unknown')
    assert int(meta['feature_bits']) == (1 << 2) | (fmt == U32)
    imports = section(meta['imports_id'], 'IMPORTS')
    calls = [name for name, _ in _vm_calls(section(meta['vm_code_id'], 'VM_CODE'), imports)]
    if symbol:
        # Fresh device data must be downloaded before the first call. A
        # producer on the host feeds the next host site directly, with one
        # upload for the downstream device op (flatten instead at return).
        start = calls.index(TRANSFERS[0])
        boundary = [TRANSFERS[0], *([symbol]*host_sites), TRANSFERS[1] if device_ops else FLATTEN]
        assert calls[start:start+len(boundary)] == boundary and calls.count(symbol) == host_sites
        if device_ops:
            assert any(name.startswith('hal.dispatch') for name in calls[:start])
            assert any(name.startswith('hal.dispatch') for name in calls[start+len(boundary):])
    else:
        assert SYMBOL not in calls and not any(name.startswith('hal.rns_') for name in calls)
    host_images = [r for r in toc.values() if r['kind'] == 'HOST_ELF']
    if image:
        row, = host_images
        assert row['sha256'] == sha256(image.read_bytes()).hexdigest()
        assert meta['host_imports'] == [{'import': symbol, 'entry': 'run', 'image_id': row['id']}]
    else:
        assert not host_images and not meta.get('host_imports')
    if not device_ops:
        assert plan.get('dispatch_sites', 0) == 0
        assert not any(r['kind'] in ('CPU_ELF', 'CUDA_CUBIN') for r in toc.values())
    else:
        assert plan['dispatch_sites'] > 0


# No selector, .s1, image path, preregistration, or test module in a normal
# serving process. The global registry is initially empty for our symbol.
_SERVE = '''\
from hefra.stage2 import run_cpu_bundle, run_cuda_bundle
policy = dict(bundle_sha256=bytes.fromhex(req['approval']), residue_format=req['format'],
              allow_research=True, allowlist=tuple(req['allowlist']))
if req['uuid'] is None:
    result, host, stats = run_cpu_bundle(req['bundle'], req['words'], **policy)
    assert host is None
else:
    result, stats = run_cuda_bundle(req['bundle'], req['words'], cuda_uuid=bytes.fromhex(req['uuid']), **policy)
    if req['host_call'] and stats.dispatch_submissions:
        # Mixed plans transfer both public input/output and the extra whole
        # ciphertext crossing each direction at the host/device boundary.
        size = len(req['words']) * (4 if req['format'] == 'canonical_u32_le' else 8)
        assert stats.h2d_bytes >= 2*size and stats.d2h_bytes >= 2*size
print(json.dumps([result, stats.invocations_completed, stats.dispatch_submissions]))
'''
_REGISTER = '''\
import ctypes as ct, os
from hefra.stage2._native_runtime import _library
lib = _library() if req['uuid'] is None else _library(os.environ['HEFRA_RUNTIME_LIB'])
fixture = ct.CDLL(req['fixture'])
reg = fixture.test_register
reg.argtypes, reg.restype = [ct.c_void_p, ct.c_char_p, ct.c_int], ct.c_char_p
err = reg(lib.hefra_register_host_fn, req['symbol'].encode(), req['wrong_signature'])
assert err is None, err
'''


def _serve(path, words, fmt, trace, *, symbol=None, uuid=None, register=None, wrong_signature=False, error=None):
    from hefra.stage2 import CUDA_ASYNC_BUILTINS
    allow = (*BUILTINS, *CUDA_ASYNC_BUILTINS, *TRANSFERS, FLATTEN, *((symbol,) if symbol else ()))
    req = dict(approval=sha256(path.read_bytes()).hexdigest(), format=fmt, allowlist=allow, bundle=path.name,
               uuid=uuid.hex() if uuid else None, words=words, host_call=symbol is not None)
    setup = ''
    if register:
        req.update(fixture=str(register), symbol=symbol, wrong_signature=wrong_signature)
        setup = _REGISTER
    child = subprocess.run([sys.executable, '-c', 'import sys, json\nreq = json.load(sys.stdin)\n' + setup + _SERVE],
                           cwd=path.parent, env=dict(os.environ, HEFRA_TEST_SYNC_TRACE=str(trace)),
                           input=json.dumps(req), capture_output=True, text=True, timeout=180)
    if error:
        assert child.returncode != 0 and error in child.stderr, child.stderr
        return
    assert child.returncode == 0, child.stderr
    out, invocations, dispatches = json.loads(child.stdout)
    assert invocations == 1
    return out, dispatches


def _check_trace(trace, fmt, first, calls=2):
    # Exactly one append per actual host invocation. A second call on the
    # original x (or a stale GPU span) cannot produce this two-record trace.
    wire = struct.Struct(f'<{len(first)}' + ('Q' if fmt == U64 else 'I'))
    assert trace.read_bytes() == b''.join(wire.pack(*(x+i for x in first)) for i in range(calls))


def _compare(tmp_path, gpu=None):
    from hefra.stage2 import CpuKernel, CudaKernel
    author, deploy = tmp_path/'author', tmp_path/'serve'
    deploy.mkdir()
    s1, trace = author/'model.s1', tmp_path/'input-trace'
    key, n = _stage1(s1, U64, mixed=True)
    so = _host_so(author)
    cpu = author/'dispatch'/'kernel.so'
    _build_cpu_dispatch(cpu, multiplier=1, addend=1)
    cpu_kernel = CpuKernel(cpu, 'run')
    targets = [('cpu', None, None, cpu_kernel)]
    if gpu:
        sm, uuid = gpu
        sidecar = _sidecar(author/'cuda', U64, 2)
        cubin = sidecar.parent/'transform.cubin'
        _build_author_image(cubin, sm)
        targets.append(('cuda', sm, uuid, CudaKernel(cubin, ENTRY, sidecar, ((n+31)//32, 1, 1), (n, 1))))

    programs = []
    for backend, sm, uuid, kernel in targets:
        for label, host_sites in [('device', ()), ('host', (0, 1)), ('device-then-host', (1,))]:
            seen = []
            def select(call, target):
                assert target.backend == backend and (call.semantic_id, call.contract_sha256) == key
                seen.append(call.params['variant'])
                return _binding(call, U64, so) if call.params['variant'] in host_sites else kernel
            path = _compile(s1, deploy/f'{backend}-{label}.hefra', key, select, sm=sm)
            assert seen == [0, 1]
            _inspect(path, backend, U64, SYMBOL if host_sites else None, host_sites=len(host_sites),
                     image=so if host_sites else None)
            programs.append((path, uuid, host_sites))
    # No lucky path reload or discovery of the CUBIN, host DSO, Stage 1
    # artifact or compiler cache, even for a CUDA Plan calling CPU-native code.
    shutil.rmtree(author)
    assert set(deploy.iterdir()) == {path for path, _, _ in programs}
    words = [(1 << 33) + i for i in range(n)]
    expected = [3*x + 2 for x in words]
    for path, uuid, host_sites in programs:
        out, dispatches = _serve(path, words, U64, trace, symbol=SYMBOL if host_sites else None, uuid=uuid)
        assert out == expected and dispatches > 0
        if not host_sites:
            assert not trace.exists()
        else:
            _check_trace(trace, U64, [2*x + host_sites[0] for x in words], calls=len(host_sites))
            trace.unlink()


@NATIVE
def test_linked_cpu_sync_host(tmp_path):
    _compare(tmp_path)


@GPU
def test_linked_cuda_sync_host(tmp_path, gpu):
    # Both plan backends and all call-site selections use the identical .s1.
    _compare(tmp_path, gpu)


@pytest.mark.parametrize('backend', [pytest.param('cpu', marks=NATIVE), pytest.param('cuda', marks=GPU)])
@pytest.mark.parametrize('mixed', [True, False], ids=['device-host-chain-device', 'no-device-kernels'])
def test_preregistered_sync_host(tmp_path, request, backend, mixed):
    sm, uuid = request.getfixturevalue('gpu') if backend == 'cuda' else (None, None)
    s1 = tmp_path/'model.s1'
    key, n = _stage1(s1, U32, mixed=mixed)
    so = _host_so(tmp_path/'fixture', '-DTEST_REGISTERED')
    path = _compile(s1, tmp_path/'model.hefra', key, lambda c, t: _binding(c, U32, symbol=REGISTERED), fmt=U32, sm=sm)
    _inspect(path, backend, U32, REGISTERED, device_ops=mixed)
    trace = tmp_path/'input-trace'
    words = [(1 << 16) + i for i in range(n)]
    opts = dict(symbol=REGISTERED, uuid=uuid)
    _serve(path, words, U32, trace, error='unregistered', **opts)
    _serve(path, words, U32, trace, register=so, wrong_signature=True, error='signature', **opts)
    assert not trace.exists()
    out, dispatches = _serve(path, words, U32, trace, register=so, **opts)
    assert out == [(3*x if mixed else x) + 2 for x in words] and bool(dispatches) == mixed
    _check_trace(trace, U32, [2*x if mixed else x for x in words])


@NATIVE
def test_host_only_aot_without_device_images(tmp_path):
    # Even the plain native CI job can verify CUDA's no-device-kernel path:
    # there is no CUDA SDK input and the only image in either plan is HOST_ELF.
    author, deploy = tmp_path/'author', tmp_path/'deploy'
    deploy.mkdir()
    s1 = author/'model.s1'
    key, n = _stage1(s1, U32, mixed=False)
    so = _host_so(author, '-DEXPORT_DTYPE=HEFRA_DTYPE_U32')
    for backend, sm in [('cpu', None), ('cuda', 70)]:
        path = _compile(s1, deploy/f'{backend}.hefra', key, lambda c, t: _binding(c, U32, so), fmt=U32, sm=sm)
        _inspect(path, backend, U32, SYMBOL, image=so, device_ops=False)
    shutil.rmtree(author)
    words, trace = list(range(n)), tmp_path/'input-trace'
    out, dispatches = _serve(deploy/'cpu.hefra', words, U32, trace, symbol=SYMBOL)
    assert out == [x+2 for x in words] and dispatches == 0
    _check_trace(trace, U32, words)


@NATIVE
def test_host_contract_selection_errors(tmp_path):
    s1, denied = tmp_path/'model.s1', tmp_path/'denied.hefra'
    key, _ = _stage1(s1, U64, mixed=False)
    for field, change, match in [
        ('residue_format', lambda p: U32, 'format|dtype'),
        ('basis', lambda p: tuple(reversed(p['basis'])), 'basis'),
        ('shape', lambda p: (len(p['basis']), p['ncomp'], 8), 'shape|layout'),
        ('symbol', lambda p: 'hal.upload', 'symbol|name|prefix|reserved'),
    ]:
        def select(c, t):
            return _binding(c, U64, **{field: change(c.inputs[0])})
        with pytest.raises(ValueError, match=f'(?i){match}'):
            _compile(s1, denied, key, select)
        assert not denied.exists()
    def never(c, t):
        pytest.fail('unbound or unauthorized selector was evaluated')
    for changes, match in [({'allow_research': False}, 'research'), ({'kernel_bindings': {}}, 'binding|selector')]:
        with pytest.raises(ValueError, match=f'(?i){match}'):
            _compile(s1, denied, key, never, **changes)
        assert not denied.exists()
    cpu_so = tmp_path/'cpu'/'kernel.so'
    _build_cpu_dispatch(cpu_so, multiplier=1, addend=0)
    with pytest.raises(ValueError, match='(?i)host.*query|query.*host'):
        _compile(s1, denied, key, lambda c, t: _binding(c, U64, cpu_so))
    assert not denied.exists()
    # An explicit request for a device outside this plan is an error, never
    # converted to a host import even if another site selected one.
    from hefra.stage2 import CudaKernel
    from _cuda_fixtures import cubin_fixture
    sidecar = _sidecar(tmp_path/'cuda', U64, 0)
    cubin = sidecar.parent/'external_cuda_unary.cu.cubin'
    cubin.write_bytes(cubin_fixture(70, 7, [(ENTRY, 2)]))
    def wrong_device(c, t):
        return (_binding(c, U64) if not c.params['variant'] else
                CudaKernel(cubin, ENTRY, sidecar, (1, 1, 1), device='gpu1'))
    with pytest.raises(ValueError, match='gpu1'):
        _compile(s1, denied, key, wrong_device, sm=70)
    assert not denied.exists()
    with pytest.raises(ValueError, match='(?i)rank|shard|single.device|mesh|domain'):
        _compile(s1, denied, key, lambda c, t: _binding(c, U64), sm=70, hw_query=ROOT/'targets/4x_v100_pcie.toml')
    assert not denied.exists()


@NATIVE
def test_host_fanout_then_level_drop(tmp_path, monkeypatch):
    """One host definition is used by BOTH domains. A later call has a different shape."""
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import CryptoContext, CustomCall, CustomContract, CustomRegistry, Profile, compile_stage1
    from hefra.stage2 import run_cpu_bundle

    ctx = CryptoContext(*_catalog(U64), 'single', 'test-only-ternary')
    contract = CustomContract('test.sync_levels@1')
    key = contract.semantic_id, contract.sha256

    @fhe_func(logN=3, input_bounds={'x': .5})
    def graph(x: fhe.Ciphertext):
        y = fhe.custom_call(contract.semantic_id, x)
        z = fhe.custom_call(contract.semantic_id, y)
        return fhe.custom_call(contract.semantic_id, fhe.mod_drop(y + z, 0))

    s1, output = tmp_path/'levels.s1', tmp_path/'levels.hefra'
    with pytest.warns(UserWarning, match='Unknown'):
        compile_stage1(graph, s1, context=ctx, custom_calls=CustomRegistry([CustomCall(contract, 'B')]),
                       profile=Profile(bottom_scale=4096., b_min=0., drift_band=8.), allow_research=True)
    image = _host_so(tmp_path/'author')
    def select(call, target):
        return _binding(call, U64, image, symbol=SYMBOL + str(len(call.inputs[0]['basis'])))
    _compile(s1, output, key, select)
    _, _, section, plan = _read_bundle(output)
    meta = plan['metadata']
    calls = [name for name, _ in _vm_calls(section(meta['vm_code_id'], 'VM_CODE'), section(meta['imports_id'], 'IMPORTS'))]
    assert calls.count('hal.rns_download.0') == 1 and calls.count('hal.rns_upload.0') == 2
    assert calls.count('hal.rns_download.1') == 1 and 'hal.rns_upload.1' not in calls
    assert calls[-2:] == [SYMBOL+'1', 'hal.rns_flatten.1']
    trace = tmp_path/'trace'
    monkeypatch.setenv('HEFRA_TEST_SYNC_TRACE', str(trace))
    x = list(range(48))
    reduced = [2*v+3 for v in (*x[:8], *x[24:32])]
    allow = (*BUILTINS, *TRANSFERS, 'hal.rns_download.1', 'hal.rns_flatten.1', SYMBOL+'3', SYMBOL+'1')
    out, _, _ = run_cpu_bundle(output, x, residue_format=U64, output_words=16, allowlist=allow,
                               bundle_sha256=sha256(output.read_bytes()).digest(), allow_research=True)
    assert out == [v+1 for v in reduced]
    assert trace.read_bytes() == struct.pack('<112Q', *x, *(v+1 for v in x), *reduced)


@NATIVE
@pytest.mark.parametrize('borrow', [False, True])
def test_pure_host_ordered_results(tmp_path, monkeypatch, borrow):
    """No HDS1: both the intermediate and final host definition must reach the public export."""
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import CryptoContext, CustomCall, CustomContract, CustomRegistry, compile_stage1
    from hefra.stage2 import run_cpu_bundle
    from test_stage2_sync_host_buffers import _image, runner

    ctx = CryptoContext(*_catalog(U64), 'single', 'test-only-ternary')
    contract = CustomContract('test.ordered_host@1')

    @fhe_func(logN=3, input_bounds={'x': .5})
    def graph(x: fhe.Ciphertext):
        y = fhe.custom_call(contract.semantic_id, x)
        z = fhe.custom_call(contract.semantic_id, y)
        return z, y, x, z

    s1, trace = tmp_path/'model.s1', tmp_path/'trace'
    with pytest.warns(UserWarning, match='Unknown'):
        compile_stage1(graph, s1, context=ctx, custom_calls=CustomRegistry([CustomCall(contract, 'B')]),
                       allow_research=True)
    image = _image(tmp_path/'buffer.so', U64) if borrow else _host_so(tmp_path)
    path = _compile(s1, tmp_path/'model.hefra', (contract.semantic_id, contract.sha256),
                    lambda call, _: _binding(call, U64, image))
    _, _, section, plan = _read_bundle(path)
    meta = plan['metadata']
    assert 'dispatch_table_id' not in meta and not meta['exec_meta_ids']
    assert len(meta['resources']['output_spans']) == 4
    calls = [op for op, _ in _vm_calls(section(meta['vm_code_id'], 'VM_CODE'), section(meta['imports_id'], 'IMPORTS'))]
    assert calls[-1] == 'hal.download_results' and calls.count(SYMBOL) == 2
    assert calls.count(TRANSFERS[0]) == (0 if borrow else 1)
    assert calls.count(TRANSFERS[1]) == (0 if borrow else 2)
    monkeypatch.setenv(runner.TRACE if borrow else 'HEFRA_TEST_SYNC_TRACE', str(trace))
    x = list(range(48))
    def apply(v):
        return [a + (v[(i//24)*24 + (i+8)%24] if borrow else 1) for i, a in enumerate(v)]
    y = apply(x)
    z = apply(y)
    allow = (*BUILTINS, SYMBOL) if borrow else (*BUILTINS, SYMBOL, *TRANSFERS)
    out, _, stats = run_cpu_bundle(path, x, residue_format=U64, allowlist=allow, allow_research=True,
                                   bundle_sha256=sha256(path.read_bytes()).digest())
    assert out == (z, y, x, z) and out[0] is not out[3]
    assert not stats.dispatch_submissions and not stats.live_allocations
    if borrow:
        runner.check_trace(trace, {'moduli': _catalog(U64)[1]}, [bytes(16)], [x, y])
    else:
        assert trace.read_bytes() == struct.pack('<96Q', *x, *y)


@NATIVE
def test_host_session_contract_and_policy(tmp_path, monkeypatch):
    from hefra.stage2 import run_cpu_bundle
    author = tmp_path/'author'
    s1 = author/'model.s1'
    key, n = _stage1(s1, U64, mixed=True)
    so = _host_so(author)
    trace, path = tmp_path/'input-trace', tmp_path/'model.hefra'
    monkeypatch.setenv('HEFRA_TEST_SYNC_TRACE', str(trace))
    _compile(s1, path, key, lambda c, t: _binding(c, U64, so))
    words = list(range(n))
    opts = dict(allow_research=True, allowlist=(*BUILTINS, *TRANSFERS, SYMBOL),
                bundle_sha256=sha256(path.read_bytes()).digest(), residue_format=U64)
    for changes, match in [({'allow_research': False}, 'feature|research'), ({'bundle_sha256': bytes(32)}, 'SHA|digest'),
                           ({'allowlist': (*BUILTINS, *TRANSFERS)}, 'allow|unauthor'),
                           ({'allowlist': (*BUILTINS, TRANSFERS[1], SYMBOL)}, 'allow|unauthor')]:
        with pytest.raises((ValueError, RuntimeError), match=f'(?i){match}'):
            run_cpu_bundle(path, words, **(opts | changes))
        assert not trace.exists()
    # A real host query, but no such entry: the deployed loader must check
    # the query itself without invoking the function or consulting the registry.
    mismatch = _host_so(author/'u32', '-DEXPORT_DTYPE=HEFRA_DTYPE_U32')
    for image, entry in [(so, 'absent'), (mismatch, 'run')]:
        bad = _compile(s1, tmp_path/'bad.hefra', key, lambda c, t: _binding(c, U64, image, entry=entry))
        with pytest.raises(RuntimeError, match='(?i)hefra_session_open.*(export|entry|dtype|format)'):
            run_cpu_bundle(bad, words, **(opts | {'bundle_sha256': sha256(bad.read_bytes()).digest()}))
        assert not trace.exists()
    for fault, match in [('borrowed', 'allocat|fresh|contract'), ('shape', 'output view contract'), ('dtype', 'output view contract')]:
        monkeypatch.setenv('HEFRA_TEST_SYNC_FAULT', fault)
        with pytest.raises(RuntimeError, match=f'hefra_session_invoke.*({match})'):
            run_cpu_bundle(path, words, **opts)
        _check_trace(trace, U64, [2*x for x in words], calls=1)  # no second call on an invalid result
        trace.unlink()
