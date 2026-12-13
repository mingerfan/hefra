"""Borrowed CPU/CUDA buffers: CPU native tests and driver-free CUDA acceptance packs.

HEFRA_TEST_NATIVE=1 .venv/bin/python -m pytest tests/test_stage2_sync_host_buffers.py
HEFRA_TEST_NATIVE=1 .venv/bin/python tests/test_stage2_sync_host_buffers.py --export DIR --sm 70 --ranks 2
# Or --sm 80 --ranks 8. Use HEFRA_NVCC/HEFRA_PTXAS for a toolkit targeting the selected SM.
# Copy only trusted DIR and the CUDA runtime. No Python packages, compiler or author path:
python3 -IS DIR/_sync_host_buffers_runner.py --verify DIR --runtime-lib /absolute/libhefra_runtime.so

The default pack embeds every author image. --preregister adds a separate
registration case and its trusted registered.so, never used by the embedded cases.
--p2p adds a real rescale/broadcast before a callback (requires all-pair peer access).
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))  # oracle and the wide test catalog

import _sync_host_buffers_runner as runner
from test_m0_golden import BUILTINS, U32, U64, _catalog
from test_m2_multigpu_golden import _m2_target, _m2_wide_fields
from test_stage2_cuda import _vm_functions
from test_stage2_external_cuda import NATIVE, _read_bundle, _verify, _vm_calls
from test_stage2_multigpu import OFFLINE


def _toolkit():
    nvcc = shutil.which(os.getenv('HEFRA_NVCC', 'nvcc'))
    roots = [Path(nvcc).resolve().parent.parent] if nvcc else []
    roots.extend(Path(os.environ[k]) for k in ('CUDA_HOME', 'CUDA_PATH') if k in os.environ)
    roots.extend([Path('/usr/local/cuda'), Path('/opt/cuda')])
    for root in roots:
        for lib in ('lib64', 'lib', f'targets/{platform.machine()}-linux/lib'):
            stub = root / lib / 'stubs/libcuda.so'
            if (root / 'include/cuda.h').is_file() and stub.is_file():
                return ['-DTEST_CUDA', '-I', root / 'include', stub]
    raise FileNotFoundError('set CUDA_HOME to a toolkit with cuda.h and the libcuda.so driver stub')


def _image(path, fmt, *, cuda=False, bad_signature=False):
    baseline = {'x86_64': 'x86-64', 'aarch64': 'armv8-a'}[platform.machine()]
    flags = ['-DTEST_U32'] if fmt == U32 else []
    if bad_signature:
        flags.append('-DTEST_BAD_SIGNATURE')
    subprocess.run([os.getenv('CC', 'cc'), '-std=c11', '-shared', '-fPIC', '-fvisibility=hidden', '-O2',
                    f'-march={baseline}', '-Wl,-z,defs', '-I', ROOT / 'runtime/include', *flags,
                    ROOT / 'tests/fixtures/sync_host_buffers.c', *(_toolkit() if cuda else []), '-o', path], check=True)
    return path


def _stage1(s1, fmt, mixed, sites, *, wide=False, empty=False, rescale_ranks=0):
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import CryptoContext, CustomCall, CustomContract, CustomRegistry, Profile, compile_stage1

    fields = _m2_wide_fields(fmt, 8) if wide else _catalog(fmt)
    profile = Profile()
    if rescale_ranks:
        from benchmarks._native_dsl_engine import _ntt_primes
        # L=G+2 -> G+1: padded rank inputs, one complete shorter result.
        assert fmt == U64 and rescale_ranks in (2, 8)
        q = _ntt_primes(8, 45, rescale_ranks + 2)
        fields = 8, q, fields[2], tuple(q[:i+1] for i in range(len(q))), tuple((m,) for m in q)
        profile = Profile(bottom_scale=float(q[-1]), b_min=0., drift_band=48.)
    if empty:
        assert fmt == U64
        n, q, p, _, _ = fields
        fields = n, q[:1], p, (q[:1],), (q[:1],)
    ctx = CryptoContext(*fields, 'dual' if fmt == U32 else 'single', 'test-only-ternary')
    contract = CustomContract('test.cross_limb@1')

    @fhe_func(logN=3, input_bounds={'x': .5})
    def graph(x: fhe.Ciphertext):
        y = fhe.rescale_next(x) if rescale_ranks else (x + x if mixed else x)
        for i in range(sites):
            y = fhe.custom_call(contract.semantic_id, y, params={'site': i})
        return y + y if rescale_ranks else (y + x if mixed else y)

    with pytest.warns(UserWarning, match='Unknown'):
        artifact = compile_stage1(graph, s1, context=ctx, profile=profile, allow_research=True,
                                  custom_calls=CustomRegistry([CustomCall(contract, 'B')]))
    assert artifact.module.operation.verify() and artifact.manifest['numerical_status'] == 'Unknown'
    qs = ctx.basis_at_level[-1]
    return (contract.semantic_id, contract.sha256), dict(residue_format=fmt, N=ctx.N, mixed=mixed, sites=sites,
                                                        moduli=qs[:-1] if rescale_ranks else qs,
                                                        dropped=qs[-1] if rescale_ranks else None)


def _cuda_io(row, plan, section, calls, host):
    """Separate the rescale prefix from public gathers using actual HCG1 records."""
    ranks = row['ranks']
    result, = runner.m2._output_layouts(row)
    assert {op for op, _ in calls} <= set(runner._allowlist(row))
    assert [a[0] for op, a in calls if op == 'hal.upload_rank'] == list(range(ranks))
    downloads = [call for call in calls if call[0].startswith('hal.download')]
    assert downloads == [calls[-1]]
    if ranks > 1:
        assert downloads == [('hal.download_results', (1,))]
    else:
        assert downloads[0][0] == 'hal.download_like_rank'

    broadcasts = 2 if row['dropped'] else 0
    gathers = 2 if ranks > 1 and result.limbs > 1 else 0  # one per component; a lone limb is already local
    count = plan['collective_groups']
    assert count == broadcasts + gathers
    groups = [i for i, (op, _) in enumerate(calls) if op == 'hal.collective_async']
    assert [calls[i][1][0] for i in groups] == list(range(count))
    assert all(i < host[0] for i in groups[:broadcasts])
    assert all(i > host[-1] for i in groups[broadcasts:])
    meta = plan['metadata']
    if count:
        table = section(meta['collective_table_id'], 'RODATA')
        # Check owner, cyclic sender strides and ordered output offsets for
        # gather_limbs. Only real computational groups remain in the prefix.
        prefix = runner.m2._m2_collectives(table, count, row, [result])
        assert prefix == [1] * broadcasts
    else:
        assert 'collective_table_id' not in meta


def _inspect(path, row, image, sm, ranks, dump):
    data, toc, section, plan = _read_bundle(path)
    meta = plan['metadata']
    resources = meta['resources']
    assert resources['device_kind'] == ('cuda' if sm else 'cpu')
    assert meta['residue_format'] == row['residue_format'] and meta['numerical_status'] == 'Unknown'
    features = (1 << 2) | int(row['residue_format'] == U32)
    _verify(data, features)
    code = section(meta['vm_code_id'], 'VM_CODE')
    functions, _ = _vm_functions(code)
    ordinal, = [i for i, (public, _, _) in enumerate(functions) if public]
    assert functions[ordinal][1] == (0, ranks, 0, 1)
    calls = _vm_calls(code, section(meta['imports_id'], 'IMPORTS'))
    names = [name for name, _ in calls]
    symbol = runner.SYMBOL if image else runner.REGISTERED
    # These are the real Session adapters (site, wait, signal), NOT per-rank callbacks.
    host = [i for i, name in enumerate(names) if name == symbol]
    adapters = [calls[i][1] for i in host]
    assert [site for site, _, _ in adapters] == list(range(row['sites']))
    sites = meta['host_buffer_sites']
    assert len(sites) == len(adapters) and plan['buffer_calls'] == [symbol] * len(sites)
    for index, site in enumerate(sites):
        assert (site['version'], site['import'], site['ncomp'], site['degree']) == (2, symbol, 2, row['N'])
        assert tuple(map(int, site['basis'])) == row['moduli'] and site['src'] != site['dst']
        if index:
            assert site['src'] == sites[index - 1]['dst']
    assert not any(name.startswith('hal.rns_') for name in names)
    assert sum(name.startswith('hal.upload') for name in names) == ranks
    assert sum(name.startswith('hal.download') for name in names) == 1
    dispatches = {i: args[1] if name.startswith('hal.dispatch_range') else 1
                  for i, (name, args) in enumerate(calls) if name.startswith('hal.dispatch')}
    row['dispatches'] = sum(dispatches.values())
    if row['mixed']:
        assert dispatches and min(dispatches) < host[0] <= host[-1] < max(dispatches)
        row['prefix_dispatches'] = sum(n for i, n in dispatches.items() if i < host[0])
    else:
        assert not dispatches and not plan.get('dispatch_sites')
        assert not any(r['kind'] in ('CPU_ELF', 'CUDA_CUBIN') for r in toc.values())
    images = [r['sha256'] for r in toc.values() if r['kind'] == 'HOST_ELF']
    assert images == ([sha256(image.read_bytes()).hexdigest()] if image else [])
    row.update(registered=image is None, bundle=path.name, bundle_sha256=sha256(data).hexdigest())
    if sm:
        assert resources['target_sm'] == sm and plan['logical_ranks'] == list(range(ranks))
        assert resources.get('transport') == ('p2p' if row['dropped'] else 'host_staged' if ranks > 1 else None)
        if not row['mixed'] and ranks > 1:
            assert [(s['src_padded'], s['dst_padded']) for s in sites] == [
                (i == 0, i == len(sites) - 1) for i in range(len(sites))]
        for dialect in ('stream', 'hal'):
            ir = (dump / f'scheduled.{dialect}.mlir').read_text()
            assert ir.count(f'{dialect}.sync_buffer_call') == row['sites']
        row.update(mounts=[], ranks=ranks, logical_ranks=plan['logical_ranks'], transport=2 if row['dropped'] else int(ranks > 1),
                   output_limbs=len(row['moduli']), output_spans=resources.get('output_spans', []),
                   export_ordinal=ordinal, root_bytes=[int(resources[k]) for k in
                                                      ('arena_bytes', 'workspace_bytes', 'persistent_bytes')])
        _cuda_io(row, plan, section, calls, host)
    else:
        assert not any(name.startswith('hal.collective') for name in names)
    return row


def _compile(work, path, image, *, fmt=U64, sites=1, mixed=True, sm=None, ranks=1, empty=False, p2p=False):
    from hefra.stage2 import SyncHostFunction, compile_stage2_cpu, compile_stage2_cuda

    s1, dump = work / f'{path.stem}.s1', work / f'{path.stem}-ir'
    key, row = _stage1(s1, fmt, mixed, sites, wide=ranks == 8 and not empty, empty=empty,
                       rescale_ranks=ranks if p2p else 0)
    seen = []

    def select(call, target):
        port, = call.inputs
        assert target.backend == ('cuda' if sm else 'cpu') and call.outputs == (port,)
        seen.append(call.params['site'])
        basis = tuple(port['basis'])
        assert basis == row['moduli']
        spec = dict(residue_format=fmt, basis=basis, shape=(port['ncomp'], len(basis), call.ring_degree))
        if image is None:
            return SyncHostFunction.registered(symbol=runner.REGISTERED, **spec)
        return SyncHostFunction(symbol=runner.SYMBOL, image=image, entry='run', **spec)

    opts = dict(kernel_bindings={key: select}, allow_research=True, residue_format=fmt, cache_dir=work / 'cache')
    if sm:
        target = _m2_target(work, sm, ranks, 'p2p' if p2p else 'host_staged' if ranks > 1 else None)
        compile_stage2_cuda(s1, path, hw_query=target, ir_dump_dir=dump, fuse_pointwise_nvptx=False, **opts)
    else:
        compile_stage2_cpu(s1, path, **opts)
    assert seen == list(range(sites))
    return _inspect(path, row, image, sm, ranks, dump)


def _cpu(path, row, **overrides):
    from hefra.stage2 import run_cpu_bundle
    x, want, inputs = runner.vectors(row)
    symbol = runner.REGISTERED if row['registered'] else runner.SYMBOL
    opts = dict(bundle_sha256=bytes.fromhex(row['bundle_sha256']), residue_format=row['residue_format'],
                allow_research=True, allowlist=(*BUILTINS, symbol))
    actual, host, stats = run_cpu_bundle(path, x, **(opts | overrides))
    assert host is None and actual == want
    assert stats.invocations_completed == 1 and not stats.live_allocations
    assert bool(stats.dispatch_submissions) == row['mixed']
    runner.check_trace(Path(os.environ[runner.TRACE]), row, [bytes(16)], inputs)


@NATIVE
@pytest.mark.parametrize('fmt,mixed,sites', [(U64, True, 1), (U32, True, 2), (U64, False, 2)])
def test_cpu_borrowed_buffers(tmp_path, monkeypatch, fmt, mixed, sites):
    path, author = tmp_path / 'model.hefra', tmp_path / 'author'
    author.mkdir()
    image = _image(author / 'author.so', fmt)
    row = _compile(author, path, image, fmt=fmt, mixed=mixed, sites=sites)
    shutil.rmtree(author)
    monkeypatch.setenv(runner.TRACE, str(tmp_path / 'trace'))
    _cpu(path, row)


@NATIVE
def test_cpu_buffer_policy_and_failures(tmp_path, monkeypatch):
    trace, path = tmp_path / 'trace', tmp_path / 'model.hefra'
    monkeypatch.setenv(runner.TRACE, str(trace))
    row = _compile(tmp_path, path, _image(tmp_path / 'author.so', U64), sites=2)
    for changes, error in [({'allow_research': False}, 'research|feature'),
                           ({'bundle_sha256': bytes(32)}, 'SHA|digest'),
                           ({'allowlist': BUILTINS}, 'allow|unauthor')]:
        with pytest.raises((ValueError, RuntimeError), match=f'(?i){error}'):
            _cpu(path, row, **changes)
        assert not trace.exists()
    bad = tmp_path / 'bad.hefra'
    wrong = _compile(tmp_path, bad, _image(tmp_path / 'wrong.so', U64, bad_signature=True), mixed=False)
    with pytest.raises(RuntimeError, match='(?i)hefra_session_open.*(signature|export|contract)'):
        _cpu(bad, wrong)
    assert not trace.exists()
    monkeypatch.setenv('HEFRA_TEST_BUFFER_FAIL', '1')
    with pytest.raises(RuntimeError, match='hefra_session_invoke.*injected buffer author failure'):
        _cpu(path, row)
    runner.check_trace(trace, row, [bytes(16)], runner.vectors(row)[2][:1])  # second site never ran


@NATIVE
def test_host_contract_is_unambiguous_before_deployment(tmp_path):
    from hefra.stage2 import compile_stage2_cpu
    from hefra.stage2._native_cpu_image import audit_host_image
    from test_stage2_sync_host import _binding

    s1, path = tmp_path / 'model.s1', tmp_path / 'model.hefra'
    key, _ = _stage1(s1, U64, False, 2)
    image = _image(tmp_path / 'author.so', U64)
    for mode, message in [('mixed', 'cannot mix legacy'), ('entry', 'conflicting host binding')]:
        def select(call, target):
            if call.params['site'] == 0:
                return _binding(call, U64, image, runner.SYMBOL)
            if mode == 'mixed':
                return _binding(call, U64, symbol='ext_legacy')  # no image still means v1
            return _binding(call, U64, image, runner.SYMBOL, entry='other')
        with pytest.raises(ValueError, match=message):
            compile_stage2_cpu(s1, path, kernel_bindings={key: select}, allow_research=True)
        assert not path.exists()
    # No dlopen or ABI guessing when both query names appear in the same ELF.
    subprocess.run([os.getenv('CC', 'cc'), '-shared', '-fPIC', '-x', 'c', '-', '-o', image],
                   input='void hefra_host_executable_query_v1(void) {}\nvoid hefra_host_executable_query_v2(void) {}\n',
                   text=True, check=True)
    with pytest.raises(ValueError, match='one defined function'):
        audit_host_image(image.read_bytes(), platform.machine())


@NATIVE
def test_buffer_boundary_with_gated_queue(tmp_path, monkeypatch):
    """A real asynchronous CPU dispatch on both sides of one borrowed call."""
    from concurrent.futures import ThreadPoolExecutor
    import socket
    from hefra.stage2 import CpuKernel, compile_stage2_cpu, run_cpu_bundle
    from test_stage2_external_cpu import _build_image, _stage1 as affine_graph
    from test_stage2_sync_host import _binding

    trace, s1, path = tmp_path / 'trace', tmp_path / 'gated.s1', tmp_path / 'gated.hefra'
    monkeypatch.setenv(runner.TRACE, str(trace))
    a, b, n = affine_graph(s1, mixed=False)  # dispatch -> borrowed call -> dispatch
    so = _image(tmp_path / 'host.so', U64)
    device = tmp_path / 'device' / 'kernel.so'
    with ThreadPoolExecutor(1) as workers:
        control, queue = socket.socketpair()
        with queue, control:
            control.settimeout(20)
            _build_image(device, 1, 1, f'-DTEST_GATE_FD={queue.fileno()}')
            bindings = {(a.semantic_id, a.sha256): lambda *_: CpuKernel(device, 'run'),
                        (b.semantic_id, b.sha256): lambda call, _: _binding(call, U64, so, runner.SYMBOL)}
            compile_stage2_cpu(s1, path, kernel_bindings=bindings, allow_research=True)
            x = list(range(n))
            result = workers.submit(run_cpu_bundle, path, x, allow_research=True, allowlist=(*BUILTINS, runner.SYMBOL),
                                    residue_format=U64, bundle_sha256=sha256(path.read_bytes()).digest())
            assert control.recv(1) == b'Q' and not trace.exists()
            control.sendall(b'G')
            assert control.recv(1) == b'Q' and not result.done()
            runner.check_trace(trace, {'moduli': _catalog(U64)[1]}, [bytes(16)], [[v + 1 for v in x]])
            control.sendall(b'G')
            words, _, stats = result.result(timeout=20)
            assert stats.dispatch_submissions == 2
            assert words == [v + x[(i//24)*24 + (i+8)%24] + 3 for i, v in enumerate(x)]


@NATIVE
def test_one_buffer_implementation_at_multiple_levels(tmp_path, monkeypatch):
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import CryptoContext, CustomCall, CustomContract, CustomRegistry, Profile, compile_stage1
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    from test_stage2_sync_host import _binding

    ctx = CryptoContext(*_catalog(U64), 'single', 'test-only-ternary')
    contract = CustomContract('test.cross_limb@1')

    @fhe_func(logN=3, input_bounds={'x': .5})
    def graph(x: fhe.Ciphertext):
        y = fhe.custom_call(contract.semantic_id, x)
        z = fhe.custom_call(contract.semantic_id, y)
        return fhe.custom_call(contract.semantic_id, fhe.mod_drop(y + z, 0))

    s1, path, trace = tmp_path / 'levels.s1', tmp_path / 'model.hefra', tmp_path / 'trace'
    with pytest.warns(UserWarning, match='Unknown'):
        compile_stage1(graph, s1, context=ctx, custom_calls=CustomRegistry([CustomCall(contract, 'B')]),
                       profile=Profile(bottom_scale=4096., b_min=0., drift_band=8.), allow_research=True)
    image = _image(tmp_path / 'host.so', U64)
    key = contract.semantic_id, contract.sha256
    compile_stage2_cpu(s1, path, kernel_bindings={key: lambda c, _: _binding(c, U64, image, runner.SYMBOL)},
                       allow_research=True)
    _, _, _, report = _read_bundle(path)
    assert report['buffer_calls'] == [runner.SYMBOL] * 3 and len(report['host_imports']) == 1
    assert [len(s['basis']) for s in report['metadata']['host_buffer_sites']] == [3, 3, 1]
    monkeypatch.setenv(runner.TRACE, str(trace))
    x = list(range(48))
    out, _, _ = run_cpu_bundle(path, x, output_words=16, allowlist=(*BUILTINS, runner.SYMBOL),
                               residue_format=U64, bundle_sha256=sha256(path.read_bytes()).digest(), allow_research=True)
    # At limb 0: y0=x0+x1, z0=y0+x1+x2. The one-limb final site doubles their sum.
    assert out == [2 * (2*x[i] + 3*x[i+8] + x[i+16]) for i in (*range(8), *range(24, 32))]
    assert len(trace.read_text().splitlines()) == 3


@NATIVE
def test_invalid_buffer_site_metadata(tmp_path):
    # Use the native validating writer: stale section digests cannot explain rejection.
    from hefra._native.ffi import serialize_sections
    from hefra.cache import canonical_json
    from hefra.stage2._inspect import _KINDS

    path = tmp_path / 'sites.hefra'
    _compile(tmp_path, path, None, mixed=False)
    _, toc, section, plan = _read_bundle(path)
    meta = plan['metadata']
    site, = meta['host_buffer_sites']
    for change in [dict(version=1), dict(dst=site['src']), dict(src=str(2**64 - 1)),
                   dict(dst_padded=2), dict(basis=[site['basis'][0]] * 3), dict(degree=7),
                   dict(src='1'), dict(basis=['2']), {'import': 'hal.upload'}, {'import': 'ext_'}]:
        altered = canonical_json(meta | {'host_buffer_sites': [site | change]})
        with pytest.raises(RuntimeError, match='buffer call'):
            serialize_sections([(_KINDS.index(r['kind']), i, altered if r['kind'] == 'PLAN_META' else section(i, r['kind']))
                                for i, r in toc.items()])


@NATIVE
def test_cpu_registered_buffers(tmp_path):
    path = tmp_path / 'registered.hefra'
    row = _compile(tmp_path, path, None, fmt=U32, sites=2, mixed=False)
    image = _image(tmp_path / 'fixture.so', U32)
    # The process-global registry cannot leak across tests or outlive its DSO.
    script = '''
import json, os, sys, pytest
from test_stage2_sync_host_buffers import _cpu, runner, BUILTINS
from hefra.stage2._native_runtime import _library
path, image, row = json.load(sys.stdin)
with pytest.raises(RuntimeError, match='(?i)unregistered|not registered|not found'):
    _cpu(path, row)
fixture = runner.register(_library(), image)
with pytest.raises(RuntimeError, match='(?i)allow|unauthor'):
    _cpu(path, row, allowlist=BUILTINS)
assert not os.path.exists(os.environ[runner.TRACE])
_cpu(path, row)
'''
    subprocess.run([sys.executable, '-c', script], cwd=ROOT / 'tests', text=True, check=True, timeout=180,
                   input=json.dumps([str(path), str(image), row]),
                   env=dict(os.environ, HEFRA_TEST_BUFFER_TRACE=str(tmp_path / 'trace')))


def _export(root, sm, ranks, preregister=False, p2p=False):
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('use an empty export directory')
    rows = []
    manifest = dict(version=1, sm=sm, ranks=ranks, cases=rows)
    with tempfile.TemporaryDirectory(prefix='hefra-buffer-aot-') as tmp:
        work = Path(tmp)
        u64 = _image(work / 'u64.so', U64, cuda=True)
        u32 = _image(work / 'u32.so', U32, cuda=True)
        cases = [('mixed', u64, {}), ('chain', u64, dict(mixed=False, sites=2)),
                 ('empty', u64, dict(mixed=False, empty=True)), ('mixed-u32', u32, dict(fmt=U32, sites=2))]
        if p2p:
            cases.append(('rescale-p2p', u64, dict(p2p=True)))
        if preregister:
            cases.append(('registered', None, {}))
            shutil.copyfile(u64, root / 'registered.so')
            manifest['registered_sha256'] = sha256(u64.read_bytes()).hexdigest()
        for name, image, opts in cases:
            row = _compile(work, root / f'{name}.hefra', image, sm=sm, ranks=ranks, **opts)
            rows.append(row)
            print(f"Published {name}: sm_{sm}, {ranks} ranks, {len(row['moduli'])} limbs, {row['sites']} sites", flush=True)
    for script in (Path(runner.__file__), Path(runner.m2.__file__)):
        shutil.copyfile(script, root / script.name)
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


@OFFLINE
def test_offline_cuda_buffer_pack(tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    from hefra.stage2._native_cpu_image import audit_host_image
    root = tmp_path / 'pack'
    _export(root, 80, 8, p2p=True)
    _, toc, section, _ = _read_bundle(root / 'mixed.hefra')
    image, = [section(i, 'HOST_ELF') for i, rec in toc.items() if rec['kind'] == 'HOST_ELF']
    with pytest.raises(ValueError, match='libcuda'):
        audit_host_image(image, platform.machine())  # CUDA driver is never permitted on a CPU target
    rows = json.loads((root / 'manifest.json').read_text())['cases']
    assert [len(row['moduli']) for row in rows] == [9, 9, 1, 10, 9]
    # Round-trip the published layouts, including the gather-free empty-rank case.
    for row, size in zip(rows, (1152, 1152, 128, 640, 1152), strict=True):
        result, = runner.m2._output_layouts(row)
        assert result.limbs == len(row['moduli']) and int(row['output_spans'][0]['byte_length']) == size
        assert ('hal.collective_async' in runner._allowlist(row)) == (result.limbs > 1)
    assert {file.suffix for file in root.iterdir()} == {'.hefra', '.py', '.json'}
    subprocess.run([sys.executable, '-IS', root / '_sync_host_buffers_runner.py', '--help'], check=True,
                   cwd=tmp_path, env=dict(os.environ, PATH=''))


@NATIVE
@pytest.mark.parametrize('ranks', [1, 2])
def test_offline_cuda_buffer_only(tmp_path, monkeypatch, ranks):
    # A pre-registered pure black box needs no CUDA toolkit at compile time.
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.setenv('HEFRA_NVCC', 'must-not-invoke-nvcc')
    _compile(tmp_path, tmp_path / 'chain.hefra', None, sm=70, ranks=ranks, mixed=False, sites=2)


def main():
    if not __debug__:
        raise RuntimeError('export requires enabled assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', type=Path, required=True)
    parser.add_argument('--sm', type=int, choices=(70, 80), required=True)
    parser.add_argument('--ranks', type=int, choices=(1, 2, 8), required=True)
    parser.add_argument('--preregister', action='store_true')
    parser.add_argument('--p2p', action='store_true')
    args = parser.parse_args()
    if args.p2p and args.ranks == 1:
        parser.error('--p2p requires more than one rank')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    _export(args.export.resolve(), args.sm, args.ranks, args.preregister, args.p2p)


if __name__ == '__main__':
    main()
