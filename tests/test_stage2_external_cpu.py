"""AOT-only external CPU bindings: compile real DSOs, deploy only the HFR0."""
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

from test_m0_golden import BUILTINS, U64, _catalog

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native CPU AOT')
ROOT = Path(__file__).resolve().parents[1]


def _build_image(path, multiplier, addend, *extra_flags):
    cc = os.environ.get('CC', 'cc')
    if not shutil.which(cc):
        pytest.skip('requires a C compiler for native CPU AOT')
    baseline = {'x86_64': 'x86-64', 'aarch64': 'armv8-a'}.get(platform.machine())
    if sys.platform != 'linux' or baseline is None:
        pytest.skip('requires a supported baseline ELF64 CPU target')
    path.parent.mkdir(parents=True)
    subprocess.run([cc, '-std=c11', '-O2', '-shared', '-fPIC', '-fvisibility=hidden', '-Wl,-z,defs',
                    f'-march={baseline}', f'-DMULTIPLIER={multiplier}', f'-DADDEND={addend}',
                    *extra_flags, '-I', ROOT/'runtime/include', ROOT/'tests/fixtures/external_cpu_affine.c', '-o', path], check=True)


def _stage1(path, mixed):
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import CryptoContext, CustomCall, CustomContract, CustomRegistry, compile_stage1

    ctx = CryptoContext(*_catalog(U64), 'single', 'test-only-ternary')
    a, b = CustomContract('test.affine_a@1'), CustomContract('test.affine_b@1')

    @fhe_func(logN=3, input_bounds={'x': .5})
    def graph(x: fhe.Ciphertext):
        y = fhe.custom_call(a.semantic_id, x, params={'variant': 1})
        y = fhe.custom_call(b.semantic_id, y)
        y = fhe.custom_call(a.semantic_id, y, params={'variant': 2})
        return y + x if mixed else y

    registry = CustomRegistry([CustomCall(c, 'B') for c in (a, b)])
    with pytest.warns(UserWarning, match='Unknown'):
        artifact = compile_stage1(graph, path, context=ctx, custom_calls=registry, allow_research=True)
    assert artifact.module.operation.verify() and artifact.manifest['numerical_status'] == 'Unknown'
    return a, b, 2 * ctx.N * len(ctx.basis_at_level[-1])


def _check_hfr(path, digest_a, digest_b, words, mixed):
    from hefra.stage2 import inspect_bundle

    report = inspect_bundle(path)  # verifies HFR0 section hashes
    toc = {r['id']: r for r in report['toc']}
    p, = report['plans'].values()
    meta = p['metadata']
    assert (meta['numerical_status'], int(meta['feature_bits']), meta['residue_format']) == ('Unknown', 1 << 2, U64)
    assert meta['resources']['device_kind'] == 'cpu'
    if not mixed:
        assert int(meta['resources']['workspace_bytes']) == 0
    elf = {i: r['sha256'] for i, r in toc.items() if r['kind'] == 'CPU_ELF'}
    assert len(elf) == len(set(elf.values())) == len({digest_a, digest_b}) + int(mixed)
    assert {digest_a, digest_b} <= set(elf.values())
    images = {int(e): m['image_id'] for e, m in p['executables'].items()}
    assert set(images.values()) == set(elf)
    for exe in p['executables'].values():
        is_external = elf[exe['image_id']] in (digest_a, digest_b)
        assert bool(int(exe['feature_bits']) & (1 << 2)) == is_external

    table = toc[meta['dispatch_table_id']]
    assert table['kind'] == 'RODATA' and p['dispatch_version'] == 1
    data = path.read_bytes()[table['offset']:table['offset']+table['length']]
    pos, external, generated = 24, [], []
    for _ in range(p['dispatch_sites']):
        eid, ordinal, rank, queue, gx, gy, gz, bx, by, bz, shared, nc, nb, flags = struct.unpack_from('<14I', data, pos)
        pos += 56
        bindings = [struct.unpack_from('<IIQQQQII', data, pos + 48*i) for i in range(nb)]
        pos += 48 * nb
        entry = data[pos+1:pos+1+data[pos]].decode('ascii')
        pos += 1 + data[pos]
        digest = elf[images[eid]]  # never resolve by bare entry name or global ordinal
        if digest in (digest_a, digest_b):
            assert (ordinal, entry) == (0, 'run')
            assert (rank, queue, gy, gz, bx, by, bz, shared, nc, flags) == (0, 0, 1, 1, 1, 1, 1, 0, 0, 0)
            assert [(r, fmt, n) for r, fmt, _, n, *_ in bindings] == [(0, 2, words * 8)] * 2
            src, dst = (binding[2] for binding in bindings)
            assert abs(src - dst) >= words * 8  # disjoint RO/RW spans in the same arena
            external.append((digest, gx))
        else:
            generated.append(digest)
    assert pos == len(data)
    assert external == [(digest_a, 1), (digest_b, 2), (digest_a, 3)]
    assert len(set(generated)) == int(mixed)
    return p['dispatch_sites']


# This interpreter has no selector definitions and receives no DSO, .s1, or cache path.
_SERVE = '''\
import json, sys
from hefra.stage2 import run_cpu_bundle
req = json.load(sys.stdin)
out, host, stats = run_cpu_bundle('model.hefra', req['words'], allow_research=True,
                                 bundle_sha256=bytes.fromhex(req['approval']), residue_format=req['format'],
                                 allowlist=tuple(req['allowlist']))
print(json.dumps([out, host, stats.invocations_completed, stats.dispatch_submissions]))
'''


@pytest.mark.parametrize('mixed', [False, True], ids=['external-only', 'with-builtin-add'])
def test_linked_external_cpu_kernels(tmp_path, mixed):
    from hefra.stage2.native import CpuKernel, compile_stage2_cpu, run_cpu_bundle

    author, deploy = tmp_path/'author', tmp_path/'deploy'
    deploy.mkdir()
    paths = [author/d/'run.so' for d in ('A', 'B', 'copy_of_A')]
    _build_image(paths[0], multiplier=1, addend=1)
    _build_image(paths[1], multiplier=2, addend=0)
    paths[2].parent.mkdir()
    shutil.copyfile(paths[0], paths[2])
    a_hash, b_hash, copy_hash = (sha256(p.read_bytes()).hexdigest() for p in paths)
    assert a_hash == copy_hash != b_hash

    s1 = author/'model.s1'
    a, b, nwords = _stage1(s1, mixed)
    ak, bk = (a.semantic_id, a.sha256), (b.semantic_id, b.sha256)
    seen = []

    def select(call, target):
        assert target.backend == 'cpu'
        key = call.semantic_id, call.contract_sha256
        seen.append(key)
        if key == ak:
            if call.params['variant'] == 1:
                return CpuKernel(image=paths[0], entry='run')  # default ordinal, format and grid
            assert call.params['variant'] == 2
            return CpuKernel(image=paths[2], entry='run', grid=(3, 1, 1))
        assert key == bk
        return CpuKernel(image=paths[1], entry='run', ordinal=0, residue_format=U64, grid=(2, 1, 1))

    bindings = {ak: select, bk: select}
    compile_opts = dict(residue_format=U64, cache_dir=author/'cache', allow_research=True)
    bundle = compile_stage2_cpu(s1, deploy/'model.hefra', kernel_bindings=bindings, **compile_opts)
    assert seen == [ak, bk, ak]  # selection is per site, not per contract or implementation
    sites = _check_hfr(bundle, a_hash, b_hash, nwords, mixed)

    # Recompile against the very same artifact, warm compiler and source files.
    # Neither cache/discovery nor a selector for a different digest suffices.
    denied = author/'unbound.hefra'
    for opts in ({}, {'kernel_bindings': {ak: select, (b.semantic_id, '0'*64): select}}):
        with pytest.raises(ValueError, match=r'(?i)binding|selector'):
            compile_stage2_cpu(s1, denied, **compile_opts, **opts)
        assert not denied.exists()

    digest = sha256(bundle.read_bytes()).digest()
    words = list(range(1, nwords + 1))  # [component][limb][coefficient], far below every q
    if not mixed:
        # Same path, new bytes on the next link. Now even different logical
        # contracts share one ELF, but keep three launches. The first bundle,
        # approved above, must still run the original B in the child below.
        shutil.copyfile(paths[0], paths[1])
        other = compile_stage2_cpu(s1, author/'relinked.hefra', kernel_bindings=bindings, **compile_opts)
        assert _check_hfr(other, a_hash, a_hash, nwords, mixed) == 3
        output, _, _ = run_cpu_bundle(other, words, allow_research=True, bundle_sha256=sha256(other.read_bytes()).digest(),
                                      residue_format=U64, allowlist=BUILTINS)
        assert output == [x + 3 for x in words]
    shutil.rmtree(author)
    assert list(deploy.iterdir()) == [bundle]
    policy = dict(bundle_sha256=digest, residue_format=U64, allowlist=BUILTINS)
    with pytest.raises((RuntimeError, ValueError), match=r'(?i)feature|research|hefra_bundle_verify|hefra_session_open'):
        run_cpu_bundle(bundle, words, **policy)  # compile authorization != deploy authorization

    request = dict(words=words, approval=digest.hex(), format=U64, allowlist=BUILTINS)
    child = subprocess.run([sys.executable, '-c', _SERVE], cwd=deploy, input=json.dumps(request),
                           text=True, capture_output=True, timeout=120)
    assert child.returncode == 0, child.stderr
    expected = [2*(x+1) + 1 + (x if mixed else 0) for x in words]
    assert json.loads(child.stdout) == [expected, None, 1, sites]


@pytest.mark.parametrize('entry,flags,error', [
    ('wrong', (), 'entry_name mismatch'),
    ('run', ('-DINPUT_ACCESS=HEFRA_BINDING_RW',), 'unary ciphertext dispatch ABI'),
])
def test_session_checks_actual_cpu_export_table(tmp_path, entry, flags, error):
    from hefra.stage2 import CpuKernel, compile_stage2_cpu, run_cpu_bundle
    image = tmp_path/'author'/'kernel.so'
    _build_image(image, 1, 0, *flags)
    s1 = tmp_path/'model.s1'
    a, b, n = _stage1(s1, mixed=False)
    def select(call, target):
        return CpuKernel(image, entry)
    path = compile_stage2_cpu(s1, tmp_path/'bad.hefra', allow_research=True,
                              kernel_bindings={(c.semantic_id, c.sha256): select for c in (a, b)})
    # These fields come from executing the DSO's query, which an offline
    # compiler must not do. The linked program must fail before inference.
    with pytest.raises(RuntimeError, match=error):
        run_cpu_bundle(path, [0]*n, allow_research=True, bundle_sha256=sha256(path.read_bytes()).digest(),
                       residue_format=U64, allowlist=BUILTINS)
