"""Offline CLI: native-free argument/path contracts, then gated real MLIR AOT and serving."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import pytest

from hefra import __main__ as launcher, cli, layers
from hefra._build import build
from hefra._native import loader


def invoke(cwd, *args, ok=True):
    result = subprocess.run([sys.executable, '-m', 'hefra', *map(str, args)], cwd=cwd,
                            capture_output=True, text=True)
    if ok:
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()
    assert result.returncode != 0 and 'Traceback' not in result.stderr, result.stderr
    return result.stderr


def test_public_imports_do_not_load_mlir(tmp_path):
    script = '''import sys
sys.modules['hefra.mlir'] = sys.modules['hefra._mlir'] = sys.modules['hefra._build'] = None
from hefra import cli, dsl, stage1, stage2
from hefra.stage2 import inspect_bundle
assert callable(inspect_bundle)
'''
    subprocess.run([sys.executable, '-c', script], cwd=tmp_path, check=True)


def test_artifact_paths_and_installed_cache(tmp_path, monkeypatch):
    repo = tmp_path / 'repo'
    repo.mkdir()
    (repo / 'pyproject.toml').touch()
    monkeypatch.setattr(cli, 'SOURCE_ROOT', repo)
    monkeypatch.setattr(cli, 'is_packaged_install', lambda: False)
    assert cli._repo_root() == repo
    assert cli._cache_path(repo) == repo / 'build/cache'
    root = repo / 'build/artifacts'
    for layer in ('benchmarks', 'examples'):
        s1 = root / layer / 'demo/a.s1'
        assert cli._output_path(repo / layer / 'demo/a.py', stage1=True, root=repo) == s1
        assert cli._output_path(s1, stage1=False, root=repo) == s1.with_suffix('.hefra')
    assert cli._output_path(tmp_path / 'tool.py', stage1=True, root=repo) == root / 'adhoc/tool/tool.s1'
    monkeypatch.setattr(layers, 'layer_directories', lambda: ('newlayer',))
    assert cli._output_path(repo / 'newlayer/demo/a.py', stage1=True, root=repo) == root / 'newlayer/demo/a.s1'
    monkeypatch.setattr(cli, 'is_packaged_install', lambda: True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'xdg'))
    assert cli._repo_root() is None
    assert cli._output_path(repo / 'a.py', stage1=True, root=None) == tmp_path / 'a.s1'
    assert cli._output_path(repo / 'a.s1', stage1=False, root=None) == tmp_path / 'a.hefra'
    assert cli._cache_path(None) == tmp_path / 'xdg/hefra'
    monkeypatch.setenv('XDG_CACHE_HOME', 'relative')
    assert cli._cache_path(None) == Path.home() / '.cache/hefra'
    monkeypatch.delenv('XDG_CACHE_HOME')
    assert cli._cache_path(None) == Path.home() / '.cache/hefra'


@pytest.mark.parametrize('flags', [[], ['--target', 'cpu', '--stage1-only'], ['--plan', 'cpu', '--catalog', 'dual'],
                                  ['--stage1-only', '--plain-encode', 'raw'], ['--stage1-only', '--inspect'],
                                  ['--stage1-only', '--parameter-residency', 'resident'],
                                  ['--stage1-only', '--parameter-budget-bytes', '1'],
                                  ['--stage1-only', '--stage1-sha256', 'a'*64],
                                  ['--target', 'cpu', '--parameter-residency', 'bad'],
                                  ['--target', 'cpu', '--residue-format', 'bad']])
def test_cli_rejects_invalid_flags(flags):
    with pytest.raises(SystemExit) as exc:
        launcher.main(['compile', 'model', *flags])
    assert exc.value.code == 2


def test_cli_errors_without_build(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(loader, 'load_native', lambda: pytest.fail('unexpected native import'))
    assert cli.main(['compile', 'missing.py', '--stage1-only']) == 1
    assert 'requires a Python source file' in capsys.readouterr().err
    assert cli.main(['compile', 'missing.s1', '--target', 'cpu']) == 1
    assert 'Stage 1 artifact directory' in capsys.readouterr().err
    assert cli.main(['compile', 'model.s1', '--plan', 'a', '--plan', 'b']) == 1
    assert 'one CPU Plan' in capsys.readouterr().err
    broken = tmp_path / 'bad.hefra'
    broken.write_bytes(b'HFR0')
    assert cli.main(['inspect', str(broken)]) == 1
    assert 'truncated HFR0 header' in capsys.readouterr().err
    assert cli.main(['run', str(broken)]) == 1
    assert 'requires --params' in capsys.readouterr().err


def test_legacy_dispatch_flags_and_reserved_names(tmp_path, monkeypatch, capsys):
    built = []
    monkeypatch.setattr(launcher, 'is_packaged_install', lambda: False)

    def native(**kwargs):
        built.append(kwargs)
        return tmp_path

    monkeypatch.setattr(build, 'build_native', native)
    with pytest.raises(SystemExit) as help_exit:
        launcher.main(['--help'])
    assert help_exit.value.code == 0 and '--extra-ext' in capsys.readouterr().out
    with pytest.raises(SystemExit) as help_exit:
        launcher.main(['compile', '--help'])
    assert help_exit.value.code == 0 and '--stage1-only' in capsys.readouterr().out
    assert not built
    assert launcher.main(['--extra-ext', 'examples/demo', '--build-only']) == 0
    script = tmp_path / 'run.py'
    script.write_text("import sys\nassert sys.argv[1:] == ['inspect', '--build-only']\n", encoding='utf-8')
    assert launcher.main([str(script), 'inspect', '--build-only']) == 0
    assert [call['extra_extensions'] for call in built] == [('examples/demo',), ()]


@pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR and CPU AOT')
def test_cli_native_cpu_handoff(tmp_path):
    from hefra import dsl, stage1
    from hefra.stage2 import inspect_bundle, run_cpu_bundle
    from oracle import ckks, rns_math as rns
    from oracle.crypto_context import CryptoContext
    from test_oracle import Q32, P32

    @dsl.fhe_func(logN=13)
    def secure(x: dsl.Ciphertext):
        return -x

    for kind in ('single', 'dual'):
        default, _ = cli._catalog(secure, kind)
        assert default.catalog == kind and default.security_profile == '128-bit-ternary'
        default.security_check()
    assert stage1.compile_stage1 is stage1.native.compile_stage1

    fields = (8, Q32, P32, (Q32[:3], Q32[:5], Q32), tuple(Q32[i:i+2] for i in range(0, len(Q32), 2)))
    weights = (.25, -.125, 0., .375)
    directory = tmp_path / 'source'
    directory.mkdir()
    source = directory / 'model.py'
    source.write_text(f'''from hefra import dsl
from hefra.dsl import fhe
from hefra.stage1 import CryptoContext
ctx = CryptoContext(*{fields!r}, catalog='dual', security_profile='test-only-ternary')
@dsl.fhe_func(logN=3, context=ctx, input_bounds={{'x': .5}})
def graph(x: fhe.Ciphertext):
    return fhe.add_plain(x + x, fhe.const_raw('weights', path='weights.f64', shape=(4,)))
''')
    (directory / 'weights.f64').write_bytes(struct.pack('<4d', *weights))
    s1, bundle, cache, store = (tmp_path / name for name in ('model.s1', 'out/model.hefra', 'cache', 'params'))
    assert invoke(tmp_path, 'compile', source, '--stage1-only', '--catalog', 'dual',
                  '--cache-dir', cache, '-o', s1) == str(s1)
    assert (s1 / 'program.rns.mlirbc').read_bytes().startswith(b'ML\xefR')
    shutil.rmtree(directory)

    target = tmp_path / 'target.toml'
    target.write_text('''schema_version = 1
name = "cpu-plan"
[[devices]]
id = "cpu"
backend = "cpu"
exec_targets = ["llvm-cpu"]
node_id = 0
profile = "unprofiled"
limits = { memory_bytes = 1073741824, compute_units = 4, queues = 1 }
''')
    fmt = 'canonical_u32_le'
    pin = stage1.verify_stage1_artifact(s1).root_digest
    assert 'root digest mismatch' in invoke(tmp_path, 'compile', s1, '--target', target,
                                             '--stage1-sha256', '0'*64, '-o', bundle, ok=False)
    assert not bundle.exists()
    log = invoke(tmp_path, 'compile', s1, '--target', target, '--residue-format', fmt,
                 '--stage1-sha256', pin, '--cache-dir', cache, '--encode-route', 'pt',
                 '--param-store', store, '--inspect', '-o', bundle)
    assert 'HDS1' in log and log.splitlines()[-1] == str(bundle)
    approved = sha256(bundle.read_bytes()).digest()
    target.write_text(target.read_text().replace('backend = "cpu"', 'backend = "cuda"')
                      .replace('"llvm-cpu"', '"cuda-sm80"').replace('queues = 1', 'queues = 1, shared_mem_per_block = 49152'))
    assert 'no multi-device or CUDA fallback' in invoke(tmp_path, 'compile', s1, '--plan', target, '-o', bundle, ok=False)
    assert sha256(bundle.read_bytes()).digest() == approved
    shutil.rmtree(s1)
    shutil.rmtree(cache)

    report = inspect_bundle(bundle)
    assert json.loads(invoke(tmp_path, 'inspect', bundle, '--json')) == report
    assert (report['magic'], report['version'], report['file_bytes']) == ('HFR0', [1, 0], bundle.stat().st_size)
    plan, = report['plans'].values()
    assert (plan['vm_format'], plan['dispatch_format']) == ('HVM1', 'HDS1')
    meta = plan['metadata']
    assert meta['resources']['device_kind'] == 'cpu' and meta['residue_format'] == fmt
    toc = {e['id']: e for e in report['toc']}
    assert report['toc_count'] == len(toc)
    assert toc[meta['vm_code_id']]['kind'] == 'VM_CODE' and toc[meta['dispatch_table_id']]['kind'] == 'RODATA'
    exe, = plan['executables'].values()
    assert toc[exe['image_id']]['kind'] == 'CPU_ELF'
    param, = plan['param_index']['entries']
    assert param['scope'] == 'pt' and (store / 'pt' / (param['content_id'] + '.bin')).is_file()

    ctx = CryptoContext(*fields)
    lo, mid, hi = ctx.basis_at_level
    scale = float(2**58)
    for a, b in ((lo, mid), (mid, hi)):
        scale = math.sqrt(scale * math.prod(set(b) - set(a)))
    x = ckks.encrypt((-.25, .125, .375, -.4375), hi, scale, ckks.keygen(ctx, 7), ctx, 10)
    c0, c1 = ckks.add(x, x).components
    pt = ckks.encode_pt(weights, hi, scale, ctx=ctx)

    def flatten(polys):
        return [v for p in polys for limb in p.limbs for v in limb]

    inputs, expected = flatten(x.components), flatten((rns.poly_add(c0, pt), c1))
    allowlist = ('hal.upload', 'hal.download_like', 'hal.copy', 'param.load', 'hal.dispatch_range', 'hal.dispatch')
    result, _, stats = run_cpu_bundle(bundle, inputs, residue_format=fmt, bundle_sha256=approved,
                                      allowlist=allowlist, param_store_dir=store)
    assert result == expected
    assert stats.dispatch_submissions == plan['dispatch_sites'] > 0
    assert stats.live_allocations == stats.validation_bytes_read == 0
    request = tmp_path / 'invoke.json'
    request.write_text(json.dumps(dict(inputs=[inputs], residue_format=fmt, bundle_sha256=approved.hex(),
                                       allowlist=allowlist, param_store_dir=str(store))))
    assert json.loads(invoke(tmp_path, 'run', bundle, '--params', request)) == [expected]
    damaged = bytearray(bundle.read_bytes())
    damaged[toc[exe['image_id']]['offset']] ^= 1
    bundle.write_bytes(damaged)
    with pytest.raises(ValueError, match='section SHA-256 mismatch'):
        inspect_bundle(bundle)
