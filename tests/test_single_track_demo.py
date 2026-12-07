"""Native proof in three processes: trace -> reload/compile -> deploy (without S1)."""

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EXT = 'benchmarks/single_track_neg_opt'
FOLD = 'bench-single-track-neg-opt-fold'
SUMMARY = 'ext_hefra_host_summary_l2_stats'
ALLOW = ('hal.upload', 'hal.download_like', 'hal.dispatch.6.0', 'hal.dispatch.7.0', SUMMARY)
BASIS = (998244353, 97)
FORMATS = ('canonical_u32_le', 'canonical_u64_le')


def _stage1():
    from hefra.mlir import ir
    from hefra.single_track import build_fhe_demo_module, compile_stage1
    from hefra.bench.single_track_neg_opt import register_passes
    from oracle.crypto_context import CryptoContext

    ctx = CryptoContext(8, BASIS[::-1], (193,), (BASIS,), ((97,), (998244353,)))
    original = build_fhe_demo_module(ctx.to_dict())
    register_passes()
    for variant, passes in [('baseline', ()), ('folded', (FOLD,))]:
        # Identical registered SSA, not two alternative models.
        with original.context:
            module = ir.Module.parse(str(original))
        compile_stage1(module, Path(variant) / 'model.s1', extra_passes=passes)


def _stage2():
    from hefra.mlir import create_context, ir
    from hefra.single_track import _reload_flow, compile_stage2_cpu

    for variant in ('baseline', 'folded'):
        directory = Path(variant) / 'model.s1'
        data = (directory / 'program.rns.mlirbc').read_bytes()
        assert data.startswith(b'ML\xefR')
        ops = ['rns.poly_neg'] * 3 + ['rns.poly_add'] if variant == 'baseline' else ['rns.poly_sub']
        with create_context():
            rns = ir.Module.parse(data)
            rns.operation.verify()
            block = rns.body.operations[0].regions[0].blocks[0]
            names = [op.operation.name for op in block.operations if op.operation.name.startswith('rns.poly_')]
            assert sorted(names) == sorted(ops * 2)  # ncomp=2, both components must be computed
        flow = _reload_flow(directory)
        exe, = [op for op in flow.body.operations if op.operation.name == 'flow.executable']
        fn, = [op for op in exe.regions[0].blocks[0].operations if op.operation.name == 'func.func']
        assert [op.operation.name for op in fn.regions[0].blocks[0].operations
                if op.operation.name.startswith('rns.poly_')] == ops
        for fmt in FORMATS:
            compile_stage2_cpu(directory, f'{variant}-{fmt}.hefra', residue_format=fmt)


def _serve(approvals):
    from hefra.single_track import run_self_describing_bundle
    from oracle.rns_math import Poly, poly_sub

    def poly(seed):
        return Poly(BASIS, tuple(tuple((seed * (i*i - 3*i) - j) % q for i in range(8))
                                 for j, q in enumerate(BASIS)), 'ntt')

    a, b = (poly(13), poly(23)), (poly(37), poly(7))
    flatten = lambda parts: [x for part in parts for row in part.limbs for x in row]
    expected = flatten([poly_sub(x, y) for x, y in zip(a, b)])
    args = (flatten(a), flatten(b), [-7.25, 3.0, 0.75])
    case = unittest.TestCase()
    for i, (name, digest) in enumerate(approvals.items()):
        fmt = Path(name).stem.split('-')[1]
        policy = dict(bundle_sha256=bytes.fromhex(digest), residue_format=fmt, allowlist=ALLOW)
        if not i:
            # Allowing a symbol does not register it. A lookup against a second
            # VM table would continue to fail even after the L1 call below.
            with case.assertRaisesRegex(RuntimeError, 'hefra_session_open'):
                run_self_describing_bundle(name, *args, **policy)
            from hefra.ext.hefra_host_summary import register_ext_funcs
            register_ext_funcs()
        out, stats_vector, stats = run_self_describing_bundle(name, *args, **policy)
        case.assertEqual(out, expected)
        case.assertEqual(stats_vector, [3.0, -3.5, 7.25])
        case.assertEqual(stats.dispatch_submissions, 2)
        case.assertEqual(stats.invocations_completed, 1)
        case.assertEqual(stats.live_allocations, 0)
        if not i:
            with case.assertRaisesRegex(RuntimeError, 'hefra_session_open'):
                run_self_describing_bundle(name, *args, **(policy | {'allowlist': ALLOW[:-1]}))
            with case.assertRaisesRegex(RuntimeError, 'SHA-256'):
                run_self_describing_bundle(name, *args, **(policy | {'bundle_sha256': bytes(32)}))
            tampered = bytearray(Path(name).read_bytes())
            tampered[-1] ^= 1
            Path('tampered.hefra').write_bytes(tampered)
            with case.assertRaisesRegex(RuntimeError, 'hash mismatch'):
                run_self_describing_bundle('tampered.hefra', *args, **policy)


class SingleTrackTest(unittest.TestCase):
    def test_l2_discovery(self):
        from hefra.extensions import resolve_and_load_extensions
        from hefra.check_extension import check_extension_sources
        entry = resolve_and_load_extensions(ROOT, selection=EXT)[EXT]
        self.assertEqual(entry['pass_prefix'], 'bench-single-track-neg-opt-')
        self.assertTrue(entry['has_passes'])
        self.assertFalse(entry['packaged'])
        self.assertEqual(check_extension_sources(entry), [])

    @unittest.skipUnless(os.environ.get('HEFRA_TEST_NATIVE') == '1', 'requires native S0 extensions')
    def test_single_track(self):
        from hefra.build import is_packaged_install
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'models'
            root.mkdir()
            env = os.environ.copy()
            if not is_packaged_install():
                # Editable tests also serve an installed wheel. Build the opt-in
                # profile once, never bootstrap a compiler in a deployment child.
                subprocess.run([sys.executable, str(ROOT / 'scripts/build_wheel.py'),
                                '--dialects', 'func,arith', '--passes', 'none', '--extensions',
                                f'{EXT},extensions/hefra_host_summary', '--allow-non-packaged',
                                '--output-dir', tmp], check=True)
                wheel, = Path(tmp).glob('*.whl')
                site = Path(tmp) / 'site'
                with zipfile.ZipFile(wheel) as z:
                    z.extractall(site)
                env['PYTHONPATH'] = str(site) + os.pathsep + env.get('PYTHONPATH', '')

            def child(stage, payload=None):
                subprocess.run([sys.executable, __file__, stage], cwd=root, check=True,
                               env=env if stage != 'serve' else env | {'PATH': ''},
                               text=True, input=json.dumps(payload))
            child('stage1')
            child('stage2')
            for variant in ('baseline', 'folded'):
                shutil.rmtree(root / variant)  # includes the entire model.s1, no hidden ELF or plan sidecars
            files = sorted(root.iterdir())
            self.assertEqual([p.suffix for p in files], ['.hefra'] * 4)
            # In this test the parent trusts its local compiler. Never derive
            # approval by hashing a file received by the deployment process.
            child('serve', {p.name: sha256(p.read_bytes()).hexdigest() for p in files})


if __name__ == '__main__' and sys.argv[1:] in (['stage1'], ['stage2'], ['serve']):
    if sys.argv[1] == 'serve':
        _serve(json.load(sys.stdin))
    else:
        {'stage1': _stage1, 'stage2': _stage2}[sys.argv[1]]()
    assert not {'hefra.stage1.ir', 'hefra.stage2.ir', 'hefra.runtime_bridge'}.intersection(sys.modules)
elif __name__ == '__main__':
    unittest.main()
