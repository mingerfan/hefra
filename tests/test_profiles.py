"""Build profile resolution and wiring, without invoking either Ninja tree."""

from pathlib import Path
import tempfile
import unittest
from unittest import mock

from hefra._build import build, components, profiles
from hefra._build.dependencies import DependencyError, lock_digest, require_ready
from hefra._native import loader


class ProfileTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / 'deps.lock').write_text('locked')
        self.digest = lock_digest(self.root)

    def test_legacy_and_scoped_layouts(self):
        legacy = profiles.resolve_profile('default').layout(self.root, self.digest)
        self.assertEqual((legacy.llvm_build, legacy.receipt, legacy.fingerprint),
                         (self.root / 'build/llvm', self.root / '.deps/ready.lock', self.digest))
        cpu = profiles.resolve_profile('aot-cpu')
        layout = cpu.layout(self.root, self.digest)
        self.assertEqual(cpu.llvm_targets, 'Native')
        cuda = profiles.resolve_profile('aot-cuda')
        self.assertEqual(cuda.llvm_targets, 'Native;NVPTX')
        with mock.patch.object(profiles.sysconfig, 'get_config_var', return_value='other-abi'):
            other_abi = cpu.layout(self.root, self.digest)
        with mock.patch.object(profiles.sysconfig, 'get_platform', return_value='other-host'):
            other_host = cpu.layout(self.root, self.digest)
        variants = [legacy, other_abi, other_host, cuda.layout(self.root, self.digest), cpu.layout(self.root, 'changed')]
        for variant in variants:
            self.assertNotEqual(layout.llvm_build, variant.llvm_build)
            self.assertNotEqual(layout.receipt, variant.receipt)
            self.assertNotEqual(layout.fingerprint, variant.fingerprint)

    def test_component_sets_and_explicit_override(self):
        with mock.patch.dict('os.environ', HEFRA_PROFILE='aot-cuda'):
            self.assertEqual(set(components.read_manifest(profile='default')['dialects']), {'arith', 'func'})
            cpu = components.read_manifest(profile='aot-cpu')
            self.assertEqual(set(cpu['dialects']), {'arith', 'func', 'linalg', 'scf', 'memref', 'vector', 'llvm'})
            cuda = components.read_manifest()
            self.assertEqual(set(cuda['dialects']) - set(cpu['dialects']), {'gpu', 'nvvm'})
            self.assertNotIn('convert-gpu-to-nvvm', cpu['passes'])
            self.assertIn('convert-gpu-to-nvvm', cuda['passes'])
            subset = components.select_components(cpu, dialects='arith', passes='none')
            self.assertNotIn('MLIRLinalgDialect', components.build_targets(subset))
        with self.assertRaises(ValueError):
            profiles.resolve_profile('../../bad')

    def test_nondefault_build_consumes_matching_receipt_and_llvm_tree(self):
        for name in ('CMakeLists.txt', 'CMakePresets.json'):
            (self.root / name).touch()
        layout = profiles.resolve_profile('aot-cpu').layout(self.root, self.digest)
        layout.receipt.parent.mkdir()
        (layout.receipt.parent / 'ready.lock').write_text(self.digest + '\n')
        with self.assertRaisesRegex(DependencyError, '--profile aot-cpu'):
            require_ready(self.root, 'aot-cpu')
        layout.receipt.write_text(layout.fingerprint + '\n')
        with (mock.patch.object(build, 'ROOT', self.root), mock.patch.object(loader, '_prepared', None),
              mock.patch.object(loader, '_native', None), mock.patch.object(loader, 'PACKAGE_DIR', self.root),
              mock.patch.object(build, 'command') as run,
              mock.patch.object(build, 'registration_path', return_value=self.root / 'deps.lock'),
              mock.patch.dict('os.environ', HEFRA_PROFILE='aot-cuda')):
            path = build.build_native(profile='aot-cpu')
            configure = run.call_args_list[0].args[1]
            self.assertIn('aot-cpu', configure)
            self.assertIn(f'-DMLIR_DIR={layout.llvm_build}/lib/cmake/mlir', configure)
            self.assertEqual(path.parent, self.root / 'build/profiles')
            self.assertNotIn('gpu', loader.selected_components()['dialects'])
