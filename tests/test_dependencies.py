"""Exercise the bootstrap protocol without downloading or compiling LLVM."""

import io
from pathlib import Path
import runpy
import subprocess
import tarfile
import tempfile
import unittest
from unittest import mock

from hefra._build.dependencies import DependencyError, lock_digest, require_ready
from hefra._build.profiles import resolve_profile


ROOT = Path(__file__).resolve().parents[1]
INIT = runpy.run_path(str(ROOT / "scripts" / "init"))


class InitializationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "deps.lock").write_bytes((ROOT / "deps.lock").read_bytes())
        self.receipt = self.root / ".deps" / "ready.lock"
        self.version = INIT["read_lock"](self.root)[0]
        self.source = self.receipt.parent / f"llvm-project-{self.version}"
        self.llvm_build = self.root / "build" / "llvm"
        self.enterContext(mock.patch.object(INIT["shutil"], "which", return_value="/fake/tool"))
        self.cmake = self.enterContext(mock.patch.object(INIT["subprocess"], "run", side_effect=self.fake_cmake))
        self.enterContext(mock.patch("builtins.print"))
        self.download_fails = False
        self.configure_fails = False
        self.change_lock = False

    def fake_cmake(self, args, *, check):
        self.assertTrue(check)
        self.assertFalse(self.receipt.exists())
        if args[-1].endswith("/DownloadLLVM.cmake"):
            if self.download_fails:
                raise subprocess.CalledProcessError(1, args)
            archive = Path(next(arg.split("=", 1)[1] for arg in args if arg.startswith("-DARCHIVE=")))
            root = f"llvm-project-{self.version}.src"
            with tarfile.open(archive, "w:xz") as tar:
                for name in ("llvm/CMakeLists.txt", "mlir/CMakeLists.txt", "mlir/test/input.mlir", "clang/input.cpp"):
                    member = tarfile.TarInfo(f"{root}/{name}")
                    member.size = 1
                    tar.addfile(member, io.BytesIO(b"\n"))
        else:
            self.assertEqual(Path(args[2]), self.source / "llvm")
            if self.configure_fails:
                raise subprocess.CalledProcessError(1, args)
            for name in ("build.ninja", "lib/cmake/llvm/LLVMConfig.cmake", "lib/cmake/mlir/MLIRConfig.cmake"):
                path = self.llvm_build / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            targets = next(arg[2:] for arg in args if arg.startswith('-DLLVM_TARGETS_TO_BUILD:'))
            (self.llvm_build / "CMakeCache.txt").write_text(
                f"CMAKE_HOME_DIRECTORY:INTERNAL={self.source / 'llvm'}\n{targets}\n", encoding="utf-8"
            )
            if self.change_lock:
                with (self.root / "deps.lock").open("a", encoding="utf-8") as stream:
                    stream.write("\n# changed during configure\n")

    def test_first_initialization_is_idempotent_and_fast_check_trusts_receipt(self):
        INIT["initialize"](self.root)
        self.assertEqual(self.cmake.call_count, 2)
        self.assertFalse((self.source / "clang").exists())
        self.assertFalse((self.source / "mlir" / "test").exists())
        self.assertEqual(self.receipt.read_text(), lock_digest(self.root) + "\n")
        self.assertEqual(set(self.receipt.parent.iterdir()), {self.source, self.receipt})
        INIT["initialize"](self.root)
        self.assertEqual(self.cmake.call_count, 2)
        (self.llvm_build / "build.ninja").unlink()
        require_ready(self.root)  # A receipt is not an ongoing integrity check.
        INIT["initialize"](self.root)
        self.assertEqual(self.cmake.call_count, 3)
        require_ready(self.root)

    def test_profile_switch_reuses_source_but_never_reuses_another_configuration(self):
        INIT['initialize'](self.root)
        self.assertEqual(self.cmake.call_count, 2)
        default_receipt = self.receipt
        for name in ('aot-cpu', 'aot-cuda'):
            selected = resolve_profile(name)
            layout = selected.layout(self.root, lock_digest(self.root))
            self.receipt, self.llvm_build = layout.receipt, layout.llvm_build
            self.cmake.reset_mock()
            INIT['initialize'](self.root, name)
            INIT['initialize'](self.root, name)
            self.cmake.assert_called_once()
            self.assertIn(f'-DLLVM_TARGETS_TO_BUILD:STRING={selected.llvm_targets}', self.cmake.call_args.args[0])
            self.assertEqual(require_ready(self.root, name), layout)
            cache = self.llvm_build / 'CMakeCache.txt'
            cache.write_text(cache.read_text().replace('STRING=Native', 'STRING=wrong'))
            INIT['initialize'](self.root, name)
            self.assertEqual(self.cmake.call_count, 2)
        self.assertEqual(default_receipt.read_text(), lock_digest(self.root) + '\n')

    def test_failed_download_leaves_no_source_or_receipt(self):
        self.download_fails = True
        with self.assertRaises(subprocess.CalledProcessError):
            INIT["initialize"](self.root)
        self.assertFalse(self.source.exists())
        self.assertEqual(list(self.receipt.parent.iterdir()), [])
        with self.assertRaisesRegex(DependencyError, "not initialized"):
            require_ready(self.root)

    def test_failed_configuration_leaves_verified_sources_but_no_receipt(self):
        self.configure_fails = True
        with self.assertRaises(subprocess.CalledProcessError):
            INIT["initialize"](self.root)
        self.assertTrue(self.source.is_dir())
        self.assertFalse(self.receipt.exists())
        self.configure_fails = False
        INIT["initialize"](self.root)
        self.assertEqual(self.cmake.call_count, 3)  # The retry does not download again.
        require_ready(self.root)

    def test_lock_change_during_initialization_does_not_publish_receipt(self):
        self.change_lock = True
        with self.assertRaisesRegex(DependencyError, "changed during initialization"):
            INIT["initialize"](self.root)
        self.assertFalse(self.receipt.exists())

    def test_migration_does_not_overwrite_existing_cache(self):
        self.llvm_build.mkdir(parents=True)
        cache = self.llvm_build / "CMakeCache.txt"
        existing = "CMAKE_HOME_DIRECTORY:INTERNAL=/some/other/llvm\n"
        cache.write_text(existing, encoding="utf-8")
        with self.assertRaisesRegex(DependencyError, "Move that build directory aside"):
            INIT["initialize"](self.root)
        self.assertEqual(cache.read_text(), existing)
        self.cmake.assert_not_called()
        self.assertFalse(self.receipt.exists())
