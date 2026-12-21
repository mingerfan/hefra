import hashlib
import os
import sys
import sysconfig
import tempfile
from types import ModuleType
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

from hefra import __main__ as launcher
from hefra._build import build
from hefra._native import loader
from hefra._native.errors import BuildError


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.build_dir = self.root / "build" / "release"
        self.env = {"HEFRA_TEST_MARKER": "keep"}
        self.enterContext(mock.patch.dict(os.environ, self.env, clear=True))
        self.enterContext(redirect_stdout(StringIO()))
        self.stderr = self.enterContext(redirect_stderr(StringIO()))
        self.cse_script = self.root / "examples" / "cse_demo" / "run.py"
        self.cse_script.parent.mkdir(parents=True)
        self.cse_script.touch()
        (self.cse_script.parent / "MarkModule.cpp").write_text('HEFRA_REGISTER_PASSES(r) {}\n', encoding="utf-8")
        self.enterContext(mock.patch.object(launcher, "is_packaged_install", return_value=False))
        self.enterContext(mock.patch.object(build, "ROOT", self.root))
        self.build_native = self.enterContext(
            mock.patch.object(build, "build_native", return_value=self.build_dir)
        )

    def test_no_args_is_rejected_before_build(self):
        with mock.patch.object(launcher.runpy, "run_path") as run:
            with self.assertRaises(SystemExit) as error:
                launcher.main([])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("--build-only", self.stderr.getvalue())
        self.build_native.assert_not_called()
        run.assert_not_called()

    def test_script_in_extension_dir_auto_detects_script_extension(self):
        cse_script = self.cse_script
        steps = mock.Mock()
        steps.attach_mock(self.build_native, "build")
        with mock.patch.object(launcher.runpy, "run_path") as run:
            steps.attach_mock(run, "run")
            self.assertEqual(launcher.main([
                "--dialects", "arith,func", "--passes", "cse", str(cse_script),
            ]), 0)
        self.assertEqual(steps.mock_calls, [
            mock.call.build(
                dialects="arith,func",
                passes="cse",
                extensions=None,
                script_extension="examples/cse_demo",
                extra_extensions=(),
            ),
            mock.call.run(str(cse_script.resolve()), run_name="__main__"),
        ])

    def test_script_uses_absolute_path_and_passes_arguments_unchanged(self):
        script = self.root / "example script.py"
        script.touch()
        arguments = ["--build-only", "--", "two words", ""]

        def run_script(path, *, run_name):
            self.assertEqual((path, run_name), (str(script), "__main__"))
            self.assertEqual(sys.argv, [str(script), *arguments])
            self.assertEqual(sys.path[0], str(script.parent))
            self.assertEqual(dict(os.environ), self.env)

        with mock.patch.object(launcher.runpy, "run_path", side_effect=run_script) as run:
            self.assertEqual(launcher.main([
                "--extensions", "all", "--extra-ext", "examples/cse_demo",
                "--dialects", "arith,func", "--passes", "cse",
                os.path.relpath(script), *arguments,
            ]), 0)
        run.assert_called_once()
        self.build_native.assert_called_once_with(
            dialects="arith,func",
            passes="cse",
            extensions="all",
            script_extension=None,
            extra_extensions=("examples/cse_demo",),
        )
        self.assertEqual(dict(os.environ), self.env)

    def test_missing_script_is_rejected_before_build(self):
        script = self.root / "missing.py"
        with mock.patch.object(launcher.runpy, "run_path") as run:
            with self.assertRaises(SystemExit) as error:
                launcher.main([str(script)])

        self.assertEqual(error.exception.code, 2)
        self.assertIn(str(script), self.stderr.getvalue())
        self.build_native.assert_not_called()
        run.assert_not_called()

    def test_build_only_does_not_run_program(self):
        with mock.patch.object(launcher.runpy, "run_path") as run:
            self.assertEqual(launcher.main(["--build-only"]), 0)
            self.build_native.assert_called_once_with(
                dialects=None, passes=None, extensions=None,
                script_extension=None, extra_extensions=(),
            )
            self.build_native.reset_mock()

            self.assertEqual(launcher.main(["--build-only", str(self.cse_script)]), 0)
            self.build_native.assert_called_once_with(
                dialects=None, passes=None, extensions=None,
                script_extension="examples/cse_demo", extra_extensions=(),
            )
            run.assert_not_called()

    def test_build_oserror_does_not_run_program(self):
        script = self.root / "demo.py"
        script.touch()
        self.build_native.side_effect = OSError("cannot open build lock")

        with mock.patch.object(launcher.runpy, "run_path") as run:
            self.assertEqual(launcher.main([str(script)]), 1)

        self.assertIn("Program was not started", self.stderr.getvalue())
        run.assert_not_called()


class NativeBuildTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(mock.patch.object(build, "ROOT", self.root))
        self.enterContext(mock.patch.object(loader, "_prepared", None))
        self.enterContext(mock.patch.object(loader, "_native", None))
        self.enterContext(mock.patch.object(loader, "PACKAGE_DIR", self.root / "python-core"))
        self.enterContext(mock.patch.dict(os.environ, {"HEFRA_JOBS": "5"}, clear=True))
        self.enterContext(mock.patch.object(build.shutil, "which", return_value="/fake/tool"))
        self.command = self.enterContext(mock.patch.object(build, "command"))

        for filename in ("CMakeLists.txt", "CMakePresets.json"):
            (self.root / filename).touch()
        lock_contents = b"# Test dependency lock\n"
        self.deps_lock = self.root / "deps.lock"
        self.deps_lock.write_bytes(lock_contents)
        self.ready_lock = self.root / ".deps" / "ready.lock"
        self.ready_lock.parent.mkdir()
        self.ready_lock.write_text(hashlib.sha256(lock_contents).hexdigest() + "\n", encoding="ascii")
        # Leave the LLVM source tree and build cache absent.
        self.llvm_build = self.root / "build" / "llvm"
        self.release_build = self.root / "build" / "release"
        self.release_build.mkdir(parents=True)

    def make_bundle(self):
        extension = loader.registration_path(self.release_build)
        extension.parent.mkdir(parents=True, exist_ok=True)
        extension.touch()
        return extension

    def test_build_order_with_receipt_and_no_llvm_source_or_cache(self):
        self.make_bundle()
        self.assertEqual(build.build_native(), self.release_build)

        commands = [call.args[1] for call in self.command.call_args_list]
        self.assertEqual(commands, [
            [
                "cmake", "--preset", "release", "-B", str(self.release_build),
                f"-DMLIR_DIR={self.llvm_build / 'lib/cmake/mlir'}",
                f"-DLLVM_DIR={self.llvm_build / 'lib/cmake/llvm'}",
                f"-DPython3_EXECUTABLE={sys.executable}",
                f"-DPython3_INCLUDE_DIR={sysconfig.get_path('include')}",
                "-DHEFRA_DIALECTS=", "-DHEFRA_PASSES=", "-DHEFRA_EXTENSIONS=", "-DHEFRA_ENABLE_PROFILER=OFF",
            ],
            [
                "cmake", f"-DLLVM_BUILD_DIR={self.llvm_build}",
                f"-DHEFRA_BUILD_DIR={self.release_build}", "-DJOBS=5",
                "-P", str(self.root / "cmake" / "BuildMLIR.cmake"),
            ],
            ["cmake", "--build", str(self.release_build), "--parallel", "5", "--target", "HefraPythonModules"],
        ])

    def test_scoped_script_extension_build_uses_separate_profile(self):
        self.make_bundle()
        demo_cpp = self.root / "examples" / "cse_demo" / "MarkModule.cpp"
        demo_cpp.parent.mkdir(parents=True)
        demo_cpp.write_text("HEFRA_REGISTER_PASSES(r) {}\n", encoding="utf-8")

        with self.assertRaisesRegex(BuildError, "Expected registration extension is missing"):
            build.build_native(script_extension="examples/cse_demo")
        configure = self.command.call_args_list[0].args[1]
        build_path = Path(configure[configure.index("-B") + 1])
        self.assertEqual(build_path.parent, self.root / "build" / "profiles")
        self.assertIn("-DHEFRA_EXTENSIONS=examples/cse_demo", configure)

    def test_missing_receipt_fails_before_cmake_despite_existing_bundle(self):
        self.make_bundle()
        self.ready_lock.unlink()

        with self.assertRaisesRegex(BuildError, r"\./scripts/init"):
            build.build_native()

        self.command.assert_not_called()

    def test_stale_receipt_fails_before_cmake_despite_existing_bundle(self):
        self.make_bundle()
        self.deps_lock.write_bytes(self.deps_lock.read_bytes() + b"\n")

        with self.assertRaisesRegex(BuildError, r"\./scripts/init"):
            build.build_native()

        self.command.assert_not_called()

    def test_unknown_selection_fails_before_cmake(self):
        with self.assertRaisesRegex(ValueError, "not_declared"):
            build.build_native(passes="not_declared")
        self.command.assert_not_called()

        with self.assertRaisesRegex(ValueError, "missing_ext"):
            build.build_native(extensions="missing_ext")
        self.command.assert_not_called()

    def test_failed_rebuild_does_not_launch_script_despite_existing_bundle(self):
        bundle = self.make_bundle()
        script = self.root / "run.py"
        script.write_text("raise AssertionError('must not run')\n", encoding="utf-8")
        self.command.side_effect = [None, BuildError("MLIR build failed")]

        stderr = StringIO()
        with mock.patch.object(launcher.runpy, "run_path") as run, redirect_stderr(stderr):
            self.assertEqual(launcher.main([str(script)]), 1)

        self.assertEqual(self.command.call_count, 2)
        self.assertTrue(bundle.is_file())
        run.assert_not_called()
        self.assertIn("MLIR build failed", stderr.getvalue())
        self.assertIn("Program was not started", stderr.getvalue())

    def test_load_native_registers_upstream_passes_on_bootstrap(self):
        extension = self.make_bundle()
        fake_reg = ModuleType("hefra._mlir._mlir_libs._hefraRegistration")
        fake_reg.__file__ = str(extension)
        fake_reg.register_passes = mock.Mock()

        original_path = list(sys.modules["hefra"].__path__)
        try:
            with mock.patch.dict(sys.modules), mock.patch.object(
                loader.importlib, "import_module", return_value=fake_reg,
            ) as imp:
                # Simulate a fresh bootstrap even when an earlier native test
                # loaded the real profile. patch.dict restores it on exit.
                sys.modules.pop("hefra._mlir", None)
                sys.modules.pop("hefra._mlir._mlir_libs._hefraRegistration", None)
                sys.modules.pop("hefra._mlir._mlir_libs._mlir", None)
                loaded = loader.load_native()
                self.assertIs(loaded, fake_reg)
                imp.assert_called_once_with("hefra._mlir._mlir_libs._hefraRegistration")
                fake_reg.register_passes.assert_called_once_with()
                # Repeated load_native() returns cached module without re-registering.
                self.assertIs(loader.load_native(), fake_reg)
                fake_reg.register_passes.assert_called_once_with()
        finally:
            sys.modules["hefra"].__path__[:] = original_path


if __name__ == "__main__":
    unittest.main()
