import hashlib
import os
import signal
import sys
import sysconfig
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

from hefra import __main__ as launcher
from hefra import build


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.executable = self.root / "build" / "release" / "hefra"
        self.env = {"HEFRA_EXECUTABLE": "/old/hefra", "HEFRA_TEST_MARKER": "keep"}
        self.enterContext(mock.patch.dict(os.environ, self.env, clear=True))
        self.enterContext(redirect_stdout(StringIO()))
        self.stderr = self.enterContext(redirect_stderr(StringIO()))
        self.build_native = self.enterContext(
            mock.patch.object(launcher, "build_native", return_value=self.executable)
        )
        self.run_program = self.enterContext(mock.patch.object(launcher.subprocess, "run"))
        self.run_program.return_value.returncode = 0
        self.child_env = dict(self.env, HEFRA_EXECUTABLE=str(self.executable))

    def test_default_builds_then_runs_python_demo(self):
        steps = mock.Mock()
        steps.attach_mock(self.build_native, "build")
        with mock.patch.object(launcher.runpy, "run_path") as run:
            steps.attach_mock(run, "run")
            self.assertEqual(launcher.main([]), 0)
        self.assertEqual(steps.mock_calls, [
            mock.call.build(
                dialects=None, passes=None, extensions=None,
                script_extension=None, extra_extensions=(),
            ),
            mock.call.run(str(launcher.ROOT / "examples" / "hello.py"), run_name="__main__"),
        ])
        self.run_program.assert_not_called()

    def test_native_demo_builds_then_runs_executable(self):
        steps = mock.Mock()
        steps.attach_mock(self.build_native, "build")
        steps.attach_mock(self.run_program, "run")

        self.assertEqual(launcher.main(["--native-demo"]), 0)

        self.assertEqual(steps.mock_calls, [
            mock.call.build(
                dialects=None, passes=None, extensions=None,
                script_extension=None, extra_extensions=(),
            ),
            mock.call.run([str(self.executable)], env=self.child_env),
        ])
        self.assertEqual(dict(os.environ), self.env)

    def test_script_in_extension_dir_auto_detects_script_extension(self):
        cse_script = launcher.ROOT / "examples" / "cse_demo" / "run.py"
        with mock.patch.object(launcher.runpy, "run_path") as run:
            self.assertEqual(launcher.main([
                "--dialects", "arith,func", "--passes", "cse", str(cse_script),
            ]), 0)
        run.assert_called_once_with(str(cse_script.resolve()), run_name="__main__")
        self.build_native.assert_called_once_with(
            dialects="arith,func",
            passes="cse",
            extensions=None,
            script_extension="examples/cse_demo",
            extra_extensions=(),
        )

    def test_script_uses_absolute_path_and_passes_arguments_unchanged(self):
        script = self.root / "example script.py"
        script.touch()
        arguments = ["--build-only", "--", "two words", ""]

        def run_script(path, *, run_name):
            self.assertEqual((path, run_name), (str(script), "__main__"))
            self.assertEqual(sys.argv, [str(script), *arguments])
            self.assertEqual(sys.path[0], str(script.parent))
            self.assertEqual(dict(os.environ), self.child_env)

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
        self.run_program.assert_not_called()
        self.assertEqual(dict(os.environ), self.env)

    def test_missing_script_is_rejected_before_build(self):
        script = self.root / "missing.py"
        with self.assertRaises(SystemExit) as error:
            launcher.main([str(script)])

        self.assertEqual(error.exception.code, 2)
        self.assertIn(str(script), self.stderr.getvalue())
        self.build_native.assert_not_called()
        self.run_program.assert_not_called()

    def test_build_only_does_not_run_program(self):
        self.assertEqual(launcher.main(["--build-only"]), 0)

        self.build_native.assert_called_once_with(
            dialects=None, passes=None, extensions=None,
            script_extension=None, extra_extensions=(),
        )
        self.run_program.assert_not_called()

    def test_build_oserror_does_not_run_program(self):
        self.build_native.side_effect = OSError("cannot open build lock")

        self.assertEqual(launcher.main([]), 1)

        self.assertIn("Program was not started", self.stderr.getvalue())
        self.run_program.assert_not_called()

    def test_returns_child_exit_status(self):
        for returncode, expected in [(23, 23), (-signal.SIGTERM, 128 + signal.SIGTERM)]:
            with self.subTest(returncode=returncode):
                self.run_program.return_value.returncode = returncode
                self.assertEqual(launcher.main(["--native-demo"]), expected)

    def test_subprocess_start_error_returns_one(self):
        self.run_program.side_effect = OSError("permission denied")

        self.assertEqual(launcher.main(["--native-demo"]), 1)

        self.assertIn("Could not start program: permission denied", self.stderr.getvalue())


class NativeBuildTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(mock.patch.object(build, "ROOT", self.root))
        self.enterContext(mock.patch.object(build, "_prepared", None))
        self.enterContext(mock.patch.object(build, "_native", None))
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
        self.executable = self.release_build / "hefra"
        self.release_build.mkdir(parents=True)

    def make_executable(self):
        self.executable.write_text("fake native executable", encoding="utf-8")
        self.executable.chmod(0o700)
        extension = build.registration_path(self.release_build)
        extension.parent.mkdir(parents=True)
        extension.touch()

    def test_build_order_with_receipt_and_no_llvm_source_or_cache(self):
        self.make_executable()
        self.assertEqual(build.build_native(), self.executable)

        commands = [call.args[1] for call in self.command.call_args_list]
        self.assertEqual(commands, [
            [
                "cmake", "--preset", "release", "-B", str(self.release_build),
                f"-DMLIR_DIR={self.llvm_build / 'lib/cmake/mlir'}",
                f"-DLLVM_DIR={self.llvm_build / 'lib/cmake/llvm'}",
                f"-DPython3_EXECUTABLE={sys.executable}",
                f"-DPython3_INCLUDE_DIR={sysconfig.get_path('include')}",
                "-DHEFRA_DIALECTS=", "-DHEFRA_PASSES=", "-DHEFRA_EXTENSIONS=",
            ],
            [
                "cmake", f"-DLLVM_BUILD_DIR={self.llvm_build}",
                f"-DHEFRA_BUILD_DIR={self.release_build}", "-DJOBS=5",
                "-P", str(self.root / "cmake" / "BuildMLIR.cmake"),
            ],
            ["cmake", "--build", str(self.release_build), "--parallel", "5", "--target", "hefra", "HefraPythonModules"],
        ])

    def test_scoped_script_extension_build_uses_separate_profile(self):
        self.make_executable()
        demo_cpp = self.root / "examples" / "cse_demo" / "MarkModule.cpp"
        demo_cpp.parent.mkdir(parents=True)
        demo_cpp.write_text("HEFRA_REGISTER_PASSES(r) {}\n", encoding="utf-8")

        with self.assertRaisesRegex(build.BuildError, "Expected executable is missing"):
            build.build_native(script_extension="examples/cse_demo")
        configure = self.command.call_args_list[0].args[1]
        build_path = Path(configure[configure.index("-B") + 1])
        self.assertEqual(build_path.parent, self.root / "build" / "profiles")
        self.assertIn("-DHEFRA_EXTENSIONS=examples/cse_demo", configure)

    def test_missing_receipt_fails_before_cmake_despite_existing_executable(self):
        self.make_executable()
        self.ready_lock.unlink()

        with self.assertRaisesRegex(build.BuildError, r"\./scripts/init"):
            build.build_native()

        self.command.assert_not_called()

    def test_stale_receipt_fails_before_cmake_despite_existing_executable(self):
        self.make_executable()
        self.deps_lock.write_bytes(self.deps_lock.read_bytes() + b"\n")

        with self.assertRaisesRegex(build.BuildError, r"\./scripts/init"):
            build.build_native()

        self.command.assert_not_called()

    def test_unknown_selection_fails_before_cmake(self):
        with self.assertRaisesRegex(ValueError, "not_declared"):
            build.build_native(passes="not_declared")
        self.command.assert_not_called()

        with self.assertRaisesRegex(ValueError, "missing_ext"):
            build.build_native(extensions="missing_ext")
        self.command.assert_not_called()

    def test_failed_rebuild_does_not_launch_existing_executable(self):
        self.make_executable()
        self.command.side_effect = [None, build.BuildError("MLIR build failed")]

        stderr = StringIO()
        with mock.patch.object(launcher.subprocess, "run") as run, redirect_stderr(stderr):
            self.assertEqual(launcher.main(["--native-demo"]), 1)

        self.assertEqual(self.command.call_count, 2)
        self.assertTrue(os.access(self.executable, os.X_OK))
        run.assert_not_called()
        self.assertIn("MLIR build failed", stderr.getvalue())
        self.assertIn("Program was not started", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
