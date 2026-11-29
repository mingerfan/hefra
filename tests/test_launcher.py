import os
import signal
import sys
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
            mock.call.build(dialects=None, passes=None),
            mock.call.run(str(launcher.ROOT / "examples" / "hello.py"), run_name="__main__"),
        ])
        self.run_program.assert_not_called()

    def test_native_demo_builds_then_runs_executable(self):
        steps = mock.Mock()
        steps.attach_mock(self.build_native, "build")
        steps.attach_mock(self.run_program, "run")

        self.assertEqual(launcher.main(["--native-demo"]), 0)

        self.assertEqual(steps.mock_calls, [
            mock.call.build(dialects=None, passes=None),
            mock.call.run([str(self.executable)], env=self.child_env),
        ])
        self.assertEqual(dict(os.environ), self.env)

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
                "--dialects", "arith,func", "--passes", "cse", os.path.relpath(script), *arguments,
            ]), 0)
        run.assert_called_once()
        self.build_native.assert_called_once_with(dialects="arith,func", passes="cse")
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

        self.build_native.assert_called_once_with(dialects=None, passes=None)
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

        for filename in (
            "CMakeLists.txt", "CMakePresets.json",
            "llvm-project/llvm/CMakeLists.txt", "llvm-project/mlir/CMakeLists.txt",
        ):
            path = self.root / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        self.llvm_build = self.root / "build" / "llvm"
        self.release_build = self.root / "build" / "release"
        self.executable = self.release_build / "hefra"
        self.release_build.mkdir(parents=True)

    def make_executable(self):
        self.executable.write_text("fake native executable", encoding="utf-8")
        self.executable.chmod(0o700)
        extension = build.extension_path(self.release_build)
        extension.parent.mkdir(parents=True)
        extension.touch()

    def test_build_order_and_llvm_cache_reuse(self):
        self.make_executable()
        self.assertEqual(build.build_native(), self.executable)

        configure = [
            "cmake", "-S", str(self.root / "llvm-project" / "llvm"),
            "-B", str(self.llvm_build), "-G", "Ninja",
        ]
        commands = [call.args[1] for call in self.command.call_args_list]
        self.assertEqual(commands[0][:len(configure)], configure)
        self.assertIn("-DLLVM_ENABLE_PROJECTS=mlir", commands[0][len(configure):])
        self.assertEqual(commands[1:], [
            [
                "cmake", "--preset", "release", "-B", str(self.release_build),
                f"-DMLIR_DIR={self.llvm_build / 'lib/cmake/mlir'}",
                f"-DLLVM_DIR={self.llvm_build / 'lib/cmake/llvm'}",
                f"-DPython3_EXECUTABLE={sys.executable}", "-DHEFRA_DIALECTS=", "-DHEFRA_PASSES=",
            ],
            [
                "cmake", f"-DLLVM_BUILD_DIR={self.llvm_build}",
                f"-DHEFRA_BUILD_DIR={self.release_build}", "-DJOBS=5",
                "-P", str(self.root / "cmake" / "BuildMLIR.cmake"),
            ],
            ["cmake", "--build", str(self.release_build), "--parallel", "5", "--target", "hefra", "_native"],
        ])

        self.llvm_build.mkdir()
        cache = self.llvm_build / "CMakeCache.txt"
        cache_contents = "CMAKE_BUILD_TYPE:STRING=Debug\n"
        cache.write_text(cache_contents, encoding="utf-8")
        self.command.reset_mock()

        self.assertEqual(build.build_native(), self.executable)

        self.assertEqual(
            [call.args[1] for call in self.command.call_args_list], [configure, *commands[1:]]
        )
        self.assertEqual(cache.read_text(encoding="utf-8"), cache_contents)

    def test_unknown_selection_fails_before_cmake(self):
        with self.assertRaisesRegex(ValueError, "not_declared"):
            build.build_native(passes="not_declared")
        self.command.assert_not_called()

    def test_failed_rebuild_does_not_launch_existing_executable(self):
        self.make_executable()
        self.command.side_effect = [None, None, build.BuildError("MLIR build failed")]

        stderr = StringIO()
        with mock.patch.object(launcher.subprocess, "run") as run, redirect_stderr(stderr):
            self.assertEqual(launcher.main([]), 1)

        self.assertEqual(self.command.call_count, 3)
        self.assertTrue(os.access(self.executable, os.X_OK))
        run.assert_not_called()
        self.assertIn("MLIR build failed", stderr.getvalue())
        self.assertIn("Program was not started", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
