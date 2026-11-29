"""Build orchestration tests: no real compiler, source download or build lock."""

from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import textwrap
from types import SimpleNamespace
import unittest
from unittest import mock

from hefra import build, components


_MISSING = object()


class NativeBuildTest(unittest.TestCase):
    def setUp(self):
        self.manifest = components.read_manifest()
        self.events = []
        self.commands = []
        self.native = SimpleNamespace(component_snapshot=deepcopy(self.manifest))
        self.loader = mock.Mock()
        self.loader.exec_module.side_effect = lambda module: self.events.append("exec_module")
        self.spec = SimpleNamespace(loader=self.loader)
        self.enterContext(mock.patch.object(build, "_native", None))
        old_module = sys.modules.pop("hefra._native", _MISSING)

        def restore_module():
            sys.modules.pop("hefra._native", None)
            if old_module is not _MISSING:
                sys.modules["hefra._native"] = old_module

        self.addCleanup(restore_module)
        self.enterContext(mock.patch.dict(os.environ, {"HEFRA_JOBS": "3"}))
        self.enterContext(mock.patch.object(build, "LLVM_BUILD", Path("/mock/llvm-build")))
        self.enterContext(mock.patch.object(build, "PROJECT_BUILD", Path("/mock/project-build")))
        self.checkout = self.enterContext(mock.patch.object(build, "require_checkout"))
        self.read_manifest = self.enterContext(
            mock.patch.object(build, "read_manifest", return_value=self.manifest)
        )
        self.find_spec = self.enterContext(mock.patch.object(
            build.importlib.util, "find_spec", return_value=SimpleNamespace(name="jinja2")
        ))
        self.which = self.enterContext(
            mock.patch.object(build.shutil, "which", side_effect=lambda tool: f"/mock/bin/{tool}")
        )
        self.source = self.enterContext(
            mock.patch.object(build, "source_directory", side_effect=self.select_source)
        )

        @contextmanager
        def lock():
            self.events.append("lock_enter")
            try:
                yield
            finally:
                self.events.append("lock_exit")

        self.lock = self.enterContext(mock.patch.object(build, "build_lock", side_effect=lock))
        self.command = self.enterContext(
            mock.patch.object(build, "command", side_effect=self.record_command)
        )
        self.status = self.enterContext(mock.patch.object(build, "status"))
        self.is_file = self.enterContext(mock.patch.object(Path, "is_file", return_value=True))
        self.enterContext(
            mock.patch.object(build.sysconfig, "get_config_var", return_value=".test.so")
        )
        self.enterContext(
            mock.patch.object(build.sysconfig, "get_path", return_value="/mock/python/include")
        )
        self.spec_from_file = self.enterContext(mock.patch.object(
            build.importlib.util, "spec_from_file_location", side_effect=self.make_spec
        ))
        self.module_from_spec = self.enterContext(mock.patch.object(
            build.importlib.util, "module_from_spec", side_effect=self.make_module
        ))
        # Fail closed if an orchestration regression escapes the mocks above.
        self.enterContext(mock.patch.object(
            build.subprocess, "Popen", side_effect=AssertionError("Real build forbidden in unit tests")
        ))
        self.enterContext(mock.patch(
            "urllib.request.urlopen", side_effect=AssertionError("Download forbidden in unit tests")
        ))
        self.enterContext(mock.patch.object(
            build.fcntl, "flock", side_effect=AssertionError("Real build lock forbidden in unit tests")
        ))

    def select_source(self):
        self.events.append("source")
        return Path("/mock/llvm-source")

    def record_command(self, label, args):
        self.events.append(f"command:{len(self.commands) + 1}")
        self.commands.append((label, args))
        return False

    def make_spec(self, name, path):
        self.events.append("spec_from_file_location")
        return self.spec

    def make_module(self, spec):
        self.events.append("module_from_spec")
        return self.native

    def test_builds_explicit_targets_before_any_native_initialization(self):
        self.assertIs(build.load_native(), self.native)
        self.assertEqual(self.events, [
            "source", "lock_enter", "command:1", "command:2", "command:3", "command:4",
            "spec_from_file_location", "module_from_spec", "exec_module", "lock_exit",
        ])
        self.checkout.assert_called_once_with()
        self.find_spec.assert_called_once_with("jinja2")
        self.source.assert_called_once_with()
        self.assertEqual(self.which.call_args_list, [mock.call("cmake"), mock.call("ninja")])
        self.assertEqual(self.commands[0][1][:5], [
            "cmake", "-S", "/mock/llvm-source/llvm", "-B", "/mock/llvm-build",
        ])
        self.assertEqual(self.commands[1][1], [
            "cmake", "--build", "/mock/llvm-build", "--target",
            "MLIRIR", "MLIRParser", "MLIRPass", "MLIRArithDialect", "MLIRFuncDialect",
            "MLIRTransforms", "--parallel", "3",
        ])
        self.assertEqual(self.commands[2][1], [
            "cmake", "--preset", "release", "-B", "/mock/project-build",
            f"-DPython3_EXECUTABLE={sys.executable}",
            "-DPython3_INCLUDE_DIR=/mock/python/include",
            "-DMLIR_DIR=/mock/llvm-build/lib/cmake/mlir",
            "-DLLVM_DIR=/mock/llvm-build/lib/cmake/llvm",
        ])
        self.assertEqual(self.commands[3][1], [
            "cmake", "--build", "/mock/project-build", "--target", "_native", "--parallel", "3",
        ])
        for index, (label, _) in enumerate(self.commands, start=1):
            self.assertTrue(label.startswith(f"[{index}/4] "), label)
        self.spec_from_file.assert_called_once_with(
            "hefra._native", Path("/mock/project-build/python/hefra/_native.test.so")
        )
        self.assertIs(build._native, self.native)
        self.assertIs(sys.modules["hefra._native"], self.native)

    def test_existing_binary_still_checks_both_incremental_targets_when_unchanged(self):
        old_module = SimpleNamespace(old=True)
        sys.modules["hefra._native"] = old_module

        def unchanged(label, args):
            self.record_command(label, args)
            return "--build" in args

        self.command.side_effect = unchanged
        self.assertIs(build.load_native(), self.native)
        target_commands = [args for _, args in self.commands if "--build" in args]
        self.assertEqual(len(target_commands), 2)
        self.assertEqual(target_commands[0][2], "/mock/llvm-build")
        self.assertEqual(target_commands[1][2], "/mock/project-build")
        self.status.assert_any_call("No compilation needed.")
        self.assertIsNot(sys.modules["hefra._native"], old_module)

    def test_only_successful_native_is_cached_in_this_process(self):
        first = build.load_native()
        # Rereading the allowlist to reject in-process changes is compatible
        # with caching native code; recompilation/reinitialization is not.
        self.read_manifest.reset_mock()
        for mocked in (
            self.checkout, self.find_spec, self.which, self.lock, self.source, self.command, self.is_file,
            self.spec_from_file, self.module_from_spec, self.loader.exec_module,
        ):
            mocked.reset_mock()
            mocked.side_effect = AssertionError("Cached native must not rebuild or reload")
        self.assertIs(build.load_native(), first)
        self.assertIs(build.load_native(), first)
        for mocked in (self.which, self.lock, self.command, self.spec_from_file):
            mocked.assert_not_called()

    def test_cached_native_rejects_manifest_changes_instead_of_rebuilding(self):
        build.load_native()
        self.read_manifest.return_value = {**self.manifest, "core_targets": ["ChangedTarget"]}
        self.command.reset_mock()
        self.module_from_spec.reset_mock()
        with self.assertRaisesRegex(build.BuildError, "changed after native loading"):
            build.load_native()
        self.command.assert_not_called()
        self.module_from_spec.assert_not_called()

    def test_rechecks_cache_after_waiting_for_build_lock(self):
        @contextmanager
        def another_thread_finished():
            build._native = self.native
            yield

        self.lock.side_effect = another_thread_finished
        self.assertIs(build.load_native(), self.native)
        self.source.assert_called_once_with()
        self.command.assert_not_called()
        self.module_from_spec.assert_not_called()

    def test_manifest_change_while_waiting_for_lock_is_rejected(self):
        @contextmanager
        def another_thread_finished():
            build._native = SimpleNamespace(component_snapshot={"different": "snapshot"})
            yield

        self.lock.side_effect = another_thread_finished
        with self.assertRaisesRegex(build.BuildError, "changed while waiting"):
            build.load_native()
        self.command.assert_not_called()
        self.module_from_spec.assert_not_called()

    def test_failure_at_any_build_stage_never_initializes_an_old_extension(self):
        for failure_stage in range(4):
            with self.subTest(stage=failure_stage + 1):
                old_module = SimpleNamespace(old=True)
                sys.modules["hefra._native"] = old_module
                self.events.clear()
                self.commands.clear()
                self.command.reset_mock()

                def fail(label, args):
                    self.record_command(label, args)
                    if len(self.commands) == failure_stage + 1:
                        raise build.BuildError("Build failed. Refusing to load an old extension.")
                    return False

                self.command.side_effect = fail
                with self.assertRaisesRegex(build.BuildError, "Refusing to load an old extension"):
                    build.load_native()
                self.assertIsNone(build._native)
                self.assertIs(sys.modules["hefra._native"], old_module)
                self.spec_from_file.assert_not_called()
                self.module_from_spec.assert_not_called()
                self.loader.exec_module.assert_not_called()
                self.assertEqual(self.events[-1], "lock_exit")

    def test_failed_first_build_is_not_cached_and_can_be_retried(self):
        self.command.side_effect = build.BuildError("temporary build failure")
        with self.assertRaises(build.BuildError):
            build.load_native()
        self.assertIsNone(build._native)
        self.module_from_spec.assert_not_called()
        self.command.side_effect = self.record_command
        self.assertIs(build.load_native(), self.native)
        self.assertEqual(len(self.commands), 4)
        self.assertEqual(self.lock.call_count, 2)

    def test_missing_abi_extension_is_not_imported(self):
        self.is_file.return_value = False
        with self.assertRaisesRegex(build.BuildError, "Built extension not found"):
            build.load_native()
        self.assertEqual(len(self.commands), 4)
        self.spec_from_file.assert_not_called()
        self.assertIsNone(build._native)
        self.assertNotIn("hefra._native", sys.modules)

    def test_unusable_import_specs_are_not_cached(self):
        for spec in (None, SimpleNamespace(loader=None)):
            with self.subTest(spec=spec):
                self.spec = spec
                with self.assertRaisesRegex(build.BuildError, "Cannot load extension"):
                    build.load_native()
                self.module_from_spec.assert_not_called()
                self.assertIsNone(build._native)
                self.assertNotIn("hefra._native", sys.modules)

    def test_import_initialization_failure_is_not_cached(self):
        self.module_from_spec.side_effect = ImportError("native initialization failed")
        with self.assertRaisesRegex(ImportError, "native initialization failed"):
            build.load_native()
        self.loader.exec_module.assert_not_called()
        self.assertIsNone(build._native)
        self.assertNotIn("hefra._native", sys.modules)

    def test_loader_execution_failure_is_not_cached(self):
        self.loader.exec_module.side_effect = ImportError("native execution failed")
        with self.assertRaisesRegex(ImportError, "native execution failed"):
            build.load_native()
        self.assertIsNone(build._native)
        self.assertNotIn("hefra._native", sys.modules)

    def test_snapshot_mismatch_is_not_published_or_cached(self):
        self.native.component_snapshot["passes"]["cse"]["factory"] = "test::OldFactory"
        with self.assertRaisesRegex(build.BuildError, "Component snapshot mismatch"):
            build.load_native()
        # CPython may initialize the extension in module_from_spec, before this check.
        self.module_from_spec.assert_called_once()
        self.loader.exec_module.assert_called_once_with(self.native)
        self.assertIsNone(build._native)
        self.assertNotIn("hefra._native", sys.modules)

    def test_extension_without_snapshot_is_rejected(self):
        del self.native.component_snapshot
        with self.assertRaisesRegex(build.BuildError, "Component snapshot mismatch"):
            build.load_native()
        self.assertIsNone(build._native)
        self.assertNotIn("hefra._native", sys.modules)

    def test_invalid_jobs_are_rejected_before_build_or_native_import(self):
        for jobs in ("0", "-1", "not-an-integer"):
            with self.subTest(jobs=jobs), mock.patch.dict(os.environ, {"HEFRA_JOBS": jobs}):
                with self.assertRaises(ValueError):
                    build.load_native()
        self.source.assert_not_called()
        self.lock.assert_not_called()
        self.command.assert_not_called()
        self.spec_from_file.assert_not_called()

    def test_missing_build_tool_fails_before_build_or_native_import(self):
        for missing in ("cmake", "ninja"):
            with self.subTest(tool=missing):
                self.which.side_effect = lambda tool: None if tool == missing else f"/mock/{tool}"
                with self.assertRaisesRegex(build.BuildError, f"not found: {missing}"):
                    build.load_native()
        self.source.assert_not_called()
        self.lock.assert_not_called()
        self.command.assert_not_called()
        self.spec_from_file.assert_not_called()

    def test_missing_checkout_blocks_native_before_description_dependency_or_tool_checks(self):
        self.checkout.side_effect = build.BuildError("editable source checkout required")
        with self.assertRaisesRegex(build.BuildError, "editable source checkout"):
            build.load_native()
        for operation in (self.read_manifest, self.find_spec, self.which, self.lock,
                          self.source, self.command, self.spec_from_file, self.module_from_spec):
            operation.assert_not_called()
        self.assertIsNone(build._native)
        self.assertNotIn("hefra._native", sys.modules)

    def test_missing_jinja_fails_before_jobs_tools_build_and_native_initialization(self):
        self.find_spec.return_value = None
        previous = SimpleNamespace(old=True)
        sys.modules["hefra._native"] = previous
        # Dependency availability is checked even before parsing build settings.
        with mock.patch.dict(os.environ, {"HEFRA_JOBS": "not-an-integer"}):
            with self.assertRaisesRegex(build.BuildError, "Jinja2 is required.*uv sync"):
                build.load_native()
        self.find_spec.assert_called_once_with("jinja2")
        for operation in (self.which, self.lock, self.source, self.command,
                          self.spec_from_file, self.module_from_spec, self.loader.exec_module):
            operation.assert_not_called()
        self.assertIsNone(build._native)
        self.assertIs(sys.modules["hefra._native"], previous)


class CheckoutGuardTest(unittest.TestCase):
    def setUp(self):
        self.root = Path("/mock/noneditable/hefra")
        self.enterContext(mock.patch.object(build, "ROOT", self.root))
        self.exists = self.enterContext(mock.patch.object(Path, "exists", autospec=True, return_value=True))
        for operation in ("command", "source_directory", "build_lock"):
            self.enterContext(mock.patch.object(
                build, operation, side_effect=AssertionError("Checkout guard must not prepare a build")
            ))

    def test_source_checkout_requires_both_project_markers(self):
        build.require_checkout()
        self.assertEqual(self.exists.call_args_list, [
            mock.call(self.root / "CMakeLists.txt"), mock.call(self.root / "pyproject.toml"),
        ])

    def test_missing_project_marker_explains_editable_installation(self):
        for missing in ("CMakeLists.txt", "pyproject.toml"):
            with self.subTest(missing=missing):
                self.exists.side_effect = lambda path: path != self.root / missing
                with self.assertRaises(build.BuildError) as error:
                    build.require_checkout()
                message = str(error.exception)
                self.assertIn("editable source checkout", message)
                self.assertIn("uv sync", message)
                self.assertIn("python -m pip install -e .", message)


class SourceDirectorySafetyTest(unittest.TestCase):
    def setUp(self):
        self.workspace = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.root = self.workspace / "hefra"
        self.root.mkdir()
        self.default_source = self.root / "llvm-project"
        self.enterContext(mock.patch.object(build, "ROOT", self.root))
        self.enterContext(mock.patch.dict(os.environ, {"HEFRA_JOBS": "2"}))
        os.environ.pop("HEFRA_LLVM_SOURCE", None)

    def make_source(self, source, projects=("llvm", "mlir")):
        for project in projects:
            marker = source / project / "CMakeLists.txt"
            marker.parent.mkdir(parents=True)
            marker.touch()

    def forbid_source_side_effects(self):
        # Install guards after writing the fixtures. Selection must be read-only
        # and must not invoke Git, other subprocesses, or a downloader.
        for target in ("subprocess.Popen", "urllib.request.urlopen", "shutil.rmtree"):
            self.enterContext(mock.patch(target, side_effect=AssertionError(f"Unexpected {target}")))
        for method in ("open", "mkdir", "touch", "unlink", "write_text", "write_bytes"):
            self.enterContext(mock.patch.object(
                Path, method, side_effect=AssertionError(f"Source selection must not call Path.{method}")
            ))

    def assert_source_error(self, error, source, *missing_markers):
        message = str(error)
        self.assertRegex(message.lower(), r"missing|incomplete")
        self.assertIn(str(source), message)
        self.assertIn("set HEFRA_LLVM_SOURCE", message)
        for marker in missing_markers:
            self.assertIn(marker, message)

    def test_existing_default_source_is_used(self):
        self.make_source(self.default_source)
        self.forbid_source_side_effects()
        self.assertEqual(build.source_directory(), self.default_source)

    def test_override_is_expanded_and_resolved(self):
        source = self.workspace / "editable llvm"
        self.make_source(source)
        (self.workspace / "source-link").symlink_to(source, target_is_directory=True)
        os.environ.update(HOME=str(self.workspace), HEFRA_LLVM_SOURCE="~/source-link")
        self.forbid_source_side_effects()
        self.assertEqual(build.source_directory(), source)

    def test_missing_override_does_not_fall_back_to_default(self):
        self.make_source(self.default_source)
        missing_source = self.workspace / "missing llvm"
        os.environ["HEFRA_LLVM_SOURCE"] = str(missing_source)
        self.forbid_source_side_effects()
        with self.assertRaises(build.BuildError) as error:
            build.source_directory()
        self.assert_source_error(error.exception, missing_source, "llvm/CMakeLists.txt", "mlir/CMakeLists.txt")
        self.assertFalse(missing_source.exists())

    def test_incomplete_source_requires_mlir_in_addition_to_llvm(self):
        self.make_source(self.default_source, projects=("llvm",))
        self.forbid_source_side_effects()
        with self.assertRaises(build.BuildError) as error:
            build.source_directory()
        self.assert_source_error(error.exception, self.default_source, "mlir/CMakeLists.txt")
        self.assertNotIn("llvm/CMakeLists.txt", str(error.exception))

    def test_missing_default_source_fails_before_lock_or_build_directory_creation(self):
        for marker in ("CMakeLists.txt", "pyproject.toml"):
            (self.root / marker).touch()
        build_root = self.root / "build"
        self.enterContext(mock.patch.object(build, "BUILD_ROOT", build_root))
        self.enterContext(mock.patch.object(build, "_native", None))
        self.enterContext(mock.patch.object(build, "read_manifest", return_value=components.read_manifest()))
        self.enterContext(mock.patch.object(
            build.importlib.util, "find_spec", return_value=mock.sentinel.jinja2,
        ))
        self.enterContext(mock.patch.object(build.shutil, "which", return_value="/mock/tool"))
        lock = self.enterContext(mock.patch.object(
            build, "build_lock", side_effect=AssertionError("Missing source must fail before taking the build lock")
        ))
        self.forbid_source_side_effects()
        with self.assertRaises(build.BuildError) as error:
            build.load_native()
        self.assert_source_error(
            error.exception, self.default_source, "llvm/CMakeLists.txt", "mlir/CMakeLists.txt",
        )
        lock.assert_not_called()
        self.assertFalse(build_root.exists())
        self.assertFalse(self.default_source.exists())

    def test_dangling_default_source_symlink_is_not_replaced(self):
        target = self.workspace / "missing llvm"
        self.default_source.symlink_to(target, target_is_directory=True)
        self.forbid_source_side_effects()
        with self.assertRaises(build.BuildError) as error:
            build.source_directory()
        self.assert_source_error(error.exception, target)
        self.assertTrue(self.default_source.is_symlink())


class BuildLockTest(unittest.TestCase):
    def setUp(self):
        self.mkdir = self.enterContext(mock.patch.object(Path, "mkdir", autospec=True))
        self.file = mock.MagicMock()
        self.file.__enter__.return_value = self.file
        self.open = self.enterContext(mock.patch.object(Path, "open", autospec=True, return_value=self.file))
        self.flock = self.enterContext(mock.patch.object(build.fcntl, "flock"))
        self.status = self.enterContext(mock.patch.object(build, "status"))

    def test_build_directories_are_checkout_relative(self):
        self.assertEqual(build.BUILD_ROOT, build.ROOT / "build")
        self.assertEqual(build.LLVM_BUILD, build.BUILD_ROOT / "llvm")
        self.assertEqual(build.PROJECT_BUILD, build.BUILD_ROOT / "release")

    def test_wait_and_unlock_use_mocked_lock_not_a_child_process(self):
        self.flock.side_effect = [BlockingIOError(), None, None]
        with build.build_lock():
            self.assertEqual(self.flock.call_count, 2)
        self.assertEqual(self.flock.call_args_list, [
            mock.call(self.file, build.fcntl.LOCK_EX | build.fcntl.LOCK_NB),
            mock.call(self.file, build.fcntl.LOCK_EX),
            mock.call(self.file, build.fcntl.LOCK_UN),
        ])
        self.mkdir.assert_called_once_with(build.BUILD_ROOT, exist_ok=True)
        self.open.assert_called_once_with(build.BUILD_ROOT / "hefra.lock", "a")
        self.status.assert_called_once_with("Waiting for another build to finish...")

    def test_body_failure_still_unlocks(self):
        with self.assertRaisesRegex(RuntimeError, "body failed"):
            with build.build_lock():
                raise RuntimeError("body failed")
        self.assertEqual(self.flock.call_args_list, [
            mock.call(self.file, build.fcntl.LOCK_EX | build.fcntl.LOCK_NB),
            mock.call(self.file, build.fcntl.LOCK_UN),
        ])
        self.status.assert_not_called()


class CommandTest(unittest.TestCase):
    def process(self, output, code, captured):
        process = mock.MagicMock()
        process.__enter__.return_value = process
        process.stdout = io.StringIO(output)

        def wait():
            # Tool output has already been streamed, not saved until process exit.
            self.assertIn(output, captured.getvalue())
            return code

        process.wait.side_effect = wait
        return process

    def test_streams_output_and_supplies_english_ninja_environment(self):
        captured = io.StringIO()
        output = "[build 1/2 | 50%] compiling\nninja: No Work To Do.\n"
        process = self.process(output, 0, captured)
        with mock.patch.object(build.subprocess, "Popen", return_value=process) as popen:
            with redirect_stdout(captured):
                self.assertTrue(build.command("[2/4] Building...", ["cmake", "--build", "/mock"]))
        args, kwargs = popen.call_args
        self.assertEqual(args, (["cmake", "--build", "/mock"],))
        self.assertEqual(kwargs["cwd"], build.ROOT)
        self.assertEqual(kwargs["env"]["LC_ALL"], "C")
        self.assertEqual(kwargs["env"]["NINJA_STATUS"], "[build %f/%t | %p] ")
        self.assertEqual(kwargs["stdout"], subprocess.PIPE)
        self.assertEqual(kwargs["stderr"], subprocess.STDOUT)
        self.assertTrue(kwargs["text"])
        self.assertEqual(kwargs["errors"], "replace")
        self.assertIn("[hefra] [2/4] Building...", captured.getvalue())
        self.assertIn("Completed in", captured.getvalue())

    def test_changed_target_does_not_report_no_work(self):
        captured = io.StringIO()
        process = self.process("[1/1] Linking extension\n", 0, captured)
        with mock.patch.object(build.subprocess, "Popen", return_value=process):
            with redirect_stdout(captured):
                self.assertFalse(build.command("Building...", ["cmake"]))

    def test_nonzero_exit_refuses_old_extension_even_after_no_work_text(self):
        captured = io.StringIO()
        process = self.process("ninja: no work to do.\n", 7, captured)
        with mock.patch.object(build.subprocess, "Popen", return_value=process):
            with redirect_stdout(captured):
                with self.assertRaisesRegex(build.BuildError, "exit 7.*Refusing to load an old extension"):
                    build.command("Building...", ["cmake"])

    def test_start_failure_is_a_build_error(self):
        with mock.patch.object(build.subprocess, "Popen", side_effect=OSError("cannot execute")):
            with mock.patch.object(build, "status"):
                with self.assertRaisesRegex(build.BuildError, "Could not start cmake"):
                    build.command("Building...", ["cmake"])


# Each child is a fresh Python process, but all native/build/source operations
# are mocked inside it before load_native is called. No child can wait on the
# parent process's build lock or launch CMake/Ninja.
_FRESH_PROCESS = textwrap.dedent("""
    from contextlib import ExitStack, nullcontext
    from copy import deepcopy
    import importlib
    import json
    from pathlib import Path
    import sys
    from types import SimpleNamespace
    from unittest import mock
    # Install fail-closed guards before importing the package, too. A future
    # eager-build regression must fail this child, never compile or open a lock.
    mock.patch('subprocess.Popen', side_effect=AssertionError('Real build forbidden')).start()
    mock.patch('urllib.request.urlopen', side_effect=AssertionError('Download forbidden')).start()
    mock.patch('fcntl.flock', side_effect=AssertionError('Real lock forbidden')).start()
    mock.patch.object(Path, 'mkdir', side_effect=AssertionError('Build directory write forbidden')).start()
    # Direct native loading is forbidden during imports as well as builds.
    native_spec_guard = mock.patch(
        'importlib.util.spec_from_file_location',
        side_effect=AssertionError('Native file loading forbidden during Python imports'),
    )
    native_spec_guard.start()
    import hefra
    from hefra import build, components
    with mock.patch.object(build, 'load_native', side_effect=AssertionError('Import must remain lazy')):
        import hefra.dialects
        import hefra.generate
        import hefra.component_spec
        for path in sorted(components.COMPONENTS_DIR.glob('*.py')):
            if not path.name.startswith('_'):
                importlib.import_module('hefra.components.' + path.stem)
        components.read_manifest()
    native_spec_guard.stop()

    assert 'hefra._native' not in sys.modules, 'Python import eagerly loaded native code'
    assert build._native is None
    events = []
    manifest = components.read_manifest()
    native = SimpleNamespace(component_snapshot=deepcopy(manifest))
    loader = SimpleNamespace(exec_module=lambda module: events.append('exec_module'))
    spec = SimpleNamespace(loader=loader)

    def command(label, args):
        if '--build' in args:
            events.append('build:extension' if '_native' in args else 'build:mlir')
        else:
            events.append('configure')
        return True

    def make_spec(*args):
        events.append('spec')
        return spec

    def make_module(*args):
        events.append('module_from_spec')
        return native

    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(build, 'source_directory', return_value=Path('/mock/source')))
        stack.enter_context(mock.patch.object(build, 'command', side_effect=command))
        stack.enter_context(mock.patch.object(build, 'build_lock', side_effect=nullcontext))
        stack.enter_context(mock.patch.object(build, 'status'))
        stack.enter_context(mock.patch.object(build.shutil, 'which', return_value='/mock/tool'))
        stack.enter_context(mock.patch.object(build, 'require_checkout'))
        stack.enter_context(mock.patch.object(build.importlib.util, 'find_spec', return_value=SimpleNamespace(name='jinja2')))
        stack.enter_context(mock.patch.object(Path, 'is_file', return_value=True))
        stack.enter_context(mock.patch.object(build.importlib.util, 'spec_from_file_location', side_effect=make_spec))
        stack.enter_context(mock.patch.object(build.importlib.util, 'module_from_spec', side_effect=make_module))
        first = build.load_native()
        first_events = list(events)
        assert build.load_native() is first
        assert events == first_events, 'Same-process cache rebuilt native code'
    print(json.dumps({'events': events, 'package': hefra.__file__}))
""")


class FreshProcessTest(unittest.TestCase):
    def test_every_new_process_builds_before_native_import_but_caches_locally(self):
        source_python = build.ROOT / "python"
        env = dict(os.environ, PYTHONPATH=str(source_python), PYTHONDONTWRITEBYTECODE="1", HEFRA_JOBS="2")
        expected = [
            "configure", "build:mlir", "configure", "build:extension",
            "spec", "module_from_spec", "exec_module",
        ]
        for process in range(2):
            with self.subTest(process=process):
                result = subprocess.run(
                    [sys.executable, "-B", "-c", _FRESH_PROCESS],
                    cwd=build.ROOT, env=env, check=True, capture_output=True, text=True, timeout=30,
                )
                data = json.loads(result.stdout)
                self.assertEqual(data["events"], expected)
                self.assertEqual(Path(data["package"]).resolve().parent, source_python / "hefra")


if __name__ == "__main__":
    unittest.main()
