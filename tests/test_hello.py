"""Pure-Python API and launcher tests; every native entry is mocked."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError
import io
from pathlib import Path
import runpy
import sys
import unittest
from unittest import mock

import hefra
from hefra import build, components
import hefra.__main__ as cli
import hefra.dialects as dialects


_MISSING = object()


class PythonApiTest(unittest.TestCase):
    def setUp(self):
        self.native = mock.Mock(spec=["build_hello_ir", "run_passes", "mlir_version"])
        self.native.build_hello_ir.return_value = 'module attributes {hefra.message = "Hello, world!"} {}'
        self.native.run_passes.return_value = "optimized IR"
        self.native.mlir_version = "test-version"
        self.load_native = self.enterContext(
            mock.patch.object(build, "load_native", return_value=self.native)
        )
        # Import-on-demand caches must not leak between API/native test classes.
        for name in components.read_manifest()["dialects"]:
            old = vars(dialects).pop(name, _MISSING)

            def restore(name=name, old=old):
                vars(dialects).pop(name, None)
                if old is not _MISSING:
                    vars(dialects)[name] = old

            self.addCleanup(restore)

    def test_imports_source_package_not_stale_build_tree_copy(self):
        self.assertEqual(Path(hefra.__file__).resolve().parent, build.ROOT / "python" / "hefra")
        self.load_native.assert_not_called()

    def test_hello_and_version_delegate_to_lazy_native_loader(self):
        self.assertIn("Hello, world!", hefra.build_hello_ir())
        self.native.build_hello_ir.assert_called_once_with()
        self.assertEqual(hefra.mlir_version, "test-version")
        self.assertEqual(self.load_native.call_count, 2)

    def test_unknown_hefra_attribute_does_not_load_native(self):
        with self.assertRaises(AttributeError):
            getattr(hefra, "not_a_public_attribute")
        self.load_native.assert_not_called()

    def test_allowed_dialects_are_frozen_and_imported_once(self):
        from hefra.dialects import arith, func

        self.assertEqual(arith, hefra.Dialect("arith"))
        self.assertEqual(func, hefra.Dialect("func"))
        self.assertEqual(self.load_native.call_count, 2)
        self.assertIs(dialects.arith, arith)
        self.assertIs(dialects.func, func)
        self.assertEqual(self.load_native.call_count, 2)
        with self.assertRaises(FrozenInstanceError):
            arith.name = "other"

    def test_unknown_dialect_is_rejected_before_loading_native(self):
        with self.assertRaisesRegex(hefra.UnsupportedComponentError, "not_enabled.*Allowed:"):
            hefra.require_dialect("not_enabled")
        self.load_native.assert_not_called()

    def test_guarded_unknown_dialect_import_is_rejected_before_loading_native(self):
        with self.assertRaises(hefra.UnsupportedComponentError):
            from hefra.dialects import not_enabled  # noqa: F401
        self.load_native.assert_not_called()
        self.assertNotIn("not_enabled", vars(dialects))

    def test_special_dialect_attributes_raise_attribute_error_without_native(self):
        with self.assertRaises(AttributeError):
            getattr(dialects, "__not_a_real_attribute__")
        self.load_native.assert_not_called()

    def test_supported_passes_forward_a_list_in_requested_order(self):
        passes = ("cse", "canonicalize", "cse")
        self.assertEqual(hefra.run_passes("input IR", passes), "optimized IR")
        self.native.run_passes.assert_called_once_with("input IR", list(passes))
        self.assertEqual(passes, ("cse", "canonicalize", "cse"))

    def test_no_passes_still_parse_and_return_native_ir(self):
        hefra.run_passes("input IR")
        self.native.run_passes.assert_called_once_with("input IR", [])

    def test_mixed_unknown_pass_request_is_rejected_before_native_load_or_execution(self):
        with self.assertRaisesRegex(hefra.UnsupportedComponentError, "not_enabled.*Allowed:"):
            hefra.run_passes("input IR", ["canonicalize", "not_enabled", "cse"])
        self.load_native.assert_not_called()
        self.native.run_passes.assert_not_called()

    def test_non_string_pass_names_are_rejected_before_native_load(self):
        for passes in ("cse", ["cse", 1], (None,), None, {"cse"}, iter(["cse"])):
            with self.subTest(passes=passes), self.assertRaises(TypeError):
                hefra.run_passes("input IR", passes)
        self.load_native.assert_not_called()
        self.native.run_passes.assert_not_called()

    def test_non_text_ir_is_rejected_before_native_load(self):
        for ir in (None, b"module {}", 42):
            with self.subTest(ir=ir), self.assertRaises(TypeError):
                hefra.run_passes(ir, ["cse"])
        self.load_native.assert_not_called()
        self.native.run_passes.assert_not_called()

    def test_demo_requests_actual_ir_then_canonicalize_and_cse(self):
        self.native.run_passes.side_effect = ["unoptimized arith.addi", "arith.constant 42 : i32"]
        output = io.StringIO()
        with redirect_stdout(output):
            runpy.run_path(str(build.ROOT / "examples" / "hello.py"), run_name="__main__")
        calls = self.native.run_passes.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertIn("func.func @hello_world", calls[0].args[0])
        self.assertIn("arith.addi", calls[0].args[0])
        self.assertEqual(calls[0].args[1], [])
        self.assertEqual(calls[1].args, (calls[0].args[0], ["canonicalize", "cse"]))
        self.assertIn("Hello, world!", output.getvalue())
        self.assertIn("Enabled dialects: arith, func", output.getvalue())
        self.assertIn("Before optimization:", output.getvalue())
        self.assertIn("After canonicalize + cse:", output.getvalue())


class LauncherTest(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.load_native = self.enterContext(mock.patch.object(
            cli, "load_native", side_effect=lambda: self.events.append("native_ready")
        ))
        self.run_path = self.enterContext(mock.patch.object(cli.runpy, "run_path"))
        self.status = self.enterContext(mock.patch.object(cli, "status"))
        self.is_file = self.enterContext(mock.patch.object(Path, "is_file", return_value=True))
        self.enterContext(mock.patch.object(sys, "path", list(sys.path)))
        self.enterContext(mock.patch.object(sys, "argv", ["hefra"]))
        self.stderr = io.StringIO()
        self.enterContext(redirect_stderr(self.stderr))
        self.enterContext(mock.patch.object(
            build.subprocess, "Popen", side_effect=AssertionError("Launcher must not spawn a build in this test")
        ))

    def test_user_script_runs_in_same_process_only_after_native_ready(self):
        script = Path("/mock/user_program.py")
        sys.argv = ["hefra", str(script), "--user-flag", "value"]

        def execute(path, run_name):
            self.events.append("user_script")
            self.assertEqual(path, str(script))
            self.assertEqual(run_name, "__main__")
            self.assertEqual(sys.argv, [str(script), "--user-flag", "value"])
            self.assertEqual(sys.path[0], str(script.parent))

        self.run_path.side_effect = execute
        self.assertEqual(cli.main(), 0)
        self.assertEqual(self.events, ["native_ready", "user_script"])
        self.load_native.assert_called_once_with()

    def test_default_program_is_source_tree_hello_example(self):
        self.assertEqual(cli.main(), 0)
        self.run_path.assert_called_once_with(
            str(build.ROOT / "examples" / "hello.py"), run_name="__main__"
        )
        self.assertEqual(self.events, ["native_ready"])

    def test_build_failure_never_starts_user_program(self):
        for error in (
            build.BuildError("compile failed; refusing old extension"),
            OSError("missing file"), ValueError("invalid setting"), ImportError("bad ABI"),
        ):
            with self.subTest(error=type(error).__name__):
                self.load_native.side_effect = error
                self.assertEqual(cli.main(), 1)
                self.run_path.assert_not_called()
                self.assertIn("[hefra] ERROR:", self.stderr.getvalue())
                self.assertIn("[hefra] Program was not started.", self.stderr.getvalue())
                self.assertEqual(sys.argv, ["hefra"])

    def test_missing_checkout_is_reported_before_missing_default_example(self):
        self.is_file.return_value = False
        with mock.patch.object(
            cli, "require_checkout", side_effect=build.BuildError("An editable source checkout is required; run uv sync")
        ) as checkout:
            self.assertEqual(cli.main(), 1)
        checkout.assert_called_once_with()
        self.is_file.assert_not_called()
        self.load_native.assert_not_called()
        self.run_path.assert_not_called()
        self.assertIn("editable source checkout", self.stderr.getvalue())
        self.assertIn("Program was not started.", self.stderr.getvalue())
        self.assertNotIn("Python program does not exist", self.stderr.getvalue())

    def test_help_does_not_require_an_editable_checkout(self):
        sys.argv = ["hefra", "--help"]
        with mock.patch.object(cli, "require_checkout") as checkout, redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                cli.main()
        self.assertEqual(error.exception.code, 0)
        checkout.assert_not_called()
        self.load_native.assert_not_called()
        self.run_path.assert_not_called()

    def test_build_only_skips_script_validation_and_execution(self):
        sys.argv = ["hefra", "--build-only", "/does/not/exist.py"]
        self.is_file.return_value = False
        self.assertEqual(cli.main(), 0)
        self.is_file.assert_not_called()
        self.load_native.assert_called_once_with()
        self.run_path.assert_not_called()

    def test_missing_script_is_rejected_without_building(self):
        sys.argv = ["hefra", "/does/not/exist.py"]
        self.is_file.return_value = False
        with self.assertRaises(SystemExit) as error:
            cli.main()
        self.assertEqual(error.exception.code, 2)
        self.load_native.assert_not_called()
        self.run_path.assert_not_called()

    def test_user_script_errors_are_not_misreported_as_build_failures(self):
        self.run_path.side_effect = ValueError("user program error")
        with self.assertRaisesRegex(ValueError, "user program error"):
            cli.main()
        self.assertNotIn("Program was not started", self.stderr.getvalue())

    def test_source_tree_run_py_prepends_python_and_delegates_to_main(self):
        # runpy.run_path is shared with cli.runpy; use the saved original only
        # to read the real, build-free launcher, with its main function mocked.
        sys.argv = ["run.py"]
        with mock.patch.object(cli, "main", return_value=7) as main:
            with self.assertRaises(SystemExit) as error:
                _RUN_PATH(str(build.ROOT / "run.py"), run_name="__main__")
            self.assertEqual(error.exception.code, 7)
            main.assert_called_once_with()
        self.assertEqual(sys.path[0], str(build.ROOT / "python"))
        self.load_native.assert_not_called()


# Save this before LauncherTest patches cli.runpy.run_path (the shared module).
_RUN_PATH = runpy.run_path


if __name__ == "__main__":
    unittest.main()
