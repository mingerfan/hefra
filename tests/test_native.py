"""Opt-in checks of an ALREADY built native extension; never invoke a build.

After a successful build, run from the project root:
    HEFRA_TEST_NATIVE=1 PYTHONPATH=python python -B -m unittest discover -s tests

The default mock-only suite is safe while another process is compiling.
"""

from contextlib import redirect_stdout
import importlib.util
import io
import os
import re
import runpy
import sys
import sysconfig
import unittest
from unittest import mock

import hefra
from hefra import build, components
import hefra.dialects as dialects


_MISSING = object()


@unittest.skipUnless(
    os.environ.get("HEFRA_TEST_NATIVE") == "1",
    "Set HEFRA_TEST_NATIVE=1 only after the native extension has been built",
)
class BuiltNativeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        path = build.PROJECT_BUILD / "python" / "hefra" / f"_native{sysconfig.get_config_var('EXT_SUFFIX')}"
        if not path.is_file():
            raise AssertionError(f"Opt-in native test needs an already-built extension: {path}")
        previous = sys.modules.get("hefra._native", _MISSING)

        def restore_module():
            sys.modules.pop("hefra._native", None)
            if previous is not _MISSING:
                sys.modules["hefra._native"] = previous

        cls.addClassCleanup(restore_module)
        for name in components.read_manifest()["dialects"]:
            old = vars(dialects).get(name, _MISSING)

            def restore_dialect(name=name, old=old):
                vars(dialects).pop(name, None)
                if old is not _MISSING:
                    vars(dialects)[name] = old

            cls.addClassCleanup(restore_dialect)
        # Reuse a previously loaded module, if any, rather than initialize MLIR
        # pass registration repeatedly in one process.
        native = build._native if build._native is not None else previous
        if native is _MISSING:
            spec = importlib.util.spec_from_file_location("hefra._native", path)
            if spec is None or spec.loader is None:
                raise AssertionError(f"Cannot load built extension: {path}")
            native = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(native)
            sys.modules["hefra._native"] = native
        if not hasattr(native, "run_passes") or not hasattr(native, "component_snapshot"):
            raise AssertionError("Existing extension uses the old API; rebuild it before opting in")
        if native.component_snapshot != components.read_manifest():
            raise AssertionError("Built component snapshot does not match the source descriptions")
        cls.native = native
        cls.wrapper = mock.patch.object(build, "load_native", return_value=native)
        cls.wrapper.start()
        cls.addClassCleanup(cls.wrapper.stop)
        # Even opted-in integration tests are forbidden from launching builders.
        for target in ("command", "source_directory", "build_lock"):
            patcher = mock.patch.object(
                build, target, side_effect=AssertionError("Native tests may only use existing artifacts")
            )
            patcher.start()
            cls.addClassCleanup(patcher.stop)

    def test_component_snapshot_is_a_python_dict(self):
        snapshot = self.native.component_snapshot
        self.assertIsInstance(snapshot, dict)
        expected = components.read_manifest()
        self.assertEqual(snapshot, expected)
        self.assertIsNot(snapshot, expected)
        self.assertIsInstance(snapshot["core_targets"], list)
        self.assertIsInstance(snapshot["dialects"]["arith"], dict)
        self.assertIsInstance(snapshot["passes"]["cse"], dict)

    def test_hello_ir_is_verified_and_repeatable(self):
        ir = hefra.build_hello_ir()
        self.assertIn("module", ir)
        self.assertIn('hefra.message = "Hello, world!"', ir)
        self.assertEqual(ir, hefra.build_hello_ir())

    def test_version_matches_generated_llvm_config(self):
        header = build.LLVM_BUILD / "include/llvm/Config/llvm-config.h"
        version = re.search(
            r'^#define[ \t]+LLVM_VERSION_STRING[ \t]+"([^"]+)"',
            header.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
        self.assertIsNotNone(version, f"Missing LLVM_VERSION_STRING in {header}")
        self.assertEqual(hefra.mlir_version, version.group(1))

    def test_canonicalize_folds_addi_into_constant_42(self):
        ir = """
        module {
          func.func @fold() -> i32 {
            %a = arith.constant 20 : i32
            %b = arith.constant 22 : i32
            %sum = arith.addi %a, %b : i32
            func.return %sum : i32
          }
        }
        """
        original = hefra.run_passes(ir)
        optimized = hefra.run_passes(ir, ["canonicalize"])
        self.assertIn("arith.addi", original)
        self.assertNotIn("arith.addi", optimized)
        constant = re.search(r"(%[\w.$-]+) = arith\.constant 42 : i32", optimized)
        self.assertIsNotNone(constant, optimized)
        self.assertIn(f"return {constant.group(1)} : i32", optimized)

    def test_cse_deduplicates_nonconstant_operations_with_live_uses(self):
        ir = """
        module {
          func.func @dedup(%lhs: i32, %rhs: i32) -> i32 {
            %first = arith.addi %lhs, %rhs : i32
            %second = arith.addi %lhs, %rhs : i32
            %sum = arith.addi %first, %second : i32
            func.return %sum : i32
          }
        }
        """
        original = hefra.run_passes(ir)
        optimized = hefra.run_passes(ir, ["cse"])
        self.assertEqual(original.count("arith.addi"), 3, original)
        self.assertEqual(optimized.count("arith.addi"), 2, optimized)
        additions = re.findall(
            r"(%[\w.$-]+) = arith\.addi (%[\w.$-]+), (%[\w.$-]+) : i32", optimized
        )
        self.assertEqual(len(additions), 2, optimized)
        shared_result = additions[0][0]
        self.assertEqual(additions[1][1:], (shared_result, shared_result))
        self.assertNotIn("arith.constant", optimized)

    def test_unregistered_dialect_ir_is_not_silently_accepted(self):
        ir = 'module { "not_enabled.operation"() : () -> () }'
        with self.assertRaises(ValueError):
            hefra.run_passes(ir)

    def test_malformed_ir_raises_value_error(self):
        with self.assertRaises(ValueError):
            hefra.run_passes("module {")

    def test_native_entry_point_also_rejects_unlisted_pass(self):
        with self.assertRaisesRegex(ValueError, "Pass is not in Python component descriptions: not_enabled"):
            self.native.run_passes("module {}", ["not_enabled"])

    def test_real_example_prints_unoptimized_and_folded_ir(self):
        output = io.StringIO()
        with redirect_stdout(output):
            runpy.run_path(str(build.ROOT / "examples" / "hello.py"), run_name="__main__")
        before, after = output.getvalue().split("After canonicalize + cse:")
        self.assertIn("Hello, world!", before)
        self.assertIn("arith.addi", before)
        self.assertNotIn("arith.addi", after)
        self.assertIn("arith.constant 42 : i32", after)


if __name__ == "__main__":
    unittest.main()
