"""Mock Python API checks and opt-in tests of an already built extension.

    HEFRA_TEST_NATIVE=1 PYTHONPATH=python python -B -m unittest discover -s tests -p test_native.py
"""

import importlib.util
import os
import sysconfig
import unittest
from unittest import mock

import hefra
import hefra.dialects as dialects
from hefra import build, components


class PythonAPITest(unittest.TestCase):
    def setUp(self):
        declared = components.read_manifest()
        manifest = components.select_components(declared, "arith", "cse")
        self.enterContext(mock.patch.dict(vars(dialects)))
        for name in declared["dialects"]:
            vars(dialects).pop(name, None)
        self.enterContext(mock.patch.object(build, "selected_components", return_value=manifest))
        self.load_native = self.enterContext(mock.patch.object(build, "load_native"))
        self.native = self.load_native.return_value

    def test_hello_and_version_are_lazy(self):
        self.native.build_hello_ir.return_value = "hello IR"
        self.native.mlir_version = "test-version"
        with self.assertRaises(AttributeError):
            getattr(hefra, "not_a_public_attribute")
        self.load_native.assert_not_called()
        self.assertEqual(hefra.build_hello_ir(), "hello IR")
        self.native.build_hello_ir.assert_called_once_with()
        self.assertEqual(hefra.mlir_version, "test-version")

    def test_selected_dialect_is_available_through_guarded_import(self):
        self.assertEqual(dialects.__all__, ["arith"])
        self.load_native.assert_not_called()
        from hefra.dialects import arith

        self.assertEqual(arith, hefra.Dialect("arith"))
        self.assertIs(dialects.arith, arith)
        self.load_native.assert_called_once_with()

    def test_unselected_components_are_rejected_before_loading(self):
        with self.assertRaisesRegex(hefra.UnsupportedComponentError, "func"):
            from hefra.dialects import func  # noqa: F401
        with self.assertRaisesRegex(hefra.UnsupportedComponentError, "builtin"):
            hefra.require_dialect("builtin")
        with self.assertRaisesRegex(hefra.UnsupportedComponentError, "canonicalize"):
            hefra.run_passes("module {}", ["cse", "canonicalize"])
        self.load_native.assert_not_called()

    def test_passes_are_validated_and_forwarded_as_a_list(self):
        for ir, passes in ((b"module {}", ()), ("module {}", "cse"), ("module {}", ["cse", 1])):
            with self.subTest(ir=ir, passes=passes), self.assertRaises(TypeError):
                hefra.run_passes(ir, passes)
        self.load_native.assert_not_called()
        self.native.run_passes.return_value = "optimized IR"
        self.assertEqual(hefra.run_passes("module {}", ("cse", "cse")), "optimized IR")
        self.native.run_passes.assert_called_once_with("module {}", ["cse", "cse"])


@unittest.skipUnless(os.environ.get("HEFRA_TEST_NATIVE") == "1", "Requires a built extension")
class BuiltNativeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        suffix = sysconfig.get_config_var("EXT_SUFFIX")
        path = build.ROOT / "build" / "release" / "python" / "hefra" / f"_native{suffix}"
        if not path.is_file():
            raise AssertionError(f"Opt-in native test needs an already-built extension: {path}")
        spec = importlib.util.spec_from_file_location("hefra._native", path)
        assert spec is not None and spec.loader is not None
        cls.native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.native)

    def test_hello_ir_and_version(self):
        ir = self.native.build_hello_ir()
        self.assertIn('hefra.message = "Hello, world!"', ir)
        self.assertEqual(ir, self.native.build_hello_ir())
        self.assertRegex(self.native.mlir_version, r"^\d+\.\d+")

    def test_queries_and_invalid_arguments(self):
        self.assertTrue(self.native.has_dialect("arith"))
        self.assertFalse(self.native.has_dialect("not_enabled"))
        self.assertTrue(self.native.has_pass("cse"))
        for name in ("not_enabled", "cse\0suffix"):
            with self.subTest(name=name):
                self.assertFalse(self.native.has_pass(name))
                with self.assertRaises(ValueError):
                    self.native.run_passes("module {}", [name])
        with self.assertRaises(ValueError):
            self.native.run_passes("module {", [])

    def test_canonicalize_folds_constants(self):
        ir = """module {
          func.func @fold() -> i32 {
            %a = arith.constant 20 : i32
            %b = arith.constant 22 : i32
            %sum = arith.addi %a, %b : i32
            func.return %sum : i32
          }
        }"""
        self.assertIn("arith.addi", self.native.run_passes(ir, []))
        optimized = self.native.run_passes(ir, ["canonicalize"])
        self.assertNotIn("arith.addi", optimized)
        self.assertIn("arith.constant 42 : i32", optimized)


if __name__ == "__main__":
    unittest.main()
