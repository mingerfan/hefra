"""Mock API checks and opt-in end-to-end tests of the official bindings.

Use the launcher to prepare a profile in the same process, for example:
    HEFRA_TEST_NATIVE=1 uv run hefra --passes cse tests/test_native.py
    HEFRA_TEST_NATIVE=1 uv run hefra --dialects none --passes none tests/test_native.py
Or test the default profile through normal bootstrap:
    HEFRA_TEST_NATIVE=1 PYTHONPATH=python python -B -m unittest discover -s tests -p test_native.py
"""

import os
import sys
from types import ModuleType
import unittest
from unittest import mock

import hefra
import hefra.dialects as dialects
from hefra import build, components


class FakeMLIRError(Exception):
    pass


class PythonAPITest(unittest.TestCase):
    def setUp(self):
        declared = components.read_manifest()
        manifest = components.select_components(declared, "arith", "cse")
        self.enterContext(mock.patch.dict(vars(dialects)))
        for name in declared["dialects"]:
            vars(dialects).pop(name, None)
        self.enterContext(mock.patch.object(build, "selected_components", return_value=manifest))
        self.enterContext(mock.patch.dict(sys.modules))
        self.enterContext(mock.patch.dict(vars(hefra)))
        for name in ("mlir", "_mlir"):
            vars(hefra).pop(name, None)
            sys.modules.pop(f"hefra.{name}", None)

        self.bindings = ModuleType("hefra._mlir")
        self.bindings.ir = mock.Mock(MLIRError=FakeMLIRError)
        self.bindings.ir.Context.return_value = mock.MagicMock()
        self.bindings.passmanager = mock.Mock()
        self.module = mock.MagicMock()
        self.module.operation.attributes = {}
        self.bindings.ir.Module.create.return_value = self.module
        self.bindings.ir.Module.parse.return_value = self.module
        self.load_native = self.enterContext(mock.patch.object(build, "load_native"))
        self.native = self.load_native.return_value

        def bootstrap():
            sys.modules["hefra._mlir"] = self.bindings
            return self.native

        self.load_native.side_effect = bootstrap

    def test_version_is_lazy(self):
        self.native.mlir_version = "test-version"
        with self.assertRaises(AttributeError):
            getattr(hefra, "not_a_public_attribute")
        self.load_native.assert_not_called()
        self.assertEqual(hefra.mlir_version, "test-version")
        self.load_native.assert_called_once_with()

    def test_official_bindings_and_context_registry(self):
        from hefra.mlir import create_context, ir, passmanager

        self.assertIs(ir, self.bindings.ir)
        self.assertIs(passmanager, self.bindings.passmanager)
        registry_a, registry_b = mock.Mock(), mock.Mock()
        context_a, context_b = mock.Mock(), mock.Mock()
        ir.DialectRegistry.side_effect = [registry_a, registry_b]
        ir.Context.side_effect = [context_a, context_b]
        self.assertIs(create_context(), context_a)
        self.assertIs(create_context(), context_b)
        self.assertEqual(self.native.register_dialects.call_args_list, [
            mock.call(registry_a), mock.call(registry_b),
        ])
        context_a.append_dialect_registry.assert_called_once_with(registry_a)
        context_b.append_dialect_registry.assert_called_once_with(registry_b)
        self.native.register_passes.assert_called_once_with()

    def test_hello_builds_and_verifies_module(self):
        self.module.__str__.return_value = "hello IR"
        ir = self.bindings.ir
        self.assertEqual(hefra.build_hello_ir(), "hello IR")
        ir.Module.create.assert_called_once_with(loc=ir.Location.unknown.return_value)
        ir.StringAttr.get.assert_called_once_with("Hello, world!")
        self.assertEqual(self.module.operation.attributes, {
            "hefra.message": ir.StringAttr.get.return_value,
        })
        self.module.operation.verify.assert_called_once_with()

    def test_hello_verification_failure_is_reported_as_runtime_error(self):
        self.module.operation.verify.side_effect = FakeMLIRError("verify diagnostic")
        with self.assertRaisesRegex(RuntimeError, "verify diagnostic"):
            hefra.build_hello_ir()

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

    def test_invalid_arguments_are_rejected_before_loading(self):
        for ir, passes in ((b"module {}", ()), ("module {}", "cse"), ("module {}", ["cse", 1])):
            with self.subTest(ir=ir, passes=passes), self.assertRaises(TypeError):
                hefra.run_passes(ir, passes)
        with self.assertRaisesRegex(ValueError, "NUL"):
            hefra.run_passes("module {}\0")
        self.load_native.assert_not_called()

    def test_pass_names_are_forwarded_to_official_pipeline(self):
        self.module.__str__.return_value = "optimized IR"
        self.assertEqual(hefra.run_passes("module {}", ("cse", "cse")), "optimized IR")
        self.bindings.ir.Module.parse.assert_called_once_with("module {}")
        parse = self.bindings.passmanager.PassManager.parse
        parse.assert_called_once_with("builtin.module(cse,cse)")
        parse.return_value.run.assert_called_once_with(self.module.operation)
        self.module.operation.verify.assert_called_once_with()

    def test_parse_error_is_reported_as_value_error(self):
        error = FakeMLIRError("parse diagnostic")
        self.bindings.ir.Module.parse.side_effect = error
        with self.assertRaisesRegex(ValueError, "parse diagnostic") as raised:
            hefra.run_passes("module {")
        self.assertIs(raised.exception.__cause__, error)
        self.bindings.passmanager.PassManager.parse.assert_not_called()

    def test_pipeline_and_verification_errors_are_reported_as_runtime_error(self):
        parse = self.bindings.passmanager.PassManager.parse
        for method, error in (
            (parse, ValueError("pipeline diagnostic")),
            (parse.return_value.run, FakeMLIRError("pass diagnostic")),
            (self.module.operation.verify, FakeMLIRError("verify diagnostic")),
        ):
            with self.subTest(error=error):
                method.side_effect = error
                try:
                    with self.assertRaisesRegex(RuntimeError, str(error)) as raised:
                        hefra.run_passes("module {}", ["cse"])
                    self.assertIs(raised.exception.__cause__, error)
                finally:
                    method.side_effect = None


@unittest.skipUnless(os.environ.get("HEFRA_TEST_NATIVE") == "1", "Requires the native profile")
class BuiltNativeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hefra import mlir

        cls.mlir = mlir
        cls.components = build.selected_components()

    def test_hello_ir_and_version(self):
        text = hefra.build_hello_ir()
        self.assertEqual(text, hefra.build_hello_ir())
        self.assertRegex(hefra.mlir_version, r"^\d+\.\d+")
        with self.mlir.create_context():
            module = self.mlir.ir.Module.parse(text)
            self.assertTrue(module.operation.verify())
            self.assertEqual(list(module.body.operations), [])
            self.assertEqual(module.operation.attributes["hefra.message"].value, "Hello, world!")

    def test_hefra_mark_changes_module_through_official_passmanager(self):
        from hefra.mlir import create_context, ir, passmanager

        with create_context():
            module = ir.Module.parse("module {}")
            self.assertNotIn("hefra.marked", module.operation.attributes)
            passmanager.PassManager.parse("builtin.module(hefra-mark)").run(module.operation)
            attr = module.operation.attributes["hefra.marked"]
            self.assertIsInstance(attr, ir.UnitAttr)
            self.assertTrue(module.operation.verify())

    def test_upstream_pass_registry_matches_selected_profile(self):
        with self.mlir.create_context():
            module = self.mlir.ir.Module.parse("module {}")
            for name in ("canonicalize", "cse"):
                with self.subTest(name=name):
                    pipeline = f"builtin.module({name})"
                    parse = self.mlir.passmanager.PassManager.parse
                    if name in self.components["passes"]:
                        parse(pipeline).run(module.operation)
                    else:
                        with self.assertRaisesRegex(ValueError, name):
                            parse(pipeline)

    def test_dialect_registry_matches_selected_profile(self):
        snippets = {
            "arith": "module { %v = arith.constant 1 : i32 }",
            "func": "module { func.func @f() { func.return } }",
        }
        for name, source in snippets.items():
            with self.subTest(name=name):
                if name in self.components["dialects"]:
                    hefra.run_passes(source)
                else:
                    with self.assertRaisesRegex(ValueError, name):
                        hefra.run_passes(source)

    def test_official_dialect_wrapper_follows_component_selection(self):
        from hefra.mlir import create_context, dialect_module, ir

        if "arith" not in self.components["dialects"]:
            with self.assertRaisesRegex(hefra.UnsupportedComponentError, "arith"):
                dialect_module("arith")
            return
        arith = dialect_module("arith")
        with create_context(), ir.Location.unknown():
            module = ir.Module.create()
            with ir.InsertionPoint(module.body):
                arith.ConstantOp(ir.IntegerType.get_signless(32), 42)
            self.assertTrue(module.operation.verify())
            self.assertIn("arith.constant 42 : i32", str(module))

    def test_invalid_source_is_rejected(self):
        for source in ('module {', 'module { "hefra_not_a_dialect.op"() : () -> () }'):
            with self.subTest(source=source), self.assertRaises(ValueError):
                hefra.run_passes(source)

    def test_canonicalize_folds_constants(self):
        if not ({"arith", "func"} <= self.components["dialects"].keys()
                and "canonicalize" in self.components["passes"]):
            self.skipTest("Requires arith, func and canonicalize")
        ir = """module {
          func.func @fold() -> i32 {
            %a = arith.constant 20 : i32
            %b = arith.constant 22 : i32
            %sum = arith.addi %a, %b : i32
            func.return %sum : i32
          }
        }"""
        self.assertIn("arith.addi", hefra.run_passes(ir))
        optimized = hefra.run_passes(ir, ["canonicalize"])
        self.assertNotIn("arith.addi", optimized)
        self.assertIn("arith.constant 42 : i32", optimized)


if __name__ == "__main__":
    unittest.main()
