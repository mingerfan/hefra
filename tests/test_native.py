"""Mock API checks and opt-in end-to-end tests of the official bindings.

Use the launcher to prepare a profile in the same process, for example:
    HEFRA_TEST_NATIVE=1 HEFRA_EXPECT_PROFILE=cse uv run --locked hefra --passes cse tests/test_native.py
    HEFRA_TEST_NATIVE=1 HEFRA_EXPECT_PROFILE=empty uv run --locked hefra --dialects none --passes none tests/test_native.py
    HEFRA_TEST_NATIVE=1 HEFRA_EXPECT_PROFILE=example uv run --locked hefra --extensions examples/cse_demo tests/test_native.py
Or test the default profile through normal bootstrap:
    HEFRA_TEST_NATIVE=1 HEFRA_EXPECT_PROFILE=default uv run --locked python -B -m unittest discover -s tests -p test_native.py
"""

from importlib import import_module
from importlib.util import find_spec
import os
import sys
from types import ModuleType
import unittest
from unittest import mock

import hefra
from hefra._native import loader


class PythonAPITest(unittest.TestCase):
    def test_package_import_is_lazy(self):
        self.enterContext(mock.patch.dict(sys.modules))
        self.enterContext(mock.patch.object(sys, "meta_path", list(sys.meta_path)))
        for name in list(sys.modules):
            if name == "hefra" or name.startswith("hefra."):
                del sys.modules[name]
        # Bare import must not pull in the loader, build tools, or MLIR bindings.
        for name in ("hefra._native.loader", "hefra._build", "hefra.mlir", "hefra._mlir"):
            sys.modules[name] = None

        package = import_module("hefra")
        errors = import_module("hefra._native.errors")
        self.assertEqual(package.__version__, hefra.__version__)
        self.assertIs(package.UnsupportedComponentError, errors.UnsupportedComponentError)
        self.assertIs(package.UnsupportedExtensionError, errors.UnsupportedExtensionError)

    def test_mlir_version_is_lazy(self):
        load_native = self.enterContext(mock.patch.object(loader, "load_native"))
        load_native.return_value.mlir_version = "test-version"
        with self.assertRaises(AttributeError):
            getattr(hefra, "not_a_public_attribute")
        load_native.assert_not_called()
        self.assertEqual(hefra.mlir_version, "test-version")
        load_native.assert_called_once_with()

    def test_official_bindings_and_context_registry(self):
        bindings = ModuleType("hefra._mlir")
        bindings.ir = ModuleType("hefra._mlir.ir")
        bindings.passmanager = ModuleType("hefra._mlir.passmanager")
        bindings.rewrite = ModuleType("hefra._mlir.rewrite")
        registry_a, registry_b = mock.Mock(), mock.Mock()
        context_a, context_b = mock.Mock(), mock.Mock()
        bindings.ir.DialectRegistry = mock.Mock(side_effect=[registry_a, registry_b])
        bindings.ir.Context = mock.Mock(side_effect=[context_a, context_b])

        # The upstream builtin dialect is probed separately by hefra.mlir.
        builtin = ModuleType("hefra._mlir.dialects.builtin")
        self.enterContext(mock.patch.dict(sys.modules, {"hefra._mlir": bindings, builtin.__name__: builtin}))
        self.enterContext(mock.patch.dict(vars(hefra)))
        sys.modules.pop("hefra.mlir", None)
        load_native = self.enterContext(mock.patch.object(loader, "load_native"))
        native = load_native.return_value

        mlir = import_module("hefra.mlir")
        self.assertIs(mlir.ir, bindings.ir)
        self.assertIs(mlir.passmanager, bindings.passmanager)
        self.assertIs(mlir.rewrite, bindings.rewrite)
        self.assertIs(mlir.create_context(), context_a)
        self.assertIs(mlir.create_context(), context_b)
        self.assertEqual(native.register_dialects.call_args_list, [
            mock.call(registry_a), mock.call(registry_b),
        ])
        context_a.append_dialect_registry.assert_called_once_with(registry_a)
        context_a.load_all_available_dialects.assert_called_once_with()
        context_b.append_dialect_registry.assert_called_once_with(registry_b)
        context_b.load_all_available_dialects.assert_called_once_with()
        # Upstream pass registration happens in loader.load_native(), not again in mlir.py.
        native.register_passes.assert_not_called()


@unittest.skipUnless(os.environ.get("HEFRA_TEST_NATIVE") == "1", "Requires the native profile")
class BuiltNativeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hefra import mlir

        cls.mlir = mlir
        cls.components = loader.selected_components()

    def test_expected_profile_selection(self):
        expected = os.environ.get("HEFRA_EXPECT_PROFILE")
        if not expected:
            return
        dialects = set(self.components["dialects"])
        passes = set(self.components["passes"])
        extensions = set(loader.selected_extensions())
        if expected == "default":
            self.assertEqual(dialects, {"arith", "func"})
            self.assertEqual(passes, {"canonicalize", "cse"})
            self.assertNotIn("examples/cse_demo", extensions)
        elif expected == "cse":
            self.assertEqual(dialects, {"arith", "func"})
            self.assertEqual(passes, {"cse"})
        elif expected == "empty":
            self.assertEqual(dialects, set())
            self.assertEqual(passes, set())
        elif expected == "example":
            self.assertIn("examples/cse_demo", extensions)
        else:
            self.fail(f"Unknown HEFRA_EXPECT_PROFILE={expected!r}")

    def test_official_modules(self):
        from hefra._mlir import ir, passmanager, rewrite

        self.assertIs(self.mlir.ir, ir)
        self.assertIs(self.mlir.passmanager, passmanager)
        self.assertIs(self.mlir.rewrite, rewrite)
        self.assertRegex(hefra.mlir_version, r"^\d+\.\d+")

    def test_python_lowering_with_rewrite_api(self):
        if not ({"arith", "func"} <= self.components["dialects"].keys()):
            self.skipTest("Requires arith and func")
        ir = self.mlir.ir
        rewrite = self.mlir.rewrite
        arith = self.mlir.dialect_module("arith")
        text = """module {
          func.func @lower_me(%x: i32, %y: i32) -> i32 {
            %sum = arith.addi %x, %y : i32
            func.return %sum : i32
          }
        }"""
        with self.mlir.create_context() as ctx:
            ctx.enable_multithreading(False)
            module = ir.Module.parse(text)
            patterns = rewrite.RewritePatternSet(ctx)

            def lower_addi(op, rewriter):
                with ir.InsertionPoint(op), op.location:
                    sub = arith.SubIOp(op.lhs, op.rhs)
                rewriter.replace_op(op, sub)
                return False

            patterns.add(arith.AddIOp, lower_addi)
            target = rewrite.ConversionTarget(ctx)
            target.add_illegal_op(arith.AddIOp)
            target.add_legal_op(arith.SubIOp)
            target.add_legal_dialect("func")
            target.add_legal_dialect("builtin")
            rewrite.apply_partial_conversion(module.operation, target, patterns.freeze())
            self.assertTrue(module.operation.verify())
            lowered = str(module)
            self.assertIn("arith.subi", lowered)
            self.assertNotIn("arith.addi", lowered)

    def test_repeated_native_pass_registration_is_idempotent(self):
        registration = loader.load_native()
        registration.register_passes()
        with self.mlir.create_context():
            module = self.mlir.ir.Module.parse("module {}")
            self.mlir.passmanager.PassManager.parse("builtin.module()").run(module.operation)
            self.assertTrue(module.operation.verify())
        registration.register_passes()

    def test_object_api_round_trips_module_with_attribute(self):
        ir = self.mlir.ir
        with self.mlir.create_context() as context, ir.Location.unknown():
            self.assertIsInstance(context, ir.Context)
            module = ir.Module.create()
            module.operation.attributes["hefra.test"] = ir.StringAttr.get("module data")
            self.assertTrue(module.operation.verify())

            round_tripped = ir.Module.parse(str(module))
            self.assertTrue(round_tripped.operation.verify())
            self.assertEqual(list(round_tripped.body.operations), [])
            attribute = round_tripped.operation.attributes["hefra.test"]
            self.assertIsInstance(attribute, ir.StringAttr)
            self.assertEqual(attribute.value, "module data")

    def test_cse_demo_extension_requires_explicit_registration(self):
        from hefra.mlir import create_context, ir, passmanager

        selected = loader.selected_extensions()
        pipeline = "builtin.module(cse-demo-mark)"
        parse = passmanager.PassManager.parse
        with create_context():
            with self.assertRaisesRegex(ValueError, "cse-demo-mark"):
                parse(pipeline)
            if "examples/cse_demo" not in selected:
                with self.assertRaises(ModuleNotFoundError):
                    import_module("hefra.example.cse_demo")
                return

            cse_demo = import_module("hefra.example.cse_demo")
            self.assertEqual(cse_demo.__hefra_extension__, "examples/cse_demo")
            self.assertEqual(cse_demo.__hefra_pass_prefix__, "cse-demo-")
            with self.assertRaisesRegex(ValueError, "cse-demo-mark"):
                parse(pipeline)

            cse_demo.register_passes()
            # Repeated registration must remain idempotent.
            cse_demo.register_passes()
            module = ir.Module.parse("module {}")
            self.assertNotIn("hefra.marked", module.operation.attributes)
            parse(pipeline).run(module.operation)
            self.assertIsInstance(module.operation.attributes["hefra.marked"], ir.UnitAttr)
            self.assertTrue(module.operation.verify())

    def test_upstream_pass_registry_matches_selected_profile(self):
        with self.mlir.create_context():
            module = self.mlir.ir.Module.parse("module {}")
            parse = self.mlir.passmanager.PassManager.parse
            for name in ("canonicalize", "cse"):
                with self.subTest(name=name):
                    pipeline = f"builtin.module({name})"
                    if name in self.components["passes"]:
                        parse(pipeline).run(module.operation)
                        self.assertTrue(module.operation.verify())
                    else:
                        with self.assertRaisesRegex(ValueError, name):
                            parse(pipeline)

    def test_dialect_registry_matches_selected_profile(self):
        ir = self.mlir.ir
        snippets = {
            "arith": ("module { %v = arith.constant 1 : i32 }",),
            "func": (
                "module { func.func @f() { func.return } }",
                "module { func.func private @x() }",
            ),
        }
        for name, sources in snippets.items():
            for source in sources:
                with self.subTest(name=name, source=source), self.mlir.create_context():
                    if name in self.components["dialects"]:
                        module = ir.Module.parse(source)
                        self.assertTrue(module.operation.verify())
                    else:
                        with self.assertRaisesRegex(ir.MLIRError, name):
                            ir.Module.parse(source)

    def test_official_dialect_wrapper_follows_component_selection(self):
        from hefra.mlir import create_context, dialect_module, ir

        for name in ("arith", "func"):
            with self.subTest(dialect=name):
                if name not in self.components["dialects"]:
                    self.assertIsNone(find_spec(f"hefra._mlir.dialects.{name}"))
                    with self.assertRaisesRegex(hefra.UnsupportedComponentError, name):
                        dialect_module(name)
                else:
                    wrapper = dialect_module(name)
                    self.assertIs(wrapper, import_module(f"hefra._mlir.dialects.{name}"))

        if "arith" not in self.components["dialects"]:
            return
        arith = dialect_module("arith")
        with create_context(), ir.Location.unknown():
            module = ir.Module.create()
            with ir.InsertionPoint(module.body):
                arith.ConstantOp(ir.IntegerType.get_signless(32), 42)
            self.assertTrue(module.operation.verify())
            self.assertIn("arith.constant 42 : i32", str(module))

    def test_invalid_source_is_rejected(self):
        ir = self.mlir.ir
        with self.mlir.create_context():
            for source in ('module {', 'module { "hefra_not_a_dialect.op"() : () -> () }'):
                with self.subTest(source=source), self.assertRaises(ir.MLIRError):
                    ir.Module.parse(source)

    def test_verifier_rejects_corrupted_ir_after_construction(self):
        if "arith" not in self.components["dialects"]:
            self.skipTest("Requires arith")
        ir = self.mlir.ir
        with self.mlir.create_context():
            module = ir.Module.parse("module { %c = arith.constant 42 : i32 }")
            self.assertTrue(module.operation.verify())
            const_op = next(iter(module.body.operations))
            const_op.attributes["value"] = ir.StringAttr.get("invalid")
            with self.assertRaisesRegex(ir.MLIRError, "arith.constant"):
                module.operation.verify()

    def test_empty_pipeline_preserves_ir_without_optimizing(self):
        if not ({"arith", "func"} <= self.components["dialects"].keys()):
            self.skipTest("Requires arith and func")
        text = """module {
          func.func @fold() -> i32 {
            %a = arith.constant 20 : i32
            %b = arith.constant 22 : i32
            %sum = arith.addi %a, %b : i32
            func.return %sum : i32
          }
        }"""
        with self.mlir.create_context():
            module = self.mlir.ir.Module.parse(text)
            manager = self.mlir.passmanager.PassManager.parse("builtin.module()")
            manager.run(module.operation)
            self.assertTrue(module.operation.verify())
            self.assertIn("arith.addi", str(module))

    def test_cse_deduplicates_live_operations(self):
        if not ({"arith", "func"} <= self.components["dialects"].keys()
                and "cse" in self.components["passes"]):
            self.skipTest("Requires arith, func and cse")
        text = """module {
          func.func @dedup(%x: i32, %y: i32) -> (i32, i32) {
            %a = arith.muli %x, %y : i32
            %b = arith.muli %x, %y : i32
            return %a, %b : i32, i32
          }
        }"""
        with self.mlir.create_context():
            module = self.mlir.ir.Module.parse(text)
            self.assertEqual(str(module).count("arith.muli"), 2)
            manager = self.mlir.passmanager.PassManager.parse("builtin.module(cse)")
            manager.run(module.operation)
            self.assertTrue(module.operation.verify())
            self.assertEqual(str(module).count("arith.muli"), 1)

    def test_canonicalize_folds_constants(self):
        if not ({"arith", "func"} <= self.components["dialects"].keys()
                and "canonicalize" in self.components["passes"]):
            self.skipTest("Requires arith, func and canonicalize")
        text = """module {
          func.func @fold() -> i32 {
            %a = arith.constant 20 : i32
            %b = arith.constant 22 : i32
            %sum = arith.addi %a, %b : i32
            func.return %sum : i32
          }
        }"""
        with self.mlir.create_context():
            module = self.mlir.ir.Module.parse(text)
            self.assertIn("arith.addi", str(module))
            manager = self.mlir.passmanager.PassManager.parse("builtin.module(canonicalize)")
            manager.run(module.operation)
            self.assertTrue(module.operation.verify())
            optimized = str(module)
            self.assertNotIn("arith.addi", optimized)
            self.assertIn("arith.constant 42 : i32", optimized)


if __name__ == "__main__":
    unittest.main()
