"""Python descriptions are an allowlist, not a second MLIR dependency graph."""

import copy
from dataclasses import FrozenInstanceError, fields
import os
from pathlib import Path
import py_compile
import sys
import tempfile
from types import ModuleType
import unittest
from unittest import mock

from hefra._build import components
from hefra.component_spec import CoreSpec, DialectSpec, PassSpec


_IMPORTS = "from hefra.component_spec import CoreSpec, DialectSpec, PassSpec\n"
_CORE = "CoreSpec(targets=('ExternalCore',))"
_DIALECT = "DialectSpec('example', 'DialectEntry', 'mlir/Example.h', 'mlir::ExampleDialect')"
_PASS = "PassSpec('example', 'PassEntry', 'mlir/Passes.h', 'mlir::createExamplePass')"


class ComponentsTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def description(self, name="core.py", entries=_CORE, *, source=None):
        path = self.directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            source if source is not None else _IMPORTS + f"COMPONENTS = ({entries},)\n",
            encoding="utf-8",
        )
        return path

    def read(self):
        return components.read_manifest(self.directory)

    def test_current_manifest_lists_only_explicit_upstream_targets(self):
        manifest = components.read_manifest()
        self.assertEqual(
            components.build_targets(manifest),
            [
                "MLIRIR", "MLIRParser", "MLIRPass", "MLIRArithDialect",
                "MLIRFuncDialect", "MLIRTransforms",
            ],
        )
        self.assertEqual(set(manifest), {"core_targets", "dialects", "passes"})
        self.assertEqual(list(manifest["dialects"]), ["arith", "func"])
        self.assertEqual(list(manifest["passes"]), ["canonicalize", "cse"])
        for entry in manifest["dialects"].values():
            self.assertEqual(set(entry), {"target", "header", "type"})
        for entry in manifest["passes"].values():
            self.assertEqual(set(entry), {"target", "header", "factory"})

    def test_recursively_discovers_sorted_public_modules_and_normalizes_specs(self):
        # Creation order is deliberately different from lexical discovery order.
        self.description("zeta.py", _PASS)
        self.description("nested/entry.py", _DIALECT)
        self.description("alpha.py", _CORE)
        self.description("__init__.py", source="raise AssertionError('private module executed')\n")
        self.description("_private.py", source="raise AssertionError('private module executed')\n")
        self.description("_private/public.py", source="raise AssertionError('private directory executed')\n")
        self.description("nested/_private.py", source="raise AssertionError('private module executed')\n")
        manifest = self.read()
        self.assertEqual(manifest, {
            "core_targets": ["ExternalCore"],
            "dialects": {"example": {
                "target": "DialectEntry", "header": "mlir/Example.h", "type": "mlir::ExampleDialect",
            }},
            "passes": {"example": {
                "target": "PassEntry", "header": "mlir/Passes.h", "factory": "mlir::createExamplePass",
            }},
        })
        self.assertEqual(
            components.build_targets(manifest), ["ExternalCore", "DialectEntry", "PassEntry"]
        )

    def test_accepts_list_or_tuple_and_collects_core_specs_in_file_order(self):
        self.description("zeta.py", "CoreSpec(('Later', 'Shared'))")
        self.description("alpha.py", source=_IMPORTS + "COMPONENTS = [CoreSpec(('First', 'Shared'))]\n")
        self.assertEqual(self.read()["core_targets"], ["First", "Shared", "Later", "Shared"])
        self.assertEqual(components.build_targets(self.read()), ["First", "Shared", "Later"])

    def test_targets_are_stably_deduplicated_without_dependency_discovery(self):
        manifest = {
            "core_targets": ["ExternalCore", "Shared", "ExternalCore"],
            "dialects": {
                "first": {"target": "DialectEntry"},
                "second": {"target": "Shared"},
            },
            "passes": {
                "one": {"target": "PassEntry"},
                "two": {"target": "PassEntry"},
                "three": {"target": "DialectEntry"},
            },
        }
        original = copy.deepcopy(manifest)
        self.assertEqual(
            components.build_targets(manifest),
            ["ExternalCore", "Shared", "DialectEntry", "PassEntry"],
        )
        self.assertEqual(manifest, original)

    def test_require_rejects_entire_mixed_request_and_lists_allowed_names(self):
        manifest = components.read_manifest()
        for kind, names in (
            ("dialects", ["arith", "not_enabled", "func"]),
            ("passes", ["canonicalize", "not_enabled", "cse"]),
        ):
            with self.subTest(kind=kind):
                with self.assertRaises(components.UnsupportedComponentError) as error:
                    components.require(kind, names, manifest)
                self.assertIn("not_enabled", str(error.exception))
                self.assertIn("Allowed:", str(error.exception))
                self.assertIn("Python description under python-core/_build/components/", str(error.exception))
                for name in manifest[kind]:
                    self.assertIn(name, str(error.exception))

    def test_require_accepts_empty_and_repeated_supported_requests(self):
        manifest = components.read_manifest()
        components.require("dialects", [], manifest)
        components.require("passes", ["cse", "cse"], manifest)

    def test_require_empty_allowlist_has_useful_error(self):
        manifest = {"core_targets": ["Core"], "dialects": {}, "passes": {}}
        with self.assertRaisesRegex(components.UnsupportedComponentError, r"Allowed: \(none\)"):
            components.require("passes", ["cse"], manifest)

    def test_missing_or_non_directory_description_path_is_rejected(self):
        file = self.description()
        for path in (self.directory / "missing", file):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "directory does not exist"):
                components.read_manifest(path)

    def test_empty_or_coreless_descriptions_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one CoreSpec"):
            self.read()
        self.description(entries=_DIALECT)
        with self.assertRaisesRegex(ValueError, "at least one CoreSpec"):
            self.read()

    def test_every_public_module_must_export_components_sequence_of_specs(self):
        self.description()
        for declaration in ("", "COMPONENTS = None", "COMPONENTS = {}", "COMPONENTS = 'text'",
                            "COMPONENTS = iter(())", "COMPONENTS = [None]", "COMPONENTS = [{}]",
                            "COMPONENTS = ['MLIRIR']", "COMPONENTS = [42]"):
            with self.subTest(declaration=declaration):
                path = self.description("invalid.py", source=declaration + "\n")
                with self.assertRaises(ValueError) as error:
                    self.read()
                self.assertIn(str(path), str(error.exception))

    def test_source_syntax_execution_and_validation_errors_name_the_file(self):
        for source in ("COMPONENTS = (", "raise RuntimeError('broken description')",
                       _IMPORTS + "COMPONENTS = (CoreSpec(('Bad;Target',)),)"):
            with self.subTest(source=source):
                path = self.description(source=source)
                with self.assertRaises(ValueError) as error:
                    self.read()
                self.assertIn(str(path), str(error.exception))
                self.assertIsNotNone(error.exception.__cause__)

    def test_duplicate_names_of_same_kind_in_one_or_multiple_modules_are_rejected(self):
        self.description()
        for kind, entry in (("dialects", _DIALECT), ("passes", _PASS)):
            for separate in (False, True):
                with self.subTest(kind=kind, separate=separate):
                    path = self.description("entry.py", entry if separate else f"{entry}, {entry}")
                    other = self.directory / "other.py"
                    if separate:
                        self.description("other.py", entry)
                    else:
                        other.unlink(missing_ok=True)
                    with self.assertRaisesRegex(ValueError, f"Duplicate {kind} entry: example") as error:
                        self.read()
                    self.assertIn(str(other if separate else path), str(error.exception))
                    other.unlink(missing_ok=True)

    def test_new_and_deleted_description_modules_are_discovered_without_registration(self):
        self.description()
        before = self.read()
        new = self.description("nested/new.py", _PASS)
        self.assertIn("example", self.read()["passes"])
        new.unlink()
        self.assertEqual(self.read(), before)

    def test_fresh_source_wins_over_same_size_same_mtime_bytecode_and_module_cache(self):
        path = self.description(entries=f"{_CORE}, {_PASS}")
        original = path.read_text(encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        before = path.stat()
        name = "hefra._build.components.core"
        previous = ModuleType(name)
        previous.COMPONENTS = (CoreSpec(("StaleCache",)),)
        with mock.patch.dict(sys.modules, {name: previous}):
            first = self.read()
            path.write_text(original.replace("example", "changed"), encoding="utf-8")
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            self.assertEqual(path.stat().st_size, before.st_size)
            self.assertEqual(path.stat().st_mtime_ns, before.st_mtime_ns)
            second = self.read()
            self.assertEqual(list(first["passes"]), ["example"])
            self.assertEqual(list(second["passes"]), ["changed"])
            self.assertIs(sys.modules[name], previous)
        self.assertNotEqual(first, second)

    def test_temporary_modules_restore_prior_sys_modules_even_when_collection_fails(self):
        self.description("temporary.py")
        name = "hefra._build.components.temporary"
        for existing in (False, True):
            for valid in (False, True):
                with self.subTest(existing=existing, valid=valid):
                    previous = ModuleType(name)
                    self.description("temporary.py", source=(
                        _IMPORTS + f"COMPONENTS = ({_CORE},)\n" if valid else "COMPONENTS = [None]\n"
                    ))
                    with mock.patch.dict(sys.modules):
                        sys.modules.pop(name, None)
                        if existing:
                            sys.modules[name] = previous
                        if valid:
                            self.read()
                        else:
                            with self.assertRaises(ValueError):
                                self.read()
                        if existing:
                            self.assertIs(sys.modules[name], previous)
                        else:
                            self.assertNotIn(name, sys.modules)

    def test_each_read_returns_an_independent_normalized_snapshot(self):
        self.description(entries=f"{_CORE}, {_DIALECT}, {_PASS}")
        original = self.read()
        changed = self.read()
        changed["core_targets"].append("Mutated")
        changed["dialects"]["example"]["header"] = "Mutated.h"
        changed["passes"].clear()
        self.assertEqual(self.read(), original)


class ComponentSpecTest(unittest.TestCase):
    def test_specs_are_frozen_data_with_no_second_dependency_graph_fields(self):
        for spec, expected in (
            (CoreSpec(("Core",)), ["targets"]),
            (DialectSpec("example", "Dialect", "Example.h", "mlir::ExampleDialect"),
             ["name", "target", "header", "cpp_type"]),
            (PassSpec("example", "Pass", "Passes.h", "mlir::createExamplePass"),
             ["name", "target", "header", "factory"]),
        ):
            with self.subTest(spec=spec):
                self.assertEqual([field.name for field in fields(spec)], expected)
                with self.assertRaises(FrozenInstanceError):
                    setattr(spec, expected[0], "changed")

    def test_core_requires_a_nonempty_tuple_not_a_mutable_or_scalar_value(self):
        for targets in (None, [], ["MLIRIR"], "MLIRIR", (), {}, 12):
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                CoreSpec(targets)

    def test_invalid_cmake_targets_are_value_errors_even_for_unhashable_values(self):
        for target in ("", "--build", "Bad Target", "Bad;Target", "Bad\nTarget", None, 12, [], {}):
            for make in (
                lambda: CoreSpec((target,)),
                lambda: DialectSpec("example", target, "Example.h", "mlir::ExampleDialect"),
                lambda: PassSpec("example", target, "Passes.h", "mlir::createExamplePass"),
            ):
                with self.subTest(target=target, make=make), self.assertRaises(ValueError):
                    make()

    def test_invalid_names_headers_and_cpp_symbols_are_value_errors(self):
        invalid = {
            "name": ("", "1name", "cse,canonicalize", "cse)", "bad name", "bad;name", None, 12, []),
            "header": ("", "Example.hpp", "/absolute.h", "../Escape.h", "mlir/../Escape.h",
                       'Bad".h', "Bad\\Path.h", "Bad\nHeader.h", None, 12, []),
            "symbol": ("", "::mlir::Example", "mlir::", "mlir:::Example", "mlir::createPass()",
                       "mlir::Pass;bad", "1Bad", None, 12, []),
        }
        for field, values in invalid.items():
            for value in values:
                for spec_type in (DialectSpec, PassSpec):
                    args = ["example", "Target", "Example.h", "mlir::Example"]
                    args[{"name": 0, "header": 2, "symbol": 3}[field]] = value
                    with self.subTest(field=field, value=value, spec_type=spec_type):
                        with self.assertRaises(ValueError):
                            spec_type(*args)

    def test_valid_punctuation_and_nested_cpp_identifiers_are_accepted(self):
        self.assertEqual(CoreSpec(("MLIR::Entry-1.2+extra",)).targets, ("MLIR::Entry-1.2+extra",))
        dialect = DialectSpec("custom-dialect.v1", "MLIR::Dialect", "mlir/Custom-1/IR.h", "mlir::custom::Dialect")
        passes = PassSpec("custom-pass.v1", "MLIR::Transforms", "mlir/Passes.h", "mlir::custom::createPass")
        self.assertEqual(dialect.cpp_type, "mlir::custom::Dialect")
        self.assertEqual(passes.factory, "mlir::custom::createPass")


if __name__ == "__main__":
    unittest.main()
