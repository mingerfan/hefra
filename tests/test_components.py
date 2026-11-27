"""The manifest is an allowlist, not a second MLIR dependency graph."""

import copy
import json
import unittest
from unittest import mock

from hefra import components


class ComponentsTest(unittest.TestCase):
    def read(self, manifest):
        with mock.patch.object(components, "MANIFEST_PATH") as path:
            path.read_text.return_value = json.dumps(manifest)
            return components.read_manifest()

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
        for entry in manifest["dialects"].values():
            self.assertEqual(set(entry), {"target", "header", "type"})
        for entry in manifest["passes"].values():
            self.assertEqual(set(entry), {"target", "header", "factory"})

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
                for name in manifest[kind]:
                    self.assertIn(name, str(error.exception))

    def test_require_accepts_empty_and_repeated_supported_requests(self):
        manifest = components.read_manifest()
        components.require("dialects", [], manifest)
        components.require("passes", ["cse", "cse"], manifest)

    def test_manifest_rejects_extra_dependency_graph_fields(self):
        manifest = components.read_manifest()
        manifest["dependencies"] = {"MLIRTransforms": ["MLIRIR"]}
        with self.assertRaises(ValueError):
            self.read(manifest)
        manifest.pop("dependencies")
        manifest["passes"]["cse"]["dependencies"] = ["MLIRIR"]
        with self.assertRaises(ValueError):
            self.read(manifest)

    def test_manifest_rejects_nonobject_json_and_missing_sections(self):
        for manifest in (None, [], "manifest", 3, {}, {"core_targets": ["MLIRIR"]}):
            with self.subTest(manifest=manifest), self.assertRaises(ValueError):
                self.read(manifest)

    def test_manifest_rejects_names_that_can_inject_pass_pipeline_syntax(self):
        for name in ("", "cse,canonicalize", "cse)", "bad name", "bad;name"):
            for kind in ("dialects", "passes"):
                with self.subTest(kind=kind, name=name):
                    manifest = components.read_manifest()
                    spec = next(iter(manifest[kind].values()))
                    manifest[kind] = {name: spec}
                    with self.assertRaises(ValueError):
                        self.read(manifest)

    def test_manifest_rejects_invalid_sections_and_entry_fields(self):
        valid = components.read_manifest()
        invalid = []
        for value in ([], "MLIRIR", None):
            manifest = copy.deepcopy(valid)
            manifest["core_targets"] = value
            invalid.append(manifest)
        for kind in ("dialects", "passes"):
            manifest = copy.deepcopy(valid)
            manifest[kind] = []
            invalid.append(manifest)
            name = next(iter(valid[kind]))
            for value in (None, {}, {"target": "MLIRIR"}):
                manifest = copy.deepcopy(valid)
                manifest[kind][name] = value
                invalid.append(manifest)
            for value in ("", None, 12):
                manifest = copy.deepcopy(valid)
                manifest[kind][name]["header"] = value
                invalid.append(manifest)
        for index, manifest in enumerate(invalid):
            with self.subTest(case=index), self.assertRaises(ValueError):
                self.read(manifest)

    def test_manifest_rejects_invalid_cmake_targets(self):
        for target in ("", "--build", "Bad Target", "Bad;Target", None, 12):
            with self.subTest(target=target):
                manifest = components.read_manifest()
                manifest["core_targets"] = [target]
                with self.assertRaises(ValueError):
                    self.read(manifest)

    def test_unhashable_target_is_a_manifest_validation_error(self):
        # Invalid JSON values must not leak dict.fromkeys' implementation error.
        for target in ([], {}):
            with self.subTest(target=target):
                manifest = components.read_manifest()
                manifest["core_targets"] = [target]
                with self.assertRaises(ValueError):
                    self.read(manifest)


if __name__ == "__main__":
    unittest.main()
