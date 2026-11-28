"""Jinja generation tests; no CMake invocation, compiler or native import."""

from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

from jinja2 import UndefinedError

from hefra import components, generate


def example_manifest():
    return {
        "core_targets": ["ExternalCore", "Shared", "ExternalCore"],
        "dialects": {
            "first": {"target": "DialectEntry", "header": "mlir/Shared.h", "type": "test::First"},
            "second": {"target": "Shared", "header": "mlir/Second.h", "type": "test::Second"},
        },
        "passes": {
            "one": {"target": "PassEntry", "header": "mlir/Shared.h", "factory": "test::createOne"},
            "two": {"target": "PassEntry", "header": "mlir/Passes.h", "factory": "test::createTwo"},
            "three": {"target": "DialectEntry", "header": "mlir/Passes.h", "factory": "test::createThree"},
        },
    }


class GenerateTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.directory / "generated"
        self.manifest = example_manifest()

    def templates(self):
        directory = self.directory / "templates"
        directory.mkdir()
        for name in ("components.cmake.j2", "registrations.h.j2"):
            (directory / name).write_text(
                (generate.TEMPLATES_DIR / name).read_text(encoding="utf-8"), encoding="utf-8"
            )
        self.enterContext(mock.patch.object(generate, "TEMPLATES_DIR", directory))
        return directory

    def assert_snapshot(self, header, manifest):
        match = re.search(r"Py_BuildValue\(\n(.*?),\n(.*?)\n  \);", header, re.S)
        self.assertIsNotNone(match, header)
        fmt = "".join(re.findall(r'"([^"]*)"', match.group(1)))
        entry_format = "s:{s:s,s:s,s:s}"
        self.assertEqual(
            fmt, "{s:[" + "s" * len(manifest["core_targets"])
            + "],s:{" + entry_format * len(manifest["dialects"])
            + "},s:{" + entry_format * len(manifest["passes"]) + "}}",
        )
        args = ["core_targets", *manifest["core_targets"]]
        for kind, field in (("dialects", "type"), ("passes", "factory")):
            args.append(kind)
            for name, spec in manifest[kind].items():
                args.append(name)
                for key in ("target", "header", field):
                    args.extend((key, spec[key]))
        self.assertEqual(re.findall(r'"([^"]*)"', match.group(2)), args)

    def cmake_targets(self, text):
        match = re.search(r"set\(HEFRA_MLIR_TARGETS\s*(.*?)\n\)", text, re.S)
        self.assertIsNotNone(match, text)
        return re.findall(r'^\s*"([^"]+)"\s*$', match.group(1), re.M)

    def test_actual_descriptions_render_consistent_cmake_cpp_and_internal_snapshot(self):
        manifest = components.read_manifest()
        rendered = generate.render(manifest)
        self.assertEqual(set(rendered), {"components.cmake", "Components.h"})
        cmake, header = rendered["components.cmake"], rendered["Components.h"]
        self.assertEqual(self.cmake_targets(cmake), components.build_targets(manifest))
        self.assert_snapshot(header, manifest)
        for name, spec in manifest["dialects"].items():
            self.assertIn(f'{spec["type"]}::getDialectNamespace() != "{name}"', header)
            self.assertIn(f'registry.insert<{spec["type"]}>();', header)
        for name, spec in manifest["passes"].items():
            self.assertIn(f'auto pass = {spec["factory"]}();', header)
            self.assertIn(f'pass->getArgument() != "{name}"', header)
            self.assertIn(f'mlir::registerPass([] {{ return {spec["factory"]}(); }});', header)
        self.assertIn('if(NOT TARGET "${_target}")', cmake)
        self.assertIn("message(FATAL_ERROR", cmake)
        self.assertNotIn("registerAllDialects", header)
        self.assertNotIn("registerAllPasses", header)

    def test_render_is_deterministic_and_does_not_mutate_input(self):
        original = copy.deepcopy(self.manifest)
        first = generate.render(self.manifest)
        self.assertEqual(first, generate.render(copy.deepcopy(self.manifest)))
        self.assertEqual(self.manifest, original)
        for text in first.values():
            self.assertTrue(text.endswith("\n"))

    def test_targets_and_headers_are_stably_deduplicated_across_all_kinds(self):
        rendered = generate.render(self.manifest)
        self.assertEqual(
            self.cmake_targets(rendered["components.cmake"]),
            ["ExternalCore", "Shared", "DialectEntry", "PassEntry"],
        )
        self.assertEqual(
            re.findall(r'^#include "([^"]+)"$', rendered["Components.h"], re.M),
            ["mlir/Shared.h", "mlir/Second.h", "mlir/Passes.h"],
        )
        # Deduplicating build inputs must not discard distinct registrations.
        self.assertEqual(rendered["Components.h"].count("registry.insert<"), 2)
        self.assertEqual(rendered["Components.h"].count("mlir::registerPass("), 3)
        self.assert_snapshot(rendered["Components.h"], self.manifest)

    def test_empty_dialect_or_pass_sections_still_produce_registration_functions(self):
        for has_dialects, has_passes in ((False, False), (True, False), (False, True)):
            with self.subTest(dialects=has_dialects, passes=has_passes):
                manifest = copy.deepcopy(self.manifest)
                if not has_dialects:
                    manifest["dialects"] = {}
                if not has_passes:
                    manifest["passes"] = {}
                rendered = generate.render(manifest)
                header = rendered["Components.h"]
                self.assertIn("inline bool registerConfiguredDialects(", header)
                self.assertIn("inline bool registerConfiguredPasses(", header)
                self.assertEqual(header.count("  return true;"), 2)
                self.assertEqual(header.count("registry.insert<"), len(manifest["dialects"]))
                self.assertEqual(header.count("mlir::registerPass("), len(manifest["passes"]))
                names = re.search(r"configuredPassNames\[\] = \{(.*?)\};", header, re.S)
                self.assertIsNotNone(names, header)
                self.assertEqual(re.findall(r'"([^"]+)"', names.group(1)), list(manifest["passes"]))
                self.assertTrue(names.group(1).strip().endswith("nullptr"))
                self.assert_snapshot(header, manifest)
                self.assertEqual(self.cmake_targets(rendered["components.cmake"]), components.build_targets(manifest))
                if not has_dialects and not has_passes:
                    self.assertNotIn("#include", header)

    def test_strict_undefined_rejects_missing_registration_fields(self):
        for kind, name, field in (("dialects", "first", "type"), ("passes", "one", "factory")):
            with self.subTest(kind=kind, field=field):
                manifest = copy.deepcopy(self.manifest)
                del manifest[kind][name][field]
                with self.assertRaises(UndefinedError):
                    generate.render(manifest)

    def test_strict_undefined_template_failure_changes_neither_existing_output(self):
        generate.generate(self.output, self.manifest)
        before = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in self.output.iterdir()}
        templates = self.templates()
        # The first template renders successfully; the second must fail before
        # either output is handed to the atomic writer.
        with (templates / "registrations.h.j2").open("a", encoding="utf-8") as stream:
            stream.write("{{ misspelled_context_value }}\n")
        with mock.patch.object(generate, "write_if_changed") as write:
            with self.assertRaises(UndefinedError):
                generate.generate(self.output, self.manifest)
        write.assert_not_called()
        after = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in self.output.iterdir()}
        self.assertEqual(after, before)

    def test_generate_creates_both_outputs_and_returns_only_changed_paths(self):
        rendered = generate.render(self.manifest)
        changed = generate.generate(self.output, self.manifest)
        self.assertEqual(changed, [self.output / name for name in rendered])
        for path in changed:
            self.assertEqual(path.read_text(encoding="utf-8"), rendered[path.name])
        self.assertEqual({path.name for path in self.output.iterdir()}, set(rendered))

    def test_unchanged_generation_preserves_mtime_without_replacing_files(self):
        paths = generate.generate(self.output, self.manifest)
        for index, path in enumerate(paths):
            os.utime(path, ns=(1_600_000_000_000_000_000 + index,) * 2)
        before = {path: (path.stat().st_mtime_ns, path.stat().st_ino) for path in paths}
        with mock.patch.object(generate.os, "replace", side_effect=AssertionError("Unchanged output was rewritten")):
            self.assertEqual(generate.generate(self.output, self.manifest), [])
        self.assertEqual({path: (path.stat().st_mtime_ns, path.stat().st_ino) for path in paths}, before)

    def test_registration_only_change_does_not_rewrite_cmake_output(self):
        generate.generate(self.output, self.manifest)
        cmake = self.output / "components.cmake"
        os.utime(cmake, ns=(1_600_000_000_000_000_000,) * 2)
        before = cmake.stat().st_mtime_ns
        self.manifest["passes"]["one"]["factory"] = "test::createChanged"
        self.assertEqual(generate.generate(self.output, self.manifest), [self.output / "Components.h"])
        self.assertEqual(cmake.stat().st_mtime_ns, before)
        self.assertIn("test::createChanged()", (self.output / "Components.h").read_text(encoding="utf-8"))

    def test_template_edits_are_observed_even_with_same_mtime_and_size(self):
        templates = self.templates()
        generate.generate(self.output, self.manifest)
        for template, output in (("components.cmake.j2", "components.cmake"),
                                 ("registrations.h.j2", "Components.h")):
            with self.subTest(template=template):
                path = templates / template
                before = path.stat()
                path.write_text(path.read_text(encoding="utf-8").replace("Generated", "GENERATED"), encoding="utf-8")
                os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
                self.assertEqual(path.stat().st_size, before.st_size)
                self.assertEqual(path.stat().st_mtime_ns, before.st_mtime_ns)
                self.assertEqual(generate.generate(self.output, self.manifest), [self.output / output])
                self.assertIn("GENERATED from Python", (self.output / output).read_text(encoding="utf-8"))
                self.assertEqual(generate.generate(self.output, self.manifest), [])

    def test_default_generation_rereads_added_changed_and_deleted_descriptions(self):
        descriptions = self.directory / "descriptions"
        descriptions.mkdir()
        (descriptions / "core.py").write_text(
            "from hefra.component_spec import CoreSpec\nCOMPONENTS = (CoreSpec(('Core',)),)\n",
            encoding="utf-8",
        )
        with mock.patch.object(components, "COMPONENTS_DIR", descriptions):
            initial = generate.generate(self.output)
            original = {path.name: path.read_bytes() for path in initial}
            nested = descriptions / "nested"
            nested.mkdir()
            added = nested / "extra.py"
            source = (
                "from hefra.component_spec import PassSpec\n"
                "COMPONENTS = (PassSpec('one', 'PassEntry', 'Passes.h', 'test::createOne'),)\n"
            )
            added.write_text(source, encoding="utf-8")
            self.assertEqual(generate.generate(self.output), initial)
            self.assertIn('"PassEntry"', (self.output / "components.cmake").read_text(encoding="utf-8"))
            header = self.output / "Components.h"
            self.assertEqual(list(components.read_manifest()["passes"]), ["one"])
            self.assert_snapshot(header.read_text(encoding="utf-8"), components.read_manifest())
            before = added.stat()
            added.write_text(source.replace("'one'", "'two'").replace("createOne", "createTwo"), encoding="utf-8")
            os.utime(added, ns=(before.st_atime_ns, before.st_mtime_ns))
            self.assertEqual(added.stat().st_size, before.st_size)
            self.assertEqual(generate.generate(self.output), [header])
            self.assertEqual(list(components.read_manifest()["passes"]), ["two"])
            self.assert_snapshot(header.read_text(encoding="utf-8"), components.read_manifest())
            added.unlink()
            self.assertEqual(generate.generate(self.output), initial)
            self.assertEqual({path.name: path.read_bytes() for path in initial}, original)
            self.assertEqual(generate.generate(self.output), [])

    def test_changed_file_is_atomically_replaced_from_same_directory(self):
        path = self.output / "unicode.txt"
        replace = generate.os.replace
        sources = []

        def check_replace(source, destination):
            self.assertEqual(source.parent, destination.parent)
            self.assertNotEqual(source, destination)
            self.assertEqual(source.read_text(encoding="utf-8"), "generated \u03bb\n")
            sources.append(source)
            replace(source, destination)

        with mock.patch.object(generate.os, "replace", side_effect=check_replace) as mocked:
            self.assertTrue(generate.write_if_changed(path, "generated \u03bb\n"))
        mocked.assert_called_once()
        self.assertEqual(path.read_text(encoding="utf-8"), "generated \u03bb\n")
        self.assertTrue(all(not source.exists() for source in sources))
        self.assertEqual(list(self.output.iterdir()), [path])
        self.assertFalse(generate.write_if_changed(path, "generated \u03bb\n"))

    def test_failed_atomic_replace_preserves_existing_output_and_cleans_temporary_file(self):
        self.output.mkdir()
        path = self.output / "existing.txt"
        path.write_text("old contents\n", encoding="utf-8")
        with mock.patch.object(generate.os, "replace", side_effect=OSError("replace failed")):
            with self.assertRaisesRegex(OSError, "replace failed"):
                generate.write_if_changed(path, "new contents\n")
        self.assertEqual(path.read_text(encoding="utf-8"), "old contents\n")
        self.assertEqual(list(self.output.iterdir()), [path])


class GenerateCommandTest(unittest.TestCase):
    def setUp(self):
        self.output = io.StringIO()
        self.error = io.StringIO()
        self.enterContext(redirect_stdout(self.output))
        self.enterContext(redirect_stderr(self.error))
        self.enterContext(mock.patch.object(sys, "argv", ["hefra.generate", "--output-dir", "/mock/output"]))
        self.generate = self.enterContext(mock.patch.object(generate, "generate"))

    def test_main_reports_changed_outputs(self):
        self.generate.return_value = [Path("/mock/output/components.cmake"), Path("/mock/output/Components.h")]
        self.assertEqual(generate.main(), 0)
        self.generate.assert_called_once_with(Path("/mock/output"))
        self.assertIn("Generated components.cmake", self.output.getvalue())
        self.assertIn("Generated Components.h", self.output.getvalue())

    def test_main_reports_unchanged_outputs(self):
        self.generate.return_value = []
        self.assertEqual(generate.main(), 0)
        self.assertIn("already up to date", self.output.getvalue())

    def test_description_template_and_io_failures_are_clean_cli_errors(self):
        for error in (ValueError("bad description"), UndefinedError("missing variable"), OSError("cannot write")):
            with self.subTest(error=type(error).__name__):
                self.generate.side_effect = error
                with self.assertRaises(SystemExit) as exit:
                    generate.main()
                self.assertEqual(exit.exception.code, 1)
                self.assertIn(f"Component generation failed: {error}", self.error.getvalue())
        self.assertEqual(self.output.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
