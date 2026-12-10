"""Generate component inputs without configuring CMake or building the runtime."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

from jinja2 import UndefinedError

from hefra._build import components, extensions, generate
from hefra._native.errors import BuildError
from hefra._native.manifest import validate_bundle_manifest_payload


OUTPUT_NAMES = ("components.cmake", "DialectRegistration.inc", "PassRegistration.inc")


def cmake_lists(text):
    # The file must contain only the target and selected dialect declarations.
    body = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    match = re.fullmatch(
        r'set\(HEFRA_MLIR_TARGETS((?:\n  "[^"\n]+")*)\n\)\n'
        r'set\(HEFRA_SELECTED_DIALECTS((?:\n  "[^"\n]+")*)\n\)',
        body,
    )
    if not match:
        raise AssertionError(f"Unexpected CMake content: {text}")
    return tuple(re.findall(r'^  "([^"]+)"$', group, re.M) for group in match.groups())


class GenerateTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.directory / "generated"
        self.manifest = components.read_manifest()

    def snapshot(self):
        return {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in self.output.iterdir()}

    def test_selection_preserves_declaration_order_and_rejects_unknown_names(self):
        select = generate.select_components
        self.assertEqual(select(self.manifest), self.manifest)
        selected = select(self.manifest, dialects="func, arith,func", passes="cse,cse")
        self.assertEqual(list(selected["dialects"]), ["arith", "func"])
        self.assertEqual(list(selected["passes"]), ["cse"])
        self.assertEqual(selected["core_targets"], self.manifest["core_targets"])
        self.assertEqual(list(self.manifest["passes"]), ["canonicalize", "cse"])
        for kind in ("dialects", "passes"):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, f"Unsupported {kind}: missing"):
                select(self.manifest, **{kind: "missing"})

    def test_cli_generates_only_selected_registrations_and_keeps_shared_pass_target(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(generate.main([
                "--output-dir", str(self.output), "--dialects", "func", "--passes", "cse",
            ]), 0)
        rendered = {path.name: path.read_text(encoding="utf-8") for path in self.output.iterdir()}
        self.assertEqual(set(rendered), set(OUTPUT_NAMES))
        self.assertEqual(cmake_lists(rendered["components.cmake"]), ([
            "MLIRIR", "MLIRParser", "MLIRPass", "MLIRFuncDialect", "MLIRTransforms",
        ], ["func"]))
        dialects = rendered["DialectRegistration.inc"]
        self.assertIn('#include "mlir/IR/DialectRegistry.h"', dialects)
        self.assertIn('registry.insert<mlir::func::FuncDialect>();', dialects)
        self.assertNotIn("Arith", dialects)
        passes = rendered["PassRegistration.inc"]
        self.assertIn('inline constexpr std::array<PassEntry, 1> upstreamPasses', passes)
        self.assertIn('PassEntry{"cse", []', passes)
        self.assertIn('return mlir::createCSEPass();', passes)
        self.assertNotIn("Canonicalizer", passes)
        for name in OUTPUT_NAMES[1:]:
            text = rendered[name]
            self.assertIn("namespace hefra::generated {", text)
            self.assertNotRegex(text, r"Python\.h|\bPyObject\b|\bPy_[A-Za-z_]+")

    def test_render_deduplicates_targets_across_kinds_and_headers_within_each_kind(self):
        header = "mlir/Transforms/Passes.h"
        selection = generate.select_components(self.manifest, dialects="arith,func", passes="canonicalize,cse")
        for entry in selection["dialects"].values():
            entry["header"] = header
            entry["target"] = "MLIRTransforms"
        cmake, dialects, passes = generate.render(selection).values()
        self.assertEqual(cmake_lists(cmake), (
            ["MLIRIR", "MLIRParser", "MLIRPass", "MLIRTransforms"], ["arith", "func"],
        ))
        for contents in (dialects, passes):
            self.assertEqual(contents.count(f'#include "{header}"'), 1)
        self.assertEqual(dialects.count("registry.insert<"), 2)
        self.assertEqual(passes.count("PassEntry{"), 2)

    def test_empty_selection_keeps_core_targets_and_empty_registrations(self):
        selection = generate.select_components(self.manifest, dialects="none", passes="none")
        cmake, dialects, passes = generate.render(selection).values()
        self.assertEqual(cmake_lists(cmake), (["MLIRIR", "MLIRParser", "MLIRPass"], []))
        self.assertIn("inline void registerUpstreamDialects(mlir::DialectRegistry &registry)", dialects)
        self.assertNotIn("registry.insert<", dialects)
        self.assertIn("std::unique_ptr<mlir::Pass> (*create)();", passes)
        self.assertIn("inline constexpr std::array<PassEntry, 0> upstreamPasses", passes)
        self.assertNotIn("PassEntry{", passes)
        self.assertNotIn("mlir/Transforms/Passes.h", passes)

    def test_unchanged_generation_preserves_mtime_and_pass_edit_only_updates_pass_table(self):
        paths = generate.generate(self.output)
        self.assertEqual(paths, [self.output / name for name in OUTPUT_NAMES])
        for path in paths:
            os.utime(path, ns=(1_600_000_000_000_000_000,) * 2)
        before = self.snapshot()
        self.assertEqual(generate.generate(self.output), [])
        self.assertEqual(self.snapshot(), before)
        self.manifest["passes"]["cse"]["factory"] = "mlir::createChangedPass"
        self.assertEqual(generate.generate(self.output, self.manifest), [paths[2]])
        after = self.snapshot()
        for name in OUTPUT_NAMES[:2]:
            self.assertEqual(after[name], before[name])

    def test_generation_discovers_new_descriptions_and_rereads_same_size_edits(self):
        descriptions = self.directory / "descriptions"
        extra = descriptions / "nested" / "extra.py"
        extra.parent.mkdir(parents=True)
        (descriptions / "core.py").write_text(
            "from hefra.component_spec import CoreSpec\nCOMPONENTS = (CoreSpec(('Core',)),)\n",
            encoding="utf-8",
        )
        source = (
            "from hefra.component_spec import PassSpec\n"
            "COMPONENTS = (PassSpec('one', 'Extra', 'Passes.h', 'test::createOne'),)\n"
        )
        with mock.patch.object(components, "COMPONENTS_DIR", descriptions):
            generate.generate(self.output)
            extra.write_text(source, encoding="utf-8")
            table = self.output / "PassRegistration.inc"
            self.assertEqual(generate.generate(self.output), [self.output / "components.cmake", table])
            before = extra.stat()
            extra.write_text(source.replace("createOne", "createTwo"), encoding="utf-8")
            os.utime(extra, ns=(before.st_atime_ns, before.st_mtime_ns))
            self.assertEqual(generate.generate(self.output), [table])
            self.assertIn("test::createTwo()", table.read_text(encoding="utf-8"))

    def test_extension_capabilities_match_generated_api_audit_and_manifest(self):
        root = self.directory / 'extensions' / 'demo'
        root.mkdir(parents=True)
        (root / 'kernel.cu').write_bytes(b'device')
        (root / 'kernel.meta.json').write_text(json.dumps({
            'schema_version': 1,
            'source': 'kernel.cu',
            'kernels': [{
                'entry_name': 'demo_kernel',
                'binding_count': 1,
                'constant_count': 0,
                'binding_access': ['RW'],
                'binding_format': ['canonical_u64_le'],
                'binding_min_align': [8],
                'fixed_block_dim': [0, 0, 0],
                'max_dynamic_shared_bytes': 0,
                'in_place_pairs': [],
            }],
        }), encoding='utf-8')
        for kinds in [('passes',), ('host_funcs',), ('passes', 'host_funcs')]:
            with self.subTest(kinds=kinds):
                (root / 'hefra_ext.py').write_text(
                    'from hefra.extension_spec import ExtensionSpec\n'
                    f'EXTENSION = ExtensionSpec(registration_kinds={kinds!r}, cuda_kernels=("kernel.cu",))')
                macros = {'passes': 'HEFRA_REGISTER_PASSES', 'host_funcs': 'HEFRA_REGISTER_EXT_FUNCS'}
                (root / 'impl.cpp').write_text('\n'.join(macros[k] + '(r) {}' for k in kinds))
                exts = extensions.resolve_and_load_extensions(self.directory)
                rendered = generate.render_extensions(exts)
                wrapper = rendered['ext_python/ext/demo/__init__.py']
                bindings = rendered['ext/ext__demo/Bindings.cpp']
                cmake = rendered['extensions.cmake']
                self.assertNotIn('--source "kernel.cu"', cmake)
                self.assertIn('kernel.cu', generate.render_extension_watches(None, exts))
                raw = json.loads(generate.render_bundle_manifest(self.manifest, exts))
                self.assertNotIn(str(root), json.dumps(raw))
                self.assertEqual(validate_bundle_manifest_payload(raw, 'fixture'), raw)
                entry = raw['extensions']['extensions/demo']
                for kind, api in [('passes', 'register_passes'), ('host_funcs', 'register_ext_funcs')]:
                    self.assertEqual(entry['has_' + kind], kind in kinds)
                    self.assertEqual('"' + api + '"' in wrapper, kind in kinds)
                    self.assertEqual(f'module.def("{api}"' in bindings, kind in kinds)
                    self.assertEqual('--' + api.replace('_', '-') + '-symbol' in cmake, kind in kinds)
                self.assertEqual(entry['cuda_kernels'], {'kernel.cu': hashlib.sha256(b'device').hexdigest()})
                for bit in ('has_passes', 'has_host_funcs', 'has_cuda_kernels'):
                    saved = entry.pop(bit)
                    with self.assertRaises(BuildError):
                        validate_bundle_manifest_payload(raw, 'fixture')
                    entry[bit] = 1
                    with self.assertRaises(BuildError):
                        validate_bundle_manifest_payload(raw, 'fixture')
                    entry[bit] = saved
                raw['schema'] = 1
                for bit in ('has_passes', 'has_host_funcs', 'has_cuda_kernels'):
                    del entry[bit]
                legacy = validate_bundle_manifest_payload(raw, 'fixture')['extensions']['extensions/demo']
                self.assertTrue(legacy['has_passes'])
                self.assertFalse(legacy['has_host_funcs'] or legacy['has_cuda_kernels'])

    def test_unknown_cli_component_does_not_create_outputs(self):
        error = io.StringIO()
        with redirect_stderr(error), self.assertRaises(SystemExit) as raised:
            generate.main(["--output-dir", str(self.output), "--passes", "cse,missing"])
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("Unsupported passes: missing", error.getvalue())
        self.assertFalse(self.output.exists())

    def test_last_template_error_does_not_write_any_output(self):
        generate.generate(self.output)
        before = self.snapshot()
        templates = self.directory / "templates"
        templates.mkdir()
        for name in OUTPUT_NAMES:
            filename = f"{name}.j2"
            (templates / filename).write_bytes((generate.TEMPLATES_DIR / filename).read_bytes())
        with (templates / "PassRegistration.inc.j2").open("a", encoding="utf-8") as stream:
            stream.write("{{ missing_variable }}\n")
        selection = generate.select_components(self.manifest, dialects="none")
        with mock.patch.object(generate, "TEMPLATES_DIR", templates), self.assertRaises(UndefinedError):
            generate.generate(self.output, selection)
        self.assertEqual(self.snapshot(), before)


if __name__ == "__main__":
    unittest.main()
