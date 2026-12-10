"""Unit tests for auto-discovered extensions, lazy scoping, hygiene checks, and codegen."""

import io
import os
import shutil
import subprocess
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from hefra._build import components, extensions, generate
from hefra._build.check_extension import (
    audit_object_files,
    audit_preprocessed_sources,
    check_extension_sources,
    check_nm_lines,
    strip_cpp_comments_and_strings,
)
from hefra.component_spec import DialectSpec, PassSpec
from hefra.extension_spec import ExtensionSpec

_VALID_CPP = """#include "hefra/Extension.h"
namespace { struct DummyPass {}; }
HEFRA_REGISTER_PASSES(registry) { registry.add<DummyPass>(); }
"""


class ExtensionSpecTest(unittest.TestCase):
    def test_defaults_and_valid_spec(self):
        spec = ExtensionSpec(
            sources=("Pass.cpp", "detail/Helper.cpp"),
            python_sources=("passes.py",),
            mlir_targets=("MLIRArithDialect",),
            dialects=(DialectSpec("scf", "MLIRSCFDialect", "mlir/Dialect/SCF/IR/SCF.h", "mlir::scf::SCFDialect"),),
            passes=(PassSpec("sccp", "MLIRTransforms", "mlir/Transforms/Passes.h", "mlir::createSCCPPass"),),
            pass_prefix="custom-opt-",
            derived_from="benchmarks/other/Pass.cpp",
        )
        self.assertEqual(spec.sources, ("Pass.cpp", "detail/Helper.cpp"))
        self.assertEqual(spec.derived_from, "benchmarks/other/Pass.cpp")

    def test_rejects_invalid_paths_targets_and_reserved_python_names(self):
        invalid_kwargs = [
            {"registration_kinds": "passes"},
            {"registration_kinds": ("passes", "passes")},
            {"registration_kinds": ("unknown",)},
            {"cuda_kernels": ("a.cuh",)},
            {"cuda_kernels": ("../k.cu",)},
            {"cuda_kernels": ("k;bad.cu",)},
            {"cuda_kernels": ("k.cu", "k.cu")},
            {"sources": "Pass.cpp"},
            {"sources": (".",)},
            {"sources": ("./Pass.cpp",)},
            {"sources": ("/abs/Pass.cpp",)},
            {"sources": ("../escape.cpp",)},
            {"sources": ("Pass.c",)},
            {"python_sources": (".",)},
            {"python_sources": ("hefra_ext.py",)},
            {"python_sources": ("__init__.py",)},
            {"python_sources": ("sub/__init__.py",)},
            {"python_sources": ("helper.txt",)},
            {"mlir_targets": ("Bad;Target",)},
            {"dialects": ("not-a-spec",)},
            {"passes": ("not-a-spec",)},
            {"pass_prefix": ""},
            {"pass_prefix": "1bad-"},
            {"derived_from": "   "},
            {"derived_from": "/abs/other/Pass.cpp"},
            {"derived_from": "../escape/Pass.cpp"},
            {"derived_from": "benchmarks\\other\\Pass.cpp"},
            {"derived_from": "C:/drive/Pass.cpp"},
        ]
        for kwargs in invalid_kwargs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ExtensionSpec(**kwargs)


class ExtensionDiscoveryAndSelectionTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def write(self, rel: str, content: str) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def test_discovers_all_three_layers_including_zero_config_pure_python_l1(self):
        self.write("examples/loose.cpp", "int main() { return 0; }\n")
        self.write("examples/_hidden/Pass.cpp", _VALID_CPP)
        self.write("examples/cse_demo/MarkModule.cpp", _VALID_CPP)
        self.write("examples/cse_demo/run.py", "print('demo')\n")
        self.write("benchmarks/fhe_mul/Pass.cpp", _VALID_CPP)
        self.write("benchmarks/fhe_mul/Utils.h", "#pragma once\n")
        self.write("benchmarks/pure_py/run.py", "print('no cpp')\n")
        self.write("extensions/hoisted_opt/Opt.cpp", _VALID_CPP)
        self.write("extensions/hoisted_opt/helpers.py", "VALUE = 1\n")
        # Zero-config pure-Python L1 extension (no hefra_ext.py)
        self.write("extensions/py_only/pipeline.py", "def build(): pass\n")

        catalog = extensions.discover_extensions(self.root)
        self.assertEqual(
            list(catalog),
            [
                "extensions/hoisted_opt",
                "extensions/py_only",
                "benchmarks/fhe_mul",
                "examples/cse_demo",
            ],
        )
        hoisted = catalog["extensions/hoisted_opt"]
        self.assertTrue(hoisted["default_enabled"])
        self.assertEqual(hoisted["python_module"], "hefra.ext.hoisted_opt")
        self.assertEqual(hoisted["cpp_namespace"], "hefra_ext::ext::hoisted_opt")
        self.assertEqual(hoisted["sources"], ("Opt.cpp",))
        self.assertEqual(hoisted["python_sources"], ("helpers.py",))
        self.assertEqual(hoisted["pass_prefix"], "hoisted-opt-")

        bench = catalog["benchmarks/fhe_mul"]
        self.assertFalse(bench["default_enabled"])
        self.assertEqual(bench["python_module"], "hefra.bench.fhe_mul")
        self.assertEqual(bench["cpp_namespace"], "hefra_ext::bench::fhe_mul")
        self.assertEqual(bench["pass_prefix"], "bench-fhe-mul-")
        self.assertEqual(bench["headers"], ("Utils.h",))
        self.assertEqual(bench["python_sources"], ())

        demo = catalog["examples/cse_demo"]
        self.assertFalse(demo["default_enabled"])
        self.assertEqual(demo["python_module"], "hefra.example.cse_demo")
        self.assertEqual(demo["pass_prefix"], "cse-demo-")
        self.assertEqual(demo["python_sources"], ())

        py_only = catalog["extensions/py_only"]
        self.assertEqual(py_only["sources"], ())
        self.assertEqual(py_only["python_sources"], ("pipeline.py",))

    def test_unselected_broken_benchmark_never_blocks_lazy_resolution(self):
        self.write("extensions/hoisted_ok/Opt.cpp", _VALID_CPP)
        self.write("benchmarks/good_bench/Pass.cpp", _VALID_CPP)
        good_run = self.write("benchmarks/good_bench/run.py", "")
        # Broken unselected benchmarks: syntax/runtime error and invalid dir name
        self.write("benchmarks/broken_bench/hefra_ext.py", "raise RuntimeError('must not execute')\n")
        self.write("benchmarks/bad-hyphen/Pass.cpp", _VALID_CPP)

        self.assertEqual(extensions.resolve_and_load_extensions(self.root, selection="none"), {})
        self.assertEqual(
            list(extensions.resolve_and_load_extensions(self.root, selection=None)),
            ["extensions/hoisted_ok"],
        )
        self.assertEqual(
            list(extensions.resolve_and_load_extensions(self.root, selection="hoisted")),
            ["extensions/hoisted_ok"],
        )
        detected = extensions.extension_for_script(good_run, self.root)
        self.assertEqual(detected, "benchmarks/good_bench")
        self.assertEqual(
            list(extensions.resolve_and_load_extensions(self.root, script_extension=detected)),
            ["extensions/hoisted_ok", "benchmarks/good_bench"],
        )
        # Explicitly selecting the broken benchmark DOES fail.
        with self.assertRaisesRegex(ValueError, "must not execute"):
            extensions.resolve_and_load_extensions(self.root, selection="benchmarks/broken_bench")
        with self.assertRaisesRegex(ValueError, "use underscores, not hyphens"):
            extensions.resolve_and_load_extensions(self.root, selection="benchmarks/bad-hyphen")

    def test_rejects_cross_directory_symlink_escape(self):
        target = self.write("benchmarks/other_bench/Pass.cpp", _VALID_CPP)
        stolen_dir = self.root / "benchmarks" / "thief_bench"
        stolen_dir.mkdir(parents=True)
        (stolen_dir / "Pass.cpp").symlink_to(target)
        with self.assertRaisesRegex(ValueError, "resolves outside"):
            extensions.resolve_and_load_extensions(self.root, selection="benchmarks/thief_bench")

        # Symlinked extension directory pointing to a sibling inside the same layer must fail.
        sibling_link = self.root / "benchmarks" / "sibling_link"
        sibling_link.symlink_to(self.root / "benchmarks" / "other_bench")
        with self.assertRaisesRegex(ValueError, "must not be a symlink"):
            extensions.resolve_and_load_extensions(self.root, selection="benchmarks/sibling_link")

        # Symlinked subdirectory inside an extension must fail.
        sub_dir = self.root / "benchmarks" / "sub_escape"
        sub_dir.mkdir(parents=True)
        (sub_dir / "Pass.cpp").write_text(_VALID_CPP, encoding="utf-8")
        (sub_dir / "linked").symlink_to(self.root / "benchmarks" / "other_bench")
        with self.assertRaisesRegex(ValueError, "cross-directory symlinks are forbidden"):
            extensions.resolve_and_load_extensions(self.root, selection="benchmarks/sub_escape")

    def test_unreadable_unselected_sibling_does_not_block_explicit_selection(self):
        self.write("benchmarks/good/Pass.cpp", _VALID_CPP)
        good_run = self.write("benchmarks/good/run.py", "")
        unreadable = self.root / "benchmarks" / "unreadable_sibling"
        unreadable.mkdir(parents=True)
        (unreadable / "Pass.cpp").write_text(_VALID_CPP, encoding="utf-8")
        unreadable.chmod(0o000)
        try:
            self.assertEqual(
                list(extensions.resolve_and_load_extensions(self.root, selection="benchmarks/good")),
                ["benchmarks/good"],
            )
            detected = extensions.extension_for_script(good_run, self.root)
            self.assertEqual(detected, "benchmarks/good")
            self.assertEqual(
                list(extensions.resolve_and_load_extensions(self.root, script_extension=detected)),
                ["benchmarks/good"],
            )
        finally:
            unreadable.chmod(0o755)

    def test_script_scoped_detection_and_selection_modes(self):
        self.write("extensions/shared_opt/Opt.cpp", _VALID_CPP)
        self.write("benchmarks/bench_a/Pass.cpp", _VALID_CPP)
        run_a = self.write("benchmarks/bench_a/run.py", "")
        self.write("benchmarks/bench_b/Pass.cpp", _VALID_CPP)
        self.write("examples/cse_demo/MarkModule.cpp", _VALID_CPP)
        run_demo = self.write("examples/cse_demo/run.py", "")
        loose = self.write("examples/loose.py", "")

        catalog = extensions.discover_extensions(self.root)
        self.assertEqual(extensions.extension_for_script(run_a, self.root, catalog), "benchmarks/bench_a")
        self.assertEqual(extensions.extension_for_script(run_demo, self.root, catalog), "examples/cse_demo")
        self.assertIsNone(extensions.extension_for_script(loose, self.root, catalog))

        sel_a = extensions.select_extensions(catalog, script_extension="benchmarks/bench_a")
        self.assertEqual(list(sel_a), ["extensions/shared_opt", "benchmarks/bench_a"])

        sel_hoisted = extensions.select_extensions(catalog, selection="hoisted")
        self.assertEqual(list(sel_hoisted), ["extensions/shared_opt"])

        sel_prof = extensions.select_extensions(
            catalog,
            script_extension="benchmarks/bench_a",
            extra_extensions=("benchmarks/bench_b",),
        )
        self.assertEqual(list(sel_prof), ["extensions/shared_opt", "benchmarks/bench_a", "benchmarks/bench_b"])

        self.assertEqual(list(extensions.select_extensions(catalog, selection="all")), list(catalog))
        self.assertEqual(extensions.select_extensions(catalog, selection="none"), {})
        self.assertEqual(
            list(extensions.select_extensions(catalog, selection="cse_demo")),
            ["examples/cse_demo"],
        )

        with self.assertRaises(extensions.UnsupportedExtensionError):
            extensions.select_extensions(catalog, selection="missing_ext")

    def test_ambiguous_bare_name_and_prefix_collision_are_rejected(self):
        self.write("extensions/dup/A.cpp", _VALID_CPP)
        self.write("benchmarks/dup/B.cpp", _VALID_CPP)
        catalog = extensions.discover_extensions(self.root)
        with self.assertRaisesRegex(extensions.UnsupportedExtensionError, "Ambiguous"):
            extensions.select_extensions(catalog, selection="dup")

        self.write(
            "benchmarks/dup/hefra_ext.py",
            "from hefra.extension_spec import ExtensionSpec\nEXTENSION = ExtensionSpec(pass_prefix='dup-')\n",
        )
        catalog = extensions.discover_extensions(self.root)
        with self.assertRaisesRegex(ValueError, "same pass_prefix"):
            extensions.select_extensions(catalog, selection="all")

    def test_local_upstream_dependencies_are_merged_and_protected_from_silent_drop(self):
        self.write(
            "benchmarks/local_dialect/hefra_ext.py",
            "from hefra.component_spec import DialectSpec, PassSpec\n"
            "from hefra.extension_spec import ExtensionSpec\n"
            "EXTENSION = ExtensionSpec(\n"
            "    mlir_targets=('MLIRTransformUtils',),\n"
            "    dialects=(DialectSpec('scf', 'MLIRSCFDialect', 'mlir/Dialect/SCF/IR/SCF.h', 'mlir::scf::SCFDialect'),),\n"
            "    passes=(PassSpec('sccp', 'MLIRTransforms', 'mlir/Transforms/Passes.h', 'mlir::createSCCPPass'),),\n"
            ")\n",
        )
        self.write("benchmarks/local_dialect/Pass.cpp", _VALID_CPP)
        selected = extensions.resolve_and_load_extensions(self.root, selection="benchmarks/local_dialect")
        merged = extensions.merge_extension_components(components.read_manifest(), selected)
        self.assertIn("scf", merged["dialects"])
        self.assertIn("sccp", merged["passes"])

        # Explicit exclusion of required dialect or pass must fail loudly.
        trimmed_d = components.select_components(merged, dialects="none", passes=None)
        with self.assertRaisesRegex(ValueError, "requires dialects \\(scf\\)"):
            extensions.validate_extension_component_requirements(
                trimmed_d, selected, dialects_arg="none",
            )
        trimmed_p = components.select_components(merged, dialects=None, passes="none")
        with self.assertRaisesRegex(ValueError, "requires passes \\(sccp\\)"):
            extensions.validate_extension_component_requirements(
                trimmed_p, selected, passes_arg="none",
            )


class HygieneCheckTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    @unittest.skipUnless(shutil.which('c++') and shutil.which('nm'), 'requires a C++ compiler and nm')
    def test_host_only_audit_checks_each_layer_independently(self):
        ext = self.root / 'demo'
        ext.mkdir()
        (ext / 'host.cpp').write_text('#include "Macro.h"\nHEFRA_REGISTER_EXT_FUNCS(r) {}\n')
        # The header lives outside the extension, just like the public ABI.
        (self.root / 'Macro.h').write_text(
            '#define HEFRA_REGISTER_EXT_FUNCS(r) extern "C" const char* HOST_ENTRY() noexcept '
            '{ return nullptr; } static void collect()\n')
        entry = dict(id='fixture/demo', root_dir=ext, sources=('host.cpp',),
                     has_passes=False, has_host_funcs=True)
        self.assertEqual(check_extension_sources(entry), [])
        self.assertTrue(check_extension_sources({**entry, 'has_passes': True}))
        args = dict(compiler='c++', extension_id=entry['id'], project_root=self.root,
                    source_root=ext, sources=['host.cpp'], include_dirs=[str(self.root)],
                    system_include_dirs=[], defines=['HOST_ENTRY=register_demo'],
                    register_symbols=('register_demo',))
        self.assertEqual(audit_preprocessed_sources(**args), [])
        self.assertTrue(audit_preprocessed_sources(**{**args, 'defines': ['HOST_ENTRY=wrong']}))
        obj = self.root / 'host.o'
        subprocess.run(['c++', '-fno-exceptions', '-DHOST_ENTRY=register_demo', '-I', str(self.root),
                        '-c', str(ext / 'host.cpp'), '-o', str(obj)], check=True)
        audit = dict(extension_id=entry['id'], register_ext_funcs_symbol='register_demo',
                     cpp_namespace='hefra_ext::fixture::demo')
        self.assertEqual(audit_object_files([obj], **audit), [])
        self.assertTrue(audit_object_files([obj, obj], **audit))
        self.assertTrue(audit_object_files([obj], register_symbol='undeclared', **audit))

    @unittest.skipUnless(shutil.which('c++'), 'requires a C++ compiler')
    def test_no_exception_client_links_and_calls_runtime_registry(self):
        repo = Path(__file__).resolve().parents[1]
        (self.root / 'HostFnPrefixes.inc').write_text('"test_demo_",\n')
        harness = self.root / 'probe.cpp'
        harness.write_text('''#include "hefra/HostFnRegistry.h"
#include <cassert>
static void call(const HefraHostCallContext*, const HefraHostCallArgs*, void* p, HefraStatus*) {
  ++*static_cast<int*>(p);
}
static void other(const HefraHostCallContext*, const HefraHostCallArgs*, void*, HefraStatus*) {}
int main() {
  int calls = 0;
  HefraRefTypeId ref = 8;
  HefraHostFnSignature sig{0, 1, &ref, 0, 0, nullptr};
  assert(hefra_register_host_fn("wrong", call, &sig, &calls));
  assert(hefra_register_host_fn("test_demo_", call, &sig, &calls));
  assert(hefra_register_host_fn("hal.spoof", call, &sig, &calls));
  assert(!hefra_register_host_fn("test_demo_fn", call, &sig, &calls));
  assert(!hefra_register_host_fn("test_demo_fn", call, &sig, nullptr));
  assert(hefra_register_host_fn("test_demo_fn", other, &sig, &calls));
  ref = 1; // The registry owns a deep copy of the original signature.
  assert(hefra_register_host_fn("test_demo_fn", call, &sig, &calls));
  HefraHostFn fn{}; void* data{};
  assert(hefra_lookup_host_fn("test_demo_fn", &sig, &fn, &data));
  ref = 8;
  assert(!hefra_lookup_host_fn("test_demo_fn", &sig, &fn, &data));
  fn(nullptr, nullptr, data, nullptr);
  assert(calls == 1);
}
''')
        flags = ['c++', '-std=c++17', '-I', str(repo / 'include')]
        subprocess.run([*flags, '-fPIC', '-shared', '-pthread', '-DHEFRA_ENFORCE_SELECTED_HOST_PREFIXES=1',
                        '-I', str(self.root), '-I', str(repo / 'runtime/include'),
                        str(repo / 'runtime/src/vm.cpp'), '-o', str(self.root / 'libhefra_runtime.so')],
                       check=True)
        exe = self.root / 'probe'
        subprocess.run([*flags, '-fno-exceptions', str(harness), '-L', str(self.root),
                        '-lhefra_runtime', '-Wl,-rpath,$ORIGIN',
                        '-o', str(exe)], check=True)
        subprocess.run([str(exe)], check=True)

    def test_strip_comments_and_strings_preserves_lines(self):
        source = (
            '// llvm::cl::opt<int> ignored("x");\n'
            '/* mlir::PassRegistration<Foo> reg;\n'
            '   llvm::cl::opt<bool> also_ignored("y"); */\n'
            'const char *s = "llvm::cl::opt<int>";\n'
            'const char *r = R"raw(\nllvm::cl::opt<int>\n)raw";\n'
            "int ok = 1;\n"
        )
        stripped = strip_cpp_comments_and_strings(source)
        self.assertEqual(len(stripped.splitlines()), len(source.splitlines()))
        self.assertNotIn("cl::opt", stripped)
        self.assertNotIn("PassRegistration", stripped)
        self.assertIn("int ok = 1;", stripped)

    def test_source_hygiene_catches_continuations_reserved_namespaces_and_angle_symlink_includes(self):
        other = self.root / "benchmarks" / "other_bench"
        other.mkdir(parents=True)
        (other / "Shared.h").write_text("#pragma once\n", encoding="utf-8")

        ext_dir = self.root / "benchmarks" / "bad_ext"
        ext_dir.mkdir(parents=True)
        (ext_dir / "linked").symlink_to(other)
        (ext_dir / "Pass.cpp").write_text(
            '#include "../other_bench/\\\nShared.h"\n'
            '#include <linked/Shared.h>\n'
            '#include "/etc/hosts"\n'
            '#include "benchmarks/other/Priv.h"\n'
            '#include_next "vector"\n'
            "using namespace mlir;\n"
            "using namespace mlir::arith;\n"
            "namespace mlir { inline int sneak() { return 1; } }\n"
            "name\\\nspace llvm { inline int sneak2() { return 2; } }\n"
            "namespace hefra { inline int sneak3() { return 3; } }\n"
            "static llvm\n  :: cl :: opt<int> tile(\"tile\");\n"
            "using namespace llvm :: cl;\n"
            "static mlir :: PassRegistration <Foo> reg;\n"
            "NB_MODULE(_rogue, m) {}\n",
            encoding="utf-8",
        )
        entry = {
            "id": "benchmarks/bad_ext",
            "root_dir": str(ext_dir),
            "sources": ("Pass.cpp",),
            "headers": (),
        }
        errors = check_extension_sources(entry)
        joined = "\n".join(errors)
        self.assertIn("cross-directory symlinks are forbidden", joined)
        self.assertIn("cross-directory or absolute include '../other_bench/Shared.h'", joined)
        self.assertIn("include 'linked/Shared.h' resolves outside", joined)
        self.assertIn("cross-directory or absolute include '/etc/hosts'", joined)
        self.assertIn("references another extension layer", joined)
        self.assertIn("#include_next", joined)
        self.assertIn("reopening reserved namespace 'mlir'", joined)
        self.assertIn("reopening reserved namespace 'llvm'", joined)
        self.assertIn("reopening reserved namespace 'hefra'", joined)
        self.assertIn("global llvm::cl option", joined)
        self.assertIn("importing llvm::cl namespace", joined)
        self.assertIn("static mlir::PassRegistration", joined)
        self.assertIn("hand-written NB_MODULE", joined)
        self.assertIn("HEFRA_REGISTER_PASSES", joined)
        # Legal 'using namespace mlir;' and 'using namespace mlir::arith;' must NOT trigger errors.
        self.assertEqual(joined.count("reopening reserved namespace 'mlir'"), 1)

    def test_nm_symbol_audit_checks_both_strong_and_weak_global_symbols(self):
        nm_output = [
            "0000000000000010 T hefra_ext_register_bench__foo",
            "0000000000000020 T hefra_ext::bench::foo::CostModel::evaluate(int)",
            "0000000000000030 R vtable for hefra_ext::bench::foo::CostModel",
            "0000000000000000 W hefra_ext::bench::foo::inlineHelper(int)",
            "0000000000000000 W (anonymous namespace)::LocalPass::runOnOperation()",
            "0000000000000000 W mlir::Pass::~Pass()",
            "0000000000000000 W std::unique_ptr<mlir::Pass, std::default_delete<mlir::Pass> > std::make_unique<int>(int&&)",
            "0000000000000000 W hefra::ext::detail::PassRegistrar::commit()",
            "0000000000000000 V vtable for mlir::OperationPass<mlir::ModuleOp>",
            "0000000000000000 V vtable for hefra::ext::detail::InvariantViolationPass",
            "0000000000000000 u guard variable for mlir::detail::TypeIDResolver<int, void>::id",
            # Disallowed strong and weak symbols:
            "0000000000000040 T leakedGlobalHelper(int)",
            "0000000000000050 B hefra::wrongNamespaceGlobal",
            "0000000000000000 W leakedInlineHelper(int)",
            "0000000000000000 W int leakedTemplate<int>(int)",
            "0000000000000000 W hefra::sneakyWeakInCoreNamespace()",
            "0000000000000000 V vtable for LeakedGlobalStruct",
        ]
        errors = check_nm_lines(
            nm_output,
            extension_id="benchmarks/foo",
            register_symbol="hefra_ext_register_bench__foo",
            cpp_namespace="hefra_ext::bench::foo",
        )
        self.assertEqual(len(errors), 6, "\n".join(errors))
        joined = "\n".join(errors)
        for bad in (
            "leakedGlobalHelper(int)",
            "hefra::wrongNamespaceGlobal",
            "leakedInlineHelper(int)",
            "leakedTemplate<int>",
            "hefra::sneakyWeakInCoreNamespace()",
            "vtable for LeakedGlobalStruct",
        ):
            self.assertIn(bad, joined)

    def test_audit_object_files_fails_closed_when_nm_is_missing(self):
        fake_obj = self.root / "fake.o"
        fake_obj.write_bytes(b"")
        with mock.patch("hefra._build.check_extension.shutil.which", return_value=None):
            errors = audit_object_files(
                [fake_obj],
                extension_id="benchmarks/foo",
                register_symbol="hefra_ext_register_bench__foo",
                cpp_namespace="hefra_ext::bench::foo",
            )
        self.assertEqual(len(errors), 1)
        self.assertIn("nm", errors[0])


class ExtensionGenerationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.output = self.root / "generated"

    def write(self, rel: str, content: str) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def test_generate_extensions_preserves_mtime_and_prunes_removed_extensions(self):
        self.write("examples/demo_a/Pass.cpp", _VALID_CPP)
        self.write("benchmarks/bench_b/Pass.cpp", _VALID_CPP)

        catalog = extensions.discover_extensions(self.root)
        both = extensions.select_extensions(catalog, selection="all")
        changed = generate.generate_extensions(self.output, both)
        self.assertTrue((self.output / "extensions.cmake").is_file())
        self.assertTrue((self.output / "ext/example__demo_a/Bindings.cpp").is_file())
        self.assertTrue((self.output / "ext/bench__bench_b/Bindings.cpp").is_file())
        self.assertTrue((self.output / "ext_python/example/demo_a/__init__.py").is_file())
        self.assertTrue((self.output / "ext_python/bench/bench_b/__init__.py").is_file())
        self.assertTrue(changed)

        for path in changed:
            os.utime(path, ns=(1_600_000_000_000_000_000,) * 2)
        self.assertEqual(generate.generate_extensions(self.output, both), [])

        only_a = extensions.select_extensions(catalog, selection="examples/demo_a")
        generate.generate_extensions(self.output, only_a)
        self.assertTrue((self.output / "ext/example__demo_a/Bindings.cpp").is_file())
        self.assertFalse((self.output / "ext/bench__bench_b").exists())
        self.assertFalse((self.output / "ext_python/bench/bench_b").exists())

    def test_generate_cli_ignores_unselected_broken_benchmark_under_none_or_other_target(self):
        self.write("benchmarks/broken/hefra_ext.py", "raise RuntimeError('broken unselected')\n")
        self.write("examples/cse_demo/MarkModule.cpp", _VALID_CPP)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(
                generate.main([
                    "--output-dir", str(self.output),
                    "--project-root", str(self.root),
                    "--extensions", "none",
                ]),
                0,
            )
            self.assertEqual(
                generate.main([
                    "--output-dir", str(self.output),
                    "--project-root", str(self.root),
                    "--extensions", "examples/cse_demo",
                ]),
                0,
            )

    def test_generate_cli_rejects_excluding_extension_required_dialect(self):
        self.write(
            "benchmarks/needs_scf/hefra_ext.py",
            "from hefra.component_spec import DialectSpec\n"
            "from hefra.extension_spec import ExtensionSpec\n"
            "EXTENSION = ExtensionSpec(\n"
            "    dialects=(DialectSpec('scf', 'MLIRSCFDialect', 'mlir/Dialect/SCF/IR/SCF.h', 'mlir::scf::SCFDialect'),),\n"
            ")\n",
        )
        self.write("benchmarks/needs_scf/Pass.cpp", _VALID_CPP)
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            generate.main([
                "--output-dir", str(self.output),
                "--project-root", str(self.root),
                "--dialects", "none",
                "--extensions", "benchmarks/needs_scf",
            ])
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("requires dialects (scf)", stderr.getvalue())
        self.assertFalse(self.output.exists())

    def test_generate_cli_with_project_root_fails_closed_on_source_hygiene_violation(self):
        self.write("benchmarks/bad_cl/Pass.cpp", 'static llvm :: cl :: opt<int> bad("bad");\n' + _VALID_CPP)
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            generate.main([
                "--output-dir", str(self.output),
                "--project-root", str(self.root),
                "--extensions", "all",
            ])
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("llvm::cl", stderr.getvalue())
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
