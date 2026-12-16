"""Unit tests for the single layer registry, dynamic subpackage imports, and watch generation."""

from contextlib import redirect_stdout
from importlib import import_module
from importlib.util import find_spec
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import hefra
from hefra import layers
from hefra._build import build, extensions, generate
from hefra._build.check_extension import check_extension_sources
from hefra._native import loader
from hefra.layers import LayerSpec, validate_layers

_VALID_CPP = """#include "hefra/Extension.h"
namespace { struct DummyPass {}; }
HEFRA_REGISTER_PASSES(registry) { registry.add<DummyPass>(); }
"""


class LayerSpecValidationTest(unittest.TestCase):
    def test_valid_custom_layer_including_same_directory_and_package(self):
        layer = LayerSpec(
            directory="kernels",
            package="kernels",
            default_enabled=False,
            packaged=True,
            auto_expose_py=True,
            pass_prefix_template="kern-{hyphen}-",
            ext_func_prefix_template="kern_{name}_",
        )
        self.assertEqual(layer.default_ext_func_prefix("ntt_opt"), "kern_ntt_opt_")
        self.assertEqual(layer.default_pass_prefix("ntt_opt"), "kern-ntt-opt-")
        self.assertEqual(validate_layers((*layers.LAYERS, layer))[-1], layer)

    def test_rejects_invalid_layer_specs_and_collisions(self):
        invalid_kwargs = [
            {"directory": "", "package": "exp"},
            {"directory": "../escape", "package": "exp"},
            {"directory": "bad/slash", "package": "exp"},
            {"directory": "experiments", "package": "bad-hyphen"},
            {"directory": "experiments", "package": "class"},
            {"directory": "experiments", "package": "for"},
            {"directory": "experiments", "package": "mlir"},
            {"directory": "experiments", "package": "build"},
            {"directory": "experiments", "package": "layers"},
            {"directory": "experiments", "package": "LayerSpec"},
            {"directory": "experiments", "package": "mlir_version"},
            {"directory": "experiments", "package": "UnsupportedExtensionError"},
            {"directory": "experiments", "package": "exp", "default_enabled": 1},
            {"directory": "experiments", "package": "exp", "packaged": "yes"},
            {"directory": "experiments", "package": "exp", "auto_expose_py": 0},
            {"directory": "experiments", "package": "exp", "ext_func_prefix_template": ""},
            {"directory": "experiments", "package": "exp", "ext_func_prefix_template": "{unknown}"},
            {"directory": "experiments", "package": "exp", "ext_func_prefix_template": "bad-{name}"},
            {"directory": "experiments", "package": "exp", "pass_prefix_template": ""},
            {"directory": "experiments", "package": "exp", "pass_prefix_template": "{unknown}-"},
            {"directory": "experiments", "package": "exp", "pass_prefix_template": "1bad-{hyphen}-"},
        ]
        for kwargs in invalid_kwargs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LayerSpec(**kwargs)

        with self.assertRaisesRegex(ValueError, "At least one LayerSpec"):
            validate_layers(())
        with self.assertRaisesRegex(ValueError, "Duplicate layer directory"):
            validate_layers((LayerSpec("foo", "pkg_a"), LayerSpec("foo", "pkg_b")))
        with self.assertRaisesRegex(ValueError, "Duplicate layer package"):
            validate_layers((LayerSpec("dir_a", "same"), LayerSpec("dir_b", "same")))
        with self.assertRaisesRegex(ValueError, "collides with package name"):
            validate_layers((LayerSpec("dir_a", "dir_b"), LayerSpec("dir_b", "pkg_b")))


class CustomLayerEndToEndTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.output = self.root / "generated"
        self.custom_layer = LayerSpec(
            directory="experiments",
            package="exp",
            default_enabled=False,
            packaged=False,
            auto_expose_py=True,
            pass_prefix_template="exp-{hyphen}-",
        )
        self.packaged_custom = LayerSpec(
            directory="kernels",
            package="kern",
            default_enabled=False,
            packaged=True,
            auto_expose_py=False,
            pass_prefix_template="kern-{hyphen}-",
        )

    def write(self, rel: str, content: str) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def test_optional_author_api_never_joins_a_default_or_packaged_build(self):
        self.write("extensions/core_opt/Opt.cpp", _VALID_CPP)
        self.write("benchmarks/independent/Pass.cpp", _VALID_CPP)
        choices = (None, "packaged", "benchmarks/independent")

        def selections():
            return [extensions.resolve_and_load_extensions(self.root, selection=s) for s in choices]

        without = selections()
        self.write("apis/demo/hefra_ext.py", "from hefra.extension_spec import ExtensionSpec\n"
                   "EXTENSION = ExtensionSpec(sources=(), python_sources=('ops.py',))\n")
        self.write("apis/demo/ops.py", "raise RuntimeError('must not run during discovery')\n")
        self.write("apis/demo/bridge/runtime.cpp", "#error independently compiled by the author\n")
        self.assertEqual(selections(), without)
        selected = extensions.resolve_and_load_extensions(self.root, selection="api/demo")
        self.assertEqual(list(selected), ["apis/demo"])
        entry = selected["apis/demo"]
        self.assertEqual(entry["python_module"], "hefra.api.demo")
        self.assertEqual(entry["python_sources"], ("ops.py",))
        self.assertFalse(entry["sources"])
        self.assertFalse(entry["has_host_funcs"])

    def test_adding_layer_enables_discovery_selection_hygiene_and_cmake_generation(self):
        extended = (*layers.LAYERS, self.custom_layer, self.packaged_custom)
        self.write("extensions/core_opt/Opt.cpp", _VALID_CPP)
        self.write("benchmarks/bench_a/Pass.cpp", _VALID_CPP)
        self.write("experiments/fhe_try/Pass.cpp", _VALID_CPP)
        self.write("experiments/fhe_try/helper.py", "X = 1\n")
        exp_run = self.write("experiments/fhe_try/run.py", "print('ok')\n")
        self.write("experiments/py_exp/tool.py", "VALUE = 42\n")
        self.write("kernels/ntt_opt/Ntt.cpp", _VALID_CPP)

        with mock.patch.object(layers, "LAYERS", extended):
            self.assertEqual(extensions.extension_for_script(exp_run, self.root), "experiments/fhe_try")
            loaded = extensions.resolve_and_load_extensions(self.root, selection="exp/fhe_try")
            self.assertEqual(list(loaded), ["experiments/fhe_try"])
            entry = loaded["experiments/fhe_try"]
            self.assertEqual(entry["python_module"], "hefra.exp.fhe_try")
            self.assertEqual(entry["cpp_namespace"], "hefra_ext::exp::fhe_try")
            self.assertEqual(entry["pass_prefix"], "exp-fhe-try-")
            self.assertEqual(entry["python_sources"], ("helper.py", "run.py"))

            # 'packaged' selects only packaged=True layers (extensions/ and kernels/).
            packaged = extensions.resolve_and_load_extensions(self.root, selection="packaged")
            self.assertEqual(list(packaged), ["extensions/core_opt", "kernels/ntt_opt"])

            # Pure-Python discovery works in custom auto_expose_py=True layers.
            py_exp = extensions.resolve_and_load_extensions(self.root, selection="experiments/py_exp")
            self.assertEqual(py_exp["experiments/py_exp"]["python_sources"], ("tool.py",))

            # Hygiene gate automatically blocks cross-layer includes against custom layers.
            bad_cpp = self.write(
                "benchmarks/bad_inc/Pass.cpp",
                '#include "experiments/fhe_try/Priv.h"\n' + _VALID_CPP,
            )
            errors = check_extension_sources({
                "id": "benchmarks/bad_inc",
                "root_dir": str(bad_cpp.parent),
                "sources": ("Pass.cpp",),
                "headers": (),
            })
            self.assertTrue(
                any("references another extension layer" in err for err in errors),
                errors,
            )

            # Codegen renders custom layer packages and scoped watch globs.
            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    generate.main([
                        "--output-dir", str(self.output),
                        "--project-root", str(self.root),
                        "--extensions", "exp/fhe_try",
                    ]),
                    0,
                )
            ext_cmake = (self.output / "extensions.cmake").read_text(encoding="utf-8")
            self.assertIn('"exp"', ext_cmake)
            self.assertIn('"kern"', ext_cmake)
            self.assertIn("extension-packages.txt", ext_cmake)
            self.assertIn("python-core/layers.py", ext_cmake)
            watch_cmake = (self.output / "extensions-watch.cmake").read_text(encoding="utf-8")
            self.assertIn(entry["root_dir"], watch_cmake)
            self.assertNotIn("benchmarks", watch_cmake)

            # Bare selector watches candidate paths across every layer for ambiguity detection.
            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    generate.main([
                        "--output-dir", str(self.output),
                        "--project-root", str(self.root),
                        "--extensions", "fhe_try",
                    ]),
                    0,
                )
            watch_bare = (self.output / "extensions-watch.cmake").read_text(encoding="utf-8")
            self.assertIn("${PROJECT_SOURCE_DIR}/extensions/fhe_try", watch_bare)
            self.assertIn("${PROJECT_SOURCE_DIR}/benchmarks/fhe_try", watch_bare)
            self.assertIn("${PROJECT_SOURCE_DIR}/examples/fhe_try", watch_bare)
            self.assertIn("${PROJECT_SOURCE_DIR}/experiments/fhe_try", watch_bare)
            self.assertIn("${PROJECT_SOURCE_DIR}/kernels/fhe_try", watch_bare)

            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    generate.main([
                        "--output-dir", str(self.output),
                        "--project-root", str(self.root),
                        "--extensions", "packaged",
                    ]),
                    0,
                )
            watch_packaged = (self.output / "extensions-watch.cmake").read_text(encoding="utf-8")
            self.assertIn("${PROJECT_SOURCE_DIR}/extensions", watch_packaged)
            self.assertIn("${PROJECT_SOURCE_DIR}/kernels", watch_packaged)
            self.assertNotIn("benchmarks", watch_packaged)
            self.assertNotIn("experiments", watch_packaged)

            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    generate.main([
                        "--output-dir", str(self.output),
                        "--project-root", str(self.root),
                        "--extensions", "none",
                    ]),
                    0,
                )
            watch_none = (self.output / "extensions-watch.cmake").read_text(encoding="utf-8")
            self.assertNotIn("CONFIGURE_DEPENDS", watch_none)

    def test_dynamic_layer_subpackage_finder_is_lazy_and_loads_custom_layer(self):
        staged = self.root / "staged" / "exp"
        (staged / "fhe_try").mkdir(parents=True)
        (staged / "fhe_try" / "__init__.py").write_text("MARKER = 'loaded-exp'\n", encoding="utf-8")

        extended = (*layers.LAYERS, self.custom_layer)
        with (
            mock.patch.object(layers, "LAYERS", extended),
            mock.patch.dict(sys.modules),
            mock.patch.object(loader, "extension_package_dir", return_value=staged) as pkg_dir_fn,
        ):
            for name in ("hefra.exp", "hefra.exp.fhe_try"):
                sys.modules.pop(name, None)

            # find_spec on the layer package itself does NOT trigger native build/load.
            spec = find_spec("hefra.exp")
            self.assertIsNotNone(spec)
            self.assertIsNotNone(spec.submodule_search_locations)
            pkg_dir_fn.assert_not_called()

            # Unknown subpackage fails without triggering native build/load.
            with self.assertRaises(ModuleNotFoundError):
                import_module("hefra.not_a_registered_layer")
            pkg_dir_fn.assert_not_called()

            # Importing a submodule under the dynamic layer resolves via extension_package_dir.
            submod = import_module("hefra.exp.fhe_try")
            self.assertEqual(submod.MARKER, "loaded-exp")
            pkg_dir_fn.assert_called_once_with("exp")
            self.assertIs(hefra.LayerSpec, LayerSpec)

    def test_layer_named_sys_does_not_shadow_package_globals(self):
        staged_sys = self.root / "staged" / "sys"
        (staged_sys / "mod_a").mkdir(parents=True)
        (staged_sys / "mod_a" / "__init__.py").write_text("X = 1\n", encoding="utf-8")
        staged_exp = self.root / "staged" / "exp"
        (staged_exp / "mod_b").mkdir(parents=True)
        (staged_exp / "mod_b" / "__init__.py").write_text("Y = 2\n", encoding="utf-8")

        sys_layer = LayerSpec("sys_layer", "sys")
        str_layer = LayerSpec("str_layer", "str")
        staged_str = self.root / "staged" / "str"
        (staged_str / "mod_c").mkdir(parents=True)
        (staged_str / "mod_c" / "__init__.py").write_text("Z = 3\n", encoding="utf-8")

        extended = (*layers.LAYERS, sys_layer, str_layer, self.custom_layer)
        pkg_dirs = {"sys": staged_sys, "str": staged_str, "exp": staged_exp}
        with (
            mock.patch.object(layers, "LAYERS", extended),
            mock.patch.dict(sys.modules),
            mock.patch.object(loader, "extension_package_dir", side_effect=lambda p: pkg_dirs[p]),
        ):
            for name in (
                "hefra.sys", "hefra.sys.mod_a",
                "hefra.str", "hefra.str.mod_c",
                "hefra.exp", "hefra.exp.mod_b",
            ):
                sys.modules.pop(name, None)
            self.assertEqual(import_module("hefra.sys.mod_a").X, 1)
            self.assertEqual(import_module("hefra.str.mod_c").Z, 3)
            # Subsequent layer lookup must keep working after hefra.sys and hefra.str are bound.
            self.assertEqual(import_module("hefra.exp.mod_b").Y, 2)

    def test_rejects_symlinked_layer_root_and_in_extension_symlinks_in_packaged_layers(self):
        external = self.root / "external_dir"
        (external / "sneaky").mkdir(parents=True)
        (external / "sneaky" / "Pass.cpp").write_text(_VALID_CPP, encoding="utf-8")
        (external / "sneaky" / "run.py").write_text("", encoding="utf-8")
        (self.root / "extensions").symlink_to(external)

        with self.assertRaisesRegex(ValueError, "layer directory 'extensions' must not be a symlink"):
            extensions.list_extension_candidates(self.root, layers=("extensions",))
        with self.assertRaisesRegex(ValueError, "layer directory 'extensions' must not be a symlink"):
            extensions.load_extension("extensions/sneaky", self.root)
        with self.assertRaisesRegex(ValueError, "layer directory 'extensions' must not be a symlink"):
            extensions.extension_for_script(self.root / "extensions" / "sneaky" / "run.py", self.root)

        # CLI launcher must reject a script reached through a symlinked non-default layer root.
        from contextlib import redirect_stderr
        from hefra import __main__ as launcher

        (self.root / "benchmarks").symlink_to(external)
        stderr = io.StringIO()
        with (
            mock.patch.object(launcher, "is_packaged_install", return_value=False),
            mock.patch.object(build, "ROOT", self.root),
            mock.patch.object(build, "build_native") as build_fn,
            mock.patch.object(launcher.runpy, "run_path") as run_fn,
            redirect_stderr(stderr),
        ):
            rc = launcher.main([str(self.root / "benchmarks" / "sneaky" / "run.py")])
        self.assertEqual(rc, 1)
        self.assertIn("layer directory 'benchmarks' must not be a symlink", stderr.getvalue())
        build_fn.assert_not_called()
        run_fn.assert_not_called()
        (self.root / "benchmarks").unlink()

        # Replace with a real directory and verify in-extension symlink is rejected for packaged=True.
        (self.root / "extensions").unlink()
        pkg_ext = self.root / "extensions" / "linked_py"
        pkg_ext.mkdir(parents=True)
        (pkg_ext / "real.py").write_text("V = 1\n", encoding="utf-8")
        (pkg_ext / "alias.py").symlink_to("real.py")
        with self.assertRaisesRegex(ValueError, "symlinks are forbidden in packaged extension layers"):
            extensions.load_extension("extensions/linked_py", self.root)

    def test_cmake_layer_rename_cleans_up_removed_package_directory(self):
        import shutil
        import subprocess

        cmake = shutil.which("cmake")
        if not cmake:
            self.skipTest("cmake not available")

        build_dir = self.root / "build_tree"
        gen_dir = build_dir / "generated"
        stale_dir = build_dir / "mlir-python" / "hefra" / "exp" / "old_mod"
        stale_dir.mkdir(parents=True)
        (stale_dir / "__init__.py").write_text("OLD = 1\n", encoding="utf-8")

        def run_cleanup_snippet(active_layers):
            with mock.patch.object(layers, "LAYERS", active_layers):
                rendered = generate.render_extensions({})["extensions.cmake"]
            # Execute the top cleanup/directory-creation section directly via cmake -P.
            marker = "separate_arguments(_hefra_ext_llvm_defs"
            snippet = rendered.split(marker, 1)[0]
            script = self.root / "run_cleanup.cmake"
            script.write_text(
                f'set(PROJECT_BINARY_DIR "{build_dir.as_posix()}")\n' + snippet,
                encoding="utf-8",
            )
            res = subprocess.run([cmake, "-P", str(script)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)

        run_cleanup_snippet((*layers.LAYERS, self.custom_layer))
        self.assertTrue((build_dir / "mlir-python" / "hefra" / "exp").is_dir())
        # Re-create a staged file under exp/, then rename/remove the custom layer.
        (stale_dir / "__init__.py").parent.mkdir(parents=True, exist_ok=True)
        (stale_dir / "__init__.py").write_text("OLD = 1\n", encoding="utf-8")

        renamed = LayerSpec("experiments", "research", default_enabled=False, packaged=False)
        run_cleanup_snippet((*layers.LAYERS, renamed))
        self.assertFalse((build_dir / "mlir-python" / "hefra" / "exp").exists())
        self.assertTrue((build_dir / "mlir-python" / "hefra" / "research").is_dir())

    def test_cmake_bare_selector_triggers_reconfigure_on_ambiguous_sibling(self):
        import shutil
        import subprocess

        cmake = shutil.which("cmake")
        ninja = shutil.which("ninja")
        if not cmake or not ninja:
            self.skipTest("cmake and ninja required")

        proj = self.root / "cmake_bare_proj"
        build_dir = proj / "build"
        (proj / "examples" / "foo").mkdir(parents=True)
        (proj / "examples" / "foo" / "Pass.cpp").write_text(_VALID_CPP, encoding="utf-8")
        (proj / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.25)\n"
            "project(bare_watch_test NONE)\n"
            f'set(PY "{sys.executable}")\n'
            'set(GEN_DIR "${CMAKE_BINARY_DIR}/generated")\n'
            'execute_process(\n'
            '  COMMAND "${PY}" -B -m hefra._build.generate --output-dir "${GEN_DIR}" '
            '--project-root "${CMAKE_SOURCE_DIR}" --extensions foo\n'
            '  COMMAND_ERROR_IS_FATAL ANY)\n'
            'include("${GEN_DIR}/extensions-watch.cmake")\n'
            'add_custom_target(check_ok ALL COMMAND "${CMAKE_COMMAND}" -E true)\n',
            encoding="utf-8",
        )
        cfg = subprocess.run(
            [cmake, "-G", "Ninja", "-S", str(proj), "-B", str(build_dir)],
            capture_output=True, text=True,
        )
        self.assertEqual(cfg.returncode, 0, cfg.stderr)
        first_build = subprocess.run([ninja, "-C", str(build_dir)], capture_output=True, text=True)
        self.assertEqual(first_build.returncode, 0, first_build.stderr)

        # Adding a sibling named 'foo' in another layer must trigger reconfigure and fail as ambiguous.
        (proj / "benchmarks" / "foo").mkdir(parents=True)
        (proj / "benchmarks" / "foo" / "Pass.cpp").write_text(_VALID_CPP, encoding="utf-8")
        second_build = subprocess.run([ninja, "-C", str(build_dir)], capture_output=True, text=True)
        self.assertNotEqual(second_build.returncode, 0)
        combined = second_build.stdout + second_build.stderr
        self.assertIn("Ambiguous extension name 'foo'", combined)


if __name__ == "__main__":
    unittest.main()
