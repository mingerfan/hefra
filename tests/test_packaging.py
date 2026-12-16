"""Unit tests for packaged-install runtime mode, bundle manifests, backend guard, and wheel auditing."""

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import sysconfig
import tempfile
from types import ModuleType
import unittest
from unittest import mock
import warnings
import zipfile

from hefra import __main__ as launcher
from hefra._build import build, components, extensions, generate
from hefra._native import loader, manifest as bundle_manifest
from hefra._native.errors import BuildError

_REPO_ROOT = Path(__file__).resolve().parents[1]

_BUILD_WHEEL_PATH = _REPO_ROOT / "scripts" / "build_wheel.py"
_SPEC = importlib.util.spec_from_file_location("hefra_build_wheel_script", _BUILD_WHEEL_PATH)
assert _SPEC and _SPEC.loader
build_wheel = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(build_wheel)

_BACKEND_PATH = _REPO_ROOT / "_build_backend.py"
_BACKEND_SPEC = importlib.util.spec_from_file_location("hefra_build_backend", _BACKEND_PATH)
assert _BACKEND_SPEC and _BACKEND_SPEC.loader
build_backend = importlib.util.module_from_spec(_BACKEND_SPEC)
_BACKEND_SPEC.loader.exec_module(build_backend)

_FAKE_LICENSES = {
    "LLVM-LICENSE.TXT": b"Apache-2.0 WITH LLVM-exception\n",
    "MLIR-LICENSE.TXT": b"Apache-2.0 WITH LLVM-exception\n",
    "LLVM-REGEX-COPYRIGHT.txt": b"Regex copyright notice\n",
    "LLVM-BLAKE3-LICENSE.txt": b"BLAKE3 license\n",
    "NANOBIND-LICENSE": b"BSD-3-Clause\n",
    "ROBIN-MAP-LICENSE.txt": b"MIT License (tsl::robin_map)\n",
    "GOOGLE-SANS-FLEX-OFL.txt": b"SIL Open Font License 1.1\n",
    "MATERIAL-SYMBOLS-LICENSE.txt": b"Apache-2.0 (Material Symbols)\n",
    "THIRD_PARTY_NOTICES.txt": b"Third-party notices\n",
}


def _current_python_meta() -> dict[str, str]:
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    soabi = sysconfig.get_config_var("SOABI") or ""
    abi_tag = f"{py_tag}t" if ("t-" in soabi or soabi.endswith("t")) else py_tag
    return {
        "version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "py_tag": py_tag,
        "abi_tag": abi_tag,
        "ext_suffix": sysconfig.get_config_var("EXT_SUFFIX") or ".so",
    }


def _write_fake_bundle(
    base_dir: Path,
    *,
    dialects: list[str] | None = None,
    passes: list[str] | None = None,
    ext_entries: dict[str, dict] | None = None,
    python_meta: dict[str, str] | None = None,
    create_reg_binary: bool = True,
    create_core_binary: bool = True,
    create_manifest: bool = True,
) -> Path:
    py_meta = python_meta or _current_python_meta()
    ext_suffix = py_meta["ext_suffix"]
    libs_dir = base_dir / "_mlir" / "_mlir_libs"
    libs_dir.mkdir(parents=True, exist_ok=True)
    (libs_dir / build_wheel._RUNTIME_NAME).write_bytes(b"fake-cpu-runtime")
    abi_headers = base_dir / "include" / "hefra"
    abi_headers.mkdir(parents=True, exist_ok=True)
    for header in ("DispatchABI.h", "ExtFunc.h"):
        (abi_headers / header).write_bytes(b"/* fake SDK header */")
    reg_file = libs_dir / f"_hefraRegistration{ext_suffix}"
    if create_reg_binary:
        reg_file.write_bytes(b"fake-native-module")
    if create_core_binary:
        (libs_dir / f"_mlir{ext_suffix}").write_bytes(b"fake-core-mlir")
    if create_manifest:
        manifest = {
            "schema": 1,
            "python": py_meta,
            "dialects": dialects if dialects is not None else ["arith", "func"],
            "passes": passes if passes is not None else ["cse"],
            "layers": [
                {"directory": "extensions", "package": "ext", "default_enabled": True, "packaged": True},
                {"directory": "benchmarks", "package": "bench", "default_enabled": False, "packaged": False},
                {"directory": "examples", "package": "example", "default_enabled": False, "packaged": False},
            ],
            "extensions": ext_entries if ext_entries is not None else {},
        }
        (base_dir / "_mlir" / bundle_manifest.BUNDLE_MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
        )
    return reg_file


class BuildBackendGuardTest(unittest.TestCase):
    def test_generic_wheel_build_is_always_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "scripts/build_wheel.py"):
            build_backend.build_wheel("/tmp")


class BundleManifestTest(unittest.TestCase):
    def test_bundle_manifest_contains_no_host_paths_and_round_trips(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        opt_dir = root / "extensions" / "shared_opt"
        opt_dir.mkdir(parents=True)
        (opt_dir / "Opt.cpp").write_text(
            '#include "hefra/Extension.h"\n'
            "namespace { struct P {}; }\n"
            "HEFRA_REGISTER_PASSES(r) { r.add<P>(); }\n",
            encoding="utf-8",
        )
        selected_exts = extensions.resolve_and_load_extensions(root, selection="packaged")
        selected_comps = components.select_components(components.read_manifest(), dialects="arith", passes="cse")

        rendered = generate.render_bundle_manifest(selected_comps, selected_exts, runtime_profiler=True)
        self.assertNotIn(str(root), rendered)

        bundle_dir = root / "staged_pkg"
        manifest_path = bundle_dir / "_mlir" / bundle_manifest.BUNDLE_MANIFEST_NAME
        manifest_path.parent.mkdir(parents=True)
        manifest_path.write_text(rendered, encoding="utf-8")

        self.assertTrue(bundle_manifest.read_bundle_manifest_raw(bundle_dir)["runtime_profiler"])
        loaded_comps, loaded_exts = bundle_manifest.read_bundle_manifest(bundle_dir)
        self.assertEqual(list(loaded_comps["dialects"]), ["arith"])
        self.assertEqual(list(loaded_comps["passes"]), ["cse"])
        self.assertIn("extensions/shared_opt", loaded_exts)
        self.assertTrue(loaded_exts["extensions/shared_opt"]["packaged"])
        self.assertTrue(loaded_exts["extensions/shared_opt"]["has_native"])

    def test_strict_manifest_validator_rejects_abi_and_metadata_mismatches(self):
        base = {
            "schema": 1,
            "python": _current_python_meta(),
            "dialects": ["arith"],
            "passes": ["cse"],
            "layers": [{"directory": "extensions", "package": "ext", "default_enabled": True, "packaged": True}],
            "extensions": {},
        }
        valid_ext = {
            "id": "extensions/ok",
            "layer": "extensions",
            "package": "ext",
            "name": "ok",
            "python_module": "hefra.ext.ok",
            "pass_prefix": "ok-",
            "has_native": False,
            "packaged": True,
            "derived_from": None,
        }
        self.assertFalse(bundle_manifest.validate_bundle_manifest_payload(base, "legacy")["runtime_profiler"])
        bad_payloads = [
            {**base, "runtime_profiler": "false"},
            {**base, "schema": 2},
            {**base, "python": {}},
            # Mismatched py_tag/abi_tag vs version/ext_suffix:
            {
                **base,
                "python": {
                    "version": "3.12",
                    "py_tag": "cp313",
                    "abi_tag": "cp313",
                    "ext_suffix": ".cpython-312-x86_64-linux-gnu.so",
                },
            },
            {
                **base,
                "python": {
                    "version": "3.12",
                    "py_tag": "cp312",
                    "abi_tag": "cp312",
                    "ext_suffix": ".cpython-313-x86_64-linux-gnu.so",
                },
            },
            {**base, "dialects": ["arith", "arith"]},
            {**base, "layers": []},
            {**base, "extensions": {"extensions/bad": "not-a-dict"}},
            # Extension packaged flag disagrees with its layer:
            {**base, "extensions": {"extensions/ok": {**valid_ext, "packaged": False}}},
            # Absolute derived_from path:
            {**base, "extensions": {"extensions/ok": {**valid_ext, "derived_from": "/abs/other/Pass.cpp"}}},
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload), self.assertRaises(BuildError):
                bundle_manifest.validate_bundle_manifest_payload(payload, "test-manifest")


class PackagedRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.pkg_dir = self.tmp / "site-packages" / "hefra"
        self.empty_root = self.tmp / "no-source-tree"
        self.empty_root.mkdir()
        self.reg_file = _write_fake_bundle(
            self.pkg_dir,
            dialects=["arith"],
            passes=["cse"],
            ext_entries={
                "extensions/shared_opt": {
                    "id": "extensions/shared_opt",
                    "layer": "extensions",
                    "package": "ext",
                    "name": "shared_opt",
                    "python_module": "hefra.ext.shared_opt",
                    "pass_prefix": "shared-opt-",
                    "has_native": True,
                    "packaged": True,
                    "derived_from": None,
                },
            },
        )
        (self.pkg_dir / "ext" / "shared_opt").mkdir(parents=True)
        (self.pkg_dir / "ext" / "shared_opt" / "__init__.py").write_text("VALUE = 7\n", encoding="utf-8")

        self.enterContext(mock.patch.object(loader, "PACKAGE_DIR", self.pkg_dir))
        self.enterContext(mock.patch.object(build, "ROOT", self.empty_root))
        self.enterContext(mock.patch.object(loader, "_prepared", None))
        self.enterContext(mock.patch.object(loader, "_native", None))
        self.enterContext(mock.patch.object(build.shutil, "which", return_value=None))
        self.command = self.enterContext(mock.patch.object(build, "command"))

    def test_packaged_runtime_loads_without_source_tree_or_build_tools(self):
        self.assertTrue(loader.is_packaged_install())
        self.assertEqual(list(loader.selected_components()["dialects"]), ["arith"])
        self.assertEqual(list(loader.selected_components()["passes"]), ["cse"])
        self.assertEqual(list(loader.selected_extensions()), ["extensions/shared_opt"])

        with self.assertRaisesRegex(BuildError, "prebuilt package"):
            build.build_native()
        self.command.assert_not_called()

        fake_reg = ModuleType("hefra._mlir._mlir_libs._hefraRegistration")
        fake_reg.__file__ = str(self.reg_file)
        fake_reg.register_passes = mock.Mock()

        fake_ns = ModuleType("hefra._mlir")
        fake_ns.__path__ = [str(self.pkg_dir / "_mlir")]

        with (
            mock.patch.dict(sys.modules),
            mock.patch.object(loader.importlib, "import_module", return_value=fake_reg) as imp,
        ):
            sys.modules["hefra._mlir"] = fake_ns
            sys.modules.pop("hefra._mlir._mlir_libs._hefraRegistration", None)
            sys.modules.pop("hefra._mlir._mlir_libs._mlir", None)
            loaded = loader.load_native()
            self.assertIs(loaded, fake_reg)
            imp.assert_called_once_with("hefra._mlir._mlir_libs._hefraRegistration")
            fake_reg.register_passes.assert_called_once_with()
            self.assertIs(loader.load_native(), fake_reg)
            fake_reg.register_passes.assert_called_once_with()

            self.assertEqual(loader.extension_package_dir("ext"), self.pkg_dir / "ext")
            self.assertIsNone(loader.extension_package_dir("bench"))
        self.command.assert_not_called()

    def test_extension_namespace_comes_from_manifest_without_loading_native(self):
        path = self.pkg_dir / "_mlir" / bundle_manifest.BUNDLE_MANIFEST_NAME
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["layers"].append({
            "directory": "local_tools", "package": "local_tools", "default_enabled": False, "packaged": True,
        })
        path.write_text(json.dumps(payload), encoding="utf-8")
        with mock.patch.object(loader, "load_native") as load_fn:
            spec = importlib.util.find_spec("hefra.local_tools")
            self.assertIsNotNone(spec)
            self.assertIsNotNone(spec.submodule_search_locations)
            load_fn.assert_not_called()
        self.command.assert_not_called()

    def test_broken_wheel_with_wrong_abi_or_missing_manifest_never_falls_back_to_editable(self):
        cp311_meta = {
            "version": "3.11",
            "py_tag": "cp311",
            "abi_tag": "cp311",
            "ext_suffix": ".cpython-311-x86_64-linux-gnu.so",
        }
        broken_abi = self.tmp / "broken-abi" / "hefra"
        _write_fake_bundle(broken_abi, python_meta=cp311_meta, create_reg_binary=True)
        with mock.patch.object(loader, "PACKAGE_DIR", broken_abi):
            self.assertTrue(loader.is_packaged_install())
            with self.assertRaisesRegex(BuildError, "Broken prebuilt Hefra installation"):
                loader.load_native()

        missing_manifest = self.tmp / "missing-manifest" / "hefra"
        _write_fake_bundle(missing_manifest, python_meta=cp311_meta, create_manifest=False)
        with mock.patch.object(loader, "PACKAGE_DIR", missing_manifest):
            self.assertTrue(loader.is_packaged_install())
            with self.assertRaisesRegex(BuildError, "manifest is missing"):
                loader.load_native()
        self.command.assert_not_called()

    def test_launcher_packaged_mode_usage_flags_and_runtime_errors(self):
        script = self.tmp / "user_script.py"
        script.write_text("x = 1\n", encoding="utf-8")

        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as exc:
            launcher.main([])
        self.assertEqual(exc.exception.code, 2)
        self.assertNotIn("--build-only", stderr.getvalue())

        for bad_argv in (
            ["--build-only"],
            ["--dialects", "arith", str(script)],
            ["--passes", "cse", str(script)],
            ["--extensions", "all", str(script)],
            ["--extra-ext", "examples/cse_demo", str(script)],
        ):
            with self.subTest(argv=bad_argv):
                stderr = io.StringIO()
                with (
                    mock.patch.object(launcher, "load_native") as load_fn,
                    mock.patch.object(launcher.runpy, "run_path") as run_fn,
                    redirect_stderr(stderr),
                ):
                    self.assertEqual(launcher.main(bad_argv), 1)
                self.assertIn("Prebuilt Hefra packages cannot rebuild", stderr.getvalue())
                load_fn.assert_not_called()
                run_fn.assert_not_called()

        stderr = io.StringIO()
        with (
            mock.patch.object(launcher, "load_native", side_effect=RuntimeError("pass conflict")),
            mock.patch.object(launcher.runpy, "run_path") as run_fn,
            redirect_stderr(stderr),
        ):
            self.assertEqual(launcher.main([str(script)]), 1)
        self.assertIn("pass conflict", stderr.getvalue())
        run_fn.assert_not_called()

        stdout = io.StringIO()
        with (
            mock.patch.object(launcher, "load_native") as load_fn,
            mock.patch.object(launcher.runpy, "run_path") as run_fn,
            redirect_stdout(stdout),
        ):
            self.assertEqual(launcher.main([str(script), "--arg1"]), 0)
        load_fn.assert_called_once_with()
        run_fn.assert_called_once_with(str(script), run_name="__main__")


class WheelAssemblyAndAuditTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.repo_root = _REPO_ROOT

    def test_assemble_validates_default_and_explicit_platform_tags_and_metadata_24_licenses(self):
        installed = self.tmp / "install_cp311" / "python" / "hefra"
        cp311_meta = {
            "version": "3.11",
            "py_tag": "cp311",
            "abi_tag": "cp311",
            "ext_suffix": ".cpython-311-x86_64-linux-gnu.so",
        }
        _write_fake_bundle(
            installed,
            python_meta=cp311_meta,
            ext_entries={
                "extensions/shared_opt": {
                    "id": "extensions/shared_opt",
                    "layer": "extensions",
                    "package": "ext",
                    "name": "shared_opt",
                    "python_module": "hefra.ext.shared_opt",
                    "pass_prefix": "shared-opt-",
                    "has_native": True,
                    "packaged": True,
                    "derived_from": None,
                },
            },
        )
        libs_dir = installed / "_mlir" / "_mlir_libs"
        (libs_dir / "_hefra_ext_ext__shared_opt.cpython-311-x86_64-linux-gnu.so").write_bytes(b"fake-ext")
        (libs_dir / "libHefraPythonCAPI.so.23.1").write_bytes(b"ELF-fake")
        (libs_dir / "libHefraPythonCAPI.so").symlink_to("libHefraPythonCAPI.so.23.1")
        (installed / "ext" / "shared_opt").mkdir(parents=True)
        (installed / "ext" / "shared_opt" / "__init__.py").write_text("OK = True\n", encoding="utf-8")

        dist_dir = self.tmp / "dist"
        # Explicit manylinux tag is rejected.
        with self.assertRaisesRegex(ValueError, "auditwheel repair"):
            build_wheel.assemble_wheel(
                repo_root=self.repo_root,
                installed_hefra_dir=installed,
                output_dir=dist_dir,
                platform_tag="manylinux_2_28_x86_64",
                license_files=_FAKE_LICENSES,
            )

        # Default platform tag overridden via _PYTHON_HOST_PLATFORM=manylinux_* is ALSO rejected.
        with (
            mock.patch.dict(os.environ, {"_PYTHON_HOST_PLATFORM": "manylinux_2_28_x86_64"}),
            self.assertRaisesRegex(ValueError, "auditwheel repair"),
        ):
            build_wheel.assemble_wheel(
                repo_root=self.repo_root,
                installed_hefra_dir=installed,
                output_dir=dist_dir,
                license_files=_FAKE_LICENSES,
            )

        wheel_path = build_wheel.assemble_wheel(
            repo_root=self.repo_root,
            installed_hefra_dir=installed,
            output_dir=dist_dir,
            platform_tag="linux_x86_64",
            license_files=_FAKE_LICENSES,
        )
        self.assertIn("-cp311-cp311-linux_x86_64.whl", wheel_path.name)
        with zipfile.ZipFile(wheel_path) as zf:
            names = set(zf.namelist())
            meta_name = next(n for n in names if n.endswith(".dist-info/METADATA"))
            meta_text = zf.read(meta_name).decode("utf-8")
        self.assertIn("License-File: LLVM-LICENSE.TXT", meta_text)
        self.assertNotIn("License-File: licenses/", meta_text)
        self.assertIn("hefra/_mlir/_mlir_libs/libHefraPythonCAPI.so.23.1", names)
        self.assertNotIn("hefra/_mlir/_mlir_libs/libHefraPythonCAPI.so", names)
        self.assertIn(f"hefra/_mlir/_mlir_libs/{build_wheel._RUNTIME_NAME}", names)
        self.assertIn("hefra/include/hefra/DispatchABI.h", names)
        self.assertIn("hefra/include/hefra/ExtFunc.h", names)
        self.assertIn("hefra/_native/loader.py", names)
        self.assertIn("hefra/_native/cuda_image.py", names)
        self.assertIn("hefra/_native/ffi.py", names)
        self.assertFalse(any(n.startswith(("hefra/_build/", "hefra/codegen/", "hefra/templates/")) for n in names))
        self.assertNotIn("hefra/build.py", names)
        for lic in build_wheel._REQUIRED_LICENSE_FILES:
            self.assertTrue(any(n.endswith(f".dist-info/licenses/{lic}") for n in names), lic)

        errors = build_wheel.verify_wheel(
            wheel_path,
            repo_root=self.repo_root,
            run_smoke_test=False,
            check_elf=False,
        )
        self.assertEqual(errors, [])

    def test_verify_wheel_catches_noncanonical_zip_elf_escapes_and_foreign_skip_build(self):
        installed = self.tmp / "install" / "python" / "hefra"
        _write_fake_bundle(installed)
        wheel_path = build_wheel.assemble_wheel(
            repo_root=self.repo_root,
            installed_hefra_dir=installed,
            output_dir=self.tmp / "dist",
            platform_tag="linux_x86_64",
            license_files=_FAKE_LICENSES,
        )

        # Non-canonical ZIP path is rejected before extraction.
        noncanon_whl = self.tmp / "noncanon.whl"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(wheel_path, "r") as zin, zipfile.ZipFile(noncanon_whl, "w") as zout:
                for info in zin.infolist():
                    zout.writestr(info, zin.read(info))
                zout.writestr("hefra/./mlir.py", b"shadowed\n")
            errors = build_wheel.verify_wheel(
                noncanon_whl,
                repo_root=self.repo_root,
                run_smoke_test=False,
                check_elf=False,
            )
        self.assertTrue(any("Non-canonical ZIP archive member path" in err for err in errors), errors)

        # ELF audit forces LC_ALL=C, catches pathname DT_NEEDED, $ORIGIN escape, and arch mismatch.
        fake_site = self.tmp / "elf_site"
        so = fake_site / "hefra" / "_mlir" / "_mlir_libs" / "libHefraPythonCAPI.so.23.1"
        so.parent.mkdir(parents=True)
        so.write_bytes(b"\x7fELF-fake")

        def fake_readelf(cmd, *, env, **kwargs):
            self.assertEqual(env["LC_ALL"], "C")
            if "-h" in cmd:
                return mock.Mock(returncode=0, stdout="  Machine:  Advanced Micro Devices X86-64\n", stderr="")
            return mock.Mock(
                returncode=0,
                stdout=(
                    " 0x0000000000000001 (NEEDED)             Shared library: [/opt/custom/libfoo.so]\n"
                    " 0x0000000000000001 (NEEDED)             Shared library: [libzstd.so.1]\n"
                    " 0x0000000000000001 (NEEDED)             Shared library: [libcudart.so.12]\n"
                    " 0x000000000000001d (RUNPATH)            Library runpath: [$ORIGIN/../../../../etc:/abs/dir:]\n"
                ),
                stderr="",
            )

        with (
            mock.patch.object(build_wheel.shutil, "which", return_value="/usr/bin/readelf"),
            mock.patch.object(build_wheel.subprocess, "run", side_effect=fake_readelf),
        ):
            elf_errors, _ = build_wheel._audit_linux_elf_binaries(
                fake_site,
                check_manylinux_deps=False,
                platform_tag="linux_aarch64",
            )
        joined = "\n".join(elf_errors)
        self.assertIn("does not match ELF binary architecture", joined)
        self.assertIn("escapes package root", joined)
        self.assertIn("Non-relocatable ELF RPATH/RUNPATH entry", joined)
        self.assertIn("contains empty path segment", joined)
        self.assertIn("Non-relocatable pathname DT_NEEDED", joined)
        self.assertIn("Missing direct DT_NEEDED", joined)
        self.assertIn("Missing $ORIGIN search path", joined)
        self.assertIn("mandatory GPU dependency", joined)

        # --skip-build rejects a build directory belonging to a different checkout.
        foreign_build = self.tmp / "foreign_build"
        foreign_build.mkdir()
        (foreign_build / "CMakeCache.txt").write_text(
            "CMAKE_HOME_DIRECTORY:INTERNAL=/some/other/checkout/hefra\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(RuntimeError, "belongs to checkout"):
            build_wheel.build_wheel(
                output_dir=self.tmp / "out",
                build_dir=foreign_build,
                skip_build=True,
            )

    def test_incomplete_runtime_install_cannot_be_packaged(self):
        installed = self.tmp / "install" / "python" / "hefra"
        for rel in build_wheel._RUNTIME_PAYLOAD:
            with self.subTest(rel=rel):
                _write_fake_bundle(installed)
                (installed / rel).unlink()
                with self.assertRaisesRegex(RuntimeError, "Missing runtime artifact"):
                    build_wheel.assemble_wheel(repo_root=self.repo_root, installed_hefra_dir=installed,
                                               output_dir=self.tmp / "dist", license_files=_FAKE_LICENSES)

    def test_failed_verification_does_not_publish_wheel_to_output_dir(self):
        installed = self.tmp / "fake_install" / "python" / "hefra"
        _write_fake_bundle(installed)

        def fake_build_native(*, install_prefix, **kwargs):
            target = install_prefix / "python" / "hefra"
            target.parent.mkdir(parents=True, exist_ok=True)
            build_wheel.shutil.copytree(installed, target)
            return self.tmp / "fake_build"

        out_dir = self.tmp / "published_dist"
        with (
            mock.patch.object(build_wheel.hefra_build, "build_native", side_effect=fake_build_native),
            mock.patch.object(build_wheel, "collect_third_party_licenses", return_value=_FAKE_LICENSES),
            mock.patch.object(build_wheel, "verify_wheel", return_value=["simulated failure"]),
            self.assertRaisesRegex(RuntimeError, "simulated failure"),
        ):
            build_wheel.build_wheel(output_dir=out_dir, verify=True)
        self.assertFalse(out_dir.exists() and any(out_dir.iterdir()))


if __name__ == "__main__":
    unittest.main()
