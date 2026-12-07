"""Build or load the local MLIR targets, extensions, and Python bindings."""

from dataclasses import dataclass
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
from threading import RLock
from types import ModuleType

from .components import read_manifest, select_components
from .dependencies import DependencyError, build_lock, require_ready
from .extension_spec import ExtensionSpec, validate_derived_from
from .layers import LayerSpec
from .profiles import resolve_profile
from .extensions import (
    merge_extension_components,
    resolve_and_load_extensions,
    validate_extension_component_requirements,
)

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT = PACKAGE_DIR.parent
BUNDLE_MANIFEST_NAME = "_bundle_manifest.json"


class BuildError(RuntimeError):
    pass


@dataclass(frozen=True)
class PreparedBuild:
    build_dir: Path
    dialects: str | None
    passes: str | None
    extensions_arg: str | None
    script_extension: str | None
    extra_extensions: tuple[str, ...]
    components: dict
    extensions: dict
    packaged: bool = False
    profile: str = "default"


_native_lock = RLock()
_prepared: PreparedBuild | None = None
_native: ModuleType | None = None


def _registration_filename() -> str:
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ""
    return f"_hefraRegistration{suffix}"


def installed_bundle_root(package_dir: Path | None = None) -> Path | None:
    """Return the package directory if Hefra is installed with a prebuilt native bundle.

    Detects the bundled manifest, a matching registration binary, or any
    foreign-ABI ``_hefraRegistration*`` binary so an incomplete or
    ABI-mismatched wheel is diagnosed as a broken installation rather than
    falling back to editable CMake builds.
    """
    base = Path(package_dir) if package_dir is not None else PACKAGE_DIR
    manifest_path = base / "_mlir" / BUNDLE_MANIFEST_NAME
    if manifest_path.is_file():
        return base
    libs_dir = base / "_mlir" / "_mlir_libs"
    if libs_dir.is_dir() and any(p.is_file() for p in libs_dir.glob("_hefraRegistration*")):
        return base
    return None


def is_packaged_install(package_dir: Path | None = None) -> bool:
    """Return True when running from a prebuilt (non-editable) wheel installation."""
    return installed_bundle_root(package_dir) is not None


def _validate_unique_str_list(value: object, field: str, source: Path | str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise BuildError(f"Malformed '{field}' list in Hefra bundle manifest: {source}")
    if len(set(value)) != len(value):
        raise BuildError(f"Duplicate entries in '{field}' of Hefra bundle manifest: {source}")
    return list(value)


def validate_bundle_manifest_payload(payload: object, source: Path | str) -> dict:
    """Strictly validate a parsed ``_bundle_manifest.json`` payload."""
    if not isinstance(payload, dict):
        raise BuildError(f"Malformed Hefra bundle manifest (expected JSON object): {source}")
    schema = payload.get("schema")
    if type(schema) is not int or schema not in (1, 2):
        raise BuildError(f"Unsupported Hefra bundle manifest schema in {source}.")

    python_meta = payload.get("python")
    if not isinstance(python_meta, dict):
        raise BuildError(f"Missing 'python' ABI metadata in Hefra bundle manifest: {source}")
    for key in ("version", "py_tag", "abi_tag", "ext_suffix"):
        val = python_meta.get(key)
        if not isinstance(val, str) or not val:
            raise BuildError(f"Invalid python.{key} in Hefra bundle manifest: {source}")
    ver_match = re.fullmatch(r"(\d+)\.(\d+)", python_meta["version"])
    if not ver_match:
        raise BuildError(f"Invalid python.version {python_meta['version']!r} in Hefra bundle manifest: {source}")
    major, minor = ver_match.group(1), ver_match.group(2)
    expected_py_tag = f"cp{major}{minor}"
    if python_meta["py_tag"] != expected_py_tag:
        raise BuildError(
            f"Mismatched python.py_tag {python_meta['py_tag']!r} for version {python_meta['version']!r} "
            f"(expected {expected_py_tag!r}) in Hefra bundle manifest: {source}"
        )
    if python_meta["abi_tag"] not in (expected_py_tag, f"{expected_py_tag}t"):
        raise BuildError(
            f"Mismatched python.abi_tag {python_meta['abi_tag']!r} for version {python_meta['version']!r} "
            f"in Hefra bundle manifest: {source}"
        )
    ext_suffix = python_meta["ext_suffix"]
    valid_suffix_prefixes = (f".cpython-{major}{minor}", f".cp{major}{minor}")
    if not ext_suffix.startswith(valid_suffix_prefixes) or not ext_suffix.endswith((".so", ".pyd")):
        raise BuildError(
            f"Mismatched python.ext_suffix {ext_suffix!r} for version {python_meta['version']!r} "
            f"in Hefra bundle manifest: {source}"
        )

    dialects = _validate_unique_str_list(payload.get("dialects"), "dialects", source)
    passes = _validate_unique_str_list(payload.get("passes"), "passes", source)

    raw_layers = payload.get("layers")
    if not isinstance(raw_layers, list) or not raw_layers:
        raise BuildError(f"Malformed 'layers' list in Hefra bundle manifest: {source}")
    layers_by_dir: dict[str, dict] = {}
    seen_pkgs: set[str] = set()
    validated_layers: list[dict] = []
    for item in raw_layers:
        if not isinstance(item, dict):
            raise BuildError(f"Invalid layer entry in Hefra bundle manifest: {source}")
        directory = item.get("directory")
        package = item.get("package")
        default_enabled = item.get("default_enabled")
        packaged = item.get("packaged")
        if (
            not isinstance(directory, str) or not directory
            or not isinstance(package, str) or not package
            or type(default_enabled) is not bool
            or type(packaged) is not bool
        ):
            raise BuildError(f"Invalid layer fields in Hefra bundle manifest: {source}")
        if directory in layers_by_dir or package in seen_pkgs:
            raise BuildError(f"Duplicate layer directory/package in Hefra bundle manifest: {source}")
        clean_layer = {
            "directory": directory,
            "package": package,
            "default_enabled": default_enabled,
            "packaged": packaged,
        }
        if schema == 2:
            template = item.get("ext_func_prefix_template")
            try:
                LayerSpec(directory, package, ext_func_prefix_template=template)
            except ValueError as error:
                raise BuildError(f"Invalid layer in Hefra bundle manifest {source}: {error}") from error
            clean_layer["ext_func_prefix_template"] = template
        layers_by_dir[directory] = clean_layer
        seen_pkgs.add(package)
        validated_layers.append(clean_layer)

    raw_exts = payload.get("extensions")
    if not isinstance(raw_exts, dict):
        raise BuildError(f"Malformed 'extensions' map in Hefra bundle manifest: {source}")
    validated_exts: dict[str, dict] = {}
    for ext_id, entry in raw_exts.items():
        if not isinstance(ext_id, str) or not isinstance(entry, dict):
            raise BuildError(f"Malformed extension entry {ext_id!r} in Hefra bundle manifest: {source}")
        entry_id = entry.get("id")
        layer = entry.get("layer")
        package = entry.get("package")
        name = entry.get("name")
        python_module = entry.get("python_module")
        pass_prefix = entry.get("pass_prefix")
        has_native = entry.get("has_native")
        packaged = entry.get("packaged")
        derived_from = entry.get("derived_from")
        if (
            not isinstance(entry_id, str) or entry_id != ext_id
            or not isinstance(layer, str) or layer not in layers_by_dir
            or not isinstance(package, str) or package != layers_by_dir[layer]["package"]
            or not isinstance(name, str) or not name
            or entry_id != f"{layer}/{name}"
            or not isinstance(python_module, str) or python_module != f"hefra.{package}.{name}"
            or not isinstance(pass_prefix, str) or not pass_prefix
            or type(has_native) is not bool
            or type(packaged) is not bool
            or packaged != layers_by_dir[layer]["packaged"]
        ):
            raise BuildError(
                f"Invalid metadata for extension {ext_id!r} in Hefra bundle manifest: {source}"
            )
        bits = {"has_passes": has_native, "has_host_funcs": False, "has_cuda_kernels": False}
        if schema == 2:
            bits = {key: entry.get(key) for key in bits}
            if (any(type(value) is not bool for value in bits.values())
                    or has_native != (bits["has_passes"] or bits["has_host_funcs"])):
                raise BuildError(f"Invalid capability bits for {ext_id!r} in Hefra bundle manifest: {source}")
            kernels = entry.get("cuda_kernels", {})
            if (not isinstance(kernels, dict) or bool(kernels) != bits["has_cuda_kernels"]
                    or not all(isinstance(d, str) and re.fullmatch(r"[a-f0-9]{64}", d)
                               for d in kernels.values())):
                raise BuildError(f"Invalid CUDA resource hashes for {ext_id!r}: {source}")
            try:
                ExtensionSpec(cuda_kernels=tuple(kernels))
            except ValueError as error:
                raise BuildError(f"Invalid CUDA resource path for {ext_id!r}: {error}") from error
        if derived_from is not None:
            try:
                validate_derived_from(derived_from)
            except ValueError as error:
                raise BuildError(
                    f"Invalid derived_from for extension {ext_id!r} in Hefra bundle manifest {source}: {error}"
                ) from error
        validated_exts[ext_id] = {
            "id": entry_id,
            "layer": layer,
            "package": package,
            "name": name,
            "python_module": python_module,
            "pass_prefix": pass_prefix,
            "has_native": has_native,
            **bits,
            **({"cuda_kernels": dict(kernels)} if schema == 2 else {}),
            "packaged": packaged,
            "derived_from": derived_from,
        }

    return {
        "schema": schema,
        "python": dict(python_meta),
        "dialects": dialects,
        "passes": passes,
        "layers": validated_layers,
        "extensions": validated_exts,
    }


def read_bundle_manifest_raw(bundle_dir: Path) -> dict:
    """Read and strictly validate ``_bundle_manifest.json`` under ``bundle_dir``."""
    manifest_path = Path(bundle_dir) / "_mlir" / BUNDLE_MANIFEST_NAME
    if not manifest_path.is_file():
        raise BuildError(f"Prebuilt Hefra bundle manifest is missing: {manifest_path}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise BuildError(f"Could not read Hefra bundle manifest {manifest_path}: {error}") from error
    return validate_bundle_manifest_payload(payload, manifest_path)


def read_bundle_manifest(bundle_dir: Path) -> tuple[dict, dict]:
    """Load packaged component and extension metadata from ``_bundle_manifest.json``."""
    payload = read_bundle_manifest_raw(bundle_dir)
    components_sel = {
        "core_targets": [],
        "dialects": {name: {} for name in payload["dialects"]},
        "passes": {name: {} for name in payload["passes"]},
    }
    extensions_sel = {ext_id: dict(entry) for ext_id, entry in payload["extensions"].items()}
    return components_sel, extensions_sel


def _current_selection(
    *,
    dialects: str | None = None,
    passes: str | None = None,
    extensions: str | None = None,
    script_extension: str | None = None,
    extra_extensions: tuple[str, ...] = (),
    profile: str | None = None,
) -> tuple[dict, dict]:
    selected_exts = resolve_and_load_extensions(
        ROOT,
        selection=extensions,
        script_extension=script_extension,
        extra_extensions=extra_extensions,
    )
    merged = merge_extension_components(read_manifest(profile=profile), selected_exts)
    selected_comps = select_components(merged, dialects, passes)
    validate_extension_component_requirements(
        selected_comps,
        selected_exts,
        dialects_arg=dialects,
        passes_arg=passes,
    )
    return selected_comps, selected_exts


def selected_components() -> dict:
    """Return the active component selection, even before the first build/load."""
    with _native_lock:
        if _prepared is not None:
            return _prepared.components
        installed_root = installed_bundle_root()
        if installed_root is not None:
            components_sel, _ = read_bundle_manifest(installed_root)
            return components_sel
        components_sel, _ = _current_selection()
        return components_sel


def selected_extensions() -> dict:
    """Return the active extension selection, even before the first build/load."""
    with _native_lock:
        if _prepared is not None:
            return _prepared.extensions
        installed_root = installed_bundle_root()
        if installed_root is not None:
            _, exts_sel = read_bundle_manifest(installed_root)
            return exts_sel
        _, exts_sel = _current_selection()
        return exts_sel


def status(message: str) -> None:
    print(f"[hefra] {message}", file=sys.stderr, flush=True)


def command(label: str, args: list[str]) -> None:
    status(label)
    env = dict(os.environ, LC_ALL="C", NINJA_STATUS="[build %f/%t | %p] ")
    try:
        # Keep stdout usable for CLI artifact paths and machine-readable results.
        result = subprocess.run(args, cwd=ROOT, env=env, stdout=2)
    except OSError as error:
        raise BuildError(f"Could not start {args[0]}: {error}") from error
    if result.returncode:
        raise BuildError(f"{label} failed (exit {result.returncode}).")


def build_native(
    *,
    dialects: str | None = None,
    passes: str | None = None,
    extensions: str | None = None,
    script_extension: str | None = None,
    extra_extensions: tuple[str, ...] = (),
    install_prefix: Path | None = None,
    profile: str | None = None,
) -> Path:
    """Refresh both build trees and make the selected extension bundle available."""
    global _prepared
    with _native_lock:
        if is_packaged_install():
            raise BuildError(
                "Hefra is running from a prebuilt package; native C++ rebuilds "
                "require an editable source checkout."
            )
        if _native is not None:
            raise BuildError("Start a new process to rebuild an already loaded Hefra extension.")
        _prepared = None
        _prepared = _build_native(
            dialects, passes, extensions, script_extension, tuple(extra_extensions), install_prefix,
            resolve_profile(profile).name,
        )
        return _prepared.build_dir


def _cmake_extensions_arg(
    extensions: str | None,
    script_extension: str | None,
    extra_extensions: tuple[str, ...],
    selected_exts: dict,
) -> str:
    if extensions is None and script_extension is None and not extra_extensions:
        return ""
    if extensions is not None:
        stripped = extensions.strip()
        if stripped == "all":
            return "all"
        if stripped in ("hoisted", "packaged") and not extra_extensions:
            return stripped
        if stripped and stripped != "none" and not extra_extensions and selected_exts:
            return stripped
    if not selected_exts:
        return "none"
    return ",".join(selected_exts)


def _build_native(
    dialects: str | None,
    passes: str | None,
    extensions: str | None,
    script_extension: str | None,
    extra_extensions: tuple[str, ...],
    install_prefix: Path | None = None,
    profile: str = "default",
) -> PreparedBuild:
    if not (ROOT / "CMakePresets.json").is_file() or not (ROOT / "CMakeLists.txt").is_file():
        raise BuildError(
            "Run 'uv run hefra <script.py>' or 'uv run hefra --build-only' "
            "from an editable Hefra checkout, not a standalone wheel."
        )
    try:
        jobs = int(os.environ.get("HEFRA_JOBS", "2"))
        if jobs < 1:
            raise ValueError
    except ValueError:
        raise BuildError("HEFRA_JOBS must be a positive integer.") from None
    for tool in ("cmake", "ninja"):
        if not shutil.which(tool):
            raise BuildError(f"Required build tool not found: {tool}")

    selection, selected_exts = _current_selection(
        profile=profile,
        dialects=dialects,
        passes=passes,
        extensions=extensions,
        script_extension=script_extension,
        extra_extensions=extra_extensions,
    )
    cmake_extensions = _cmake_extensions_arg(
        extensions, script_extension, extra_extensions, selected_exts,
    )

    build_root = ROOT / "build"
    project_build = build_root / "release"
    is_custom_profile = (
        dialects is not None
        or passes is not None
        or extensions is not None
        or script_extension is not None
        or bool(extra_extensions)
    )
    with build_lock(build_root):
        try:
            layout = require_ready(ROOT, profile)
        except DependencyError as error:
            raise BuildError(str(error)) from error
        llvm_build = layout.llvm_build
        if is_custom_profile or profile != "default":
            key = (_registration_filename(), dialects, passes, cmake_extensions, tuple(selected_exts))
            if profile != "default":
                key += (layout.fingerprint,)
            project_build = build_root / "profiles" / hashlib.sha256(repr(key).encode()).hexdigest()[:16]
        preset = "release" if profile == "default" else profile
        command("[1/3] Configuring Hefra and selecting MLIR components", [
            "cmake", "--preset", preset, "-B", str(project_build),
            f"-DMLIR_DIR={llvm_build / 'lib/cmake/mlir'}",
            f"-DLLVM_DIR={llvm_build / 'lib/cmake/llvm'}",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DPython3_INCLUDE_DIR={sysconfig.get_path('include')}",
            f"-DHEFRA_DIALECTS={dialects or ''}",
            f"-DHEFRA_PASSES={passes or ''}",
            f"-DHEFRA_EXTENSIONS={cmake_extensions}",
        ])
        command("[2/3] Building required MLIR targets", [
            "cmake", f"-DLLVM_BUILD_DIR={llvm_build}", f"-DHEFRA_BUILD_DIR={project_build}", f"-DJOBS={jobs}",
            "-P", str(ROOT / "cmake" / "BuildMLIR.cmake"),
        ])
        command("[3/3] Building Hefra", [
            "cmake", "--build", str(project_build), "--parallel", str(jobs),
            "--target", "HefraPythonModules",
        ])
        if not registration_path(project_build).is_file():
            raise BuildError(f"Expected registration extension is missing: {registration_path(project_build)}")
        if install_prefix is not None:
            command("Installing Hefra Python modules for packaging", [
                "cmake", "--install", str(project_build),
                "--component", "HefraPythonModules",
                "--prefix", str(install_prefix),
            ])
        latest_selection, latest_exts = _current_selection(
            profile=profile,
            dialects=dialects,
            passes=passes,
            extensions=extensions,
            script_extension=script_extension,
            extra_extensions=extra_extensions,
        )
        if selection != latest_selection or selected_exts != latest_exts:
            raise BuildError("Component or extension descriptions changed during the build; run Hefra again.")
        return PreparedBuild(
            build_dir=project_build,
            dialects=dialects,
            passes=passes,
            extensions_arg=extensions,
            script_extension=script_extension,
            extra_extensions=extra_extensions,
            components=selection,
            extensions=selected_exts,
            packaged=False,
            profile=profile,
        )


def registration_path(build_dir: Path) -> Path:
    return bundle_root(build_dir) / "_mlir" / "_mlir_libs" / _registration_filename()


def bundle_root(build_dir: Path) -> Path:
    return build_dir / "mlir-python" / "hefra"


def _check_existing_mlir_modules(expected_mlir_dir: Path, expected_reg: Path) -> ModuleType | None:
    """Validate any pre-existing ``hefra._mlir`` entries in ``sys.modules``.

    Allows harmless namespace-package probes (e.g. ``find_spec("hefra._mlir.ir")``)
    that point at the expected ``_mlir`` directory, while rejecting conflicting
    native runtimes from another build or installation.
    """
    expected_mlir_resolved = expected_mlir_dir.resolve()
    expected_reg_resolved = expected_reg.resolve()
    expected_libs_resolved = expected_reg_resolved.parent

    reg_mod = sys.modules.get("hefra._mlir._mlir_libs._hefraRegistration")
    if reg_mod is not None:
        reg_file = getattr(reg_mod, "__file__", None)
        if not reg_file or Path(reg_file).resolve() != expected_reg_resolved:
            raise BuildError("Loaded the wrong Hefra MLIR bundle; start a new Python process.")
        return reg_mod

    core_mod = sys.modules.get("hefra._mlir._mlir_libs._mlir")
    if core_mod is not None:
        core_file = getattr(core_mod, "__file__", None)
        if not core_file or Path(core_file).resolve().parent != expected_libs_resolved:
            raise BuildError("An MLIR bundle was already imported; start a new Python process.")

    ns_mod = sys.modules.get("hefra._mlir")
    if ns_mod is not None:
        ns_path = getattr(ns_mod, "__path__", None)
        if ns_path is None:
            raise BuildError("An MLIR bundle was already imported; start a new Python process.")
        resolved_entries = [Path(entry).resolve() for entry in ns_path]
        if not resolved_entries or any(entry != expected_mlir_resolved for entry in resolved_entries):
            raise BuildError("An MLIR bundle was already imported; start a new Python process.")

    return None


def _load_packaged_native(installed_root: Path) -> ModuleType:
    global _prepared, _native
    if _native is not None:
        return _native
    raw_manifest = read_bundle_manifest_raw(installed_root)
    expected_reg = installed_root / "_mlir" / "_mlir_libs" / _registration_filename()
    if not expected_reg.is_file():
        built_abi = raw_manifest["python"]["abi_tag"]
        built_suffix = raw_manifest["python"]["ext_suffix"]
        raise BuildError(
            f"Broken prebuilt Hefra installation at {installed_root}: missing native module "
            f"'{expected_reg.name}' (bundle was built for {built_abi} / '{built_suffix}', "
            f"current interpreter expects '{sysconfig.get_config_var('EXT_SUFFIX') or ''}')."
        )
    components_sel = {
        "core_targets": [],
        "dialects": {name: {} for name in raw_manifest["dialects"]},
        "passes": {name: {} for name in raw_manifest["passes"]},
    }
    exts_sel = {ext_id: dict(entry) for ext_id, entry in raw_manifest["extensions"].items()}

    existing_reg = _check_existing_mlir_modules(installed_root / "_mlir", expected_reg)
    try:
        module = (
            existing_reg
            if existing_reg is not None
            else importlib.import_module("hefra._mlir._mlir_libs._hefraRegistration")
        )
        reg_file = getattr(module, "__file__", None)
        if not reg_file or Path(reg_file).resolve() != expected_reg.resolve():
            raise BuildError("Loaded the wrong Hefra MLIR bundle; start a new Python process.")
        module.register_passes()
    except (ImportError, RuntimeError) as error:
        if existing_reg is None:
            sys.modules.pop("hefra._mlir._mlir_libs._hefraRegistration", None)
        raise BuildError(
            f"Could not load the prebuilt Hefra MLIR bundle at {installed_root}: {error}"
        ) from error
    _prepared = PreparedBuild(
        build_dir=installed_root,
        dialects=None,
        passes=None,
        extensions_arg=None,
        script_extension=None,
        extra_extensions=(),
        components=components_sel,
        extensions=exts_sel,
        packaged=True,
    )
    _native = module
    return module


def load_native() -> ModuleType:
    """Load the registration adapter and register selected upstream passes immediately."""
    global _native
    with _native_lock:
        installed_root = installed_bundle_root()
        if installed_root is not None:
            return _load_packaged_native(installed_root)
        if _prepared is None:
            build_native()
        assert _prepared is not None
        latest_components, latest_exts = _current_selection(
            profile=_prepared.profile,
            dialects=_prepared.dialects,
            passes=_prepared.passes,
            extensions=_prepared.extensions_arg,
            script_extension=_prepared.script_extension,
            extra_extensions=_prepared.extra_extensions,
        )
        if _prepared.components != latest_components or _prepared.extensions != latest_exts:
            raise BuildError("Component or extension descriptions changed; start a new Python process.")
        if _native is not None:
            return _native
        build_dir = _prepared.build_dir
        package_root = str(bundle_root(build_dir))
        expected_reg = registration_path(build_dir)
        existing_reg = _check_existing_mlir_modules(bundle_root(build_dir) / "_mlir", expected_reg)
        package_path = sys.modules["hefra"].__path__
        added_path = package_root not in package_path
        if added_path:
            package_path.insert(0, package_root)
        try:
            module = (
                existing_reg
                if existing_reg is not None
                else importlib.import_module("hefra._mlir._mlir_libs._hefraRegistration")
            )
            reg_file = getattr(module, "__file__", None)
            if not reg_file or Path(reg_file).resolve() != expected_reg.resolve():
                raise BuildError("Loaded the wrong Hefra MLIR bundle; start a new Python process.")
            # Register upstream passes before any extension can register passes,
            # so name conflicts raise Python RuntimeError instead of aborting later.
            module.register_passes()
        except ImportError as error:
            raise BuildError(f"Could not import the Hefra MLIR bundle at {package_root}: {error}") from error
        finally:
            # The loaded namespace package has its own search path, but leave
            # this parent entry in place so namespace recomputation works.
            if added_path and "hefra._mlir" not in sys.modules:
                package_path.remove(package_root)
        _native = module
        return module


def extension_package_dir(package: str) -> Path | None:
    """Ensure the active MLIR bundle is loaded and return the staged/installed subpackage path."""
    load_native()
    assert _prepared is not None
    if _prepared.packaged:
        candidate = _prepared.build_dir / package
        return candidate if candidate.is_dir() else None
    return bundle_root(_prepared.build_dir) / package
