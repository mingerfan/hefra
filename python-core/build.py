"""Build the local MLIR targets, extensions, and Hefra executable before launching."""

from dataclasses import dataclass
import hashlib
import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from threading import RLock
from types import ModuleType

from .components import read_manifest, select_components
from .dependencies import DependencyError, build_lock, require_ready
from .extensions import (
    merge_extension_components,
    resolve_and_load_extensions,
    validate_extension_component_requirements,
)

ROOT = Path(__file__).resolve().parents[1]


class BuildError(RuntimeError):
    pass


@dataclass(frozen=True)
class PreparedBuild:
    executable: Path
    dialects: str | None
    passes: str | None
    extensions_arg: str | None
    script_extension: str | None
    extra_extensions: tuple[str, ...]
    components: dict
    extensions: dict


_native_lock = RLock()
_prepared: PreparedBuild | None = None
_native: ModuleType | None = None


def _current_selection(
    *,
    dialects: str | None = None,
    passes: str | None = None,
    extensions: str | None = None,
    script_extension: str | None = None,
    extra_extensions: tuple[str, ...] = (),
) -> tuple[dict, dict]:
    selected_exts = resolve_and_load_extensions(
        ROOT,
        selection=extensions,
        script_extension=script_extension,
        extra_extensions=extra_extensions,
    )
    merged = merge_extension_components(read_manifest(), selected_exts)
    selected_comps = select_components(merged, dialects, passes)
    validate_extension_component_requirements(
        selected_comps,
        selected_exts,
        dialects_arg=dialects,
        passes_arg=passes,
    )
    return selected_comps, selected_exts


def selected_components() -> dict:
    """Return the active component selection, even before the first build."""
    with _native_lock:
        if _prepared is not None:
            return _prepared.components
        components_sel, _ = _current_selection()
        return components_sel


def selected_extensions() -> dict:
    """Return the active extension selection, even before the first build."""
    with _native_lock:
        if _prepared is not None:
            return _prepared.extensions
        _, exts_sel = _current_selection()
        return exts_sel


def status(message: str) -> None:
    print(f"[hefra] {message}", flush=True)


def command(label: str, args: list[str]) -> None:
    status(label)
    env = dict(os.environ, LC_ALL="C", NINJA_STATUS="[build %f/%t | %p] ")
    try:
        result = subprocess.run(args, cwd=ROOT, env=env)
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
) -> Path:
    """Refresh both build trees and make the selected extension bundle available."""
    global _prepared
    with _native_lock:
        if _native is not None:
            raise BuildError("Start a new process to rebuild an already loaded Hefra extension.")
        _prepared = None
        _prepared = _build_native(
            dialects, passes, extensions, script_extension, tuple(extra_extensions),
        )
        return _prepared.executable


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
        if stripped == "hoisted" and not extra_extensions:
            return "hoisted"
    if not selected_exts:
        return "none"
    return ",".join(selected_exts)


def _build_native(
    dialects: str | None,
    passes: str | None,
    extensions: str | None,
    script_extension: str | None,
    extra_extensions: tuple[str, ...],
) -> PreparedBuild:
    if not (ROOT / "CMakePresets.json").is_file() or not (ROOT / "CMakeLists.txt").is_file():
        raise BuildError("Run 'uv run hefra' from an editable Hefra checkout, not a standalone wheel.")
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
    llvm_build = build_root / "llvm"
    project_build = build_root / "release"
    is_custom_profile = (
        dialects is not None
        or passes is not None
        or extensions is not None
        or script_extension is not None
        or bool(extra_extensions)
    )
    if is_custom_profile:
        # Keep scoped/opt-in builds physically isolated from default and other profiles.
        profile_key = (dialects, passes, cmake_extensions, tuple(selected_exts))
        profile = hashlib.sha256(repr(profile_key).encode()).hexdigest()[:16]
        project_build = build_root / "profiles" / profile
    with build_lock(build_root):
        try:
            require_ready(ROOT)
        except DependencyError as error:
            raise BuildError(str(error)) from error
        command("[1/3] Configuring Hefra and selecting MLIR components", [
            "cmake", "--preset", "release", "-B", str(project_build),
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
            "--target", "hefra", "HefraPythonModules",
        ])
        executable = project_build / "hefra"
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise BuildError(f"Expected executable is missing or not executable: {executable}")
        if not registration_path(project_build).is_file():
            raise BuildError(f"Expected registration extension is missing: {registration_path(project_build)}")
        latest_selection, latest_exts = _current_selection(
            dialects=dialects,
            passes=passes,
            extensions=extensions,
            script_extension=script_extension,
            extra_extensions=extra_extensions,
        )
        if selection != latest_selection or selected_exts != latest_exts:
            raise BuildError("Component or extension descriptions changed during the build; run Hefra again.")
        return PreparedBuild(
            executable=executable,
            dialects=dialects,
            passes=passes,
            extensions_arg=extensions,
            script_extension=script_extension,
            extra_extensions=extra_extensions,
            components=selection,
            extensions=selected_exts,
        )


def registration_path(build_dir: Path) -> Path:
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    return bundle_root(build_dir) / "_mlir" / "_mlir_libs" / f"_hefraRegistration{suffix}"


def bundle_root(build_dir: Path) -> Path:
    return build_dir / "mlir-python" / "hefra"


def load_native() -> ModuleType:
    """Load the registration adapter and register selected upstream passes immediately."""
    global _native
    with _native_lock:
        if _prepared is None:
            build_native()
        assert _prepared is not None
        latest_components, latest_exts = _current_selection(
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
        build_dir = _prepared.executable.parent
        package_root = str(bundle_root(build_dir))
        private_package = "hefra._mlir"
        if private_package in sys.modules:
            raise BuildError("An MLIR bundle was already imported; start a new Python process.")
        package_path = sys.modules["hefra"].__path__
        package_path.insert(0, package_root)
        try:
            module = importlib.import_module(f"{private_package}._mlir_libs._hefraRegistration")
            if Path(module.__file__).resolve() != registration_path(build_dir).resolve():
                raise BuildError("Loaded the wrong Hefra MLIR bundle; start a new Python process.")
            # Register upstream passes before any extension can register passes,
            # so name conflicts raise Python RuntimeError instead of aborting later.
            module.register_passes()
        except ImportError as error:
            raise BuildError(f"Could not import the Hefra MLIR bundle at {package_root}: {error}") from error
        finally:
            # The loaded namespace package has its own search path, but leave
            # this parent entry in place so namespace recomputation works.
            if private_package not in sys.modules:
                package_path.remove(package_root)
        _native = module
        return module


def extension_package_dir(package: str) -> Path:
    """Ensure the active MLIR bundle is loaded and return the staged subpackage path."""
    load_native()
    assert _prepared is not None
    return bundle_root(_prepared.executable.parent) / package
