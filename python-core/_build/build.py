"""Build the native MLIR profile from an editable source checkout."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

from .._native import loader
from .._native.errors import BuildError
from .._native.loader import PreparedBuild, _registration_filename, registration_path, status
from .components import read_manifest, select_components
from .dependencies import DependencyError, build_lock, require_ready
from .extensions import (
    merge_extension_components,
    resolve_and_load_extensions,
    validate_extension_component_requirements,
)
from .profiles import resolve_profile

ROOT = Path(__file__).resolve().parents[2]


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
    with loader._native_lock:
        if loader.is_packaged_install():
            raise BuildError(
                "Hefra is running from a prebuilt package; native C++ rebuilds "
                "require an editable source checkout."
            )
        if loader._native is not None:
            raise BuildError("Start a new process to rebuild an already loaded Hefra extension.")
        loader._prepared = None
        prepared = _build_native(
            dialects, passes, extensions, script_extension, tuple(extra_extensions), install_prefix,
            resolve_profile(profile).name,
        )
        loader._prepared = prepared
        return prepared.build_dir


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
    # A profiled CPU program must use the bundle's own Runtime so that host
    # registrations and VM objects never cross DSOs. Keep normal builds clean.
    trace_cpu = os.environ.get("HEFRA_ENABLE_PROFILER") == "1"
    is_custom_profile = (
        trace_cpu
        or dialects is not None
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
            if trace_cpu:
                key += ("runtime-profiler",)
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
            f"-DHEFRA_ENABLE_PROFILER={'ON' if trace_cpu else 'OFF'}",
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
