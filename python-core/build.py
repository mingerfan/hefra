"""Build the local MLIR targets and Hefra executable before launching a program."""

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

ROOT = Path(__file__).resolve().parents[1]


class BuildError(RuntimeError):
    pass


@dataclass(frozen=True)
class PreparedBuild:
    executable: Path
    dialects: str | None
    passes: str | None
    components: dict


_native_lock = RLock()
_prepared: PreparedBuild | None = None
_native: ModuleType | None = None


def selected_components() -> dict:
    """Return the active component selection, even before the first build."""
    with _native_lock:
        return _prepared.components if _prepared else read_manifest()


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
    *, dialects: str | None = None, passes: str | None = None, example_passes: bool = False,
) -> Path:
    """Refresh both build trees and make the selected extension available."""
    global _prepared
    with _native_lock:
        if _native is not None:
            raise BuildError("Start a new process to rebuild an already loaded Hefra extension.")
        _prepared = None
        _prepared = _build_native(dialects, passes, example_passes)
        return _prepared.executable


def _build_native(dialects: str | None, passes: str | None, example_passes: bool) -> PreparedBuild:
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

    selection = select_components(read_manifest(), dialects, passes)
    build_root = ROOT / "build"
    llvm_build = build_root / "llvm"
    project_build = build_root / "release"
    if dialects is not None or passes is not None or example_passes:
        # Keep opt-in builds away from the default and other active profiles.
        profile_key = (dialects, passes, "example-passes") if example_passes else (dialects, passes)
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
            f"-DHEFRA_DIALECTS={dialects or ''}", f"-DHEFRA_PASSES={passes or ''}",
            f"-DHEFRA_BUILD_EXAMPLE_PASSES={'ON' if example_passes else 'OFF'}",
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
        if selection != select_components(read_manifest(), dialects, passes):
            raise BuildError("Component descriptions changed during the build; run Hefra again.")
        return PreparedBuild(executable, dialects, passes, selection)


def registration_path(build_dir: Path) -> Path:
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    return bundle_root(build_dir) / "_mlir" / "_mlir_libs" / f"_hefraRegistration{suffix}"


def bundle_root(build_dir: Path) -> Path:
    return build_dir / "mlir-python" / "hefra"


def load_native() -> ModuleType:
    """Load the registration adapter from the same bundle as the upstream bindings."""
    global _native
    with _native_lock:
        if _prepared is None:
            build_native()
        assert _prepared is not None
        if _prepared.components != select_components(read_manifest(), _prepared.dialects, _prepared.passes):
            raise BuildError("Component descriptions changed; start a new Python process.")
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
        except ImportError as error:
            raise BuildError(f"Could not import the Hefra MLIR bundle at {package_root}: {error}") from error
        finally:
            # The loaded namespace package has its own search path, but leave
            # this parent entry in place so namespace recomputation works.
            if private_package not in sys.modules:
                package_path.remove(package_root)
        _native = module
        return module
