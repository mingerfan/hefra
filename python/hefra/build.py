"""Build the local MLIR targets and Hefra executable before launching a program."""

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from threading import RLock
from types import ModuleType

from .components import read_manifest, select_components

ROOT = Path(__file__).resolve().parents[2]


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


@contextmanager
def build_lock(build_root: Path):
    build_root.mkdir(exist_ok=True)
    with (build_root / "hefra.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def source_directory() -> Path:
    override = os.environ.get("HEFRA_LLVM_SOURCE")
    source = (Path(override).expanduser() if override else ROOT / "llvm-project").resolve()
    missing = [name for name in ("llvm", "mlir") if not (source / name / "CMakeLists.txt").is_file()]
    if missing:
        raise BuildError(
            f"Incomplete local LLVM/MLIR checkout at {source} (missing: {', '.join(missing)}). "
            f"Place the checkout at {ROOT / 'llvm-project'} or set HEFRA_LLVM_SOURCE."
        )
    return source


def build_native(*, dialects: str | None = None, passes: str | None = None) -> Path:
    """Refresh both build trees and make the selected extension available."""
    global _prepared
    with _native_lock:
        if _native is not None:
            raise BuildError("Start a new process to rebuild an already loaded Hefra extension.")
        _prepared = None
        _prepared = _build_native(dialects, passes)
        return _prepared.executable


def _build_native(dialects: str | None, passes: str | None) -> PreparedBuild:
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
    source = source_directory()
    build_root = ROOT / "build"
    llvm_build = build_root / "llvm"
    project_build = build_root / "release"
    if dialects is not None or passes is not None:
        # Explicit selections get their own binary; another selection cannot
        # replace a program that a running Python script is about to invoke.
        profile = hashlib.sha256(repr((dialects, passes)).encode()).hexdigest()[:16]
        project_build = build_root / "profiles" / profile
    with build_lock(build_root):
        configure_llvm = ["cmake", "-S", str(source / "llvm"), "-B", str(llvm_build), "-G", "Ninja"]
        if not (llvm_build / "CMakeCache.txt").is_file():
            configure_llvm += [
                "-DCMAKE_BUILD_TYPE=MinSizeRel",
                "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
                "-DLLVM_ENABLE_PROJECTS=mlir",
                "-DLLVM_TARGETS_TO_BUILD=Native",
                "-DLLVM_INCLUDE_TESTS=OFF",
                "-DMLIR_INCLUDE_TESTS=OFF",
                "-DMLIR_ENABLE_BINDINGS_PYTHON=OFF",
                "-DMLIR_ENABLE_EXECUTION_ENGINE=OFF",
            ]
        command("[1/4] Configuring LLVM/MLIR", configure_llvm)
        command("[2/4] Configuring Hefra and selecting MLIR components", [
            "cmake", "--preset", "release", "-B", str(project_build),
            f"-DMLIR_DIR={llvm_build / 'lib/cmake/mlir'}",
            f"-DLLVM_DIR={llvm_build / 'lib/cmake/llvm'}",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DHEFRA_DIALECTS={dialects or ''}", f"-DHEFRA_PASSES={passes or ''}",
        ])
        command("[3/4] Building required MLIR targets", [
            "cmake", f"-DLLVM_BUILD_DIR={llvm_build}", f"-DHEFRA_BUILD_DIR={project_build}", f"-DJOBS={jobs}",
            "-P", str(ROOT / "cmake" / "BuildMLIR.cmake"),
        ])
        command("[4/4] Building Hefra", [
            "cmake", "--build", str(project_build), "--parallel", str(jobs),
            "--target", "hefra", "_native",
        ])
        executable = project_build / "hefra"
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise BuildError(f"Expected executable is missing or not executable: {executable}")
        if not extension_path(project_build).is_file():
            raise BuildError(f"Expected Python extension is missing: {extension_path(project_build)}")
        if selection != select_components(read_manifest(), dialects, passes):
            raise BuildError("Component descriptions changed during the build; run Hefra again.")
        return PreparedBuild(executable, dialects, passes, selection)


def extension_path(build_dir: Path) -> Path:
    return build_dir / "python" / "hefra" / f"_native{sysconfig.get_config_var('EXT_SUFFIX')}"


def load_native() -> ModuleType:
    """Build before the first direct Python API use, unless the launcher did it."""
    global _native
    with _native_lock:
        if _prepared is None:
            build_native()
        assert _prepared is not None
        if _prepared.components != select_components(read_manifest(), _prepared.dialects, _prepared.passes):
            raise BuildError("Component descriptions changed; start a new Python process.")
        if _native is not None:
            return _native
        path = extension_path(_prepared.executable.parent)
        spec = importlib.util.spec_from_file_location("hefra._native", path)
        if spec is None or spec.loader is None:
            raise BuildError(f"Could not load the Hefra extension at {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if (not all(module.has_dialect(name) for name in _prepared.components["dialects"])
                or not all(module.has_pass(name) for name in _prepared.components["passes"])):
            raise BuildError("Built extension does not match the selected MLIR components.")
        sys.modules[spec.name] = module
        _native = module
        return module
