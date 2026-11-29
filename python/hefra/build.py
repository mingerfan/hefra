"""Build selected targets from a local LLVM/MLIR tree before loading MLIR."""

from contextlib import contextmanager
import fcntl
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import time

from .components import build_targets, read_manifest

ROOT = Path(__file__).resolve().parents[2]
BUILD_ROOT = ROOT / "build"
LLVM_BUILD = BUILD_ROOT / "llvm"
PROJECT_BUILD = BUILD_ROOT / "release"
_native = None


class BuildError(RuntimeError):
    pass


def status(message: str) -> None:
    print(f"[hefra] {message}", flush=True)


def command(label: str, args: list[str]) -> bool:
    """Stream real tool output; return whether Ninja reported no work."""
    status(label)
    started = time.monotonic()
    env = dict(os.environ, NINJA_STATUS="[build %f/%t | %p] ", LC_ALL="C")
    no_work = False
    try:
        with subprocess.Popen(
            args, cwd=ROOT, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, errors="replace",
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                no_work |= "no work to do" in line.lower()
            code = process.wait()
    except OSError as error:
        raise BuildError(f"Could not start {args[0]}: {error}") from error
    if code:
        raise BuildError(f"{label} failed (exit {code}). Refusing to load an old extension.")
    status(f"Completed in {time.monotonic() - started:.1f}s.")
    return no_work


@contextmanager
def build_lock():
    BUILD_ROOT.mkdir(exist_ok=True)
    with (BUILD_ROOT / "hefra.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            status("Waiting for another build to finish...")
            fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def source_directory() -> Path:
    override = os.environ.get("HEFRA_LLVM_SOURCE")
    source = (Path(override).expanduser() if override else ROOT / "llvm-project").resolve()
    required = ("llvm/CMakeLists.txt", "mlir/CMakeLists.txt")
    missing = [name for name in required if not (source / name).is_file()]
    if missing:
        raise BuildError(
            f"Missing or incomplete local LLVM/MLIR source tree: {source}\n"
            f"Missing: {', '.join(missing)}. "
            f"Place your maintained source tree at {ROOT / 'llvm-project'} "
            "or set HEFRA_LLVM_SOURCE to its root."
        )
    return source


def _build_mlir(source: Path, manifest: dict, jobs: int) -> bool:
    status(f"Using local LLVM/MLIR sources: {source}")
    command("[1/4] Configuring LLVM/MLIR...", [
        "cmake", "-S", str(source / "llvm"), "-B", str(LLVM_BUILD), "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=MinSizeRel",
        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
        "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
        "-DCMAKE_C_FLAGS_MINSIZEREL=-Os -DNDEBUG -g0 -ffunction-sections -fdata-sections",
        "-DCMAKE_CXX_FLAGS_MINSIZEREL=-Os -DNDEBUG -g0 -ffunction-sections -fdata-sections",
        "-DCMAKE_EXE_LINKER_FLAGS=-Wl,--strip-debug -Wl,--gc-sections",
        "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,--strip-debug -Wl,--gc-sections",
        "-DCMAKE_MODULE_LINKER_FLAGS=-Wl,--strip-debug -Wl,--gc-sections",
        "-DLLVM_ENABLE_PROJECTS=mlir", "-DLLVM_TARGETS_TO_BUILD=Native",
        "-DLLVM_ENABLE_ASSERTIONS=OFF", "-DLLVM_ENABLE_LTO=OFF",
        "-DLLVM_BUILD_LLVM_DYLIB=OFF", "-DLLVM_LINK_LLVM_DYLIB=OFF",
        "-DLLVM_BUILD_TOOLS=OFF", "-DLLVM_INCLUDE_TESTS=OFF",
        "-DLLVM_INCLUDE_EXAMPLES=OFF", "-DLLVM_INCLUDE_BENCHMARKS=OFF",
        "-DLLVM_INCLUDE_DOCS=OFF", "-DLLVM_PARALLEL_LINK_JOBS=1",
        "-DMLIR_ENABLE_BINDINGS_PYTHON=OFF", "-DMLIR_ENABLE_EXECUTION_ENGINE=OFF",
        "-DMLIR_ENABLE_PDL_IN_PATTERNMATCH=OFF", "-DMLIR_INCLUDE_TESTS=OFF",
        "-DMLIR_INCLUDE_DOCS=OFF", "-DMLIR_INSTALL_AGGREGATE_OBJECTS=OFF",
        "-DMLIR_BUILD_MLIR_C_DYLIB=OFF", "-DMLIR_LINK_MLIR_DYLIB=OFF",
    ])
    targets = build_targets(manifest)
    status("Requested upstream targets: " + ", ".join(targets))
    return command("[2/4] Building MLIR components (incremental)...", [
        "cmake", "--build", str(LLVM_BUILD), "--target", *targets, "--parallel", str(jobs),
    ])


def require_checkout() -> None:
    if not (ROOT / "CMakeLists.txt").exists() or not (ROOT / "pyproject.toml").exists():
        raise BuildError(
            "Hefra requires an editable source checkout for native builds. "
            "Run 'uv sync' or 'python -m pip install -e .' in the Hefra project."
        )


def load_native():
    global _native
    if _native is not None:
        if _native.component_snapshot != read_manifest():
            raise BuildError("Python component descriptions changed after native loading. Start a new Python process.")
        return _native
    require_checkout()
    manifest = read_manifest()
    if importlib.util.find_spec("jinja2") is None:
        raise BuildError("Jinja2 is required for component generation. Run 'uv sync' or 'python -m pip install -e .'.")
    jobs = int(os.environ.get("HEFRA_JOBS", "2"))
    if jobs < 1:
        raise ValueError("HEFRA_JOBS must be positive")
    for tool in ("cmake", "ninja"):
        if not shutil.which(tool):
            raise BuildError(f"Required build tool not found: {tool}")
    source = source_directory()
    with build_lock():
        # Another thread may have completed preparation while we waited.
        if _native is not None:
            if _native.component_snapshot != manifest:
                raise BuildError("Component manifest changed while waiting for the build lock.")
            return _native
        status("Checking local MLIR sources before loading native code...")
        mlir_no_work = _build_mlir(source, manifest, jobs)
        command("[3/4] Configuring the Python extension...", [
            "cmake", "--preset", "release", "-B", str(PROJECT_BUILD),
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DPython3_INCLUDE_DIR={sysconfig.get_path('include')}",
            f"-DMLIR_DIR={LLVM_BUILD / 'lib/cmake/mlir'}",
            f"-DLLVM_DIR={LLVM_BUILD / 'lib/cmake/llvm'}",
        ])
        extension_no_work = command("[4/4] Building the Python extension (incremental)...", [
            "cmake", "--build", str(PROJECT_BUILD), "--target", "_native", "--parallel", str(jobs),
        ])
        if mlir_no_work and extension_no_work:
            status("No compilation needed.")
        path = PROJECT_BUILD / "python" / "hefra" / f"_native{sysconfig.get_config_var('EXT_SUFFIX')}"
        if not path.is_file():
            raise BuildError(f"Built extension not found for this Python ABI: {path}")
        spec = importlib.util.spec_from_file_location("hefra._native", path)
        if spec is None or spec.loader is None:
            raise BuildError(f"Cannot load extension: {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if getattr(module, "component_snapshot", None) != manifest:
            raise BuildError("Component snapshot mismatch. Refusing to run with an inconsistent extension.")
        sys.modules["hefra._native"] = module
        _native = module
        status("Build checks passed. Native MLIR is ready.")
    return _native
