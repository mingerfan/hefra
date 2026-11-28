"""Build the allowed upstream targets before importing any native MLIR code."""

from contextlib import contextmanager
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import time
import urllib.request

from .components import build_targets, read_manifest

ROOT = Path(__file__).resolve().parents[2]
DEPS = ROOT / ".deps"
LLVM_BUILD = DEPS / "llvm-build"
PROJECT_BUILD = ROOT / "build" / "release"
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
    DEPS.mkdir(exist_ok=True)
    with (DEPS / "build.lock").open("a") as lock:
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
    pin = json.loads((ROOT / "llvm-version.json").read_text())
    name = f"llvm-project-{pin['version']}.src"
    override = os.environ.get("HEFRA_LLVM_SOURCE")
    source = Path(override).expanduser().resolve() if override else DEPS / name
    if source.exists() or source.is_symlink():
        if not (source / "llvm" / "CMakeLists.txt").is_file():
            raise BuildError(f"Incomplete LLVM source directory: {source}. It will not be overwritten.")
        status(f"Using editable LLVM/MLIR source: {source}")
        return source
    if override:
        raise BuildError(f"HEFRA_LLVM_SOURCE does not exist: {source}")

    archive = DEPS / f"{name}.tar.xz"
    url = f"https://github.com/llvm/llvm-project/releases/download/llvmorg-{pin['version']}/{archive.name}"
    try:
        status(f"Downloading LLVM/MLIR {pin['version']} source...")
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=120) as response, archive.open("wb") as out:
                    total = int(response.headers.get("Content-Length", 0))
                    received = 0
                    reported = -1
                    while chunk := response.read(1024 * 1024):
                        out.write(chunk)
                        received += len(chunk)
                        progress = received // (16 * 1024 * 1024)
                        if progress != reported:
                            suffix = f" / {total / 1024**2:.0f} MiB" if total else " MiB"
                            status(f"Download: {received / 1024**2:.0f}{suffix}")
                            reported = progress
                break
            except OSError:
                if attempt == 2:
                    raise
                status(f"Download interrupted; retrying ({attempt + 2}/3)...")
        status("Verifying source SHA-256...")
        with archive.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != pin["sha256"]:
                raise BuildError("LLVM source SHA-256 mismatch.")
        status("Extracting source (excluding unrelated projects, tests and examples)...")
        with tempfile.TemporaryDirectory(prefix="llvm-extract-", dir=DEPS) as temporary:
            with tarfile.open(archive, "r:xz") as tar:
                def needed(member: tarfile.TarInfo) -> bool:
                    parts = PurePosixPath(member.name).parts
                    return (
                        len(parts) > 1 and parts[0] == name
                        and parts[1] in {"llvm", "mlir", "cmake", "third-party", "libc"}
                        and not {"test", "unittests", "examples", "benchmarks"}.intersection(parts)
                    )
                tar.extractall(temporary, members=(m for m in tar if needed(m)), filter="data")
            (Path(temporary) / name).rename(source)
    finally:
        archive.unlink(missing_ok=True)
    return source


def _build_mlir(manifest: dict, jobs: int) -> bool:
    source = source_directory()
    command("[1/4] Configuring LLVM/MLIR...", [
        "cmake", "-S", str(source / "llvm"), "-B", str(LLVM_BUILD), "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=MinSizeRel",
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


def build_dependencies(jobs: int = 2) -> None:
    require_checkout()
    manifest = read_manifest()
    if jobs < 1:
        raise ValueError("jobs must be positive")
    with build_lock():
        _build_mlir(manifest, jobs)
    status("MLIR components are ready.")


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
    with build_lock():
        # Another thread may have completed preparation while we waited.
        if _native is not None:
            if _native.component_snapshot != manifest:
                raise BuildError("Component manifest changed while waiting for the build lock.")
            return _native
        status("Checking local MLIR sources before loading native code...")
        mlir_no_work = _build_mlir(manifest, jobs)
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
