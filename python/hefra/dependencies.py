"""Shared, inexpensive readiness check for the managed LLVM source tree."""

from contextlib import contextmanager
import fcntl
import hashlib
from pathlib import Path


class DependencyError(RuntimeError):
    pass


def lock_digest(root: Path) -> str:
    try:
        return hashlib.sha256((root / "deps.lock").read_bytes()).hexdigest()
    except OSError as error:
        raise DependencyError(f"Cannot read {root / 'deps.lock'}: {error}") from error


def require_ready(root: Path) -> None:
    expected = lock_digest(root).encode("ascii") + b"\n"
    try:
        actual = (root / ".deps" / "ready.lock").read_bytes()
    except FileNotFoundError:
        raise DependencyError("LLVM/MLIR is not initialized. Run uv run --locked ./scripts/init.") from None
    except OSError as error:
        raise DependencyError(f"Cannot read .deps/ready.lock: {error}. Run uv run --locked ./scripts/init.") from error
    if actual != expected:
        raise DependencyError("LLVM/MLIR initialization no longer matches deps.lock. Run uv run --locked ./scripts/init.")


@contextmanager
def build_lock(build_root: Path):
    build_root.mkdir(exist_ok=True)
    with (build_root / "hefra.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
