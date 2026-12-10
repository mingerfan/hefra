"""Shared, inexpensive readiness check for the managed LLVM source tree."""

from contextlib import contextmanager
import fcntl
import hashlib
from pathlib import Path

from .profiles import ProfileLayout, resolve_profile


class DependencyError(RuntimeError):
    pass


def lock_digest(root: Path) -> str:
    try:
        return hashlib.sha256((root / "deps.lock").read_bytes()).hexdigest()
    except OSError as error:
        raise DependencyError(f"Cannot read {root / 'deps.lock'}: {error}") from error


def require_ready(root: Path, profile: str | None = None) -> ProfileLayout:
    selected = resolve_profile(profile)
    layout = selected.layout(root, lock_digest(root))
    hint = "Run uv run --locked ./scripts/init"
    if selected.name != "default":
        hint += f" --profile {selected.name}"
    try:
        actual = layout.receipt.read_bytes()
    except FileNotFoundError:
        raise DependencyError(f"LLVM/MLIR is not initialized. {hint}.") from None
    except OSError as error:
        raise DependencyError(f"Cannot read {layout.receipt}: {error}. {hint}.") from error
    if actual != (layout.fingerprint + "\n").encode("ascii"):
        raise DependencyError(f"LLVM/MLIR initialization no longer matches deps.lock. {hint}.")
    return layout


@contextmanager
def build_lock(build_root: Path):
    build_root.mkdir(exist_ok=True)
    with (build_root / "hefra.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
