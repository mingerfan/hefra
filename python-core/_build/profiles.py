"""Build-only LLVM/Hefra profile resolution (no I/O on import)."""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sysconfig


@dataclass(frozen=True)
class BuildProfile:
    name: str
    llvm_targets: str
    component_sets: tuple[str, ...] = ()

    def layout(self, root: Path, lock_digest: str) -> "ProfileLayout":
        if self.name == "default":
            # The original tree and receipt must remain usable without re-init.
            return ProfileLayout(root / "build/llvm", root / ".deps/ready.lock", lock_digest)
        identity = (lock_digest, self.name, self.llvm_targets, sysconfig.get_platform(),
                    sysconfig.get_config_var("SOABI"))
        fingerprint = hashlib.sha256(repr(identity).encode()).hexdigest()
        key = f"{self.name}-{fingerprint[:16]}"
        return ProfileLayout(root / f"build/llvm-{key}", root / f".deps/ready-{key}.lock", fingerprint)


@dataclass(frozen=True)
class ProfileLayout:
    llvm_build: Path
    receipt: Path
    fingerprint: str


PROFILES = {profile.name: profile for profile in (
    BuildProfile("default", "Native"),
    BuildProfile("aot-cpu", "Native", ("aot_cpu",)),
    BuildProfile("aot-cuda", "Native;NVPTX", ("aot_cpu", "aot_cuda")),
)}


def resolve_profile(name: str | None = None) -> BuildProfile:
    name = os.environ.get("HEFRA_PROFILE", "default") if name is None else name
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError(f"Unknown Hefra profile {name!r}; expected one of {', '.join(PROFILES)}") from None
