"""Allowed entry points only; upstream CMake owns all transitive dependencies."""

import json
from pathlib import Path
import re

MANIFEST_PATH = Path(__file__).with_name("components.json")


class UnsupportedComponentError(ValueError):
    pass


def read_manifest() -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text())
    if not isinstance(manifest, dict) or set(manifest) != {"core_targets", "dialects", "passes"}:
        raise ValueError("Invalid components.json: expected core_targets, dialects and passes")
    if (not isinstance(manifest["core_targets"], list) or not manifest["core_targets"]
            or not all(isinstance(target, str) for target in manifest["core_targets"])):
        raise ValueError("Invalid core_targets in components.json")
    for kind in ("dialects", "passes"):
        if not isinstance(manifest[kind], dict):
            raise ValueError(f"Invalid {kind} in components.json")
        required = {"target", "header", "type" if kind == "dialects" else "factory"}
        for name, spec in manifest[kind].items():
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", name):
                raise ValueError(f"Invalid {kind} name: {name}")
            if not isinstance(spec, dict) or set(spec) != required:
                raise ValueError(f"Invalid {kind} entry: {name}")
            if not all(isinstance(value, str) and value for value in spec.values()):
                raise ValueError(f"Empty or invalid {kind} entry: {name}")
    targets = build_targets(manifest)
    if not all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.:+-]*", target) for target in targets):
        raise ValueError("Invalid CMake target in components.json")
    return manifest


def build_targets(manifest: dict) -> list[str]:
    targets = list(manifest["core_targets"])
    for kind in ("dialects", "passes"):
        targets.extend(spec["target"] for spec in manifest[kind].values())
    return list(dict.fromkeys(targets))


def require(kind: str, names: list[str], manifest: dict | None = None) -> None:
    entries = (manifest if manifest is not None else read_manifest())[kind]
    unknown = [name for name in names if name not in entries]
    if unknown:
        raise UnsupportedComponentError(
            f"Unsupported {kind}: {', '.join(map(str, unknown))}. "
            f"Allowed: {', '.join(entries) or '(none)'}. "
            "Add a supported entry to components.json before using it."
        )
