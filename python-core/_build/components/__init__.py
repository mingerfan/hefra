"""Discover Python component descriptions; upstream CMake owns dependencies."""

from pathlib import Path
import sys
from threading import RLock
from types import ModuleType

from hefra._native.errors import UnsupportedComponentError
from hefra.component_spec import CoreSpec, DialectSpec, PassSpec

from ..profiles import resolve_profile

COMPONENTS_DIR = Path(__file__).resolve().parent
_description_lock = RLock()
_missing = object()


def read_manifest(directory: Path | None = None, *, profile: str | None = None) -> dict:
    """Collect a fresh, normalized snapshot from trusted Python descriptions.

    Recompile these small source files directly, rather than reusing timestamp-
    based .pyc files. This also detects same-size, same-second edits reliably.
    Description modules must only declare data, never start builds/import native code.
    """
    directory = Path(directory) if directory is not None else COMPONENTS_DIR
    manifest = {"core_targets": [], "dialects": {}, "passes": {}}
    if not directory.is_dir():
        raise ValueError(f"Component description directory does not exist: {directory}")
    sets = resolve_profile(profile).component_sets
    with _description_lock:
        for path in sorted(directory.rglob("*.py")):
            relative = path.relative_to(directory)
            if relative.parts[0] == "profiles" and relative.parts[1] not in sets:
                continue
            if any(part.startswith("_") for part in relative.parts):
                continue
            name = f"{__name__}.{'.'.join(relative.with_suffix('').parts)}"
            module = ModuleType(name)
            module.__file__ = str(path)
            module.__package__ = name.rpartition(".")[0]
            previous = sys.modules.get(name, _missing)
            sys.modules[name] = module
            try:
                exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
                entries = getattr(module, "COMPONENTS", None)
                if not isinstance(entries, (tuple, list)):
                    raise ValueError("Every description module must export a COMPONENTS tuple/list")
                for entry in entries:
                    if isinstance(entry, CoreSpec):
                        manifest["core_targets"].extend(entry.targets)
                        continue
                    if isinstance(entry, DialectSpec):
                        kind = "dialects"
                        spec = {"target": entry.target, "header": entry.header, "type": entry.cpp_type}
                    elif isinstance(entry, PassSpec):
                        kind = "passes"
                        spec = {"target": entry.target, "header": entry.header, "factory": entry.factory}
                    else:
                        raise ValueError(f"Expected CoreSpec, DialectSpec or PassSpec, got {type(entry).__name__}")
                    if entry.name in manifest[kind]:
                        raise ValueError(f"Duplicate {kind} entry: {entry.name}")
                    manifest[kind][entry.name] = spec
            except Exception as error:
                raise ValueError(f"Invalid component description {path}: {error}") from error
            finally:
                if previous is _missing:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous
    if not manifest["core_targets"]:
        raise ValueError("Component descriptions must provide at least one CoreSpec")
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
            "Add a supported Python description under python-core/_build/components/ before using it."
        )


def select_components(
    manifest: dict, dialects: str | None = None, passes: str | None = None,
) -> dict:
    """Select entries in declaration order; omitted lists keep all entries."""
    selected = {"core_targets": list(manifest["core_targets"])}
    for kind, selection in (("dialects", dialects), ("passes", passes)):
        names = None
        if selection is not None:
            names = {} if selection.strip() == "none" else dict.fromkeys(
                name.strip() for name in selection.split(",")
            )
            if "" in names:
                raise ValueError(f"Empty name in {kind} selection; use 'none' to select no components.")
            require(kind, list(names), manifest)
        selected[kind] = {
            name: spec.copy() for name, spec in manifest[kind].items()
            if names is None or name in names
        }
    return selected
