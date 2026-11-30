"""Discover and lazily select self-contained Hefra extensions across L1/L2 layers."""

import keyword
from pathlib import Path
import re
import sys
from threading import RLock
from types import ModuleType

from .extension_spec import ExtensionSpec

ROOT = Path(__file__).resolve().parents[1]

# (repo subdirectory, Python subpackage under hefra, default_enabled)
LAYERS: tuple[tuple[str, str, bool], ...] = (
    ("extensions", "ext", True),
    ("benchmarks", "bench", False),
    ("examples", "example", False),
)
LAYER_ORDER = {directory: idx for idx, (directory, _, _) in enumerate(LAYERS)}
LAYER_INFO = {
    directory: {"package": package, "default_enabled": default_enabled}
    for directory, package, default_enabled in LAYERS
}
PACKAGE_TO_LAYER = {package: directory for directory, package, _ in LAYERS}

_CPP_KEYWORDS = frozenset({
    "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor",
    "bool", "break", "case", "catch", "char", "char8_t", "char16_t", "char32_t",
    "class", "compl", "concept", "const", "consteval", "constexpr", "constinit",
    "const_cast", "continue", "co_await", "co_return", "co_yield", "decltype",
    "default", "delete", "do", "double", "dynamic_cast", "else", "enum",
    "explicit", "export", "extern", "false", "float", "for", "friend", "goto",
    "if", "inline", "int", "long", "mutable", "namespace", "new", "noexcept",
    "not", "not_eq", "nullptr", "operator", "or", "or_eq", "private",
    "protected", "public", "register", "reinterpret_cast", "requires", "return",
    "short", "signed", "sizeof", "static", "static_assert", "static_cast",
    "struct", "switch", "template", "this", "thread_local", "throw", "true",
    "try", "typedef", "typeid", "typename", "union", "unsigned", "using",
    "virtual", "void", "volatile", "wchar_t", "while", "xor", "xor_eq",
})

_extension_lock = RLock()
_missing = object()


class UnsupportedExtensionError(ValueError):
    pass


def _is_hidden_relative(relative: Path) -> bool:
    return any(
        part.startswith("_") or part.startswith(".") or part == "build"
        for part in relative.parts
    )


def _ensure_within(path: Path, ext_dir: Path, ext_id: str, rel: str) -> Path:
    """Verify ``path`` exists and resolves strictly inside ``ext_dir`` (no symlink escape)."""
    if not path.exists() or not path.is_file():
        raise ValueError(f"Extension {ext_id} lists missing file: {rel}")
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(ext_dir):
        raise ValueError(
            f"Extension {ext_id} file {rel!r} resolves outside its directory ({resolved}); "
            "cross-directory symlinks are forbidden."
        )
    return resolved


def _validate_extension_name(name: str, path: Path) -> None:
    if (
        not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name)
        or keyword.iskeyword(name)
        or name in _CPP_KEYWORDS
    ):
        raise ValueError(
            f"Invalid extension directory name {name!r} at {path}: "
            "must be a valid non-keyword Python and C++ identifier (use underscores, not hyphens)."
        )


def _load_extension_spec(manifest_path: Path, ext_dir: Path, layer: str, name: str) -> ExtensionSpec:
    ext_id = f"{layer}/{name}"
    _ensure_within(manifest_path, ext_dir, ext_id, "hefra_ext.py")
    module_name = f"hefra._ext_manifest.{layer}.{name}"
    module = ModuleType(module_name)
    module.__file__ = str(manifest_path)
    module.__package__ = module_name.rpartition(".")[0]
    previous = sys.modules.get(module_name, _missing)
    sys.modules[module_name] = module
    try:
        exec(compile(manifest_path.read_bytes(), str(manifest_path), "exec"), module.__dict__)
        spec = getattr(module, "EXTENSION", None)
        if not isinstance(spec, ExtensionSpec):
            raise ValueError("hefra_ext.py must export an EXTENSION = ExtensionSpec(...) object")
        return spec
    except Exception as error:
        raise ValueError(f"Invalid extension description {manifest_path}: {error}") from error
    finally:
        if previous is _missing:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous


def _discover_files(
    directory: Path,
    suffixes: tuple[str, ...],
    *,
    exclude_names: set[str] | frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    found = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix not in suffixes:
            continue
        relative = path.relative_to(directory)
        if _is_hidden_relative(relative) or relative.name in exclude_names:
            continue
        found.append(relative.as_posix())
    return tuple(found)


def _is_candidate_dir(layer: str, child: Path) -> bool:
    """Cheaply detect whether ``child`` is an extension candidate without executing code."""
    try:
        if not child.is_dir() or child.name.startswith("_") or child.name.startswith("."):
            return False
        if (child / "hefra_ext.py").is_file():
            return True
        if _discover_files(child, (".cpp",)):
            return True
        if layer == "extensions" and _discover_files(
            child, (".py",), exclude_names={"hefra_ext.py", "__init__.py"},
        ):
            return True
    except PermissionError:
        return False
    return False


def _canonical_qualified_id(token: str) -> str | None:
    """If ``token`` explicitly specifies a layer/package prefix, return 'layer/name', else None."""
    cleaned = token.strip().strip("/")
    if "/" not in cleaned:
        return None
    prefix, _, rest = cleaned.partition("/")
    if not rest or "/" in rest:
        return None
    if prefix in LAYER_INFO:
        return f"{prefix}/{rest}"
    if prefix in PACKAGE_TO_LAYER:
        return f"{PACKAGE_TO_LAYER[prefix]}/{rest}"
    return None


def list_extension_candidates(
    root: Path | None = None,
    *,
    layers: tuple[str, ...] | None = None,
) -> dict[str, dict]:
    """Phase 1: enumerate candidate extension IDs without executing any hefra_ext.py."""
    project_root = Path(root).resolve() if root is not None else ROOT
    scan_layers = layers if layers is not None else tuple(layer for layer, _, _ in LAYERS)
    candidates: dict[str, dict] = {}
    for layer in scan_layers:
        layer_dir = project_root / layer
        if not layer_dir.is_dir():
            continue
        package = LAYER_INFO[layer]["package"]
        default_enabled = LAYER_INFO[layer]["default_enabled"]
        for child in sorted(layer_dir.iterdir()):
            if not _is_candidate_dir(layer, child):
                continue
            ext_id = f"{layer}/{child.name}"
            candidates[ext_id] = {
                "id": ext_id,
                "layer": layer,
                "package": package,
                "name": child.name,
                "root_dir": child.resolve().as_posix(),
                "has_manifest": (child / "hefra_ext.py").is_file(),
                "default_enabled": default_enabled,
            }
    return candidates


def _default_pass_prefix(layer: str, name: str) -> str:
    hyphen = name.replace("_", "-")
    if layer == "benchmarks":
        return f"bench-{hyphen}-"
    return f"{hyphen}-"


def _spec_to_entry(layer: str, name: str, ext_dir: Path, spec: ExtensionSpec, has_manifest: bool) -> dict:
    from .check_extension import check_directory_symlinks

    ext_dir = ext_dir.resolve()
    package = LAYER_INFO[layer]["package"]
    ext_id = f"{layer}/{name}"
    symlink_errors = check_directory_symlinks(ext_dir, ext_id)
    if symlink_errors:
        raise ValueError("; ".join(symlink_errors))
    slug = f"{package}__{name}"
    if spec.sources is None:
        sources = _discover_files(ext_dir, (".cpp",))
    else:
        sources = spec.sources
    for rel in sources:
        _ensure_within(ext_dir / rel, ext_dir, ext_id, rel)

    if spec.python_sources is None:
        if layer == "extensions":
            python_sources = _discover_files(
                ext_dir, (".py",), exclude_names={"hefra_ext.py", "__init__.py"},
            )
        else:
            python_sources = ()
    else:
        python_sources = spec.python_sources
    for rel in python_sources:
        _ensure_within(ext_dir / rel, ext_dir, ext_id, rel)

    if not sources and not python_sources:
        if has_manifest:
            raise ValueError(f"Extension {ext_id} declares neither C++ nor Python sources.")
        return {}

    headers = _discover_files(ext_dir, (".h", ".hpp"))
    for rel in headers:
        _ensure_within(ext_dir / rel, ext_dir, ext_id, rel)

    pass_prefix = spec.pass_prefix if spec.pass_prefix is not None else _default_pass_prefix(layer, name)
    return {
        "id": ext_id,
        "layer": layer,
        "package": package,
        "name": name,
        "slug": slug,
        "root_dir": ext_dir.as_posix(),
        "has_manifest": has_manifest,
        "default_enabled": LAYER_INFO[layer]["default_enabled"],
        "sources": sources,
        "headers": headers,
        "python_sources": python_sources,
        "mlir_targets": spec.mlir_targets,
        "dialects": {
            item.name: {"target": item.target, "header": item.header, "type": item.cpp_type}
            for item in spec.dialects
        },
        "passes": {
            item.name: {"target": item.target, "header": item.header, "factory": item.factory}
            for item in spec.passes
        },
        "pass_prefix": pass_prefix,
        "derived_from": spec.derived_from,
        "cpp_namespace": f"hefra_ext::{package}::{name}",
        "native_module": f"_hefra_ext_{slug}",
        "register_symbol": f"hefra_ext_register_{slug}",
        "python_module": f"hefra.{package}.{name}",
    }


def load_extension(ext_id: str, root: Path | None = None) -> dict:
    """Phase 2: validate and load a single extension directory by ``layer/name``."""
    project_root = Path(root).resolve() if root is not None else ROOT
    layer, sep, name = ext_id.partition("/")
    if not sep or layer not in LAYER_INFO or "/" in name or not name:
        raise UnsupportedExtensionError(f"Unsupported extension: {ext_id}.")
    child = project_root / layer / name
    if child.is_symlink():
        raise ValueError(
            f"Extension directory {ext_id} must not be a symlink; "
            "cross-directory symlinks are forbidden."
        )
    if not _is_candidate_dir(layer, child):
        raise UnsupportedExtensionError(f"Unsupported extension: {ext_id}.")
    resolved_child = child.resolve()
    expected_child = (project_root / layer).resolve() / name
    if resolved_child != expected_child:
        raise ValueError(
            f"Extension {ext_id} directory resolves outside {layer}/{name} ({resolved_child}); "
            "cross-directory symlinks are forbidden."
        )
    _validate_extension_name(name, child)
    manifest_path = child / "hefra_ext.py"
    has_manifest = manifest_path.is_file()
    with _extension_lock:
        spec = (
            _load_extension_spec(manifest_path, resolved_child, layer, name)
            if has_manifest
            else ExtensionSpec()
        )
        entry = _spec_to_entry(layer, name, resolved_child, spec, has_manifest)
    if not entry:
        raise ValueError(f"Extension {ext_id} declares neither C++ nor Python sources.")
    return entry


def discover_extensions(root: Path | None = None) -> dict[str, dict]:
    """Eagerly load all discovered extensions across extensions/, benchmarks/, and examples/."""
    project_root = Path(root).resolve() if root is not None else ROOT
    candidates = list_extension_candidates(project_root)
    return {ext_id: load_extension(ext_id, project_root) for ext_id in candidates}


def extension_for_script(
    script: Path | None,
    root: Path | None = None,
    catalog: dict[str, dict] | None = None,
) -> str | None:
    """Return the extension ID owning ``script`` without loading unrelated directories."""
    if script is None:
        return None
    project_root = Path(root).resolve() if root is not None else ROOT
    resolved = Path(script).resolve()
    try:
        relative = resolved.relative_to(project_root)
    except ValueError:
        return None
    if len(relative.parts) < 2:
        return None
    layer, name = relative.parts[0], relative.parts[1]
    if layer not in LAYER_INFO:
        return None
    ext_id = f"{layer}/{name}"
    if catalog is not None:
        return ext_id if ext_id in catalog else None
    return ext_id if _is_candidate_dir(layer, project_root / layer / name) else None


def resolve_extension_token(token: str, catalog: dict[str, dict]) -> str:
    """Resolve an extension selector ('layer/name' or unambiguous bare 'name')."""
    cleaned = token.strip().strip("/")
    if not cleaned:
        raise ValueError("Empty name in extensions selection; use 'none' to select no extensions.")
    if cleaned in catalog:
        return cleaned
    if "/" in cleaned:
        prefix, _, rest = cleaned.partition("/")
        if prefix in PACKAGE_TO_LAYER:
            mapped = f"{PACKAGE_TO_LAYER[prefix]}/{rest}"
            if mapped in catalog:
                return mapped
    else:
        matches = [ext_id for ext_id, entry in catalog.items() if entry["name"] == cleaned]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise UnsupportedExtensionError(
                f"Ambiguous extension name {cleaned!r}; specify one of: {', '.join(matches)}."
            )
    allowed = ", ".join(catalog) or "(none)"
    raise UnsupportedExtensionError(
        f"Unsupported extension: {cleaned}. Allowed: {allowed}."
    )


def _select_candidate_ids(
    candidates: dict[str, dict],
    *,
    selection: str | None = None,
    script_extension: str | None = None,
    extra_extensions: tuple[str, ...] = (),
) -> list[str]:
    chosen: dict[str, None] = {}
    if selection is None:
        for ext_id, entry in candidates.items():
            if entry["default_enabled"]:
                chosen[ext_id] = None
        if script_extension is not None:
            chosen[resolve_extension_token(script_extension, candidates)] = None
    else:
        stripped = selection.strip()
        if stripped == "none":
            pass
        elif stripped == "all":
            for ext_id in candidates:
                chosen[ext_id] = None
        elif stripped == "hoisted":
            for ext_id, entry in candidates.items():
                if entry["default_enabled"]:
                    chosen[ext_id] = None
        elif stripped == "":
            for ext_id, entry in candidates.items():
                if entry["default_enabled"]:
                    chosen[ext_id] = None
            if script_extension is not None:
                chosen[resolve_extension_token(script_extension, candidates)] = None
        else:
            for token in stripped.split(","):
                chosen[resolve_extension_token(token, candidates)] = None

    for extra in extra_extensions:
        for token in extra.split(","):
            chosen[resolve_extension_token(token, candidates)] = None

    return [ext_id for ext_id in candidates if ext_id in chosen]


def select_extensions(
    catalog: dict[str, dict],
    *,
    selection: str | None = None,
    script_extension: str | None = None,
    extra_extensions: tuple[str, ...] = (),
) -> dict[str, dict]:
    """Select active extensions from an already loaded catalog in deterministic order."""
    chosen_ids = _select_candidate_ids(
        catalog,
        selection=selection,
        script_extension=script_extension,
        extra_extensions=extra_extensions,
    )
    selected = {ext_id: dict(catalog[ext_id]) for ext_id in chosen_ids}
    _check_prefix_collisions(selected)
    return selected


def resolve_and_load_extensions(
    root: Path | None = None,
    *,
    selection: str | None = None,
    script_extension: str | None = None,
    extra_extensions: tuple[str, ...] = (),
) -> dict[str, dict]:
    """Lazily resolve and load ONLY the selected extensions.

    Unselected benchmark/example directories are never executed, validated, or
    traversed when explicit layer-qualified IDs are provided.
    """
    project_root = Path(root).resolve() if root is not None else ROOT
    stripped = None if selection is None else selection.strip()
    if stripped == "none" and not extra_extensions:
        return {}

    # Fast path: explicit layer-qualified tokens never traverse unselected sibling dirs.
    extra_tokens = [tok.strip() for extra in extra_extensions for tok in extra.split(",")]
    if stripped in (None, "", "hoisted"):
        direct_tokens = ([script_extension] if (stripped != "hoisted" and script_extension is not None) else []) + extra_tokens
        if all(tok and _canonical_qualified_id(tok) is not None for tok in direct_tokens):
            chosen_ids: dict[str, None] = {}
            for ext_id in list_extension_candidates(project_root, layers=("extensions",)):
                chosen_ids[ext_id] = None
            for tok in direct_tokens:
                qualified = _canonical_qualified_id(tok)
                assert qualified is not None
                chosen_ids[qualified] = None
            ordered_ids = sorted(
                chosen_ids,
                key=lambda item: (LAYER_ORDER[item.partition("/")[0]], item.partition("/")[2]),
            )
            selected = {ext_id: load_extension(ext_id, project_root) for ext_id in ordered_ids}
            _check_prefix_collisions(selected)
            return selected
    elif stripped == "none":
        if all(tok and _canonical_qualified_id(tok) is not None for tok in extra_tokens):
            chosen_ids = {}
            for tok in extra_tokens:
                qualified = _canonical_qualified_id(tok)
                assert qualified is not None
                chosen_ids[qualified] = None
            ordered_ids = sorted(
                chosen_ids,
                key=lambda item: (LAYER_ORDER[item.partition("/")[0]], item.partition("/")[2]),
            )
            selected = {ext_id: load_extension(ext_id, project_root) for ext_id in ordered_ids}
            _check_prefix_collisions(selected)
            return selected
    elif stripped != "all":
        explicit_tokens = [tok.strip() for tok in stripped.split(",")] + extra_tokens
        if all(tok and _canonical_qualified_id(tok) is not None for tok in explicit_tokens):
            chosen_ids = {}
            for tok in explicit_tokens:
                qualified = _canonical_qualified_id(tok)
                assert qualified is not None
                chosen_ids[qualified] = None
            ordered_ids = sorted(
                chosen_ids,
                key=lambda item: (LAYER_ORDER[item.partition("/")[0]], item.partition("/")[2]),
            )
            selected = {ext_id: load_extension(ext_id, project_root) for ext_id in ordered_ids}
            _check_prefix_collisions(selected)
            return selected

    candidates = list_extension_candidates(project_root)
    chosen_list = _select_candidate_ids(
        candidates,
        selection=selection,
        script_extension=script_extension,
        extra_extensions=extra_extensions,
    )
    selected = {ext_id: load_extension(ext_id, project_root) for ext_id in chosen_list}
    _check_prefix_collisions(selected)
    return selected


def _check_prefix_collisions(selected: dict[str, dict]) -> None:
    seen: dict[str, str] = {}
    for ext_id, entry in selected.items():
        if not entry["sources"]:
            continue
        prefix = entry["pass_prefix"]
        previous = seen.get(prefix)
        if previous is not None:
            raise ValueError(
                f"Extensions {previous!r} and {ext_id!r} share the same pass_prefix {prefix!r}; "
                "set distinct pass_prefix values in hefra_ext.py."
            )
        seen[prefix] = ext_id


def merge_extension_components(manifest: dict, selected_extensions: dict[str, dict]) -> dict:
    """Merge local upstream dialect/pass specs declared by selected extensions."""
    merged = {
        "core_targets": list(manifest["core_targets"]),
        "dialects": {name: spec.copy() for name, spec in manifest["dialects"].items()},
        "passes": {name: spec.copy() for name, spec in manifest["passes"].items()},
    }
    for ext_id, entry in selected_extensions.items():
        for kind in ("dialects", "passes"):
            for name, spec in entry[kind].items():
                existing = merged[kind].get(name)
                if existing is not None and existing != spec:
                    raise ValueError(
                        f"Extension {ext_id} declares {kind} entry {name!r} "
                        "that conflicts with an existing component declaration."
                    )
                merged[kind][name] = spec.copy()
    return merged


def validate_extension_component_requirements(
    selected_components: dict,
    selected_extensions: dict[str, dict],
    *,
    dialects_arg: str | None = None,
    passes_arg: str | None = None,
) -> None:
    """Fail loudly if explicit CLI selection excludes an extension's declared dialect/pass."""
    for ext_id, entry in selected_extensions.items():
        for kind, cli_arg in (("dialects", dialects_arg), ("passes", passes_arg)):
            missing = [name for name in entry[kind] if name not in selected_components[kind]]
            if missing:
                names = ", ".join(missing)
                raise ValueError(
                    f"Extension {ext_id} requires {kind} ({names}) declared in its hefra_ext.py, "
                    f"but --{kind}={cli_arg!r} excluded them."
                )


def extension_mlir_targets(selected_extensions: dict[str, dict]) -> list[str]:
    targets: list[str] = []
    for entry in selected_extensions.values():
        targets.extend(entry["mlir_targets"])
        targets.extend(spec["target"] for spec in entry["dialects"].values())
        targets.extend(spec["target"] for spec in entry["passes"].values())
    return list(dict.fromkeys(targets))
