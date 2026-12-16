"""Validation and selection metadata for prebuilt native bundles."""

import json
from pathlib import Path
import re

from ..extension_spec import ExtensionSpec, validate_derived_from
from ..layers import LayerSpec
from .errors import BuildError

BUNDLE_MANIFEST_NAME = "_bundle_manifest.json"


def _validate_unique_str_list(value: object, field: str, source: Path | str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise BuildError(f"Malformed '{field}' list in Hefra bundle manifest: {source}")
    if len(set(value)) != len(value):
        raise BuildError(f"Duplicate entries in '{field}' of Hefra bundle manifest: {source}")
    return list(value)


def validate_bundle_manifest_payload(payload: object, source: Path | str) -> dict:
    """Strictly validate a parsed ``_bundle_manifest.json`` payload."""
    if not isinstance(payload, dict):
        raise BuildError(f"Malformed Hefra bundle manifest (expected JSON object): {source}")
    schema = payload.get("schema")
    if type(schema) is not int or schema not in (1, 2):
        raise BuildError(f"Unsupported Hefra bundle manifest schema in {source}.")

    runtime_profiler = payload.get("runtime_profiler", False)
    if type(runtime_profiler) is not bool:
        raise BuildError(f"Invalid runtime_profiler capability in Hefra bundle manifest: {source}")
    python_meta = payload.get("python")
    if not isinstance(python_meta, dict):
        raise BuildError(f"Missing 'python' ABI metadata in Hefra bundle manifest: {source}")
    for key in ("version", "py_tag", "abi_tag", "ext_suffix"):
        val = python_meta.get(key)
        if not isinstance(val, str) or not val:
            raise BuildError(f"Invalid python.{key} in Hefra bundle manifest: {source}")
    ver_match = re.fullmatch(r"(\d+)\.(\d+)", python_meta["version"])
    if not ver_match:
        raise BuildError(f"Invalid python.version {python_meta['version']!r} in Hefra bundle manifest: {source}")
    major, minor = ver_match.group(1), ver_match.group(2)
    expected_py_tag = f"cp{major}{minor}"
    if python_meta["py_tag"] != expected_py_tag:
        raise BuildError(
            f"Mismatched python.py_tag {python_meta['py_tag']!r} for version {python_meta['version']!r} "
            f"(expected {expected_py_tag!r}) in Hefra bundle manifest: {source}"
        )
    if python_meta["abi_tag"] not in (expected_py_tag, f"{expected_py_tag}t"):
        raise BuildError(
            f"Mismatched python.abi_tag {python_meta['abi_tag']!r} for version {python_meta['version']!r} "
            f"in Hefra bundle manifest: {source}"
        )
    ext_suffix = python_meta["ext_suffix"]
    valid_suffix_prefixes = (f".cpython-{major}{minor}", f".cp{major}{minor}")
    if not ext_suffix.startswith(valid_suffix_prefixes) or not ext_suffix.endswith((".so", ".pyd")):
        raise BuildError(
            f"Mismatched python.ext_suffix {ext_suffix!r} for version {python_meta['version']!r} "
            f"in Hefra bundle manifest: {source}"
        )

    dialects = _validate_unique_str_list(payload.get("dialects"), "dialects", source)
    passes = _validate_unique_str_list(payload.get("passes"), "passes", source)

    raw_layers = payload.get("layers")
    if not isinstance(raw_layers, list) or not raw_layers:
        raise BuildError(f"Malformed 'layers' list in Hefra bundle manifest: {source}")
    layers_by_dir: dict[str, dict] = {}
    seen_pkgs: set[str] = set()
    validated_layers: list[dict] = []
    for item in raw_layers:
        if not isinstance(item, dict):
            raise BuildError(f"Invalid layer entry in Hefra bundle manifest: {source}")
        directory = item.get("directory")
        package = item.get("package")
        default_enabled = item.get("default_enabled")
        packaged = item.get("packaged")
        if (
            not isinstance(directory, str) or not directory
            or not isinstance(package, str) or not package
            or type(default_enabled) is not bool
            or type(packaged) is not bool
        ):
            raise BuildError(f"Invalid layer fields in Hefra bundle manifest: {source}")
        if directory in layers_by_dir or package in seen_pkgs:
            raise BuildError(f"Duplicate layer directory/package in Hefra bundle manifest: {source}")
        clean_layer = {
            "directory": directory,
            "package": package,
            "default_enabled": default_enabled,
            "packaged": packaged,
        }
        try:
            if schema == 2:
                template = item.get("ext_func_prefix_template")
                LayerSpec(directory, package, ext_func_prefix_template=template)
                clean_layer["ext_func_prefix_template"] = template
            else:
                LayerSpec(directory, package)
        except ValueError as error:
            raise BuildError(f"Invalid layer in Hefra bundle manifest {source}: {error}") from error
        layers_by_dir[directory] = clean_layer
        seen_pkgs.add(package)
        validated_layers.append(clean_layer)

    raw_exts = payload.get("extensions")
    if not isinstance(raw_exts, dict):
        raise BuildError(f"Malformed 'extensions' map in Hefra bundle manifest: {source}")
    validated_exts: dict[str, dict] = {}
    for ext_id, entry in raw_exts.items():
        if not isinstance(ext_id, str) or not isinstance(entry, dict):
            raise BuildError(f"Malformed extension entry {ext_id!r} in Hefra bundle manifest: {source}")
        entry_id = entry.get("id")
        layer = entry.get("layer")
        package = entry.get("package")
        name = entry.get("name")
        python_module = entry.get("python_module")
        pass_prefix = entry.get("pass_prefix")
        has_native = entry.get("has_native")
        packaged = entry.get("packaged")
        derived_from = entry.get("derived_from")
        if (
            not isinstance(entry_id, str) or entry_id != ext_id
            or not isinstance(layer, str) or layer not in layers_by_dir
            or not isinstance(package, str) or package != layers_by_dir[layer]["package"]
            or not isinstance(name, str) or not name
            or entry_id != f"{layer}/{name}"
            or not isinstance(python_module, str) or python_module != f"hefra.{package}.{name}"
            or not isinstance(pass_prefix, str) or not pass_prefix
            or type(has_native) is not bool
            or type(packaged) is not bool
            or packaged != layers_by_dir[layer]["packaged"]
        ):
            raise BuildError(
                f"Invalid metadata for extension {ext_id!r} in Hefra bundle manifest: {source}"
            )
        bits = {"has_passes": has_native, "has_host_funcs": False, "has_cuda_kernels": False}
        if schema == 2:
            bits = {key: entry.get(key) for key in bits}
            if (any(type(value) is not bool for value in bits.values())
                    or has_native != (bits["has_passes"] or bits["has_host_funcs"])):
                raise BuildError(f"Invalid capability bits for {ext_id!r} in Hefra bundle manifest: {source}")
            kernels = entry.get("cuda_kernels", {})
            if (not isinstance(kernels, dict) or bool(kernels) != bits["has_cuda_kernels"]
                    or not all(isinstance(d, str) and re.fullmatch(r"[a-f0-9]{64}", d)
                               for d in kernels.values())):
                raise BuildError(f"Invalid CUDA resource hashes for {ext_id!r}: {source}")
            try:
                ExtensionSpec(cuda_kernels=tuple(kernels))
            except ValueError as error:
                raise BuildError(f"Invalid CUDA resource path for {ext_id!r}: {error}") from error
        if derived_from is not None:
            try:
                validate_derived_from(derived_from)
            except ValueError as error:
                raise BuildError(
                    f"Invalid derived_from for extension {ext_id!r} in Hefra bundle manifest {source}: {error}"
                ) from error
        validated_exts[ext_id] = {
            "id": entry_id,
            "layer": layer,
            "package": package,
            "name": name,
            "python_module": python_module,
            "pass_prefix": pass_prefix,
            "has_native": has_native,
            **bits,
            **({"cuda_kernels": dict(kernels)} if schema == 2 else {}),
            "packaged": packaged,
            "derived_from": derived_from,
        }

    return {
        "schema": schema,
        "runtime_profiler": runtime_profiler,
        "python": dict(python_meta),
        "dialects": dialects,
        "passes": passes,
        "layers": validated_layers,
        "extensions": validated_exts,
    }


def read_bundle_manifest_raw(bundle_dir: Path) -> dict:
    """Read and strictly validate ``_bundle_manifest.json`` under ``bundle_dir``."""
    manifest_path = Path(bundle_dir) / "_mlir" / BUNDLE_MANIFEST_NAME
    if not manifest_path.is_file():
        raise BuildError(f"Prebuilt Hefra bundle manifest is missing: {manifest_path}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise BuildError(f"Could not read Hefra bundle manifest {manifest_path}: {error}") from error
    return validate_bundle_manifest_payload(payload, manifest_path)


def read_bundle_manifest(bundle_dir: Path) -> tuple[dict, dict]:
    """Load packaged component and extension metadata from ``_bundle_manifest.json``."""
    return manifest_selection(read_bundle_manifest_raw(bundle_dir))


def manifest_selection(payload: dict) -> tuple[dict, dict]:
    """Convert already validated metadata into the loader's selection format."""
    components_sel = {
        "core_targets": [],
        "dialects": {name: {} for name in payload["dialects"]},
        "passes": {name: {} for name in payload["passes"]},
    }
    extensions_sel = {ext_id: dict(entry) for ext_id, entry in payload["extensions"].items()}
    return components_sel, extensions_sel
