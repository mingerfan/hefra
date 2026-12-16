"""Render CMake inputs, C++ registrations, and extension bindings from Python descriptions."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import sysconfig
import tempfile

from jinja2 import Environment, FileSystemLoader, StrictUndefined, TemplateError

from hefra.layers import get_layers, layer_packages

from .check_extension import check_extension_sources
from .components import build_targets, read_manifest, select_components
from .extensions import (
    compute_watch_plan,
    merge_extension_components,
    resolve_and_load_extensions,
    validate_extension_component_requirements,
)

TEMPLATES_DIR = Path(__file__).with_name("templates")


def _template_env() -> Environment:
    environment = Environment(
        loader=FileSystemLoader(TEMPLATES_DIR),
        undefined=StrictUndefined,
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    environment.filters["py_repr"] = repr
    return environment


def render(manifest: dict) -> dict[str, str]:
    environment = _template_env()
    dialects = [{"name": name, **spec} for name, spec in manifest["dialects"].items()]
    passes = [{"name": name, **spec} for name, spec in manifest["passes"].items()]
    context = dict(
        targets=build_targets(manifest),
        dialects=dialects,
        passes=passes,
        dialect_headers=list(dict.fromkeys([
            "mlir/IR/DialectRegistry.h", *(spec["header"] for spec in dialects),
        ])),
        pass_headers=list(dict.fromkeys([
            "mlir/Pass/Pass.h", *(spec["header"] for spec in passes),
        ])),
    )
    return {
        name: environment.get_template(f"{name}.j2").render(context)
        for name in ("components.cmake", "DialectRegistration.inc", "PassRegistration.inc")
    }


def render_extensions(selected_extensions: dict[str, dict]) -> dict[str, str]:
    """Validate extension source hygiene and render CMake/C++/Python glue."""
    source_errors: list[str] = []
    for entry in selected_extensions.values():
        source_errors.extend(check_extension_sources(entry))
    if source_errors:
        details = "\n  - ".join(source_errors)
        raise ValueError(f"Extension source hygiene check failed:\n  - {details}")

    environment = _template_env()
    entries = list(selected_extensions.values())
    active_packages = layer_packages()
    bundle_payload = (
        active_packages,
        [
            (ext["id"], ext["sources"], ext["python_sources"], ext["pass_prefix"],
             ext["registration_kinds"], ext["ext_func_prefix"], ext["cuda_kernels"])
            for ext in entries
        ],
    )
    bundle_key = hashlib.sha256(repr(bundle_payload).encode("utf-8")).hexdigest()[:16]

    rendered: dict[str, str] = {
        "HostFnPrefixes.inc": "".join(
            f'"{ext["ext_func_prefix"]}",\n' for ext in entries if ext["has_host_funcs"]
        ),
        "extensions.cmake": environment.get_template("extensions.cmake.j2").render(
            extensions=entries,
            bundle_key=bundle_key,
            layer_packages=active_packages,
        ),
    }
    bindings_template = environment.get_template("ExtensionBindings.cpp.j2")
    module_template = environment.get_template("extension_module.py.j2")
    for ext in entries:
        if ext["sources"]:
            rendered[f"ext/{ext['slug']}/Bindings.cpp"] = bindings_template.render(ext=ext)
        rendered[f"ext_python/{ext['package']}/{ext['name']}/__init__.py"] = module_template.render(ext=ext)
    return rendered


def render_extension_watches(
    selection: str | None,
    selected_extensions: dict[str, dict],
) -> str:
    """Render scoped CMake CONFIGURE_DEPENDS watches derived from the active layer registry."""
    environment = _template_env()
    watch_plan = compute_watch_plan(selection, selected_extensions)
    return environment.get_template("extensions-watch.cmake.j2").render(
        watch_plan=watch_plan, selected=selected_extensions.values(),
    )


def _python_abi_metadata() -> dict[str, str]:
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    soabi = sysconfig.get_config_var("SOABI") or ""
    abi_tag = f"{py_tag}t" if ("t-" in soabi or soabi.endswith("t")) else py_tag
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ""
    return {
        "version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "py_tag": py_tag,
        "abi_tag": abi_tag,
        "ext_suffix": ext_suffix,
    }


def render_bundle_manifest(
    selected_components: dict,
    selected_extensions: dict[str, dict],
    *, runtime_profiler: bool = False,
) -> str:
    """Render portable runtime metadata (no host paths) for packaged wheel installs."""
    payload = {
        "schema": 2,
        "runtime_profiler": runtime_profiler,
        "python": _python_abi_metadata(),
        "dialects": list(selected_components["dialects"]),
        "passes": list(selected_components["passes"]),
        "layers": [
            {
                "directory": layer.directory,
                "ext_func_prefix_template": layer.ext_func_prefix_template,
                "package": layer.package,
                "default_enabled": layer.default_enabled,
                "packaged": layer.packaged,
            }
            for layer in get_layers()
        ],
        "extensions": {
            ext_id: {
                "id": entry["id"],
                "layer": entry["layer"],
                "package": entry["package"],
                "name": entry["name"],
                "python_module": entry["python_module"],
                "pass_prefix": entry["pass_prefix"],
                **{bit: entry[bit] for bit in ("has_native", "has_passes", "has_host_funcs", "has_cuda_kernels")},
                "cuda_kernels": {
                    path: hashlib.sha256((Path(entry["root_dir"]) / path).read_bytes()).hexdigest()
                    for path in entry["cuda_kernels"]
                },
                "packaged": bool(entry.get("packaged", False)),
                "derived_from": entry.get("derived_from"),
            }
            for ext_id, entry in selected_extensions.items()
        },
    }
    return json.dumps(payload, indent=2) + "\n"


def write_if_changed(path: Path, content: str) -> bool:
    if path.is_file() and path.read_text(encoding="utf-8") == content:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return True


def _prune_stale_extension_outputs(output_dir: Path, selected_extensions: dict[str, dict]) -> None:
    active_slugs = {ext["slug"] for ext in selected_extensions.values() if ext["sources"]}
    ext_dir = output_dir / "ext"
    if ext_dir.is_dir():
        for child in ext_dir.iterdir():
            if child.name not in active_slugs:
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()

    active_py = {(ext["package"], ext["name"]) for ext in selected_extensions.values()}
    ext_py_dir = output_dir / "ext_python"
    if ext_py_dir.is_dir():
        for pkg_dir in ext_py_dir.iterdir():
            if not pkg_dir.is_dir():
                pkg_dir.unlink()
                continue
            for child in pkg_dir.iterdir():
                if (pkg_dir.name, child.name) not in active_py:
                    if child.is_dir():
                        shutil.rmtree(child)
                    else:
                        child.unlink()


def generate(output_dir: Path, manifest: dict | None = None) -> list[Path]:
    """Generate all declared components, or use the given selection as-is."""
    # Render all outputs before changing any file; template errors fail closed.
    rendered = render(manifest if manifest is not None else read_manifest())
    changed = []
    for name, content in rendered.items():
        path = Path(output_dir) / name
        if write_if_changed(path, content):
            changed.append(path)
    return changed


def generate_extensions(output_dir: Path, selected_extensions: dict[str, dict]) -> list[Path]:
    """Generate CMake rules, nanobind bindings, and Python wrappers for extensions."""
    rendered = render_extensions(selected_extensions)
    output_root = Path(output_dir)
    changed = []
    for relative_name, content in rendered.items():
        path = output_root / relative_name
        if write_if_changed(path, content):
            changed.append(path)
    _prune_stale_extension_outputs(output_root, selected_extensions)
    return changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    for kind in ("dialects", "passes"):
        parser.add_argument(
            f"--{kind}", help=f"Comma-separated {kind}, or 'none' (default: all declared {kind}).",
        )
    parser.add_argument(
        "--project-root", type=Path,
        help="Project root for auto-discovering extensions across registered layers.",
    )
    parser.add_argument(
        "--extensions",
        help="Comma-separated extension IDs, 'hoisted', 'packaged', 'all', or 'none' (default: default-enabled layers).",
    )
    parser.add_argument("--runtime-profiler", action="store_true", help="Bundled Runtime includes the trace recorder")
    args = parser.parse_args(argv)
    try:
        include_extensions = args.project_root is not None or args.extensions is not None
        manifest = read_manifest()
        selected_exts: dict[str, dict] | None = None
        if include_extensions:
            selected_exts = resolve_and_load_extensions(
                args.project_root, selection=args.extensions,
            )
            manifest = merge_extension_components(manifest, selected_exts)
        selected_manifest = select_components(manifest, dialects=args.dialects, passes=args.passes)
        if selected_exts is not None:
            validate_extension_component_requirements(
                selected_manifest,
                selected_exts,
                dialects_arg=args.dialects,
                passes_arg=args.passes,
            )
        # Render everything before touching disk so any failure fails closed.
        rendered_components = render(selected_manifest)
        rendered_exts: dict[str, str] | None = None
        if selected_exts is not None:
            rendered_exts = render_extensions(selected_exts)
            rendered_exts["extensions-watch.cmake"] = render_extension_watches(
                args.extensions, selected_exts,
            )
            rendered_exts["bundle_manifest.json"] = render_bundle_manifest(
                selected_manifest, selected_exts, runtime_profiler=args.runtime_profiler,
            )

        changed: list[Path] = []
        for name, content in rendered_components.items():
            path = args.output_dir / name
            if write_if_changed(path, content):
                changed.append(path)
        if rendered_exts is not None and selected_exts is not None:
            for name, content in rendered_exts.items():
                path = args.output_dir / name
                if write_if_changed(path, content):
                    changed.append(path)
            _prune_stale_extension_outputs(args.output_dir, selected_exts)
    except (ValueError, OSError, TemplateError) as error:
        parser.exit(1, f"[hefra] Component generation failed: {error}\n")
    if changed:
        for path in changed:
            print(f"[hefra] Generated {path.relative_to(args.output_dir)} from Python descriptions + Jinja2.", flush=True)
    else:
        print("[hefra] Generated component files are already up to date.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
