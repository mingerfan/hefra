"""Render CMake inputs and C++ registrations from the same Python descriptions."""

import argparse
import os
from pathlib import Path
import tempfile

from jinja2 import Environment, FileSystemLoader, StrictUndefined, TemplateError

from .components import build_targets, read_manifest, select_components

TEMPLATES_DIR = Path(__file__).with_name("templates")


def render(manifest: dict) -> dict[str, str]:
    environment = Environment(
        loader=FileSystemLoader(TEMPLATES_DIR),
        undefined=StrictUndefined,
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    for kind in ("dialects", "passes"):
        parser.add_argument(
            f"--{kind}", help=f"Comma-separated {kind}, or 'none' (default: all declared {kind}).",
        )
    args = parser.parse_args(argv)
    try:
        manifest = select_components(read_manifest(), dialects=args.dialects, passes=args.passes)
        changed = generate(args.output_dir, manifest)
    except (ValueError, OSError, TemplateError) as error:
        parser.exit(1, f"[hefra] Component generation failed: {error}\n")
    if changed:
        for path in changed:
            print(f"[hefra] Generated {path.name} from Python descriptions + Jinja2.", flush=True)
    else:
        print("[hefra] Generated component files are already up to date.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
