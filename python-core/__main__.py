"""Build first, then run a Python script (or stop after building with --build-only)."""

import argparse
from pathlib import Path
import runpy
import sys

from .build import BuildError, ROOT, build_native, status
from .extensions import extension_for_script


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Hefra and MLIR before starting a Python script.")
    parser.add_argument("--build-only", action="store_true", help="Build without starting a script")
    parser.add_argument("--dialects", help="Comma-separated upstream dialects (default: all; none disables all)")
    parser.add_argument("--passes", help="Comma-separated upstream passes (default: all; none disables all)")
    parser.add_argument(
        "--extensions",
        help="Comma-separated extension IDs, 'hoisted', 'packaged', 'all', or 'none' (default: default-enabled layers plus the script's own extension)",
    )
    parser.add_argument(
        "--extra-ext",
        action="append",
        default=[],
        help="Extra extension ID(s) to include alongside the default selection (for cross-benchmark profiling)",
    )
    parser.add_argument("script", nargs="?", type=Path, help="Python script to run (required unless --build-only is set)")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Arguments passed to the Python script")
    args = parser.parse_args(argv)
    if args.script is None and not args.build_only:
        parser.error("Provide a Python script path or pass --build-only.")
    raw_script = args.script
    script = raw_script.resolve() if raw_script is not None else None
    if script is not None and not args.build_only and not script.is_file():
        parser.error(f"Python script does not exist: {script}")

    try:
        script_extension = (
            None if args.extensions is not None else extension_for_script(raw_script, ROOT)
        )
        build_dir = build_native(
            dialects=args.dialects,
            passes=args.passes,
            extensions=args.extensions,
            script_extension=script_extension,
            extra_extensions=tuple(args.extra_ext),
        )
    except (BuildError, OSError, ValueError) as error:
        print(f"[hefra] Build failed: {error}\n[hefra] Program was not started.", file=sys.stderr)
        return 1
    status(f"Prepared build directory: {build_dir}")
    if args.build_only:
        return 0

    assert script is not None
    status(f"Running {script.name}...")
    # Keep the resolved build selection in this process so the script imports
    # the active Hefra MLIR bundle without triggering a second build.
    previous_argv, previous_path = sys.argv, sys.path
    try:
        sys.argv = [str(script), *args.args]
        sys.path = [str(script.parent), *sys.path]
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv, sys.path = previous_argv, previous_path
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
