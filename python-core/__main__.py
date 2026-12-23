"""Dispatch offline commands or build and launch a Python script."""

import argparse
from pathlib import Path
import runpy
import sys

from ._native.errors import BuildError
from ._native.loader import is_packaged_install, load_native, status


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "profile":
        from ._native.profile_cli import main as profile_main

        return profile_main(argv[1:])
    if argv and argv[0] in ("compile", "inspect", "run"):
        from .cli import main as aot_main

        return aot_main(argv)
    packaged = is_packaged_install()
    if argv and argv[0] == "arthas":
        if packaged:
            print("[hefra] Arthas requires a source checkout.", file=sys.stderr)
            return 1
        import os
        import subprocess

        root = Path(__file__).resolve().parents[1]
        # A parent project can have its own top-level arthas package. Keep the
        # caller's cwd for relative inputs/outputs but exclude it from imports.
        env = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run([sys.executable, "-BP", "-m", "arthas.planner", *argv[1:]], env=env).returncode
    dev_help = argparse.SUPPRESS if packaged else None
    parser = argparse.ArgumentParser(
        epilog="Use 'hefra profile --help' to trace Runtime execution and render offline reports."
               + ("" if packaged else " Use 'hefra arthas --help' to plan and measure Stage 2 configurations."),
        description=(
            "Run a Python script with the prebuilt Hefra MLIR runtime."
            if packaged
            else "Build Hefra and MLIR before starting a Python script."
        )
    )
    parser.add_argument(
        "--build-only",
        action="store_true",
        help=dev_help or "Build without starting a script",
    )
    parser.add_argument(
        "--dialects",
        help=dev_help or "Comma-separated upstream dialects (default: all; none disables all)",
    )
    parser.add_argument(
        "--passes",
        help=dev_help or "Comma-separated upstream passes (default: all; none disables all)",
    )
    parser.add_argument(
        "--extensions",
        help=dev_help
        or "Comma-separated extension IDs, 'hoisted', 'packaged', 'all', or 'none' (default: default-enabled layers plus the script's own extension)",
    )
    parser.add_argument(
        "--extra-ext",
        action="append",
        default=[],
        help=dev_help or "Extra extension ID(s) to include alongside the default selection (for cross-benchmark profiling)",
    )
    parser.add_argument(
        "script",
        nargs="?",
        type=Path,
        help="Python script to run" if packaged else "Python script to run (required unless --build-only is set)",
    )
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Arguments passed to the Python script")
    args = parser.parse_args(argv)

    if packaged:
        has_build_flags = (
            args.build_only
            or args.dialects is not None
            or args.passes is not None
            or args.extensions is not None
            or bool(args.extra_ext)
        )
        if has_build_flags:
            print(
                "[hefra] Prebuilt Hefra packages cannot rebuild custom C++ profiles; "
                "run without --build-only/--dialects/--passes/--extensions/--extra-ext, "
                "or use an editable source checkout.\n[hefra] Program was not started.",
                file=sys.stderr,
            )
            return 1
        if args.script is None:
            parser.error("Provide a Python script path.")
        script = args.script.resolve()
        if not script.is_file():
            parser.error(f"Python script does not exist: {script}")
        try:
            load_native()
        except (BuildError, RuntimeError, OSError, ValueError) as error:
            print(f"[hefra] Failed to load prebuilt runtime: {error}\n[hefra] Program was not started.", file=sys.stderr)
            return 1
    else:
        if args.script is None and not args.build_only:
            parser.error("Provide a Python script path or pass --build-only.")
        raw_script = args.script
        script = raw_script.resolve() if raw_script is not None else None
        if script is not None and not args.build_only and not script.is_file():
            parser.error(f"Python script does not exist: {script}")
        try:
            from ._build.build import ROOT, build_native
            from ._build.extensions import extension_for_script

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
        except (BuildError, RuntimeError, OSError, ValueError) as error:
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
