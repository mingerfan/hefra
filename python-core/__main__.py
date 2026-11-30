"""Build first, then run the Python demo, a user script, or the native demo."""

import argparse
import os
from pathlib import Path
import runpy
import subprocess
import sys

from .build import BuildError, ROOT, build_native, status
from .extensions import extension_for_script


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Hefra and MLIR before starting a program.")
    parser.add_argument("--build-only", action="store_true", help="Build without starting a program")
    parser.add_argument("--dialects", help="Comma-separated upstream dialects (default: all; none disables all)")
    parser.add_argument("--passes", help="Comma-separated upstream passes (default: all; none disables all)")
    parser.add_argument("--native-demo", action="store_true", help="Run the native demo instead of Python")
    parser.add_argument(
        "--extensions",
        help="Comma-separated extension IDs, 'hoisted', 'all', or 'none' (default: extensions/ plus the script's own extension)",
    )
    parser.add_argument(
        "--extra-ext",
        action="append",
        default=[],
        help="Extra extension ID(s) to include alongside the default selection (for cross-benchmark profiling)",
    )
    parser.add_argument("script", nargs="?", type=Path, help="Python script (default: examples/hello.py)")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Arguments passed to the Python script")
    args = parser.parse_args(argv)
    if args.native_demo and args.script is not None:
        parser.error("--native-demo cannot be combined with a Python script")
    script = None if args.native_demo else (args.script or ROOT / "examples" / "hello.py").resolve()
    if args.script is not None and not args.build_only and not script.is_file():
        parser.error(f"Python script does not exist: {script}")

    try:
        script_extension = (
            None if args.extensions is not None else extension_for_script(script, ROOT)
        )
        executable = build_native(
            dialects=args.dialects,
            passes=args.passes,
            extensions=args.extensions,
            script_extension=script_extension,
            extra_extensions=tuple(args.extra_ext),
        )
    except (BuildError, OSError, ValueError) as error:
        print(f"[hefra] Build failed: {error}\n[hefra] Program was not started.", file=sys.stderr)
        return 1
    status(f"Built executable: {executable}")
    if args.build_only:
        return 0

    if script is not None:
        status(f"Running {script.name}...")
        # Keep the resolved build selection in this process, as the old Python
        # launcher did. The script can import Hefra without a second build.
        previous_argv, previous_path = sys.argv, sys.path
        previous_executable = os.environ.get("HEFRA_EXECUTABLE")
        try:
            sys.argv = [str(script), *args.args]
            sys.path = [str(script.parent), *sys.path]
            os.environ["HEFRA_EXECUTABLE"] = str(executable)
            runpy.run_path(str(script), run_name="__main__")
        finally:
            sys.argv, sys.path = previous_argv, previous_path
            if previous_executable is None:
                os.environ.pop("HEFRA_EXECUTABLE", None)
            else:
                os.environ["HEFRA_EXECUTABLE"] = previous_executable
        return 0

    env = dict(os.environ, HEFRA_EXECUTABLE=str(executable))
    status(f"Running {executable.name}...")
    try:
        code = subprocess.run([str(executable)], env=env).returncode
    except OSError as error:
        print(f"[hefra] Could not start program: {error}", file=sys.stderr)
        return 1
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    raise SystemExit(main())
