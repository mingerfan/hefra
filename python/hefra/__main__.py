"""Pure Python development entry point: build first, then execute the demo."""

import argparse
from pathlib import Path
import runpy
import sys

from .build import BuildError, ROOT, load_native, require_checkout, status


def main() -> int:
    parser = argparse.ArgumentParser(description="Incrementally build MLIR, then run a Python program.")
    parser.add_argument("--build-only", action="store_true", help="Build and validate without running a program")
    parser.add_argument("script", nargs="?", default=str(ROOT / "examples" / "hello.py"))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        require_checkout()
        script = Path(args.script).resolve()
        if not args.build_only and not script.is_file():
            parser.error(f"Python program does not exist: {script}")
        load_native()
    except (BuildError, OSError, ValueError, ImportError) as error:
        print(f"[hefra] ERROR: {error}", file=sys.stderr, flush=True)
        print("[hefra] Program was not started.", file=sys.stderr, flush=True)
        return 1
    if args.build_only:
        return 0
    status(f"Running {script.name}...")
    sys.argv = [str(script), *args.args]
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
