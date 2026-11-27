#!/usr/bin/env python3
"""Optional dependency-only entry point; run.py performs this automatically."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from hefra.build import BuildError, build_dependencies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        build_dependencies(args.jobs)
    except (BuildError, OSError, ValueError) as error:
        parser.exit(1, f"[hefra] ERROR: {error}\n")


if __name__ == "__main__":
    main()
