#!/usr/bin/env python3
"""Enforce Hefra's multi-agent merge gate (path allowlists, L1 coexistence, regressions)."""

import argparse
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
_VALID_TARGET = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_HOIST_ALLOWED_ROOTS = frozenset({"extensions", "benchmarks", "tests"})


def parse_git_name_status_z(payload: bytes) -> list[str]:
    """Parse `git diff --name-status -M -z` output, including BOTH endpoints of renames/copies."""
    tokens = [part.decode("utf-8", errors="surrogateescape") for part in payload.split(b"\x00")]
    if tokens and tokens[-1] == "":
        tokens.pop()
    paths: list[str] = []
    i = 0
    while i < len(tokens):
        status = tokens[i]
        i += 1
        if not status:
            continue
        code = status[0]
        if code in ("R", "C"):
            if i + 1 >= len(tokens):
                raise ValueError(f"Malformed git rename/copy record for status {status!r}")
            paths.append(tokens[i])
            paths.append(tokens[i + 1])
            i += 2
        else:
            if i >= len(tokens):
                raise ValueError(f"Malformed git diff record for status {status!r}")
            paths.append(tokens[i])
            i += 1
    return list(dict.fromkeys(paths))


def collect_git_changed_paths(repo_root: Path, base_ref: str, *, include_working_tree: bool = False) -> list[str]:
    diff_range = [base_ref] if include_working_tree else [f"{base_ref}...HEAD"]
    diff = subprocess.run(
        ["git", "diff", "--name-status", "-M", "-z", *diff_range],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    if diff.returncode != 0:
        raise RuntimeError(f"git diff failed (exit {diff.returncode}): {diff.stderr.decode('utf-8', 'replace').strip()}")
    paths = parse_git_name_status_z(diff.stdout)
    if include_working_tree:
        untracked = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard", "-z"],
            cwd=repo_root,
            capture_output=True,
            check=False,
        )
        if untracked.returncode != 0:
            raise RuntimeError(f"git ls-files failed (exit {untracked.returncode})")
        for entry in untracked.stdout.split(b"\x00"):
            if entry:
                paths.append(entry.decode("utf-8", errors="surrogateescape"))
    return list(dict.fromkeys(paths))


def _parse_repo_posix_path(raw: str) -> PurePosixPath | None:
    """Parse a Git repo-relative POSIX path without treating literal '\\' as a separator."""
    if not raw or "\\" in raw or "\x00" in raw or "\n" in raw or "\r" in raw:
        return None
    raw_parts = raw.split("/")
    if any(part in ("", ".", "..") for part in raw_parts):
        return None
    path = PurePosixPath(raw)
    if path.is_absolute() or not path.parts:
        return None
    return path


def validate_paths_for_role(
    paths: list[str],
    *,
    role: str,
    target: str | None = None,
) -> list[str]:
    """Validate changed repo-relative paths against the agent role's write boundary."""
    errors: list[str] = []
    if role == "benchmark":
        if not target or not _VALID_TARGET.fullmatch(target):
            raise ValueError(f"Benchmark role requires a valid --target name, got {target!r}")
        allowed_prefix = ("benchmarks", target)
        for raw in paths:
            normalized = _parse_repo_posix_path(raw)
            if normalized is None:
                errors.append(f"Invalid path in diff: {raw!r}")
                continue
            if normalized.parts[:2] != allowed_prefix or len(normalized.parts) < 3:
                errors.append(
                    f"Benchmark agent for '{target}' may only modify 'benchmarks/{target}/', "
                    f"but touched: {raw}"
                )
    elif role == "arthas":
        # Arthas writes only its own opt-in slot directory (python-core/layers.py:
        # default_enabled=False, packaged=False). Both controller and service are maintained code.
        if not target or not _VALID_TARGET.fullmatch(target) or target.lower() in {"plan_server", "planner"}:
            raise ValueError(f"Arthas role requires a valid slot --target name, got {target!r}")
        for raw in paths:
            normalized = _parse_repo_posix_path(raw)
            if normalized is None:
                errors.append(f"Invalid path in diff: {raw!r}")
                continue
            if normalized.parts[:2] != ("arthas", target) or len(normalized.parts) < 3:
                errors.append(
                    f"Arthas slot '{target}' may only modify 'arthas/{target}/', but touched: {raw}"
                )
    elif role == "hoist":
        for raw in paths:
            normalized = _parse_repo_posix_path(raw)
            if normalized is None:
                errors.append(f"Invalid path in diff: {raw!r}")
                continue
            if normalized.parts[0] not in _HOIST_ALLOWED_ROOTS:
                errors.append(
                    f"Hoist agent may only modify extensions/, benchmarks/, or tests/, "
                    f"but touched forbidden L0/root path: {raw}"
                )
    else:
        raise ValueError(f"Unsupported role: {role!r}")
    return errors


def affected_benchmarks(paths: list[str], *, repo_root: Path | None = None) -> list[str]:
    """Return benchmarks touched in ``paths``, plus ALL benchmarks when L1 extensions/ changed."""
    found: list[str] = []
    extensions_changed = False
    for raw in paths:
        normalized = _parse_repo_posix_path(raw)
        if normalized is None:
            continue
        if normalized.parts[0] == "extensions":
            extensions_changed = True
        elif len(normalized.parts) >= 3 and normalized.parts[0] == "benchmarks" and _VALID_TARGET.fullmatch(normalized.parts[1]):
            found.append(normalized.parts[1])

    if extensions_changed and repo_root is not None:
        # L1 hoisted extensions are loaded by every benchmark; regress all benchmarks when L1 changes.
        benchmarks_dir = repo_root / "benchmarks"
        if benchmarks_dir.is_dir():
            for child in sorted(benchmarks_dir.iterdir()):
                if child.is_dir() and not child.is_symlink() and _VALID_TARGET.fullmatch(child.name):
                    found.append(child.name)
    return list(dict.fromkeys(found))


def _run_step(label: str, cmd: list[str], cwd: Path) -> None:
    print(f"[merge-gate] {label}", flush=True)
    result = subprocess.run(cmd, cwd=cwd)
    if result.returncode != 0:
        raise RuntimeError(f"{label} failed (exit {result.returncode}).")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True, choices=("benchmark", "hoist", "arthas"))
    parser.add_argument("--target", help="Benchmark name (--role benchmark) or Arthas slot name (--role arthas)")
    parser.add_argument("--base-ref", default="HEAD", help="Git ref to diff against (default: HEAD)")
    parser.add_argument(
        "--working-tree",
        action="store_true",
        help="Diff working tree + untracked files against --base-ref instead of base...HEAD",
    )
    parser.add_argument(
        "--changed-file",
        action="append",
        default=[],
        help="Explicitly provide changed repo-relative path(s) instead of invoking git diff",
    )
    parser.add_argument(
        "--paths-only",
        action="store_true",
        help="Check only path boundaries without running builds or tests",
    )
    parser.add_argument(
        "--run-benchmarks",
        action="store_true",
        help="Also execute run.py for target/affected benchmarks during regression verification",
    )
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    try:
        paths = (
            list(args.changed_file)
            if args.changed_file
            else collect_git_changed_paths(repo_root, args.base_ref, include_working_tree=args.working_tree)
        )
        violations = validate_paths_for_role(paths, role=args.role, target=args.target)
    except (ValueError, RuntimeError) as error:
        print(f"[merge-gate] Error: {error}", file=sys.stderr)
        return 1

    if violations:
        print("[merge-gate] Path boundary check FAILED:", file=sys.stderr)
        for item in violations:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print(f"[merge-gate] Path boundary check passed ({len(paths)} changed paths).", flush=True)

    if args.paths_only:
        return 0

    python = sys.executable
    try:
        _run_step(
            "Running unit tests",
            [python, "-B", "-m", "unittest", "discover", "-s", "tests"],
            repo_root,
        )
        _run_step(
            "Verifying L1 hoisted extensions coexistence build",
            [python, "-B", "-m", "hefra", "--extensions", "hoisted", "--build-only"],
            repo_root,
        )
        if args.role == "arthas":
            slot = repo_root / "arthas" / args.target
            if slot.is_dir() and (any(slot.glob("*.cpp")) or (slot / "hefra_ext.py").is_file()):
                _run_step(
                    f"Building default profile + arthas/{args.target}",
                    [python, "-B", "-m", "hefra", "--extra-ext", f"arthas/{args.target}", "--build-only"],
                    repo_root,
                )
            print("[merge-gate] All checks passed.", flush=True)
            return 0
        bench_targets = (
            [args.target]
            if args.role == "benchmark"
            else affected_benchmarks(paths, repo_root=repo_root)
        )
        for bench in bench_targets:
            bench_dir = repo_root / "benchmarks" / bench
            if not bench_dir.is_dir():
                continue
            run_py = bench_dir / "run.py"
            if args.run_benchmarks and run_py.is_file():
                _run_step(
                    f"Running benchmark regression: benchmarks/{bench}/run.py",
                    [python, "-B", "-m", "hefra", str(run_py)],
                    repo_root,
                )
            else:
                from hefra._build.extensions import list_extension_candidates

                candidates = list_extension_candidates(repo_root, layers=("benchmarks",))
                if f"benchmarks/{bench}" in candidates:
                    _run_step(
                        f"Building L1 + benchmarks/{bench}",
                        [
                            python, "-B", "-m", "hefra",
                            "--extensions", "hoisted",
                            "--extra-ext", f"benchmarks/{bench}",
                            "--build-only",
                        ],
                        repo_root,
                    )
    except RuntimeError as error:
        print(f"[merge-gate] {error}", file=sys.stderr)
        return 1

    print("[merge-gate] All checks passed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
