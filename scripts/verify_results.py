#!/usr/bin/env python3
"""Minimal standalone result verifier for Hefra outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

HEX_CHARS = frozenset("0123456789abcdefABCDEF")


class IncomparableError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise IncomparableError(message)


def _check_identity(ref_id: str | None, got_id: str | None) -> bool:
    if ref_id is None and got_id is None:
        return False
    if ref_id is None or got_id is None:
        raise IncomparableError("both --ref-id and --got-id must be provided")
    if not ref_id.strip() or not got_id.strip():
        raise IncomparableError("--ref-id and --got-id must be non-empty")
    if ref_id != got_id:
        raise IncomparableError(f"identity mismatch: ref={ref_id!r} got={got_id!r}")
    return True


def _read_file(path_str: str, expected_sha: str | None, label: str) -> bytes:
    if expected_sha is not None and (len(expected_sha) != 64 or not set(expected_sha) <= HEX_CHARS):
        raise IncomparableError(f"invalid --{label}-sha256: expected 64 hex chars")
    try:
        data = Path(path_str).read_bytes()
    except (OSError, ValueError) as exc:
        raise IncomparableError(f"cannot read {label} file {path_str!r}: {exc}") from exc
    if expected_sha is not None:
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected_sha.lower():
            raise IncomparableError(f"{label} sha256 mismatch: expected {expected_sha.lower()}, got {actual}")
    return data


def _parse_real(value: object, label: str, idx: int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise IncomparableError(f"{label}[{idx}] must be a finite real number")
    try:
        num = float(value)
    except OverflowError as exc:
        raise IncomparableError(f"{label}[{idx}] overflows float") from exc
    if not math.isfinite(num):
        raise IncomparableError(f"{label}[{idx}] is not finite")
    return num


def _load_numeric(raw_bytes: bytes, label: str) -> list[complex]:
    def _reject(token: str) -> None:
        raise IncomparableError(f"non-finite JSON constant: {token}")
    try:
        data = json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise IncomparableError(f"invalid JSON in {label}: {exc}") from exc
    if not isinstance(data, list) or not data:
        raise IncomparableError(f"{label} must be a non-empty 1D JSON array")
    values: list[complex] = []
    for idx, item in enumerate(data):
        if isinstance(item, list):
            if len(item) != 2:
                raise IncomparableError(f"{label}[{idx}] complex entry must be [real, imag]")
            values.append(complex(_parse_real(item[0], label, idx), _parse_real(item[1], label, idx)))
        else:
            values.append(complex(_parse_real(item, label, idx), 0.0))
    return values


def _compare_raw(ref_bytes: bytes, got_bytes: bytes, args: argparse.Namespace) -> tuple[int, str]:
    total_words = args.components * args.limbs * args.n
    expected = total_words * (args.bits // 8)
    for label, buf in (("ref", ref_bytes), ("got", got_bytes)):
        if len(buf) != expected:
            raise IncomparableError(f"{label} size mismatch: expected {expected} bytes, got {len(buf)}")
    if ref_bytes == got_bytes:
        return 0, f"MATCH raw: {total_words} words ({expected} bytes)"
    fmt = "<I" if args.bits == 32 else "<Q"
    hex_w = args.bits // 4
    pairs = zip(struct.iter_unpack(fmt, ref_bytes), struct.iter_unpack(fmt, got_bytes))
    for idx, ((rv,), (gv,)) in enumerate(pairs):
        if rv != gv:
            j, rem = idx % args.n, idx // args.n
            limb, comp = rem % args.limbs, rem // args.limbs
            return 1, (
                f"FAIL raw: first diff at component={comp} limb={limb} j={j} "
                f"ref={rv} (0x{rv:0{hex_w}x}) got={gv} (0x{gv:0{hex_w}x})"
            )
    raise IncomparableError("unexpected raw comparison state")


def _compare_numeric(ref_bytes: bytes, got_bytes: bytes, args: argparse.Namespace) -> tuple[int, str]:
    ref_vals = _load_numeric(ref_bytes, "ref")
    got_vals = _load_numeric(got_bytes, "got")
    if len(ref_vals) != len(got_vals):
        raise IncomparableError(f"length mismatch: ref={len(ref_vals)} got={len(got_vals)}")
    if args.count is not None and len(ref_vals) != args.count:
        raise IncomparableError(f"count mismatch: expected {args.count}, got {len(ref_vals)}")
    max_err, max_idx = -1.0, 0
    for idx, (rv, gv) in enumerate(zip(ref_vals, got_vals)):
        err = math.hypot(gv.real - rv.real, gv.imag - rv.imag)
        if err > max_err:
            max_err, max_idx = err, idx
    if max_err <= args.atol:
        return 0, f"MATCH numeric: count={len(ref_vals)} max_err={max_err} at index={max_idx} atol={args.atol}"
    rv, gv = ref_vals[max_idx], got_vals[max_idx]
    r_txt = f"{rv.real}" if rv.imag == 0.0 else f"[{rv.real}, {rv.imag}]"
    g_txt = f"{gv.real}" if gv.imag == 0.0 else f"[{gv.real}, {gv.imag}]"
    return 1, (
        f"FAIL numeric: count={len(ref_vals)} max_err={max_err} at index={max_idx} "
        f"ref={r_txt} got={g_txt} atol={args.atol}"
    )


def _build_parser() -> _Parser:
    parser = _Parser(prog="verify_results.py", description="Minimal Hefra result verifier")
    subs = parser.add_subparsers(dest="mode", required=True)
    raw = subs.add_parser("raw", help="Bit-exact raw [component][limb][j] check")
    num = subs.add_parser("numeric", help="Numeric complex JSON array check")
    for sub in (raw, num):
        for arg in ("ref", "got", "--ref-id", "--got-id", "--ref-sha256", "--got-sha256"):
            sub.add_argument(arg)
    raw.add_argument("--bits", type=int, choices=(32, 64), required=True)
    for flag in ("--n", "--limbs", "--components"):
        raw.add_argument(flag, type=int, required=True)
    num.add_argument("--atol", type=float, required=True)
    num.add_argument("--count", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = _build_parser().parse_args(argv)
        id_verified = _check_identity(args.ref_id, args.got_id)
        if args.mode == "raw" and (args.n <= 0 or args.limbs <= 0 or args.components <= 0):
            raise IncomparableError("--n, --limbs, and --components must be positive")
        if args.mode == "numeric":
            if not math.isfinite(args.atol) or args.atol < 0.0:
                raise IncomparableError("--atol must be finite and non-negative")
            if args.count is not None and args.count <= 0:
                raise IncomparableError("--count must be positive")
        ref_bytes = _read_file(args.ref, args.ref_sha256, "ref")
        got_bytes = _read_file(args.got, args.got_sha256, "got")
        fn = _compare_raw if args.mode == "raw" else _compare_numeric
        code, msg = fn(ref_bytes, got_bytes, args)
    except IncomparableError as exc:
        print(f"INCOMPARABLE: {exc}")
        return 2
    except Exception as exc:
        print(f"INCOMPARABLE: unexpected error: {exc}")
        return 2
    print(msg if id_verified else f"{msg} [identity unverified]")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
