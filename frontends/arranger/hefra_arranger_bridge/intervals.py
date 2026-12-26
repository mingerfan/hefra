"""Read-only diagnostics for exported Hefra ideal-slot bounds.

This mirrors the scalar intersection and outward per-slot arithmetic of Gate 1A.
It never supplies a proof to the compiler. Past the first failed refresh we
continue with ideal identity semantics solely to locate other problematic sites.
"""
from __future__ import annotations

import ast
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
import json
import math
from pathlib import Path
import re

import numpy as np

from .input_contract import input_contracts, validate_slots


@dataclass(frozen=True)
class _Range:
    lo: float | None
    hi: float
    # None denotes a spatially uniform bound. A missing lower endpoint is a disk.
    slots: tuple | None = None

    @property
    def peak(self):
        return self.hi if self.lo is None else max(-self.lo, self.hi)

    def vectors(self):
        return self.slots if self.slots is not None else (self.lo, self.hi)


_UNKNOWN = _Range(None, math.inf)


def _outward(q, direction):
    try:
        value = float(q)
    except OverflowError:
        return math.inf if q > 0 else -math.inf
    if (direction > 0 and value < q) or (direction < 0 and value > q):
        return math.nextafter(value, direction)
    return value


def _scalar(op, a, b):
    if not math.isfinite(a.peak) or not math.isfinite(b.peak):
        return _UNKNOWN
    add = op in ("add", "sub")
    if a.lo is None or b.lo is None:
        m, n = Fraction(a.peak), Fraction(b.peak)
        return _Range(None, _outward(m + n if add else m * n, math.inf))
    x, y, u, v = map(Fraction, (a.lo, a.hi, b.lo, b.hi))
    if add:
        low, high = (x - v, y - u) if op == "sub" else (x + u, y + v)
    elif op == "square":
        low = 0 if x <= 0 <= y else min(x*x, y*y)
        high = max(x*x, y*y)
    else:
        corners = x*u, x*v, y*u, y*v
        low, high = min(corners), max(corners)
    return _Range(_outward(low, -math.inf), _outward(high, math.inf))


def _binary(op, a, b):
    scalar = _scalar(op, a, b)
    if scalar is _UNKNOWN or (a.slots is None and b.slots is None):
        return scalar
    add = op in ("add", "sub")

    def outward(x, y, direction):
        z = np.add(x, y) if add else np.multiply(x, y)
        move = (x != 0) & (y != 0)
        if add:
            move &= x != -y
        return np.nextafter(z, direction, out=z, where=move)

    def magnitude(lo, hi):
        return hi if lo is None else np.maximum(-lo, hi)

    x, y = a.vectors()
    u, v = b.vectors()
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            if scalar.lo is None:
                high = outward(magnitude(x, y), magnitude(u, v), math.inf)
                return _Range(None, min(scalar.hi, float(high.max())), (None, high))
            if add:
                if op == "sub":
                    u, v = -v, -u
                low, high = outward(x, u, -math.inf), outward(y, v, math.inf)
            elif op == "square":
                near, far = np.maximum(0., np.maximum(x, -y)), magnitude(x, y)
                low = outward(near, near, -math.inf)
                high = outward(far, far, math.inf)
            else:
                # A literal vector has identical lower and upper endpoints.
                pairs = product((x,) if x is y else (x, y), (u,) if u is v else (u, v))
                l, r = next(pairs)
                low, high = outward(l, r, -math.inf), outward(l, r, math.inf)
                for l, r in pairs:
                    np.minimum(low, outward(l, r, -math.inf), out=low)
                    np.maximum(high, outward(l, r, math.inf), out=high)
    except FloatingPointError:
        return _UNKNOWN
    return _Range(max(scalar.lo, float(low.min())), min(scalar.hi, float(high.max())), (low, high))


def _transfer(op, a, b, step, real, same):
    if op == "sub" and same:
        return _Range(0., 0.)
    if op in ("square", "mul", "add", "sub"):
        return _binary(op, a, a if op == "square" else b)
    if op == "bootstrap" and real and a.lo is None:
        return _Range(-a.hi, a.hi, None if a.slots is None else (-a.slots[1], a.slots[1]))
    if op == "neg" and a.lo is not None:
        return _Range(-a.hi, -a.lo, None if a.slots is None else (-a.slots[1], -a.slots[0]))
    if op == "rotate" and a.slots is not None:
        return _Range(a.lo, a.hi, tuple(None if z is None else np.roll(z, -step) for z in a.slots))
    if op in ("neg", "rotate", "relin", "bootstrap", "conjugate", "mod_drop", "rescale_next"):
        return a
    raise ValueError(f"unsupported operation {op}")


def _instructions(module, name):
    """Parse generated calls without executing the exported Python module."""
    fn, = (n for n in ast.parse(module.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == name)
    inline, ops = set(), []
    for stmt in fn.body:
        if isinstance(stmt, ast.Return):
            break
        call = stmt.value
        v = stmt.targets[0].id
        kind = call.func.attr
        if kind == "const_raw":
            if not re.fullmatch(r"k[0-9]+", v) or ast.literal_eval(call.args[0]) != v:
                raise ValueError("unexpected generated constant")
            if any(k.arg == "data" for k in call.keywords):
                inline.add(v)
            continue
        args = []
        for node in call.args:
            if isinstance(node, ast.Call) and node.func.attr == "encode":
                node = node.args[0]
            if isinstance(node, ast.Name):
                args.append(node.id)
        step = ast.literal_eval(call.args[1]) if kind == "rotate" else None
        real = any(k.arg == "real_projection" and ast.literal_eval(k.value) for k in call.keywords)
        ops.append((v, kind, tuple(args), step, real))
    return inline, ops


def _observe(op, a, b, step):
    if op == "rotate":
        return np.roll(a, -step, axis=-1)
    if op == "neg":
        return -a
    if op == "square":
        return a*a
    if op == "mul":
        return a*b
    if op == "add":
        return a+b
    if op == "sub":
        return a-b
    return a


def _finite(value):
    return float(value) if math.isfinite(value) else None


def diagnose(root, *, function=None, samples=None, first_only=False, static=True):
    """Return ideal bounds and optional peaks for batches of already packed slots.

    samples maps a port name to (batch, slots). First-only probes stop at the
    first bootstrap. Null bounds indicate unbounded/overflow, never a pass.
    """
    root = Path(root)
    m = json.loads((root / "layout_manifest.json").read_text())
    fn, = (f for f in m["functions"] if function is None or f["name"] == function)
    inline, instructions = _instructions(root / m["module_file"], fn["name"])
    source = m.get("metadata", {}).get("source_map", [])
    starts = [item["start"] for item in source]
    bounds = input_contracts(m["total_inputs"], m["input_bound"], input_bounds=m.get("input_bounds"))
    env, points, uses = {}, {}, Counter(k for _, _, args, _, _ in instructions for k in args)
    batch = None
    for i in fn["input_indices"]:
        key = f"x{i}"
        b = bounds[key]
        env[key] = _Range(*b) if isinstance(b, list) else _Range(None, b)
        if samples is not None:
            values = np.asarray(samples[key])
            if values.ndim != 2 or values.shape[1] != m["slots"] or batch not in (None, len(values)):
                raise ValueError("expected (batch, slots) packed inputs")
            validate_slots(key, values, b)
            batch = len(values)
            points[key] = np.asarray(values, dtype=np.float64)
    report = {"function": fn["name"], "first_above_unit": None, "first_unbounded": None,
              "input_bounds": bounds, "inline_count": len(inline), "first_abs_ge_1e8": None,
              "analysis": "ideal slots; identity continuation after a rejected bootstrap",
              "first_boot_failure": None, "bootstraps": [], "layers": []}
    layers = {}
    for vid, kind, args, step, real in instructions:
        op = kind.removesuffix("_plain")
        x, z = args[0], args[-1]
        if kind.endswith("_plain") and z not in env:
            if not re.fullmatch(r"k[0-9]+", z):
                raise ValueError("invalid constant identifier")
            if z in inline or samples is not None:
                data = np.fromfile(root / "weights" / f"{z}.f64", dtype="<f8")
                if data.shape != (m["slots"],) or not np.isfinite(data).all():
                    raise ValueError(f"invalid slot vector {z}")
                if samples is not None:
                    points[z] = data
                if static and z in inline:
                    lo, hi = float(data.min()), float(data.max())
                    env[z] = _Range(lo, hi, (data, data) if lo != hi else None)
            env.setdefault(z, _UNKNOWN)
        if samples is not None:
            with np.errstate(all="ignore"):
                points[vid] = _observe(op, points[x], points[z], step)
        if static:
            y = env[vid] = _transfer(op, env[x], env[z], step, real, x == z)
            origin = bisect_right(starts, int(re.match(r"v(\d+)", vid)[1])) - 1
            site = dict(ssa=vid, op=kind, source=source[origin] if origin >= 0 else None,
                        upper_abs=_finite(y.peak), lo=_finite(y.lo) if y.lo is not None else None, hi=_finite(y.hi))
            if y.peak > 1 and report["first_above_unit"] is None:
                report["first_above_unit"] = site
            if y.peak >= 1e8 and report["first_abs_ge_1e8"] is None:
                report["first_abs_ge_1e8"] = site
            if not math.isfinite(y.peak) and report["first_unbounded"] is None:
                report["first_unbounded"] = site
            layers[origin] = site
        if op == "bootstrap":
            site = dict(ssa=vid, operand=x)
            if static:
                a = env[x]
                site.update(source=source[origin] if origin >= 0 else None, upper_abs=_finite(a.peak),
                            in_domain=a.peak <= 1.0, lo=_finite(a.lo) if a.lo is not None else None, hi=_finite(a.hi))
                if a.peak > 1 and report["first_boot_failure"] is None:
                    report["first_boot_failure"] = site
            if samples is not None:
                site["sample_abs"] = [_finite(v) for v in np.max(np.abs(points[x]), axis=1)]
            report["bootstraps"].append(site)
            if first_only:
                break
        for key in args:
            uses[key] -= 1
            if not uses[key]:
                env.pop(key, None)
                points.pop(key, None)
    report["layers"] = list(layers.values())
    return report


def main():
    """Read an export and optionally replay packed inputs without importing it."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--function")
    parser.add_argument("--samples", type=Path, help="NPZ of x0, x1, ... with one or more rows of slots")
    parser.add_argument("--first-only", action="store_true")
    args = parser.parse_args()
    samples = None
    if args.samples is not None:
        with np.load(args.samples, allow_pickle=False) as data:
            samples = {key: np.atleast_2d(data[key]) for key in data.files}
    report = diagnose(args.root, function=args.function, samples=samples, first_only=args.first_only)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
