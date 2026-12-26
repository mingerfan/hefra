"""Input contracts shared by the exporter, the slot simulator and the runner."""
from __future__ import annotations

import math
from numbers import Real

import numpy as np


def _number(x):
    return isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)


def normalize_bound(bound):
    """Keep Hefra's distinction between a magnitude and a real slot interval."""
    if isinstance(bound, dict):
        if set(bound) == {"real_interval"}:
            bound = bound["real_interval"]
        elif set(bound) == {"max_abs_bound"}:
            bound = bound["max_abs_bound"]
        else:
            raise ValueError(f"invalid input bound {bound!r}")
    if isinstance(bound, (list, tuple)):
        if len(bound) != 2 or not all(map(_number, bound)) or bound[0] > bound[1]:
            raise ValueError(f"expected a finite ordered real_interval, got {bound!r}")
        return [float(x) for x in bound]
    if not _number(bound) or bound < 0:
        raise ValueError(f"input_bound must be finite and nonnegative, got {bound!r}")
    return float(bound)


def input_contracts(count, default, *, input_intervals=None, input_bounds=None):
    if default is not None and (not _number(default) or default <= 0):
        raise ValueError("input_bound must be positive and finite")
    if input_intervals is not None and input_bounds is not None:
        raise ValueError("supply only one of input_intervals and input_bounds")
    spec = input_intervals if input_intervals is not None else input_bounds
    names = [f"x{i}" for i in range(count)]
    result = dict.fromkeys(names, None if default is None else float(default))
    if spec is None:
        return result
    if isinstance(spec, (tuple, list)):
        if count == 1 and len(spec) == 2 and all(map(_number, spec)):
            spec = [spec]
        spec = dict(zip(names, spec, strict=True))
    if not isinstance(spec, dict):
        raise ValueError("expected input bounds keyed by x0, x1, ...")
    seen = set()
    for key, value in spec.items():
        name = f"x{key}" if type(key) is int else key
        if name not in result or name in seen:
            raise ValueError(f"unknown or duplicate input {name!r}")
        seen.add(name)
        result[name] = normalize_bound(value)
        if input_intervals is not None and not isinstance(result[name], list):
            raise ValueError(f"{name} requires a real_interval")
    return result


def endpoints(bound):
    value = normalize_bound(bound)
    return tuple(value) if isinstance(value, list) else (-value, value)


def actual_interval(vec):
    if not np.isrealobj(vec) or not np.isfinite(vec).all() or not vec.size:
        raise ValueError("expected nonempty finite real slots")
    return [float(np.min(vec)), float(np.max(vec))]


def validate_slots(name, vec, bound, *, label="input bound"):
    lo, hi = actual_interval(vec)
    if bound is not None:
        left, right = endpoints(bound)
        if lo < left or hi > right:
            raise ValueError(f"{name} [{lo:g}, {hi:g}] exceeds declared {label} [{left:g}, {right:g}]")
    return max(abs(lo), abs(hi))
