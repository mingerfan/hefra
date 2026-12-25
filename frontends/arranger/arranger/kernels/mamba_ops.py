"""CKKS slot-level primitives for Mamba-2 / SSM operators (P1-B).

Covers causal depthwise 1D convolution, strided Kogge-Stone parallel prefix sum
(cumsum) with strict group boundary isolation, Chebyshev softplus approximation,
and sound algebraic clamp elision when polynomial bounds prove safety.
"""

from __future__ import annotations

import numpy as np

from .poly import cheb_eval, cheb_fit


def causal_depthwise_conv1d(
    b,
    x,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    length: int,
    channels: int,
    token_stride: int | None = None,
):
    """Exact CKKS slot lowering of causal depthwise 1D convolution.

    Layout: token `t` in `[0, length)` and channel `c` in `[0, channels)` live at
    slot `t * stride + c` where `stride >= channels`.
    Weight shape is `[channels, 1, K]` (or `[channels, K]`) in PyTorch conv1d
    order where `weight[c, -1]` multiplies `x[t]` and `weight[c, -1 - lag]`
    multiplies `x[t - lag]` with zero padding before `t = 0`.
    """
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim == 3 and w.shape[1] == 1:
        w = w[:, 0, :]
    if w.ndim != 2 or w.shape[0] != channels:
        raise ValueError(f"Expected depthwise weight shape ({channels}, [1,] K), got {weight.shape}")
    k = w.shape[1]
    stride = channels if token_stride is None else int(token_stride)
    if stride < channels or length * stride > b.slots:
        raise ValueError(f"Slots {b.slots} too small for length={length}, stride={stride}, channels={channels}")

    terms = []
    for lag in range(k):
        if lag >= length:
            break
        shifted = x if lag == 0 else x.rotate(-lag * stride)
        mask = np.zeros(b.slots, dtype=np.float64)
        coeff = w[:, k - 1 - lag]
        for t in range(lag, length):
            base = t * stride
            mask[base:base + channels] = coeff
        terms.append(shifted * b.const(mask))

    if not terms:
        out = x * 0.0
    else:
        out = terms[0]
        for term in terms[1:]:
            out = out + term
    if bias is not None:
        bias_arr = np.asarray(bias, dtype=np.float64)
        if bias_arr.shape != (channels,):
            raise ValueError(f"Expected bias shape ({channels},), got {bias_arr.shape}")
        bvec = np.zeros(b.slots, dtype=np.float64)
        for t in range(length):
            base = t * stride
            bvec[base:base + channels] = bias_arr
        out = out + b.const(bvec)
    return out


def prefix_cumsum(
    b,
    x,
    *,
    length: int,
    groups: int = 1,
    elem_stride: int = 1,
    lane_width: int = 1,
    group_stride: int | None = None,
):
    """Exact CKKS Kogge-Stone parallel prefix sum along an axis of `length`.

    Computes `y[g, t, c] = sum_{i=0..t} x[g, i, c]` for `g in [0, groups)`,
    `t in [0, length)`, and `c in [0, lane_width)` packed at slot
    `g * g_stride + t * elem_stride + c`.
    Strict boundary masks prevent any wrap-around or cross-group bleed.
    """
    if length < 1 or groups < 1 or elem_stride < 1 or lane_width < 1 or lane_width > elem_stride:
        raise ValueError("prefix_cumsum requires positive length, groups, elem_stride, and 1 <= lane_width <= elem_stride")
    g_stride = length * elem_stride if group_stride is None else int(group_stride)
    if g_stride < length * elem_stride or groups * g_stride > b.slots:
        raise ValueError(
            f"Slots {b.slots} too small for groups={groups}, length={length}, "
            f"elem_stride={elem_stride}, group_stride={g_stride}"
        )

    cur = x
    step = 1
    while step < length:
        mask = np.zeros(b.slots, dtype=np.float64)
        for g in range(groups):
            base = g * g_stride
            for t in range(step, length):
                pos = base + t * elem_stride
                mask[pos:pos + lane_width] = 1.0
        cur = cur + cur.rotate(-step * elem_stride) * b.const(mask)
        step *= 2
    return cur


def softplus_poly(
    b,
    x,
    *,
    deg: int,
    domain: tuple[float, float],
):
    """Evaluate Chebyshev polynomial approximation of softplus(x) = log(1 + exp(x))."""
    lo, hi = float(domain[0]), float(domain[1])
    if not lo < hi:
        raise ValueError(f"softplus domain requires lo < hi, got {domain}")
    coeffs = cheb_fit("softplus", deg, lo, hi)
    u = x * (2.0 / (hi - lo)) - (hi + lo) / (hi - lo)
    return cheb_eval(b, u, coeffs)


def clamp_or_elide(
    b,
    x,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    certified_bounds: tuple[float, float] | None = None,
    deg: int = 15,
    domain: tuple[float, float] | None = None,
):
    """Algebraically elide clamp when certified bounds prove it is a no-op; else fit Chebyshev clamp."""
    if min_val is not None and max_val is not None and min_val > max_val:
        raise ValueError(f"clamp min={min_val} exceeds max={max_val}")
    if certified_bounds is not None:
        clo, chi = float(certified_bounds[0]), float(certified_bounds[1])
        lower_ok = min_val is None or clo >= float(min_val)
        upper_ok = max_val is None or chi <= float(max_val)
        if lower_ok and upper_ok:
            return x, True
    if domain is None:
        if certified_bounds is None:
            raise ValueError("Active clamp requires an explicit approximation domain")
        domain = certified_bounds
    lo, hi = float(domain[0]), float(domain[1])
    if not lo < hi:
        raise ValueError(f"clamp domain requires lo < hi, got {domain}")

    def _target(u):
        v = ((hi - lo) * u + (hi + lo)) / 2.0
        return np.clip(v, min_val, max_val)

    coeffs = np.polynomial.chebyshev.chebinterpolate(_target, deg)
    u = x * (2.0 / (hi - lo)) - (hi + lo) / (hi - lo)
    return cheb_eval(b, u, coeffs), False
