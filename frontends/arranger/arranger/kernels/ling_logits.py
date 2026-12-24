"""Ciphertext logit entry for Ling-3.0-tiny layer 1.

Use a diagonal input or two transposed copies of the logits. The group
top-two sum is an integral of a clipped count, evaluated in parallel with
pairwise expert comparisons. See the Ling report for the approximation domain.
"""

from functools import lru_cache, reduce
from operator import add

import numpy as np
from numpy.polynomial import chebyshev as ch

from .ling_router import (
    _SHAPE,
    MASS,
    SLOTS,
    _bias,
    _broadcast,
    _normalize,
    _product,
    _scales,
    _subset_ranks,
)
from .slots import sum_slots


@lru_cache(None)
def _minimax_odd(d, delta):
    # Remez exchange on [delta,1] in the odd Chebyshev basis, targeting +1.
    n = (d + 1) // 2
    signs = (-1.0) ** np.arange(n + 1)
    nodes = delta + (1 - delta) * np.sin(np.linspace(0, np.pi / 2, n + 1)) ** 2
    for _ in range(50):
        A = np.column_stack([ch.chebvander(nodes, d)[:, 1::2], signs])
        a = np.linalg.solve(A, np.ones(n + 1))
        coef = np.zeros(d + 1)
        coef[1::2] = a[:-1]
        roots = ch.chebroots(ch.chebder(coef))
        roots = np.sort(np.real(roots[np.isreal(roots)]))
        nodes = np.r_[delta, roots[(roots > delta) & (roots < 1)], 1.0]
        assert len(nodes) == n + 1
        values = ch.chebval(nodes, coef)
        if np.ptp(abs(values - 1)) < 2e-12:
            break
    else:
        raise ArithmeticError("odd minimax exchange failed to converge")
    upper = values.max()
    return ch.cheb2poly(coef / upper), values.min() / upper


@lru_cache(None)
def _plan(degrees, gap, *, center=False):
    polys = []
    for d in degrees:
        p, gap = _minimax_odd(d, gap)
        polys.append(p)
    # Monic leading term lets each 7/15 polynomial use three/four layers.
    # Optionally center the final ripple around 1/2 to reduce product bias.
    scale = 1 / (1 + gap) if center else 0.5
    out = []
    for p in reversed(polys):
        d = len(p) - 1
        x = abs(scale * p[-1]) ** (1 / d)
        a = p * scale / (x ** np.arange(d + 1))
        a[-1] = np.sign(a[-1])
        out.append(a.tolist())
        scale = x
    return float(scale), out[::-1], 0.5 * (1 - gap)


def _sign(x, ps, *, first_square=None):
    """Evaluate half-sign with real factors and balanced multiplication.

    A degree-15 odd polynomial is x times one quadratic and three quartics.
    x * 1.0 aligns the linear branch for the physical scale planner.
    """
    for a in ps:
        roots = np.polynomial.polynomial.polyroots(a[1::2])
        (real,) = roots[np.isreal(roots)]
        if first_square is None:
            x2, linear = x * x, x * 1.0
        else:
            x2, linear = first_square, x
            first_square = None
        factors = [linear * (x2 - float(real.real))]
        for root in roots[roots.imag > 0]:
            t = x2 - float(root.real)
            factors.append(t * t + float(root.imag**2))
        assert len(factors) == len(a) // 4
        while len(factors) > 1:
            factors = [u * v for u, v in zip(factors[::2], factors[1::2], strict=True)]
        x = factors[0] if a[-1] > 0 else -factors[0]
    return x


def _join(a, b, k=4):
    return [
        reduce(
            add,
            (
                a[i] * b[r - i]
                for i in range(max(0, r - len(b) + 1), min(len(a), r + 1))
            ),
        )
        for r in range(min(k, len(a) + len(b) - 1))
    ]


def _group(x, p):
    # x= [m,h,n,g,t], invariant except h,t
    rows = []
    for j in range(1, 5):
        v = _sign(x.rotate(256 * j) - x, p)
        rows.append([0.5 - v, 0.5 + v])
        if j < 4:
            r = v.rotate(-256 * j)
            rows.append([0.5 + r, 0.5 - r])
    while len(rows) > 1:
        rows = [_join(x, y) for x, y in zip(rows[::2], rows[1::2])] + (
            [rows[-1]] if len(rows) % 2 else []
        )
    return reduce(add, rows[0])


def _basis(z, d):
    vals = [None, z]
    for k in range(2, d + 1):
        p = vals[k // 2] * vals[(k + 1) // 2]
        vals.append(p + p - (z if k % 2 else 1.0))
    return vals


def pack_logits(logits, *, affine=False, diagonal=False):
    """Pack 2 x 128 logits. Optional affine input is (logit + 2.5) / 9."""
    z = np.asarray(logits, dtype=float)
    if (
        z.shape != (2, 128)
        or not np.isfinite(z).all()
        or z.min() < -11.5
        or z.max() > 6.5
    ):
        raise ValueError("expected finite logits [2,128] in [-11.5,6.5]")
    y = z.reshape(2, 8, 16).T.reshape(128, 2)
    if diagonal:
        if affine:
            raise ValueError("the diagonal entry takes raw logits")
        x = np.zeros((128, 128, 2))
        x[np.arange(128), np.arange(128)] = y
        return [x.ravel()]
    if affine:
        y = (y + 2.5) / 9
    return [
        np.broadcast_to(y[None, :, :], (128, 128, 2)).copy().ravel(),
        np.broadcast_to(y[:, None, :], (128, 128, 2)).copy().ravel(),
    ]


def _split_chebyshev(b, basis, coefficients):
    # Split at T_k using 2 T_k T_i = T_(k+i) + T_(k-i). Only T_1..T_31
    # and powers of two are needed even for degree 511.
    powers = {32: basis[32]}
    for j in (64, 128, 256):
        if j >= len(coefficients):
            break
        x = powers[j // 2] * powers[j // 2]
        powers[j] = x + x - 1

    def evaluate(values):
        if len(values) == 32:
            return reduce(
                add, (basis[k] * b.const(values[k]) for k in range(1, 32))
            ) + b.const(values[0])
        half = len(values) // 2
        lo = [values[0]] + [values[i] - values[-i] for i in range(1, half)]
        hi = [values[half]] + [2 * x for x in values[half + 1 :]]
        return evaluate(lo) + powers[half] * evaluate(hi)

    return evaluate(coefficients)


def _knots(b, basis, bias, n, g, ej, span, cg, cross, split, fine):
    # Integrate indicator counts on 128 public knots in the biased score
    # interval. Transport the comparison points to logit space analytically.
    grid = 2 if fine else 1

    def piece(idx):
        d = 511 if fine else (255 if cross else 127)
        pc = (8 * n + g + (idx + 0.5) / grid) / 128
        skew = 0.7 if cross else 0.0
        weight = 1 + skew * (2 * pc - 1)
        multiplier = float(cg * 0.5 / 128 / grid) if split else 1.0
        factor = (weight * multiplier) ** (1 / 16)
        knot = bias.min() + span * pc * (1 + skew * (pc - 1))
        prob = np.clip(knot - bias[ej], 1e-8, 1 - 1e-8)
        theta = np.arccos(np.clip((np.log(prob / (1 - prob)) + 2.5) / 9, -1, 1))
        alpha = np.pi / (d + 2)

        def coefficient(j):
            # Jackson damping with a quarter of the difference from a lower
            # degree filter added back. Each factor carries 1/16 of the Jacobian.
            kernel = (
                (d + 2 - j) * np.cos(j * alpha) + np.sin(j * alpha) / np.tan(alpha)
            ) / (d + 2)
            a = 2 * alpha
            lower = (
                0
                if j > d // 2
                else (1 - j * a / np.pi) * np.cos(j * a)
                + a / np.pi * np.sin(j * a) / np.tan(a)
            )
            kernel += 0.25 * (kernel - lower)
            return (2 / (np.pi * j)) * np.sin(j * theta) * kernel * factor

        if split:
            step = _split_chebyshev(
                b,
                basis,
                [theta / np.pi * factor] + [coefficient(k) for k in range(1, d + 1)],
            )
        else:
            step = reduce(
                add, (basis[k] * b.const(coefficient(k)) for k in range(1, d + 1))
            ) + b.const(theta / np.pi * factor)
        hist = _product(
            [b.const(factor) - step if cross else 1 - step, step],
            16,
            2048,
            8 if idx == 0 else 2,
        )
        h0, h1 = hist[:2]
        # min(count,2) = 2 - 2 H0 - H1. A common additive term cancels.
        total = sum_slots(b, h0 + h0 + h1, 128, 2)
        return (-total if split else total), hist, weight, multiplier

    total, hist, weight, multiplier = piece(0)
    if fine:
        # Interleave two midpoint grids for the first-stage integral.
        # The reciprocal predictor only needs the first grid.
        total = total + piece(1)[0]
    if split:
        # Only n=g=0 is valid. Delay the projection until the group-set
        # selector so that it can share the existing plaintext mask.
        score = total
        hist = [v * (1 / multiplier) for v in hist]
    else:
        score = total * b.const((8 * n + g == 0) * (-0.5 * cg / 128))
        for j in range(7):
            score = score + score.rotate(-(2 << j))

    # Global top-eight mass is only a reciprocal seed. Use the actual
    # selected weights, without bias, for the subsequent corrections.
    all_groups = _product(hist, 8, 256, 8)
    if cross:
        residual = reduce(
            add, (p * b.const((8 - i) * weight**-7) for i, p in enumerate(all_groups))
        )
    else:
        residual = reduce(add, (p * float(8 - i) for i, p in enumerate(all_groups)))
    scale = _scales(MASS, 6)
    hat = sum_slots(b, residual, 128, 2) * float(-scale * span / 128) + float(
        8 * scale * (bias.min() + span)
    )
    return score, hat


def _cross_groups(b, score, poly, hist, scaled, m, h, n, g, diagnostics, split, fine):
    # For each set S of four groups the exact indicator is the product of
    # the 16 comparisons between S and its complement. Evaluate all 70 sets.
    below, member, rows, weighted = _subset_ranks(
        b, hist, m, h, g, scaled=scaled if split else None
    )
    outcomes = {}
    for j in range(1, 5):
        val = _sign(score - score.rotate(256 * j), poly)
        outcomes[0, j] = 0.5 + val
        if j < 4:
            outcomes[0, 8 - j] = 0.5 - val.rotate(-256 * j)

    def edge(i, j):
        if (i, j) not in outcomes:
            outcomes[i, j] = outcomes[0, (j - i) % 8].rotate(256 * i)
        return outcomes[i, j]

    memo = {}

    def product(values):
        if len(values) == 1:
            return values[0]
        mid = len(values) // 2
        if values not in memo:
            memo[values] = product(values[:mid]) * product(values[mid:])
        return memo[values]

    def selected(row):
        outside = sorted(set(range(8)) - set(row))
        return product(tuple(edge(i, j) for i in row for j in outside))

    controls = [selected(tuple(map(int, row[:4]))) for row in rows]
    valid = (8 * n + g == 0) if split else True
    choose = reduce(
        add, (c * b.const((m == i) & valid) for i, c in enumerate(controls))
    )
    if split:
        for j in range(7):
            choose = choose + choose.rotate(-(2 << j))
    groups = None
    if diagnostics:
        groups = reduce(
            add,
            (
                (c * b.const(h < row[4])).rotate(-int(j) * 256)
                for row, c in zip(rows, controls, strict=True)
                for j in row[:4]
            ),
        )

    def merge(values):
        return sum_slots(b, values * choose, 128, 256)

    if split:
        mask = merge(below * b.const(member))
        if fine:
            live = (m < len(rows)) & (h < rows[m % len(rows), 4])
            # One reciprocal step for small deviations of the total set
            # probability from 1. The weight branch has its own normalization.
            total = sum_slots(b, choose * b.const(live), 128, 256)
            mask = mask * (2 - total)
        return mask, merge(weighted), None, groups
    return (
        merge(below * b.const(member)),
        merge(below * (scaled * b.const(member))),
        merge(below * (scaled * b.const(2.5 * member))),
        groups,
    )


def ling_logits(
    backend,
    candidate,
    opponent=None,
    *,
    bias,
    affine=False,
    cross=False,
    fine=False,
    diagnostics=False,
):
    """Return mask and scaled weights for two tokens, using zero bootstraps.

    Set affine=True only for pack_logits(..., affine=True). The more precise
    cross option uses this affine entry and a 255-degree count expansion.
    With a single diagonal input, the cross method takes raw logits directly.
    fine=True uses two affine inputs, 256 knots and degree 511.
    The outputs are continuous approximations. There is no post-hoc top-k.
    """
    diagonal = opponent is None
    if (
        backend.slots != SLOTS
        or (diagonal and affine)
        or (fine and not affine)
        or (cross and not (affine or diagonal))
    ):
        raise ValueError("expected 32768 slots and compatible logit panels")
    split = diagonal or fine
    cross = cross or split
    b = backend
    bias = _bias(bias)
    m, h, n, g, _ = np.indices(_SHAPE).reshape(5, -1)
    ei, ej = 16 * g + n, 16 * h + m
    if diagonal:
        panel = candidate
        candidate = (sum_slots(b, panel, 128, 256) + 2.5) * (1 / 9)
        opponent = sum_slots(b, panel, 128, 2) * b.const((8 * n + g == 0) / 9)
        for j in range(7):
            opponent = opponent + opponent.rotate(-(2 << j))
        opponent = opponent + 2.5 / 9
    elif not affine:
        candidate = (candidate + 2.5) * (1 / 9)
        opponent = (opponent + 2.5) * (1 / 9)
    ca, aa, _ = _plan((15,) * 4, 0.0005 if cross else 0.00045)
    cg, ag, _ = _plan(
        (15, 15, 15 if cross else 7), 0.003 if cross else 0.004, center=split
    )
    span = 1 + np.ptp(bias) + 0.0001
    # Fold the initial comparison scale into the sigmoid coefficients.
    pa = ch.chebinterpolate(lambda x: 1 / (1 + np.exp(2.5 - 9 * x)), 63)
    v = _basis(opponent, 63 if split else (255 if cross else 127))
    u = _basis(candidate, 63)
    s = reduce(add, (u[k] * float(pa[k]) for k in range(1, 64))) + float(pa[0])
    diff = reduce(
        add, ((v[k] - u[k]) * float(pa[k] * ca / span) for k in range(1, 64))
    ) + b.const((bias[ej] - bias[ei]) * (ca / span))
    loss = _sign(diff, aa) + b.const((ei != ej) * 0.5)
    hist = _product([1 - loss, loss], 16, 2048, 8)
    score, hat = _knots(b, v, bias, n, g, ej, span, cg, cross, split, fine)
    amp = 2.5**0.25 if split else 1.0
    scaled = _normalize(s * (_scales(MASS, 6) * 0.971 * amp), hat, mass=MASS, rounds=6)
    if cross:
        mask, raw, y, groups = _cross_groups(
            b, score, ag, hist, scaled, m, h, n, g, diagnostics, split, fine
        )
    else:
        groups = _group(score, ag)
        valid = _broadcast(b, groups, (g - h) % 8, 8, 256)
        active = [1 + groups * (hist[0] - 1)] + [groups * p for p in hist[1:]]
        below = reduce(add, _product(active, 8, 256, 8))
        mask = valid * below
        raw = (valid * scaled) * below
        y = (valid * (2.5 * scaled)) * below
    denominator = sum_slots(b, raw, 128, 2)
    r = amp - denominator
    if split:
        # d * (a+r) * (a^2+r^2) = 2.5-r^4, r=a-d, a^4=2.5.
        y = (raw * (amp + r)) * (amp * amp + r * r)
    else:
        y = y * (1 + r)
        if affine:
            y = y * (1 + r * r)
    if diagnostics:
        return mask, y, score, groups, denominator
    return mask, y
