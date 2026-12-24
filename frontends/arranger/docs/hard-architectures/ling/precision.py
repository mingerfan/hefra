"""High-precision logit controls for exported simulation and Q43 planning."""

from functools import lru_cache, reduce
from operator import add

import numpy as np
from arranger.kernels.ling_logits import _basis, _plan, _sign
from arranger.kernels.ling_router import (
    _SHAPE,
    MASS,
    _broadcast,
    _normalize,
    _product,
    _scales,
)
from arranger.kernels.slots import sum_slots
from numpy.polynomial import chebyshev as ch


@lru_cache(None)
def blocks(degrees, gap, width):
    pieces = []
    for i in range(0, len(degrees), width):
        scale, ps, err = _plan(degrees[i : i + width], gap)
        pieces.append((scale * (2 if i else 1), ps))
        gap = 1 - 2 * err
    return pieces


def precise(
    b,
    a,
    z,
    *,
    bias,
    degrees=(15, 7) * 3,
    gap=0.00006,
    refresh=False,
    fused=False,
    short=False,
    square=False,
    diagnostics=False,
):
    """Cut the score and comparison branches independently before joining.

    A marked value has its full real range measured in a diagnostic export.
    """
    mark = []

    def cut(v):
        if refresh:
            v = v.bootstrap()
            mark.append(v)
        return v

    m, h, n, g, _ = np.indices(_SHAPE).reshape(5, -1)
    ei, ej = 16 * g + n, 16 * h + m
    span = 1.061
    ds = 63
    pa = ch.chebinterpolate(lambda x: 1 / (1 + np.exp(2.5 - 9 * x)), ds)
    v = _basis((z + 2.5) * (1 / 9), ds)
    u = _basis((a + 2.5) * (1 / 9), ds)
    s = reduce(add, (u[k] * float(pa[k]) for k in range(1, ds + 1))) + float(pa[0])
    diff = reduce(
        add, ((v[k] - u[k]) * float(pa[k] / span) for k in range(1, ds + 1))
    ) + b.const((bias[ej] - bias[ei]) / span)
    if fused:
        # The self-comparison difference vanishes. Keep s in those slots
        # during the first refresh and project it with the required scale.
        panel = cut(diff + s * b.const(ei == ej))

        def recover(scale):
            return sum_slots(b, panel * b.const(scale * (ei == ej)), 128, 256)

        s = recover(1.0)
        diff = panel
    else:
        s = cut(s)
        diff = cut(diff)

    for i, (scale, poly) in enumerate(
        blocks(degrees, gap, 2 if refresh else len(degrees))
    ):
        multiplier = b.const((ei != ej) * scale) if fused and i == 0 else scale
        diff = cut(_sign(diff * multiplier, poly))
    loss = diff + b.const((ei != ej) * 0.5)
    h0, h1 = _product([1 - loss, loss], 16, 2048, 2)
    own = (s + b.const(bias[ei])) * b.const(0.25 * (h == g))
    q = sum_slots(b, (h0 + h1) * own, 128, 16)
    if not square:
        q = cut(q)
    # Compare opponent groups h with m%8 in a single panel.
    # First scale folds into the plaintext projection at a fresh input.
    ps = (
        blocks((7, 15) * 3 + (7,), 8e-6, 2)
        if short
        else blocks(degrees, gap, 2 if refresh else len(degrees))
    )
    if square:
        ps = blocks((15, 15, 7, 15, 7, 15, 7), gap, 2)
    initial = 1.0 if square else ps[0][0]

    def projected(which):
        offset = (which - g) % 8
        v = [q.rotate(j * 2) for j in range(4)]
        return reduce(
            add,
            (
                reduce(
                    add,
                    (
                        x
                        * b.const(
                            np.roll((offset == i + j) * (2 / span * initial), 2 * i)
                        )
                        for j, x in enumerate(v)
                    ),
                ).rotate(i * 2)
                for i in (0, 4)
            ),
        )

    delta = projected(m) - projected(h)
    if square:
        # m and m+8 carry the same group difference. Use the second copy
        # for the square, leaving 3 + 4 CC levels for the next pair of P15s.
        both = cut(delta * b.const(m < 8) + (delta * delta) * b.const(m >= 8))
        scale = ps[0][0]
        x = both * b.const((m < 8) * scale)
        x2 = both * b.const((m >= 8) * scale**2)
        x = x + x.rotate(16384)
        x2 = x2 + x2.rotate(16384)
        gl = cut(_sign(x, ps[0][1], first_square=x2))
    else:
        gl = cut(_sign(delta, ps[0][1]))
    for i, (scale, poly) in enumerate(ps[1:], 1):
        gl = _sign(gl * scale, poly)
        if not (short and i == len(ps) - 1):
            gl = cut(gl)
    gl = gl + b.const((m % 8 != h) * 0.5)
    G = reduce(add, _product([1 - gl, gl], 8, 2048, 4))
    valid = _broadcast(b, G, (g - h) % 8, 8, 256)
    if fused:
        # Replace the self factor [1, 0] by [G, 0]. This absorbs candidate
        # eligibility into the histogram without changing other losses.
        own = b.const(ei == ej)
        active = cut(G * (loss - own) + own - 0.5) + 0.5
        counts = _product([1 - active, active * b.const(ei != ej)], 128, 256, 8)
        mask = cut(reduce(add, counts) - 0.5) + 0.5
        scale = _scales(MASS, 6)
        raw = mask * recover(scale)
        y = _normalize(
            mask * recover(2.5 * scale), sum_slots(b, raw, 128, 2), mass=MASS, rounds=6
        )
    else:
        active = G * loss
        if refresh:
            r = cut(active * 0.5)
            active = r + r
        below = reduce(add, _product([1 - active, active], 128, 256, 8))
        if refresh:
            r = cut(below - 0.5)
            below = r + 0.5
        mask = valid * below
        raw = cut(mask * (s * _scales(MASS, 6)))
        denom = sum_slots(b, raw, 128, 2)
        y = _normalize(raw * 2.5, denom, mass=MASS, rounds=6)
    if diagnostics:
        first = sum_slots(b, (h0 + h1) * b.const(h == g), 8, 256)
        return mask, y, first, valid, *mark
    return mask, y


def pack_batch(logits):
    return [logits.astype(float).reshape(256, 8, 16).transpose(2, 1, 0).ravel()]


def unpack_batch(x):
    return x.reshape(16, 8, 256).transpose(2, 1, 0).reshape(256, 128)


def batch(b, logits, *, bias, degrees=(15,) * 6, gap=5e-6, diagnostics=False):
    """Match the original 256-token layout, sharing the 64 offset comparisons."""
    from arranger.kernels.ling_logits import _join

    span = 1.061
    width = 256
    coeffs = ch.chebinterpolate(lambda x: 1 / (1 + np.exp(2.5 - 9 * x)), 63)
    basis = _basis((logits + 2.5) * (1 / 9), 63)
    s = reduce(add, (basis[k] * float(coeffs[k]) for k in range(1, 64))) + float(
        coeffs[0]
    )
    u = s + b.const(np.repeat(bias.reshape(8, 16).T.ravel(), width))
    scale, ps, _ = _plan(degrees, gap)

    def contests(x, size, span):
        a = x * (scale / span)
        losses = {}
        for j in range(1, size // 2 + 1):
            d = _sign(a.rotate(j * width) - a, ps)
            losses[j] = 0.5 + d
            if j < size // 2:
                losses[size - j] = 0.5 - d.rotate(-j * width)
        return losses

    def ranks(losses, k):
        rows = [[1 - p, p] for p in losses]
        while len(rows) > 1:
            rows = [_join(a, c, k) for a, c in zip(rows[::2], rows[1::2])] + (
                [rows[-1]] if len(rows) % 2 else []
            )
        return reduce(add, rows[0])

    ls = contests(u, 128, span)
    first = ranks([ls[j] for j in range(8, 128, 8)], 2)
    score = sum_slots(b, first * u, 16, 8 * width)
    valid = ranks(contests(score, 8, span * 2).values(), 4)
    valid_shifts = [valid.rotate(i * width) for i in range(8)]
    count = reduce(add, (valid_shifts[j % 8] * p for j, p in ls.items()))
    # 64 eligible candidates. Even an excluded candidate can have 64 losses.
    sc, poly, _ = _plan((15,) * 3, 0.0078)
    mask = valid * (0.5 + _sign((7.5 - count) * (sc / 56.51), poly))
    raw = mask * (s * _scales(MASS, 6))
    y = _normalize(raw * 2.5, sum_slots(b, raw, 128, width), mass=MASS, rounds=6)
    if diagnostics:
        return mask, y, first, valid
    return mask, y


def cubic_baseline(b, logits, *, bias, diagnostics=False):
    """Round 2 h16, including its unscaled output. Apply 2.5 during replay."""

    # Same cubic schedule and rank formula as ../circuits.py and ../round2/routing.py.
    def schedule(gap, rounds):
        lo = gap / 4
        coeff = []
        for _ in range(rounds):
            u = lo * lo + lo / 2 + 0.25
            beta = (27 / 16) ** 0.5 / u**1.5
            coeff.append((u * beta, beta))
            lo = min(0.5, lo * beta * (u - lo * lo))
        k, constants = 1.0, []
        for alpha, beta in reversed(coeff):
            prev = (beta * k) ** (1 / 3)
            constants.append(alpha * k / prev)
            k = prev
        return k / 4, constants[::-1], 0.5 - lo

    def cubic(x, coeff):
        for a in coeff:
            x = x * (a - x * x)
        return x

    def rank(x, e, k, span, stride=256, valid=None):
        a, poly, err = schedule(1e-5, 16)
        bound = max(k - 0.5, e - k - 0.5)
        margin = 0.5 - (e - 1) * err
        for h in range(1, 32):
            d, last, eps = schedule(2 * margin / bound, h)
            if eps <= 2e-6:
                break
        x = x * (2 * a / span)
        wins = []
        for j in range(1, e // 2 + 1):
            v = cubic(x - x.rotate(j * stride), poly)
            wins.append((j, v))
            if j != e // 2:
                wins.append((e - j, -v.rotate(-j * stride)))
        if valid is None:
            z = reduce(add, (v for j, v in wins)) + (k - e / 2)
        else:
            z = (k - 0.5) - reduce(
                add, (valid.rotate(j * stride) * (0.5 - v) for j, v in wins)
            )
        return 0.5 + cubic(z * (d * 2 / bound), last)

    p = ch.chebinterpolate(lambda x: 1 / (1 + np.exp(-12 * x)), 95)
    t = _basis(logits * (1 / 12), 95)
    s = 0.5 + reduce(add, (t[i] * float(p[i]) for i in range(1, 96, 2)))
    u = s + b.const(np.repeat(bias.reshape(8, 16).T.ravel(), 256))
    span = 1 + float(np.ptp(bias))
    first = rank(u, 16, 2, span, 2048)
    group = rank(sum_slots(b, first * u, 16, 2048), 8, 4, span * 4.01)
    choice = group * rank(u, 128, 8, span, valid=group)
    y = (s * (1 / 9)) * choice
    r = 1 - sum_slots(b, y, 128, 256)
    for i in range(11):
        y = y * (1 + r)
        if i < 10:
            r = r * r
    if diagnostics:
        return choice, y, first, group
    return choice, y
