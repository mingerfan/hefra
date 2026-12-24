"""Encrypted rank-sum routing for bounded logits, with no intermediate refresh."""

import math
from functools import reduce
from operator import add

import numpy as np

from .slots import sum_slots


def _schedule(margin, rounds):
    """Odd cubics on [margin, 1] with output in [1/2 - error, 1/2]."""
    lower = margin / 2
    coeffs = []
    for _ in range(rounds):
        u = lower**2 + lower / 2 + 0.25
        beta = math.sqrt(27 / 16) / u**1.5
        coeffs.append((u * beta, beta))
        lower = min(0.5, lower * beta * (u - lower**2))

    # Push every output multiplier into the previous cubic and input scale.
    scale = 1.0
    constants = []
    for alpha, beta in reversed(coeffs):
        prev = (beta * scale) ** (1 / 3)
        constants.append(alpha * scale / prev)
        scale = prev
    return scale / 2, constants[::-1], 0.5 - lower


def _boundary(experts, k, error, rounds):
    # Only comparisons across the top-k boundary require a gap. Same-side
    # ties are allowed. The worst possible rank displacement is (E-1)*error.
    margin = 0.5 - (experts - 1) * error
    if margin <= 0:
        raise ValueError("insufficient pair accuracy, increase stage1_rounds")
    left, right = experts - k - 0.5, k - 0.5
    width = max(left, right)
    m, r = margin / width, min(left, right) / width

    # On a skewed interval [-1, -m] U [m, r], use t*(t+b)^2 as the
    # first boundary cubic. Its only interior extremum is at -b/3.
    # Reflect for k > E/2. This keeps both levels of the first cubic,
    # but increases the normalized margin from .0233 to .0523 at E64/k8.
    b = 9 / 8
    amplitude = max(4 * b**3 / 27, r * (r + b)**2)
    lower = min((b - 1)**2, m * (b - m)**2) / amplitude
    shifted = lower > 1 - 2 * _schedule(m, 1)[2]

    for count in ([rounds] if rounds is not None else range(1, 33)):
        if shifted:
            scale, coeffs, err = _schedule(lower, count - 1)
            scale = (scale / amplitude) ** (1 / 3)
            shift = math.copysign(b * scale, left - right)
        else:
            scale, coeffs, err = _schedule(m, count)
            shift = None
        if rounds is not None or err <= 2e-6:
            return scale / width, shift, coeffs
    raise ValueError("no boundary comparator found for this gap")


def _cubic(x, coefficients):
    for a in coefficients:
        x = x * (a - x * x)
    return x


def _cyclic(x, experts, stride, coefficients):
    # Each opposite offset follows by antisymmetry. At E/2 the rotation
    # already includes both directions.
    score = None
    for offset in range(1, experts // 2 + 1):
        pair = _cubic(x - x.rotate(offset * stride), coefficients)
        score = pair if score is None else score + pair
        if offset != experts // 2:
            score = score - pair.rotate(-offset * stride)
    return score


def _panel(backend, logits, experts, scale, coefficients):
    width = backend.slots // (experts * experts)
    lane = np.arange(backend.slots) // (width * experts)
    step = 1 << ((experts.bit_length() - 1) // 2)
    baby = [logits.rotate(i * width) for i in range(step)]

    def group(g):
        # Pre-rotate the plaintext to compensate for the outer rotation.
        return reduce(add, (x * backend.const(np.roll((lane == g + j) * scale, g * width))
                            for j, x in enumerate(baby))).rotate(g * width)

    opponent = reduce(add, map(group, range(0, experts, step)))
    comparisons = _cubic(logits * scale - opponent, coefficients)
    return sum_slots(backend, comparisons, experts, experts * width)


def rank_sum_topk_mask(backend, logits, *, num_experts, k, gap=0.1, stage1_rounds=6,
                       stage2_rounds=None, fold_scale=True, layout="cyclic"):
    """Approximate a hard Top-k mask in the input layout.

    Logits must lie in [-1, 1], with kth minus (k+1)th at least gap.
    Cyclic layout is [expert, token]. Panel layout uses E identical copies
    [offset, expert, token] to compare all pairs at once. Both fill the CT.
    Explicit stage counts override automatic boundary accuracy selection.
    """
    e = num_experts
    if type(e) is not int or e < 2 or e & (e - 1) or type(k) is not int or not 1 <= k <= e:
        raise ValueError("expected a power-of-two expert count and 1 <= k <= num_experts")
    if layout not in ("cyclic", "panel") or backend.slots % (e**2 if layout == "panel" else e):
        raise ValueError("invalid layout or insufficient slots for the expert axis")
    if not 0 < gap < 2:
        raise ValueError("gap must be in (0, 2)")
    if (type(stage1_rounds) is not int or stage1_rounds < 1
            or (stage2_rounds is not None and (type(stage2_rounds) is not int or stage2_rounds < 1))):
        raise ValueError("stage counts must be positive integers")
    if k == e:
        return logits * 0.0 + 1.0

    scale, first, error = _schedule(float(gap) / 2, stage1_rounds)
    scale /= 2  # logit differences lie in [-2, 2]
    rank_scale, shift, second = _boundary(e, k, error, stage2_rounds)
    if fold_scale:
        factor = rank_scale
        for i in reversed(range(len(first))):
            factor = factor ** (1 / 3)
            first[i] *= factor**2
        scale *= factor
    score = (_cyclic(logits * scale, e, backend.slots // e, first) if layout == "cyclic"
             else _panel(backend, logits, e, scale, first))
    bias = k - e / 2
    x = score + bias * rank_scale if fold_scale else (score + bias) * rank_scale
    if shift is not None:
        y = x + shift
        x = x * (y * y)
    return 0.5 + _cubic(x, second)
