"""Ling-3.0-tiny layer-1 router at the sigmoid score boundary.

Slots are [opponent index, opponent group, candidate index, candidate group,
token]. Each panel contains two independent tokens. Comparisons, group sums,
the final selection and normalization all operate on ciphertexts.
"""

from functools import reduce
from itertools import accumulate, combinations
from operator import add

import numpy as np

from .slots import sum_slots

_SHAPE = (16, 8, 16, 8, 2)
SLOTS = 32768
# Calibrated on layer 1. With the subset method every evaluated mass, even
# for an inactive subset, must respect the upper end to keep CKKS stable.
MASS = (0.19, 4.8)


def _check_bits(bits):
    if type(bits) is not int or not 14 <= bits <= 22:
        raise ValueError("expected 14 to 22 bits")


def _bias(value):
    b = np.asarray(value, dtype=float)
    if (
        b.shape != (128,)
        or not np.isfinite(b).all()
        or b.min() < -0.06
        or b.max() > 0.02
    ):
        raise ValueError("expected a finite 128-vector of Ling biases in [-0.06,0.02]")
    return b


def pack_scores(scores, bias=None, *, bits=22, packing="server"):
    """Encode two [128] score rows without selecting or sorting any experts.

    server takes scores alone and defers the bias to ling_router. compact and
    expanded take a bias visible to the score producer. All modes keep the
    original unbiased floating-point score for the output weights.
    """
    _check_bits(bits)
    s = np.asarray(scores, dtype=float)
    if s.shape != (2, 128) or not np.isfinite(s).all() or s.min() < 0 or s.max() > 1:
        raise ValueError("expected sigmoid scores [2,128] in [0,1]")
    if packing == "server":
        if bias is not None:
            raise ValueError("provide server bias only to ling_router")
        x = s
    elif packing in ("expanded", "compact"):
        x = s + _bias(bias) + 0.06
    else:
        raise ValueError("unknown packing")
    q = np.rint(x * ((2**bits - 1) / 1.08)).astype(np.int64)
    if packing != "expanded":
        # One 128 x 128 panel. Columns 0..31 of each half contain Y.
        # The remaining columns hold X twice, once with a 32-row offset.
        slots = np.zeros((128, 128, 2))
        planes = [
            ((q >> i) & 1).reshape(2, 8, 16).T.reshape(128, 2) for i in range(bits)
        ]
        for i, v in enumerate(planes):
            slots[:, i::64] = v[:, None, :]
        planes.append(s.reshape(2, 8, 16).T.reshape(128, 2))
        for i, v in enumerate(planes):
            for base in (0, 64):
                slots[i::64, base + 32 : base + 64] = v[base + 32 : base + 64]
                slots[i + 32 :: 64, base + 32 : base + 64] = v[base : base + 32]
        return [slots.ravel()]

    def panel(a, row):
        v = a.reshape(2, 8, 16).T
        shape = (16, 8, 1, 1, 2) if row else (1, 1, 16, 8, 2)
        return np.broadcast_to(v.reshape(shape), _SHAPE).astype(float).ravel()

    return [panel(s, False)] + [
        panel((q >> i) & 1, row) for i in range(bits) for row in (False, True)
    ]


def unpack_scores(x):
    """Read one copy of the two replicated output rows in expert order."""
    return np.asarray(x).reshape(_SHAPE)[0, 0].T.reshape(2, 128)


def _expand(b, x, bits, bias):
    row = np.arange(SLOTS) // 256 % 64
    col = np.arange(SLOTS) // 2 % 64
    offset = 32 * 256 + 32 * 2
    shifted = x.rotate(offset)

    def candidate(i):
        a = x * b.const((row == i) & (col >= 32))
        a = a + shifted * b.const((row == i) & (col < 32))
        return sum_slots(b, a, 64, 256)

    def opponent(i):
        a = x * b.const(col == i)
        for j in range(6):
            # Fill only the current 64-column range, never the next row.
            a = a + a.rotate((2 << j) if i & (1 << j) else -(2 << j))
        return a

    scores = candidate(bits)
    if bias is not None:
        x = _add_bias(b, x, bias, bits)
        shifted = x.rotate(offset)
    return scores, [(candidate(i), opponent(i)) for i in range(bits)]


def _blocks(b, x, bits, bias):
    row = np.arange(SLOTS) // 256 % 64
    col = np.arange(SLOTS) // 2 % 64
    offset = 32 * 256 + 32 * 2
    shifted = x.rotate(offset)

    # Share four high-order rotations across every quartet of planes.
    # The final two rotations distribute one bit inside each quartet.
    def planes(z, partner, axis, stride, size):
        for i in range(0, size, 4):
            if partner is None:
                panel = z * b.const(axis // 4 == i // 4)
            else:
                panel = z * b.const(
                    (axis // 4 == i // 4) & (col >= 32)
                ) + partner * b.const((axis // 4 == i // 4) & (col < 32))
            for j in range(2, 6):
                panel = panel + panel.rotate(
                    (stride << j) if i & (1 << j) else -(stride << j)
                )
            for k in range(4):
                if i + k >= size:
                    break
                y = panel * b.const(axis % 4 == k)
                for j in range(2):
                    y = y + y.rotate((stride << j) if k & (1 << j) else -(stride << j))
                yield y

    if bias is None:
        xs = list(planes(x, shifted, row, 256, bits + 1))
        scores = xs.pop()
    else:
        scores = sum_slots(
            b,
            x * b.const((row == bits) & (col >= 32))
            + shifted * b.const((row == bits) & (col < 32)),
            64,
            256,
        )
        x = _add_bias(b, x, bias, bits)
        xs = list(planes(x, x.rotate(offset), row, 256, bits))
    return scores, zip(xs, planes(x, None, col, 2, bits), strict=True)


def _merge(low, high):
    # Each link maps an incoming Boolean c to generate + propagate * c.
    g, p = low
    a, b = high
    return a + b * g, b * p


def _prefix(links):
    # Brent-Kung prefixes. Independent of finding the first two ranks.
    if len(links) == 1:
        return links
    odds = _prefix([_merge(links[j - 1], links[j]) for j in range(1, len(links), 2)])
    return [links[0]] + [
        odds[j // 2] if j % 2 else _merge(odds[j // 2 - 1], links[j])
        for j in range(1, len(links))
    ]


def _greater(links, tie):
    # Attach the public tie-breaker to the low end of the comparison tree.
    if len(links) == 1:
        g, p = links[0]
        return (g if tie is None else g + p * tie), p
    j = len(links) // 2
    return _merge(_greater(links[:j], tie), _greater(links[j:], None))


def _compare(pairs, priority, *, need_sum=False):
    comparisons, carries = [], []
    for x, y in pairs:  # candidate x, opponent y, low bit first
        both = x * y
        different = x + y - (both + both)
        comparisons.append((y - both, 1 - different))
        carries.append((both, different))
    loss = _greater(comparisons, priority)[0]
    if not need_sum:
        return loss
    prefix = _prefix(carries)
    out = [carries[0][1]]
    for (_, p), (c, _) in zip(carries[1:], prefix[:-1], strict=True):
        v = p * c
        out.append(p + c - (v + v))
    return loss, out + [prefix[-1][0]]


def _paired_product(a, b, k):
    # a_i b_j + a_j b_i = a_i b_i + a_j b_j + (a_i-a_j)(b_j-b_i).
    # A prefix of diagonal products is shared by every coefficient.

    n = len(a)
    prefix = list(accumulate(x * y for x, y in zip(a, b, strict=True)))

    def coeff(t):
        start = max(0, t + 1 - n)
        z = prefix[min(t, n - 1)]
        if start > 0:
            z = z - prefix[start - 1]
        for i in range(start, (t + 1) // 2):
            j = t - i
            z = z + (a[i] - a[j]) * (b[j] - b[i])
        return z

    return [coeff(t) for t in range(min(k, 2 * n - 1))]


def _product(coeffs, count, stride, limit, *, paired=False):
    # Multiply generating functions modulo t**limit. After each round the
    # block starting at every lane covers twice as many distinct opponents.
    for j in range(count.bit_length() - 1):
        other = [x.rotate(stride << j) for x in coeffs]
        if paired:
            coeffs = _paired_product(coeffs, other, limit)
            continue
        n = len(coeffs)
        coeffs = [
            reduce(
                add,
                (
                    coeffs[a] * other[r - a]
                    for a in range(max(0, r + 1 - n), min(n, r + 1))
                ),
            )
            for r in range(min(limit, 2 * n - 1))
        ]
    return coeffs


def _broadcast(b, x, offset, size, stride, keep=True, start=0):
    # Share baby rotations. Use signed offsets for a non-periodic inner axis.
    step = 4
    baby = [x.rotate(j * stride) for j in range(step)]
    return reduce(
        add,
        (
            reduce(
                add,
                (
                    v * b.const(np.roll((offset == i + j) & keep, i * stride))
                    for j, v in enumerate(baby)
                ),
            ).rotate(i * stride)
            for i in range(start, size, step)
        ),
    )


def _scales(mass, rounds):
    """Normalize the final center to one. Each residual then needs one square."""
    low, high = mass
    if not 0 < low < high or not 1 <= rounds <= 8:
        raise ValueError("invalid positive mass interval or round count")
    a, b = (high + low) / 2, (high - low) / 2
    for _ in range(rounds):
        a, b = a * a - b * b / 2, b * b / 2
    return a ** (-1 / (1 << rounds))


def _normalize(y, denominator, *, mass, rounds):
    scale = _scales(mass, rounds)
    low, high = mass
    a, b = scale * (high + low) / 2, scale * (high - low) / 2
    residual = a - denominator
    for j in range(rounds):
        y = y * (a + residual)
        if j + 1 < rounds:
            a, b = a * a - b * b / 2, b * b / 2
            residual = residual * residual - b
    return y


def _add_bias(b, x, bias, bits=22):
    q = np.rint((_bias(bias) + 0.06) * ((2**bits - 1) / 1.08)).astype(np.int64)
    bias = q.reshape(8, 16).T.ravel()
    r, c = np.unravel_index(np.arange(SLOTS) // 2, (128, 128))

    # Kogge-Stone prefix along each packed word. P=G=0 on padding
    # resets all carries between consecutive words.
    def axis(idx, i, use, step):
        shift = ((bias[idx] >> i) & 1) * use
        gen = x * b.const(shift)
        prop = x * b.const(use - 2 * shift) + b.const(shift)
        p0 = prop
        for j in range((bits - 1).bit_length()):
            gen, prop = _merge(
                (gen.rotate(-(step << j)), prop.rotate(-(step << j))), (gen, prop)
            )
        carry = gen.rotate(-step)
        a = p0 * carry
        return p0 + carry - (a + a)

    y = axis(r, c % 64, c % 64 < bits, 2)
    k = np.where(r % 64 < 32, c, (c - 32) % 128)
    u = axis(k, r % 32, (c % 64 >= 32) & (r % 32 < bits), 256)
    return y + u


def _plane_groups(b, sums, top_pair, m, h, g):
    # One ordered pair per group. Keep the addition carry as a separate bit.
    def group_pair(bit):
        q = sum_slots(b, bit * top_pair, 16 * 16 * 8, 16)
        return (
            _broadcast(b, q, (h - g) % 8, 8, 2),
            _broadcast(b, q, (m - g) % 8, 8, 2),
        )

    gl = _compare(map(group_pair, sums), b.const(m % 8 < h))
    opponent = reduce(add, _product([1 - gl, gl], 8, 2048, 4))
    valid = _broadcast(b, opponent, (g - h) % 8, 8, 256)

    return valid, opponent


def _tiled_groups(b, sums, pair, coords, winner=None):
    m, h, n, g = coords
    # Replicate the ordered-pair flag once per bit. A wrap changes m,
    # so the associated bit must make the same rotation as its flag.
    gate = pair
    for i in range(3):
        gate = gate + gate.rotate(-256 * (1 << i))
    d = m // 2
    opponent = (g + d) % 8

    # Candidate j at h=(j+k)%8 contains sum bit k. Rotate to get the
    # opposing candidate's bit k. The source is invariant over m.
    def op(x):
        # 258*d - 16*[g+d>=8]
        base = [x, x.rotate(-16)]
        small = [a.rotate(k * 258) for k in (0, 1) for a in base]

        def part(k):
            v = []
            for j, y in enumerate(small):
                off = k + j // 2
                if off == 0 and j == 1:
                    continue
                keep = (d == off) & ((g + off >= 8) == (j % 2))
                v.append(y * b.const(np.roll(keep, 258 * k)))
            return reduce(add, v).rotate(258 * k)

        return reduce(add, (part(k) for k in (0, 2, 4, 6)))

    def block(bits, low=False):
        def bit(v, k):
            z = v * b.const(h == g)
            # For blocks, use the winner here in parallel with transposing
            # the second rank. Otherwise the ranks already form a pair.
            if winner is not None:
                z = winner * z
            return z.rotate(-k * 256)

        packed = reduce(add, (bit(v, k) for k, v in enumerate(bits, int(low))))
        # After reducing m, only n==0 sums a complete block of n.
        x = sum_slots(b, sum_slots(b, gate * packed, 16, 2048), 16, 16)
        y = op(x)
        if low:
            y = y + b.const((h == g) & (opponent < g))
        both = x * y
        gt, eq = y - both, 1 - (x + y - (both + both))
        for j in range(3):
            gt, eq = _merge((gt, eq), (gt.rotate(256 << j), eq.rotate(256 << j)))
        return gt, eq

    # 22 score bits, one carry and the lower-ID tie bit fill 3 octets.
    # Two consecutive m slots share the same group offset. This allows
    # reading eight bits across h=7 -> h=0 when starting at an even m.
    lo, mid, hi = block(sums[:7], True), block(sums[7:15]), block(sums[15:])
    # Make every invalid start lose all eight contests before reducing.
    keep = b.const((m % 2 == 0) & (h == g) & (n == 0))
    high = (1 + (hi[0] - 1) * keep, hi[1] * keep)
    gt = _merge(_merge(lo, mid), high)[0]
    c = reduce(add, _product([1 - gt, gt], 8, 4096, 4, paired=winner is not None))
    c = c + c.rotate(-2048)
    for i in range(4):
        c = c + c.rotate(-(16 << i))
    valid = sum_slots(b, c, 8, 256)
    # The forward sum is valid at n<15. At n=15 use the backward sum
    # to avoid borrowing a value from the next h.
    before = sum_slots(b, c, 8, 2)
    return valid, before, before.rotate(-14)


def _patterns():
    """One representative and period for each orbit of cyclic shifts."""
    seen = set()
    rows = []
    for tail in combinations(range(1, 8), 3):
        row = (0, *tail)
        if row in seen:
            continue
        orb = {tuple(sorted((j + d) % 8 for j in row)) for d in range(8)}
        seen |= orb
        rows.append((*row, len(orb)))
    assert len(seen) == 70 and len(rows) == 10
    return np.array(rows)


def _subset_ranks(b, hist, m, h, g, *, paired=False, scaled=None):
    rows = _patterns()
    d = rows[m % len(rows)]
    live = (m < len(rows)) & (h < d[:, 4])
    member = live & np.any((h[:, None] + d[:, :4]) % 8 == g[:, None], axis=1)

    # m chooses the orbit, h chooses a shift in its period. Inactive
    # slots have zero weights. No conditional loads or case-dependent graph.
    # Per-group count polynomials. A shift of h wraps into a repeated m.
    def gather(v):
        src = [v.rotate(256 * j) for j in range(8)]
        return [v] + [
            reduce(
                add,
                (
                    src[int(delta)] * b.const(d[:, col] == delta)
                    for delta in np.unique(rows[:, col])
                ),
            )
            for col in (1, 2, 3)
        ]

    coeff = list(zip(*map(gather, hist)))

    def pair(x, y):
        if paired:
            return _paired_product(x, y, 8)
        return [reduce(add, (x[i] * y[k - i] for i in range(k + 1))) for k in range(8)]

    # sum_{i+j<8} left[i] * right[j] only needs 8 final products.
    left = pair(*coeff[:2])
    right = list(accumulate(pair(*coeff[2:])))
    below = reduce(add, (x * y for x, y in zip(left, reversed(right))))
    weighted = None
    if scaled is not None:
        # Move the product into the first histogram, in parallel with gather.
        w = scaled * b.const(member)
        left = pair([v * w for v in hist], coeff[1])
        weighted = reduce(
            add, (x * y for x, y in zip(left, reversed(right), strict=True))
        )
    return below, member, rows, weighted


def _subsets(b, s, hist, forward, coords, mass, *, paired=False):
    m, h, n, g = coords
    below, member, rows, _ = _subset_ranks(b, hist, m, h, g, paired=paired)
    mask = below * b.const(member)
    raw = below * (s * b.const(member * _scales(mass, 6)))
    denom = sum_slots(b, raw, 128, 2) * b.const((n == 0) & (g == 0))
    for j in range(7):
        denom = denom + denom.rotate(-(2 << j))
    weights = _normalize(raw * 2.5, denom, mass=mass, rounds=6)
    # Select the winning subset by multiplying its four group bits.
    # The precomputed weights see the original s, with no routing bias.
    src = [forward.rotate(256 * j) for j in range(8)]
    pairs = {}

    def pp(a, c):
        if (a, c) not in pairs:
            pairs[a, c] = src[a] * src[c]
        return pairs[a, c]

    selectors = [pp(u, v) * pp(w, x) for u, v, w, x, _ in rows]
    back = [v.rotate(-14) for v in selectors]

    def fold(v):
        merged = reduce(
            add,
            (
                selector * (v * b.const((m == i) & test))
                for test, sel in ((n < 15, selectors), (n == 15, back))
                for i, selector in enumerate(sel)
            ),
        )
        return sum_slots(b, merged, 128, 256)

    return fold(mask), fold(weights)


def _finish(b, s, valid, active, mass, rounds):
    below = reduce(add, _product(active, 8, 256, 8))
    mask = valid * below
    scaled = s * _scales(mass, rounds)
    raw = (valid * scaled) * below
    y = (valid * (scaled * 2.5)) * below
    denominator = sum_slots(b, raw, 128, 2)
    return mask, _normalize(y, denominator, mass=mass, rounds=rounds)


def ling_router(
    backend,
    s,
    *planes,
    bits=22,
    packing="server",
    strategy="blocks",
    server_bias=None,
    mass=MASS,
    diagnostics=False,
):
    """Return (mask, 2.5 * normalized gate) with 128 copies per token.

    Use the same packing and bit count as pack_scores. "planes" compares
    group totals one bit at a time in parallel, "tiles" packs octets.
    "subsets" computes all 70 possible final selections in parallel.
    "blocks" additionally shares rotations in quartets and pairs symmetric terms.
    Choose mass for the target layer. Its upper end must cover every subset,
    its lower end the selected sum. MASS is calibrated for layer 1 only.
    Only enable diagnostics for testing intermediate decisions.
    """
    _check_bits(bits)
    if packing not in ("expanded", "compact", "server") or strategy not in (
        "planes",
        "tiles",
        "subsets",
        "blocks",
    ):
        raise ValueError("unknown packing or strategy")
    if (packing == "server") != (server_bias is not None):
        raise ValueError(
            "server packing requires a server bias, other packings already include it"
        )
    if packing == "server" and strategy not in ("subsets", "blocks"):
        raise ValueError("server bias uses the subset schedule")
    if strategy != "planes" and bits < 15:
        raise ValueError("packed group sums use 15 to 22 score bits")
    if backend.slots != SLOTS or len(planes) != (
        2 * bits if packing == "expanded" else 0
    ):
        raise ValueError("slot count or number of planes disagrees with packing")
    b = backend
    blocks = strategy == "blocks"
    if packing == "expanded":
        pairs = zip(planes[::2], planes[1::2], strict=True)
    else:
        unpack = _blocks if blocks else _expand
        s, pairs = unpack(b, s, bits, server_bias)
    m, h, n, g, _ = np.indices(_SHAPE).reshape(5, -1)
    loss, sums = _compare(pairs, b.const(16 * h + m < 16 * g + n), need_sum=True)
    # H[r] indicates exactly r opponents in group h outrank expert 16*g+n.
    hist = _product([1 - loss, loss], 16, 2048, 8, paired=blocks)
    second = _broadcast(b, hist[1], m - n, 16, 16, h == g, -16)
    top_pair = second if blocks else hist[0] * second
    if strategy == "planes":
        valid, opponent = _plane_groups(b, sums, top_pair, m, h, g)
        active = [1 + opponent * (hist[0] - 1)] + [opponent * v for v in hist[1:]]
    else:
        valid, forward, back = _tiled_groups(
            b, sums, top_pair, (m, h, n, g), hist[0] if blocks else None
        )
        if strategy == "tiles":

            def enable(x):
                tail = x * b.const(n == 15)
                return forward * (x - tail) + back * tail

            active = [1 + enable(hist[0] - 1)] + [enable(v) for v in hist[1:]]
    if strategy in ("subsets", "blocks"):
        result = _subsets(b, s, hist, forward, (m, h, n, g), mass, paired=blocks)
    else:
        result = _finish(b, s, valid, active, mass, 5 if packing == "compact" else 6)
    if diagnostics:
        first = sum_slots(b, (hist[0] + hist[1]) * b.const(h == g), 8, 256)
        return *result, first, valid
    return result
