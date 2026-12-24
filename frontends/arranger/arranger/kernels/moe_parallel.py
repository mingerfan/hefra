"""Two-token parallel expert tiles with a shared FFN and encrypted routing.

The 128-expert layout uses Ling's eight groups of sixteen, four winning
groups and eight routed experts. Smaller models use a single group and
the same polynomial rank histogram. No input-dependent lane selection.
Weights are ordinary [out, in] arrays, with the shared expert last.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np
from numpy.polynomial import chebyshev as ch

from ._packed import SLOTS, ShapeBackend, he_sum, split_eval, total
from .ling_logits import _basis, _cross_groups, _plan, _sign
from .ling_router import _SHAPE, MASS, _normalize, _product, _scales

# Physical row/column order is (position within a group, group).
ORDER = np.arange(128).reshape(8, 16).T.ravel()
ROW, COL, TOK = np.indices((128, 128, 2)).reshape(3, -1)


def _pow2(n):
    return 1 << (n - 1).bit_length()


@dataclass(frozen=True)
class MoEShape:
    n_experts: int = 128
    hidden_dim: int = 1536
    ffn_dim: int = 512

    def __post_init__(self):
        for key, size, low, high in (("n_experts", self.n_experts, 2, 128),
                                     ("hidden_dim", self.hidden_dim, 1, 2048),
                                     ("ffn_dim", self.ffn_dim, 1, 1024)):
            if type(size) is not int or not low <= size <= high:
                raise ValueError(f"{key} must be an integer in [{low}, {high}]")

    @property
    def width(self):
        return min(128, _pow2(max(2, self.hidden_dim, self.ffn_dim)))

    @property
    def inputs(self):
        return (self.hidden_dim + self.width - 1) // self.width

    @property
    def blocks(self):
        return (self.ffn_dim + self.width - 1) // self.width

    @property
    def order(self):
        return ORDER if self.n_experts == 128 else np.arange(self.n_experts)

    @property
    def weight_shapes(self):
        n, d, f = self.n_experts, self.hidden_dim, self.ffn_dim
        return dict(gate=(n, d), bias=(n,), scales=(n + 1, f),
                    gate_proj=(n + 1, f, d), up_proj=(n + 1, f, d), down_proj=(n + 1, d, f))


def _read(a):
    # Keep BF16 checkpoints compact. Only promote the active matrix tile.
    if a.dtype == np.uint16:
        return (a.astype(np.uint32) << 16).view(np.float32)
    return a.astype(float, copy=False)


def _weights(weights, shape):
    out = {}
    for name, dims in shape.weight_shapes.items():
        v = np.asarray(weights.get(name))
        if v.shape != dims or v.dtype.kind != "f" and v.dtype != np.uint16:
            raise ValueError(f"expected {name} with shape {dims} (float or raw BF16)")
        out[name] = v if name.endswith("_proj") else _read(v).astype(float, copy=False)
    if not np.isfinite(out["bias"]).all() or not np.all(out["scales"] >= 0):
        raise ValueError("invalid expert bias or activation scale")
    return out


def synthetic_moe(shape, seed=367):
    rng = np.random.default_rng(seed)
    weights = {}
    for name, dims in shape.weight_shapes.items():
        if name == "scales":
            weights[name] = np.full(dims, 1.25)
        elif name == "bias":
            weights[name] = rng.uniform(-0.03, 0.03, dims)
        else:
            std = 0.85 if name == "gate" else 0.25
            weights[name] = rng.normal(0, std / np.sqrt(dims[-1]), dims)
    x = rng.normal(size=(2, shape.hidden_dim))
    if shape.n_experts == 128:
        # Match the calibrated mass of the grouped router.
        x[:, 0] = 1
        weights["gate"][:, 0] -= 2.5
    return weights, x


def pack_moe_hidden(x, *, shape=None, ffn_dim=512):
    """Pack two [hidden_dim] vectors, repeating columns up to a power of two."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] != 2 or not np.isfinite(x).all():
        raise ValueError("expected two finite hidden vectors")
    shape = shape or MoEShape(hidden_dim=x.shape[1], ffn_dim=ffn_dim)
    if x.shape[1] != shape.hidden_dim:
        raise ValueError("hidden dimension mismatch")
    a = np.zeros((_pow2(shape.inputs), shape.width, 2))
    a.reshape(-1, 2)[:shape.hidden_dim] = x.T
    return a[COL % len(a), ROW % shape.width, TOK]


def unpack_moe_outputs(outputs, *, shape=MoEShape()):
    if len(outputs) != shape.inputs:
        raise ValueError("invalid number of MoE output pages")
    return np.hstack([v.reshape(128, 128, 2)[:shape.width, 0].T for v in outputs])[:, :shape.hidden_dim]


def _expand(b, x, shape):
    count = _pow2(shape.inputs)
    if count == 1:
        return [x]
    blocks = []
    for j in range(shape.inputs):
        z = x * b.const(COL % count == j)
        for i in range(count.bit_length() - 1):
            z = z + z.rotate((2 << i) if j & (1 << i) else -(2 << i))
        blocks.append(z)
    return blocks


def _gate_proj(b, x, w, shape):
    # Rotating across the last column borrows the next row. The plaintext
    # accounts for that carry before reducing along the feature axis.
    count, width = _pow2(shape.inputs), shape.width
    ww = np.zeros((128, count * width))
    ww[:shape.n_experts, :shape.hidden_dim] = w[shape.order] / 9.0

    def part(j):
        k = (COL + j) % count
        ix = width * k + (ROW + (COL + j) // 128) % width
        return x.rotate(2 * j) * b.const(ww[COL % _pow2(shape.n_experts), ix])

    return he_sum(total(part(j) for j in range(count)), width, 256) + 2.5 / 9.0


def _opponent(b, candidate, lanes):
    # Transpose broadcast logits without a second client input or projection.
    delta = (ROW - COL) % lanes
    baby = min(lanes, 16 if lanes >= 64 else 4)
    small = [candidate.rotate(2 * j) for j in range(baby)]
    return total(
        total(z * b.const(np.roll(delta == i + j, 2 * i))
              for j, z in enumerate(small)).rotate(2 * i)
        for i in range(0, lanes, baby)
    )


def _jackson(bias, span, idx, selected_bias, fact):
    """Degree-255 smoothed threshold polynomials for the count quadrature."""
    prob = np.clip(
        bias.min() + span * idx * (1 + 0.7 * (idx - 1)) - selected_bias, 1e-8, 1 - 1e-8
    )
    theta = np.arccos(np.clip((np.log(prob / (1 - prob)) + 2.5) / 9.0, -1, 1))
    alpha = np.pi / 257.0
    coeff = np.empty((256, *theta.shape))
    coeff[0] = theta / np.pi * fact
    for j in range(1, 256):
        kernel = (
            (257 - j) * np.cos(j * alpha) + np.sin(j * alpha) / np.tan(alpha)
        ) / 257.0
        lower = (
            (1 - j * 2 * alpha / np.pi) * np.cos(2 * j * alpha)
            + 2 * alpha / np.pi * np.sin(2 * j * alpha) / np.tan(2 * alpha)
            if j < 128
            else 0.0
        )
        coeff[j] = (
            (2 / (np.pi * j))
            * np.sin(j * theta)
            * (1.25 * kernel - 0.25 * lower)
            * fact
        )
    return coeff


def _integral(b, x, bias, ej, n, g, span, cg):
    idx = (8 * n + g + 0.5) / 128.0
    weight = 1.0 + 0.7 * (2 * idx - 1.0)
    multiplier = cg / 256.0
    fact = (weight * multiplier) ** (1.0 / 16.0)
    coeff = (np.zeros(256) if getattr(b, "shape_only", False)
             else _jackson(bias, span, idx, bias[ej], fact))
    p = split_eval(b, x, coeff)
    bins = _product([b.const(fact) - p, p], 16, 2048, 8)
    score = -he_sum(bins[0] + bins[0] + bins[1], 128, 2)
    hist = _product([v * (1.0 / multiplier) for v in bins], 8, 256, 8)
    residual = total(v * b.const((8 - i) * weight**-7) for i, v in enumerate(hist))
    scale = _scales(MASS, 6)
    hat = he_sum(residual, 128, 2) * float(-scale * span / 128) + float(
        8 * scale * (bias.min() + span)
    )
    return score, hat


def _balanced(b, candidate, bias):
    m, h, n, g, _ = np.indices(_SHAPE).reshape(5, -1)
    ei, ej = 16 * g + n, 16 * h + m
    ca, aa, _ = _plan((15,) * 4, 0.0005)
    cg, ag, _ = _plan((15,) * 3, 0.003, center=True)
    span = float(1 + np.ptp(bias) + 0.0001)
    pa = ch.chebinterpolate(lambda x: 1 / (1 + np.exp(2.5 - 9 * x)), 63)
    u = _basis(candidate, 63)
    other = _opponent(b, candidate, 128)
    s = total(u[k] * float(pa[k]) for k in range(1, 64)) + float(pa[0])
    same = total(u[k] * float(pa[k] * ca / span) for k in range(1, 64)) + float(
        pa[0] * ca / span
    )
    z = split_eval(b, other, pa * (ca / span)) - same
    loss = _sign(z + b.const((bias[ej] - bias[ei]) * (ca / span)), aa) + b.const(
        (ei != ej) * 0.5
    )
    hist = _product([1 - loss, loss], 16, 2048, 8)
    score, hat = _integral(b, other, bias, ej, n, g, span, cg)
    amp = 2.5**0.5
    scaled = _normalize(
        s * float(_scales(MASS, 6) * 0.971 * amp), hat, mass=MASS, rounds=6
    )
    _, raw, _, _ = _cross_groups(
        b, score, ag, hist, scaled, m, h, n, g, False, True, False
    )
    correction = 2 * amp - he_sum(raw, 128, 2)
    return raw * correction


def _single_group(b, candidate, bias):
    """One-group polynomial top-k for models without Ling's eight groups."""
    n = len(bias)
    k, lanes = min(8, n // 2), _pow2(n)
    ca, aa, _ = _plan((15, 15), 0.015)
    gain = float(ca / (1.0001 + np.ptp(bias)))
    p = ch.chebinterpolate(lambda x: 1 / (1 + np.exp(2.5 - 9 * x)), 63)
    s = split_eval(b, candidate, p)
    i, j = COL % lanes, ROW % lanes
    delta = _opponent(b, s, lanes) - s + b.const(bias[j % n] - bias[i % n])
    loss = (_sign(delta * gain, aa) + 0.5) * b.const((j < n) & (i != j))
    mask = total(_product([1 - loss, loss], lanes, 256, k))
    mass = (0.05, 1.1)
    raw = (s * b.const((COL < n) * (_scales(mass, 6) / k))) * mask
    return _normalize(raw * 2.5, he_sum(raw, 128, 2), mass=mass, rounds=6)


def _coefficients(scales):
    # SiLU(x) = x/2 + x^2 f(x^2). A training-only radius per neuron
    # determines the interpolation sites, with exact zero at the origin.
    r = np.maximum(0.5, 1.25 * scales)
    nodes = 0.5 + 0.5 * np.cos(np.pi * (np.arange(4) + 0.5) / 4)
    x = np.sqrt(nodes[:, None]) * r.ravel()
    f = (1 / (1 + np.exp(-x)) - 0.5) / x
    c = np.linalg.solve(np.vander(nodes, 4, increasing=True), f)
    return c.reshape(4, *r.shape) / r ** (2 * np.arange(4))[:, None, None]


def _activate(z, up, coef):
    a, b, c, d = coef
    q = z * z
    t = q * q
    return (z * 0.5 + q * a + t * b + (q * t) * c + (t * t) * d) * up


def _pad_page(a, size):
    if a.shape == (size, 128):
        return a
    out = np.zeros((size, 128))
    out[:len(a), :a.shape[1]] = a
    return out


class _ExpertTiles:
    """Shared baby rotations for all projections, one matrix tile in memory."""

    def __init__(self, b, x, shape, weights, split_down):
        self.b, self.shape, self.weights = b, shape, weights
        self.xs = _expand(b, x, shape)
        self.w = shape.width
        self.split_down = split_down
        self.baby = min(self.w, 32 if split_down else 16)
        self.symbolic = getattr(b, "shape_only", False)
        self.coef = None if self.symbolic else _coefficients(weights["scales"])

    def tile(self, a):
        if self.symbolic:
            return self.b.const(1.0)
        data = np.repeat(_pad_page(a, self.w).ravel(), 2)
        return self.b.const(np.tile(data, 128 // self.w) if self.w < 128 else data)

    def block(self, j):
        return slice(j * self.w, (j + 1) * self.w)

    def matrix(self, name, src, dst):
        # [source, target, expert]. Both axes are padded on boundary tiles.
        m = self.weights[name + "_proj"][self.shape.order, self.block(dst), self.block(src)]
        m = _read(m).transpose(2, 1, 0)
        if m.shape[:2] == (self.w, self.w):
            return m
        return np.pad(m, ((0, self.w - len(m)), (0, self.w - m.shape[1]), (0, 0)))

    def transform(self, xs, names, outputs, offset=0):
        baby = self.baby
        shifts = np.arange(self.w)
        blocks = {(name, d): [None] * (self.w // baby) for name in names for d in range(outputs)}
        for src, x in enumerate(xs):
            small = [x.rotate(j * 256) for j in range(baby)]
            for (name, d), buf in blocks.items():
                if not self.symbolic:
                    w = self.matrix(name, src + offset, d)
                for r in range(len(buf)):
                    idx = (shifts - r * baby) % self.w
                    val = total(a * self.tile(None if self.symbolic else w[(shifts + j) % self.w, idx])
                                for j, a in enumerate(small))
                    buf[r] = val if buf[r] is None else buf[r] + val
        return [[total(v.rotate(r * baby * 256) for r, v in enumerate(blocks[name, d]))
                 for d in range(outputs)] for name in names]

    def parallel(self, gate):
        z, u = self.transform(self.xs, ("gate", "up"), self.shape.blocks)
        hidden = []
        for j, (x, y) in enumerate(zip(z, u, strict=True)):
            coef = [self.tile(None if self.symbolic else self.coef[i, self.shape.order, self.block(j)].T)
                    for i in range(4)]
            hidden.append(_activate(x, y, coef))
        # Each partial down projection depends on a single activation page.
        # Gate before summing pages so each lazy tree has one nonlinear base.
        parts = [[a] for a in hidden] if self.split_down else [hidden]
        weighted = []
        for j, part in enumerate(parts):
            down, = self.transform(part, ("down",), self.shape.inputs, j)
            weighted.append([v * gate for v in down])
        return [he_sum(total(row), 128, 2) for row in zip(*weighted, strict=True)]

    def shared(self):
        def matrix(name, i, j):
            if self.symbolic:
                return self.tile(None)
            return self.tile(_read(self.weights[name + "_proj"][-1, self.block(j), self.block(i)]).T)

        def project(name, j):
            return he_sum(total(x * matrix(name, i, j) for i, x in enumerate(self.xs)), self.w, 256)

        hidden = []
        for j in range(self.shape.blocks):
            coef = []
            for i in range(4):
                v = np.zeros(128)
                if not self.symbolic:
                    block = self.coef[i, -1, self.block(j)]
                    v[:len(block)] = block
                coef.append(self.b.const(v[COL]))
            hidden.append(_activate(project("gate", j), project("up", j), coef))
        return [he_sum(total(v * self.tile(None if self.symbolic else
                                          _read(self.weights["down_proj"][-1, self.block(i), self.block(j)]))
                             for j, v in enumerate(hidden)), 128, 2) for i in range(self.shape.inputs)]


def moe_parallel_split_layer(b, x, *, weights, n_experts=128, hidden_dim=1536, ffn_dim=512, split_down=True):
    """Return one page per hidden tile, with the reduced output in column zero."""
    shape = MoEShape(n_experts, hidden_dim, ffn_dim)
    if b.slots != SLOTS or type(split_down) is not bool:
        raise ValueError("expected 32768 slots and boolean split_down")
    if getattr(b, "shape_only", False):
        weights = dict(gate=np.zeros((n_experts, hidden_dim)), bias=np.zeros(n_experts))
    else:
        weights = _weights(weights, shape)
    projected = _gate_proj(b, x, weights["gate"], shape)
    route = _balanced if n_experts == 128 else _single_group
    gate = route(b, projected, weights["bias"])
    ffn = _ExpertTiles(b, x, shape, weights, split_down)
    return [a + y for a, y in zip(ffn.parallel(gate), ffn.shared(), strict=True)]


@lru_cache(maxsize=32)
def moe_cost(shape=MoEShape(), split_down=True):
    def circuit(b, x):
        return moe_parallel_split_layer(b, x, weights=None, **vars(shape), split_down=split_down)
    return ShapeBackend().trace(circuit, 1)


def _histogram(prob, limit):
    """Independent serial Bernoulli recurrence on logical, unpadded experts."""
    hist = np.zeros((*prob.shape[:-1], limit))
    hist[..., 0] = 1
    for p in np.moveaxis(prob, -1, 0):
        prev = hist[..., :-1] * p[..., None]
        hist *= 1 - p[..., None]
        hist[..., 1:] += prev
    return hist


def _poly_sign(x, polynomials):
    for poly in polynomials:
        x = np.polynomial.polynomial.polyval(x, poly)
    return x


def _reference_gate(x, w):
    bias = w["bias"]
    n = len(bias)
    logits = (x @ w["gate"].T + 2.5) / 9
    if not np.all(np.abs(logits) <= 1):
        raise ValueError("router logits outside [-11.5, 6.5]")
    p = ch.chebinterpolate(lambda a: 1 / (1 + np.exp(2.5 - 9 * a)), 63)
    s = ch.chebval(logits, p)
    span = float(1.0001 + np.ptp(bias))
    ca, aa, _ = _plan((15,) * 4, 0.0005) if n == 128 else _plan((15, 15), 0.015)
    biased = s + bias
    delta = biased[:, None, :] - biased[:, :, None]
    losses = _poly_sign(delta * (ca / span), aa) + 0.5
    diag = np.arange(n)
    losses[:, diag, diag] = 0
    if n != 128:
        k = min(8, n // 2)
        mask = _histogram(losses, k).sum(-1)
        mass = (0.05, 1.1)
        raw = mask * s * (_scales(mass, 6) / k)
        return _normalize(raw * 2.5, raw.sum(1, keepdims=True), mass=mass, rounds=6)

    # Integrate top-two group scores and the top-eight denominator over
    # thresholds. No packed rotations, shifted subset orbits or SIMD masks.
    cg, ag, _ = _plan((15,) * 3, 0.003, center=True)
    idx = (np.arange(128) + 0.5) / 128
    weight = 1 + 0.7 * (2 * idx - 1)
    coeff = _jackson(bias, span, idx[:, None], bias, 1.)
    prob = ch.chebval(logits[:, None, :], coeff, tensor=False)
    bins = _histogram(prob.reshape(2, 128, 8, 16), 2)
    score = -np.einsum("tig,i->tg", 2 * bins[..., 0] + bins[..., 1], weight) * (cg / 256)
    residual = _histogram(prob, 8) @ np.arange(8, 0, -1, dtype=float)
    scale = _scales(MASS, 6)
    hat = scale * (8 * (bias.min() + span) - span * (residual @ weight) / 128)
    scaled = _normalize(s * (scale * 0.971 * np.sqrt(2.5)), hat[:, None], mass=MASS, rounds=6)

    edge = _poly_sign(score[:, :, None] - score[:, None, :], ag) + 0.5
    mask = np.zeros_like(s)
    for subset in combinations(range(8), 4):
        members = np.concatenate([np.arange(i * 16, i * 16 + 16) for i in subset])
        selected = np.prod([edge[:, i, j] for i in subset for j in range(8) if j not in subset], axis=0)
        rank = _histogram(losses[:, members][:, :, members], 8).sum(-1)
        mask[:, members] += selected[:, None] * rank
    raw = mask * scaled
    return raw * (2 * np.sqrt(2.5) - raw.sum(1, keepdims=True))


def moe_parallel_reference(x, weights, *, shape=MoEShape(), packed=False):
    """Unpacked FP64 router, dense expert projections and Horner SiLU.

    With packed=True, also model the carry from each suffix of the 128
    columns into the next row, including all inactive and padding slots.
    """
    x = np.asarray(x, dtype=float)
    if x.shape != (2, shape.hidden_dim) or not np.isfinite(x).all():
        raise ValueError("expected two finite hidden vectors")
    w = _weights(weights, shape)
    gate = _reference_gate(x, w)
    coef = _coefficients(w["scales"])
    lanes = np.zeros((shape.inputs * shape.width, 128, 2))
    for lane, e in enumerate((*shape.order, shape.n_experts)):
        z = x @ _read(w["gate_proj"][e]).T
        up = x @ _read(w["up_proj"][e]).T
        a, b, c, d = coef[:, e]
        q = z ** 2
        hidden = (z * 0.5 + q * (a + q * (b + q * (c + q * d)))) * up
        down = _read(w["down_proj"][e])
        if e == shape.n_experts:
            for start in range(0, shape.ffn_dim, shape.width):
                sl = slice(start, start + shape.width)
                lanes[:shape.hidden_dim, :len(hidden[0, sl])] += down[:, sl, None] * hidden[:, sl].T
        else:
            lanes[:shape.hidden_dim, lane] = ((hidden @ down.T) * gate[:, e:e+1]).T
    if not packed:
        return lanes[:shape.hidden_dim].sum(1).T
    pages = []
    for tile in np.split(lanes, shape.inputs):
        prefix = np.cumsum(tile, axis=1) - tile
        result = tile.sum(1, keepdims=True) - prefix + np.roll(prefix, -1, axis=0)
        pages.append(np.tile(result.ravel(), 128 // shape.width))
    return pages
