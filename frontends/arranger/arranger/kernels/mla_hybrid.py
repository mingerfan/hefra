"""Linked MLA with transient expanded prefill and one encrypted latent cache.

The two stages share an SSA edge. No cache values are supplied by the client.
All projections use the usual [output, input] weight convention.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.polynomial import chebyshev as ch

from ._packed import SLOTS, ShapeBackend, split_eval, total


NORM = {"q": (0.024, 0.20, 31), "kv": (0.015, 0.62, 63)}
TIGHT_NORM = {"q": (0.035, 0.19, 31), "kv": (0.022, 0.59, 63)}
ORIGINAL_DEN = (0.65, 12288.0)
TIGHT_DEN = (0.90, 6144.0)
MODEL_SCALE = 192.0 ** -0.5
RADIUS = 13.0
GATE_RADIUS = 6.0
TIGHT_RADIUS = 12.25
TIGHT_GATE_RADIUS = 5.75
PREFILL_GAIN = 16.0
DECODE_GAIN = 8.0
P = 32
F = SLOTS // P


@dataclass(frozen=True)
class MLAShape:
    t: int = 32
    d_model: int = 1536
    n_heads: int = 16
    d_latent: int = 512
    d_rope: int = 64

    def __post_init__(self):
        for name, size, low, high in (("t", self.t, 2, 32), ("n_heads", self.n_heads, 1, 16),
                                      ("d_latent", self.d_latent, 32, 512), ("d_rope", self.d_rope, 2, 64)):
            if type(size) is not int or size & (size - 1) or not low <= size <= high:
                raise ValueError(f"{name} must be a power of two in [{low}, {high}]")
        if type(self.d_model) is not int or not 32 <= self.d_model <= 2048:
            raise ValueError("d_model must lie in [32, 2048]")
        if (self.d_rope > self.d_latent or 2 * self.t * max(1, self.n_heads * self.width // F) > self.width
                or 4 * max(1, self.n_heads * self.d_latent // F) > self.d_latent):
            raise ValueError("MLA score rows do not fit the head tiles")

    @property
    def width(self):
        return min(128, self.d_latent)

    @property
    def rank(self):
        return min(256, 1 << (self.d_model - 1).bit_length())

    @property
    def weight_shapes(self):
        d, h, c, r, w = self.d_model, self.n_heads, self.d_latent, self.d_rope, self.width
        return dict(q_a_proj=(self.rank, d), q_a_layernorm=(self.rank,),
                    q_b_proj=(h * (w + r), self.rank), kv_a_proj_with_mqa=(c + r, d),
                    kv_a_layernorm=(c,), kv_b_proj=(h * 2 * w, c), g_proj=(h, d), dense=(d, h * w))

    def weights(self, weights):
        result = {}
        for key, shape in self.weight_shapes.items():
            v = np.asarray(weights.get(key), dtype=np.float64)
            if v.shape != shape or not np.isfinite(v).all():
                raise ValueError(f"{key} must be finite and have shape {shape}")
            result[key] = v
        return result


def synthetic_mla(shape, seed=314):
    rng = np.random.default_rng(seed)
    weights = {}
    for k, dims in shape.weight_shapes.items():
        if len(dims) == 1:
            weights[k] = rng.uniform(0.85, 1.15, dims)
        else:
            weights[k] = rng.normal(0, 0.30 / np.sqrt(dims[-1]), dims)
    x = rng.normal(size=(shape.t + 1, shape.d_model))
    x /= np.sqrt(np.mean(x * x, axis=1, keepdims=True))
    # Stabilize the calibration of the small synthetic projection ranks.
    for name, width in (("q_a_proj", shape.rank), ("kv_a_proj_with_mqa", shape.d_latent)):
        proj = weights[name][:width]
        proj *= np.sqrt(0.10 / np.mean((x @ proj.T) ** 2))
    return weights, x


def reciprocal_factors(bounds, rounds=10):
    """Chebyshev reciprocal with backward normalization to a final center of one."""
    lo, hi = map(float, bounds)
    if not 0 < lo < hi or not np.isfinite(hi) or type(rounds) is not int or not 1 <= rounds <= 10:
        raise ValueError("expected positive finite den_bounds and 1..10 reciprocal rounds")
    ratios = [(hi - lo) / (hi + lo)]
    for _ in range(rounds):
        u = ratios[-1] ** 2
        ratios.append(u / (2 - u))
    centers = [1.0]
    for r in ratios[-2::-1]:
        centers.append((centers[-1] / (1 - r * r / 2)) ** 0.5)
    a = np.array(centers[::-1])
    return 2 * a[0] / (hi + lo), a, ratios[-1]


@lru_cache(maxsize=32)
def _poly(name, multiplier=1.0, balanced=True):
    if name in NORM:
        lo, hi, degree = (TIGHT_NORM if balanced else NORM)[name]
        return ch.chebinterpolate(lambda x: 1 / np.sqrt((x * (hi - lo) + hi + lo) / 2), degree)
    if name == "gate":
        radius = TIGHT_GATE_RADIUS if balanced else GATE_RADIUS
        return ch.chebinterpolate(lambda x: 1 / (1 + np.exp(-radius * x)), 31)
    radius = TIGHT_RADIUS if balanced else RADIUS
    return ch.chebinterpolate(lambda x: np.exp(radius * x) * multiplier, 31)


def _rope(pos, r):
    theta = np.asarray(pos)[..., None] * 6000000.0 ** (-np.arange(r // 2) / (r // 2))
    return np.tile(np.cos(theta), 2), np.concatenate((-np.sin(theta), np.sin(theta)), -1)


def mla_hybrid_reference(x, weights, *, shape=MLAShape(), scale=MODEL_SCALE, den_bounds=TIGHT_DEN,
                         shift=0.5, rounds=10, balanced=True, exact=False):
    """Independent dense, causal FP64 reference. Accept one window or a batch."""
    x = np.asarray(x, dtype=float)
    if x.shape[-2:] != (shape.t + 1, shape.d_model) or x.ndim not in (2, 3) or not np.isfinite(x).all():
        raise ValueError("expected [batch, t+1, d_model] or [t+1, d_model]")
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(shift):
        raise ValueError("expected finite shift and positive scale")
    w = shape.weights(weights)
    h, c, r, v = shape.n_heads, shape.d_latent, shape.d_rope, shape.width
    length = shape.t + 1
    cos, sin = _rope(np.arange(length), r)
    stats = {}

    def rotary(a):
        z = np.concatenate((a[..., ::2], a[..., 1::2]), axis=-1)
        return z * cos[:, None, :] + np.roll(z, r // 2, axis=-1) * sin[:, None, :]

    def rms(a, key):
        var = (a * a).mean(-1, keepdims=True) + 1e-6
        stats[key] = var
        lo, hi, _ = (TIGHT_NORM if balanced else NORM)[key]
        inv = 1 / np.sqrt(var) if exact else ch.chebval(
            (2 * var - lo - hi) / (hi - lo), _poly(key, balanced=balanced))
        return a * w[key + "_a_layernorm"] * inv

    qa = rms(x @ w["q_a_proj"].T, "q")
    raw = x @ w["kv_a_proj_with_mqa"].T
    latent = rms(raw[..., :c], "kv")
    kr = rotary(raw[..., None, c:])
    q = (qa @ w["q_b_proj"].T).reshape(*x.shape[:-1], h, v + r)
    kv = (latent @ w["kv_b_proj"].T).reshape(*x.shape[:-1], h, 2 * v)
    key = np.concatenate((kv[..., :v], np.broadcast_to(kr, q[..., v:].shape)), axis=-1)
    query = np.concatenate((q[..., :v], rotary(q[..., v:])), axis=-1)
    scores = query.swapaxes(-3, -2) @ key.swapaxes(-3, -2).swapaxes(-2, -1) * scale
    mask = np.tri(length, dtype=bool)
    count = np.arange(1, length + 1)[:, None]
    gate = x @ w["g_proj"].T
    stats.update(gate=gate, scores=scores)
    if exact:
        gate = 1 / (1 + np.exp(-gate))
        z = np.where(mask, scores, -np.inf)
        p = np.exp(z - z.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
    else:
        gate = ch.chebval(gate / (TIGHT_GATE_RADIUS if balanced else GATE_RADIUS), _poly("gate", balanced=balanced))
        z = np.where(mask, scores - shift * (scores * mask).sum(-1, keepdims=True) / count, 0)
        initial, centers, _ = reciprocal_factors(den_bounds, rounds)
        p = ch.chebval(z / (TIGHT_RADIUS if balanced else RADIUS), _poly("exp", initial, balanced)) * mask / count
        d = p.sum(-1, keepdims=True)
        stats.update(centered=z, denominator=d / initial)
        for center in centers[:-1]:
            step = 2 * center - d
            p *= step
            d = d * step
    context = (p @ kv[..., v:].swapaxes(-3, -2)).swapaxes(-3, -2)
    y = (context * gate[..., None]).reshape(*x.shape[:-1], -1) @ w["dense"].T
    cache = np.concatenate((latent, kr[..., 0, :]), axis=-1)
    return dict(y=y, cache=cache, **stats)


def _split(d, width):
    whole, tail = divmod(d, width)
    return [width] * whole + ([1 << (tail - 1).bit_length()] if tail else [])


def _pack(x, p):
    lanes = SLOTS // p
    if len(x) < p:
        # A valid hidden vector keeps the RMS approximation in range on padded lanes.
        x = np.vstack((x, np.repeat(x[:1], p - len(x), axis=0)))
    inputs = []
    offset = 0
    for d in _split(x.shape[1], lanes):
        a = np.zeros((d, p))
        part = x[:, offset:offset+d]
        a[:part.shape[1]] = part.T
        inputs.append(np.repeat(a, lanes // d, axis=0).ravel())
        offset += d
    return inputs


def pack_mla_inputs(x, *, shape=MLAShape()):
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (shape.t + 1, shape.d_model) or not np.isfinite(x).all():
        raise ValueError("expected one [t+1, d_model] MLA window")
    return _pack(x[:-1], P) + _pack(x[-1:], 1)


def unpack_mla_outputs(outputs, *, shape=MLAShape()):
    """Return [t, d_model], [1, d_model] and updated [t+1, d_latent+d_rope]."""
    def read(blocks, length, p):
        pieces = []
        width = SLOTS // p
        for v, size in zip(blocks, _split(shape.d_model, width), strict=True):
            indices = np.arange(size) * (width // size) * p
            pieces.append(v[indices[:, None] + np.arange(length)].T)
        return np.hstack(pieces)[:, :shape.d_model]

    pre = read(outputs[:-2], shape.t, P)
    dec = read(outputs[-2:-1], 1, 1)
    page = outputs[-1].reshape(F, P)
    length = shape.d_latent + shape.d_rope
    if shape.t < P:
        cache = page[:length, :shape.t + 1].T
    else:
        half = shape.d_latent // 2
        tail = np.r_[page[length:length + half, 0], page[length:length + half, P // 2],
                     page[length + half:length + half + shape.d_rope, 0]]
        cache = np.vstack((page[:length].T, tail))
    return pre, dec, cache


def _signed(k):
    return (int(k) + SLOTS // 2) % SLOTS - SLOTS // 2


class _Rotations:
    def __init__(self, baby, pairs=None, record=False):
        self.baby = baby
        self.pairs = pairs or {}
        self.stats = defaultdict(Counter) if record else None

    def __call__(self, x, step, source="lag"):
        k = _signed(step)
        if not k:
            return x
        for part in self.pairs.get(k, (k,)):
            if self.stats is not None:
                self.stats[source][part] += 1
            x = x.rotate(part)
        return x

    def sum(self, x, n, stride):
        for j in range(n.bit_length() - 1):
            x = x + self(x, stride << j, "reduction")
        return x


class _Dense:
    """Rectangular BSGS, sharing baby rotations between all projections of an input."""

    def __init__(self, b, p, rot):
        self.b, self.p, self.rot = b, p, rot
        self.f = SLOTS // p
        self.lane = np.arange(self.f)
        self.babies = {}
        self.symbolic = getattr(b, "shape_only", False)

    def bsgs(self, x, w, nstep, stride, left, right, step=None):
        baby = min(self.rot.baby, nstep) if self.rot.baby else 1 << ((nstep.bit_length() - 1) // 2)

        def small(j):
            key = (x, j * stride)
            if key not in self.babies:
                self.babies[key] = self.rot(x, j * stride * self.p, "bsgs_baby")
            return self.babies[key]

        def piece(i):
            def term(j):
                if self.symbolic:
                    return small(j) * 1.0
                vals = w[(left + (i + j) * (stride if step is None else step)) % len(w), right]
                return small(j) * self.b.const(np.repeat(np.roll(vals, i * stride), self.p))

            return self.rot(total(term(j) for j in range(baby)), i * stride * self.p, "bsgs_giant")

        return total(piece(i) for i in range(0, nstep, baby))

    def down(self, xs, w):
        out = []
        off = 0
        for x, d in zip(xs, _split(len(w), self.f), strict=True):
            n = self.f // d
            part = w[off:off + d]
            if len(part) < d:
                part = np.pad(part, ((0, d - len(part)), (0, 0)))
            m = max(n, w.shape[1])
            v = self.bsgs(x, part, m // n, n, self.lane // n, self.lane % w.shape[1], step=1)
            # Merge equal-width outputs first, to retain the shared real-model reduction.
            out.append((m, v))
            off += d
        return total(self.rot.sum(total(x for width, x in out if width == m), self.f // m, self.p * m)
                     for m in sorted({width for width, _ in out}))

    def up(self, x, w):
        d, m = w.shape
        return [self.bsgs(x, w[:, j:j + self.f], d, 1, self.lane, self.lane % min(m, self.f))
                for j in range(0, m, self.f)]

    def final(self, xs, w):
        out = []
        offset = 0
        for m in _split(w.shape[1], self.f):
            n = self.f // m
            part = w[:, offset:offset + m]
            terms = []
            for j, x in enumerate(xs):
                a = part[j * self.f:(j + 1) * self.f]
                if len(a) < n or a.shape[1] < m:
                    a = np.pad(a, ((0, max(0, n - len(a))), (0, m - a.shape[1])))
                terms.append(self.bsgs(x, a, len(a) // n, n, self.lane, self.lane // n))
            out.append(self.rot.sum(total(terms), n, self.p))
            offset += m
        return out


class _Stage:
    """A transient K/V prefill or a factored decode, sharing a single latent page."""

    def __init__(self, b, shape, weights, rot, decode, scale, den_bounds, shift, rounds, balanced):
        self.b, self.weights, self.rot, self.decode = b, weights, rot, decode
        self.t, self.h, self.c = shape.t, shape.n_heads, shape.d_latent
        self.r, self.v = shape.d_rope, shape.width
        self.w = self.c if decode else self.v
        self.local = min(F // self.w, self.h)
        self.pages = self.h // self.local
        self.group = min(8, self.t)
        self.dense = _Dense(b, 1 if decode else P, rot)
        self.i, self.j = np.divmod(np.arange(SLOTS), P)
        self.off, self.block = self.i % self.w, self.i // self.w
        self.cos, self.sin = _rope(np.full(P, self.t) if decode else np.arange(P), self.r)
        self.scale, self.shift = scale / (TIGHT_RADIUS if balanced else RADIUS), shift
        self.initial, self.centers, _ = reciprocal_factors(den_bounds, rounds)
        self.balanced = balanced

    def norm(self, x, key):
        lo, hi, _ = (TIGHT_NORM if self.balanced else NORM)[key]
        weight = self.weights[key + "_a_layernorm"]
        d = len(weight)
        v = self.rot.sum(x * x, d, self.dense.p)
        z = v * (2.0 / (d * (hi - lo))) + float((2e-6 - lo - hi) / (hi - lo))
        inv = split_eval(self.b, z, _poly(key, balanced=self.balanced))
        return (x * self.b.const(weight[np.arange(SLOTS) // self.dense.p % d])) * inv

    def project_pages(self, x, w):
        if not self.decode:
            return self.dense.up(x, w)
        if w.shape[1] < F:
            w = np.tile(w, (1, F // w.shape[1]))
        return [self.dense.final([x], w[:, i:i + F])[0] for i in range(0, w.shape[1], F)]

    def rotation(self, x, start, dest):
        idx = self.i - dest
        mask = (idx >= 0) & (idx < self.r)
        half = self.r // 2

        def read(offset):
            return self.rot(x, (start - dest + offset) * P, "rope")

        first = read(0) * self.b.const(self.cos[self.j, idx % self.r] * mask)
        s = self.sin[self.j, idx % self.r] * mask
        return first + read(half) * self.b.const(s * (idx < half)) + read(-half) * self.b.const(s * (idx >= half))

    def project(self, xs):
        w = self.weights
        a = self.norm(self.dense.down(xs, w["q_a_proj"].T), "q")
        kv = w["kv_a_proj_with_mqa"].T
        c = self.norm(self.dense.down(xs, kv[:, :self.c]), "kv")
        order = np.arange(self.r).reshape(-1, 2).T.ravel()
        r = self.dense.down(xs, kv[:, self.c:][:, order])
        g = self.dense.down(xs, w["g_proj"].T / (TIGHT_GATE_RADIUS if self.balanced else GATE_RADIUS))
        # Keep the original degree-31 gate and its depth schedule.
        gate = _gate(g, self.balanced)
        rank = w["q_a_proj"].shape[0]
        q = w["q_b_proj"].reshape(self.h, self.v + self.r, rank)
        self.kv = w["kv_b_proj"].reshape(self.h, 2 * self.v, self.c)
        qc = q[:, :self.v].transpose(0, 2, 1)
        if self.decode:
            if getattr(self.b, "shape_only", False):
                qc = np.broadcast_to(0., (self.h, rank, self.c))
            else:
                qc = qc @ self.kv[:, :self.v]
        qr = q[:, self.v:].transpose(0, 2, 1)[:, :, order]
        content = self.project_pages(a, (qc * self.scale).transpose(1, 0, 2).reshape(rank, -1))
        rotary, = self.project_pages(a, (qr * self.scale).transpose(1, 0, 2).reshape(rank, -1))
        cos, sin = self.cos[self.j, self.i % self.r], self.sin[self.j, self.i % self.r]
        active = self.j == 0 if self.decode else self.j < self.t
        pos = active & (self.i >= self.c) & (self.i < self.c + self.r)
        if self.decode:
            r, = self.project_pages(r, np.eye(self.r))
            c, = self.project_pages(c, np.eye(self.c))
            cos, sin = cos * pos, sin * pos
        kr = r * self.b.const(cos) + self.rot(r, self.r // 2 * P, "rope") * self.b.const(sin)
        latent = c * self.b.const(active & (self.i < self.c)) + (kr if self.decode else kr * self.b.const(pos))
        if self.decode:
            latent = self.rot.sum(latent, P, -1) if self.t == P else self.rot(latent, -self.t, "cache")
            return gate, content, rotary, latent, None
        keys, values = [self.project_pages(c, m.transpose(2, 0, 1).reshape(self.c, -1))
                        for m in (self.kv[:, :self.v], self.kv[:, self.v:])]
        return gate, content, rotary, latent, (keys, kr, values)

    def cache_step(self, old, fresh):
        if self.t < P:
            updated = old + fresh
            return updated, None, updated

        def insert(begin, end, offset, column):
            take = (self.i >= begin) & (self.i < end) & (self.j == column)
            return self.rot(fresh * self.b.const(take), (begin - offset) * P, "cache")

        start, half = self.c + self.r, self.c // 2
        saved = (old + insert(0, half, start, 0) + insert(half, self.c, start, P // 2)
                 + insert(self.c, start, start + half, 0))
        return old, fresh, saved

    def operands(self, page):
        if self.decode:
            c = self.rot.sum(page * self.b.const(self.i < self.c), self.local, -self.c * P)
            k = v = [c] * self.pages
            p = self.rot(page, self.c * P, "cache")
        else:
            k, p, v = page
        r = self.rot.sum(p * self.b.const(self.i < self.r), self.local, -self.w * P)
        return k, r, v

    def scores(self, q, qr, cache, append):
        score, means = [], []
        rot, const = self.rot, self.b.const
        wanted = self.off == 0
        if self.decode:
            def spread(v):
                return rot.sum(v * const(self.j == 0), P, -1)
            q, qr = [spread(u) for u in q], spread(qr)
        for page, content in enumerate(q):
            rp = total(self.rotation(qr, self.r * (page * self.local + i), i * self.w)
                       for i in range(self.local))

            def dot(kv, lag=0):
                k, r, _ = kv
                return rot.sum(content * rot(k[page], -lag) + rp * rot(r, -lag), self.w, P)

            if not self.decode:
                for start in range(0, self.t, self.group):
                    part, avg = [], []
                    for j in range(self.group):
                        lag = start + j
                        d = dot(cache, lag)
                        keep = wanted & (self.j >= lag) & (self.j < self.t)
                        delta = -self.pages * j * P
                        part.append(rot(d * const(keep), delta))
                        avg.append(rot(d * const(keep * (self.shift / (self.j + 1))), delta))
                    offset = -(page + self.pages * start) * P
                    score.append(rot(total(part), offset))
                    means.append(rot(total(avg), offset))
            else:
                d = dot(cache)
                delta = -4 * page * P
                keep = wanted & (self.j <= self.t)
                score.append(rot(d * const(keep), delta))
                m = rot(d * const(keep * (self.shift / (self.t + 1))), delta)
                means.append(rot.sum(m + rot(m, -P) + rot(m, -2 * P), P, 1))
                if append:
                    new = dot(append)
                    score.append(rot(new * const(wanted), delta - P))
                    m = rot(new * const(wanted * (self.shift / (self.t + 1))), delta)
                    means.append(m + rot(m, -P))
        mean = total(means)
        if not self.decode:
            mean = rot.sum(mean + rot(mean, -self.t * self.pages * P), self.t, self.pages * P)
        z = total(score) - mean
        # Move a power of two from the reciprocal branch to the numerator.
        # The denominator and activation polynomial stay mathematically unchanged.
        exp = split_eval(self.b, z, _poly("exp", self.initial * self.gain, self.balanced))
        if self.decode:
            active = (self.off % 4 == 0) & (self.j <= self.t)
            if append:
                active |= (self.off % 4 == 1) & (self.j == 0)
            active &= (self.off < 4 * self.pages) & (self.block < self.local)
            mask = active / (self.t + 1)
        else:
            active = (self.off // self.pages <= self.j) & (self.j < self.t) & (self.block < self.local)
            mask = active / (self.j + 1)
        w = exp * const(mask)
        d = exp * const(mask / self.gain) if self.balanced else w
        if self.decode:
            denom = rot.sum(d + rot(d, P) if append else d, P, 1)
        else:
            denom = rot.sum(d, self.t, self.pages * P)
        return w, denom

    def numerator(self, w, cache, append, page):
        rot = self.rot

        def broadcast(i, data):
            row = rot(data * self.b.const(self.off == i), i * P)
            return rot.sum(row, self.w, -P)

        v = cache[-1][page]
        if not self.decode:
            def group(start):
                block = rot(w, (page + start * self.pages) * P)
                return total(broadcast(j * self.pages, block) * rot(v, -start - j) for j in range(self.group))
            return total(group(start) for start in range(0, self.t, self.group))
        u = rot.sum(broadcast(4 * page, w) * v, P, 1)
        if append:
            u = u + broadcast(4 * page + 1, w) * append[-1][page]
        return u

    def anchor(self, h):
        page, local = divmod(h, self.local)
        ix = local * self.w + page * (4 if self.decode else 1)
        return (self.i == ix) & (self.j == 0) if self.decode else self.i == ix

    def scalars(self, gate, d):
        def entry(h):
            mask = np.arange(SLOTS) // self.dense.p % self.h == h
            g = self.rot.sum(gate * self.b.const(mask), self.h, self.dense.p)
            return g * self.b.const(self.anchor(h) / self.gain)

        a = total(entry(h) for h in range(self.h))
        for j, center in enumerate(self.centers[:-1]):
            step = float(2 * center) - d
            a = a * step
            if j + 2 < len(self.centers):
                d = d * step
        return a

    def value_map(self, y, keep, h):
        # The V map consumes the latent numerator while the reciprocal is running.
        # Only its public 128-dimensional image reaches the dense projection.
        y = y * self.b.const(keep)
        y = self.rot.sum(self.rot(y, h % P), P, -1)
        uv = self.kv[h, self.v:].T
        v = self.dense.down([y], np.pad(uv, ((0, F - self.c), (0, 0))))
        return v * self.b.const(np.arange(SLOTS) // self.v % self.h == h)

    def forward(self, xs, old=None):
        # Decode broadcasts one gate across all slots. A smaller numerator
        # gain avoids amplifying the noise of that masked reduction.
        self.gain = (DECODE_GAIN if self.decode else PREFILL_GAIN) if self.balanced else 1.0
        gate, q, qr, latent, transient = self.project(xs)
        if self.decode:
            base, tail, saved = self.cache_step(old, latent)
            cache = self.operands(base)
            append = self.operands(tail) if tail is not None else None
        else:
            cache, append, saved = self.operands(transient), None, latent
        w, d = self.scores(q, qr, cache, append)
        a = self.scalars(gate, d)
        final = []
        for page in range(self.pages):
            y = self.numerator(w, cache, append, page)
            if not self.decode:
                factor = self.rot(a * self.b.const(self.off == page), page * P)
                final.append(y * self.rot.sum(factor, self.w, -P))
                continue
            for k in range(self.local):
                h = page * self.local + k
                factor = self.rot.sum(a * self.b.const(self.anchor(h)), SLOTS, 1)
                v = self.rot(y, k * self.w * P - h % P)
                keep = (self.i < self.w) & (self.j == h % P)
                final.append(self.value_map(v, keep, h) * factor)
        self.dense.babies.clear()
        if self.decode:
            final = [total(final)]
        elif self.h * self.v < F:
            final = [self.rot.sum(final[0], F // (self.h * self.v), self.h * self.v * P)]
        return self.dense.final(final, self.weights["dense"].T), saved


def _gate(x, balanced):
    basis = [None, x]
    for k in range(2, 32):
        prod = basis[k // 2] * basis[(k + 1) // 2]
        basis.append(prod + prod - (x if k % 2 else 1.0))
    coef = _poly("gate", balanced=balanced)
    return total(basis[i] * float(coef[i]) for i in range(1, 32) if coef[i] != 0.) + float(coef[0])


def _linked(b, xs, shape, weights, policy, scale, den_bounds, shift, rounds, balanced):
    def stage(decode):
        return _Stage(b, shape, weights, policy, decode, scale, den_bounds, shift, rounds, balanced)

    pre, cache = stage(False).forward(xs[:-1])
    dec, updated = stage(True).forward(xs[-1:], cache)
    return [*pre, *dec, updated]


def _trace(shape, policy, balanced=False, rounds=10):
    weights = {k: np.broadcast_to(0., s) for k, s in shape.weight_shapes.items()}
    def circuit(b, *xs):
        return _linked(b, xs, shape, weights, policy, MODEL_SCALE, TIGHT_DEN, 0.5, rounds, balanced)
    return ShapeBackend().trace(circuit, len(_split(shape.d_model, F)) + 1)


def _hot_pairs(freq, limit):
    """Drop rare keys only when every removed rotation is still a sum of two live keys."""
    hot = set(freq)
    order = sorted(freq, key=lambda k: (freq[k], -abs(k), k))
    pairs = {}
    for key in order:
        if len(hot) <= limit:
            break
        trial = hot - {key}
        changed = {}
        for k in [key] + [old for old, pair in pairs.items() if key in pair]:
            choices = [(a, _signed(k - a)) for a in trial if _signed(k - a) in trial]
            if not choices:
                break
            changed[k] = max(choices, key=lambda p: (min(freq[a] for a in p), sum(freq[a] for a in p), p))
        else:
            hot = trial
            pairs.update(changed)
    return pairs


@lru_cache(maxsize=32)
def _schedule(shape):
    options = []
    base = _Rotations(None, record=True)
    uncompressed = _trace(shape, base)
    limit = min(116, int(uncompressed["unique_rot_keys"] * 0.8))
    for baby in (16, 32):
        policy = _Rotations(baby, record=True)
        cost = _trace(shape, policy)
        freq = sum(policy.stats.values(), Counter())
        pairs = _hot_pairs(freq, limit)
        options.append((len(freq) - len(pairs), cost["rotations"] + sum(freq[k] for k in pairs), baby, pairs))
    _, _, baby, pairs = min(options)
    return baby, pairs


def rotation_report(shape=MLAShape(), *, compact_rotations=True, balanced=True, rounds=10):
    baby, pairs = _schedule(shape) if compact_rotations else (None, {})
    policy = _Rotations(baby, pairs, record=True)
    cost = _trace(shape, policy, balanced, rounds)
    sources = {k: dict(rotations=sum(v.values()), unique=len(v), steps=dict(sorted(v.items())))
               for k, v in policy.stats.items()}
    return dict(cost, baby=baby, substitutions={str(k): list(v) for k, v in pairs.items()}, sources=sources)


class Hybrid:
    """Callable linked circuit, including transient expanded KV and a 512+64 latent cache."""

    def __init__(self, weights, *, t=32, d_model=1536, n_heads=16, d_latent=512, d_rope=64,
                 scale=MODEL_SCALE, compact_rotations=True, den_bounds=TIGHT_DEN,
                 shift=0.5, rounds=10, balanced=True):
        self.shape = MLAShape(t, d_model, n_heads, d_latent, d_rope)
        self.weights = self.shape.weights(weights)
        if type(compact_rotations) is not bool or type(balanced) is not bool:
            raise ValueError("expected boolean rotation and balancing options")
        if not np.isfinite(scale) or scale <= 0 or not np.isfinite(shift):
            raise ValueError("invalid attention scale or centering")
        reciprocal_factors(den_bounds, rounds)
        self.options = float(scale), tuple(den_bounds), float(shift), rounds, balanced
        self.rot = _Rotations(*_schedule(self.shape)) if compact_rotations else _Rotations(None)

    def __call__(self, b, *xs):
        if b.slots != SLOTS or len(xs) != len(_split(self.shape.d_model, F)) + 1:
            raise ValueError("invalid MLA input pages")
        return _linked(b, xs, self.shape, self.weights, self.rot, *self.options)


def mla_hybrid(b, *xs, weights, **config):
    return Hybrid(weights, **config)(b, *xs)
