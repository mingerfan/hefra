# Derived from: benchmarks/resnet20_staged/bsgs_ops.py (stride-1 subset)
# Derived from: benchmarks/resnet20_staged/poly_act.py (ReLU-only recipes)
# Derived from: benchmarks/resnet20_staged/resnet20_arch.py (Stage 1 BasicBlocks)
"""Single-ciphertext, same-shape 3x3 convolution and leveled residuals."""

from dataclasses import dataclass
from math import isqrt, pi, prod
from typing import Protocol, TypeVar

import numpy as np


Ct = TypeVar("Ct")


class FheEngine(Protocol[Ct]):
    """Immutable handles and float64 plaintext vectors of length slots.

    Products are pre-rescale; ciphertext products must be relinearized.
    add/sub require matching levels/scales. align_add may adjust a temporary
    on the shallower branch, but consumes no level below the deeper operand.
    poly_act implements the recipe tree in poly_act.eval_poly.
    """

    slots: int

    def add(self, a: Ct, b: Ct) -> Ct: ...
    def sub(self, a: Ct, b: Ct) -> Ct: ...
    def mul(self, a: Ct, b: Ct) -> Ct: ...
    def square(self, a: Ct) -> Ct: ...
    def mul_plain(self, a: Ct, vec: np.ndarray) -> Ct: ...
    def add_plain(self, a: Ct, vec: np.ndarray) -> Ct: ...
    def rotate(self, a: Ct, step: int) -> Ct: ...
    def rescale(self, a: Ct) -> Ct: ...
    def mod_drop(self, a: Ct, target_level: int) -> Ct: ...
    def align_add(self, a: Ct, b: Ct) -> Ct: ...
    def poly_act(self, a: Ct, coeffs: tuple[float, ...]) -> Ct: ...


class PlaintextFheEngine:
    """Float64 slot simulation, without CKKS quantization. Counts uses, not encodings."""

    def __init__(self, slots):
        self.slots = slots
        self.rotation_count = self.plaintext_count = 0
        self.rotation_steps = set()

    add = align_add = staticmethod(np.add)
    sub = staticmethod(np.subtract)
    mul = staticmethod(np.multiply)
    square = staticmethod(np.square)

    def mul_plain(self, a, vec):
        self.plaintext_count += 1
        return a * vec

    def add_plain(self, a, vec):
        self.plaintext_count += 1
        return a + vec

    def rotate(self, a, step):
        self.rotation_count += 1
        self.rotation_steps.add(step)
        return np.roll(a, -step)

    def rescale(self, a):
        return a

    def mod_drop(self, a, target_level):
        return a

    def poly_act(self, a, coeffs):
        return eval_poly(self, a, coeffs)


@dataclass(frozen=True)
class Layout:
    shape: tuple[int, ...]
    slots: int

    def __post_init__(self):
        if not self.shape or min(self.shape) < 1 or self.size > self.slots:
            raise ValueError(f"shape {self.shape} does not fit in {self.slots} slots")

    @property
    def size(self):
        return prod(self.shape)

    def pack(self, x):
        if np.shape(x) != self.shape:
            raise ValueError(f"expected shape {self.shape}, got {np.shape(x)}")
        result = np.zeros(self.slots)
        result[:self.size] = np.ravel(x)
        return result

    def unpack(self, vec):
        if np.shape(vec) != (self.slots,):
            raise ValueError(f"expected {self.slots} slots")
        return vec[:self.size].reshape(self.shape)


def _step(d, slots):
    # Canonical signed representative; never request an identity EVK.
    return (d + slots // 2) % slots - slots // 2


def _rotate(engine, a, d):
    return engine.rotate(a, d) if d else a


def _sum(engine, acc, term):
    return term if acc is None else engine.add(acc, term)


def _split(index, width):
    baby = index % width
    return baby, index - baby


def _width(count):
    return 1 + isqrt(count - 1)


class BsgsPlan:
    """Terms (outer, giant, baby, dst, weight), with src = dst+outer+giant+baby.

    Move each diagonal mask to dst+outer+giant *before* multiplying the
    baby rotation. The two post-rotations then move products back to dst.
    Store masks sparsely and materialize one vector per multiply, not S².
    """

    def __init__(self, slots, terms):
        self.slots = slots
        self.groups = {}
        for outer, giant, baby, dst, weight in terms:
            outer, giant, baby = (_step(d, slots) for d in (outer, giant, baby))
            group = self.groups.setdefault(outer, {}).setdefault(giant, {})
            group.setdefault(baby, []).append(((dst + outer + giant) % slots, weight))
        self.babies = sorted({b for giants in self.groups.values()
                              for diagonals in giants.values() for b in diagonals})

    def required_rotations(self):
        return (set(self.babies) | self.groups.keys() |
                {g for giants in self.groups.values() for g in giants}) - {0}

    def __call__(self, engine, a):
        if engine.slots != self.slots:
            raise ValueError("engine slot count does not match plan")
        babies = {b: _rotate(engine, a, b) for b in self.babies}
        result = None
        for outer, giants in self.groups.items():
            outer_sum = None
            for giant, diagonals in giants.items():
                acc = None
                for baby, parts in diagonals.items():
                    mask = np.zeros(self.slots)
                    # Colliding shifts may share a mask. The compiler emits
                    # disjoint destinations within any physical diagonal.
                    for idx, val in parts:
                        mask[idx] = val
                    acc = _sum(engine, acc, engine.mul_plain(babies[baby], mask))
                outer_sum = _sum(engine, outer_sum, _rotate(engine, acc, giant))
            result = _sum(engine, result, _rotate(engine, outer_sum, outer))
        if result is None:  # All-zero map; retain the same level cost.
            result = engine.mul_plain(a, np.zeros(self.slots))
        return engine.rescale(result)


def _channel_terms(weights, spatial, plane, slots):
    """For each tap, BSGS the input/output channel differences.

    Babies are shared across taps, and the tap rotation is hoisted after the
    giant sum. Keys scale as O(sqrt(Cin+Cout)) plus the spatial tap keys.
    """
    cout, cin = weights.shape[:2]
    cyclic = slots % plane == 0 and slots // plane < cin + cout - 1
    width = _width(slots // plane if cyclic else cin + cout - 1)
    oc = np.arange(cout)
    for ky, kx, tap, pixels in spatial:
        if not pixels.size:
            continue
        for d in range(1 - cout, cin):
            ic = oc + d
            o = oc[(ic >= 0) & (ic < cin)]
            val = weights[o, o + d, ky, kx]
            keep = val != 0
            if np.any(keep):
                b, g = _split(d % (slots // plane) if cyclic else d, width)
                dst = o[keep, None] * plane + pixels
                yield tap, g * plane, b * plane, dst, val[keep, None]


@dataclass(frozen=True)
class PackedConv:
    layout: Layout
    plan: BsgsPlan
    bias: np.ndarray
    depth = 1

    def required_rotations(self):
        return self.plan.required_rotations()

    def __call__(self, engine, x):
        return engine.add_plain(self.plan(engine, x), self.bias)


def packed_conv2d(layout, weights, bias):
    c, h, w = layout.shape
    if weights.shape != (c, c, 3, 3) or bias.shape != (c,):
        raise ValueError("expected same-shape 3x3 weights and channel bias")
    spatial = []
    for ky, dy in enumerate((-1, 0, 1)):
        for kx, dx in enumerate((-1, 0, 1)):
            y = np.arange(max(0, -dy), min(h, h - dy))
            x = np.arange(max(0, -dx), min(w, w - dx))
            spatial.append((ky, kx, dy * w + dx, (y[:, None] * w + x).ravel()))
    plan = BsgsPlan(layout.slots, _channel_terms(weights, spatial, h * w, layout.slots))
    return PackedConv(layout, plan, layout.pack(np.broadcast_to(bias[:, None, None], layout.shape)))


def conv2d(x, weights, bias=None, *, stride=1, pad=0):
    """Independent direct NumPy cross-correlation on CHW (no slot operations)."""
    k = weights.shape[-1]
    padded = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (k, k), axis=(1, 2))
    y = np.einsum("cyxij,ocij->oyx", windows[:, ::stride, ::stride], weights)
    return y if bias is None else y + bias[:, None, None]


def fold_batch_norm(weights, bias, gamma, beta, mean, var, eps=1e-5):
    scale = gamma / np.sqrt(var + eps)
    return weights * scale[:, None, None, None], beta + scale * ((0 if bias is None else bias) - mean)


@dataclass(frozen=True)
class Recipe:
    coeffs: tuple[float, ...]
    degree: int                 # degree budget, including the trailing zero
    depth: int                  # includes mul_plain/rescale levels
    eps: float                  # uniform absolute error bound on [-1, 1]

    def __call__(self, x):
        return np.polynomial.polynomial.polyval(x, self.coeffs)


def recipe(degree=3):
    if degree == 3:
        # Minimax: error alternates at -1, -1/2, 0, 1/2, 1.
        return Recipe((1 / 16, 1 / 2, 1 / 2, 0.0), 3, 2, 1 / 16)
    if degree == 7:
        # Chebyshev series truncated at T6, with telescoping tail bound.
        coeffs = (1 / (7 * pi), 0.5, 24 / (7 * pi), 0.0,
                  -80 / (21 * pi), 0.0, 64 / (35 * pi), 0.0)
        return Recipe(coeffs, 7, 3, 1 / (7 * pi) + 1e-13)
    raise ValueError("degree budget must be 3 or 7")


def eval_poly(engine, a, coeffs):
    """Odd/even Paterson–Stockmeyer tree: (c4+c6*u)*u²+c2*u+c1*x+c0.

    ``mul`` and ``square`` return relinearized products before rescale;
    ``align_add`` matches levels/scales without increasing depth.
    """
    if len(coeffs) not in (4, 8) or any(coeffs[3::2]):
        raise ValueError("expected a degree-3 or degree-7 odd/even recipe")
    c0, c1, c2 = coeffs[:3]

    def scale(ct, coefficient):
        return engine.rescale(engine.mul_plain(ct, np.full(engine.slots, coefficient)))

    u = engine.rescale(engine.square(a))
    result = engine.align_add(scale(a, c1), scale(u, c2))
    if len(coeffs) == 8:
        u2 = engine.rescale(engine.square(u))
        high = engine.add_plain(scale(u, coeffs[6]), np.full(engine.slots, coeffs[4]))
        result = engine.align_add(result, engine.rescale(engine.mul(high, u2)))
    if c0:
        result = engine.add_plain(result, np.full(engine.slots, c0))
    return result


def activate(engine, a, plan, size):
    """Pass the certified recipe unchanged; subtract its constant on zero padding."""
    result = engine.poly_act(a, plan.coeffs)
    if size == engine.slots:
        return result
    tail = np.zeros(engine.slots)
    tail[size:] = -plan.coeffs[0]
    return engine.add_plain(result, tail)


@dataclass(frozen=True)
class BasicBlock:
    conv1: PackedConv
    conv2: PackedConv
    act: Recipe

    @property
    def depth(self):
        return self.conv1.depth + self.conv2.depth + 2 * self.act.depth

    def required_rotations(self):
        return self.conv1.required_rotations() | self.conv2.required_rotations()

    def __call__(self, engine, x):
        size = self.conv1.layout.size
        a = activate(engine, self.conv1(engine, x), self.act, size)
        merged = engine.align_add(self.conv2(engine, a), x)
        return activate(engine, merged, self.act, size)


@dataclass(frozen=True)
class Stage:
    layout: Layout
    blocks: tuple[BasicBlock, ...]
    # Retain folded weights for the independent direct NumPy check.
    weights: tuple[tuple[tuple[np.ndarray, np.ndarray], ...], ...]

    @property
    def depth(self):
        return sum(block.depth for block in self.blocks)

    def required_rotations(self):
        return set().union(*(block.required_rotations() for block in self.blocks))

    def __call__(self, engine, x):
        for block in self.blocks:
            x = block(engine, x)
        return x

    def direct(self, x):
        for block, ((w1, b1), (w2, b2)) in zip(self.blocks, self.weights):
            a = block.act(conv2d(x, w1, b1, pad=1))
            x = block.act(x + conv2d(a, w2, b2, pad=1))
        return x


def _seeded_conv(rng, gain):
    gamma = rng.uniform(0.8, 1.2, 16)
    var = rng.uniform(0.7, 1.3, 16)
    mean = rng.uniform(-0.02, 0.02, 16)
    scale = gamma / np.sqrt(var + 1e-5)
    w = rng.normal(size=(16, 16, 3, 3))
    w = gain * w / np.abs(w).sum(axis=(1, 2, 3), keepdims=True)
    raw = w / scale[:, None, None, None]
    beta = mean * scale + rng.uniform(-0.005, 0.005, 16)
    return fold_batch_norm(raw, None, gamma, beta, mean, var)


def seeded_fixture(blocks=2, slots=16384, *, width=32, degree=3, seed=20):
    if blocks not in (1, 2):
        raise ValueError("B2 requires 1 or 2 BasicBlocks")
    layout = Layout((16, width, width), slots)
    act = recipe(degree=degree)
    kernels = []
    plans = []
    for index in range(blocks):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 1, index]))
        pair = (_seeded_conv(rng, 0.30), _seeded_conv(rng, 0.15))
        kernels.append(pair)
        plans.append(BasicBlock(*(packed_conv2d(layout, w, b) for w, b in pair), act))
    x = np.random.default_rng(seed).uniform(-0.35, 0.35, layout.shape)
    return Stage(layout, tuple(plans), tuple(kernels)), x
