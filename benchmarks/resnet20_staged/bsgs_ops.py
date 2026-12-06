"""Packed linear algebra. Slot i of rotate(x, k) is x[(i+k) % S] (Hefra sign)."""

from dataclasses import dataclass
from math import isqrt, prod
from typing import Protocol, TypeVar

import numpy as np

if __package__:
    from .poly_act import eval_poly
else:
    from poly_act import eval_poly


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


@dataclass
class PackedLinear:
    input: Layout
    output: Layout
    paths: tuple[tuple[BsgsPlan, ...], ...]
    bias: np.ndarray | None = None

    @property
    def depth(self):
        return max(map(len, self.paths))

    def required_rotations(self):
        return set().union(*(plan.required_rotations() for path in self.paths for plan in path))

    def __call__(self, engine, a):
        result = None
        for path in self.paths:
            value = a
            for plan in path:
                value = plan(engine, value)
            result = value if result is None else engine.align_add(result, value)
        return result if self.bias is None else engine.add_plain(result, self.bias)


def _out_hw(h, w, k, stride, pad):
    if k not in (1, 3) or stride not in (1, 2) or not 0 <= pad <= k // 2:
        raise ValueError("supported: 1x1/3x3, stride 1/2, same or valid padding")
    return (h + 2 * pad - k) // stride + 1, (w + 2 * pad - k) // stride + 1


def _spatial(h, w, oh, ow, k, stride, pad):
    rows, cols = np.arange(oh) * stride, np.arange(ow) * stride
    for ky in range(k):
        for kx in range(k):
            dy, dx = ky - pad, kx - pad
            y = rows[(rows + dy >= 0) & (rows + dy < h)]
            x = cols[(cols + dx >= 0) & (cols + dx < w)]
            yield ky, kx, dy * w + dx, (y[:, None] * w + x).ravel()


def _repack(slots, channels, h, w, oh, ow, stride, offset):
    # Horizontal gather within each row, then row + channel compaction.
    # Splitting these maps avoids O(C*OH*OW) different diagonal masks.
    if stride != 1 and ow > 1:
        bases = np.arange(channels)[:, None] * h * w + np.arange(oh) * stride * w

        def columns():
            for x in range(ow):
                b, g = _split(x, _width(ow))
                yield 0, g * (stride - 1), b * (stride - 1), bases + x, 1.0

        yield BsgsPlan(slots, columns())

    def rows():
        dc, dy = h * w - oh * ow, stride * w - ow
        for c in range(channels):
            for y in range(oh):
                if dc == oh * dy:
                    b, g = _split(c * oh + y, _width(channels * oh))
                    baby, giant = b * dy, g * dy
                else:
                    bc, gc = _split(c, _width(channels))
                    by, gy = _split(y, _width(oh))
                    baby, giant = bc * dc + by * dy, gc * dc + gy * dy
                dst = (offset + c) * oh * ow + y * ow + np.arange(ow)
                yield 0, giant - offset * oh * ow, baby, dst, 1.0

    yield BsgsPlan(slots, rows())


def packed_conv2d(layout, weights, bias=None, *, stride=1, pad=0):
    cin, h, w = layout.shape
    cout, wc, k, kw = weights.shape
    if (cin, k) != (wc, kw):
        raise ValueError("expected weights of shape (Cout,Cin,K,K)")
    oh, ow = _out_hw(h, w, k, stride, pad)
    out = Layout((cout, oh, ow), layout.slots)
    spatial = tuple(_spatial(h, w, oh, ow, k, stride, pad))
    plane = h * w
    tile = layout.slots // plane
    paths = []
    # At a stride-2 transition Cout*H*W need not fit. Convolve a tile on
    # the input lattice, then compact to its final disjoint output slice.
    for offset in range(0, cout, tile):
        kernel = weights[offset:offset + tile]
        plan = BsgsPlan(layout.slots, _channel_terms(kernel, spatial, plane, layout.slots))
        repack = () if (oh, ow) == (h, w) and stride == 1 else tuple(
            _repack(layout.slots, len(kernel), h, w, oh, ow, stride, offset))
        paths.append((plan, *repack))
    packed_bias = None if bias is None else out.pack(np.broadcast_to(bias[:, None, None], out.shape))
    return PackedLinear(layout, out, tuple(paths), packed_bias)


def packed_fc(layout, weights, bias=None):
    cout, cin = weights.shape
    if layout.shape != (cin,):
        raise ValueError("FC requires a dense input vector")
    out = Layout((cout,), layout.slots)
    spatial = ((0, 0, 0, np.array([0])),)
    plan = BsgsPlan(layout.slots, _channel_terms(weights[:, :, None, None], spatial, 1, layout.slots))
    return PackedLinear(layout, out, ((plan,),), None if bias is None else out.pack(bias))


@dataclass
class AvgPool:
    input: Layout
    output: Layout
    gather: BsgsPlan
    plane: int
    width: int
    depth = 1

    def required_rotations(self):
        return (self.gather.required_rotations() |
                {_step(d, self.input.slots) for d in range(1, self.width)} |
                {_step(d, self.input.slots) for d in range(self.width, self.plane, self.width)})

    def __call__(self, engine, a):
        # Box reduction: shared baby sums + giant rotations (unit weights).
        # Only the slot at the start of each plane has the wanted window.
        babies = [a] + [engine.rotate(a, _step(b, engine.slots)) for b in range(1, self.width)]
        sums = [a]
        for b in babies[1:]:
            sums.append(engine.add(sums[-1], b))
        result = sums[-1]
        for g in range(self.width, self.plane, self.width):
            inner = sums[min(self.width, self.plane - g) - 1]
            result = engine.add(result, engine.rotate(inner, _step(g, engine.slots)))
        return self.gather(engine, result)


def packed_avgpool(layout):
    c, h, w = layout.shape
    plane = h * w
    out = Layout((c,), layout.slots)
    terms = ((0, g * (plane - 1), b * (plane - 1), np.array([i]), 1.0 / plane)
             for i in range(c) for b, g in [_split(i, _width(c))])
    return AvgPool(layout, out, BsgsPlan(layout.slots, terms), plane, _width(plane))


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
