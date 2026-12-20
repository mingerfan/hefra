"""CHW prefix, ideal zero padding. No assumption that encrypted padding is noiseless.

Derived from benchmarks/resnet20_staged/bsgs_ops.py (pre-rotated masks).
Here periodic copies fold channel differences, columns fuse into the first
map, and a four-way sparse gather saves three out of four row masks.
"""
from dataclasses import dataclass
from math import isqrt

import numpy as np

from . import scale_plan as p


def step(d, slots):
    return (int(d) + slots//2) % slots - slots//2


@dataclass
class Map:
    slots: int
    # t <- t + rotate(t,k), before applying the diagonal map
    copies: tuple
    groups: dict

    def masks(self):
        for g, group in self.groups.items():
            for b, parts in group.items():
                mask = np.zeros(self.slots)
                for indices, weights in parts:
                    mask[indices] = weights
                yield g, b, mask

    def rotations(self):
        return [*self.copies, *sorted({b for group in self.groups.values() for b in group if b}),
                *(g for g in self.groups if g)]

    def apply(self, x, q, ops):
        for k in self.copies:
            x = x + ops.rotate(x, k)
        babies = {0: x}
        result = acc = last = None

        def collect():
            value = ops.rotate(acc, last) if last else acc
            return value if result is None else result + value

        masks = self.masks()
        if ops is not Slots and (prepare := getattr(ops, '_prepare_literals', None)):
            # Only mask construction is pure lookahead. Emit the actual DSL
            # ops interleaved with rotations and reductions, as before.
            masks = prepare(masks)
        for g, b, mask in masks:
            if last is not None and g != last:
                result, acc = collect(), None
            last = g
            if b not in babies:
                babies[b] = ops.rotate(x, b)
            term = ops.mul_plain(babies[b], ops.encode(mask, scale=p.divisor(q)))
            acc = term if acc is None else acc + term
        if last is None:
            raise ValueError('empty linear map')
        return ops.rescale_next(collect())


class Slots:
    rotate = staticmethod(lambda x, k: np.roll(x, -k))
    mul_plain = staticmethod(np.multiply)
    encode = staticmethod(lambda x, *, scale: x)
    rescale_next = staticmethod(lambda x: x)


def diagonal_map(terms, slots, *, copies=(), direct=False):
    # Within a physical diagonal, different taps and wrapping channel pairs
    # have disjoint destinations. Keep sparse pieces until their one use.
    groups = {}
    for g, b, dst, weight in terms:
        if direct:
            g, b = 0, g+b
        g, b = step(g, slots), step(b, slots)
        groups.setdefault(g, {}).setdefault(b, []).append(((dst+g) % slots, weight))
    return Map(slots, tuple(step(k, slots) for k in copies), groups)


@dataclass
class PackedConv:
    maps: tuple[Map, ...]
    bias: np.ndarray | None
    active: int

    def apply(self, x, q=8, ops=Slots):
        for m in self.maps:
            x = m.apply(x, q, ops)
            q -= 1
        if self.bias is not None:
            x = x + ops.encode(self.bias, scale=p.D)
        return x


def pack(layer, h, *, slots=p.SLOTS, direct=False):
    """Build the two maps for downsampling or one for stride one.

    The direct variant is the nonperiodic B4.7.1 control. In the periodic
    variant x[Cin*H²:] must be zero in the ideal input, as produced by the
    preceding masked layer. Repeat only as far as (Cout+Cin-1)*H² or wrap.
    """
    cout, cin, k, kw = layer.w.shape
    stride = layer.stride
    plane = h*h
    if (min(h, cin, cout) < 1 or stride not in (1, 2) or h % stride or k != kw or k not in (1, 3)
            or max(cin, cout)*plane > slots or slots % plane):
        raise ValueError('invalid CHW geometry')
    w = h//stride
    copies = []
    # A projected skip uses only d=0. At the image port, Gate 1A has a
    # scalar bound over *all* slots: copying the stem would amplify that
    # bound eightfold. Keep signed differences until a masked output exists.
    periodic = not direct and k == 3 and cout == cin*stride
    if periodic:
        span = cin*plane
        while span < min(slots, (cout+cin-1)*plane):
            if 2*span > slots:
                raise ValueError('cyclic copy would overlap')
            copies.append(-span)
            span *= 2
    # Balance (#baby_channels * #column_offsets) vs 3 * #giant_channels.
    span_channels = cin if periodic else cin+cout-1
    width = max(1, isqrt(3*span_channels//(w+1 if stride == 2 else 3)))

    def taps():
        for d in range(1-cout, cin):
            oc = np.arange(max(0, -d), min(cout, cin-d))
            channel = d % cin if periodic else d
            baby = channel % width
            for ky in range(k):
                dy = ky-k//2
                y = np.arange(w)*stride
                rows = y[(0 <= y+dy) & (y+dy < h)]*h
                for kx in range(k):
                    dx = kx-k//2
                    weights = layer.w[oc, oc+d, ky, kx]
                    nz = weights != 0
                    if not nz.any():
                        continue
                    base = oc[nz, None]*plane + rows
                    cols = np.arange(w)
                    cols = cols[(0 <= cols*stride+dx) & (cols*stride+dx < h)]
                    for col in ([cols] if stride == 1 else cols):
                        shift = dx if stride == 1 else dx+int(col)
                        dest = base[:, :, None] + col
                        yield ((channel-baby)*plane+dy*h, baby*plane+shift, dest,
                               weights[nz, None, None])

    maps = [diagonal_map(taps(), slots, copies=copies, direct=direct)]
    if stride == 2:
        # t = r*w+x reads 4*r*w+x. Before masking, z' = sum_{b=0}^3
        # rot(z,3*b*w). At (16*a+b)*w+x only term b can be nonzero;
        # a single shift 12*a*w now serves four consecutive output rows.
        group = 1 if direct else 4
        rows = cout*w
        if rows % group or slots % (4*w):
            raise ValueError('incomplete four-row group')
        size = rows//group
        width2 = 1+isqrt(size-1)

        def gather():
            for i in range(size):
                b = i % width2
                dst = i*group*w + np.arange(group*w)
                yield (i-b)*3*group*w, b*3*group*w, dst, 1.

        maps.append(diagonal_map(gather(), slots, copies=() if direct else (3*w, 6*w), direct=direct))
    n = cout*w*w
    bias = None if layer.b is None else np.pad(np.repeat(layer.b, w*w), (0, slots-n))
    return PackedConv(tuple(maps), bias, n)
