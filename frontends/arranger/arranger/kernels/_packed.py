"""Shared reductions, balanced polynomials and shape-only tracing for packed kernels."""

from collections import Counter
from functools import reduce
from operator import add

import numpy as np

from ..backends.base import _Plain, run_program
from ..backends.dag import DagBackend


SLOTS = 32768


def total(values):
    return reduce(add, values)


def he_sum(x, n, stride):
    """Sum a power-of-two axis with a doubling schedule."""
    if n < 1 or n & (n - 1):
        raise ValueError("reduction width must be a power of two")
    for j in range(n.bit_length() - 1):
        x = x + x.rotate(int(stride) << j)
    return x


def split_eval(b, x, coef):
    # 2 T_m T_i = T_(m+i) + T_(m-i), including the non-symmetric
    # constant case separately. Continue to linear leaves: CP costs 1.
    n = len(coef)
    assert n >= 2 and n & (n - 1) == 0
    power = {1: x}
    j = 2
    while j < n:
        t = power[j // 2] * power[j // 2]
        power[j] = t + t - 1.0
        j *= 2

    def const(c):
        return float(c) if np.ndim(c) == 0 else b.const(c)

    def visit(c):
        if len(c) == 2:
            return x * const(c[1]) + const(c[0])
        m = len(c) // 2
        lo, hi = c[:m].copy(), c[m:].copy()
        lo[1:] -= hi[:0:-1]
        hi[1:] *= 2
        return visit(lo) + power[m] * visit(hi)

    return visit(coef)


class ShapeBackend(DagBackend):
    """A symbolic trace that does not materialize model constants or run the simulator."""

    shape_only = True

    def __init__(self):
        super().__init__(SLOTS)
        self.steps = {}

    def const(self, vec):
        return _Plain(self, None, "shape")

    def _apply(self, kind, left, right=None, *, step=None):
        value = super()._apply(kind, left, right, step=step)
        if kind == "rot":
            self.steps[value.nid] = step
        return value

    def trace(self, circuit, n_inputs):
        outputs = run_program(self, circuit, n_inputs)
        live = {v.nid for v in outputs}
        depth = max(self._depth[v] for v in live)
        for i in reversed(range(len(self.kind))):
            if i in live:
                live.update(self.args[i])
        ops = Counter(self.kind[i] for i in live)
        keys = {step for i, step in self.steps.items() if i in live}
        # Upper estimate before coefficient deduplication, one f64 slab per plaintext operand.
        plains = sum(len(self.args[i]) == 1 and self.kind[i] in ("add", "sub", "mul_cp") for i in live)
        return dict(max_depth=depth, cc=ops["mul_cc"], cp=ops["mul_cp"], rotations=ops["rot"],
                    unique_rot_keys=len(keys), inputs=n_inputs, outputs=len(outputs),
                    estimated_slab_gib=round(plains * 65536 * 8 / 2**30, 5))
