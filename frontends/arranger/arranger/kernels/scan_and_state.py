"""Inclusive affine scans and two-head KDA state updates on ciphertexts."""

from functools import reduce
from operator import add

import numpy as np

from .slots import sum_slots, sum_slots_target


def _check_length(length, capacity):
    if type(length) is not int or length < 2 or length & (length - 1) or capacity % length:
        raise ValueError(f"length must be a power of two >= 2 dividing {capacity}")


def affine_scan_kogge_stone(backend, a, u, *, length):
    """Compute every h[t] = a[t]*h[t-1] + u[t], h[-1]=0, time contiguous.

    One plaintext mask zeros the first decay of every segment. All products
    that would wrap around a segment boundary then contain a zero factor.
    """
    _check_length(length, backend.slots)
    a = a * backend.const(np.arange(backend.slots) % length != 0)
    step = 1
    while step < length:
        u = u + a * u.rotate(-step)
        if 2 * step < length:
            a = a * a.rotate(-step)
        step *= 2
    return u


_DIM = 128
_STRIDE = 2 * _DIM


def _check_state(backend):
    if backend.slots != _DIM * _STRIDE:
        raise ValueError("compact KDA needs 32768 slots for [128 keys, 2 heads, 128 values]")


def kda_decode_step_compact(backend, q, k, alpha, v, beta, state_prev):
    """Return (readout, next_state) in [key, head, value] order.

    Broadcast q, k and alpha along values, v along keys and beta along
    both axes. The readout is repeated along keys. State is never unpacked.
    """
    _check_state(backend)
    pred = state_prev * alpha
    err = v - sum_slots(backend, pred * k, _DIM, _STRIDE)
    state = pred + (beta * k) * err
    return sum_slots(backend, q * state, _DIM, _STRIDE), state


class _WYTile:
    """A chunk occupies a repeated square tile within each head."""

    def __init__(self, backend, size):
        self.backend = backend
        self.size = size
        slot = np.arange(backend.slots)
        self.row = slot // _STRIDE % size
        self.col = slot % size

    def column(self, x, i):
        # The complement target broadcasts the selected column without
        # carrying any values across adjacent tiles.
        selected = x * self.backend.const(self.col == i)
        return sum_slots_target(self.backend, selected, self.size, 1, self.size - 1 - i)

    def transpose(self, x):
        # [lag,h,t] -> [t,h,lag] via 2*C-1 diagonals and shared small rotations.
        step = 1 << (self.size.bit_length() // 2)
        stride = _STRIDE - 1
        baby = [x.rotate(i * stride) for i in range(step)]
        diff = self.col - self.row

        def group(start):
            giant = start * stride
            parts = (ct * self.backend.const(np.roll(diff == start + i, giant))
                     for i, ct in enumerate(baby) if start + i > -self.size)
            return reduce(add, parts).rotate(giant)

        return reduce(add, map(group, range(-self.size, self.size, step)))

    def state_dot(self, left, state):
        # [d,h,t]^T [d,h,v] -> [t,h,v].
        return reduce(add, (sum_slots(self.backend, self.column(left, i) * state, _DIM, _STRIDE)
                            * self.backend.const(self.row == i) for i in range(self.size)))

    def triangular(self, x, lagged, start):
        terms = (sum_slots(self.backend, x * lagged[j], _DIM, _STRIDE)
                 * self.backend.const((self.row == j) & (self.col >= j))
                 for j in range(start, self.size))
        return self.transpose(reduce(add, terms))

    def solve(self, p, y):
        # P is strictly lower triangular. Repeated (I + P)y and P <- P^2
        # double the first nonzero lag until P vanishes, even for zero decays.
        step = 1
        while step < self.size:
            result, square = y, None
            for j in range(step, self.size):
                a = self.column(p, j)
                result = result + a * y.rotate(-_STRIDE * j)
                if j + step < self.size:
                    # In lag coordinates, P[t,j] * P[t-j,r-j] contributes to P^2[t,r].
                    rhs = p.rotate(-(_STRIDE + 1) * j) * self.backend.const(self.col >= j + step)
                    term = a * rhs
                    square = term if square is None else square + term
            p, y = square, result
            step *= 2
        return y


def kda_prefill_wy_compact(backend, q, k, alpha, v, beta, state_prev, *, chunk_size=32):
    """Division-free KDA prefill returning all readouts and the final state.

    Pack q, k, alpha as [key, head, time] repeated along time to 128,
    v and beta as [time, head, value] repeated along time to 128. Broadcast
    scalar per-head beta along values. The outputs use the v layout and the
    decode-compatible [key, head, value] state layout, respectively.
    """
    _check_state(backend)
    _check_length(chunk_size, _DIM)
    tile = _WYTile(backend, chunk_size)
    # lagged[j,t] = k[t-j] * product(alpha[t-j+1:t+1]).
    # Balanced products share powers between the diagonals and initial carry.
    powers = {1: alpha}
    lagged = {0: k}
    prefix = alpha * backend.const(tile.col == 0)
    for n in range(2, chunk_size + 1):
        half = n // 2
        powers[n] = powers[half] * powers[n - half].rotate(-half)
        lagged[n - 1] = powers[half] * lagged[n - 1 - half].rotate(-half)
        prefix = prefix + powers[n] * backend.const(tile.col == n - 1)

    gram = tile.triangular(k, lagged, 1)
    read = tile.triangular(q, lagged, 0)
    rhs = beta * (v - tile.state_dot(k * prefix, state_prev))
    delta = tile.solve(-(beta * gram), rhs)
    out = tile.state_dot(q * prefix, state_prev)
    last = chunk_size - 1
    state = tile.column(powers[chunk_size], last) * state_prev
    for i in range(chunk_size):
        out = out + tile.column(read, i) * delta.rotate(-_STRIDE * i)
        update = sum_slots(backend, delta * backend.const(tile.row == i), chunk_size, _STRIDE)
        state = state + tile.column(lagged[last - i], last) * update
    return out, state
