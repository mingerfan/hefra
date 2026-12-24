"""R5 Chebyshev interpolation and its specified small-step/giant-step evaluation.

Exact GELU uses math.erf through np.vectorize, as in R3's NumPy analyzer.
"""

import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from .layout import KernelError
from .slots import accumulate
from ..paths import DACAPO_ROOT


MINIMAX_DATA = DACAPO_ROOT / "python/poly/poly/data/sgn151527.txt"
MINIMAX_SETS = {(15, 15, 27): ((0, 16, 2.0), (16, 32, 1.7), (32, 60, 2.0))}


@lru_cache()
def minimax_coeffs(degrees: tuple) -> list[np.ndarray]:
    if degrees not in MINIMAX_SETS:
        raise KernelError(f"minimax_comp supports degrees {sorted(MINIMAX_SETS)}")
    if not MINIMAX_DATA.is_file():
        raise KernelError(
            "minimax_comp coefficient table unavailable on this host; use method='cheb' or 'remez'"
        )
    values = np.asarray([float(line.strip()) for line in MINIMAX_DATA.read_text().splitlines()])
    return [values[start:end]/divisor for start, end, divisor in MINIMAX_SETS[degrees]]


def act_minimax(b, x, degrees: tuple, domain: tuple[float, float], *, coefficients=None):
    lo, hi = domain
    if not (hi > 0 and lo == -hi):
        raise KernelError("minimax_comp requires a symmetric domain (-B, B)")
    s = x*(1.0/hi)
    for c in minimax_coeffs(degrees) if coefficients is None else coefficients:
        s = cheb_eval(b, s, c)
    return x*(s+0.5)


def _gelu(x):
    return 0.5*x*(1+np.vectorize(math.erf, otypes=[np.float64])(x/math.sqrt(2)))


EXACT = {
    "relu": lambda x: np.maximum(x, 0),
    "silu": lambda x: x/(1+np.exp(-x)),
    "gelu": _gelu,
    "quick_gelu": lambda x: x / (1 + np.exp(-1.702*x)),
    "gelu_tanh": lambda x: 0.5*x*(1.0+np.tanh(math.sqrt(2.0/math.pi)*(x+0.044715*x**3))),
    "hardswish": lambda x: x*np.clip(x+3.0, 0.0, 6.0)/6.0,
    "hardsigmoid": lambda x: np.clip(x/6.0+0.5, 0.0, 1.0),
    "sigmoid": lambda x: 1/(1+np.exp(-x)),
    "softplus": lambda x: np.logaddexp(0.0, x),
    "tanh": np.tanh,
    "exp": np.exp,
}


SMOOTH_GATES = frozenset(("gelu", "gelu_tanh", "quick_gelu", "silu"))


def smooth_degrees(fn, bound):
    """Resolve the transition near zero without a long polynomial on the entire domain."""
    gain = 0.30 if fn != "silu" else 0.17
    stages = max(1, math.floor(math.log(bound * gain, 1.5)))
    return (3,) * stages + (31,)


@lru_cache(maxsize=128)
def smooth_coefficients(fn, degrees, bound):
    """Fit the final odd gate after repeated S(t) = (3t - t^3)/2.

    S maps [-1,1] to itself, with zero derivative at both endpoints.
    Its inverse on that interval is 2 sin(arcsin(t)/3). Only fitting uses
    this inverse. Evaluation uses the cubic stages and the fitted gate.
    """
    if fn not in SMOOTH_GATES or not bound > 0 or any(d != 3 for d in degrees[:-1]):
        raise KernelError("invalid smooth activation composition")

    def gate(u):
        for _ in degrees[:-1]:
            u = 2 * np.sin(np.arcsin(u) / 3)
        x = bound * u
        return EXACT[fn](x) / x - 0.5

    # An odd degree uses an even number of interpolation nodes (none at zero).
    if degrees[-1] % 2 == 0:
        raise KernelError("expected odd final gate degree")
    c = np.polynomial.chebyshev.chebinterpolate(gate, degrees[-1])
    c[::2] = 0.
    c.flags.writeable = False
    stage = (0., 1.125, 0., -0.125)  # Chebyshev representation of S
    return (stage,) * (len(degrees) - 1) + (c,)


def cheb_fit(fn: str, deg: int, lo: float, hi: float) -> np.ndarray:
    # A variance has a positive lower bound. Keep this restricted target
    # separate from activations that can run on arbitrary signed slots.
    target = (lambda x: 1.0/np.sqrt(x)) if fn == "rsqrt" and lo > 0 else EXACT.get(fn)
    if target is None or type(deg) is not int or not 1 <= deg <= 255 or not lo < hi:
        raise KernelError("Chebyshev fit requires a supported function, degree 1..255 and lo < hi")
    return np.polynomial.chebyshev.chebinterpolate(lambda u: target(((hi-lo)*u+(hi+lo))/2), deg)


def cheb_fit_even_relu(deg: int, bound: float, *, alpha: float = 0.1) -> np.ndarray:
    if type(deg) is not int or not 4 <= deg <= 254 or deg % 2:
        raise KernelError("Even ReLU fit requires an even degree in 4..254")
    try:
        valid = math.isfinite(bound) and bound > 0 and math.isfinite(alpha) and alpha > 0
    except TypeError as exc:
        raise KernelError("Even ReLU fit requires finite positive bound and alpha") from exc
    if not valid:
        raise KernelError("Even ReLU fit requires finite positive bound and alpha")
    u = np.linspace(0.0, 1.0, 4001)
    w = 2.0 * u * u - 1.0
    y = 0.5 * bound * u
    sw = np.sqrt(1.0 / (u + alpha))
    vandermonde = np.polynomial.chebyshev.chebvander(w, deg // 2)
    c_w, *_ = np.linalg.lstsq(vandermonde * sw[:, None], y * sw, rcond=None)
    coeffs = np.zeros(deg + 1, dtype=np.float64)
    coeffs[0::2] = c_w
    coeffs[1] = 0.5 * bound
    return coeffs


def cheb_eval(b, u, coeffs):
    coeffs = np.asarray(coeffs, dtype=float)
    if coeffs.ndim != 1 or len(coeffs) < 2:
        raise KernelError("Chebyshev evaluation requires degree >= 1")
    if len(coeffs) >= 5 and np.all(coeffs[3::2] == 0.0) and np.any(coeffs[2::2] != 0.0):
        s = u * u
        w = s + s - 1.0
        even = cheb_eval(b, w, coeffs[0::2])
        c1 = float(coeffs[1])
        return even + u * c1 if c1 != 0.0 else even
    d = len(coeffs)-1
    l = max(1, (d+1).bit_length()//2)
    g = 2**l
    T = {1: u}
    for j in range(2, g+1):
        if j % 2 == 0:
            s = T[j//2]*T[j//2]
            T[j] = s+s-1.0
        else:
            h = j//2
            q = T[h]*T[h+1]
            T[j] = q+q-T[1]
    m = 0
    while g*2**m <= d:
        m += 1
    G = {g: T[g]}
    for i in range(1, m):
        prev = G[g*2**(i-1)]
        s = prev*prev
        G[g*2**i] = s+s-1.0

    def base(c):
        out = None
        for j in range(1, len(c)):
            if c[j] != 0:
                out = accumulate(out, T[j]*float(c[j]))
        c0 = float(c[0]) if len(c) else 0.0
        if out is None:
            return c0
        return out+c0 if c0 != 0.0 else out

    def rec(c, level):
        c = np.trim_zeros(np.asarray(c, float), 'b')
        if len(c) <= g:
            return base(c)
        k = g*2**level
        while k >= len(c):
            level -= 1
            k = g*2**level
        q, r = np.polynomial.chebyshev.chebdiv(c, [0]*k+[1])
        hq = rec(q, level-1)
        hr = rec(r, level-1)
        t = G[k]*hq if isinstance(hq, float) else hq*G[k]
        return t+hr if not isinstance(hr, float) or hr != 0.0 else t

    try:
        result = rec(coeffs, m-1)
    finally:
        # Break the recursive closure's cycle so its slot arrays are released
        # immediately even when many validation batches run back-to-back.
        del rec
    if isinstance(result, float):
        raise KernelError("Chebyshev coefficients reduce to a constant")
    return result


def act_cheb(b, x, fn: str, deg: int, domain: tuple[float, float], *, coefficients=None):
    lo, hi = domain
    coeffs = cheb_fit(fn, deg, lo, hi) if coefficients is None else coefficients
    a = 2/(hi-lo)
    c = -(hi+lo)/(hi-lo)
    u = x*a if c == 0.0 else x*a+c
    return cheb_eval(b, u, coeffs)
