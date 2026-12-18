"""B4.6.3d: conditional carry tails and scalar EvalMod errors, in cycles.

Plaintext only. No CKKS simulation, slot error, security or failure certificate.
See sse-analysis.md for the two distinct models and the sampling domains.
"""
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import cache
import json
import math
from numbers import Integral, Real

import numpy as np

if __package__:
    from .evalmod import coefficients
else:
    from evalmod import coefficients


N, CALLS = 65536, 18
WEIGHTS = (32, 48, 64)
CANDIDATES = ((30, 3, 16), (30, 3, 17), (30, 4, 17), (22, 3, 12), (22, 4, 17))
GUARD = Fraction(1, 32)


def uniform_tail(n, threshold):
    """Exact P(|sum of n iid U(-1/2,1/2)| > threshold), not an RLWE law."""
    if n < 1 or threshold < 0:
        raise ValueError('expected a positive term count and nonnegative threshold')
    # Irwin-Hall CDF from the near endpoint, with exact cancellation.
    z = Fraction(n, 2) - Fraction(threshold)
    if z <= 0:
        return Fraction(0)
    total = sum((-1)**j * math.comb(n, j) * (z-j)**n for j in range(math.floor(z)+1))
    return 2*total / math.factorial(n)


def _unions(probability):
    ring = min(1, N*probability)
    network = min(1, CALLS*N*probability)
    return dict(per_coefficient=float(probability), ring_union=float(ring), calls_18_union=float(network),
                log2_ring_union=math.log2(ring) if ring else None,
                log2_calls_18_union=math.log2(network) if network else None)


def tail_study():
    """In the surrogate only, X is the sum and I is round(X), ties almost surely absent."""
    rows = []
    for h in WEIGHTS:
        for k in sorted({k for _, _, k in CANDIDATES}):
            rows.append(dict(H=h, deterministic_max_abs_carry=h//2, K=k,
                             abs_carry_ge_k=_unions(uniform_tail(h+1, k-Fraction(1, 2))),
                             abs_carry_gt_k=_unions(uniform_tail(h+1, k+Fraction(1, 2))),
                             abs_phase_gt_k=_unions(uniform_tail(h+1, k)),
                             abs_phase_gt_k_minus_guard=_unions(uniform_tail(h+1, k-GUARD))))
    return rows


@cache
def _coefficients(degree, da, k):
    # Generate the angle and Bessel series with guard digits before casting to
    # complex128. The same expansion as evalmod.py, not its full-range scaling.
    with localcontext() as ctx:
        ctx.prec = 80
        pi = Decimal('3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986')
        return coefficients(2*pi*k/(1 << da))[:degree+1]


def _errors(absolute, inside):
    def maximum(values):
        if values.size:
            peak = float(np.max(values))
            if math.isfinite(peak):
                return peak
        return None

    fitted = absolute[inside]
    return dict(max_abs_error_cycles=maximum(absolute),
                in_domain_max_abs_error_cycles=maximum(fitted),
                in_domain_rms_error_cycles=float(np.sqrt(np.mean(fitted**2))) if fitted.size else None,
                out_of_domain_max_abs_error_cycles=maximum(absolute[~inside]),
                nonfinite_count=int(np.count_nonzero(~np.isfinite(absolute))))


def evaluate_samples(carries, fractions):
    """Evaluate all five candidates on paired integer I and real f=u/B, |f|<1/2.

    Return JSON-ready per-candidate statistics. Both sine and cubic target f,
    not the input slot or the integer carry. Empty subsets have null maxima.
    Extreme extrapolation can overflow: count it and invalidate the affected
    maxima rather than reporting a finite-only subset as the worst case.
    """
    if not len(carries) or len(carries) != len(fractions):
        raise ValueError('expected equal nonempty lists of carries and fractions')
    if any(isinstance(i, bool) or not isinstance(i, Integral) for i in carries):
        raise TypeError('carries must be integers')
    if any(isinstance(f, bool) or not isinstance(f, (Real, Decimal)) for f in fractions):
        raise TypeError('fractions must be real')
    integers = np.asarray(carries, dtype=np.float64)
    offsets = np.asarray(fractions, dtype=np.float64)
    if not np.all(np.isfinite(offsets) & (np.abs(offsets) < .5)):
        raise ValueError('expected finite centered fractions with absolute value < 1/2')
    x = integers + offsets
    magnitudes = np.abs(integers)
    results = {}
    for degree, da, k in CANDIDATES:
        # Compare the split input. A tiny positive offset at +K can round
        # away in binary64 K+f; the mathematical input is still out of range.
        outside = (magnitudes > k) | ((magnitudes == k) & (integers*offsets > 0))
        with np.errstate(over='ignore', invalid='ignore'):
            z = np.polynomial.chebyshev.chebval(x/k, _coefficients(degree, da, k))
            for _ in range(da):
                z *= z
            y = z.imag
            sine = np.abs(y/math.tau - offsets)
            cubic = np.abs((y + y**3/6)/math.tau - offsets)
        results[f'D{degree}_DA{da}_K{k}'] = dict(
            degree=degree, DA=da, K=k, count=len(x),
            abs_carry_ge_k_count=int(np.count_nonzero(magnitudes >= k)),
            abs_carry_gt_k_count=int(np.count_nonzero(magnitudes > k)),
            in_domain_count=int(np.count_nonzero(~outside)), out_of_domain_count=int(np.count_nonzero(outside)),
            sine=_errors(sine, ~outside), cubic=_errors(cubic, ~outside))
    return results


def _grid(h, radius):
    offsets = np.linspace(-radius, radius, 1025)
    integers = np.arange(-h//2, h//2+1)
    results = evaluate_samples(np.repeat(integers, offsets.size), np.tile(offsets, integers.size))
    return dict(H=h, max_abs_fraction=radius, points_per_carry=len(offsets), candidates=results)


def study():
    return dict(N=N, calls=CALLS, numerical_status='Unknown', conditional_status='Unknown',
                phase_guard_cycles=float(GUARD), iid_uniform_heuristic=tail_study(),
                plaintext_grids=[_grid(h, 1/128) for h in WEIGHTS] + [_grid(32, 2.**-19)])


if __name__ == '__main__':
    print(json.dumps(study(), indent=2, allow_nan=False))
