"""Explore a full-carry-range, low-depth EvalMod in plaintext only.

No changes to BootstrapProfile admission. In particular the reported errors
exclude all CKKS rounding, encryption, key switches and transform errors.
"""
from decimal import Decimal, localcontext
import json
import math

import numpy as np

if __package__:
    from .fft import transform
    from .parameters import layout
else:
    from fft import transform
    from parameters import layout


def coefficients(angle):
    """Truncate exp(i A t) = J0(A) + 2 sum i^j Jj(A) Tj(t) after degree 63.

    Use guard digits for cancellation in the Bessel power series. The actual
    coefficient table and simulated circuit below are binary64, not Decimal.
    """
    with localcontext() as ctx:
        ctx.prec = 80
        z = Decimal(angle)/2
        result = []
        for j in range(64):
            term = value = z**j / math.factorial(j)
            for k in range(1, 200):
                term *= -z*z / (k*(j+k))
                value += term
                if abs(term) < Decimal('1e-75'):
                    break
            else:
                raise ArithmeticError('Bessel series failed to converge')
            result.append((2 if j else 1) * (1j**j) * float(value))
        return np.asarray(result)


def balanced_exp(t, coeff):
    """Six product layers: affine leaves followed by five balanced joins.

    Share T_2, T_4,...,T_32. This models algebra only; it does NOT establish
    that scale alignment at the joins is free for any particular prime chain.
    """
    powers = {1: t}
    for m in (2, 4, 8, 16, 32):
        powers[m] = 2*powers[m//2]**2-1

    def visit(c):
        if len(c) == 2:
            return c[0]+c[1]*t
        # T_(m+j) = 2 T_m T_j - T_(m-j) for 1 <= j < m.
        m = len(c)//2
        low, high = c[:m].copy(), c[m:].copy()
        low[1:] -= high[:0:-1]
        high[1:] *= 2
        return visit(low) + powers[m]*visit(high)

    return visit(coeff)


def study(n):
    if n not in (65536, 32768):
        raise ValueError('unsupported N')
    # For ternary secret, bound the phase/q0 by ±(N+1)/2. Do not assume a
    # sparse secret or drop rare carries to save a few squarings.
    limit = (n+1)/2
    rounds = n.bit_length()-4
    angle = 2*math.pi*limit/(1 << rounds)
    c = coefficients(angle)
    # Independently check the balanced tree throughout the interpolation domain.
    t = np.linspace(-1., 1., n+1)
    approx = float(np.max(np.abs(balanced_exp(t, c)-np.exp(1j*angle*t))))
    # Sweep every integral carry with small signed coefficient offsets. The
    # target here is a single normalized coefficient, NOT a decoded CKKS slot.
    carries = np.arange(-n//2, n//2+1)
    ratio = 1024.  # q0 / scale, idealized powers of two
    def reduce_channel(coeff, integers):
        z = balanced_exp((integers+coeff/ratio)/limit, c)
        for _ in range(rounds):
            z *= z
        return z.imag*(ratio/(2*math.pi))

    errors = [float(np.max(np.abs(reduce_channel(x, carries)-x))) for x in (-1., -.125, 0., .125, 1.)]
    if not (approx < 1e-12 and all(e < 1e-5 for e in errors)):
        raise ArithmeticError(f'floating reference failed: {approx}, {errors}')
    # Exercise both grouped maps around the two real periodic channels.
    # Uniform independent carries are a stress sample, NOT an RLWE model.
    rng = np.random.default_rng(41)
    x = rng.uniform(-.5, .5, n//2) + 1j*rng.uniform(-.5, .5, n//2)
    paired, inv = transform(x, 5, True)
    a, b = rng.integers(-n//2, n//2+1, size=(2, n//2))
    y = reduce_channel(paired.real, a) + 1j*reduce_channel(paired.imag, b)
    result, fwd = transform(y, 5, False)
    slot_error = float(np.max(np.abs(result-x)))
    if not math.isfinite(slot_error):
        raise ArithmeticError('nonfinite result')
    depth = inv['depth']+6+rounds+fwd['depth']
    q, p, _, _ = layout(n, 'candidate')
    if len(q) != depth+3:
        raise ValueError('catalog does not leave two work levels')
    budget = {32768: 881, 65536: 1770}[n]
    return dict(N=n, rounds=rounds, evalmod_depth=rounds+6, refresh_depth=depth, stress_slot_error=slot_error,
                qp_bit_ceiling=sum(q+p), bit_budget=budget, headroom=budget-sum(q+p),
                max_exp_error=approx, max_coefficient_error=max(errors), zero_offset_error=errors[2])


if __name__ == '__main__':
    for degree in (65536, 32768):
        print(json.dumps(study(degree)))
