"""Certified polynomial recipes on [-1, 1], in ascending monomial order.

ReLU and SiLU both satisfy f(x) - f(-x) = x. Their approximants therefore
have a linear odd part and an even part of degree 2 or 6 (budgets 3 or 7).
The certificate is for approximation of the real function, not CKKS error.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import comb, pi

import numpy as np
from numpy.polynomial import chebyshev as cheb


@dataclass(frozen=True)
class Recipe:
    coeffs: tuple[float, ...]
    degree: int                 # degree budget, including the trailing zero
    depth: int                  # includes mul_plain/rescale levels
    eps: float                  # uniform absolute error bound on [-1, 1]

    def __call__(self, x):
        return np.polynomial.polynomial.polyval(x, self.coeffs)


def recipe(kind="relu", degree=3):
    if degree not in (3, 7):
        raise ValueError("degree budget must be 3 or 7")
    if kind == "relu" and degree == 3:
        # Error alternates at -1, -1/2, 0, 1/2, 1: minimax even among cubics.
        return Recipe((1 / 16, 1 / 2, 1 / 2, 0.0), 3, 2, 1 / 16)
    if kind == "relu":
        # Truncate the Chebyshev series at T6. The absolute tail telescopes
        # to 1/(7*pi); below are the expanded monomial coefficients.
        coeffs = (1 / (7 * pi), 0.5, 24 / (7 * pi), 0.0,
                  -80 / (21 * pi), 0.0, 64 / (35 * pi), 0.0)
        return Recipe(coeffs, 7, 3, 1 / (7 * pi) + 1e-13)
    if kind == "silu":
        # x/2 + x*tanh(x/2)/2. The partial fraction expansion
        # tanh(z)/z = sum_{n>=1} 8 / ((2*n-1)^2*pi^2 + 4*z^2)
        # gives an alternating geometric expansion termwise. The first omitted
        # Taylor term bounds the remainder on [-1,1] by 31/1451520.
        taylor = {2: Fraction(1, 4), 4: -Fraction(1, 48),
                  6: Fraction(1, 480), 8: -Fraction(17, 80640)}
        exact = [Fraction(0)] * 9
        exact[1] = Fraction(1, 2)
        for n, coefficient in taylor.items():
            for k in range(0, n + 1, 2):
                # cos(theta)^n expanded in cos(k*theta).
                exact[k] += coefficient * Fraction(comb(n, (n - k) // 2) * (1 + (k > 0)), 2**n)
        eps = float(Fraction(31, 1451520) + sum(map(abs, exact[degree + 1:])))
        series = list(map(float, exact[:degree + 1]))
    else:
        raise ValueError("activation must be relu or silu")
    monomials = cheb.cheb2poly(series)
    coeffs = np.pad(monomials, (0, degree + 1 - len(monomials)))
    # The tiny conversion uses integer Chebyshev coefficients (<=32 here)
    # and <100 binary64 operations on magnitudes < 2; 1e-13 covers rounding.
    return Recipe(tuple(map(float, coeffs)), degree, 2 if degree == 3 else 3, eps + 1e-13)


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
