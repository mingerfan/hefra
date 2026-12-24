"""Explicit scale and Rescale schedules for a four-slot, test-only sum."""
from hefra.dsl import fhe, fhe_func
from hefra.stage1 import CryptoContext, Profile

PASS = 'bench-rns-fusion-demo-contract'
FIRST = 'bench-rns-fusion-demo-first'
DOT2 = 'bench-rns-fusion-demo-dot2'
NAME_DOT2 = 'bench-rns-fusion-demo-name-dot2'
CASES = ('late', 'late_low', 'early')
A = (.25, -.5, .125, .75)
B = (-.125, .5, .25, -.25)
Q = (1125899906842273, 1099511627297, 1099511626049)
P = (36028797018963841, 36028797018963457)
LEVELS = (Q[:1], Q[:2], Q)
DIGITS = (Q[:2], Q[2:])


def build(case):
    if case not in (*CASES, 'too_low'):
        raise ValueError(case)
    context = CryptoContext(8, Q, P, LEVELS, DIGITS, 'single', 'test-only-ternary')
    profile = Profile(bottom_scale=2.**40)
    _, s1, s2 = context.ladder(profile.bottom_scale)
    # Choose the product scale so dividing by the last prime lands at
    # s1, s1/2 (the drift boundary), or s1/4 (rejected by Stage 1).
    factor = {'late_low': 2, 'too_low': 4}.get(case, 1)
    pt_scale = context.divisor(2) * (s1 / factor) / s2

    @fhe_func(logN=3, input_bounds={'x': .5, 'y': .5})
    def weighted(x: fhe.Ciphertext, y: fhe.Ciphertext):
        left = x * fhe.encode(A, scale=pt_scale)
        right = y * fhe.encode(B, scale=pt_scale)
        if case == 'early':
            return fhe.rescale_next(left) + fhe.rescale_next(right)
        return fhe.rescale_next(left + right)

    return weighted, context, profile
