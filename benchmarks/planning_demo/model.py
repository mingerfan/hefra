"""One unmanaged four-slot weighted sum for all Stage 1 planning policies."""
# Derived from: benchmarks/rns_fusion_demo/model.py
# Same context, weights and bounds; the DSL no longer chooses a schedule.
from hefra.dsl import fhe, fhe_func
from hefra.stage1 import CryptoContext, Profile

SCALE = 'bench-planning-demo-scale'
REFRESH = 'bench-planning-demo-refresh'
CASES = ('early', 'late', 'late_low')
A = (.25, -.5, .125, .75)
B = (-.125, .5, .25, -.25)
Q = (1125899906842273, 1099511627297, 1099511626049)
P = (36028797018963841, 36028797018963457)
LEVELS = (Q[:1], Q[:2], Q)
DIGITS = (Q[:2], Q[2:])


def build():
    context = CryptoContext(8, Q, P, LEVELS, DIGITS, 'single', 'test-only-ternary')
    profile = Profile(bottom_scale=2.**40)

    @fhe_func(logN=3, input_bounds={'x': .5, 'y': .5})
    def weighted(x: fhe.Ciphertext, y: fhe.Ciphertext):
        return x * A + y * B

    return weighted, context, profile
