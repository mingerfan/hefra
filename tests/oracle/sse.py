"""Integer reference for the two cross-key switches bracketing ModRaise.

The evaluator has only canonical NTT words, no secrets, sampler or decoder.
As with any raw-word oracle, the caller supplies the EVKs in the stated
order and direction; their RLWE equations cannot be checked from shape.
"""
from itertools import batched
from math import prod
from operator import index
from types import SimpleNamespace

from . import rns_math as rns
from .crypto_context import CryptoContext


def _limbs(words, n, count, name):
    limbs = tuple(batched(words, n))
    if len(limbs) != count or len(limbs[-1]) != n:
        raise ValueError(f'expected {count*n} {name} words')
    return limbs


def cross_switch(components, evk):
    """Switch c0+c1*src to dst, with no subsequent automorphism.

    Both NTT Polys carry the scheme context. EVK words are compact:
    [active original digit][working basis || P][b,a][N].
    """
    c0, c1 = components
    ctx, work = c1.ctx, c1.basis
    if (ctx is None or c0.signature != c1.signature or c1.domain != 'ntt' or
            not set(work) <= set(ctx.working_prime_universe)):
        raise ValueError('expected two compatible working-basis NTT components')
    active = ctx.active_digits(work)
    if prod(ctx.ordered_P) <= max(map(prod, active.values())):
        raise ValueError('P product must exceed every active digit product')

    extended = work + ctx.ordered_P
    width = 2 * len(extended)
    limbs = _limbs(evk, ctx.N, len(active)*width, 'EVK')
    rows = {}
    for slot, j in enumerate(active):
        row = limbs[slot*width:(slot+1)*width]
        rows[j] = tuple(rns.Poly(extended, row[k::2], 'ntt', ctx) for k in (0, 1))

    coeff = rns.intt(c1)
    digits = {j: rns.ntt(rns.mod_up(coeff, work, j, ctx)) for j in active}
    inner = rns.key_switch_inner(digits, SimpleNamespace(ctx=ctx, rows=rows), active)
    v0, v1 = (rns.ntt(rns.mod_down(rns.intt(x), work, ctx)) for x in inner)
    return rns.poly_add(c0, v0), v1


def _flat(components):
    return [x for poly in components for limb in poly.limbs for x in limb]


def run(n, q, p, partition, ciphertext, enter_evk, exit_evk):
    """Return flat (switched low, lifted high, switched back high) word lists.

    q, p and the fixed exit partition contain prime values. Ciphertexts have
    layout [component][working prime][N] in bit-reversed negacyclic NTT.
    The direct entry EVK stores row 0 on Q[:2] || P[:2]; the reverse EVK
    stores all fixed rows on Q || P. Q2 counts physical limbs, not levels.
    """
    n = index(n)
    q, p = tuple(map(index, q)), tuple(map(index, p))
    if len(q) <= 2 or len(p) < 2:
        raise ValueError('expected Qtop strictly above Q2 and at least P2')
    bottom = q[:2]
    levels = bottom, q
    width_two = tuple(batched(q, 2))  # Form global digits before projection.
    entry = CryptoContext(n, q, p[:2], levels, width_two)
    fixed = tuple(tuple(map(index, row)) for row in partition)
    reverse = CryptoContext(n, q, p, levels, fixed)

    limbs = _limbs(ciphertext, n, 2*len(bottom), 'ciphertext')
    pair = tuple(rns.Poly(bottom, part, 'ntt', entry) for part in batched(limbs, len(bottom)))
    low = cross_switch(pair, enter_evk)
    # Unlike digit ModUp, reconstruct *each component* jointly over all of
    # Q2. Neither the phase nor a scale factor enters this lift.
    lifted = tuple(rns.ntt(rns.Poly.from_coeffs(rns.centered_crt(rns.intt(x), bottom), q, reverse))
                   for x in low)
    high = cross_switch(lifted, exit_evk)
    return _flat(low), _flat(lifted), _flat(high)
