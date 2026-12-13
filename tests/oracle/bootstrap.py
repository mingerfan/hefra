"""Small full-slot CKKS refresh reference. No compiler, server secret or decoding.

This intentionally uses all cyclic diagonals, not a factored/BSGS transform.
It is an arithmetic test oracle, not a parameter recommendation.
"""
from dataclasses import replace
from math import ceil, factorial, log2, pi
import cmath

from . import ckks, rns_math as rns


DEGREE = 10


def doublings(n):
    # Centered components and a ternary key bound |phase/q0| by (N+1)/2.
    # Thus the Taylor argument below has absolute value <= 1/2.
    return ceil(log2(2*pi*(n+1)))


def depth(n):
    return 2 + DEGREE + doublings(n)  # one rescale per linear transform


def raise_components(ct):
    levels = ct.ctx.basis_at_level
    if len(ct.components) != 2 or ct.basis != levels[0] or len(ct.basis) != 1:
        raise ValueError('expected two components at a single-prime bottom level')
    if len(levels) < 2 or any(hi[:-1] != lo for lo, hi in zip(levels, levels[1:])):
        raise ValueError('expected nested single-prime levels')
    parts = []
    for x in ct.components:
        coefficients = rns.centered_crt(rns.intt(x), ct.basis)
        parts.append(rns.ntt(rns.Poly.from_coeffs(coefficients, levels[-1], ct.ctx)))
    return replace(ct, components=tuple(parts))


def _weighted(ct, slots):
    # Stay close to the working-prime size without retagging a ciphertext.
    pt_scale = float(ct.basis[-1])
    pt = ckks.encode_pt(slots, ct.basis, pt_scale, ctx=ct.ctx)
    return ckks.rescale_next(ckks.mul_plain(ct, pt, pt_scale))


def _offset(ct, value):
    c0, c1 = ct.components
    pt = ckks.encode_pt([value]*(ct.ctx.N//2), ct.basis, ct.scale, ctx=ct.ctx)
    return replace(ct, components=(rns.poly_add(c0, pt), c1))


def _product(x, y, relin):
    if y.basis != x.basis:
        y = ckks.mod_drop(y, x.basis)
    return ckks.rescale_next(ckks.relin(ckks.mul(x, y), relin))


def _linear(ct, matrix, rotations):
    size = ct.ctx.N//2
    result = None
    for k in range(size):
        x = ckks.rotate(ct, k, rotations[k]) if k else ct
        diagonal = [matrix(i, (i+k) % size) for i in range(size)]
        term = _weighted(x, diagonal)
        result = term if result is None else ckks.add(result, term)
    return result


def _periodic(x, relin, conj):
    # Taylor of exp(i*x) via Horner. Squaring restores the full angle;
    # subtracting the conjugate yields 2i*sin(2*pi*phase/q0).
    c = [(1j)**k/factorial(k) for k in range(DEGREE+1)]
    y = _weighted(x, [c[-1]]*(x.ctx.N//2))
    for k in range(DEGREE-1, -1, -1):
        y = _offset(y, c[k])
        if k:
            y = _product(y, x, relin)
    for _ in range(doublings(x.ctx.N)):
        y = _product(y, y, relin)
    return ckks.sub(y, ckks.conjugate(y, conj))


def refresh(ct, *, relin, rotations, conj):
    """Return the two-channel reconstruction, retaining all unused levels."""
    n, q0 = ct.ctx.N, ct.basis[0]
    size = n//2
    if len(ct.ctx.basis_at_level)-1 <= depth(n):
        raise ValueError('insufficient depth for refresh and one working level')
    if ct.scale > q0/256:
        raise ValueError('insufficient bottom-modulus headroom')
    raised = raise_components(ct)

    def embedding(i, j):
        # At each pow5 root, X^(N/2) = i. E maps paired real coefficients
        # (a_j, a_{j+N/2}) to slots and E*/size is its inverse.
        return cmath.exp(1j*pi*((pow(5, i, 2*n)*j) % (2*n))/n)

    angle = 2*pi / (1 << doublings(n))
    pre = ct.scale*angle / (2*size*q0)
    post = q0 / (4j*pi*ct.scale)

    def channel(unit):
        z = _linear(raised, lambda i, j: (unit*embedding(j, i)).conjugate()*pre, rotations)
        real = ckks.add(z, ckks.conjugate(z, conj))
        reduced = _periodic(real, relin, conj)
        return _linear(reduced, lambda i, j: unit*embedding(i, j)*post, rotations)

    return ckks.add(channel(1), channel(1j))
