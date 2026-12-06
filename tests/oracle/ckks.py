"""CKKS reference semantics; seeded RLWE samples are for tests, not security."""

import cmath
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache
from math import isqrt, pi, prod
from operator import index
from random import Random

from .crypto_context import CryptoContext, check_degree, positive_scale, rn64_div_ints, scale_bits
from .rns_math import (
    Poly, automorphism, centered_crt, drop_limbs, intt, key_switch_inner, mod_down, mod_up,
    ntt, poly_add, poly_madd, poly_mul, poly_neg, poly_sub, rescale_basis,
)


def _slot_exponents(n):
    return tuple(pow(5, i, 2 * n) for i in range(n // 2))


def _fold_cos(k, n):
    k %= 2 * n
    k = min(k, 2 * n - k)
    return (-1, n - k) if k > n // 2 else (1, k)


@cache
def _cos_bounds(n, unit):
    """Integer bounds on unit*cos(pi*k/n), k=0..n/2, via half angles."""
    if n == 2:
        return ((unit, unit), (0, 0))
    prev = _cos_bounds(n // 2, unit)
    out = [(unit, unit)]
    for k in range(1, n // 2):
        if k % 2 == 0:
            out.append(prev[k // 2])
        else:
            sign, j = _fold_cos(k, n // 2)
            lo, hi = prev[j] if sign == 1 else (-prev[j][1], -prev[j][0])
            out.append((isqrt(unit * (unit + lo) // 2), isqrt(unit * (unit + hi) // 2) + 1))
    return tuple(out + [(0, 0)])


def encode_coeff(slots, scale, *, N=None) -> list[int]:
    """Round the inverse embedding times the exact binary64 scale, once.

    By default the input fills all slots. With explicit N, missing slots are zero.
    """
    values = tuple(map(complex, slots))
    n = 2 * len(values) if N is None else N
    check_degree(n)
    if len(values) > n // 2:
        raise ValueError("too many slots for N")
    scale = Fraction(positive_scale(scale)) * 2 / n
    pairs = [(Fraction(z.real) * scale, Fraction(z.imag) * scale) for z in values]
    # All weights are dyadic: their largest denominator is a common denominator.
    den = max((x.denominator for pair in pairs for x in pair), default=1)
    weights = [(int(re * den), int(im * den)) for re, im in pairs]
    exponents, coeffs = _slot_exponents(n), []
    for j in range(n):
        terms = [0] * (n // 2 + 1)
        for e, (re, im) in zip(exponents, weights):
            # The conjugate root contributes the same real part; 2/N is in the weights.
            for k, w in ((e * j, re), (n // 2 - e * j, im)):
                sign, k = _fold_cos(k, n)
                terms[k] += sign * w
        # Nonconstant cos(pi*k/n), 0 < k < n/2, are independent of each
        # other and 1 over Q: 2*cos = z^k - z^(n-k) in the cyclotomic basis.
        # Thus exact rational ties occur only if all these terms cancel.
        irrational = [(k, w) for k, w in enumerate(terms[1:-1], 1) if w]
        if not irrational:
            coeffs.append(round(Fraction(terms[0], den)))
            continue
        unit = 1 << 80
        while True:
            bounds = _cos_bounds(n, unit)
            lo = hi = terms[0] * unit
            for k, w in irrational:
                l, h = bounds[k] if w > 0 else bounds[k][::-1]
                lo, hi = lo + w * l, hi + w * h
            low, high = (round(Fraction(x, den * unit)) for x in (lo, hi))
            if low == high:
                coeffs.append(low)
                break
            unit *= unit  # Refine until the exact result's rounding cell is certified.
    return coeffs


def encode_pt(slots, basis, scale, *, ctx=None):
    coeffs = encode_coeff(slots, scale, N=ctx.N if ctx is not None else None)
    return ntt(Poly.from_coeffs(coeffs, basis, ctx))


def decode_coeff(coeffs, scale) -> list[complex]:
    num, den = positive_scale(scale).as_integer_ratio()
    cs = [index(c) * den / num for c in coeffs]
    check_degree(len(cs))
    slots = []
    for e in _slot_exponents(len(cs)):
        root = cmath.exp(1j * pi * e / len(cs))
        value = 0j
        for c in reversed(cs):
            value = value * root + c
        slots.append(value)
    return slots


@dataclass(frozen=True)
class SecretKey:
    ctx: CryptoContext
    coeffs: tuple[int, ...]
    keyset: int


@dataclass(frozen=True)
class Ciphertext:
    components: tuple[Poly, ...]
    scale: float
    keyset: int

    def __post_init__(self):
        object.__setattr__(self, "components", tuple(self.components))
        object.__setattr__(self, "scale", positive_scale(self.scale))
        if (len(self.components) not in (2, 3) or self.ctx is None or
                self.components[0].domain != "ntt" or
                not set(self.basis) <= set(self.ctx.working_prime_universe) or
                any(p.signature != self.components[0].signature for p in self.components[1:])):
            raise ValueError("expected two or three compatible NTT components on a working basis")

    @property
    def ctx(self):
        return self.components[0].ctx

    @property
    def basis(self):
        return self.components[0].basis


@dataclass(frozen=True)
class EvaluationKey:
    ctx: CryptoContext
    keyset: int
    kind: str
    galois_elt: int | None
    rows: tuple[tuple[Poly, Poly], ...]  # Indexed by original digit ID, each row (b_j, a_j).

    @property
    def src(self):
        return "s^2" if self.kind == "relin" else "s"

    @property
    def dst(self):
        return "s" if self.kind == "relin" else "inv_sigma_s"


def _ternary(rng, n):
    return tuple(rng.randrange(-1, 2) for _ in range(n))


def keygen(ctx, seed) -> SecretKey:
    rng = Random(seed)
    return SecretKey(ctx, _ternary(rng, ctx.N), rng.getrandbits(128))


def _small_ntt(coeffs, basis, ctx):
    return ntt(Poly.from_coeffs(coeffs, basis, ctx))


def _rlwe(message, s_dst, rng):
    """Return (message + e - a*s_dst, a), with independent uniform RNS limbs."""
    basis, ctx = message.basis, message.ctx
    a = Poly(basis, tuple(tuple(rng.randrange(m) for _ in range(ctx.N)) for m in basis), "ntt", ctx)
    e = _small_ntt(_ternary(rng, ctx.N), basis, ctx)
    return poly_sub(poly_add(message, e), poly_mul(a, s_dst)), a


def encrypt(slots, basis, scale, sk, ctx, seed) -> Ciphertext:
    if sk.ctx != ctx:
        raise ValueError("secret key context mismatch")
    pt = encode_pt(slots, basis, scale, ctx=ctx)
    s = _small_ntt(sk.coeffs, pt.basis, ctx)
    return Ciphertext(_rlwe(pt, s, Random(seed)), scale, sk.keyset)


def decrypt(ct, sk, ctx):
    if ct.ctx != ctx or sk.ctx != ctx or ct.keyset != sk.keyset:
        raise ValueError("secret key context or keyset mismatch")
    s = _small_ntt(sk.coeffs, ct.basis, ctx)
    acc = ct.components[-1]
    for c in reversed(ct.components[:-1]):
        acc = poly_madd(acc, s, c)
    return decode_coeff(centered_crt(intt(acc), ct.basis), ct.scale)


def _evk_gen(sk, ctx, kind, g, seed):
    if sk.ctx != ctx:
        raise ValueError("secret key context mismatch")
    basis, rng = ctx.extended_basis, Random(seed)
    s = _small_ntt(sk.coeffs, basis, ctx)
    if kind == "relin":
        src, dst = poly_mul(s, s), s
    else:
        src, dst = s, automorphism(s, pow(g, -1, 2 * ctx.N), "ntt")
    p = prod(ctx.ordered_P)
    rows = []
    for digit in ctx.digit_partition:
        # The CRT idempotent is exactly 1 on this digit, 0 elsewhere.
        message = Poly(basis, tuple(tuple(p * x % m for x in row) if m in digit else (0,) * ctx.N
                                    for m, row in zip(basis, src.limbs)), "ntt", ctx)
        rows.append(_rlwe(message, dst, rng))
    return EvaluationKey(ctx, sk.keyset, kind, g, tuple(rows))


def evk_gen_relin(sk, ctx, seed=0):
    return _evk_gen(sk, ctx, "relin", None, seed)


def _rotation_elt(step, ctx):
    return pow(5, step % (ctx.N // 2), 2 * ctx.N)


def evk_gen_rot(step, sk, ctx, seed=0):
    return _evk_gen(sk, ctx, "rot", _rotation_elt(step, ctx), seed)


def evk_gen_conj(sk, ctx, seed=0):
    return _evk_gen(sk, ctx, "conj", 2 * ctx.N - 1, seed)


def _match(a, b):
    if (a.ctx, a.keyset, a.basis) != (b.ctx, b.keyset, b.basis):
        raise ValueError("ciphertext context, keyset or basis mismatch")


def _linear(a, b, op):
    _match(a, b)
    if scale_bits(a.scale) != scale_bits(b.scale):
        raise ValueError("ciphertext scales must match bit-for-bit")
    xs, ys = a.components, b.components
    extra = tuple(poly_neg(y) if op is poly_sub else y for y in ys[len(xs):])
    return replace(a, components=tuple(op(x, y) for x, y in zip(xs, ys)) + xs[len(ys):] + extra)


def add(a, b):
    return _linear(a, b, poly_add)


def sub(a, b):
    return _linear(a, b, poly_sub)


def mul(a, b):
    _match(a, b)
    a0, a1 = a.components
    b0, b1 = b.components
    components = (poly_mul(a0, b0), poly_madd(a0, b1, poly_mul(a1, b0)), poly_mul(a1, b1))
    return replace(a, components=components, scale=a.scale * b.scale)


def mul_plain(ct, pt, plain_scale):
    return replace(ct, components=tuple(poly_mul(c, pt) for c in ct.components),
                   scale=ct.scale * positive_scale(plain_scale))


def mod_drop(ct, target_basis):
    basis = tuple(target_basis)
    if not set(basis) < set(ct.basis):
        raise ValueError("ciphertext mod_drop requires a strict subset")
    return replace(ct, components=tuple(drop_limbs(c, basis) for c in ct.components))


def rescale_next(ct):
    levels = ct.ctx.basis_at_level
    level = levels.index(ct.basis)
    if level == 0:
        raise ValueError("cannot rescale at level 0")
    src, dst = ct.basis, levels[level - 1]
    f = rn64_div_ints(prod(m for m in src if m not in dst), prod(m for m in dst if m not in src))
    positive_scale(f)
    components = tuple(ntt(rescale_basis(intt(c), src, dst)) for c in ct.components)
    return replace(ct, components=components, scale=ct.scale / f)


def _switch(poly, evk):
    ctx, basis = poly.ctx, poly.basis
    active, coeff = ctx.active_digits(basis), intt(poly)
    digits = {j: ntt(mod_up(coeff, basis, j, ctx)) for j in active}
    return tuple(ntt(mod_down(intt(p), basis, ctx)) for p in key_switch_inner(digits, evk, active))


def _check_evk(ct, evk, kind, g=None):
    if (evk.ctx, evk.keyset, evk.kind, evk.galois_elt) != (ct.ctx, ct.keyset, kind, g):
        raise ValueError("evaluation key context, keyset or direction mismatch")


def relin(ct, evk):
    _check_evk(ct, evk, "relin")
    c0, c1, c2 = ct.components
    u0, u1 = _switch(c2, evk)
    return replace(ct, components=(poly_add(c0, u0), poly_add(c1, u1)))


def _switch_first(ct, evk, kind, g):
    _check_evk(ct, evk, kind, g)
    c0, c1 = ct.components
    u0, u1 = _switch(c1, evk)
    return replace(ct, components=tuple(automorphism(c, g, "ntt") for c in (poly_add(c0, u0), u1)))


def rotate(ct, step, evk):
    return _switch_first(ct, evk, "rot", _rotation_elt(step, ct.ctx))


def conjugate(ct, evk):
    return _switch_first(ct, evk, "conj", 2 * ct.ctx.N - 1)
