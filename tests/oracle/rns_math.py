"""Exact, ordered RNS arithmetic. Each limb is a tuple of Python integers."""

from dataclasses import dataclass
from functools import cache
from math import prod
from operator import add, index, mul, neg, sub

from .crypto_context import CryptoContext, _is_prime, check_degree


@dataclass(frozen=True)
class Poly:
    basis: tuple[int, ...]
    limbs: tuple[tuple[int, ...], ...]
    domain: str = "coeff"
    ctx: CryptoContext | None = None

    def __post_init__(self):
        object.__setattr__(self, "basis", tuple(map(index, self.basis)))
        object.__setattr__(self, "limbs", tuple(tuple(map(index, row)) for row in self.limbs))
        if (not self.basis or len(set(self.basis)) != len(self.basis) or
                len(self.basis) != len(self.limbs) or self.domain not in ("coeff", "ntt")):
            raise ValueError("invalid basis, limb count or domain")
        check_degree(self.N)
        if self.ctx is not None and (self.N != self.ctx.N or
                                     not set(self.basis) <= set(self.ctx.extended_basis)):
            raise ValueError("polynomial does not match its context")
        if any(len(row) != self.N or any(not 0 <= x < m for x in row)
               for m, row in zip(self.basis, self.limbs)):
            raise ValueError("expected N canonical residues per limb")

    @property
    def N(self):
        return len(self.limbs[0])

    @property
    def signature(self):
        return self.basis, self.N, self.domain, self.ctx

    @classmethod
    def from_coeffs(cls, coeffs, basis, ctx=None):
        cs, basis = tuple(map(index, coeffs)), tuple(map(index, basis))
        return cls(basis, tuple(tuple(x % m for x in cs) for m in basis), "coeff", ctx)


def _require_domain(poly, domain):
    if poly.domain != domain:
        raise ValueError(f"expected {domain} domain")


def _pointwise(op, a, *others):
    if any(b.signature != a.signature for b in others):
        raise ValueError("polynomial context, basis, degree or domain mismatch")
    polys = (a,) + others
    limbs = tuple(tuple(op(*xs) % m for xs in zip(*(p.limbs[i] for p in polys)))
                  for i, m in enumerate(a.basis))
    return Poly(a.basis, limbs, a.domain, a.ctx)


def poly_add(a, b):
    return _pointwise(add, a, b)


def poly_sub(a, b):
    return _pointwise(sub, a, b)


def poly_neg(a):
    return _pointwise(neg, a)


def poly_mul(a, b):
    _require_domain(a, "ntt")
    return _pointwise(mul, a, b)


def poly_madd(a, b, c):
    _require_domain(a, "ntt")
    return _pointwise(lambda x, y, z: x * y + z, a, b, c)


@cache
def primitive_2nth_root(m: int, n: int) -> int:
    check_degree(n)
    if not (2 < m < 2**60 and m % (2 * n) == 1 and _is_prime(m)):
        raise ValueError("expected a prime < 2**60 congruent to 1 modulo 2N")
    g = 2
    while pow(g, (m - 1) // 2, m) != m - 1:
        g += 1
    return pow(g, (m - 1) // (2 * n), m)


@cache
def _bitrev(n):
    rev = [0] * n
    for i in range(1, n):
        rev[i] = (rev[i // 2] // 2) + (i % 2) * (n // 2)
    return tuple(rev)


@cache
def _twiddles(m, n, inverse):
    psi = primitive_2nth_root(m, n)
    if inverse:
        psi = pow(psi, -1, m)
    return tuple(pow(psi, k, m) for k in _bitrev(n))


def _transform(poly, inverse):
    _require_domain(poly, "ntt" if inverse else "coeff")
    n = poly.N
    stages = tuple(1 << k for k in range(n.bit_length() - 1))
    result = []
    for m, row in zip(poly.basis, poly.limbs):
        a, tw = list(row), _twiddles(m, n, inverse)
        for groups in reversed(stages) if inverse else stages:
            stride = n // (2 * groups)
            for i in range(groups):
                w = tw[groups + i]
                for j in range(2 * i * stride, (2 * i + 1) * stride):
                    k = j + stride
                    u, v = a[j], a[k]
                    if inverse:  # Gentleman–Sande
                        a[j], a[k] = (u + v) % m, (u - v) * w % m
                    else:  # Cooley–Tukey
                        a[j], a[k] = (u + v * w) % m, (u - v * w) % m
        if inverse:
            inv_n = pow(n, -1, m)
            a = [x * inv_n % m for x in a]
        result.append(a)
    return Poly(poly.basis, result, "coeff" if inverse else "ntt", poly.ctx)


def ntt(poly):
    return _transform(poly, False)


def intt(poly):
    return _transform(poly, True)


def drop_limbs(poly, target_basis):
    target = tuple(target_basis)
    if not set(target) <= set(poly.basis):
        raise ValueError("target basis is not a subset of the source basis")
    return Poly(target, tuple(poly.limbs[poly.basis.index(m)] for m in target), poly.domain, poly.ctx)


def center(x, modulus):
    x %= modulus
    return x - modulus if x > modulus // 2 else x


def centered_crt(poly, basis):
    _require_domain(poly, "coeff")
    basis = tuple(basis)
    if not basis:
        return (0,) * poly.N
    base = drop_limbs(poly, basis)
    modulus = prod(basis)
    weights = [(modulus // m) * pow(modulus // m, -1, m) for m in basis]
    return tuple(center(sum(x * w for x, w in zip(column, weights)), modulus)
                 for column in zip(*base.limbs))


def rescale_basis(poly, src_basis, dst_basis):
    _require_domain(poly, "coeff")
    src, dst = tuple(src_basis), tuple(dst_basis)
    if src != poly.basis:
        raise ValueError("source basis does not match polynomial")
    dropped = tuple(m for m in src if m not in dst)
    d, a = prod(dropped), prod(m for m in dst if m not in src)
    t = tuple(center(a * x, d) for x in centered_crt(poly, dropped))
    rows = dict(zip(src, poly.limbs))
    limbs = []
    for m in dst:
        inv_d = pow(d, -1, m)
        limbs.append(tuple((a * x - r) * inv_d % m for x, r in zip(rows.get(m, (0,) * poly.N), t)))
    return Poly(dst, limbs, "coeff", poly.ctx)


def rescale_last(poly, src_basis):
    src = tuple(src_basis)
    return rescale_basis(poly, src, src[:-1])


def mod_up(poly_coeff, active_basis, digit_id, ctx):
    basis = tuple(active_basis)
    if (poly_coeff.basis != basis or poly_coeff.ctx not in (None, ctx) or
            not set(basis) <= set(ctx.working_prime_universe)):
        raise ValueError("mod_up source basis or context mismatch")
    digit = ctx.active_digits(basis).get(digit_id)
    if digit is None:
        raise ValueError("inactive digit_id")
    # Projection of the centered lift leaves the digit's own residues unchanged.
    return Poly.from_coeffs(centered_crt(poly_coeff, digit), basis + ctx.ordered_P, ctx)


def key_switch_inner(digits_ntt, evk, active_digit_ids):
    """Multiply a mapping of original digit IDs by the corresponding full EVK rows."""
    ids = tuple(active_digit_ids)
    if not ids or len(ids) != len(set(ids)) or set(ids) != set(digits_ntt):
        raise ValueError("expected one NTT polynomial per active digit ID")
    sample = digits_ntt[ids[0]]
    basis, ctx = sample.basis, evk.ctx
    working = tuple(m for m in basis if m not in ctx.ordered_P)
    if (sample.ctx != ctx or basis != working + ctx.ordered_P or
            not set(working) <= set(ctx.working_prime_universe) or
            set(ids) != set(ctx.active_digits(working))):
        raise ValueError("key switch basis, context or active digit IDs mismatch")
    zero = Poly(basis, ((0,) * ctx.N,) * len(basis), "ntt", sample.ctx)
    u0 = u1 = zero
    for j in ids:
        d = digits_ntt[j]
        b, a = (drop_limbs(part, basis) for part in evk.rows[j])
        u0, u1 = poly_madd(d, b, u0), poly_madd(d, a, u1)
    return u0, u1


def mod_down(poly_coeff_BP, active_basis, ctx):
    basis = tuple(active_basis)
    if (poly_coeff_BP.basis != basis + ctx.ordered_P or poly_coeff_BP.ctx not in (None, ctx) or
            poly_coeff_BP.N != ctx.N or not set(basis) <= set(ctx.working_prime_universe)):
        raise ValueError("mod_down source basis or context mismatch")
    return rescale_basis(poly_coeff_BP, poly_coeff_BP.basis, basis)


def automorphism(poly, galois_elt, domain):
    _require_domain(poly, domain)
    n, g = poly.N, index(galois_elt)
    if g % 2 == 0:
        raise ValueError("Galois element must be odd")
    if domain == "ntt":
        rev = _bitrev(n)
        src = [rev[((2 * rev[i] + 1) * g % (2 * n)) // 2] for i in range(n)]
        limbs = [tuple(row[j] for j in src) for row in poly.limbs]
    else:
        limbs = []
        for m, row in zip(poly.basis, poly.limbs):
            out = [0] * n
            for i, x in enumerate(row):
                sign, j = divmod(i * g % (2 * n), n)
                out[j] = -x % m if sign else x
            limbs.append(out)
    return Poly(poly.basis, limbs, domain, poly.ctx)
