"""Independent identities and M0 regressions for the CKKS/RNS oracle."""

import hashlib
import json
import math
from dataclasses import replace
from random import Random

import pytest

from oracle import ckks, rns_math as rns
from oracle.crypto_context import CryptoContext, rn64_div_ints, scale_bits

# Actual distinct primes, all 1 mod 32 (hence usable at N=4, 8, 16).
Q64 = (1125899906842273, 1099511627297, 1099511626049)
P64 = (36028797018963841, 36028797018963457)
Q32 = (1073741441, 1073740609, 1073739937, 536870849, 536870657, 536870561, 536870497)
P32 = (1073739649, 1073739617, 1073739361)


def _negacyclic(a, b):
    n = len(a)
    out = [0] * n
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[(i + j) % n] += x * y if i + j < n else -x * y
    return out


@pytest.mark.parametrize("n", [4, 8, 16])
@pytest.mark.parametrize("primes", [Q64 + P64, Q32 + P32], ids=["u64", "route-b"])
def test_ntt_against_direct_evaluation_and_integer_convolution(n, primes):
    rng = Random(n)
    a, b = ([rng.randrange(-2**110, 2**110) for _ in range(n)] for _ in range(2))
    ac, bc = (rns.Poly.from_coeffs(x, primes) for x in (a, b))
    an, bn = rns.ntt(ac), rns.ntt(bc)
    for m, row in zip(primes, an.limbs):
        g = next(x for x in range(2, m) if pow(x, (m - 1) // 2, m) == m - 1)
        psi = pow(g, (m - 1) // (2 * n), m)
        assert rns.primitive_2nth_root(m, n) == psi and pow(psi, n, m) == m - 1
        for j in range(n):
            br = int(f"{j:0{n.bit_length() - 1}b}"[::-1], 2)
            assert row[br] == sum(x * pow(psi, (2 * j + 1) * i, m) for i, x in enumerate(a)) % m
    assert rns.intt(an) == ac
    assert rns.intt(rns.poly_mul(an, bn)) == rns.Poly.from_coeffs(_negacyclic(a, b), primes)
    assert rns.poly_madd(an, bn, an) == rns.poly_add(rns.poly_mul(an, bn), an)
    assert rns.poly_sub(ac, bc) == rns.poly_add(ac, rns.poly_neg(bc))
    for g in (5, pow(5, -1, 2 * n), 2 * n - 1):
        assert rns.automorphism(an, g, "ntt") == rns.ntt(rns.automorphism(ac, g, "coeff"))


def test_context_and_binary64_contract():
    ctx = CryptoContext(4, [41, 17], [73], [[41], [41, 17]], [[41], [17]])
    blob = json.dumps(ctx.to_dict(), sort_keys=True, separators=(",", ":")).encode()
    assert ctx.context_id == hashlib.sha256(blob).hexdigest()
    assert replace(ctx).context_id == ctx.context_id
    assert replace(ctx, digit_partition=((17,), (41,))).context_id != ctx.context_id
    for p in ((41,), (19,), (49,), (2**60 + 1,)):
        with pytest.raises(ValueError, match="distinct primes"):
            replace(ctx, ordered_P=p)
    assert scale_bits(2**40) == "4270000000000000"
    for invalid in (0., -0., -1., math.inf, -math.inf, math.nan):
        with pytest.raises(ValueError, match="positive finite"):
            scale_bits(invalid)
    den = 1 << 1200
    midpoint = den + (den >> 53)
    assert scale_bits(rn64_div_ints(midpoint, den)) == "3ff0000000000000"
    assert scale_bits(rn64_div_ints(midpoint + 1, den)) == "3ff0000000000001"
    assert rn64_div_ints(1, 1 << 1075) == 0.0
    assert scale_bits(rn64_div_ints(3, 1 << 1075)) == "0000000000000002"
    assert rn64_div_ints(den, 1) == math.inf


def test_rns_rejects_invalid_domains_and_projections():
    p = rns.Poly.from_coeffs([0, 1, -1, 2], (41, 17))
    for op, args in [(rns.poly_mul, (p, p)), (rns.poly_madd, (p, p, p)), (rns.intt, (p,)),
                     (rns.rescale_last, (rns.ntt(p), p.basis))]:
        with pytest.raises(ValueError, match="domain"):
            op(*args)
    with pytest.raises(ValueError, match="subset"):
        rns.drop_limbs(p, (41, 73))
    assert rns.drop_limbs(p, (17, 41)).limbs == p.limbs[::-1]
    with pytest.raises(ValueError, match="basis"):
        rns.poly_add(p, rns.drop_limbs(p, (17, 41)))


def test_m0_rescale_constant_one():
    p = rns.Poly.from_coeffs([1, 0, 0, 0], (41, 17))
    assert rns.rescale_last(p, p.basis).limbs == ((0, 0, 0, 0),)


@pytest.mark.parametrize("tail", [Q32[-2:], Q32[-2:][::-1]])
def test_route_b_centered_pair_drop(tail):
    dst, d = Q32[:3], math.prod(tail)
    src = dst + tail
    rng = Random(42)
    points = [0, 1, d // 2, d // 2 + 1, d, tail[0] // 2, tail[1] // 2, 5 * d + d // 2 + 1]
    points += [rng.randrange(-10 * d, 10 * d) for _ in range(8)]
    for k in (1, -1):
        coeffs = [k * x for x in points]
        p = rns.Poly.from_coeffs(coeffs, src)
        fused = rns.rescale_basis(p, src, dst)
        split = rns.rescale_last(rns.rescale_last(p, src), src[:-1])
        expected = rns.Poly.from_coeffs([(x + d // 2) // d for x in coeffs], dst)
        assert fused == split == expected


def test_rational_rescale_new_limb_and_lift():
    src, dst, d, a = (41, 17, 73), (97, 41, 89), 17 * 73, 97 * 89
    coeffs = (-4000, -1, 1, 624)
    for lift in (0, -7 * math.prod(src), 42 * math.prod(src)):
        cs = [c + lift for c in coeffs]
        out = rns.rescale_basis(rns.Poly.from_coeffs(cs, src), src, dst)
        quotients = [(a * c + d // 2) // d for c in cs]
        assert out == rns.Poly.from_coeffs(quotients, dst)
        for c, q, r97, r41, r89 in zip(cs, quotients, *out.limbs):
            t = a * c - d * q
            assert abs(t) <= d // 2
            assert (r97, r89) == tuple(-t * pow(d, -1, tau) % tau for tau in (97, 89))
            assert all((d * residue + t - a * c) % m == 0
                       for residue, m in zip((r97, r41, r89), dst))


def test_encoder_rounds_exactly_once():
    scaler = 2**40 + 1
    expected = 32771 * scaler
    assert expected == 36_032_095_553_880_067
    assert int(32771.0 * scaler) == expected - 3
    assert ckks.encode_coeff([32771] * 8, scaler) == [expected] + [0] * 15
    assert ckks.encode_pt([32771] * 8, Q64, scaler).limbs == tuple((expected % m,) * 16 for m in Q64)
    assert ckks.encode_coeff([1.5 - 2.5j], 1) == [2, -2]
    assert ckks.encode_coeff([1.5, -0.5], 1) == [0, 1, 0, -1]  # Includes rational tie and sqrt(2)/2.
    # At this scale the irrational coefficient needs more than 80 bits of root precision.
    floor = math.isqrt(1 << 397)
    rounded = floor + (1 << 399 > (2 * floor + 1)**2)
    assert ckks.encode_coeff([1, 0], 2**200) == [2**199, rounded, 0, -rounded]


def test_hybrid_gadget_on_sparse_nonnested_basis():
    q, p = Q32, P32
    ctx = CryptoContext(16, q, p, ((q[3], q[4], q[6]), q[:-1]), (q[:3], q[3:5], q[5:6], q[6:]))
    basis, full = ctx.basis_at_level[0], ctx.extended_basis
    sk = ckks.keygen(ctx, 2)
    evk = ckks.evk_gen_rot(1, sk, ctx, 3)
    assert (evk.src, evk.dst, evk.galois_elt) == ("s", "inv_sigma_s", 5)
    inverse = pow(5, -1, 32)
    s_inv = [0] * 16
    for i, x in enumerate(sk.coeffs):
        sign, j = divmod(i * inverse % 32, 16)
        s_inv[j] = (-1)**sign * x
    for digit, (b, a) in zip(ctx.digit_partition, evk.rows):
        assert a.basis == b.basis == full
        errors = []
        for m, bc, ac in zip(full, rns.intt(b).limbs, rns.intt(a).limbs):
            errors.append([rns.center(x + y - (math.prod(p) * s if m in digit else 0), m)
                           for x, y, s in zip(bc, _negacyclic(ac, s_inv), sk.coeffs)])
        assert all(e == errors[0] for e in errors)
        assert set(errors[0]) <= {-1, 0, 1} and any(errors[0])
    assert tuple(ctx.active_digits(basis)) == (1, 3)
    cs = tuple((-1)**i * (math.prod(q[3:5]) // 2 + i) for i in range(16))
    poly = rns.Poly.from_coeffs(cs, basis, ctx)
    digits = {}
    for j, digit in ctx.active_digits(basis).items():
        m = math.prod(digit)
        up = rns.mod_up(poly, basis, j, ctx)
        assert up == rns.Poly.from_coeffs([(c + m // 2) % m - m // 2 for c in cs], basis + p, ctx)
        assert rns.drop_limbs(up, digit) == rns.drop_limbs(poly, digit)
        digits[j] = rns.ntt(up)
    with pytest.raises(ValueError, match="active digit"):
        rns.key_switch_inner({1: digits[1]}, evk, [1])
    with pytest.raises(ValueError, match="active digit"):
        rns.key_switch_inner(digits, evk, [1, 3, 3])
    scale, slots = 2**56, [complex(i / 8, -i / 9) for i in range(8)]
    ct = ckks.encrypt(slots, basis, scale, sk, ctx, 4)
    _assert_slots(ckks.rotate(ct, 1, evk), slots[1:] + slots[:1], sk)
    with pytest.raises(ValueError, match="direction"):
        ckks.rotate(ct, -1, evk)


def _assert_slots(ct, expected, sk):
    assert max(abs(x - y) for x, y in zip(ckks.decrypt(ct, sk, ct.ctx), expected, strict=True)) < 1e-5


@pytest.mark.parametrize("q,p,base,width,exp,final_bits", [
    (Q64, P64, 1, 1, 38, "4254400001371b40"),
    (Q32, P32, 3, 2, 56, "4374400492b49dae"),
], ids=["u64", "route-b"])
def test_real_ckks_end_to_end(q, p, base, width, exp, final_bits):
    b0, b1, b2 = q[:base], q[:base + width], q
    ctx = CryptoContext(16, q, p, (b0, b1, b2), tuple(q[i:i+2] for i in range(0, len(q), 2)))
    sk, scale = ckks.keygen(ctx, 1), float(3 * 2**exp)
    x = [.21+.17j, -.37+.13j, .7-.2j, -.5-.3j, .25+.6j, -.45j, .1, -.37]
    y = [complex(.08*i, -.13*i) for i in range(len(x))]
    a, b = (ckks.encrypt(slots, b2, scale, sk, ctx, seed) for slots, seed in ((x, 5), (y, 6)))
    _assert_slots(a, x, sk)
    _assert_slots(ckks.add(a, b), [u + v for u, v in zip(x, y)], sk)
    _assert_slots(ckks.sub(a, b), [u - v for u, v in zip(x, y)], sk)
    evk = ckks.evk_gen_relin(sk, ctx, 7)
    product = ckks.mul(a, b)
    reduced = ckks.relin(product, evk)
    for out in (product, reduced, ckks.rescale_next(reduced)):
        _assert_slots(out, [u * v for u, v in zip(x, y)], sk)
    for k in (3, -3):
        out = ckks.rotate(a, k, ckks.evk_gen_rot(k, sk, ctx, 8))
        _assert_slots(out, [x[(i + k) % len(x)] for i in range(len(x))], sk)
    _assert_slots(ckks.conjugate(a, ckks.evk_gen_conj(sk, ctx, 9)), [u.conjugate() for u in x], sk)

    square = ckks.rescale_next(ckks.relin(ckks.mul(a, a), evk))
    fourth = ckks.rescale_next(ckks.relin(ckks.mul(square, square), evk))
    assert scale_bits(fourth.scale) == final_bits
    if width == 2:
        assert all(m < 2**30 for m in q + p) and all(math.prod(b).bit_length() == 58
                   for b in (b1[base:], b2[base + width:]))
        assert square.scale != (scale * scale / q[-1]) / q[-2]  # No intermediate logical RN64.
    with pytest.raises(ValueError, match="scales"):
        ckks.add(fourth, ckks.mod_drop(a, b0))
    shallow = ckks.mod_drop(a, b1)
    f = float(math.prod(b1[base:]))
    u = (f * fourth.scale) / scale
    aligned = ckks.rescale_next(ckks.mul_plain(shallow, ckks.encode_pt([1] * len(x), b1, u, ctx=ctx), u))
    assert scale_bits(aligned.scale) == final_bits
    _assert_slots(ckks.add(fourth, aligned), [v**4 + v for v in x], sk)
