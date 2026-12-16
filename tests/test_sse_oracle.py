"""Small-ring, coefficient-domain witnesses for the SSE integer evaluator.

Only the tests know either secret. All sampling here is deterministic and
insecure; the exact mode deliberately makes ModDown remainders zero.
"""
from itertools import batched
from math import prod
from random import Random

import pytest

from oracle import rns_math as rns, sse
from oracle.crypto_context import CryptoContext


# All are 1 mod 64. P2 barely exceeds Q2 (identical binary64 products).
Q = (18014398509481729, 18014398509471233, 18014398509471041,
     18014398509470273, 18014398509470017, 18014398509468353)
P = (18014398509481601, 18014398509471361, 18014398509481217)
FIXED = (Q[1::2], Q[::2])  # Neither the entry grouping nor contiguous chunks.
B = prod(Q[:2])


def _add(*xs):
    return tuple(map(sum, zip(*xs, strict=True)))


def _scale(x, k):
    return tuple(k*a for a in x)


def _mul(x, y):
    """Schoolbook product in Z[X]/(X^N+1), without reducing coefficients."""
    n = len(x)
    z = [0]*n
    for i, a in enumerate(x):
        for j, b in enumerate(y):
            z[(i+j) % n] += (1 if i+j < n else -1)*a*b
    return tuple(z)


def _center(x, modulus):
    half = modulus//2
    return tuple((a+half) % modulus - half for a in x)


def _divide(x, modulus):
    assert all(a % modulus == 0 for a in x)
    return tuple(a//modulus for a in x)


def _phase(pair, secret):
    return _add(pair[0], _mul(pair[1], secret))


def _carry(low, t, intended):
    # Centering an already wrapped phase silently changes the carry witness.
    if any(2*abs(x) >= B for x in intended):
        raise ValueError('intended low phase wrapped')
    assert all(x in (-1, 0, 1) for x in t)
    h = sum(map(abs, t))
    carry = _divide(_add(_phase(low, t), _scale(intended, -1)), B)
    assert 2*max(map(abs, carry)) < h+2
    return carry


def _ntt(x, basis):
    return rns.ntt(rns.Poly.from_coeffs(x, basis))


def _ct_words(pair, basis):
    return [a for x in pair for limb in _ntt(x, basis).limbs for a in limb]


def _key_words(rows, basis):
    words = []
    for b, a, _ in rows:
        for left, right in zip(_ntt(b, basis).limbs, _ntt(a, basis).limbs, strict=True):
            words.extend(left)
            words.extend(right)
    return words


def _coeffs(words, basis, n):
    assert len(words) == 2*n*len(basis)
    return tuple(rns.centered_crt(rns.intt(rns.Poly(basis, part, 'ntt')), basis)
                 for part in batched(batched(words, n), len(basis)))


def _sparse(rng, n, h):
    t = [0]*n
    for i in rng.sample(range(n), h):
        t[i] = rng.choice((-1, 1))
    assert sum(map(abs, t)) == h
    return tuple(t)


def _key(rng, src, dst, work, special, digits, mode):
    """Direct coefficient samples (b, a, e), one e per digit, not per prime."""
    w, p = prod(work), prod(special)
    rows = []
    for digit in digits:
        d = prod(digit)
        selector = (w//d) * pow(w//d, -1, d)
        a = tuple(rng.randrange(w*p) for _ in src)
        if mode == 'exact':
            a = _scale(a, p)
        e = tuple(rng.randint(-1, 1) for _ in src) if mode == 'noisy' else (0,)*len(src)
        b = _add(_scale(src, p*selector), e, _scale(_mul(a, dst), -1))
        rows.append((b, a, e))
    return rows


def _witness(pair, src, dst, digits, special, rows):
    """Predict the switch *without b*, RNS ModUp, inner product or ModDown.

    For the centered digits D of c1, let A=sum(D*a), E=sum(D*e).
    The two dropped centered remainders are r0=[E-A*dst]_P, r1=[A]_P.
    Thus P times the phase residual equals E-r0-r1*dst modulo QP.
    """
    p = prod(special)
    ds = [_center(pair[1], prod(digit)) for digit in digits]
    a, e = (_add(*(_mul(d, row[k]) for d, row in zip(ds, rows, strict=True))) for k in (1, 2))
    r0 = _center(_add(e, _scale(_mul(a, dst), -1)), p)
    r1 = _center(a, p)
    error = _divide(_add(e, _scale(r0, -1), _scale(_mul(r1, dst), -1)), p)
    v1 = _divide(_add(a, _scale(r1, -1)), p)
    c0 = _add(_phase(pair, src), error, _scale(_mul(v1, dst), -1))
    return (c0, v1), error


@pytest.mark.parametrize('n,h', [(8, 2), (16, 4), (32, 8)])
@pytest.mark.parametrize('mode', ['exact', 'rounding', 'noisy'])
def test_two_switches_and_joint_centered_lift(n, h, mode):
    rng = Random(100+n)
    s = tuple(rng.randint(-1, 1) for _ in range(n))
    t = _sparse(rng, n, h)
    assert s != t
    message = tuple(rng.randint(-500, 500) for _ in s)
    noise = tuple(rng.randint(-1, 1) for _ in s) if mode == 'noisy' else (0,)*n
    a = tuple(rng.randrange(B) for _ in s)
    source = _add(message, noise, _scale(_mul(a, s), -1)), a
    entry = _key(rng, s, t, Q[:2], P[:2], (Q[:2],), mode)
    reverse = _key(rng, t, s, Q, P, FIXED, mode)
    wire = _ct_words(source, Q[:2]), _key_words(entry, Q[:2]+P[:2]), _key_words(reverse, Q+P)
    low, raised, high = sse.run(n, Q, P, FIXED, *map(iter, wire))

    switched, delta_in = _witness(source, s, t, (Q[:2],), P[:2], entry)
    assert low == _ct_words(switched, Q[:2])
    u = _add(message, noise, delta_in)
    d = tuple(_center(x, B) for x in switched)
    assert _coeffs(low, Q[:2], n) == d
    assert _center(_phase(d, t), B) == u
    carry = _carry(d, t, u)
    assert 0 < max(map(abs, carry)) <= h//2
    assert raised == _ct_words(d, Q)
    lifted_phase = _add(u, _scale(carry, B))
    assert _center(_phase(_coeffs(raised, Q, n), t), prod(Q)) == lifted_phase

    back, delta_out = _witness(d, t, s, FIXED, P, reverse)
    assert high == _ct_words(back, Q)
    final_phase = _phase(_coeffs(high, Q, n), s)
    assert _center(_add(final_phase, _scale(lifted_phase, -1)), prod(Q)) == delta_out
    if mode == 'exact':
        assert delta_in == delta_out == (0,)*n
    else:
        assert any(delta_in) and any(delta_out)


def test_project_global_digits_before_product_check_and_switch():
    # Row 0 as a whole would exceed P2, but only one prime is live. Compact
    # storage skips row 1 altogether, and the next two primes form row 2.
    n, work = 8, (Q[1], Q[4], Q[5])
    ctx = CryptoContext(n, Q, P[:2], (work, Q), (Q[:3], Q[3:4], Q[4:]))
    active = (work[:1], work[1:])
    rng = Random(928)
    src = _sparse(rng, n, 2)
    dst = tuple(rng.randint(-1, 1) for _ in src)
    pair = tuple(tuple(rng.randrange(prod(work)) for _ in src) for _ in (0, 1))
    rows = _key(rng, src, dst, work, P[:2], active, 'noisy')
    components = tuple(rns.ntt(rns.Poly.from_coeffs(x, work, ctx)) for x in pair)
    result = sse.cross_switch(components, _key_words(rows, work+P[:2]))
    expected, _ = _witness(pair, src, dst, active, P[:2], rows)
    assert result == tuple(rns.ntt(rns.Poly.from_coeffs(x, work, ctx)) for x in expected)


def test_projecting_an_old_p_signal_does_not_make_an_entry_key():
    # Even with the right row and shape, slicing away the third auxiliary
    # leaves P_full*s in b. With a=e=0, division by P2 gives P[2]*s, not s.
    n = 8
    s, t = (1, -1)*4, (1, 1)+(0,)*6
    zero, one = (0,)*n, (1,)+(0,)*7
    wrong = _key_words([(_scale(s, prod(P)), zero, zero)], Q[:2]+P[:2])
    reverse = _key(Random(73), t, s, Q, P, FIXED, 'exact')
    low, _, _ = sse.run(n, Q, P, FIXED, _ct_words((zero, one), Q[:2]), wrong, _key_words(reverse, Q+P))
    assert _center(_phase(_coeffs(low, Q[:2], n), t), B) == _scale(s, P[2]) != s


@pytest.mark.parametrize('sign', [-1, 1])
def test_entry_error_wrap_is_not_centered_headroom(sign):
    # a=(P+1)/2, e=1 makes the entry residual exactly sign at coefficient 0.
    # The intended phase overflows by one even though its residue looks valid.
    n = 8
    s, t = (1, -1)*4, (1, 1)+(0,)*6
    one = (1,)+(0,)*7
    p = prod(P[:2])
    a = _scale(one, (p+1)//2)
    b = _add(_scale(s, p), one, _scale(_mul(a, t), -1))
    source = _add(_scale(one, sign*(B//2)), _scale(s, -sign)), _scale(one, sign)
    reverse = _key(Random(42), t, s, Q, P, FIXED, 'exact')
    low, raised, high = sse.run(n, Q, P, FIXED, _ct_words(source, Q[:2]),
                                _key_words([(b, a, one)], Q[:2]+P[:2]), _key_words(reverse, Q+P))
    d = _coeffs(low, Q[:2], n)
    assert d == ((sign*(B//2), -sign)+(0,)*6, _scale(one, sign))
    intended = _scale(one, sign*(B//2+1))
    centered = _scale(one, -sign*(B//2))
    assert _center(_phase(d, t), B) == centered
    assert _carry(d, t, centered) == _scale(one, sign)
    with pytest.raises(ValueError, match='wrapped'):
        _carry(d, t, intended)
    assert _phase(_coeffs(raised, Q, n), t) == intended
    assert _center(_phase(_coeffs(high, Q, n), s), prod(Q)) == intended


@pytest.mark.parametrize('h', [2, 4, 8, 32])
def test_even_weight_carry_bound_is_attainable(h):
    # At X^(N-1) all h products and d0 have the same sign. In particular
    # H32 can attain 16; a smaller empirical cutoff is not a hard bound.
    t = (1,)*h + (0,)*h
    for sign in (-1, 1):
        d = ((sign*(B//2),)*len(t),)*2
        u = _center(_phase(d, t), B)
        assert _carry(d, t, u)[-1] == sign*(h//2)


def _zero_words():
    return [[0]*(8*size) for size in (4, 8, 2*len(FIXED)*len(Q+P))]


def test_exact_product_gate_in_both_directions():
    assert prod(P[:2]) > B and float(prod(P[:2])) == float(B)
    # Swapping the two pairs invalidates entry only, despite identical bit counts.
    q, p = P[:2]+Q[2:], Q[:2]+P[2:]
    fixed = (q[1::2], q[::2])
    assert prod(p) > max(map(prod, fixed))
    with pytest.raises(ValueError, match='P product'):
        sse.run(8, q, p, fixed, *_zero_words())
    # Keep entry valid but fall short on the *second* fixed exit row.
    p = P[:2] + (18014398509467713,)
    assert prod(FIXED[0]) < prod(p) < prod(FIXED[1])
    assert prod(p).bit_length() == prod(FIXED[1]).bit_length()
    with pytest.raises(ValueError, match='P product'):
        sse.run(8, Q, p, FIXED, *_zero_words())


@pytest.mark.parametrize('q,p,partition', [
    (Q[:2], P, (Q[:2],)), (Q, P[:1], FIXED), (Q, P, (Q[:2],)), (Q, P, (Q, Q[:1])),
])
def test_reject_invalid_scheme(q, p, partition):
    with pytest.raises(ValueError, match='Qtop|partition'):
        sse.run(8, q, p, partition, *_zero_words())


@pytest.mark.parametrize('slot', [0, 1, 2])
def test_reject_invalid_words(slot):
    for change in ('short', 'extra', 'noncanonical'):
        words = _zero_words()
        if change == 'short':
            words[slot].pop()
        elif change == 'extra':
            words[slot].append(0)
        else:
            words[slot][0] = Q[0]
        with pytest.raises(ValueError, match='words|canonical'):
            sse.run(8, Q, P, FIXED, *words)
