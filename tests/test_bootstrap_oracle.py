"""B4 arithmetic acceptance, independent of the compiler and native runtime."""
from dataclasses import replace
from itertools import count, islice
from math import prod

import pytest

from oracle import bootstrap, ckks, rns_math as rns
from oracle.crypto_context import CryptoContext, _is_prime


SCALE = float(2**49)


def toy_context(n, remaining=2):
    # Oversized Q for the tiny ring. These parameters are NOT secure.
    def primes(bits, length):
        candidates = count(2**bits - 2*n + 1, -2*n)
        return tuple(islice(filter(_is_prime, candidates), length))

    q = primes(58, 1) + primes(49, bootstrap.depth(n) + remaining)
    return CryptoContext(n, q, primes(59, 2), tuple(q[:k+1] for k in range(len(q))),
                         tuple(q[j:j+2] for j in range(0, len(q), 2)))


def _phase(ct, sk):
    # Client-only witness; this is never passed to the evaluator.
    s = rns.ntt(rns.Poly.from_coeffs(sk.coeffs, ct.basis, ct.ctx))
    a, b = ct.components
    return rns.centered_crt(rns.intt(rns.poly_madd(b, s, a)), ct.basis)


@pytest.mark.parametrize('n,seed', [(8, 13), (16, 37)])
def test_full_complex_refresh_and_reuse(n, seed, monkeypatch):
    ctx = toy_context(n)
    sk = ckks.keygen(ctx, seed)
    values = [(-1)**j*(j+1)/n + 1j*(2-j)/n for j in range(n//2)]
    x = ckks.encrypt(values, ctx.basis_at_level[0], SCALE, sk, ctx, seed+1)
    keys = dict(relin=ckks.evk_gen_relin(sk, ctx, seed+2), conj=ckks.evk_gen_conj(sk, ctx, seed+3),
                rotations={k: ckks.evk_gen_rot(k, sk, ctx, seed+3+k) for k in range(1, n//2)})
    raised = bootstrap.raise_components(x)
    delta = [u-v for u, v in zip(_phase(raised, sk), _phase(x, sk), strict=True)]
    assert all(d % prod(x.basis) == 0 for d in delta)
    assert any(delta[:n//2]) and any(delta[n//2:])  # both channels carry nonzero multiples of q0

    def forbidden(*args, **kwargs):
        pytest.fail('client-only operation in the evaluator')

    with monkeypatch.context() as m:
        for name in ('keygen', 'encrypt', 'decrypt', 'decode_coeff', '_evk_gen', '_rlwe'):
            m.setattr(ckks, name, forbidden)
        y = bootstrap.refresh(x, **keys)
        z = ckks.rescale_next(ckks.relin(ckks.mul(y, y), keys['relin']))
        w = ckks.rescale_next(ckks.relin(ckks.mul(z, z), keys['relin']))
        # A second refresh must accept the actual post-rescale scale, without
        # decrypting, re-encrypting, or resetting metadata between circuits.
        again = bootstrap.refresh(w, **keys)
    for result, power, level in ((y, 1, 2), (z, 2, 1), (w, 4, 0), (again, 4, 2)):
        assert result.keyset == x.keyset and result.basis == ctx.basis_at_level[level]
        actual = ckks.decrypt(result, sk, ctx)
        assert actual == pytest.approx([v**power for v in values], rel=0, abs=1e-5)


def test_refresh_rejects_incompatible_inputs():
    ctx = toy_context(8)
    sk = ckks.keygen(ctx, 14)
    x = ckks.encrypt([.25], ctx.basis_at_level[0], SCALE, sk, ctx, 88)
    keys = dict(relin=None, rotations={}, conj=None)
    with pytest.raises(ValueError, match='headroom'):
        bootstrap.refresh(replace(x, scale=2**54), **keys)
    with pytest.raises(ValueError, match='two components'):
        bootstrap.raise_components(ckks.mul(x, x))
    with pytest.raises(ValueError, match='bottom'):
        bootstrap.raise_components(bootstrap.raise_components(x))
    with pytest.raises(KeyError):  # missing EVK must not trigger key generation
        bootstrap.refresh(x, **keys)
    short = toy_context(8, remaining=0)
    x = ckks.encrypt([.25], short.basis_at_level[0], SCALE, ckks.keygen(short, 14), short, 88)
    with pytest.raises(ValueError, match='depth'):
        bootstrap.refresh(x, **keys)
