"""Offline complex PTs: independent integer oracle and a full-ring round trip."""
from itertools import islice, repeat
import os
import struct
from unittest.mock import patch

import numpy as np
import pytest

from oracle.ckks import encode_pt
from oracle.crypto_context import _is_prime
from oracle.rns_math import Poly, centered_crt, intt, primitive_2nth_root


pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires CPU RNS runtime')


@pytest.fixture
def small():
    from hefra.stage1._native_data import CryptoContext
    from hefra.stage1._native_wide_encoding import WideEncoder
    # Deliberately unsorted; include residues that require more than 32 bits.
    q = (97, 576460752303422881, 193)
    ctx = CryptoContext(16, q, (), (q[:1], q[:2], q), (q,), security_profile='test-only-ternary')
    return WideEncoder(ctx), q


def _oracle(slots, q, scale):
    pt = encode_pt(slots, q, scale)
    return b''.join(struct.pack(f'<{pt.N}Q', *row) for row in pt.limbs)


def test_complex_diagonal_and_iterators(small):
    encoder, q = small
    rng = np.random.default_rng(17)
    z = (rng.random(16) - 1j*rng.random(16))[::-2]
    z.setflags(write=False)
    with encoder:
        for scale in (1.25, 2**50, np.nextafter(2.**59, np.inf)):
            expected = _oracle(z, q, scale)
            assert encoder.encode(q, scale, z) == expected
            assert encoder.encode(list(q), scale, iter(z)) == expected
        assert encoder.encode(q, 2**50, z.real) == _oracle(z.real, q, 2**50)
        # Large scaled slots can still give representable coefficients.
        sparse = [2.**-14] + [0.]*7
        assert encoder.encode(q, 2**78, sparse) == _oracle(sparse, q, 2**78)


def test_replicated_scalars_and_i64_edges(small):
    encoder, q = small
    with encoder:
        for scale, z in (
            (1, 1j), (1, -1j), (1, .5-1.5j), (1, -2.5+3.5j), (2**59, -2.),
            (2**59, np.complex128(.125-.75j)), (2**63, -1), (2**63, -1j),
            # Exact product is INT64_MAX, even though float multiplication
            # rounds up to 2**63. Likewise a complex norm need not fit i64.
            (2**42+2**21+1, 2**21-1), (2**60, 7-7j),
        ):
            expected = _oracle([z]*8, q, scale)
            assert encoder.encode(q, scale, z) == expected
            assert encoder.encode(q, scale, [z]*8) == expected
        for z in (1, 1j, -1.0000000000000002, [1+1j, -1-1j]*4):
            with pytest.raises(ValueError, match='signed i64'):
                encoder.encode(q, 2**63, z)
        # This basis has capacity [-48, 48]. Check before reducing away
        # the sign, and do not take abs(INT64_MIN) in fixed-width arithmetic.
        assert encoder.encode(q[:1], 1, -48) == _oracle([-48]*8, q[:1], 1)
        for z in (49, -49, -2**63):
            with pytest.raises(ValueError, match='centered capacity'):
                encoder.encode(q[:1], 1, z)


def test_reject_invalid_inputs(small):
    encoder, q = small
    with encoder:
        for scale in (0, -1, True, 1j, float('nan'), float('inf'), 2**2048):
            with pytest.raises(ValueError, match='scale'):
                encoder.encode(q, scale, 1)
        for z in ([], [1]*7, repeat(0), None, True, '12345678', bytes(8), [0]*7+[float('inf')],
                  complex(0, float('nan')), np.zeros((8, 1)), np.array(['1']*8), 2**2048):
            with pytest.raises(ValueError, match='slot'):
                encoder.encode(q, 1, z)
        for basis in ((), q[::-1], (q[0], q[0]), (q[1],), (float(q[0]),), (q[0]+2**64,)):
            with pytest.raises(ValueError, match='basis'):
                encoder.encode(basis, 1, 1)


def test_plan_reuse_eviction_and_cleanup_on_failure(small):
    encoder, q = small
    with (patch.object(encoder, '_create', wraps=encoder._create) as create,
          patch.object(encoder, '_destroy', wraps=encoder._destroy) as destroy):
        with pytest.raises(ValueError, match='cannot certify'), encoder:
            for i, basis in enumerate((q[:1], q[:2], q[:1], q, q[:2])):
                assert encoder.encode(basis, 1, i) == _oracle([i]*8, basis, 1)
            assert create.call_count == 4 and destroy.call_count == 2
            # HEFRA_STATUS_UNSUPPORTED must never yield an approximate PT.
            with patch.object(encoder, '_run', return_value=6):
                encoder.encode(q, 1, 0.)
        assert destroy.call_count == create.call_count
    with pytest.raises(ValueError, match='with block'):
        encoder.encode(q, 1, 0.)


def test_full_ring_u64_layout_and_round_trip():
    from hefra.stage1._native_data import CryptoContext
    from hefra.stage1._native_wide_encoding import WideEncoder
    n = 65536
    q = tuple(islice(filter(_is_prime, range(2**32-2*n+1, 2**31, -2*n)), 34))
    levels = tuple(q[:k] for k in range(2, 35) if k not in (3, 31))
    ctx = CryptoContext(n, q, (), levels, (q,), catalog='rational')
    scale = 2.**59 * (1-2.**-14)
    rng = np.random.default_rng(41)
    z = rng.uniform(-1, 1, n//2) + 1j*rng.uniform(-1, 1, n//2)
    with WideEncoder(ctx) as encoder:
        for unit in (1j, -1j):
            rows = np.frombuffer(encoder.encode(q[:2], 1, unit), dtype='<u8').reshape(2, n)
            for row, prime in zip(rows, q[:2], strict=True):
                # X**(N/2) at the odd roots, in bit-reversed order.
                i = pow(primitive_2nth_root(prime, n), n//2, prime) * int(unit.imag)
                assert np.all(row[:n//2] == i % prime) and np.all(row[n//2:] == -i % prime)
        data = encoder.encode(q, scale, z)
    assert type(data) is bytes and len(data) == 34*n*8
    rows = np.frombuffer(data, dtype='<u8').reshape(34, n)
    assert np.all(rows.max(axis=1) < np.array(q, dtype=np.uint64))
    # The first two primes suffice to recover these centered coefficients.
    pt = Poly(q[:2], rows[:2], 'ntt')
    coeff = np.array(centered_crt(intt(pt), pt.basis), dtype=np.float64)
    twisted = (coeff/scale) * np.exp(1j*np.pi*np.arange(n)/n)
    bins = np.fromiter((pow(5, k, 2*n)//2 for k in range(n//2)), dtype=np.int64)
    decoded = (n*np.fft.ifft(twisted))[bins]
    np.testing.assert_allclose(decoded, z, rtol=0, atol=1e-12)
