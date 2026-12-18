"""Pure Python compiler-side encoding, independent of MLIR and the runtime."""
from math import inf, isqrt, nan, ulp
from random import Random
import struct

import pytest

from hefra.stage1._native_encoding import encode_coeffs
from hefra.stage2._native_math import encode_constant
from oracle.ckks import encode_coeff
from oracle.rns_math import Poly, ntt


@pytest.mark.parametrize('n', (8, 16, 32, 64))
def test_pow5_compact_and_full(n):
    rng = Random(n)
    for count in (1, n//2-1, n//2):
        slots = [complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(count)]
        for scale in (1.25, 2**49+1, 2**49-.125):
            coeff = encode_coeffs(slots, scale, n)
            assert coeff == encode_coeff(slots, scale, N=n)
            assert all(type(c) is int for c in coeff)


def test_exact_dc_and_midpoint():
    large = (1-1j)*2**180  # forces precision refinement in the nonconstant coefficients
    tiny = ulp(0.)
    for slots, scale, dc, mid in (
        ([.5-1.5j]*4, 1., 0, -2),
        ([-1.5+2.5j]*4, 1., -2, 2),
        ([1-3j], 2., 0, -2),
        ([large, -3+5j, -large], 2., -2, 2),
        ([1+3j, complex(tiny, -tiny)], 2., 1, 1),
    ):
        coeff = encode_coeffs(slots, scale, 8)
        assert coeff == encode_coeff(slots, scale, N=8)
        assert (coeff[0], coeff[4]) == (dc, mid)


@pytest.mark.parametrize('n', (1024, 4096))
def test_large_sparse_polynomial(n):
    # 5**i alternates between 1 and 5 mod 8. Thus sqrt(2)*X**(N/4)
    # evaluates to alternating +(1+i), -(1+i) in pow5 order.
    scale = 2**49
    slots = [2+3j + (-1)**i*(1+1j) for i in range(n//2)]
    expected = [0]*n
    expected[0] = 2*scale
    expected[n//4] = (isqrt(8*scale**2)+1)//2
    expected[n//2] = 3*scale
    assert encode_coeffs(slots, scale, n) == expected


@pytest.mark.parametrize('n', (4, 8))
def test_real_aot_routes(n):
    # The shared core must still support Stage 2's smaller degrees and wide PTs.
    slots, basis = [1., -.5], (97, 193)
    data, context = struct.pack('<2d', *slots), {'ring': {'N': n}}
    expected = encode_coeff(slots, 2**49, N=n)
    assert encode_constant(data, 2**49, basis, context, 4, 'coeff') == struct.pack(f'<{n}q', *expected)
    args = (data, 2**70, basis, context, 4)
    with pytest.raises(ValueError, match='signed i64'):
        encode_constant(*args, 'coeff')
    pt = ntt(Poly.from_coeffs(encode_coeff(slots, 2**70, N=n), basis))
    assert encode_constant(*args, 'pt') == b''.join(struct.pack(f'<{n}I', *row) for row in pt.limbs)


@pytest.mark.parametrize('slots,scale,n', (
    ([], 1, 8), ([0]*5, 1, 8), ([inf], 1, 8), ([complex(0, nan)], 1, 8),
    ([0], 0, 8), ([0], -1, 8), ([0], nan, 8), ([0], inf, 8),
    ([0], 1, 4), ([0], 1, 12), ([0], 1, 8192), ([0], 1, 8.),
))
def test_invalid_inputs(slots, scale, n):
    with pytest.raises(ValueError):
        encode_coeffs(slots, scale, n)
