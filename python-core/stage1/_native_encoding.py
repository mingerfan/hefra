"""Certified pow5 inverse embedding shared by bootstrap and real AOT constants."""
from functools import lru_cache
from math import isfinite, isqrt


@lru_cache(maxsize=8)
def cos_table(n, p):
    """Qp approximations of cos(pi*k/N), k=0..N/2, absolute error <= 1 ulp.

    Compute directed integer half-angle intervals with guard bits. Taking a
    square root on the negative-cosine branch reverses the input endpoints.
    Check the final certificate rather than relying on error propagation.
    """
    guard = 2*n.bit_length()+8
    while True:
        unit = 1 << (p+guard)
        bounds = [(unit, unit), (0, 0)]
        m = 2
        while m < n:
            newer = [None]*(m+1)
            newer[::2] = bounds
            for k in range(1, m, 2):
                lo, hi = bounds[k] if k <= m//2 else (-bounds[m-k][1], -bounds[m-k][0])
                newer[k] = (isqrt((unit+lo)*unit//2), isqrt((unit+hi)*unit//2)+1)
            bounds, m = newer, 2*m
        nearest = tuple((lo+hi+(1 << guard)) >> (guard+1) for lo, hi in bounds)
        if all(max((v << guard)-lo, hi-(v << guard)) <= 1 << guard
               for v, (lo, hi) in zip(nearest, bounds)):
            return nearest
        guard *= 2


def _rn(x, shift):
    """Round x * 2**-shift to nearest integer, breaking ties to even."""
    if shift <= 0:
        return x << -shift
    q, r = divmod(x, 1 << shift)
    return q + (r > 1 << (shift-1) or r == 1 << (shift-1) and q & 1)


def encode_coeffs(slots, scale, n) -> list[int]:
    """Encode compact binary64 bootstrap slots as signed integer coefficients.

    O(N log N) normalized FFT with zero extension and one certified rounding
    after applying the exact binary64 scale. Never return an uncertain result.
    """
    if type(n) is not int or not 8 <= n <= 4096 or n & (n-1):
        raise ValueError('invalid bootstrap ring degree')
    if type(scale) not in (float, int):
        raise ValueError('invalid CKKS scale')
    values = []
    try:
        scale = float(scale)
        if not isfinite(scale) or scale <= 0:
            raise ValueError('invalid CKKS scale')
        for z in slots:
            if len(values) == n//2:
                raise ValueError('too many CKKS slots')
            if type(z) not in (complex, float, int) or not (isfinite(z.real) and isfinite(z.imag)):
                raise ValueError('invalid CKKS slot')
            values.append(complex(z))
    except (TypeError, OverflowError) as exc:
        raise ValueError('invalid CKKS scale/slots') from exc
    if not values:
        raise ValueError('expected nonempty CKKS slots')
    return _encode_binary64(values, scale, n)


def _encode_binary64(slots, scale, n):
    """Shared core for validated binary64 slots (Stage 2 supports other degrees)."""
    # Exactly represent both components by integers with one binary exponent.
    pairs = [(z.real.as_integer_ratio(), z.imag.as_integer_ratio()) for z in slots]
    den = max(d.bit_length()-1 for pair in pairs for _, d in pair)
    weights = [(a << (den-b.bit_length()+1), c << (den-d.bit_length()+1))
               for (a, b), (c, d) in pairs]
    mant, d = scale.as_integer_ratio()
    scale_shift = den + d.bit_length()-1
    logn = n.bit_length()-1
    # Every e = 5**i is 1 mod 4. At j = 0, N/2 the conjugate pairs
    # contribute exactly 2*Re(z), 2*Im(z), respectively. These are the
    # only possible half ties: at other j all nonzero contributions are
    # nonconstant cyclotomic cosines, independent of 1 over the rationals.
    dc = _rn(sum(x for x, _ in weights)*mant, scale_shift+logn-1)
    mid = _rn(sum(y for _, y in weights)*mant, scale_shift+logn-1)
    if len(weights) == n//2 and min(weights) == max(weights):
        return [dc] + [0]*(n//2-1) + [mid] + [0]*(n//2-1)
    top = max(abs(w).bit_length() for pair in weights for w in pair)
    rev = [0]*n
    for k in range(1, n):
        rev[k] = (rev[k//2] >> 1) | ((k & 1)*(n//2))
    # In units S=2**p the exact normalized butterflies have norm <= sqrt(2)*S.
    # Initial error is < 2; the bound below keeps computed norms < 2*S.
    # Hence root error <= sqrt(2)/S costs < 3 units, and each complex floor
    # (product, halving) costs < 2. Exact stages are nonexpansive in max
    # complex norm, so these errors add. Keep the looser Stage 2 radius.
    radius = 2 + 260*logn + 515
    for p in (112, 224, 448, 896, 1792, 3584, 4096):
        cs = cos_table(n, p)
        roots = [(cs[k] if k <= n//2 else -cs[n-k], -cs[abs(n//2-k)]) for k in range(n)]
        work = [(0, 0)]*n
        e = 1
        for re, im in weights:
            # Odd exponents e and 2*N-e map to complementary bit-reversed bins.
            k = rev[e//2]
            x, y = _rn(re, top-p), _rn(im, top-p)
            work[k], work[n-1-k] = (x, y), (x, -y)
            e = (5*e) % (2*n)
        half = 1
        while half < n:
            for base in range(0, n, 2*half):
                for j in range(half):
                    i = base+j
                    u, v = work[i]
                    x, y = work[i+half]
                    a, b = roots[j*(n//half)]
                    t, s = (x*a-y*b) >> p, (x*b+y*a) >> p
                    work[i] = ((u+t)//2, (v+s)//2)
                    work[i+half] = ((u-t)//2, (v-s)//2)
            half *= 2
        # Untwist by exp(-i*pi*j/N) before rounding the combined real part.
        coeff = [dc]
        shift = scale_shift + p - top
        for j in range(1, n):
            if j == n//2:
                coeff.append(mid)
                continue
            x, y = work[j]
            a, b = roots[j]
            v = (x*a-y*b) >> p
            lo, hi = (_rn((v+err)*mant, shift) for err in (-radius, radius))
            if lo != hi:
                break
            coeff.append(lo)
        else:
            return coeff
    raise ValueError('CKKS rounding is uncertified at 4096 bits')
