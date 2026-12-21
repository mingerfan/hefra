"""Benchmark catalogs. A successful Q||P budget check is not a security proof."""
from itertools import islice
import math

DEGREES = (65536, 32768)


def layout(n, profile):
    """Bit ceilings in bottom-up order, auxiliary basis, digit width, input scale bits."""
    if n not in DEGREES:
        raise ValueError('choose N=65536 or 32768')
    if profile == 'rotation':
        width = n // 8192
        return [60]+[51]*(3*width-1), [59]*width, width, 51
    if profile == 'candidate':
        # Two work levels; then S2C, EvalMod, C2S in reverse evaluation order.
        # The actual level alignment and accuracy of this proposal are unproven.
        rounds = n.bit_length()-4
        return [60, 50, 50]+[43]*3+[59]*(6+rounds+3), [60]*3, 3, 50
    raise ValueError('unknown rotation profile')


def context(n, profile='rotation'):
    from hefra.stage1 import CryptoContext
    from hefra.stage1._native_data import _is_prime
    q_bits, p_bits, width, _ = layout(n, profile)
    bits = q_bits+p_bits
    pools = {}
    for b in set(bits):
        candidates = range((1 << b)-2*n+1, 1 << (b-1), -2*n)
        primes = tuple(islice(filter(_is_prime, candidates), bits.count(b)))
        if len(primes) != bits.count(b):
            raise ValueError(f'not enough {b}-bit NTT primes')
        pools[b] = iter(primes)
    q = tuple(next(pools[b]) for b in q_bits)
    p = tuple(next(pools[b]) for b in p_bits)
    digits = tuple(q[i:i+width] for i in range(0, len(q), width))
    ctx = CryptoContext(n, q, p, tuple(q[:i+1] for i in range(len(q))), digits,
                        catalog='single', security_profile='128-bit-ternary')
    ctx.security_check()
    if math.prod(p) <= max(map(math.prod, digits)):
        raise ValueError('P must exceed every key-switch digit')
    return ctx
