"""Canonical bit-reversed negacyclic NTT shared by both compilation stages."""
from functools import lru_cache


@lru_cache(maxsize=2048)
def root(n, q):
    """Least quadratic non-residue convention; reject composites before root search."""
    if not (type(q) is int and 2 < q < 2**60 and q % (2*n) == 1):
        raise ValueError('invalid NTT modulus')
    odd = q-1
    while not odd & 1:
        odd >>= 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % q == 0:
            continue
        x, d = pow(a, odd, q), odd
        if x == 1:
            continue
        while x != q-1 and d < (q-1)//2:
            x, d = x*x % q, 2*d
        if x != q-1:
            raise ValueError('composite NTT modulus')
    g = 2
    while pow(g, (q-1)//2, q) != q-1:
        g += 1
    return pow(g, (q-1)//(2*n), q)


@lru_cache(maxsize=2048)
def ntt_tables(n, q, inverse):
    """Compressed bit-reversed twiddles shared by embedded and offline NTT."""
    psi = root(n, q)
    if inverse:
        psi = pow(psi, -1, q)
    powers = [n >> (k+1) for k in range(n.bit_length()-1)]
    return tuple(pow(psi, k, q) for k in powers), tuple(pow(psi, 3*k-n, q) for k in powers)


def ntt(row, q):
    n = len(row)
    first, delta = ntt_tables(n, q, False)
    for h, w in enumerate(first):
        groups = 1 << h
        step = n//(2*groups)
        for i in range(groups):
            for j in range(i*2*step, (i*2+1)*step):
                a, b = row[j], row[j+step]*w
                row[j], row[j+step] = (a+b) % q, (a-b) % q
            j = i+1
            w = w * delta[(j & -j).bit_length()-1] % q
    return row
