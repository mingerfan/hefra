"""Trusted test client only. Generate test ciphertexts in Hefra coordinates and check returned words."""
from array import array
from hashlib import sha256
import math
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory

N = 4096
Q = (4255252481, 4255645697, 4258922497, 4260364289)
P = (4261675009, 4264427521)
STEPS = (1, -2, 3)
WORDS = N * len(Q)
SCALE = math.sqrt(float(Q[2] * Q[3]) * 2**40)


def ntt(poly, q, inverse=False):
    """Negacyclic radix-2 transform, with bit-reversed odd powers of the Hefra root."""
    g = next(g for g in range(2, q) if pow(g, (q-1)//2, q) == q-1)
    root = pow(g, (q-1)//(2*N), q)
    if inverse:
        root = pow(root, -1, q)
    row = list(poly)
    stages = range(N.bit_length() - 1)
    for stage in reversed(stages) if inverse else stages:
        half = N >> (stage + 1)
        for j in range(1 << stage):
            w = pow(root, int(f'{j + (1 << stage):012b}'[::-1], 2), q)
            for i in range(2*j*half, (2*j+1)*half):
                x, y = row[i], row[i+half]
                if inverse:
                    row[i], row[i+half] = (x+y) % q, (x-y)*w % q
                else:
                    row[i], row[i+half] = (x+y*w) % q, (x-y*w) % q
    if inverse:
        inv_n = pow(N, -1, q)
        return [x * inv_n % q for x in row]
    return row


def encrypt(message, sk, rng):
    # Test-only RLWE sample: c0 + c1*s = m + e, including nonzero c1.
    noisy = [x + rng.randint(-3, 3) for x in message]
    c0, c1 = [], []
    for q, secret in zip(Q, sk):
        a = [rng.randrange(q) for _ in range(N)]
        c1.extend(a)
        c0.extend((b-r*s) % q for b, r, s in zip(ntt(noisy, q), a, secret))
    return c0 + c1


def rotate(message, step):
    exponent = pow(5, step, 2*N)
    result = [0] * N
    for i, x in enumerate(message):
        j = i * exponent % (2*N)
        result[j % N] = x if j < N else -x
    return result


def check_decrypted(ct, expected, sk):
    # Recover the signed error independently on EVERY limb. Bound all complex
    # slots by ||coeff error||_1 / scale without an FFT implementation.
    error = None
    for i, (q, secret) in enumerate(zip(Q, sk)):
        off = i*N
        c0, c1 = ct[off:off+N], ct[WORDS+off:WORDS+off+N]
        assert max(*c0, *c1) < q
        clear = ntt([(x + y*s) % q for x, y, s in zip(c0, c1, secret)], q, True)
        diff = [(x - y + q//2) % q - q//2 for x, y in zip(clear, expected)]
        assert error is None or error == diff, 'RNS limbs disagree after decryption'
        error = diff
    bound = sum(map(abs, error)) / SCALE
    assert bound < 1e-7, ('rotation or coordinate conversion error', bound)
    return bound


def combine(x, y, sign=1):
    return [(a + sign*b) % Q[(i//N) % len(Q)] for i, (a, b) in enumerate(zip(x, y))]


def verify(folder, iteration, x, y, mx, my, sk):
    result = array('I', (folder / f'out{iteration}').read_bytes())
    assert len(result) == 12*2*WORDS
    a, b, c, d, e, *many, last = [list(result[i:i+2*WORDS]) for i in range(0, len(result), 2*WORDS)]
    assert a == combine(combine(x, y), x) and b == combine(y, y)
    assert c == combine(a, b, -1) and last == combine(d, e, -1)
    ma = [2*u+v for u, v in zip(mx, my)]
    mb = [2*v for v in my]
    mc = [u-v for u, v in zip(ma, mb)]
    wants = [rotate(mc, s) for s in STEPS[:2]] + [rotate(m, s) for m in (ma, mb) for s in STEPS]
    errors = [check_decrypted(ct, msg, sk) for ct, msg in zip([d, e, *many], wants, strict=True)]
    consumer = check_decrypted(last, [a - b for a, b in zip(*wants[:2])], sk)
    print(f'iteration={iteration}: 12 outputs, exact pointwise residues; max rotation slot error bound {max(errors):.3g}; '
          f'post-rotation subtraction bound {consumer:.3g}')


def main(build, export=None):
    rng = random.Random(1337)  # public test vectors, not cryptographic randomness
    secret = [0]*N
    for i in rng.sample(range(N), 64):
        secret[i] = rng.choice([-1, 1])
    sk = [ntt(secret, q) for q in Q]
    csv = lambda values: ','.join(map(str, values))
    with TemporaryDirectory(dir=build) as tmp:
        root = Path(tmp)
        key = root / 'galois'
        subprocess.run([build / 'prepare', str(N), csv(Q), csv(P), csv(STEPS), key],
                       input=array('b', secret).tobytes(), check=True)
        digest = sha256(key.read_bytes()).hexdigest()
        cases = []
        for i in range(2):
            mx, my = ([rng.randint(-10000000, 10000000) for _ in range(N)] for _ in range(2))
            x, y = encrypt(mx, sk, rng), encrypt(my, sk, rng)
            (root / f'in{i}').write_bytes(array('I', x + y).tobytes())
            cases.append((x, y, mx, my))
        args = [build / 'session_check', root, digest, export] if export else [build / 'direct_check', root, digest]
        subprocess.run(args, check=True)
        for i, case in enumerate(cases):
            verify(root, i, *case, sk)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('run without -O')
    main(*map(Path, sys.argv[1:]))
