"""B4.5.2 plaintext design check, not a ciphertext benchmark or a recipe.

Collapse adjacent pow5 butterflies, then lower each group to baby/giant
rotations. Compare both maps with an independent canonical embedding, not
just a round trip. Memory is O(slots * 2**group), never a dense N-by-N map.
"""
import argparse
import json
import numpy as np


def roots(n):
    e = 1
    for _ in range(n//2):
        yield e
        e = e*5 % (2*n)


def butterfly(slots, h, inverse):
    """Return cyclic diagonals: D[k][i] multiplies x[(i+k) mod slots]."""
    i = np.arange(slots) % (2*h)
    w = np.exp((1j*np.pi/(4*h)) * np.fromiter(roots(4*h), dtype=np.int64, count=h))[i % h]
    if inverse:
        w = w.conj()
    a, b = (1., w) if inverse else (w, 1.)
    d = {0: np.where(i < h, 1., -w), h: np.where(i < h, a, 0.)}
    k = (-h) % slots
    d[k] = d.get(k, 0.) + np.where(i >= h, b, 0.)
    if inverse:
        for k in d:
            d[k] *= .5
    return d


def collapse(slots, halves, inverse):
    """(D_j R_j)(E_k R_k) = D_j * (R_j E_k) * R_(j+k)."""
    diagonals = {0: np.ones(slots)}
    for h in halves:
        composed = {}
        for j, d in butterfly(slots, h, inverse).items():
            for k, e in diagonals.items():
                shift = (j+k) % slots
                composed[shift] = composed.get(shift, 0.) + d*np.roll(e, -j)
        diagonals = composed
    return diagonals


def split(shifts, stride, slots):
    """Minimize rotation calls, breaking ties in favor of fewer giant steps."""
    def candidate(width):
        groups = {}
        babies = set()
        for k in shifts:
            b = k % (stride*width)
            groups.setdefault(k-b, []).append(b)
            babies.add(b)
        return (len(babies)+len(groups)-2, len(groups), width), groups

    # The occupied offsets form a contiguous signed interval (or a full
    # cycle). A wider baby table could leave holes in the serial chain.
    (_, _, width), groups = min(candidate(1 << i) for i in range(len(shifts).bit_length())
                             if (1 << i)*stride <= slots)
    return groups, stride*width


def chain_keys(n):
    """Signed generator steps for the five-stage grouping, both directions."""
    if n not in (65536, 32768):
        raise ValueError('expected N=65536 or N=32768')
    # The two inner blocks have 63 diagonals each. The outer one covers
    # the full 32- or 16-element cycle (positive Horner chain only).
    return (1, 8, -8, 32, 256, -256, 1024, 8192 if n == 65536 else 4096)


def apply(x, diagonals, stride):
    groups, jump = split(diagonals, stride, x.size)
    babies = {b for bs in groups.values() for b in bs}
    # Direct BSGS can hoist the common source. The alternative serial chain
    # reuses one baby key but gives up this parallelism and adds noise.
    shared, chained = {0: x}, set()
    for b in sorted(babies - {0}):
        shared[b] = np.roll(shared[b-stride], -stride)
        chained.add(stride)
        if not np.array_equal(shared[b], np.roll(x, -b)):
            raise ValueError('baby-step chain mismatch')
    blocks = {}
    for g, bs in groups.items():
        # Rotate public weights backwards before the giant-step rotation.
        blocks[g] = sum(np.roll(diagonals[g+b], g)*shared[b] for b in bs)
    direct = sum(np.roll(y, -g) for g, y in blocks.items())
    # Horner in R_jump and R_-jump. The outermost block fills a cyclic
    # subgroup, so a single positive chain suffices there.
    cyclic = len(groups)*jump == x.size
    signed = {g if cyclic or g < x.size//2 else g-x.size: y for g, y in blocks.items()}
    out = signed[0].copy()
    calls = len(shared)-1
    for direction in (1, -1):
        end = max(direction*g for g in signed)
        if end:
            step = direction*jump
            chained.add(step % x.size)
            acc = signed[direction*end]
            for k in range(end-jump, -1, -jump):
                acc = np.roll(acc, -step)
                if k:
                    acc += signed[direction*k]
                calls += 1
            out += acc
    if calls != len(babies)+len(groups)-2 or not np.allclose(out, direct, rtol=1e-12, atol=1e-12):
        raise ValueError('giant-step chain mismatch')
    return out, (babies | groups.keys()) - {0}, chained, calls


def transform(x, width, inverse):
    log_s = x.size.bit_length()-1
    if x.size != 1 << log_s or not 1 <= width <= 5:
        raise ValueError('expected power-of-two slots and groups of 1..5 stages')
    halves = [1 << j for j in range(log_s)]
    blocks = [halves[i:i+width] for i in range(0, log_s, width)]
    keys, chained = set(), set()
    rotations = terms = 0
    for block in reversed(blocks) if inverse else blocks:
        diagonals = collapse(x.size, reversed(block) if inverse else block, inverse)
        x, used, serial, calls = apply(x, diagonals, block[0])
        keys.update(used)
        chained.update(serial)
        rotations += calls
        terms += len(diagonals)
    if width == 5 and 2*x.size in (32768, 65536):
        if chained != {k % x.size for k in chain_keys(2*x.size)}:
            raise ValueError('rotation benchmark does not cover the chained schedule')
    return x, dict(depth=len(blocks), diagonal_terms=terms, direct_rotations=terms-len(blocks),
                   bsgs_rotations=rotations, rotation_keys=len(keys), chained_keys=len(chained))


def check(n, width):
    slots = n//2
    rng = np.random.default_rng(41)
    coeff = rng.uniform(-.5, .5, slots) + 1j*rng.uniform(-.5, .5, slots)
    # E[i,j] = exp(pi*i*j/N) * exp(2*pi*i*((5^i-1)/4)*j/S), with i
    # in the exponential denoting the imaginary unit, not the row index.
    order = (np.fromiter(roots(n), dtype=np.int64)-1)//4
    embedding = slots*np.fft.ifft(coeff*np.exp((1j*np.pi/n)*np.arange(slots)))[order]
    bits = slots.bit_length()-1
    paired = coeff[[int(f'{i:0{bits}b}'[::-1], 2) for i in range(slots)]]
    forward, stats = transform(paired, width, False)
    inverse, reverse = transform(embedding, width, True)
    errors = [float(np.max(np.abs(x-y))) for x, y in ((forward, embedding), (inverse, paired))]
    if stats != reverse or not all(e < 1e-9 for e in errors):
        raise ValueError(f'pow5 factorization mismatch at N={n}, group={width}: {errors}')
    return dict(N=n, group=width, **stats, forward_error=errors[0], inverse_error=errors[1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', nargs='+', type=int, choices=(65536, 32768), default=(65536, 32768))
    parser.add_argument('--group', nargs='+', type=int, choices=range(1, 6), default=range(1, 6))
    args = parser.parse_args()
    for n in args.n:
        for width in args.group:
            print(json.dumps(check(n, width)), flush=True)
