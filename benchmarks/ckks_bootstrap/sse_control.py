"""Offline H192 -> H32 carry control. No full-basis key targeting either secret."""
from array import array
from contextlib import closing
import json
from math import prod
from pathlib import Path
from random import Random
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks import _ckks_client as ckks
from benchmarks.ckks_bootstrap import sse, wide


def control(ctx, seed, values, fmt):
    """Ephemeral local witness, no serialized keys, no application-key alias."""
    q, p, n = ctx.basis_at_level[0], ctx.ordered_P[:2], ctx.N
    ctx.security_check()
    assert len(q) == len(p) == 2 and prod(p) > prod(q)
    label = f'hefra:sse:control:v1:{ctx.context_id}:{seed}'
    main, temporary = (ckks._sparse(f'{label}:h{h}', n, h) for h in (192, 32))
    with closing(ckks.CkksClient(ctx, fmt, seed=seed)) as c:
        lo, ext = c._working(q), c._basis(q+p)
        re, im = (array('d', (part(z) for z in values)) for part in (lambda z: z.real, lambda z: z.imag))
        assert len(re) == len(im) == n//2
        msg = lo.op(ckks.ONLINE_ENCODE, re, im, scale=wide.SCALE)
        x = sum_arrays(ckks._rlwe(lo, msg, lo.op(ckks.COEFF_TO_NTT, array('q', main)), label+':enc'), lo.code)
        # Single digit: P*s on Q2, zero on P2. Multiply in RNS (P exceeds i64).
        factors = sum_arrays((array(lo.code, [prod(p) % m])*n for m in q+p), lo.code)
        signal = ext.op(ckks.MUL, factors, ext.op(ckks.COEFF_TO_NTT, array('q', main)))
        evk = ckks._rlwe(ext, signal, ext.op(ckks.COEFF_TO_NTT, array('q', temporary)), label+':enter')
        key = sum_arrays((v[i:i+n] for i in range(0, 4*n, n) for v in evk), lo.code)
        y = sse._entry_witness(c, x, q, p, key)

        def phase(pair, secret):
            # Q4 suffices to recover the integer convolution exactly. No EVK there.
            check = ctx.working_prime_universe[:4]
            assert prod(check) > (len(secret)+1)*prod(q)
            work = c._working(check)
            a, b = (sse._extend(c, v, q, check) for v in (pair[:2*n], pair[2*n:]))
            z = work.op(ckks.MADD, b, work.op(ckks.COEFF_TO_NTT, array('q', secret)), a)
            high = ckks._centered(work.op(ckks.INTT, z), check, n)
            parts = [divmod(v+prod(q)//2, prod(q)) for v in high]
            return [r-prod(q)//2 for _, r in parts], [i for i, _ in parts]

        before, direct = phase(x, main)
        after, entered = phase(y, temporary)
        error = sse.stats([b-a for a, b in zip(before, after, strict=True)])
        bound = sse.noise_bound(n, [q], p, 32)
        assert error['max_abs'] <= bound and 2*(max(map(abs, before))+bound) < prod(q)
        assert max(map(abs, entered)) <= 16 and max(map(abs, direct)) <= 96
        return dict(seed=seed, direct=sse.stats(direct), entered=sse.stats(entered), entry_error=error)


def sum_arrays(rows, code):
    flat = array(code)
    for row in rows:
        flat.extend(row)
    return flat


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    rng = Random(wide.SLOT_SEED)
    values = [complex(rng.uniform(-.5, .5), rng.uniform(-.5, .5)) for _ in range(wide.N//2)]
    ctx = wide.context('q34p9')
    for seed in (17, 23, 71):
        narrow, broad = (control(ctx, seed, values, fmt) for fmt in wide.WORDS)
        assert narrow == broad
        print(json.dumps(narrow, allow_nan=False))
