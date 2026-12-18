"""SIGNED512 arithmetic: sparse coefficient probes vs the actual portable SSA.

The reference never walks an implementation. It applies inverse butterflies to
an identity matrix, encodes the resulting diagonals, and works in Z[X]/(X^N+1).
The other side knows no buckets: it interprets SSA on ordered u64 NTT rows.
No runtime kernels, producer term tables, or benchmark arithmetic are used.
"""
from collections import Counter, defaultdict
from functools import cache
from math import prod
from random import Random

import numpy as np

from oracle import ckks, rns_math as r

N, S = 512, 256


def _add(*polys):
    return tuple(map(sum, zip(*polys, strict=True)))


def _scale(k, a):
    return tuple(k*x for x in a)


def _mul(sparse, other):
    out = [0]*(2*N)
    for i, x in enumerate(sparse):
        if x:
            for j, y in enumerate(other, i):
                out[j] += x*y
    return tuple(out[j]-out[N+j] for j in range(N))


def _sigma(a, g):
    out = [0]*N
    for i, x in enumerate(a):
        j = i*g % (2*N)
        out[j % N] = x if j < N else -x
    return tuple(out)


def _probes(q, p, digits):
    # Deliberately sparse, NOT secure samples. Full-width masks exercise all
    # digit centers and P remainders, but keep schoolbook products cheap.
    rng = Random(512+len(q))
    Q, P = prod(q), prod(p)

    def sample(weight, modulus):
        a = [0]*N
        for i in rng.sample(range(N), weight):
            a[i] = rng.randrange(1, modulus)*rng.choice((-1, 1))
        return tuple(a)

    s = sample(3, 2)
    a = sample(2, Q)
    x = _add(sample(3, 1 << 40), sample(1, 2), _scale(-1, _mul(s, a))), a

    @cache
    def key(g):
        dst = _sigma(s, pow(g, -1, 2*N))
        rows = []
        for d in digits:
            gadget = (Q//d)*pow(Q//d, -1, d)
            mask = sample(1, Q*P)
            b = _add(_scale(P*gadget, s), sample(1, 2), _scale(-1, _mul(mask, dst)))
            rows.append((b, mask))
        return rows

    return x, key


def _inverse(stride):
    # Act on all 256 slot unit vectors at once, not by composing diagonals.
    matrix = np.eye(S, dtype=np.complex128)
    for h in (16*stride, 8*stride, 4*stride, 2*stride, stride):
        w = np.exp((-1j*np.pi/(4*h))*np.array([pow(5, j, 8*h) for j in range(h)]))
        pairs = matrix.reshape(-1, 2, h, S)
        a, b = pairs[:, 0].copy(), pairs[:, 1].copy()
        pairs[:, 0], pairs[:, 1] = a+b, w[:, None]*(a-b)
    return matrix


def _reference(x, key, digits, P, stride, gain, scale):
    def down(v):
        return tuple((a+P//2)//P for a in v)

    def rotate(residual, high, step):
        g = pow(5, step, 2*N)
        ds = [tuple((a+d//2) % d-d//2 for a in high) for d in digits]
        u, v = (_add(*(_mul(pair[k], z) for z, pair in zip(ds, key(g), strict=True))) for k in (0, 1))
        return _sigma(_add(residual, u), g), _sigma(v, g)

    zero = tuple(_scale(P, a) for a in x)
    babies = [zero]+[rotate(zero[0], x[1], i*stride) for i in range(1, 8)]
    matrix, slots = _inverse(stride), np.arange(S)
    # Discover support in *cyclic* diagonal order, not from a bucket table.
    pts, buckets = [], defaultdict(list)
    for shift in range(S):
        diagonal = matrix[slots, (slots+shift) % S]
        if not np.any(diagonal):
            continue
        signed = shift-S if stride != 8 and shift >= S//2 else shift
        giant, baby = divmod(signed, 8*stride)
        assert baby % stride == 0
        row = diagonal[(slots-giant*8*stride) % S]
        buckets[giant].append((baby//stride, len(pts)))
        pts.append(ckks.encode_coeff(row*gain, scale))
    if stride != 8:
        assert buckets[-4] == [(b, b+31) for b in range(1, 8)]

    totals, projected = [], {}
    for g, terms in buckets.items():
        u, v = (_add(*(_mul(babies[b][k], pts[i]) for b, i in terms)) for k in (0, 1))
        if g:
            projected[g] = down(v)  # only c1; c0 remains in QP
            u, v = rotate(u, projected[g], g*8*stride)
        totals.append((u, v))
    out = tuple(down(_add(*parts)) for parts in zip(*totals, strict=True))
    return pts, projected, out


def _rows(a, basis):
    return np.array([[v % m for v in a] for m in basis], dtype=np.uint64)


def _crt(rows, basis):
    return r.centered_crt(r.Poly(basis, rows), basis)


@cache
def _tables(basis, inverse):
    assert max(basis) < 2**32  # every product of canonical residues fits u64
    return (np.array(basis, dtype=np.uint64)[:, None],
            np.array([r._twiddles(m, N, inverse) for m in basis], dtype=np.uint64))


def _ntt(rows, basis, inverse=False):
    # Batch the independent tests/oracle butterflies over all primes and lanes.
    # Reduce differences *before* the multiplication, including on the INTT.
    mods, tw = _tables(basis, inverse)
    out = rows.copy(order='C')
    stages = range(N.bit_length()-1)
    for stage in reversed(stages) if inverse else stages:
        groups = 1 << stage
        a = out.reshape(len(basis), groups, 2, -1)
        u, v = a[:, :, 0], a[:, :, 1]
        m, w = mods[:, :, None], tw[:, groups:2*groups, None]
        t = v if inverse else v*w % m
        plus, minus = (u+t) % m, (u+m-t) % m
        u[:], v[:] = plus, minus*w % m if inverse else minus
    if inverse:
        out = out*np.array([pow(N, -1, m) for m in basis], dtype=np.uint64)[:, None] % mods
    return out


def _interpret(block, q, p, partitions, x, key, data):
    from hefra.mlir import inspect_type, ir

    qp = q+p
    q_mods, _ = _tables(q, False)
    qp_mods, _ = _tables(qp, False)
    P = prod(p)
    factor = np.array([P % m for m in q], dtype=np.uint64)[:, None]
    inv = np.array([pow(P, -1, m) for m in q], dtype=np.uint64)[:, None]
    rev = np.array(r._bitrev(N))
    projections = []

    def evaluate(op, args):
        match op.name:
            case 'rns.ct_unpack':
                return args[0]
            case 'rns.ct_pack':
                return (tuple(args),)
            case 'rns.pt_ref':
                return (data[op.attributes['pt_id'].value],)
            case 'rns.pt_unpack':
                return args
            case 'rns.evk_ref':
                return (inspect_type(op.result.type)['galois_elt'],)
            case 'rns.embed_p':
                return (np.vstack((args[0]*factor % q_mods, np.zeros((len(p), N), np.uint64))),)
            case 'rns.intt' | 'rns.ntt':
                basis = tuple(inspect_type(op.result.type)['basis'])
                return (_ntt(args[0], basis, op.name == 'rns.intt'),)
            case 'rns.mod_up':
                d = partitions[int(op.attributes['digit_idx'])]
                return (_rows(_crt(args[0][[q.index(m) for m in d]], d), qp),)
            case 'rns.mod_down':
                remainder = _rows(_crt(args[0][len(q):], p), q)
                result = ((args[0][:len(q)]+q_mods-remainder) % q_mods)*inv % q_mods
                projections.append(result)
                return (result,)
            case 'rns.key_switch_inner':
                *ds, g = args
                ids = list(ir.DenseIntElementsAttr(op.attributes['active_digit_ids']))
                result = np.zeros((2, len(qp), N), np.uint64)
                for d, j in zip(ds, ids, strict=True):
                    for k, a in enumerate(key(g)[j]):
                        result[k] = (result[k]+d*_ntt(_rows(a, qp), qp) % qp_mods) % qp_mods
                return result
            case 'rns.poly_mul':
                return (args[0]*args[1] % qp_mods,)
            case 'rns.poly_add':
                return ((args[0]+args[1]) % qp_mods,)
            case 'rns.automorphism':
                g = int(op.attributes['galois_elt'])
                return (args[0][:, rev[((2*rev+1)*g % (2*N))//2]],)
            case _:
                raise AssertionError(op.name)

    arg, = block.arguments
    values = {arg: tuple(_ntt(_rows(a, q), q) for a in x)}
    *body, ret = [v.operation for v in block.operations]
    assert body[0].name == 'rns.ct_unpack' and body[-1].name == 'rns.ct_pack' and ret.name == 'func.return'
    remaining = Counter(v for op in body for v in op.operands)
    for op in body:
        results = evaluate(op, [values[v] for v in op.operands])
        values.update(zip(op.results, results, strict=True))
        for v in op.operands:
            remaining[v] -= 1
            if not remaining[v]:
                del values[v]
    return projections, values[ret.operands[0]]


def check_signed(artifact):
    from hefra.mlir import inspect_type
    from hefra.stage1 import consume_qp_plaintexts

    ctx = artifact.context
    assert ctx.N == N and ctx.security_profile == 'test-only-ternary'
    q43, p = ctx.working_prime_universe, ctx.ordered_P
    assert (len(q43), len(p)) == (43, 11)
    payloads = dict(consume_qp_plaintexts(artifact))
    with artifact.module.context:
        _, *functions = artifact.module.body.operations
        blocks = [fn.regions[0].blocks[0] for fn in functions]
        low = inspect_type(blocks[0].arguments[0].type)['scale']
        gains = (1., 2.**-6, 64*low/(prod(q43[:2])*34*S))
        for layer, (block, stride, gain) in enumerate(zip(blocks, (8, 2, 1), gains, strict=True)):
            q = q43[:43-layer]
            assert tuple(inspect_type(block.arguments[0].type)['basis']) == q
            partitions = tuple(q[i:i+11] for i in range(0, len(q), 11))
            digits = tuple(map(prod, partitions))
            refs = {v.attributes['pt_id'].value: inspect_type(v.results[0].type)
                    for v in block.operations if v.operation.name == 'rns.pt_ref'}
            assert len(refs) == (32 if layer == 0 else 63)
            assert all(tuple(t['basis']) == q+p for t in refs.values())
            scale, = {t['scale'] for t in refs.values()}
            x, key = _probes(q, p, digits)
            pts, projected, expected = _reference(x, key, digits, prod(p), stride, gain, scale)
            data = {}
            for name, pt in zip(sorted(refs), pts, strict=True):
                data[name] = np.frombuffer(payloads.pop(name), '<u8').reshape(len(q+p), N)
                np.testing.assert_array_equal(data[name], _ntt(_rows(pt, q+p), q+p), err_msg=name)
            projections, actual = _interpret(block, q, p, partitions, x, key, data)
            assert len(projections) == len(projected)+2
            for g, high in projected.items():
                want = _rows(high, q)
                assert sum(np.array_equal(want, z) for z in projections) == 1, (layer, g)
            # Compare both returned CT components BEFORE the caller's rescale.
            for k, (got, want) in enumerate(zip(actual, expected, strict=True)):
                gold = r.ntt(r.Poly.from_coeffs(want, q))
                np.testing.assert_array_equal(got, gold.limbs, err_msg=f'L{layer} c{k}')
    assert not payloads
