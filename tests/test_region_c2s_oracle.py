"""6b toy oracle and 6f-2 arithmetic replay of portable SIGNED512 functions.

At N=32 the checked straight-line program is also the input to our Double
evaluator. Its local toy grammar is not a portable artifact recognizer.
No secret, execution result, or producer-supplied term summary enters the
verifier. The ordinary algorithms use a separate loop.
"""
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from math import prod
import os
from random import Random

import pytest

N, S, B = 32, 16, 4
Q_ROWS = (65537, 114689, 147457, 163841)
P_ROWS = (188417, 270337)
DIGITS = (Q_ROWS[:2], Q_ROWS[2:])
Q, P = prod(Q_ROWS), prod(P_ROWS)
QP = Q*P
SCALE, PT_SCALE, PT_BOUND = 1 << 24, 1 << 10, 511
SOURCE = 'sse.exit:0'
PORT = (SOURCE, 'ks0', Q_ROWS, 'coeff', SCALE)
EXIT = ('ks0', Q_ROWS, 'coeff', SCALE*PT_SCALE)
ZERO = (0,)*N


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def centered(a, modulus):
    return tuple((v + modulus//2) % modulus - modulus//2 for v in a)


def mul(a, b):
    # Z[X]/(X^N+1), no reduction to machine words even in the accumulator.
    r = [0]*(2*N)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            r[i+j] += x*y
    return tuple(r[j]-r[N+j] for j in range(N))


def add(*polys):
    return tuple(map(sum, zip(*polys, strict=True)))


def times(k, a):
    return tuple(k*x for x in a)


def norm(a):
    return max(map(abs, a))


def galois(step):
    return pow(5, step % S, 2*N)


def sigma(a, g):
    out = [0]*N
    for i, x in enumerate(a):
        j = i*g % (2*N)
        out[j % N] = x if j < N else -x
    return tuple(out)


def rows(a, basis):
    return tuple(tuple(v % m for v in a) for m in basis)


def crt(data, basis):
    m = prod(basis)
    factors = [m//p * pow(m//p, -1, p) for p in basis]
    return centered(add(*(times(f, r) for f, r in zip(factors, data, strict=True))), m)


def mod_up(a, digit):
    # Ordinary HYBRID extends ONE centered digit, not the whole ciphertext.
    return crt(rows(a, digit), digit)


def mod_raise(a):
    return crt(rows(a, Q_ROWS), Q_ROWS)  # single joint centered lift to QP


def embed(a):
    return centered(times(P, a), QP)


def down(a):
    return centered(tuple((v-r)//P for v, r in zip(a, centered(a, P), strict=True)), Q)


def gadget(digit):
    d = prod(digit)
    return Q//d * pow(Q//d, -1, d)  # 1 on that digit, 0 on all other Q rows


def polynomial(seed, bound):
    rng = Random(seed)
    return tuple(rng.randint(-bound, bound) for _ in range(N))


# Fixed identities name the *already pre-rotated* PTs, not their payload hashes.
PTS = tuple(polynomial(1000+i, PT_BOUND) for i in range(S))


@dataclass(frozen=True)
class Plain:
    identity: int
    residues: tuple
    scale: int = PT_SCALE


def read_pt(pt):
    require(isinstance(pt, Plain) and type(pt.identity) is int and 0 <= pt.identity < S and
            type(pt.scale) is int and pt.scale == PT_SCALE, 'PT identity/scale')
    basis = Q_ROWS+P_ROWS
    require(len(pt.residues) == len(basis) and all(
        len(row) == N and all(type(v) is int and 0 <= v < q for v in row)
        for row, q in zip(pt.residues, basis, strict=True)), 'PT layout')
    a = crt(pt.residues[:len(Q_ROWS)], Q_ROWS)
    require(norm(a) <= PT_BOUND and a == PTS[pt.identity] and
            pt.residues == rows(a, Q_ROWS + P_ROWS), 'not a single bounded QP PT')
    return a


def make_pt(i):
    pt = Plain(i, rows(PTS[i], Q_ROWS + P_ROWS))
    read_pt(pt)
    return pt


@dataclass(frozen=True)
class Key:
    g: int
    direction: str = 'ks0:s->inv_sigma_s'
    basis: tuple = Q_ROWS + P_ROWS
    digits: tuple = DIGITS
    convention: str = 'hybrid-crt-idempotent'


def encrypt(msg, secret, modulus, rng):
    a = tuple(rng.randrange(modulus) for _ in range(N))
    noise = tuple(rng.randint(-1, 1) for _ in range(N))
    assert norm(noise) == 1
    b = add(msg, noise, times(-1, mul(a, secret)))
    return centered(b, modulus), a


def fixture(seed):
    rng = Random(seed)
    secret, msg = polynomial(seed+10, 1), polynomial(seed+20, SCALE//4)
    x = encrypt(msg, secret, Q, rng)
    keys = {}
    for step in (1, 2, 3, 4, 8, 12):
        g = galois(step)
        dst = sigma(secret, pow(g, -1, 2*N))
        keys[Key(g)] = tuple(encrypt(times(P*gadget(d), secret), dst, QP, rng) for d in DIGITS)
    return msg, secret, x, keys


def inner(digits, key):
    return tuple(centered(add(*(mul(d, pair[k]) for d, pair in zip(digits, key, strict=True))), QP)
                 for k in range(2))


def phase(ct, secret, modulus):
    return centered(add(ct[0], mul(ct[1], secret)), modulus)


def ordinary(x, keys, single):
    """Reference chain or same-source direct baby. Both project every KS."""
    counts = Counter()

    def decompose(ct):
        counts['up'] += len(DIGITS)
        return [mod_up(ct[1], d) for d in DIGITS]

    def rotate(ct, step, digits=None):
        g = galois(step)
        u, v = inner(decompose(ct) if digits is None else digits, keys[Key(g)])
        counts['down'] += 2
        # Standard residual AFTER ModDown; never reuse Double's lazy formula.
        return centered(sigma(add(ct[0], down(u)), g), Q), sigma(down(v), g)

    babies = [x]
    shared = decompose(x) if single else None
    for i in range(1, B):
        babies.append(rotate(x, i, shared) if single else rotate(babies[-1], 1))
    terms = [tuple(centered(mul(a, pt), Q) for a in babies[i % B]) for i, pt in enumerate(PTS)]
    buckets = [tuple(centered(add(*component), Q) for component in zip(*terms[j:j+B], strict=True))
               for j in range(0, S, B)]
    out = buckets[-1]
    for bucket in reversed(buckets[:-1]):
        out = tuple(centered(add(a, b), Q) for a, b in zip(rotate(out, B), bucket, strict=True))
    assert counts == {'up': 8 if single else 12, 'down': 12}
    return out, terms


@dataclass(frozen=True)
class Op:
    name: str
    args: tuple = ()  # actual producer indices
    attr: object = None


def seal(ops):
    """Local Merkle checks are only corruption detection, not authorization."""
    hashes = []
    for i, op in enumerate(ops):
        require(all(type(j) is int and 0 <= j < i for j in op.args), 'not straight-line SSA')
        hashes.append(sha256(repr((op, tuple(hashes[j] for j in op.args))).encode()).hexdigest())
    return tuple(hashes)


def double_program():
    ops = []

    def put(name, *args, attr=None):
        ops.append(Op(name, args, attr))
        return len(ops)-1

    def digits(a):
        return tuple(put('up', a, attr=d) for d in DIGITS)

    def rotate(residual, ds, step):
        g = galois(step)
        pair = put('inner', *ds, attr=(step, Key(g)))
        u, v = (put('part', pair, attr=k) for k in (0, 1))
        return put('auto', put('add', residual, u), attr=g), put('auto', v, attr=g)

    x = put('input', attr=PORT)
    c0, c1 = (put('part', x, attr=k) for k in (0, 1))
    zero = put('embed', c0), put('embed', c1)
    shared = digits(c1)
    babies = [zero] + [rotate(zero[0], shared, b) for b in range(1, B)]
    contributions = []
    for g in range(0, S, B):
        terms = []
        for b, baby in enumerate(babies):
            pt = put('pt', attr=make_pt(g+b))
            terms.append(tuple(put('mul', a, pt) for a in baby))
        u, v = (put('sum', *parts) for parts in zip(*terms, strict=True))
        # The asymmetric boundary is two polynomials, NEVER a Q ciphertext.
        if g:
            u, v = rotate(u, digits(put('down', v, attr=P_ROWS)), g)
        contributions.append((u, v))
    out = [put('down', put('sum', *parts), attr=P_ROWS) for parts in zip(*contributions, strict=True)]
    put('pack', *out, attr=EXIT)
    return ops


def reference_terms():
    """Expand serial baby + Horner symbolically, not from the candidate."""
    babies = [0]
    while len(babies) < B:
        babies.append((babies[-1]+1) % S)
    acc = []
    for start in reversed(range(0, S, B)):
        acc = [(src, (x+B) % S, pt, (p+B) % S) for src, x, pt, p in acc]
        acc.extend((SOURCE, step, start+i, 0) for i, step in enumerate(babies))
    return Counter(acc)


def recover(ops):
    """Backwards translation check. Grammar fixes domain/basis at each port.

    Only pack and input have Q CT type. All adds, sums, multiplies, inner
    results and automorphisms are coefficient QP; down is QP -> Q, up and
    embed are Q -> QP. No free-form operand, projection or attribute.
    """
    seen, terms, babies = set(), Counter(), {}

    def take(i, name, n, attr=None):
        op = ops[i]
        require(type(op.attr) is type(attr) and (op.name, len(op.args), op.attr) == (name, n, attr), 'expected '+name)
        seen.add(i)
        return op.args

    def project(i):
        a, = take(i, 'down', 1, P_ROWS)
        return a

    def switched(pair):
        a, b = pair
        g = ops[a].attr
        u, = take(a, 'auto', 1, g)
        v, = take(b, 'auto', 1, g)
        residual, u = take(u, 'add', 2)
        inner_id, = take(u, 'part', 1, 0)
        require(take(v, 'part', 1, 1) == (inner_id,), 'mixed inner components')
        require(ops[inner_id].name == 'inner' and isinstance(ops[inner_id].attr, tuple) and
                len(ops[inner_id].attr) == 2, 'expected inner')
        step, _ = ops[inner_id].attr
        require(type(step) is int and step % S and type(g) is int and galois(step) == g, 'wrong automorphism')
        ds = take(inner_id, 'inner', len(DIGITS), (step, Key(g)))
        sources = [take(d, 'up', 1, digit)[0] for d, digit in zip(ds, DIGITS, strict=True)]
        require(len(set(sources)) == 1, 'mixed digit sources')
        return step % S, residual, sources[0], ds

    def source(i, k):
        origin, = take(i, 'part', 1, k)
        take(origin, 'input', 0, PORT)
        require(origin == 0, 'different input source')
        return ops[origin].attr[0]

    out = take(len(ops)-1, 'pack', 2, EXIT)
    totals = [take(project(i), 'sum', S//B) for i in out]
    for pair in zip(*totals, strict=True):
        if ops[pair[0]].name == 'auto':
            g, u, v, _ = switched(pair)
            require(g % B == 0, 'giant step')
            pair = u, project(v)  # same bucket must supply QP c0 and projected c1
        else:
            g = 0
        products = [take(i, 'sum', B) for i in pair]
        for lhs, rhs in zip(*products, strict=True):
            a, pt = take(lhs, 'mul', 2)
            b, other = take(rhs, 'mul', 2)
            require(pt == other, 'different PT on two components')
            literal = ops[pt].attr
            take(pt, 'pt', 0, literal)
            read_pt(literal)
            if ops[a].name == 'auto':
                step, residual, c1, ds = switched((a, b))
                require(0 < step < B, 'baby step')
                require(babies.setdefault('digits', ds) == ds, 'unshared baby decomposition')
            else:
                step, residual = 0, a
                c1, = take(b, 'embed', 1)
            c0, = take(residual, 'embed', 1)
            src = source(c0, 0)
            require(source(c1, 1) == src, 'different component sources')
            require(babies.setdefault(step, (a, b)) == (a, b), 'different baby sources')
            terms[src, (step+g) % S, literal.identity, g % S] += 1
    require(len(seen) == len(ops), 'dead or escaping op')
    return terms


def verify(ops, hashes):
    require(seal(ops) == hashes, 'invalid local digest')
    require(recover(ops) == reference_terms(), 'reference terms differ')


def double(ops, x, keys):
    verify(ops, seal(ops))
    values, terms = [], [[] for _ in range(S)]
    for op in ops:
        args = [values[i] for i in op.args]
        attr = op.attr
        match op.name:
            case 'input':
                y = x
            case 'part':
                y = args[0][attr]
            case 'embed':
                y = embed(args[0])
            case 'up':
                y = mod_up(args[0], attr)
            case 'inner':
                y = inner(args, keys[attr[1]])
            case 'auto':
                y = sigma(args[0], attr)
            case 'pt':
                y = read_pt(attr)
            case 'mul':
                y = centered(mul(*args), QP)
                terms[ops[op.args[1]].attr.identity].append(y)
            case 'add' | 'sum':
                y = centered(add(*args), QP)
            case 'down':
                y = down(args[0])
            case 'pack':
                y = tuple(args)
            case _:
                raise ValueError('unknown op')
        values.append(y)
    return values[-1], terms


@pytest.mark.parametrize('seed', [3, 17, 71])
def test_noisy_horner_single_and_double(seed):
    msg, secret, x, keys = fixture(seed)
    assert Q.bit_length() > 64 and norm(add(phase(x, secret, Q), times(-1, msg))) == 1
    ops = double_program()
    counts = Counter(o.name for o in ops)
    assert (counts['up'], counts['inner'], counts['down'], counts['pack']) == (8, 6, 5, 1)
    # Absolute l_infty budgets in units of 1/P coefficient. A key's error
    # polynomial has norm <= 1. A rounded c1 costs ||s||_1/2, NOT just 1/2.
    key_noise = N*sum(prod(d)//2 for d in DIGITS)
    c1_round = (P//2)*sum(map(abs, secret))
    pair_round = P//2 + c1_round
    switch = key_noise + pair_round
    ideal_terms = [mul(sigma(msg, galois(i % B)), pt) for i, pt in enumerate(PTS)]
    # Direct diagonal formula, with neither Horner nor a rotated product.
    ideal = add(*(mul(sigma(msg, galois(i)), sigma(pt, galois(i-i % B))) for i, pt in enumerate(PTS)))
    phases, bounds = [], []
    for mode, (out, terms) in zip(('chain', 'single', 'double'),
                                  (ordinary(x, keys, False), ordinary(x, keys, True), double(ops, x, keys)), strict=True):
        lazy = mode == 'double'
        bound = 0
        for i, (term, want) in enumerate(zip(terms, ideal_terms, strict=True)):
            b = i % B
            rotations = b if mode == 'chain' else int(b != 0)
            local = (P + rotations*(key_noise if lazy else switch))*sum(map(abs, PTS[i]))
            got = phase(term, secret, QP if lazy else Q)
            assert P*norm(want) + local < QP//2
            assert norm(add(times(1 if lazy else P, got), times(-P, want))) <= local
            bound += local
        # Each nonzero giant rounds only its c1 in Double. Final pair once.
        bound += (S//B-1)*(key_noise+c1_round if lazy else switch) + (pair_round if lazy else 0)
        got = phase(out, secret, Q)
        assert P*norm(ideal) + bound < QP//2
        assert 0 < P*norm(add(got, times(-1, ideal))) <= bound
        phases.append(got)
        bounds.append(bound)
    assert len(set(phases)) == 3  # changed rounding/key paths, not bitwise CSE
    for i in range(3):
        assert P*norm(add(phases[i], times(-1, phases[i-1]))) <= bounds[i]+bounds[i-1]


def test_same_algorithm_all_residues_against_limb_ntt():
    """Second path: pure-Python tests/oracle primitives, no bigint evaluator ops.

    Deliberately recompute digits per switch here. CSE must not change any
    residue, while moving a projection is *not* presumed exact.
    """
    from functools import reduce
    from tests.oracle import ckks, rns_math as r
    from tests.oracle.crypto_context import CryptoContext

    _, _, x, keys = fixture(17)
    ctx = CryptoContext(N, Q_ROWS, P_ROWS, (Q_ROWS[:2], Q_ROWS), DIGITS)

    def poly(a, basis=Q_ROWS):
        return r.ntt(r.Poly.from_coeffs(a, basis, ctx))

    def evk(step):
        g = pow(5, step, 2*N)
        data = tuple(tuple(poly(a, ctx.extended_basis) for a in pair) for pair in keys[Key(g)])
        return ckks.EvaluationKey(ctx, 0, 'rot', g, data)

    start = ckks.Ciphertext(tuple(map(poly, x)), SCALE, 0)
    for single in (False, True):
        babies = [start]
        for b in range(1, B):
            step = b if single else 1
            babies.append(ckks.rotate(start if single else babies[-1], step, evk(step)))
        terms = [ckks.mul_plain(babies[i % B], poly(pt), PT_SCALE) for i, pt in enumerate(PTS)]
        buckets = [reduce(ckks.add, terms[i:i+B]) for i in range(0, S, B)]
        acc = buckets.pop()
        for bucket in reversed(buckets):
            acc = ckks.add(bucket, ckks.rotate(acc, B, evk(B)))
        expected, _ = ordinary(x, keys, single)
        assert acc.scale == SCALE*PT_SCALE and acc.components == tuple(map(poly, expected))

    def project(v):
        return r.mod_down(r.intt(v), Q_ROWS, ctx)

    def lazy_rotate(c0, c1_coeff, step):
        key = evk(step)
        digits = {j: r.ntt(r.mod_up(c1_coeff, Q_ROWS, j, ctx)) for j in ctx.active_digits(Q_ROWS)}
        u, v = r.key_switch_inner(digits, key, tuple(digits))
        return tuple(r.automorphism(a, key.galois_elt, 'ntt') for a in (r.poly_add(c0, u), v))

    def lift(v):
        scaled = tuple(tuple(z*P % q for z in row) for q, row in zip(Q_ROWS, v.limbs, strict=True))
        return r.Poly(ctx.extended_basis, scaled+(ZERO,)*len(P_ROWS), 'ntt', ctx)

    zero = tuple(map(lift, start.components))
    lazy = [zero]+[lazy_rotate(zero[0], r.intt(start.components[1]), b) for b in range(1, B)]
    totals = []
    for g in range(0, S, B):
        pts = [poly(pt, ctx.extended_basis) for pt in PTS[g:g+B]]
        u, v = (reduce(r.poly_add, (r.poly_mul(lazy[b][k], pt) for b, pt in enumerate(pts))) for k in (0, 1))
        totals.append(lazy_rotate(u, project(v), g) if g else (u, v))
    actual = tuple(r.ntt(project(reduce(r.poly_add, parts))) for parts in zip(*totals, strict=True))
    expected, _ = double(double_program(), x, keys)
    assert actual == tuple(map(poly, expected))


def test_noisy_digit_keys_and_rns_projection():
    # Check each EVK row with the inverse secret, independently of gadget()
    # and the inner product. One common signed noise polynomial across Q||P.
    _, secret, _, keys = fixture(17)
    for key, ciphertexts in keys.items():
        dst = sigma(secret, pow(key.g, -1, 2*N))
        for d, ct in zip(DIGITS, ciphertexts, strict=True):
            decrypted = phase(ct, dst, QP)
            noise = centered(decrypted, P_ROWS[0])
            assert norm(noise) == 1
            for q in Q_ROWS+P_ROWS:
                expected = add(noise, times(P if q in d else 0, secret))
                assert rows(decrypted, (q,)) == rows(expected, (q,))
            for a in ct:
                remainder = crt(rows(a, P_ROWS), P_ROWS)
                for q in Q_ROWS:
                    row = tuple((v-r)*pow(P, -1, q) % q for v, r in zip(a, remainder, strict=True))
                    assert rows(down(a), (q,)) == (row,)


def test_signed_steps_and_bucket_order_are_not_bindings():
    ops = double_program()
    original = list(ops)
    for i, op in enumerate(ops):
        if op.name == 'inner':
            step, key = op.attr
            ops[i] = replace(op, attr=(step-S, key))
    for projection in ops[-1].args:
        total, = ops[projection].args
        ops[total] = replace(ops[total], args=ops[total].args[::-1])
    verify(ops, seal(ops))
    _, _, x, keys = fixture(5)
    assert double(ops, x, keys) == double(original, x, keys)


def test_galois_orientation_by_exact_slot_evaluation():
    # Check the coefficient permutation against primitive roots rather than
    # another implementation of the same index permutation.
    q = Q_ROWS[0]
    root = pow(3, (q-1)//(2*N), q)
    assert pow(root, N, q) == q-1

    def slots(a):
        return tuple(sum(v*pow(root, j*pow(5, k, 2*N), q) for j, v in enumerate(a)) % q for k in range(S))

    a = PTS[0]
    assert min(a) < 0 < max(a)
    want = slots(a)
    for step in (0, 1, 2, 3, 4, 8, -4, S+1):
        k = step % S
        assert slots(sigma(a, galois(step))) == want[k:]+want[:k]


def test_digit_joint_raise_and_embed_are_distinct():
    a = (Q-1, prod(DIGITS[0])-1, Q//2+1, -7) + ZERO[4:]
    d, joint, scaled = mod_up(a, DIGITS[0]), mod_raise(a), embed(a)
    assert d[:2] == (-1, -1) and joint[:3] == (-1, a[1], -(Q//2))
    assert rows(scaled, P_ROWS) == (ZERO, ZERO) and rows(scaled, Q_ROWS) == rows(times(P, a), Q_ROWS)
    assert down(scaled) == joint and len({rows(v, Q_ROWS+P_ROWS) for v in (d, joint, scaled)}) == 3
    assert centered(add(*(times(gadget(d), mod_up(a, d)) for d in DIGITS)), Q) == joint
    for v in (-P-1, -P//2, -1, P//2, P//2+1, P):
        assert down((v,)*N) == ((v+P//2)//P,)*N


def test_giant_rebinding_survives_all_local_checks_but_not_reference():
    original = double_program()
    verify(original, seal(original))
    swap = {B: 2*B, 2*B: B}
    autos = {galois(i): galois(j) for i, j in swap.items()}
    changed = []
    for op in original:
        if op.name == 'inner' and op.attr[0] in swap:
            step = swap[op.attr[0]]
            op = replace(op, attr=(step, Key(galois(step))))
        elif op.name == 'auto' and op.attr in autos:
            op = replace(op, attr=autos[op.attr])
        changed.append(op)
    assert Counter((o.name, o.attr) for o in changed) == Counter((o.name, o.attr) for o in original)
    hashes = seal(changed)
    assert hashes[-1] != seal(original)[-1]
    assert recover(changed).total() == S  # including matching key, digits and both automorphisms
    with pytest.raises(ValueError, match='reference terms'):
        verify(changed, hashes)


@pytest.mark.parametrize('fault', [
    'source', 'same_port_new_ssa', 'other_component', 'other_bucket_c0', 'wrong_pt_shift', 'pt_one_component',
    'duplicate_term', 'pt_extra_P', 'pt_bad_Q_row', 'pt_bad_P_row', 'pt_noninteger', 'pt_unbounded', 'pt_scale',
    'zero_c0', 'zero_c1',
    'baby_missing_P', 'baby_extra_P', 'mixed_digit', 'digit_order', 'evk_direction',
    'evk_gadget', 'evk_basis', 'auto_polarity', 'project_both', 'fake_q_ct', 'missing_down',
    'wrong_P_order', 'escape', 'output_scale', 'output_domain', 'dead',
])
def test_reject_resealed_mutations(fault):
    ops = double_program()

    def ids(name):
        return [i for i, o in enumerate(ops) if o.name == name]

    def change(i, **kwargs):
        ops[i] = replace(ops[i], **kwargs)

    def rewire(i, k, src):
        args = list(ops[i].args)
        args[k] = src
        change(i, args=tuple(args))

    def insert_residual(i, first, second):
        ops[i:i] = [first, second]
        for j in range(i+2, len(ops)):
            change(j, args=tuple(a+2 if a >= i else a for a in ops[j].args))
        rewire(i+2, 0, i+1)

    emb0, emb1 = ids('embed')
    pt = ids('pt')[0]
    ups, downs = ids('up'), ids('down')
    first = ids('inner')[0]
    step, key = ops[first].attr
    if fault == 'source':
        change(0, attr=('other.exit:0', *PORT[1:]))
    elif fault == 'same_port_new_ssa':
        # A second input with even the same claimed identity supplies c1.
        # Both origins are live and the original c0 is still used everywhere.
        ops.insert(1, ops[0])
        for i in range(2, len(ops)):
            change(i, args=tuple(a+1 if a else 0 for a in ops[i].args))
        rewire(3, 0, 1)
    elif fault == 'other_component':
        # Both are Q polynomials of the very same input. Rebind every baby digit.
        for i in ups[:2]:
            rewire(i, 0, ops[emb0].args[0])
    elif fault == 'other_bucket_c0':
        rewire(ids('add')[-1], 0, ops[ids('add')[-2]].args[0])
    elif fault == 'wrong_pt_shift':
        other = ids('pt')[B]
        ops[pt], ops[other] = ops[other], ops[pt]  # intact PTs, wrong net shift modulo S
    elif fault == 'pt_one_component':
        rewire(ids('mul')[3], 1, pt)
    elif fault == 'duplicate_term':
        for i in ids('sum')[:2]:
            rewire(i, 1, ops[i].args[0])
    elif fault.startswith('pt_'):
        a = PTS[0]
        if fault == 'pt_extra_P':
            a = times(P, a)
        if fault == 'pt_unbounded':
            a = (PT_BOUND+1, *a[1:])
        data = rows(a, Q_ROWS+P_ROWS)
        if fault == 'pt_bad_Q_row':
            data = (ZERO, *data[1:])
        if fault == 'pt_bad_P_row':
            data = (*data[:-1], ZERO)
        if fault == 'pt_noninteger':
            data = (*data[:-1], tuple(map(float, data[-1])))  # numeric equality is insufficient
        change(pt, attr=Plain(0, data, PT_SCALE + int(fault == 'pt_scale')))
    elif fault in ('zero_c0', 'zero_c1'):
        # Substitute a genuine Q -> QP operation, but with the wrong semantics.
        change(emb0 if fault == 'zero_c0' else emb1, name='up', attr=DIGITS[0])
    elif fault == 'baby_missing_P':
        rewire(ids('add')[0], 0, ops[emb0].args[0])
    elif fault == 'baby_extra_P':
        # A second multiplication by P on the residual, with legal QP shapes.
        i = ids('add')[0]
        factor = Plain(0, rows((P, *ZERO[1:]), Q_ROWS+P_ROWS), scale=1)
        insert_residual(i, Op('pt', attr=factor), Op('mul', (emb0, i)))
    elif fault == 'mixed_digit':
        rewire(ups[-1], 0, ops[ups[0]].args[0])
    elif fault == 'digit_order':
        change(first, args=ops[first].args[::-1])
    elif fault.startswith('evk_'):
        bad = {'evk_direction': replace(key, direction='inv_sigma_s->s'),
               'evk_gadget': replace(key, convention='power-of-two'),
               'evk_basis': replace(key, basis=Q_ROWS+P_ROWS[::-1])}[fault]
        change(first, attr=(step, bad))
    elif fault == 'auto_polarity':
        change(ids('auto')[0], attr=galois(-1))
    elif fault == 'project_both':
        # Insert a real, unwanted ModDown + EmbedP round-trip on the QP c0.
        i = ids('add')[B-1]
        u = ops[i].args[0]
        insert_residual(i, Op('down', (u,), P_ROWS), Op('embed', (i,)))
    elif fault == 'fake_q_ct':
        # Pack a mixed QP/Q pair as if it were a complete Q CT.
        change(-1, args=(ids('sum')[2], downs[0]))
    elif fault == 'missing_down':
        for i in ups[2:4]:
            rewire(i, 0, ops[downs[0]].args[0])
    elif fault == 'wrong_P_order':
        change(downs[0], attr=P_ROWS[::-1])
    elif fault == 'escape':
        rewire(-1, 1, ops[downs[-1]].args[0])
    elif fault == 'output_scale':
        change(-1, attr=(*EXIT[:-1], SCALE))
    elif fault == 'output_domain':
        change(-1, attr=(*EXIT[:2], 'ntt', EXIT[-1]))
    elif fault == 'dead':
        ops.insert(-1, Op('embed', (1,)))
    else:
        pytest.fail(fault)
    hashes = seal(ops)
    if fault == 'wrong_pt_shift':
        assert recover(ops).total() == S  # no local shape/digest failure
    with pytest.raises(ValueError, match={
        'wrong_pt_shift': 'reference terms', 'same_port_new_ssa': 'different input source',
        'other_bucket_c0': 'different PT on two components',
    }.get(fault)):
        verify(ops, hashes)


@pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
def test_signed512_private_functions_all_residues(tmp_path):
    from region_signed_oracle import check_signed
    from test_region_c2s_lowering import build_signed

    check_signed(build_signed(tmp_path))
