"""B4.7.1 arithmetic witness, not a compiler. Qk denotes a physical prefix.

The builder uses float products/divisions. Replay independently rounds exact
rationals per operation. No reassociation, scale views or guessed ladder.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import math
import struct

# Data from benchmarks/ckks_bootstrap/wide.py (Q43, P22[:11]); no L2 imports.
Q = (
    4255252481, 4255645697, 4258922497, 4260364289, 4261675009, 4264427521, 4265476097, 4266393601,
    4215144449, 4216455169, 4216717313, 4217241601, 4221566977, 4222222337, 4224188417, 4224581633,
    4230086657, 4231004161, 4233756673, 4237557761, 4238737409, 270794753, 272760833, 4235591681,
    2135162881, 4272291841, 4272685057, 1040056321, 2135818241, 4273340417, 2142502913, 4274126849,
    4276092929, 2144468993, 2146041857, 2146959361, 4277403649, 4279369729, 2147352577, 4280025089,
    4280156161, 4281204737, 1038745601,
)
P = (4293918721, 4291952641, 4289462273, 4288806913, 4286709761, 4286054401,
     4284874753, 4284088321, 4283301889, 4271505409, 4271374337)
PREFIX = tuple(i for i in range(2, 44) if i not in (3, 40))
BASIS = tuple(Q[:i] for i in PREFIX)
N, SLOTS = 65536, 32768
D, B = 2.**40, 2.**38
MIN_PT, REL_TOL = 2.**25, 8 * 2.**-52


def bits(x):
    return struct.pack('>d', x).hex()


def lower(q):
    if q not in PREFIX[1:]:
        raise ValueError(f'no rescale from Q{q}')
    return PREFIX[PREFIX.index(q)-1]


def divisor(q):
    # int/int: round the exact ratio once, including Q4 -> Q2 and Q41 -> Q39.
    return math.prod(Q[lower(q):q]) / 1


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def blocks():
    for stage, width in enumerate((16, 32, 64), 1):
        for i in range(3):
            down = i == 0 and stage > 1
            yield f's{stage}b{i}', width // 2 if down else width, width, 512 // width


@lru_cache(maxsize=2)
def refresh_path(entry=D):
    """Scale classes inside the fixed K17/D30 private template, incl. SSE.

    Equal-scale diagonal terms share one row. At each of the five tree
    depths low PT=1 and high CT products have the same two operand scales;
    this also gives the scale of the shared 2T powers. Not an RNS verifier.
    """
    check(2.**39 <= entry <= 2.**41, 'refresh entry scale')
    path = []
    s = entry
    q = 6

    def product(factor, kind='mul_plain'):
        nonlocal s
        check(math.isfinite(factor) and factor >= MIN_PT, 'private b_min')
        before = s
        s *= factor
        check(math.isfinite(s) and s == float(Fraction(before)*Fraction(factor)), 'private product')
        path.append((kind, q, s, None if kind == 'square' else factor))

    def rescale():
        nonlocal s, q
        before, source = s, q
        s /= divisor(q)
        q = lower(q)
        d = float(math.prod(set(Q[:source])-set(Q[:q])))
        check(s == float(Fraction(before)/Fraction(d)), 'private RN64 division')
        check(2.**40 <= s <= 2.**128, 'private drift')
        path.append(('rs', q, s, None))

    def layer(target):
        product(divisor(q) * target / s)
        rescale()

    for target in (2.**49, 2.**60, math.prod(Q[:2]) / 32):
        layer(target)
    check(q == 2, 'low basis')
    q = 43
    path.append(('lift', q, s, None))
    drops = (3, 2, 1, 2, 1, 2, 1, 2)
    angle = 2.**45
    k = 25
    for count in reversed(drops):
        for _ in range(count):
            k += 1
            angle *= divisor(k)
        angle = math.sqrt(angle)
    for target in (2.**67, 2.**80, angle):
        layer(target)
    check(q == k == 39, 'angle basis')
    for index, count in enumerate(drops):
        product(s, 'tree' if index < 5 else 'square')
        for _ in range(count):
            rescale()
    layer(D)  # actual encoded -i, not an assignment of the requested target
    check((q, s) == (24, D), 'refresh did not close')
    return tuple(path)


def twice():
    first = refresh_path()[-1][2]
    d = divisor(24)
    pt = math.nextafter(d, 0.)
    second_in = first * pt / d  # mod_drop(Q23 -> Q6) preserves these bits
    check(pt >= MIN_PT and second_in == math.nextafter(D, 0.), 'half-gain edge')
    return tuple(map(bits, (first, second_in, refresh_path(second_in)[-1][2])))


@dataclass(frozen=True, slots=True)
class Edge:
    name: str
    op: str
    inputs: tuple[str, ...]
    q: int
    scale: float
    pt: float | None = None


class Plan:
    def __init__(self):
        self.edges = [Edge('image', 'input', (), 25, D)]

    def emit(self, name, op, a, b=None, *, pt=None, dst=None):
        q, s = a.q, a.scale
        if op == 'mul_plain':
            s *= pt
        elif op in ('mul', 'square'):
            s *= a.scale if b is None else b.scale
        elif op == 'rs':
            s /= divisor(q)
            q = lower(q)
        elif op == 'drop':
            q = dst
        elif op == 'boot_real':
            _, q, s, _ = refresh_path(s)[-1]
        e = Edge(name, op, (a.name,) if b is None else (a.name, b.name), q, s, pt)
        self.edges.append(e)
        return e

    def linear(self, name, a, shifts, *, pt=None):
        """One masked product per nonempty physical diagonal; one final RS."""
        scale = divisor(a.q) if pt is None else pt
        total = None
        for shift in sorted(set(k % SLOTS for k in shifts)):
            tag = f'{name}.{shift}'
            x = self.emit(tag+'.rot', 'rotate', a) if shift else a
            term = self.emit(tag+'.pt', 'mul_plain', x, pt=scale)
            total = term if total is None else self.emit(tag+'.sum', 'add', total, term)
        return self.emit(name, 'rs', total)

    def conv(self, name, a, cin, cout, h, *, down=False, skip=False):
        # For stride two the first map ALSO packs columns. The union of
        # valid x+dx is [0, h/2]: dx=-1 at x=0 is padding, not a rotation.
        w = h // 2
        if skip:
            shifts = range(w)
        else:
            cols = range(w+1) if down else (-1, 0, 1)
            shifts = (d*h*h + y*h + x for d in range(1-cout, cin)
                      for y in (-1, 0, 1) for x in cols)
        z = self.linear(name+'.tap', a, shifts)
        if down:
            z = self.linear(name+'.gather', z, (3*w*i for i in range(cout*w)))
        if not skip:
            z = self.emit(name+'.bias', 'add_plain', z, pt=D)
        return self.emit(name, 'drop', z, dst=6) if z.q == 7 else z

    def activate(self, name, a):
        def scale(label, x, p):
            return self.linear(name+'.'+label, x, [0], pt=p)

        def product(label, x, y=None, target=B):
            tag = name+'.'+label
            raw = self.emit(tag+'.raw', 'square' if y is None else 'mul', x, y)
            ct = self.emit(tag+'.relin', 'relin', raw)
            # A real encoded scalar 1. Two sequential RN64 divisions, NOT
            # one division by the product. Only the first RS is transient.
            p = (Q[x.q-1] * Q[x.q-2]) / (B*B / target)
            lift = self.emit(tag+'.unit', 'mul_plain', ct, pt=p)
            mid = self.emit(tag+'.mid', 'rs', lift)
            return self.emit(tag, 'rs', mid)

        x = self.emit(name+'.x', 'drop', scale('narrow', a, divisor(24)/4), dst=14)
        u = product('u', x)
        v = product('v', u)
        c6 = scale('c6', u, divisor(12))
        high = self.emit(name+'.c4', 'add_plain', c6, pt=B)
        high = self.emit(name+'.factor', 'drop', high, dst=10)
        giant = product('giant', high, v, D)
        c1 = self.emit(name+'.linear', 'drop', scale('c1', x, 4*divisor(14)), dst=8)
        c2 = self.emit(name+'.quadratic', 'drop', scale('c2', u, 4*divisor(12)), dst=8)
        lo = self.emit(name+'.lo', 'add', c1, c2)
        z = self.emit(name+'.sum', 'add', lo, giant)
        return self.emit(name, 'add_plain', z, pt=D)  # active c0 only


def network():
    p = Plan()
    a = p.conv('stem', p.edges[0], 3, 16, 32)
    a = p.activate('stem.act', a)
    for name, cin, cout, h in blocks():
        down = cin != cout
        y = p.conv(name+'.conv1', a, cin, cout, h*(2 if down else 1), down=down)
        y = p.emit(name+'.boot1', 'boot_real', y)
        y = p.activate(name+'.act1', y)
        y = p.conv(name+'.conv2', y, cout, cout, h)
        skip = (p.conv(name+'.skip', a, cin, cout, 2*h, down=True, skip=True) if down else
                p.emit(name+'.skip', 'drop', a, dst=6))
        y = p.emit(name+'.residual', 'add', y, skip)
        y = p.emit(name+'.boot2', 'boot_real', y)
        a = p.activate(name+'.act2', y)
    for step in (1, 2, 4, 8, 16, 32):
        r = p.emit(f'pool.rot{step}', 'rotate', a)
        a = p.emit(f'pool.box{step}', 'add', a, r)
    a = p.linear('pool', a, (63*c for c in range(64)))
    a = p.linear('fc', a, range(-9, 64))
    a = p.emit('fc.bias', 'add_plain', a, pt=D)
    p.emit('logits', 'drop', a, dst=2)
    return p.edges


def verify(edges, *, current_gate=False):
    """Replay every application edge. Enforce the proposed private pair rule.

    Takes a replaceable trace for negative tests. Like a type checker, this
    checks scales and boundaries, not the values of weights or rotation keys.
    """
    uses = Counter(v for e in edges for v in e.inputs)
    seen = {}
    ports = {'stem.act': (8, D), 'pool': (7, D), 'fc.bias': (6, D), 'logits': (2, D)}
    for name, *_ in blocks():
        ports[name+'.residual'] = (6, D)
        for j in (1, 2):
            ports[f'{name}.boot{j}'] = (24, D)
            ports[f'{name}.act{j}'] = (8, D)
    counts = Counter()
    max_add_rel = Fraction(0)
    moduli = {len(q): math.prod(q) for q in BASIS}
    minimum = math.inf
    for i, e in enumerate(edges):
        op, q, s = e.op, e.q, e.scale
        check(e.name not in seen and all(x in seen for x in e.inputs), f'{e.name}: invalid SSA')
        check(q in PREFIX and math.isfinite(s) and s > 0, f'{e.name}: invalid port')
        # Application only. Conservative ideal envelope incl. 64-term box;
        # no claim that an unknown decoded HE error fits this slack.
        check(2*64*s < moduli[q], f'{e.name}: ideal centered capacity')
        if op in ('add_plain', 'mul_plain'):
            check(e.pt is not None and math.isfinite(e.pt) and e.pt >= MIN_PT, f'{e.name}: b_min')
            if op == 'mul_plain':
                minimum = min(minimum, e.pt)
        else:
            check(e.pt is None, f'{e.name}: unexpected PT')
        counts[op] += 1
        seen[e.name] = e
        if i == 0:
            check(e == Edge('image', 'input', (), 25, D), 'input')
            continue
        check(len(e.inputs) == (2 if op in ('mul', 'add') else 1), f'{e.name}: arity')
        a = seen[e.inputs[0]]
        if op in ('mul', 'square'):
            check(uses[e.name] == 1 and i+1 < len(edges) and edges[i+1].op == 'relin'
                  and edges[i+1].inputs == (e.name,), f'{e.name}: CT3 management')
        expected_q, expected = a.q, a.scale
        if len(e.inputs) == 2:
            b = seen[e.inputs[1]]
            check(a.q == b.q, f'{e.name}: level mismatch')
        if op == 'add':
            diff = abs(Fraction(a.scale) - Fraction(b.scale))
            relative = diff / Fraction(max(a.scale, b.scale))
            check(relative <= Fraction(REL_TOL), f'{e.name}: rel_tol')
            max_add_rel = max(max_add_rel, relative)
            check(a.scale == b.scale, f'{e.name}: would require scale view')
        elif op == 'add_plain':
            check(a.scale == e.pt, f'{e.name}: add_plain bits')
        elif op in ('square', 'mul', 'mul_plain'):
            factor = a.scale if op == 'square' else b.scale if op == 'mul' else e.pt
            expected = float(Fraction(a.scale)*Fraction(factor))
        elif op == 'drop':
            check(q < a.q, f'{e.name}: not a strict subset')
            expected_q = q
        elif op == 'rs':
            level = PREFIX.index(a.q)
            check(level > 0, 'bottom rescale')
            expected_q = len(BASIS[level-1])
            d = float(math.prod(set(BASIS[level])-set(BASIS[level-1])))
            expected = float(Fraction(a.scale)/Fraction(d))
            if not B <= s <= 2.**42:
                # No returned/branched/transformed/third step may observe a
                # partial quotient. The product must be an actual CT2 lift.
                partial = (not current_gate and a.q in (14, 12, 10) and a.op == 'mul_plain'
                           and seen[a.inputs[0]].op == 'relin'
                           and uses[a.inputs[0]] == uses[a.name] == uses[e.name] == 1
                           and i+1 < len(edges) and edges[i+1].op == 'rs'
                           and edges[i+1].inputs == (e.name,) and B <= edges[i+1].scale <= 2.**42)
                check(partial, f'{e.name}: post-rescale drift')
                counts['partial'] += 1
        elif op == 'boot_real':
            check((a.q, a.scale) == (6, D), f'{e.name}: boot input')
            expected_q, expected = 24, D
        elif op == 'relin':
            check(a.op in ('mul', 'square'), f'{e.name}: expected CT3')
        else:
            check(op == 'rotate', f'{e.name}: unsupported op {op}')
        check((q, s) == (expected_q, expected), f'{e.name}: RN64 or level mismatch')
        if e.name.endswith('.residual'):
            check((q, s) == (6, D) and op == 'add', f'{e.name}: residual')
            counts['residual'] += 1
        if e.name.endswith(('.act', '.act1', '.act2')):
            check((q, s) == (8, D), f'{e.name}: activation')
            counts['activation'] += 1
    for name, port in ports.items():
        check(name in seen and (seen[name].q, seen[name].scale) == port, f'{name}: port')
    check((counts['boot_real'], counts['residual'], counts['activation'], counts['partial']) == (18, 9, 19, 57),
          'incomplete network')
    check((edges[-1].name, edges[-1].q, edges[-1].scale) == ('logits', 2, D), 'logit port')
    return dict(edges=len(edges), operations=dict(counts), min_pt=minimum, max_add_rel=float(max_add_rel),
                output_bits=bits(edges[-1].scale), twice_bits=twice())
