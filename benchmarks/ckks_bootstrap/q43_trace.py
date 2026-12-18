r"""Offline CUPTI phases for the B4.6.5 Q43/P11 or P12 H32 real projection.

Use a separate resident, async, single-CUDA capture with HEFRA_TRACE_GPU=1,
HEFRA_TRACE_INVOKE=2, HEFRA_TRACE_EVENTS=1048576 and a fresh HEFRA_TRACE_FILE.
From the checkout, without a GPU, native bindings or parameter payloads:

    python -m benchmarks.ckks_bootstrap.q43_trace run.pftrace model.hefra \
        [--launches] > phases.json

Pair the trace with the exact image externally: it carries no bundle digest.
This checks lowering shape and launch coverage, not plaintext values, accuracy
or security. HDS1 order versions buffers, not phases. A producer owns its last
NTT and CT pack, a consumer its unpack and INTT. EvalMod includes x+conj(x),
the single Chebyshev/DA3 branch and y-conj(y); final is the shared -i PT
product and Q25 -> Q24 rescale, *not* a two-branch merge. kernel_ns is the
union of device intervals, kernel_sum_ns counts each launch. Phase unions
need not add. The profiled Invoke includes host waits and I/O; it is not an
unprofiled latency measurement. Incomplete or unsupported runs are errors.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct

from . import q34_trace as qt
from . import sse_trace as st
from .q34_trace import AUTO, INNER
from .sse_trace import N, _require


CONTEXTS = {11: 'e8c024480cd6101fbfe62ce7a4d4d255a9fd74f81b902fda1b4672fba6a21db7',
            12: 'faa2db962c57e36912500df5bcef68767aefc8c33678d6a5ee14cd1a03c4b9ca'}
PHASES = ('s2c', 'enter', 'mod_raise', 'exit', 'c2s', 'evalmod', 'final')
GALOIS, RELIN = 's-to-inv_sigma_s', 's2-to-s'
LADDER = (39, 36, 34, 33, 31, 30, 28, 27, 25)


def _aux(plan):
    keys = {k: e for k, e in plan.slots.items() if e['scope'] == 'evk'}
    contexts = {e['context_id'] for e in keys.values()}
    _require(len(keys) == len({e['content_id'] for e in keys.values()}) == 12 and
             len(contexts) == 1 and contexts <= set(CONTEXTS.values()) and
             Counter(e['evk_direction'] for e in keys.values()) == {GALOIS: 9, RELIN: 1, 'cross': 2},
             'expected twelve unique Q43/P11 or P12 EVKs')
    p, = (p for p, context in CONTEXTS.items() if context in contexts)
    cross = {qt._cross_id('ks0', 'boot_sparse_h32'): ([0, 1, 43, 44], [0]),
             qt._cross_id('boot_sparse_h32', 'ks0'): (list(range(43+p)), list(range(4)))}
    for e in keys.values():
        primes, digits = e['ordered_prime_ids'], e['digit_ids']
        _require(e['residue_format'] == f'canonical_u{8*plan.width}_le' and
                 int(e['byte_length']) == 2*N*plan.width*len(primes)*len(digits), 'wrong EVK format or size')
        if e['evk_direction'] == 'cross':
            _require(cross.pop(e['keyset_id'], None) == (primes, digits), 'wrong H32 wire direction or basis')
        else:
            # Compact storage covers a key's maximum Q, not necessarily the
            # active Q of this use. Its P rows keep their original IDs.
            q = len(primes)-p
            _require(e['keyset_id'] == 'ks0' and 39 <= q <= 43 and q != 40 and
                     primes == [*range(q), *range(43, 43+p)] and digits == list(range(4)),
                     'wrong dense EVK basis or digits')
    _require(keys.keys() == {s.ports[1][0] for s in plan.sites.values() if s.op == INNER},
             'expected all twelve resident EVKs in use')
    return p


def _plan(bundle):
    plan = qt._resident_plan(bundle, 24)
    _aux(plan)
    return plan


def _final(output, select, take, _inverse_input, component):
    ends, pts = [], set()
    for v in take(output, 'ct_pack', 24):
        cols, = take(v, 'ntt_rows', 24)
        scaled, = take(cols, 'ntt_cols', 24)
        coeff, _ = take(scaled, 'rescale_last', 24)
        rows, = take(coeff, 'intt_cols', 25)
        product, = take(rows, 'intt_rows', 25)
        y, pt = take(component(product), 'poly_mul', 25)
        take(pt, 'pt_unpack', 25)
        pts.add(pt)
        ends.append(component(y))
    _require(len(pts) == 1 and len(set(ends)) == 2 and set(ends) == set(select('poly_sub', 25)),
             'expected one Q25 periodic result and one shared final PT')
    return ends


def _check_branch(plan, edges, labels, split, ends, component, p):
    sites = plan.sites
    counts, relins, rescales = Counter(), Counter(), Counter()
    for i, s in sites.items():
        phase = labels[i]
        if s.op == INNER and s.constants[1] == 0:
            direction = plan.slots[s.ports[1][0]]['evk_direction']
            if phase == 'evalmod' and direction == RELIN:
                relins[s.gy-p] += 1
            else:
                counts[phase, direction, s.gy] += 1
        if s.op.startswith('rescale_') and phase not in ('s2c', 'c2s'):
            rescales[phase, s.op, s.gy] += 1
    expected = {('enter', 'cross', 4): 1, ('exit', 'cross', 43+p): 1,
                ('evalmod', GALOIS, 39+p): 1, ('evalmod', GALOIS, 25+p): 1}
    for phase, widths in (('s2c', (6, 5, 4)), ('c2s', (41, 42, 43))):
        for q, n in zip(widths, (14, 14, 10), strict=True):
            expected[phase, GALOIS, q+p] = n
    _require(counts == expected, 'unexpected key-switch directions, phases or widths')

    # Four shared powers, the nonzero high products and three DA squares.
    # The D22 padded subtree still rescales its low side at Q33 even though
    # its high product is gone. Each drop is a sequence of single-prime steps.
    degree = {18: 22, 22: 30}.get(relins.total())
    _require(degree is not None, 'expected D22 or D30 relinearization count')
    leaves = degree//2+1
    products = (1, leaves//2+1, leaves//4+1, leaves//8+1, 1, 1, 1, 1)
    _require(relins == dict(zip(LADDER[:-1], products, strict=True)), 'unexpected EvalMod relinearization ladder')
    expected = {('final', 'rescale_last', 24): 2}
    reductions = (leaves+1, leaves//2+1, leaves//4+1, 3, 1, 1, 1, 1)
    for start, stop, n in zip(LADDER[:-1], LADDER[1:], reductions, strict=True):
        for q in range(stop, start):
            expected['evalmod', 'rescale_last', q] = 2*n
    _require(rescales == expected, 'unexpected EvalMod or final drops')

    autos = Counter((labels[i], s.gy, s.constants) for i, s in sites.items() if s.op == AUTO and
                    labels[i] not in ('s2c', 'c2s'))
    _require(autos == {('evalmod', q, (2*N-1,)): 2 for q in (39, 25)}, 'expected two conjugations')
    _check_switches(plan, edges, labels, split, ends, component, p)
    return degree


def _check_switches(plan, edges, labels, split, ends, component, p):
    sites = plan.sites

    def parent(v, op, q):
        i, j = v
        _require(j == 0 and (sites[i].op, sites[i].gy) == (op, q), f'expected {op} Q{q} at {i}')
        return edges[i][0]

    # Follow each digit back to a single decomposition source. P12 still
    # projects the *eleven*-limb partition, including partial last digits.
    sources = {}
    for i, s in sorted(sites.items()):
        if s.op != INNER:
            continue
        ext, digit = s.gy, s.constants[1]
        q = 2 if ext == 4 else ext-p
        up = parent(parent(edges[i][0], 'ntt_rows', ext), 'ntt_cols', ext)
        g = parent(up, 'mod_up', ext)
        sources[i] = parent(g, 'garner', 1)
        _require(sites[up[0]].constants == (min(11, q-11*digit),) and
                 (not digit or sources[i] == sources[edges[i][1][0]]), f'wrong digit decomposition at {i}')

    # Trace both automorphisms of each rotation/conjugation to the same
    # terminal accumulator. A wire EVK must serve just one Galois element.
    slots, seen, conjugates = {}, set(), {}
    for i, s in sites.items():
        if s.op != AUTO:
            continue
        q, (g,) = s.gy, s.constants
        value = component(edges[i][0])
        k = int(sites[value[0]].op != 'poly_add')
        if k == 0:
            residual, value = edges[value[0]]
        down = parent(parent(value, 'ntt_rows', q), 'ntt_cols', q)
        coeff = parent(down, 'mod_down', q)
        acc, part = parent(parent(coeff, 'intt_cols', q+p), 'intt_rows', q+p)
        _require(part == k and (acc, k) not in seen and sites[acc].op == INNER and
                 sites[acc].constants[1] == (q-1)//11, f'wrong Galois accumulator at {i}')
        seen.add((acc, k))
        slot = sites[acc].ports[1][0]
        _require(plan.slots[slot]['evk_direction'] == GALOIS and slots.setdefault(slot, g) == g,
                 f'wrong Galois EVK at {i}')
        if g == 2*N-1:
            src = residual if k == 0 else parent(parent(sources[acc], 'intt_cols', q), 'intt_rows', q)
            conjugates[i, 0] = k, component(src)

    # A direct operand of x+conj(x) or y-conj(y) must also be the actual
    # switch's residual or c1 input, not merely have the right basis size.
    starts = [(i, 0) for i, s in sites.items() if labels[i] == 'evalmod' and s.op == 'poly_add' and
              s.gy == 39 and component(edges[i][1]) in conjugates]
    for q, pair in ((39, starts), (25, ends)):
        order, direct = [], set()
        for i, _ in pair:
            left, right = map(component, edges[i])
            _require(right in conjugates and conjugates[right][1] == left, 'wrong conjugation operand')
            order.append(conjugates[right][0])
            direct.add(left)
        if q == 39:
            _require(sorted(order) == [0, 1] and direct == set(split), 'expected Q39 x+conj(x)')
        else:
            _require(order == [0, 1] and len(direct) == 2, 'expected ordered Q25 y-conj(y)')
            for v in direct:
                parent(parent(parent(v, 'ntt_rows', 25), 'ntt_cols', 25), 'rescale_last', 25)


def _analyze(plan):
    p = _aux(plan)
    labels, edges, split, ends, component = qt._classify(plan, top=43, aux=p, finish=_final,
                                                         components=2, final_phase='final')
    degree = _check_branch(plan, edges, labels, split, ends, component, p)
    return labels, p, degree


def classify(plan):
    return _analyze(plan)[0]


def report(data, plan, *, launches=False):
    labels, p, degree = _analyze(plan)
    result = qt._account(data, plan, labels, launches, phase_names=PHASES, scheme=f's2c_first_q43p{p}_h32_real')
    result.update(context_id=CONTEXTS[p], evalmod_degree=degree)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('trace', type=Path)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--launches', action='store_true', help='include per-site role, stream and timing')
    args = parser.parse_args()
    try:
        result = report(st.read_trace(args.trace), _plan(args.bundle), launches=args.launches)
        result['bundle_sha256'] = sha256(args.bundle.read_bytes()).hexdigest()
    except (OSError, AssertionError, ValueError, KeyError, IndexError, TypeError, struct.error) as exc:
        parser.error(f'cannot attribute Q43 trace: {exc}')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
