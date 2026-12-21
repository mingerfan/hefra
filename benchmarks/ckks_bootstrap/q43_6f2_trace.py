r"""Attribute separate Invoke-2 CUPTI captures to the exact 6f-2 HVM1 images.

    python -m benchmarks.ckks_bootstrap.q43_6f2_trace --pack "$TMPDIR/sm70" --out-dir "$OUT70"

Repeat with sm80. Writes OUT/cupti.json, with optional --launches.
Omit --out-dir to preflight the HDS phase cuts before GPU deployment.
No device, parameter file or native extension is needed. As in q43_trace,
kernel_ns is the union of intervals, kernel_sum_ns counts launches in full.
A producer owns the last NTT and CT pack, a consumer the unpack and INTT.
Each C2S layer includes its external two-component rescale. No Stage 1
boundaries, transient IR tags, time windows or fixed dispatch offsets are used.
The capture sidecar pins the bundle and trace hashes; the trace itself has no
bundle hash. This is a shape/coverage check, not a cryptographic verifier.
"""
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from collections import Counter, defaultdict
import json
from pathlib import Path

from . import q34_trace as qt, q43_trace as q43, sse_trace as st
from .q43_6f2_verify import CASES, CTX, LAYERS, N, check_stats, digest
from .sse_trace import _require

PHASES = ('s2c', 'sse', 'c2s', 'evalmod', 'final')
SSE = ('enter', 'mod_raise', 'exit')
C2S = ('c2s.l0', 'c2s.l1', 'c2s.l2')


def _graph(plan):
    """q34_trace._ssa with Q -> QP EmbedP and explicit versioned accumulator reads."""
    row = N*plan.width
    live, pending, edges, users = {plan.source: None}, set(), {}, defaultdict(list)
    arity = dict(ct_unpack=1, ct_pack=2, pt_unpack=1, poly_mul=2, poly_madd=3, poly_add=2, poly_sub=2,
                 intt_rows=1, intt_cols=1, ntt_cols=1, ntt_rows=1, automorphism_ntt=1, key_switch_inner=2,
                 garner=1, mod_up=1, mod_down=2, rescale_basis=2, rescale_last=2, embed_p=1)

    def overlap(a, b):
        return a[0] == b[0] and a[1] < b[1]+b[2] and b[1] < a[1]+a[2]

    for i, s in sorted(plan.sites.items()):
        op, q = s.op, s.gy
        nout = 2 if op in (qt.INNER, 'ct_unpack') else 1
        reads, writes = s.ports[:-nout], s.ports[-nout:]
        _require(1 <= q <= 54 and len(reads) == arity.get(op), f'unknown {op} or bindings at {i}')
        if op in (qt.INNER, 'pt_unpack'):
            *reads, key = reads
            e = plan.slots[key[0]]
            _require(0 <= key[1] < key[1]+key[2] <= int(e['slot_bytes']), f'bad slot span at {i}')
            if op == qt.INNER:
                stride, digit, add = s.constants
                active = 2 if q == 4 else q-11
                _require(e['scope'] == 'evk' and e['context_id'] == CTX and q <= stride == len(e['ordered_prime_ids'])
                         and key[1:] == (0, 2*row*stride*len(e['digit_ids'])) and add == int(digit != 0)
                         and 0 <= digit <= (active-1)//11 and digit in e['digit_ids'], f'bad KS digit at {i}')
                if add:
                    reads.extend(writes)
            else:
                _require(e['scope'] in ('pt', 'raw') and key[2] == q*row, f'bad PT at {i}')
        _require(all(b in live for b in reads), f'unknown or clobbered input at {i}')
        ps = edges[i] = tuple(live[b] for b in reads)
        for v in ps:
            users[v].append(i)
        if op == qt.INNER:
            if add:
                prev = ps[1][0]
                prior = plan.sites[prev]
                _require(prev in pending and ps[1:] == ((prev, 0), (prev, 1)) and prior.gy == q and
                         prior.ports[1] == key and prior.constants[1] == digit-1, f'broken accumulator at {i}')
                pending.remove(prev)
            if digit < (active-1)//11:
                pending.add(i)
        if op in ('mod_up', 'mod_down', 'rescale_basis', 'rescale_last'):
            g = ps[-1][0]
            d, = s.constants
            _require(plan.sites[g].op == 'garner' and plan.sites[g].constants == (d,) and
                     (op != 'rescale_last' or d == 1) and (op != 'rescale_basis' or d == 2) and
                     (op == 'mod_up' or (edges[g] == ps[:1] and reads[0][2] == (q+d)*row)), f'bad CRT at {i}')
        elif op == 'embed_p':
            _require(q in (52, 53, 54) and s.constants == (11,) and reads[0][2] == (q-11)*row, f'bad EmbedP at {i}')
        elif op != 'garner':
            _require(all(b[2] == row*q*(2 if op == 'ct_unpack' else 1) for b in reads), f'bad input basis at {i}')
        rows = s.constants[0]+1 if op == 'garner' else q*(2 if op == 'ct_pack' else 1)
        for j, out in enumerate(writes):
            _require(out[0] in (0, 1) and out[2] == rows*row and
                     not any(overlap(out, b) for b in s.ports[:len(s.ports)-nout+j]), f'bad output at {i}')
            live = {b: v for b, v in live.items() if not overlap(out, b)}
            live[out] = i, j
    _require(not pending and plan.output in live and len(users[None]) == 1, 'unfinished KS or missing I/O')
    return edges, users, live[plan.output]


def _check_layers(plan, labels, case):
    sites = plan.sites
    layers = LAYERS[case]
    switches = Counter((labels[i], plan.slots[s.ports[1][0]]['evk_direction'], s.gy)
                       for i, s in sites.items() if s.op == qt.INNER and s.constants[1] == 0)
    want = {('enter', 'cross', 4): 1, ('exit', 'cross', 54): 1,
            ('evalmod', q43.GALOIS, 50): 1, ('evalmod', q43.GALOIS, 36): 1}
    for q, count in zip(q43.LADDER[:-1], (1, 9, 5, 3, 1, 1, 1, 1), strict=True):
        want['evalmod', q43.RELIN, q+11] = count
    expected_autos = Counter({('evalmod', q, 2*N-1): 2 for q in (39, 25)})
    for i, stride in enumerate((1024, 32, 1)):
        q = 43-i
        standard = [1]*7 + [8]*3 + [-8]*(4 if i else 0)
        direct = [*range(1, 8), 8, 16, 24] + ([-32, -24, -16, -8] if i else [])
        for phase, basis, double in (('s2c', 4+i, False), (C2S[i], q, i < layers)):
            want[phase, q43.GALOIS, basis+11] = len(standard)
            for step in direct if double else standard:
                expected_autos[phase, basis+(11 if double else 0), pow(5, stride*step, 2*N)] += 2
        group = [s for j, s in sites.items() if labels[j] == C2S[i]]
        counts = Counter(s.op for s in group)
        _require(counts['embed_p'] == (2 if i < layers else 0) and
                 counts['pt_unpack'] == (63 if i else 32) and
                 all(s.gy == q+(11 if i < layers else 0) for s in group if s.op in ('embed_p', 'pt_unpack')),
                 f'unexpected Q/QP operations in {C2S[i]}')
        if i < layers:
            _require((counts['mod_up'], counts['mod_down']) == ((32, 9) if i else (16, 5)), 'wrong Double counts')
    _require(switches == want, f'unexpected KS phase, direction or width: {switches}')
    autos = Counter((labels[i], s.gy, s.constants[0]) for i, s in sites.items() if s.op == qt.AUTO)
    _require(autos == expected_autos, 'unexpected serial/direct automorphisms or conjugation')
    _require(sum(s.op == 'embed_p' for s in sites.values()) == 2*layers, 'unexpected EmbedP outside Double')


def classify(plan, case):
    """Cut at real component reductions, both cross switches, and the downloaded branch."""
    sites = plan.sites
    edges, users, output = _graph(plan)
    labels = {}

    def select(op, q, constants=None):
        return [(i, 0) for i, s in sites.items() if (s.op, s.gy) == (op, q) and
                (constants is None or s.constants == constants)]

    def take(v, op, q):
        i, j = v
        _require(j == 0 and (sites[i].op, sites[i].gy) == (op, q), f'expected {op} Q{q} at {i}')
        return edges[i]

    def component(v):
        i, j = v
        return take(edges[i][0], 'ct_pack', sites[i].gy)[j] if sites[i].op == 'ct_unpack' else v

    def child(v, op, q):
        hit, = [i for i in users[v] if (sites[i].op, sites[i].gy) == (op, q)]
        return hit, 0

    def forward(v):
        q = sites[v[0]].gy
        if any(sites[i].op == 'ntt_cols' for i in users[v]):
            return child(child(v, 'ntt_cols', q), 'ntt_rows', q)
        return v

    def cross(q, ext, last):
        terminal, = [i for i, s in sites.items() if s.op == qt.INNER and s.gy == ext and
                     s.constants[1] == last and plan.slots[s.ports[1][0]]['evk_direction'] == 'cross']
        a, b = [child(child(child((terminal, j), 'intt_rows', ext), 'intt_cols', ext), 'mod_down', q)
                for j in range(2)]
        return child(forward(a), 'poly_add', q), b

    def claim(phase, roots, previous):
        # NTT/INTT cancellations can leave a direct coefficient consumer as
        # well as an NTT consumer. Both refer to the same component cut.
        roots = tuple(roots)
        _require(len(set(roots)) == len(roots) == (1 if phase == 'final' else 2), f'ambiguous {phase} cut')
        tail = tuple(map(forward, roots))
        cut = {v: {j} for parts in (roots, tail) for j, v in enumerate(parts)}
        packs = {i for v in tail for i in users[v] if sites[i].op == 'ct_pack' and set(edges[i]) == set(tail)}
        _require(len(packs) <= 1, f'ambiguous {phase} pack')
        if packs:
            cut[packs.pop(), 0] = {0, 1}
        todo, touched = list(cut), set()
        while todo:
            v = todo.pop()
            if v in previous:
                touched.update(previous[v])
                continue
            _require(v is not None, f'{phase} bypassed the input cut')
            i, _ = v
            if i in labels:
                _require(labels[i] == phase, f'{phase} crossed a private edge at {i}')
                continue
            labels[i] = phase
            todo.extend(edges[i])
        _require(touched == {0, 1}, f'{phase} missing a predecessor component')
        return cut

    cut = claim('s2c', select('rescale_basis', 2, (2,)), {None: {0, 1}})
    cut = claim('enter', cross(2, 4, 0), cut)
    cut = claim('mod_raise', select('mod_up', 43, (2,)), cut)
    cut = claim('exit', cross(43, 54, 3), cut)
    for layer, q in zip(C2S, (42, 41, 39), strict=True):
        pair = select('rescale_basis', q, (2,)) if q == 39 else select('rescale_last', q, (1,))
        cut = claim(layer, pair, cut)
    ends = q43._final(output, select, take, None, component)
    cut = claim('evalmod', ends, cut)
    claim('final', [output], cut)
    _require(labels.keys() == sites.keys(), 'dead or unassigned HDS1 launches')
    _check_layers(plan, labels, case)
    if case == 'A':
        # Preserve q43_trace's full independent Standard/v1 shape checks.
        _require(q43.classify(plan) == {i: 'c2s' if p in C2S else p for i, p in labels.items()},
                 'Standard phase boundaries disagree with q43_trace')
    return labels


def report(data, plan, case, *, launches=False):
    parts = classify(plan, case)
    labels = {i: 'sse' if p in SSE else 'c2s' if p in C2S else p for i, p in parts.items()}
    result = qt._account(data, plan, labels, True, phase_names=PHASES, scheme='q43p11_h32_real_k17_'+case)
    for event in result['launches']:
        event['part'] = parts[event['site']]
    for phase, names in [('sse', SSE), ('c2s', C2S)]:
        detail = result['phases'][phase]['parts'] = {}
        for name in names:
            group = [e for e in result['launches'] if e['part'] == name]
            detail[name] = dict(**st._timing([dict(t=e['start_ns'], d=e['duration_ns']) for e in group]),
                                kernel_counts=Counter(e['name'] for e in group))
    if not launches:
        del result['launches']
    return result


def main():
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument('--pack', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, help='directory returned by standalone runner; omit to preflight')
    parser.add_argument('--launches', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        parser.error('enable assertions')
    manifest = json.loads((args.pack/'manifest.json').read_bytes())
    assert tuple(r['case'] for r in manifest['cases']) == CASES
    reports = {}
    for row in manifest['cases']:
        case = row['case']
        bundle = args.pack/row['bundle']
        assert digest(bundle) == row['bundle_sha256']
        plan = qt._resident_plan(bundle, 24)
        assert plan.width == 4 and Counter(s.op for s in plan.sites.values()) == row['hds_launches']
        if args.out_dir is None:
            print(case, 'HDS1 only:', dict(Counter(classify(plan, case).values())))
            continue
        sidecar = json.loads((args.out_dir/(case+'.json')).read_bytes())
        assert sidecar['mode'] == 'cupti' and sidecar['sm'] == row['target_sm'] == manifest['sm']
        stats, = sidecar['cases']
        check_stats(stats, row, 1)
        assert sidecar['trace'] == case+'.pftrace'
        trace = args.out_dir/sidecar['trace']
        assert digest(trace) == sidecar['trace_sha256']
        record = report(st.read_trace(trace), plan, case, launches=args.launches)
        record.update(trace=trace.name, bundle_sha256=row['bundle_sha256'], capture=sidecar)
        reports[case] = record
        print(case, 'kernel union (ms)', {k: v['kernel_ns']/1e6 for k, v in record['phases'].items()})
    if args.out_dir is not None:
        (args.out_dir/'cupti.json').write_text(json.dumps(reports, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
