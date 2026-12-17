r"""Offline diagnostic for the B4.6.4 S2C-first Q34/P9 H32 refresh.

Use the exact resident, async, single-CUDA bundle from a separate capture
(HEFRA_TRACE_GPU=1 HEFRA_TRACE_INVOKE=2 HEFRA_TRACE_EVENTS=1048576 and a
fresh HEFRA_TRACE_FILE). From the checkout, without a GPU or key payloads:

    uv run --locked python -m benchmarks.ckks_bootstrap.q34_trace \
        run.pftrace model.hefra > phases.json

HVM1 identifies resident slots, HDS1 defines buffer versions, not time windows.
A producer owns its final NTT and CT pack; its consumer owns the unpack and
INTT. EvalMod's shared part is the intersection of both Q15 branch cones
(Q30 conjugation and shared PTs), excluded from the real/imag subtotals.
Merge starts at the real branch's -i product and includes the final Q15->14
unit multiply and rescale. Times are ns in ONE profiled Invoke: kernel_ns is
interval union, kernel_sum_ns counts every launch in full. Phase unions need
not add. Invoke also includes host waits and I/O, not just GPU activity.

This is a shape/coverage check, not verification of the FHE computation or
of the trace/bundle pairing: the trace has no bundle digest. Unknown lowering
patterns, missing launches and nonresident or incomplete captures are errors.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import struct

from . import sse_trace as st
from .sse_trace import N, _require, _timing, intersection, merge


CONTEXT = 'fc6eb33eaaa09595a1542295053a706414084d97546af615af547d805c61ed48'
PHASES = ('s2c', 'enter', 'mod_raise', 'exit', 'c2s', 'evalmod', 'merge')
INNER = 'key_switch_inner'
AUTO = 'automorphism_ntt'


@dataclass(frozen=True)
class Plan:
    plan_id: str
    width: int
    sites: dict
    slots: dict  # HDS resource -> initializer's parameter descriptor
    source: tuple
    output: tuple


def _cross_id(src, dst):
    # Wire identity from Stage 2 ParamPlanner, not the profiler's direction code.
    return sha256(json.dumps(['hefra:wire-cross:v1', src, dst], separators=(',', ':')).encode()).hexdigest()


def _resident_plan(bundle, output_q):
    # Same source-tree HVM1 decoder as the placement audit. It uses assertions.
    from tests.test_m2_multigpu_golden import _m2_calls
    _require(__debug__, 'HVM1 checks require Python without -O')
    info = st.inspect_bundle(bundle)
    (plan_id, plan), = info['plans'].items()
    meta = plan['metadata']
    resources = meta['resources']
    width = {'canonical_u32_le': 4, 'canonical_u64_le': 8}[meta['residue_format']]
    _require(plan['logical_ranks'] == [0] and resources['device_kind'] == 'cuda' and
             len(plan['executables']) == 1 and not plan['collective_format'] and not plan.get('host_imports'),
             'expected one CUDA rank and image')
    image = bundle.read_bytes()

    def section(name):
        s, = (s for s in info['toc'] if s['id'] == meta[name+'_id'])
        payload = image[s['offset']:s['offset']+s['length']]
        _require(sha256(payload).hexdigest() == s['sha256'], 'bundle changed during read')
        return payload

    sites = st._sites(section('dispatch_table'), width)
    code, imports = section('vm_code'), section('imports')
    entries = plan['param_index']['entries']
    slots = {}
    for op, args in _m2_calls(code, imports, initializer=True):
        if op in ('hal.dispatch_range_async', 'hal.fence_await'):
            continue
        rank, index, slot = args[:3]
        _require(op == 'param.load_slot_async_on' and rank == 0 and 0 <= index < len(entries) and
                 0 <= slot < len(resources['slot_bytes']) and slot+2 not in slots, 'unexpected initializer')
        slots[slot+2] = entries[index]
    _require(len(slots) == len(entries) == len(resources['slot_bytes']) and
             len({e['content_id'] for e in slots.values()}) == len(entries), 'expected dedicated resident slots')
    # The download-like template is a HOST_VIEW, not another encrypted upload.
    (up, src), *dispatches, (down, dst) = _m2_calls(code, imports)
    _require(up == 'hal.upload_rank' and down == 'hal.download_like_rank' and
             src[:2] == dst[:2] == (0, 0), 'expected one input and one output')
    schedule = []
    for op, args in dispatches:
        _require(op == 'hal.dispatch_range_async' and 0 < args[1] <= len(sites)-len(schedule),
                 'unexpected inference command or parameter load')
        schedule.extend(range(args[0], args[0]+args[1]))
    _require(schedule == list(sites), 'HVM1 and HDS1 inference schedules disagree')
    return Plan(plan_id, width, sites, slots, (0, src[2], 12*N*width), (0, dst[2], 2*output_q*N*width))


def _plan(bundle):
    plan = _resident_plan(bundle, 14)
    keys = [e for e in plan.slots.values() if e['scope'] == 'evk']
    _require(len(keys) == 12 and all(e['context_id'] == CONTEXT and
             e['residue_format'] == f'canonical_u{8*plan.width}_le' for e in keys), 'expected Q34/P9 keys')
    expected = {_cross_id('ks0', 'boot_sparse_h32'): ([0, 1, 34, 35], [0]),
                _cross_id('boot_sparse_h32', 'ks0'): (list(range(43)), list(range(4)))}
    _require({e['keyset_id']: (e['ordered_prime_ids'], e['digit_ids']) for e in keys
              if e['evk_direction'] == 'cross'} == expected, 'expected both H32 cross EVKs')
    return plan


def _ssa(plan, *, top=34, aux=9):
    """Track exact versions, including scratch, partial clobbers and in-place digit accumulation."""
    row = N*plan.width
    digit_width = st.DIGITS[top, aux][0]
    live = {plan.source: None}
    edges = {}
    pending = set()
    arity = dict(ct_unpack=1, ct_pack=2, pt_unpack=1, poly_mul=2, poly_madd=3, poly_add=2, poly_sub=2,
                 intt_rows=1, intt_cols=1, ntt_cols=1, ntt_rows=1, automorphism_ntt=1, key_switch_inner=2,
                 garner=1, mod_up=1, mod_down=2, rescale_basis=2, rescale_last=2)

    def overlaps(x, y):
        return x[0] == y[0] and x[1] < y[1]+y[2] and y[1] < x[1]+x[2]

    for i, s in sorted(plan.sites.items()):
        op, q = s.op, s.gy
        nout = 2 if op in (INNER, 'ct_unpack') else 1
        reads, writes = s.ports[:-nout], s.ports[-nout:]
        _require(len(reads) == arity.get(op) and 1 <= q <= top+aux, f'unknown op or bindings at {i}')
        if op in (INNER, 'pt_unpack'):
            *reads, key = reads
            e = plan.slots[key[0]]
            _require(0 <= key[1] < key[1]+key[2] <= int(e['slot_bytes']), f'bad resident span at {i}')
            if op == INNER:
                stride, digit, accumulate = s.constants
                _require(e['scope'] == 'evk' and stride == len(e['ordered_prime_ids']) >= q and
                         digit in e['digit_ids'] and accumulate == int(digit != 0) and
                         key[1:] == (0, 2*row*stride*len(e['digit_ids'])), f'bad digit at {i}')
                if accumulate:
                    reads.extend(writes)
            else:
                _require(e['scope'] in ('pt', 'raw') and key[2] == q*row, f'bad PT at {i}')
        _require(all(b in live for b in reads), f'unknown or clobbered value at {i}')
        parents = edges[i] = tuple(live[b] for b in reads)
        if op == INNER:
            if accumulate:
                prev = parents[1][0]
                prior = plan.sites[prev]
                _require(prev in pending and parents[1:] == ((prev, 0), (prev, 1)) and prior.gy == q and
                         prior.ports[1] == key and prior.constants[1] == digit-1, f'broken accumulator at {i}')
                pending.remove(prev)
            # Active digits project the fixed Q partition, not the EVK's
            # stored stride or the P width (these can all differ).
            base = q - (2 if q == 4 else aux)
            digits = (base+digit_width-1)//digit_width
            _require(0 <= digit < digits, f'invalid active digit at {i}')
            if digit+1 < digits:
                pending.add(i)
        if op in ('mod_down', 'rescale_basis', 'rescale_last', 'mod_up'):
            g = parents[-1][0]
            d, = s.constants
            _require(plan.sites[g].op == 'garner' and plan.sites[g].constants == (d,) and
                     (op != 'rescale_last' or d == 1) and (op != 'rescale_basis' or d == 2) and
                     (op == 'mod_up' or (parents[:1] == edges[g] and reads[0][2] == (q+d)*row)),
                     f'inconsistent CRT at {i}')
        elif op != 'garner':
            _require(all(b[2] == row*q*(2 if op == 'ct_unpack' else 1) for b in reads),
                     f'wrong input basis at {i}')
        # The pointwise backend may place a short-lived poly_add in workspace,
        # shared with transforms. Version both resources identically.
        resources = (1,) if op in ('garner', 'ntt_cols', 'intt_rows') else (0, 1)
        rows = s.constants[0]+1 if op == 'garner' else q*(2 if op == 'ct_pack' else 1)
        for j, out in enumerate(writes):
            _require(out[0] in resources and out[2] == row*rows and
                     not any(overlaps(b, out) for b in s.ports[:len(s.ports)-nout+j]), f'bad output at {i}')
            live = {b: v for b, v in live.items() if not overlaps(b, out)}
            live[out] = (i, j)
    _require(not pending, 'unfinished switch accumulator')
    _require(plan.output in live and sum(p is None for ps in edges.values() for p in ps) == 1,
             f'expected one encrypted input and a live Q{plan.output[2]//(2*row)} download')
    return edges, live[plan.output]


def _classify(plan, *, top, aux, finish, components, final_phase):
    """Shared S2C/H32/C2S cuts; finish walks back from the actual download."""
    sites = plan.sites
    edges, output = _ssa(plan, top=top, aux=aux)
    users = defaultdict(list)
    for i, parents in edges.items():
        for v in parents:
            users[v].append(i)
    source, = users[None]
    _require((sites[source].op, sites[source].gy) == ('ct_unpack', 6), 'expected an encrypted Q6 input')
    labels = {}

    def select(op, q, constants=None):
        return [(i, 0) for i, s in sites.items() if s.op == op and s.gy == q and
                (constants is None or s.constants == constants)]

    def take(v, op, q):
        i, j = v
        _require(j == 0 and (sites[i].op, sites[i].gy) == (op, q), f'expected {op} Q{q} at {i}')
        return edges[i]

    def child(v, op, q):
        i, = (k for k in users[v] if sites[k].op == op and sites[k].gy == q)
        return i, 0

    def forward(v, q):
        # An adjacent NTT/INTT may have canceled when the CT boundary folded.
        if any(sites[k].op == 'ntt_cols' for k in users[v]):
            return child(child(v, 'ntt_cols', q), 'ntt_rows', q)
        return v

    def inverse_input(v, q):
        if sites[v[0]].op != 'intt_cols':
            return v
        t, = take(v, 'intt_cols', q)
        x, = take(t, 'intt_rows', q)
        return x

    def component(v):
        i, j = v
        if sites[i].op != 'ct_unpack':
            return v
        ct, = edges[i]
        return take(ct, 'ct_pack', sites[i].gy)[j]

    def lift_source(v, q, d):
        g, = take(v, 'mod_up', q)
        src, = take(g, 'garner', 1)
        _require(sites[v[0]].constants == (d,), f'wrong lift width at {v[0]}')
        return src

    def cross(q, p, digits):
        ext = q+p
        ids = [i for i, s in sites.items() if s.op == INNER and s.gy == ext and
               plan.slots[s.ports[1][0]]['evk_direction'] == 'cross']
        _require(len(ids) == len(digits), f'wrong Q{q} cross count')
        sources = set()
        for j, d in enumerate(digits):
            terminal, = (i for i in ids if sites[i].constants == (ext, j, int(j != 0)))
            cols, = take(edges[terminal][0], 'ntt_rows', ext)
            up, = take(cols, 'ntt_cols', ext)
            sources.add(lift_source(up, ext, d))
        src, = sources
        parts = []
        for k in range(2):
            t = child(child((terminal, k), 'intt_rows', ext), 'intt_cols', ext)
            down = child(t, 'mod_down', q)
            parts.append(forward(down, q))
        a = child(parts[0], 'poly_add', q)
        residual, term = edges[a[0]]
        _require(term == parts[0], 'wrong cross residual')
        return (component(residual), component(inverse_input(src, q))), (a, parts[1])

    def claim(phase, pair, previous=(), count=2):
        # A later phase may read a prior result, but never a private intermediate.
        cut = set(pair)
        _require(len(cut) == count, f'ambiguous {phase} components')
        packs = {k for v in cut for k in users[v] if sites[k].op == 'ct_pack'}
        if packs:
            k, = packs
            _require(set(edges[k]) == cut, f'partial {phase} CT boundary')
            cut = {(k, 0)}
        needed, touched = list(cut), set()
        while needed:
            v = needed.pop()
            if v in previous:
                touched.add(v)
                continue
            if v is None:
                _require(phase == 's2c', 'unexpected input edge')
                continue
            i, _ = v
            if i in labels:
                _require(labels[i] == phase, f'{phase} bypassed boundary via site {i}')
                continue
            labels[i] = phase
            needed.extend(edges[i])
        _require(touched == set(previous), f'{phase} missing predecessor components')
        return cut

    low = [forward(v, 2) for v in select('rescale_basis', 2, (2,))]
    entry, sparse = cross(2, 2, (2,))
    _require(set(entry) == set(low), 'entry must consume Q4->2 rescale')
    cut = claim('s2c', low)
    cut = claim('enter', sparse, cut)
    lifts = {component(inverse_input(lift_source(v, top, 2), 2)): forward(v, top)
             for v in select('mod_up', top, (2,))}
    leave, dense = cross(top, aux, st.DIGITS[top, aux])
    _require(set(lifts) == set(sparse) and tuple(lifts[x] for x in sparse) == leave,
             'expected two whole-component centered raises between H32 switches')
    cut = claim('mod_raise', leave, cut)
    cut = claim('exit', dense, cut)
    split = [forward(v, top-4) for v in select('rescale_basis', top-4, (2,))]
    cut = claim('c2s', split, cut)
    ends = finish(output, select, take, inverse_input, component)
    cut = claim('evalmod', ends, cut, components)
    claim(final_phase, [output], cut, 1)
    _require(labels.keys() == sites.keys(), 'unassigned or dead HDS1 sites')
    _check_transforms(sites, labels, top)
    return labels, edges, split, ends, component


def _merge(output, select, take, inverse_input, _component):
    # Walk both downloaded components back through the actual final rescale,
    # encoded unit and (-i)*real + imag, not a guessed last site interval.
    ends, units, rotations = [], set(), set()
    for v in take(output, 'ct_pack', 14):
        cols, = take(v, 'ntt_rows', 14)
        scaled, = take(cols, 'ntt_cols', 14)
        coeff, _ = take(scaled, 'rescale_last', 14)
        summed, unit = take(inverse_input(coeff, 15), 'poly_mul', 15)
        rotated, imag = take(summed, 'poly_add', 15)
        real, rot = take(rotated, 'poly_mul', 15)
        take(unit, 'pt_unpack', 15)
        take(rot, 'pt_unpack', 15)
        units.add(unit)
        rotations.add(rot)
        ends.extend((real, imag))
    _require(len(units) == len(rotations) == 1 and units != rotations and len(set(ends)) == 4 and
             set(ends) == set(select('poly_sub', 15)), 'expected two Q15 periodic branch outputs')
    # The four branch outputs jointly form a cut; PTs shared across branches
    # are visited exactly once, even when the branches interleave.
    return ends


def classify(plan, *, with_parts=False):
    labels, edges, split, ends, component = _classify(plan, top=34, aux=9, finish=_merge, components=4,
                                                      final_phase='merge')
    parts = _check_markers(plan, edges, labels, split, ends, component)
    return (labels, parts) if with_parts else labels


def _check_transforms(sites, labels, top):
    for phase, widths, drops in (('s2c', (6, 5, 4), (5, 4, 2)),
                                 ('c2s', (top-2, top-1, top), (top-1, top-2, top-4))):
        group = [s for i, s in sites.items() if labels[i] == phase]
        autos = Counter((s.gy, s.constants[0]) for s in group if s.op == AUTO)
        expected = Counter()
        for q, stride in zip(widths, (1, 32, 1024), strict=True):
            for step, count in ((stride, 7), (8*stride, 3), (-8*stride, 0 if stride == 1024 else 4)):
                expected[q, pow(5, step, 2*N)] += 2*count
        _require(autos == expected and Counter(s.gy for s in group if s.op.startswith('rescale_')) ==
                 Counter({q: 2 for q in drops}), f'unexpected {phase} rotations or drops')


def _check_markers(plan, edges, labels, split, ends, component):
    """Physical Q counts, not logical catalogue levels or runtime direction codes."""
    sites = plan.sites
    counts = Counter((labels[i], plan.slots[s.ports[1][0]]['evk_direction']) for i, s in sites.items()
                     if s.op == INNER and s.constants[1] == 0)
    _require(counts == {('enter', 'cross'): 1, ('exit', 'cross'): 1, ('s2c', 's-to-inv_sigma_s'): 38,
                        ('c2s', 's-to-inv_sigma_s'): 38, ('evalmod', 's-to-inv_sigma_s'): 3,
                        ('evalmod', 's2-to-s'): 44}, 'unexpected key-switch markers')
    conj = Counter((s.gy, s.constants) for i, s in sites.items() if labels[i] == 'evalmod' and s.op == AUTO)
    _require(conj == {(30, (2*N-1,)): 2, (15, (2*N-1,)): 4}, 'expected split and terminal conjugations')
    # Distinguish the two branches by dataflow, not by which finished first.
    branches = {}
    for branch, roots, op in (('real', ends[::2], 'poly_add'), ('imag', ends[1::2], 'poly_sub')):
        seen, todo = set(), list(roots)
        while todo:
            i, _ = todo.pop()
            if i not in seen and labels[i] == 'evalmod':
                seen.add(i)
                todo.extend(edges[i])
        extracted = [component(edges[i][0]) for i in seen if sites[i].op == op and sites[i].gy == 30 and
                     sites[edges[i][1][0]].op == AUTO]
        relins = Counter(sites[i].gy-9 for i in seen if sites[i].op == INNER and sites[i].constants[1] == 0
                         and plan.slots[sites[i].ports[1][0]]['evk_direction'] == 's2-to-s')
        _require(len(extracted) == 2 and set(extracted) == set(split) and
                 relins == {30: 1, 27: 9, 25: 5, 23: 3, 22: 1, 20: 1, 18: 1, 17: 1} and
                 all(sites[edges[i][1][0]].op == AUTO for i, _ in roots),
                 f'unexpected {branch} split or EvalMod ladder')
        branches[branch] = seen
    real, imag = branches['real'], branches['imag']
    shared = real & imag
    _require(not any(sites[i].op in ('poly_sub', 'poly_mul', 'poly_madd', 'rescale_last') for i in shared),
             'unexpected EvalMod branch sharing')
    return {'shared': shared, 'real': real-shared, 'imag': imag-shared}


def _join(data, plan):
    """Bijective runtime launch -> CUPTI kernel -> live HDS site, as in sse_trace."""
    def events(track):
        return (e for lane in data['lanes'] if lane['name'].startswith(track) for e in lane['events'])

    invoke, = events('00 Session')
    session = invoke['args']
    _require(invoke['name'] == 'Invoke' and not data['incomplete'] and not session.get('gpu_error'),
             'incomplete Invoke or CUPTI error')
    for key, expected in dict(invocation='2', plan=plan.plan_id, cupti='1', status='0', runtime_dropped='0',
                              gpu_dropped='0', gpu_unattributed='0').items():
        _require(session.get(key) == expected, f'expected {key}={expected}, got {session.get(key)}')
    _require([k for k in session if k.startswith('rank_')] == ['rank_0_ordinal'] and
             not any(events('03 Parameter reads')) and not any(e['name'].startswith('param.load') for e in events('01 VM')),
             'expected single-GPU resident invocation')
    launches, kernels, copies = {}, {}, []
    correlations, contexts = set(), set()
    for e in events('25 Launch '):
        a = e['args']
        _require(e['name'] == 'Kernel launch' and a['origin'] not in launches, 'unexpected or duplicate launch')
        launches[a['origin']] = a
    for e in events('30 GPU '):
        a = e['args']
        _require(a['device'] == session['rank_0_ordinal'] and a['rank'] == '0' and e['d'] > 0 and
                 invoke['t'] <= e['t'] < e['t']+e['d'] <= invoke['t']+invoke['d'] and
                 a['correlation'] not in correlations, 'invalid device activity, bounds or correlation')
        correlations.add(a['correlation'])
        contexts.add(a['context'])
        if a['kind'] == 'copy':
            copies.append(e)
            continue
        _require(a['kind'] == 'kernel' and a['origin'] in launches, 'unknown or uncorrelated activity')
        launch = launches.pop(a['origin'])
        i = int(a['site'])
        _require(i in plan.sites and i not in kernels and a['purpose'] == 'Dispatch' and
                 all(launch[k] == a[k] for k in ('site', 'ordinal', 'rank', 'job', 'call', 'purpose')) and
                 a['ordinal'] == str(plan.sites[i].ordinal) and e['name'] == f'hefra_{plan.sites[i].op}_u{8*plan.width}',
                 f'duplicate or mismatched kernel at site {i}')
        kernels[i] = e
    _require(not launches and kernels.keys() == plan.sites.keys(), 'incomplete coverage of HDS1 inference sites')
    _require(len(contexts) == 1, 'expected one CUDA context')
    io = sorted((e['name'], e['args']['purpose'], int(e['args']['bytes'])) for e in copies)
    _require(io == [('D2H', 'Output', plan.output[2]), ('H2D', 'Input', plan.source[2])], 'unexpected GPU transfers')
    return invoke, kernels, copies


def _account(data, plan, labels, launches=False, parts=None, *, phase_names=PHASES, scheme='s2c_first_q34p9_h32'):
    invoke, kernels, copies = _join(data, plan)
    _require(labels.keys() == kernels.keys() and set(labels.values()) == set(phase_names), 'unassigned GPU kernels')

    def intervals(events):
        return merge((e['t'], e['t']+e['d']) for e in events)

    def duration(ranges):
        return sum(b-a for a, b in ranges)

    def event(e):
        return dict(name=e['name'], stream=e['args']['stream'], start_ns=e['t']-invoke['t'], duration_ns=e['d'])

    phases, ranges = {}, {}
    for phase in phase_names:
        group = [e for i, e in kernels.items() if labels[i] == phase]
        phases[phase] = dict(**_timing(group), kernel_counts=Counter(e['name'] for e in group))
        ranges[phase] = intervals(group)
    if parts:
        phases['evalmod']['parts'] = {k: _timing([kernels[i] for i in ids]) for k, ids in parts.items()}
    # Union of pairwise intersections: a triple overlap is one interval, not
    # three. The sum-minus-union excess below instead counts multiplicity.
    overlap = merge(span for a, b in combinations(ranges.values(), 2) for span in intersection(a, b))
    io, active = intervals(copies), intervals(kernels.values())
    timing = _timing(kernels.values())
    result = dict(trace=data['file'], scheme=scheme, word_bits=8*plan.width, session=invoke['args'],
                  invocation_ns=invoke['d'], **timing, phases=phases, unassigned_kernels=0,
                  kernel_counts=Counter(e['name'] for e in kernels.values()),
                  kernel_excess_ns=timing['kernel_sum_ns']-timing['kernel_ns'], phase_overlap_ns=duration(overlap),
                  copies=len(copies), copy_ns=duration(io), copy_kernel_overlap_ns=duration(intersection(io, active)),
                  non_kernel_gpu_events=[dict(**event(e), purpose=e['args']['purpose'], bytes=int(e['args']['bytes']))
                                         for e in copies],
                  invoke_without_gpu_activity_ns=invoke['d']-duration(merge([*io, *active])))
    if launches:
        result['launches'] = [dict(**event(e), site=i, ordinal=plan.sites[i].ordinal, phase=labels[i],
                                   grid_y=plan.sites[i].gy, constants=[N, *plan.sites[i].constants])
                              for i, e in sorted(kernels.items())]
    return result


def report(data, plan, *, launches=False):
    labels, parts = classify(plan, with_parts=True)
    return _account(data, plan, labels, launches, parts)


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
        parser.error(f'cannot attribute Q34 trace: {exc}')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
