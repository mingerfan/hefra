r"""Offline CUPTI accounting for the isolated SSE lift (NOT a refresh).

Capture a separate resident, single-GPU HVM1 run with HEFRA_TRACE_GPU=1,
HEFRA_TRACE_INVOKE=2, HEFRA_TRACE_EVENTS=1048576 and a fresh HEFRA_TRACE_FILE.
From the source checkout, using the *exact* async CUDA bundle from that run:

    uv run --locked python -m benchmarks.ckks_bootstrap.sse_trace \
        lift.pftrace model.hefra > lift.json

No GPU, native bindings, key files, IR dumps or trace processor are needed.
Hefra traces carry HDS1 schedule indices, not shapes or a bundle digest. Keep
trace and bundle together; the consistency checks cannot authenticate the pair.
HDS order defines buffer versions, NOT timing or phase boundaries. We walk the
live graph backwards and join each launch by site + ordinal + origin. Each
phase owns its own CT unpack/pack. Garner belongs to its consuming CRT op.
Times are ns in this profiled Invoke. kernel_ns is interval union (not additive
across overlapping groups); kernel_sum_ns counts each device launch in full.
Neither is unprofiled latency. eliminated_transforms lists bypassed CT boundaries
and canceled c1 NTT/INTT pairs. Unknown lowering patterns are rejected.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import struct

from hefra._native.profile_report import intersection, merge
from hefra._native.profile_trace import read_trace
from hefra.stage2 import _hds, inspect_bundle


N = 65536
DIGITS = {(34, 9): (9, 9, 9, 7), (43, 11): (11, 11, 11, 10), (43, 12): (11, 11, 11, 10)}


def _require(ok, why):
    if not ok:
        raise ValueError(why)


@dataclass(frozen=True)
class Site:
    ordinal: int
    op: str
    gy: int
    constants: tuple  # after N
    ports: tuple  # (resource, byte offset, byte length), excluding persistent tables


def _sites(table, width):
    """Inverse of stage2._native_emit._cuda_tables; expand v4 *before* filtering init."""
    version, count, unique, pos = _hds.layout(table)
    _require(version in (3, 4), 'expected static HDS1 v3/v4 (async_queues=True)')
    pool = []
    for _ in range(unique):
        _, ordinal, rank, _, _, gy, _, _, _, _, _, nc, nb, flags = struct.unpack_from('<14I', table, pos)
        pos += 56
        _require(rank == 0 and flags in (2, 3) and nc <= 4 and nb <= 4096, 'invalid single-rank HDS1 site')
        ports = []
        for _ in range(nb):
            resource, fmt, off, size, *_ = struct.unpack_from('<IIQQQQII', table, pos)
            pos += 48
            if resource != 0xffffffff:  # persistent modulus/twiddle/index tables
                _require(fmt == width//4 or (resource == 1 and fmt == 0), 'unexpected binding format')
                ports.append((resource, off, size))
        length = table[pos]
        name = table[pos+1:pos+1+length].decode('ascii')
        pos += length+1
        constants = struct.unpack_from(f'<{nc}Q', table, pos)
        pos += nc*8
        if flags & 1:
            pool.append(None)
            continue
        suffix = f'_u{8*width}'
        _require(name.startswith('hefra_') and name.endswith(suffix) and constants[:1] == (N,),
                 f'unexpected SSE export or N: {name}')
        pool.append(Site(ordinal, name[6:-len(suffix)], gy, constants[1:], tuple(ports)))
    ids = range(count)
    if version == 4:
        ids = struct.unpack_from(f'<{count}I', table, pos)
        pos += count*4
    _require(pos == len(table) and max(ids) < unique, 'invalid HDS1 schedule')
    return {i: pool[k] for i, k in enumerate(ids) if pool[k] is not None}


def _plan(bundle):
    info = inspect_bundle(bundle)
    (plan_id, plan), = info['plans'].items()
    meta = plan['metadata']
    width = {'canonical_u32_le': 4, 'canonical_u64_le': 8}[meta['residue_format']]
    _require(plan['logical_ranks'] == [0] and meta['resources']['device_kind'] == 'cuda' and
             len(plan['executables']) == 1 and not plan['collective_format'], 'expected one CUDA rank and image')
    entries = (plan['param_index'] or {}).get('entries', [])
    _require(len(entries) == 2 and all(e['scope'] == 'evk' and e['evk_direction'] == 'cross' for e in entries),
             'expected exactly two cross EVKs')
    low, high = sorted(entries, key=lambda e: len(e['digit_ids']))
    q = low['ordered_prime_ids'][2]
    p = len(high['ordered_prime_ids'])-q
    _require((q, p) in DIGITS and low['ordered_prime_ids'] == [0, 1, q, q+1] and
             high['ordered_prime_ids'] == list(range(q+p)) and low['digit_ids'] == [0] and
             high['digit_ids'] == [0, 1, 2, 3] and low['keyset_id'] != high['keyset_id'],
             'not a Q2/P2 -> wide four-digit SSE probe')
    section, = (s for s in info['toc'] if s['id'] == meta['dispatch_table_id'])
    with bundle.open('rb') as f:
        f.seek(section['offset'])
        table = f.read(section['length'])
    _require(sha256(table).hexdigest() == section['sha256'], 'dispatch table changed during read')
    return plan_id, q, p, width, _sites(table, width)


def _ssa(sites, row):
    """Version exact arena/workspace spans, killing even partially overwritten values."""
    def overlaps(x, y):
        return x[0] == y[0] and x[1] < y[1]+y[2] and y[1] < x[1]+x[2]

    live, edges, keys = {}, {}, {}
    for i, s in sorted(sites.items()):
        inner = s.op == 'key_switch_inner'
        n = 2 if inner or s.op == 'ct_unpack' else 1
        reads, writes = s.ports[:-n], s.ports[-n:]
        if inner:
            digit, key = reads
            ndigit = 1 if s.gy == 4 else 4
            _require(key[0] in (2, 3) and key[1:] == (0, 2*row*s.gy*ndigit) and
                     key == keys.setdefault(s.gy, key), f'bad EVK span at site {i}')
            # Accumulating digit launches implicitly read both previous outputs.
            reads = (digit,) + (writes if s.constants[-1] else ())
        if not edges:
            _require(s.op == 'ct_unpack' and len(reads) == 1 and reads[0][0] == 0 and reads[0][2] == 4*row,
                     'expected one Q2 ciphertext input')
            live[reads[0]] = None
        _require(all(b in live for b in reads), f'unknown/clobbered input at site {i}')
        edges[i] = tuple(live[b] for b in reads)
        scratch = s.op in ('garner', 'ntt_cols', 'intt_rows')
        rows = s.constants[0]+1 if s.op == 'garner' else s.gy*(2 if s.op == 'ct_pack' else 1)
        for j, out in enumerate(writes):
            _require(out[0] == int(scratch) and out[2] == rows*row and
                     not any(overlaps(out, b) for b in s.ports[:len(s.ports)-n+j]), f'bad output at site {i}')
            live = {b: v for b, v in live.items() if not overlaps(b, out)}
            live[out] = (i, j)
    _require(len({k[0] for k in keys.values()}) == 2, 'expected two resident EVK slots')
    return edges


def classify(sites, q, p, width):
    """Match both switch DAGs and the two whole-component lifts; no op offsets."""
    edges = _ssa(sites, N*width)
    labels, eliminated = {}, []

    def take(values, op, limbs, label, *constants):
        i, _ = values[0]
        s = sites[i]
        _require(i not in labels and tuple(values) == tuple((i, j) for j in range(len(values))) and
                 (s.op, s.gy, s.constants) == (op, limbs, constants), f'expected {label}/{op} at site {i}')
        labels[i] = label
        return edges[i]

    def transform(v, limbs, label, inverse=False):
        # Reverse traversal of the two CUDA passes.
        axes = ('intt_cols', 'intt_rows') if inverse else ('ntt_rows', 'ntt_cols')
        for op in axes:
            v, = take([v], op, limbs, label)
        return v

    def crt(v, limbs, d, label, down=False):
        # mod_raise and mod_up share an export, but NOT a source or output basis.
        *keep, scratch = take([v], 'mod_down' if down else 'mod_up', limbs, label, d)
        source, = take([scratch], 'garner', 1, label, d)
        _require(keep == ([source] if down else []), f'inconsistent CRT bindings: {label}')
        return source

    def boundary(pair, limbs, before, after):
        if sites[pair[0][0]].op != 'ct_unpack':
            eliminated.extend((before+'.ct_pack', after+'.ct_unpack'))
            return pair
        ct, = take(pair, 'ct_unpack', limbs, after+'.ct_unpack')
        return take([ct], 'ct_pack', limbs, before+'.ct_pack')

    def switch(pair, phase, base, aux, digits, skip_c1_ntt=False):
        a, b = pair
        residual, first = take([a], 'poly_add', base, phase+'.residual_add')
        ext = base+aux
        acc = []
        for j, v in enumerate((first, b)):
            part = f'{phase}.c{j}.'
            if not (j == 1 and skip_c1_ntt):
                v = transform(v, base, part+'result_ntt')
            v = crt(v, base, aux, part+'mod_down', down=True)
            acc.append(transform(v, ext, part+'inner_intt', inverse=True))
        sources = set()
        for j in reversed(range(len(digits))):
            part = f'{phase}.digit{j}.'
            v, *acc = take(acc, 'key_switch_inner', ext, part+'inner', ext, j, int(j != 0))
            v = transform(v, ext, part+'digit_ntt')
            sources.add(crt(v, ext, digits[j], part+'mod_up'))
        _require(not acc and len(sources) == 1, f'{phase} digits must share one c1 decomposition')
        v, = sources
        if phase == 'exit' and sites[v[0]].op == 'mod_up':
            eliminated.extend(('mod_raise.c1.component_ntt', 'exit.c1.input_intt'))
        else:
            v = transform(v, base, phase+'.c1.input_intt', inverse=True)
        return residual, v

    # At most two adjacent c1 NTT -> INTT pairs can cancel, and only when
    # their CT boundary disappears too. A missing CUPTI event is NEVER a fold.
    output, = (i for i, s in sites.items() if s.op == 'ct_pack' and s.gy == q and
               not any((i, 0) in parents for parents in edges.values()))
    pair = take([(output, 0)], 'ct_pack', q, 'exit.ct_pack')
    pair = switch(pair, 'exit', q, p, DIGITS[q, p])
    pair = boundary(pair, q, 'mod_raise', 'exit')
    low = []
    skip = False
    for j, v in enumerate(pair):
        part = f'mod_raise.c{j}.'
        if j == 0 or sites[v[0]].op != 'mod_up':
            v = transform(v, q, part+'component_ntt')
        v = crt(v, q, 2, part+'mod_raise')
        if j == 1 and sites[v[0]].op == 'mod_down':
            eliminated.extend(('enter.c1.result_ntt', 'mod_raise.c1.component_intt'))
            skip = True
        else:
            v = transform(v, 2, part+'component_intt', inverse=True)
        low.append(v)
    pair = boundary(low, 2, 'enter', 'mod_raise')
    pair = switch(pair, 'enter', 2, 2, (2,), skip)
    _require(take(pair, 'ct_unpack', 2, 'enter.ct_unpack') == (None,) and labels.keys() == sites.keys(),
             'unexpected or unclassified inference sites')
    return labels, sorted(eliminated)


def _timing(events):
    intervals = merge((e['t'], e['t']+e['d']) for e in events)
    return dict(kernels=len(events), kernel_ns=sum(b-a for a, b in intervals),
                kernel_sum_ns=sum(e['d'] for e in events))


def report(data, plan):
    plan_id, q, p, width, sites = plan
    labels, eliminated = classify(sites, q, p, width)

    def events(track):
        return (e for lane in data['lanes'] if lane['name'].startswith(track) for e in lane['events'])

    invoke, = events('00 Session')
    session = invoke['args']
    _require(invoke['name'] == 'Invoke' and not data['incomplete'] and not session.get('gpu_error'),
             'incomplete Invoke or CUPTI error')
    for key, expected in dict(invocation='2', plan=plan_id, cupti='1', status='0', runtime_dropped='0',
                              gpu_dropped='0', gpu_unattributed='0').items():
        _require(session.get(key) == expected, f'expected {key}={expected}, got {session.get(key)}')
    _require([k for k in session if k.startswith('rank_')] == ['rank_0_ordinal'] and
             not any(events('03 Parameter reads')) and not any(e['name'].startswith('param.load') for e in events('01 VM')),
             'expected single-GPU resident invocation')
    launches, kernels, copies, correlations = {}, {}, [], set()
    contexts = set()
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
        _require(i in sites and i not in kernels and a['purpose'] == 'Dispatch' and
                 all(launch[k] == a[k] for k in ('site', 'ordinal', 'rank', 'job', 'call', 'purpose')) and
                 a['ordinal'] == str(sites[i].ordinal) and e['name'] == f'hefra_{sites[i].op}_u{8*width}',
                 f'duplicate or mismatched kernel at site {i}')
        kernels[i] = e
    _require(not launches and kernels.keys() == sites.keys(), 'incomplete coverage of HDS1 inference sites')
    _require(len(contexts) == 1, 'expected one CUDA context')
    io = sorted((e['name'], e['args']['purpose'], int(e['args']['bytes'])) for e in copies)
    _require(io == [('D2H', 'Output', 2*q*N*width), ('H2D', 'Input', 4*N*width)], 'unexpected GPU transfers')
    phases = {}
    for phase in ('enter', 'mod_raise', 'exit'):
        group = {i: e for i, e in kernels.items() if labels[i].startswith(phase+'.')}
        steps = {labels[i].split('.')[-1] for i in group}
        phases[phase] = dict(**_timing(group.values()), steps={
            step: _timing([e for i, e in group.items() if labels[i].endswith('.'+step)]) for step in sorted(steps)})
    intervals = merge((e['t'], e['t']+e['d']) for e in copies)
    active = merge((e['t'], e['t']+e['d']) for e in kernels.values())
    return dict(trace=data['file'], session=session, scheme=f'q{q}p{p}', word_bits=8*width, invocation_ns=invoke['d'],
                **_timing(kernels.values()), copies=len(copies), copy_bytes=sum(n for _, _, n in io),
                copy_ns=sum(b-a for a, b in intervals), overlap_ns=sum(b-a for a, b in intersection(intervals, active)),
                kernel_counts=Counter(e['name'] for e in kernels.values()), eliminated_transforms=eliminated,
                phases=phases, launches=[dict(site=i, role=labels[i], name=e['name'], grid_y=sites[i].gy,
                    constants=[N, *sites[i].constants], stream=e['args']['stream'],
                    start_ns=e['t']-invoke['t'], duration_ns=e['d']) for i, e in sorted(kernels.items())])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('trace', type=Path)
    parser.add_argument('bundle', type=Path)
    args = parser.parse_args()
    try:
        result = report(read_trace(args.trace), _plan(args.bundle))
        result['bundle_sha256'] = sha256(args.bundle.read_bytes()).hexdigest()
    except (OSError, ValueError, KeyError, IndexError, TypeError, struct.error) as exc:
        parser.error(f'cannot attribute SSE trace: {exc}')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
