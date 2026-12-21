r"""Offline CUPTI accounting for the B4.7.3 native ResNet-20.

    python -m benchmarks.resnet20_native.full_trace run.pftrace model.hefra > phases.json

Use a separate resident, async, single-CUDA capture (HEFRA_TRACE_GPU=1,
HEFRA_TRACE_INVOKE=2, HEFRA_TRACE_EVENTS=1048576, fresh HEFRA_TRACE_FILE).
Keep the exact image with the trace: the latter carries no bundle digest.
No GPU, compiler, parameter payloads or MLIR bindings are needed to analyze it.

HDS order versions buffers, not time windows. Stage cuts follow the encrypted
DAG, including both residual paths. Producers own the last NTT and CT pack,
consumers the unpack and INTT. A fused Q24 activation product belongs to PS.
Constant-only work shared across categories is 'other', never double charged.
kernel_ns is device interval union, kernel_sum_ns counts every launch, and
kernel_pct divides each union by the whole kernel union (not necessarily
additive). Invoke includes I/O and host waits; not a steady-state latency.
This checks lowering shape and launch coverage, not values or accuracy.
"""
# Derived from: benchmarks/ckks_bootstrap/sse_trace.py
# Derived from: benchmarks/ckks_bootstrap/q34_trace.py
# Derived from: benchmarks/ckks_bootstrap/q43_trace.py
# Derived from: benchmarks/ckks_bootstrap/q43_6f2_trace.py (EmbedP and component cuts).
# Adapted for a multi-refresh DAG, residual skips, coefficient slabs and NVPTX.
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import struct

try:
    from hefra._native.profile_report import intersection, merge
    from hefra._native.profile_trace import read_trace
    from hefra.stage2 import inspect_bundle
except ModuleNotFoundError as exc:
    if exc.name != 'hefra':
        raise
    # A bare checkout is sufficient for these pure-Python wire readers.
    from importlib import import_module
    _intervals = import_module('python-core._native.profile_report')
    intersection, merge = _intervals.intersection, _intervals.merge
    read_trace = import_module('python-core._native.profile_trace').read_trace
    inspect_bundle = import_module('python-core.stage2').inspect_bundle


N = 65536
CONTEXT = 'e8c024480cd6101fbfe62ce7a4d4d255a9fd74f81b902fda1b4672fba6a21db7'
INNER = 'key_switch_inner'
GALOIS, RELIN = 's-to-inv_sigma_s', 's2-to-s'
SOURCE = (None, 0)
PHASES = ('boot', 'ps', 'conv', 'head', 'other')
BOOT_PARTS = ('s2c', 'sse', 'c2s', 'evalmod')  # EvalMod includes the final Q24 recovery.


def _require(ok, why):
    if not ok:
        raise ValueError(why)


@dataclass(frozen=True, slots=True)
class Site:
    ordinal: int
    name: str
    op: str
    q: int  # grid Y: physical rows, not a logical level (Q+P for switches)
    constants: tuple  # after N
    ports: tuple  # (resource, byte offset, byte length), excluding persistent tables


@dataclass(frozen=True, slots=True)
class Plan:
    plan_id: str
    digest: str
    width: int
    sites: dict
    slots: dict
    source: tuple
    output: tuple


def _site(d, width):
    _, ordinal, _, _, _, q, *_ = struct.unpack_from('<14I', d.record)
    ports = []
    for j in range(d.nbind):
        r, fmt, off, n, *_ = struct.unpack_from('<IIQQQQII', d.record, 56+48*j)
        if r == 0xffffffff:
            continue
        _require(fmt == width//4 or (r == 1 and fmt == 0) or
                 (r >= 2 and fmt == 3 and d.name.startswith('hefra_coeff_to_ntt_')),
                 f'unsupported binding format for {d.name}')
        ports.append((r, off, n))
    if not d.nconst:
        # A compiled Flow pointwise function has only poly arguments and one
        # result. Its ordinal or generated symbol does not describe the math.
        _require(d.name.startswith('pointwise') and len(ports) == d.nbind >= 2, f'unexpected fused export: {d.name}')
        return Site(ordinal, d.name, 'pointwise', q, (), tuple(ports))
    const = struct.unpack_from(f'<{d.nconst}Q', d.record, len(d.record)-8*d.nconst)
    suffix = f'_u{8*width}'
    _require(d.name.startswith('hefra_') and d.name.endswith(suffix) and const[0] == N,
             f'unexpected static CUDA export or N: {d.name}')
    return Site(ordinal, d.name, d.name[6:-len(suffix)], q, const[1:], tuple(ports))


def _plan(bundle, *, dynamic=False):
    from tests.test_m2_multigpu_golden import _async_hds, _m2_calls
    _require(__debug__, 'wire decoders require Python without -O')
    info = inspect_bundle(bundle)
    (ident, plan), = info['plans'].items()
    meta = plan['metadata']
    resources = meta['resources']
    width = {'canonical_u32_le': 4, 'canonical_u64_le': 8}[meta['residue_format']]
    _require(plan['logical_ranks'] == [0] and resources['device_kind'] == 'cuda' and
             len(plan['executables']) in (1, 2) and not plan['collective_format'] and not plan.get('host_imports'),
             'expected a single CUDA rank without external calls')
    image = bundle.read_bytes()

    def section(name):
        s, = (s for s in info['toc'] if s['id'] == meta[name+'_id'])
        payload = image[s['offset']:s['offset']+s['length']]
        _require(sha256(payload).hexdigest() == s['sha256'], 'bundle changed during read')
        return payload

    _, descriptors, order = _async_hds(section('dispatch_table'), 1)
    _require(all(d.flags in (2, 3) for d in descriptors), 'expected static HDS1 v3/v4')
    pool = [None if d.flags & 1 else _site(d, width) for d in descriptors]
    code, imports = section('vm_code'), section('imports')
    entries, caps = plan['param_index']['entries'], resources['slot_bytes']
    slots, loaded = {}, set()
    first = 0
    for op, args in _m2_calls(code, imports, initializer=True):
        if op == 'hal.dispatch_range_async':
            start, count = args[:2]
            _require(start == first and 0 < count <= len(order)-first and
                     all(pool[order[j]] is None for j in range(first, first+count)), 'invalid initializer range')
            first += count
        elif op != 'hal.fence_await':
            rank, index, slot = args[:3]
            _require(op == 'param.load_slot_async_on' and rank == 0 and 0 <= index < len(entries) and
                     0 <= slot < len(caps) and slot+2 not in slots and index not in loaded and
                     int(entries[index]['slot_bytes']) <= int(caps[slot]), 'unexpected resident load')
            slots[slot+2] = entries[index]
            loaded.add(index)
    if not dynamic:
        _require(len(slots) == len(entries) == len(caps), 'expected dedicated resident slots')
    keys = [e for e in entries if e['scope'] == 'evk']
    _require(keys and all(e['context_id'] == CONTEXT and e['residue_format'] == meta['residue_format'] for e in keys),
             'expected Q43/P11 EVKs')
    cross = {sha256(json.dumps(['hefra:wire-cross:v1', src, dst], separators=(',', ':')).encode()).hexdigest(): ids
             for src, dst, ids in [('ks0', 'boot_sparse_h32', [0, 1, 43, 44]),
                                   ('boot_sparse_h32', 'ks0', list(range(54)))]}
    _require({e['keyset_id']: e['ordered_prime_ids'] for e in keys if e['evk_direction'] == 'cross'} == cross,
             'expected both H32 cross keys')
    (up, src), *dispatches, (down, dst) = _m2_calls(code, imports)
    _require(up == 'hal.upload_rank' and down == 'hal.download_like_rank' and src[:2] == dst[:2] == (0, 0),
             'expected one upload and one download')
    sites = {}
    # Rebase each physical reader to its actual immutable parameter ordinal
    # before graph reconstruction. One streaming slot can hold many EVKs.
    ordinals = {id(e): i for i, e in enumerate(entries)}
    occupants = {r: ordinals[id(e)] for r, e in slots.items()}
    for op, args in dispatches:
        if dynamic and op == 'hal.fence_join':
            continue
        if dynamic and op == 'param.load_slot_async_on':
            rank, index, slot = args[:3]
            _require(rank == 0 and 0 <= index < len(entries) and 0 <= slot < len(caps)
                     and slot+2 not in slots and int(entries[index]['slot_bytes']) <= int(caps[slot]),
                     'invalid streaming slot load')
            occupants[slot+2] = index
            continue
        _require(op == 'hal.dispatch_range_async' and args[0] == first and 0 < args[1] <= len(order)-first,
                 'unexpected inference command, range or parameter load')
        for i in range(first, first+args[1]):
            site = pool[order[i]]  # expand v4 before filtering initializer positions
            if dynamic and site and any(r >= 2 for r, _, _ in site.ports):
                site = replace(site, ports=tuple((2+occupants[r] if r >= 2 else r, off, n)
                                                 for r, off, n in site.ports))
            sites[i] = site
        first += args[1]
    if dynamic:
        slots = {i+2: e for i, e in enumerate(entries)}
    _require(first == len(order) and sites and all(sites.values()), 'HVM1/HDS1 coverage mismatch')
    return Plan(ident, sha256(image).hexdigest(), width, sites, slots, (0, src[2], 50*N*width), (0, dst[2], 4*N*width))


def _graph(plan):
    """Version whole spans, killing partially overwritten arena and scratch values."""
    row = N*plan.width
    live, owner = {}, {}
    parents, users, depth = {}, defaultdict(list), {None: 0}
    arity = dict(ct_unpack=1, ct_unpack3=1, ct_pack=2, ct_pack3=3, pt_unpack=1, coeff_to_ntt=1,
                 poly_mul=2, poly_madd=3, poly_add=2, poly_sub=2, poly_neg=1, drop_limbs=1,
                 intt_rows=1, intt_cols=1, ntt_cols=1, ntt_rows=1, automorphism_ntt=1,
                 key_switch_inner=2, garner=1, mod_up=1, mod_down=2, mod_down_add=3,
                 rescale_basis=2, rescale_last=2, embed_p=1)

    def write(b, v):
        r, off, n = b
        _require(r in (0, 1) and off % row == n % row == 0 and n > 0, f'non-polynomial output at {v}')
        # A network can keep thousands of CSE'd PTs alive. Never rescan the
        # entire arena for each launch; all transient allocations use whole rows.
        for k in range(off//row, (off+n)//row):
            live.pop(owner.get((r, k)), None)
            owner[r, k] = b
        live[b] = v

    write(plan.source, SOURCE)
    pending = set()
    for i, s in plan.sites.items():
        op, q = s.op, s.q
        nout = 3 if op == 'ct_unpack3' else 2 if op in (INNER, 'ct_unpack', 'mod_down_add') else 1
        reads, outputs = s.ports[:-nout], s.ports[-nout:]
        _require(1 <= q <= 54 and (op == 'pointwise' or len(reads) == arity.get(op)), f'bad {op} at {i}')
        if op in (INNER, 'coeff_to_ntt') or (op == 'pt_unpack' and reads[0][0] >= 2):
            *reads, key = reads
            e = plan.slots[key[0]]
            _require(0 <= key[1] < key[1]+key[2] <= int(e['slot_bytes']), f'invalid slot span at {i}')
            if op == INNER:
                stride, digit, add = s.constants
                active = 2 if q == 4 else q-11
                _require(e['scope'] == 'evk' and q <= stride <= len(e['ordered_prime_ids']) and
                         0 <= digit <= (active-1)//11 and digit in e['digit_ids'] and add == int(digit != 0) and
                         key[1:] == (0, int(e['slot_bytes'])), f'wrong switch digit at {i}')
                if add:
                    reads.extend(outputs)  # both previous accumulator versions are implicit reads
            else:
                coeff = op == 'coeff_to_ntt'
                _require(e['scope'] in ('raw', 'coeff' if coeff else 'pt') and key[2] == (8*N if coeff else q*row),
                         f'invalid plaintext at {i}')
        _require(all(b in live for b in reads), f'unknown/clobbered input to {op} at {i}')
        ps = parents[i] = tuple(live[b] for b in reads)
        for v in ps:
            users[v].append(i)
        # Number of Q24->23 PS entries on the longest encrypted path. A skip
        # retains its *own* depth until it rejoins the main path. -1 means PT only.
        depth[i] = max((depth[k] for k, _ in ps), default=-1) + int(op == 'rescale_last' and q == 23)
        if op == INNER:
            if add:
                prev = ps[1][0]
                prior = plan.sites[prev]
                _require(prev in pending and ps[1:] == ((prev, 0), (prev, 1)) and prior.q == q and
                         prior.ports[1] == key and prior.constants[1] == digit-1, f'broken accumulator at {i}')
                pending.remove(prev)
            if digit < (active-1)//11:
                pending.add(i)
        if op in ('mod_up', 'mod_down', 'mod_down_add', 'rescale_last', 'rescale_basis'):
            g = ps[int(op != 'mod_up')][0]
            d, = s.constants
            _require(plan.sites[g].op == 'garner' and plan.sites[g].constants == (d,) and
                     (op == 'mod_up' or (parents[g] == ps[:1] and reads[0][2] == (q+d)*row)) and
                     (op != 'rescale_last' or d == 1) and (op != 'rescale_basis' or d == 2), f'bad CRT at {i}')
            if op == 'mod_up' and (q, d) == (43, 2):
                _require(plan.sites[g].ports[0][2] == 2*row, f'expected a whole Q2 component raise at {i}')
        elif op == 'embed_p':
            _require(q in (52, 53, 54) and s.constants == (11,) and reads[0][2] == (q-11)*row,
                     f'bad EmbedP at {i}')
        elif op == 'drop_limbs':
            _require(reads[0][2] > q*row, f'not a drop at {i}')
        elif op != 'garner':
            size = q*row*{'ct_unpack': 2, 'ct_unpack3': 3}.get(op, 1)
            _require(all(b[2] == size for b in reads), f'wrong input width at {i}')
        rows = s.constants[0]+1 if op == 'garner' else q*{'ct_pack': 2, 'ct_pack3': 3}.get(op, 1)
        for j, out in enumerate(outputs):
            r, off, n = out
            _require(n == rows*row and not any(r == a and off < b+c and b < off+n
                     for a, b, c in s.ports[:len(s.ports)-nout+j]), f'invalid output at {i}')
            write(out, (i, j))
    _require(not pending and plan.output in live and users[SOURCE] and
             all((plan.sites[i].op, plan.sites[i].q) == ('ct_unpack', 25) for i in users[SOURCE]),
             'unfinished switch or missing Q25 upload/Q2 download')
    output = live[plan.output]
    _require(depth[output[0]] == 19, 'expected 19 sequential PS evaluations')
    needed = {output[0]}
    for i in reversed(parents):
        _require(i in needed, f'dead dispatch at {i}')
        needed.update(k for k, _ in parents[i])
    return parents, users, depth, output


def _check_stage(plan, phase, n, ids):
    """Check physical component reductions and digit-zero switch markers per cone."""
    group = [plan.sites[i] for i in ids]
    drops = Counter(s.q for s in group if s.op == 'rescale_last')
    basis = Counter(s.q for s in group if s.op == 'rescale_basis')
    projections = Counter((s.ports[0][2]//(N*plan.width), s.q) for s in group if s.op == 'drop_limbs')
    switches = Counter((plan.slots[s.ports[1][0]]['evk_direction'], s.q) for s in group
                       if s.op == INNER and s.constants[1] == 0)
    raises = sum(s.op == 'mod_up' and s.q == 43 and s.constants == (2,) for s in group)
    expected, project = Counter(), Counter()
    if phase == 'boot':
        expected.update({24: 2, 5: 2, 4: 2, 42: 2, 41: 2})
        ladder = (39, 36, 34, 33, 31, 30, 28, 27, 25)
        keys = {('cross', 4): 1, ('cross', 54): 1}
        for a, b, products, reductions in zip(ladder[:-1], ladder[1:], (1, 9, 5, 3, 1, 1, 1, 1),
                                               (17, 9, 5, 3, 1, 1, 1, 1), strict=True):
            keys[RELIN, a+11] = products
            expected.update({q: 2*reductions for q in range(b, a)})
        for q, count in {6: 14, 5: 14, 4: 10, 41: 14, 42: 14, 43: 10, 39: 1, 25: 1}.items():
            keys[GALOIS, q+11] = count
        _require(switches == keys, f'unexpected real D30 switch ladder in boot {n}: {switches}')
    elif phase == 'ps':
        expected.update({23: 2, 13: 4, 12: 2, 11: 6, 10: 2, 9: 2, 8: 2})
        project.update({(23, 14): 2, (11, 10): 2, (13, 8): 2, (11, 8): 2})
        _require(switches == {(RELIN, q+11): 1 for q in (14, 12, 10)}, f'wrong PS relinearizations at {n}')
    else:
        _require(switches and all(k == GALOIS for k, q in switches), f'expected rotations in {phase} {n}')
        if phase == 'head':
            expected.update({7: 2, 6: 2})
            project[6, 2] = 2
        elif n == 0:
            expected[24] = 2  # stem
        else:
            stride = n in (7, 13)  # s2b0.conv1, s3b0.conv1
            projection = n in (8, 14)  # those blocks' skips join conv2
            expected[7] = 4 if projection else 2
            if stride or projection:
                expected[6] = 2
            if not stride:
                project[7, 6] = 2
            if n % 2 == 0 and not projection:
                project[8, 6] = 2
    _require(drops == expected and projections == project and basis == ({2: 2, 39: 2} if phase == 'boot' else {})
             and raises == (2 if phase == 'boot' else 0),
             f'wrong {phase} {n} reductions: singles={drops}, basis={basis}, projections={projections}, raises={raises}')


def classify(plan, *, numbered=False, detail=False):
    sites = plan.sites
    parents, users, depth, output = _graph(plan)
    d3 = any(s.op == 'embed_p' for s in sites.values())
    parts = {}

    def peel(v, q, *ops):
        for op in ops:
            i, j = v
            _require(j == 0 and (sites[i].op, sites[i].q) == (op, q), f'expected {op} Q{q} at {i}')
            v = parents[i][0]
        return v

    def child(v, op):
        matches = [i for i in users[v] if sites[i].op == op]
        _require(len(matches) == 1, f'expected one {op} consumer of {v}, got {matches}')
        return matches[0], 0

    def component(v):
        i, j = v
        if sites[i].op != 'ct_unpack':
            return v
        (pack, _), = parents[i]
        _require(sites[pack].op == 'ct_pack' and sites[pack].q == sites[i].q, f'bad CT boundary at {i}')
        return parents[pack][j]

    def cut(q, pair):
        parts = {component(v) for v in pair}
        _require(len(pair) == len(parts) == 2 and all(sites[i].q == q for i, _ in parts), f'ambiguous Q{q} cut')
        packs = {(i, 0) for v in parts for i in users[v] if sites[i].op == 'ct_pack' and set(parents[i]) == parts}
        _require(len(packs) <= 1, f'ambiguous Q{q} pack')
        return parts | packs

    def rotation_input(i, q):
        # First Q8 rotation copies the PS output (pool also starts with a
        # rotate/add); first Q6 rotation builds S2C's baby table. Both are
        # one-digit switches. Recover c1 from decomposition, c0 from the
        # residual add, even if the intermediate CT pack/unpack disappeared.
        g = peel(parents[i][0], q+11, 'ntt_rows', 'ntt_cols', 'mod_up')
        src = peel(g, 1, 'garner')
        bypass = set()
        if sites[src[0]].op == 'intt_cols':
            c1 = peel(src, q, 'intt_cols', 'intt_rows')
        else:
            # The switch may bypass a surviving producer NTT used elsewhere.
            _require(q == 6 and sites[src[0]].op == 'rescale_last', f'unexpected switch source at {i}')
            c1 = child(child(src, 'ntt_cols'), 'ntt_rows')
            bypass.add(src)
        term = (i, 0)
        for op in ('intt_rows', 'intt_cols', 'mod_down', 'ntt_cols', 'ntt_rows'):
            term = child(term, op)
        _require(len(users[term]) == 1, f'ambiguous Q{q} residual at {term}')
        add, = users[term]
        _require(sites[add].op in ('poly_add', 'pointwise') and sites[add].q == q and len(parents[add]) == 2,
                 f'bad residual add at {add}')
        c0, = (v for v in parents[add] if v != term)
        return cut(q, (c0, c1)) | bypass

    def split_boot(ids):
        # Traverse the encrypted ancestors of each *actual* component cut.
        # A rescale's surviving NTT and pack belong to its producer. The
        # input operands of L0 EmbedP pin the two post-cross Q43 components.
        def selected(op, q):
            found = [i for i in ids if (sites[i].op, sites[i].q) == (op, q)]
            _require(len(found) == 2, f'expected two {op} at width {q}')
            return found

        def reduced(q):
            pair = []
            for i in selected('rescale_basis', q):
                v = i, 0
                if any(sites[k].op == 'ntt_cols' for k in users[v]):
                    v = child(child(v, 'ntt_cols'), 'ntt_rows')
                pair.append(v)
            return cut(q, pair)

        def mark(name, roots):
            todo = [i for i, _ in roots]
            while todo:
                i = todo.pop()
                if i not in ids or i in parts:
                    continue
                parts[i] = name
                todo.extend(k for k, _ in parents[i])

        mark('s2c', reduced(2))
        mark('sse', cut(43, [component(parents[i][0]) for i in selected('embed_p', 54)]))
        mark('c2s', reduced(39))
        for i in ids:
            parts.setdefault(i, 'evalmod')
        switches = Counter(parts[i] for i in ids if sites[i].op == INNER and sites[i].constants[1] == 0)
        _require(switches == dict(s2c=38, sse=2, c2s=38, evalmod=24), f'wrong boot partitions: {switches}')
        _require(all(parts[i] == 'sse' for i in ids if sites[i].op == INNER and
                     plan.slots[sites[i].ports[1][0]]['evk_direction'] == 'cross'), 'misattributed cross switch')
        _require(Counter(sites[i].q for i in ids if sites[i].op == 'embed_p' and parts[i] == 'c2s') ==
                 {54: 2, 53: 2, 52: 2}, 'missing C2S EmbedP')

    entries, first = defaultdict(list), {}
    for i, s in sites.items():
        if s.op == 'rescale_last' and s.q == 23:
            product = component(peel(parents[i][0], 24, 'intt_cols', 'intt_rows'))[0]
            _require(sites[product].op in ('poly_mul', 'pointwise') and sites[product].q == 24,
                     f'expected activation input product at {product}')
            encrypted = [v for v in parents[product] if depth[v[0]] >= 0]
            _require(len(encrypted) == 1 < len(parents[product]), f'expected CT and PT at {product}')
            entries[depth[i]].extend(encrypted)
        if s.op == INNER and s.q in (17, 19) and plan.slots[s.ports[1][0]]['evk_direction'] == GALOIS:
            first.setdefault((depth[i], s.q-11), i)
    _require(set(entries) == set(range(1, 20)) and set(first) ==
             {(n, q) for q, last in ((6, 18), (8, 19)) for n in range(1, last+1)}, 'missing Q6/Q8/Q24 anchors')
    q24 = {n: cut(24, pair) for n, pair in entries.items()}
    rotations = {key: rotation_input(i, key[1]) for key, i in first.items()}
    labels = {}

    def claim(phase, n, roots, previous, skip=()):
        todo, touched, ids = list(roots), set(), set()
        used_skip = False
        while todo:
            v = todo.pop()
            i, _ = v
            if v in previous:
                touched.add(v)
                continue
            # A projection can share CSE'd Q8 preparation with its sibling
            # conv1. Charge such work to Conv exactly once, not to the PS
            # or Boot that happens to run between the two convolutions.
            if skip and (v in skip or labels.get(i) == ('conv', n-1)):
                used_skip = True
                continue
            _require(i is not None, f'unexpected input in {phase} {n}')
            if depth[i] < 0 or i in ids:
                continue
            _require(i not in labels, f'{phase} {n} bypassed its input via {i} ({labels.get(i)})')
            ids.add(i)
            labels[i] = phase, n
            todo.extend(parents[i])
        _require((touched == {SOURCE} or len(touched) >= 2 or any(sites[i].op == 'ct_pack' for i, _ in touched))
                 and used_skip == bool(skip), f'incomplete {phase} {n} input cut')
        _check_stage(plan, phase, n, ids)
        if d3 and phase == 'boot':
            split_boot(ids)

    claim('conv', 0, q24[1], {SOURCE})
    for n in range(1, 20):
        claim('ps', n, rotations[n, 8], q24[n])
        if n <= 18:
            claim('conv', n, rotations[n, 6], rotations[n, 8], rotations[n-1, 8] if n % 2 == 0 else ())
            claim('boot', n, q24[n+1], rotations[n, 6])
    peel(output, 2, 'ct_pack')
    claim('head', 0, {output}, rotations[19, 8])
    # Attribute CSE'd plaintext transforms once by their actual consumers.
    for i in reversed(sites):
        if depth[i] < 0:
            used = {labels[j][0] for j in users[i, 0]}
            _require(used and sites[i].op in ('pt_unpack', 'coeff_to_ntt', 'ntt_cols', 'ntt_rows'),
                     f'unsupported constant-only dispatch at {i}')
            labels[i] = (used.pop() if len(used) == 1 else 'other'), None
            if d3 and labels[i][0] == 'boot':
                consumers = {parts[j] for j in users[i, 0]}
                _require(len(consumers) == 1, 'ambiguous bootstrap constant')
                parts[i] = consumers.pop()
    _require(labels.keys() == sites.keys(), 'unassigned dispatches')
    phases = {i: phase for i, (phase, _) in labels.items()}
    if d3:
        _require(parts.keys() == {i for i in sites if phases[i] == 'boot'} and
                 sum(s.op == 'embed_p' for s in sites.values()) == 108, 'incomplete D3 coverage')
    result = labels if numbered else phases
    return (result, parts) if detail else result


def _join(data, plan):
    """Require a bijection of runtime launches, measured kernels and HDS schedule sites."""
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
                 a['correlation'] not in correlations, 'invalid activity, bounds or correlation')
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
                 a['ordinal'] == str(plan.sites[i].ordinal) and e['name'] == plan.sites[i].name,
                 f'duplicate or mismatched kernel at site {i}')
        kernels[i] = e
    _require(not launches and kernels.keys() == plan.sites.keys(), 'incomplete HDS1 inference coverage')
    _require(len(contexts) == 1, 'expected one CUDA context')
    io = sorted((e['name'], e['args']['purpose'], int(e['args']['bytes'])) for e in copies)
    _require(io == [('D2H', 'Output', plan.output[2]), ('H2D', 'Input', plan.source[2])], 'unexpected GPU transfers')
    return invoke, kernels, copies


def report(trace, plan):
    labels, parts = classify(plan, detail=True)  # release the DAG before decoding a large Perfetto file
    data = read_trace(trace)
    invoke, kernels, copies = _join(data, plan)

    def intervals(events):
        return merge((e['t'], e['t']+e['d']) for e in events)

    def duration(ranges):
        return sum(b-a for a, b in ranges)

    active, io = intervals(kernels.values()), intervals(copies)
    total = duration(active)
    phases, ranges = {}, {}
    for phase in PHASES:
        group = [e for i, e in kernels.items() if labels[i] == phase]
        ranges[phase] = intervals(group)
        ns = duration(ranges[phase])
        phases[phase] = dict(kernels=len(group), kernel_ns=ns, kernel_sum_ns=sum(e['d'] for e in group),
                             kernel_pct=100*ns/total)
    overlap = merge(span for a, b in combinations(ranges.values(), 2) for span in intersection(a, b))
    detail = {}
    if parts:
        for name in BOOT_PARTS:
            group = [kernels[i] for i, part in parts.items() if part == name]
            ns = duration(intervals(group))
            detail[name] = dict(kernels=len(group), kernel_ns=ns, kernel_sum_ns=sum(e['d'] for e in group),
                                kernel_pct=100*ns/total, boot_pct=100*ns/phases['boot']['kernel_ns'])
    return dict(trace=data['file'], bundle_sha256=plan.digest, scheme='resnet20_native_q43p11',
                **(dict(boot_parts=detail, embed_p=108) if parts else {}),
                context_id=CONTEXT, word_bits=plan.width*8, session=invoke['args'], invocation_ns=invoke['d'],
                counts=dict(boot=18, ps=19, convolutions_including_stem_and_projections=21,
                            convolution_maps=25, head_maps=2), phases=phases, kernel_ns=total,
                kernel_sum_ns=sum(e['d'] for e in kernels.values()), phase_overlap_ns=duration(overlap),
                kernels=len(kernels), hds_inference_sites=len(plan.sites), unassigned_kernels=0,
                copies=len(copies), copy_ns=duration(io), copy_kernel_overlap_ns=duration(intersection(io, active)),
                invoke_without_gpu_activity_ns=invoke['d']-duration(merge([*io, *active])))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('trace', type=Path)
    parser.add_argument('bundle', type=Path)
    args = parser.parse_args()
    try:
        result = report(args.trace, _plan(args.bundle))
    except (OSError, AssertionError, ValueError, KeyError, IndexError, TypeError, struct.error) as exc:
        parser.error(f'cannot attribute full trace: {exc or type(exc).__name__}')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
