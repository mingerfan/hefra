"""Physical CUDA scheduling. Pick completion edges *before* forming HDS ranges.

Compute is FIFO per rank, copies are versioned per (rank, slot), and there is
one ordered communication domain. Only commute work in a collective's local
neighbourhood: no global all-pairs graph or assumption of fresh scratch.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace

from . import _hds
from ._native_cuda_kernels import _PERSISTENT, _overlap, _sub
from ._native_math import require
from ._native_wire import slot_size
from ._native_communication import Transfer, TransferHazards, check_links, collective
from ._schedule_policy import record_schedule, validate_order, validate_policy


@dataclass(eq=False, slots=True)
class Task:
    kind: str
    rank: int
    args: tuple
    slots: dict = field(default_factory=dict)  # actual reads: slot -> parameter ordinal
    waits: tuple = ()                         # None denotes the input uploads


def check_buffer_segments(nreads, nwrites, ranks):
    require(1 <= ranks <= 64 and all(ranks <= n <= 256*ranks and n % ranks == 0 for n in (nreads, nwrites)),
            'buffer call port or rank count mismatch')


def check_buffer_call(reads, writes, ranks):
    """Check two independent [port][rank] segments of arena-0 views."""
    check_buffer_segments(len(reads), len(writes), ranks)
    intervals = [[] for _ in range(ranks)]
    for write, spans in enumerate((reads, writes)):
        for i, (resource, _, off, size) in enumerate(spans):
            require(resource == 0 and off >= 0 and size >= 0 and off + size < 2**63, 'invalid buffer call span')
            rank = i % ranks
            # Each nonempty cyclic basis has a nonempty prefix of ranks.
            # Different ports need not have the same prefix length.
            if not size:
                require(rank > 0, 'empty first buffer call shard')
                continue
            require(rank == 0 or spans[i-1][3] > 0, 'inconsistent empty buffer call shards')
            intervals[rank].append((off, off + size, write))
    # Sweep each arena once. Repeated or overlapping reads are legal; a
    # write must avoid every read and every other write, even if unused.
    for local in intervals:
        end = write_end = 0
        for off, stop, write in sorted(local):
            require(off >= (end if write else write_end), 'overlapping buffer call spans')
            end = max(end, stop)
            if write:
                write_end = stop


def _crosses(task, accesses, blocked_slots):
    # Called only within one rank. Slot loads can be rescheduled, but a
    # different occupant of the same physical slot is a version boundary.
    if task.kind != 'launch' or any(s in blocked_slots and blocked_slots[s] != p for s, p in task.slots.items()):
        return False
    site, = task.args
    return not any((write or other_write) and _overlap(binding, other)
                   for binding, write in zip(site.bindings, site.access, strict=True) if binding[0] < 2
                   for other, other_write in accesses)


def _partition(before, after, group, rank, lookahead=32):
    """Separate A (must precede C), U (independent), B (must follow C)."""
    if not lookahead:
        return before, [], after
    blocked = list(group.accesses(rank))
    split = len(before)
    while split and _crosses(before[split-1], blocked, {}):
        split -= 1
    independent = before[split:]
    # A receiver B may occur before U in program order. To move U across B
    # it must commute with B as well as C (including partially aliased views).
    # Bound lookahead to keep scans linear even for long compute-only runs.
    keep, slots = [], {}
    for i, task in enumerate(after):
        if i >= lookahead or task.kind != 'launch':
            keep.extend(after[i:])
            break
        if _crosses(task, blocked, slots):
            independent.append(task)
        else:
            keep.append(task)
            site, = task.args
            blocked.extend((b, w) for b, w in zip(site.bindings, site.access, strict=True) if b[0] < 2)
            for s, p in task.slots.items():
                if s in slots and slots[s] != p:
                    slots[s] = None
                else:
                    slots[s] = p
    return before[:split], independent, keep


def _order(windows, boundaries, staged, policy, report):
    """Fork at collectives and join all rank tails at each synchronous call."""
    ranks = len(windows[0])
    tails = [(None,)] * ranks
    order = []
    # Keep 8192 as a soft compaction threshold, independent of HVM1 capacity.
    # Approximate two ranges, their immediates and two joins per rank, plus
    # the collective. Share the A and U frontiers, never serialize U with C.
    compact = sum(t.kind == 'collective' for t in boundaries) * (6*ranks + 2) > 8192

    def issue(rank, work):
        for task in work:
            task.waits = tails[rank]
            tails[rank] = (task,)
            order.append(task)

    def frontier():
        return tuple(dict.fromkeys(dep for lane in tails for dep in lane))

    for i, boundary in enumerate(boundaries):
        if boundary.kind == 'transfer':
            # Do not move compute across a transfer. Its actual producer and
            # consumer waits are added after choosing collective fork order.
            for r, work in enumerate(windows[i]):
                issue(r, work)
            order.append(boundary)
            continue
        if boundary.kind == 'buffer_call':
            # Close both sides of every collective fork, including remote
            # readers of reused arena bytes and fills on empty ranks. Slot
            # prefetch runs independently and is not part of this frontier.
            for r, work in enumerate(windows[i]):
                issue(r, work)
            boundary.waits = frontier()
            order.append(boundary)
            tails = [(boundary,)] * ranks
            continue
        comm = boundary
        group, = comm.args
        limit = (policy.get('collective_lookahead', 32)
                 if policy.get('collective_index', group.index) == group.index else 32)
        independent = []
        for r in range(ranks):
            before, after = windows[i][r], windows[i+1][r]
            prior, overlap, windows[i+1][r] = _partition(before, after, group, r, limit)
            if report is not None and limit != 32:
                _, default, _ = _partition(before, after, group, r)
                if default != overlap:
                    report['changed_forks'] += 1
                    if len(report['changes']) < 12:
                        delta = set(default) ^ set(overlap)
                        report['changes'].append(dict(hcg=group.index, rank=r,
                            overlap_before=len(default), overlap_after=len(overlap),
                            changed_kernels=[t.args[0].name for t in default + overlap if t in delta][:6]))
            issue(r, prior)
            independent.append(overlap)
        comm.waits = frontier()
        # P2P can return before U is submitted. A staged collective blocks
        # the host, so admit U first but retain the very same producer waits.
        if not staged:
            order.append(comm)
        if compact:
            tails = [comm.waits] * ranks
        for r, work in enumerate(independent):
            issue(r, work)
            tails[r] = (*tails[r], comm) if work else (comm,)
        if compact:
            overlap = tuple(t[0] for t in tails if len(t) == 2)
            tails = [(*overlap, comm)] * ranks
        if staged:
            order.append(comm)
    for r, work in enumerate(windows[-1]):
        issue(r, work)
    return order, frontier()


def _transfer_edges(order, terminal, records):
    """Augment the compute/collective order without advancing the domain tail."""
    hazards = TransferHazards(records)
    if not hazards.cuts:
        return terminal
    # Compute, full-domain and per-destination transfer lanes are each FIFO.
    # A wait already covered by an earlier submission on this lane is redundant.
    tails, seen, barrier = {}, defaultdict(dict), None
    for v, task in enumerate(order, 1):
        remote = task.kind == 'transfer'
        if task.kind == 'buffer_call':
            task.waits = tuple(dict.fromkeys((*task.waits, *tails.values())))
            tails.clear()
            hazards.cells.clear()
            barrier = task
            continue
        if remote:
            _, t = task.args
            lane = ('transfer', t.dst)
            task.waits = (tails.get(t.dst, barrier),)
            tails[t.dst] = task
            accesses = t.accesses()
        elif task.kind == 'collective':
            group, = task.args
            lane = -2
            accesses = ((r, b, w) for r in range(len(group.sends)) for b, w in group.accesses(r))
        elif task.kind == 'fill':
            root, off, size, _ = task.args
            lane = task.rank
            accesses = [(lane, (root, 0, off, size), True)]
        else:
            site, = task.args
            lane = task.rank
            accesses = ((lane, b, w) for b, w in zip(site.bindings, site.access, strict=True) if b[0] < 2)
        for other, dep in hazards.record(accesses, lane, v, transfer=remote).items():
            if dep > seen[lane].get(other, 0):
                seen[lane][other] = dep
                task.waits += (order[dep-1],)
    return _minimal_waits(order, tuple(dict.fromkeys((*terminal, *tails.values()))))


def _minimal_waits(order, terminal):
    """Remove dominated edges before counting exported signals for HDS batching.

    Each ordered lane contributes one scalar clock. Keep only clocks that
    still have consumers; never materialize the transitive set of tasks.
    Parameter loads have separate version edges and are inserted afterwards.
    """
    uses = Counter(dep for t in order for dep in t.waits)
    uses.update(terminal)
    live = {None: (-1, 1, {-1: 1})}

    def reduce(waits):
        keep, merged = [], {}
        for dep in waits:
            lane, v, clock = live[dep]
            if not any(other != dep and live[other][2].get(lane, 0) >= v for other in waits):
                keep.append(dep)
                for key, version in clock.items():
                    merged[key] = max(merged.get(key, 0), version)
        for dep in waits:
            uses[dep] -= 1
            if not uses[dep]:
                del live[dep]
        return tuple(keep), merged

    for v, task in enumerate(order, 1):
        task.waits, clock = reduce(task.waits)
        lane = task.rank if task.kind in ('launch', 'fill') else (task.kind, task.rank)
        clock[lane] = v
        live[task] = lane, v, clock
    return reduce(terminal)[0]


def _prefetch(order, initialized, distance=None, report=None):
    """Prefetch immediately after the old version's actual last reader.

    First-use staging can block on the pinned ring: admit preceding compute
    first, but don't strand the load behind a blocking collective or call.
    """
    resident, loads = {}, defaultdict(list)
    for i, task in enumerate(order):
        for slot, param in sorted(task.slots.items()):
            key = task.rank, slot
            if key in initialized:
                require(initialized[key] == param, 'overwrite of an initialized parameter slot')
                continue
            prev = resident.get(key)
            if prev is None or prev[0] != param:
                pos = i
                if prev is None:
                    while pos and order[pos-1].kind in ('collective', 'transfer', 'buffer_call'):
                        pos -= 1
                else:
                    pos = prev[1] + 1
                if distance is not None and pos < i - distance:
                    if report is not None:
                        report['moved_loads'] += 1
                        if len(report['changes']) < 12:
                            report['changes'].append(dict(rank=task.rank, slot=slot, parameter=param,
                                before=pos, after=i-distance, reader=i,
                                last_reader=prev[1] if prev is not None else None))
                    pos = i - distance
                load = Task('load', task.rank, (slot, param), waits=() if prev is None else (order[prev[1]],))
                loads[pos].append(load)
                task.waits += (load,)
            resident[key] = param, i
    return [node for i, task in enumerate(order) for node in (*loads[i], task)]


def _resident_pt_views(groups, mappings, initialized):
    """Resolve optional single-rank reads after slab packing AND auto placement.

    The fallback copy went through parameter_uses, bind_parameters and any
    rebind. Its first operand is the exact typed logical slice, not the raw
    mount. Forward only initializer-owned versions, so the new simultaneous
    reads need no streaming lanes and cannot change any eviction decision.

    Closed logical intervals make a whole arena span unique until its final
    reader group. A static Flow expansion can read it in several launches;
    replace every occurrence but retire it only once per group, before reuse.
    """
    live = {}
    for group, mapping in zip(groups, mappings, strict=True):
        if len(group) == 1 and group[0][0] == 'launch' and group[0][2].pt_readers:
            _, rank, copy = group[0]
            src, _, dst = copy.bindings
            slot = src[0] - 2
            param = initialized.get((rank, slot))
            if param is not None and mapping.get(param) == slot:
                require(rank == 0 and copy.pt_readers > 0 and copy.access == (0, 0, 1) and
                        2 <= src[0] < _PERSISTENT and dst[0] == 0 and dst not in live and
                        src[1] == dst[1] and src[3] == dst[3], 'invalid resident plaintext copy')
                live[dst] = src, param, copy.pt_readers
                yield (), {}
                continue
        if not live:
            yield group, mapping
            continue
        readers, commands = set(), []
        selected = mapping.copy()
        for cmd in group:
            if cmd[0] != 'launch':
                commands.append(cmd)
                continue
            _, rank, site = cmd
            bindings = None
            for j, span in enumerate(site.bindings):
                # Suffix INTT and prefix correction share one typed capture.
                # Use its exact parent, never infer identity by containment.
                parent = site.first_read_parent if j == 0 and site.first_read_parent is not None else span
                if parent not in live:
                    continue
                src, p, _ = live[parent]
                if parent != span:
                    delta = span[2] - parent[2]
                    require(_sub(parent, delta, span[3]) == span, 'invalid sliced plaintext reader')
                    src = _sub(src, delta, span[3])
                slot = src[0] - 2
                require(not site.access[j] and src[2] % site.aligns[j] == 0 and selected.get(p, slot) == slot,
                        'invalid resident plaintext reader')
                selected[p] = slot
                if bindings is None:
                    bindings = list(site.bindings)
                bindings[j] = src
                readers.add(parent)
            if bindings is not None:
                cmd = ('launch', rank, replace(site, bindings=tuple(bindings)))
            commands.append(cmd)
        for span in readers:
            src, p, remaining = live.pop(span)
            if remaining > 1:
                live[span] = src, p, remaining - 1
        yield commands, selected
    require(not live, 'missing resident plaintext readers')


def schedule(groups, init, mappings, target, parameters, caps, hcg, *, initialized=None,
             schedule_policy=None, report=None, dump_dir=None):
    """Return physical submissions, terminals, HDS sites and per-rank extents."""
    ranks = len(target.devices)
    policy = validate_policy(schedule_policy)
    if 'collective_index' in policy:
        idx = policy['collective_index']
        require(idx < len(hcg) and not isinstance(hcg[idx], Transfer),
                f'schedule_policy.collective_index {idx} is not a collective')
    if report is not None:
        report.update(policy=policy, moved_loads=0, changed_forks=0, split_batches=0, changes=[])
    check_links(target, hcg)
    sizes = [{s+2: size for s, size in enumerate(caps)} for _ in range(ranks)]
    sites, windows, boundaries = [], [[[] for _ in range(ranks)]], []
    collectives = calls = 0

    def check(rank, site):
        require(type(rank) is int and 0 <= rank < ranks, f'expected CUDA rank 0..{ranks-1}, got {rank}')
        require(site.shared <= target.limits.shared_mem_per_block, 'CUDA launch exceeds shared memory capacity')

    def extent(rank, binding):
        r, _, off, n = binding
        sizes[rank][r] = max(sizes[rank].get(r, 0), off+n)

    for op, rank, site in init:
        require(op == 'launch', 'expected initialization launch')
        check(rank, site)
        sites.append((True, site, rank, 0))
    rows = (_resident_pt_views(groups, mappings, initialized) if ranks == 1 and initialized
            else zip(groups, mappings, strict=True))
    for group, mapping in rows:
        physical = {s: p for p, s in mapping.items()}
        require(len(physical) == len(mapping), 'two parameters assigned to the same slot at one logical site')
        for op, rank, *args in group:
            require(op in ('launch', 'buffer_call') or ranks > 1 and op in ('collective', 'transfer', 'fill'),
                    f'unsupported CUDA command: {op}')
            if op in ('collective', 'transfer', 'buffer_call'):
                index = rank  # site or HCG ordinal, NOT a rank
                if op != 'buffer_call':
                    require(index == collectives < len(hcg), 'missing or out-of-order HCG group')
                    if op == 'transfer':
                        t = hcg[index]
                        require(isinstance(t, Transfer), 'expected transfer HCG record')
                        t.check(ranks, target.width)
                        extent(t.src, t.send)
                        extent(t.dst, t.recv)
                        boundaries.append(Task(op, t.dst, (index, t)))
                        windows.append([[] for _ in range(ranks)])
                        collectives += 1
                        continue
                    c = collective(index, hcg[index], ranks, target.width)
                    collectives += 1
                    reads, writes = c.sends, c.recvs
                    boundaries.append(Task(op, -1, (c,)))
                else:
                    require(type(index) is int and index == calls, 'missing or out-of-order buffer call site')
                    reads, writes = args
                    check_buffer_call(reads, writes, ranks)
                    calls += 1
                    boundaries.append(Task(op, -1, (index, reads, writes)))
                for spans in (reads, writes):
                    for i, span in enumerate(spans):
                        extent(i % ranks, span)
                windows.append([[] for _ in range(ranks)])
                continue
            task = Task(op, rank, tuple(args))
            if op == 'fill':
                r, off, n, value = args
                require(0 <= rank < ranks and r in (0, 1) and off >= 0 and n > 0 and value == 0, 'invalid rank fill')
                extent(rank, (r, 0, off, n))
            else:
                site, = args
                check(rank, site)
                for binding in site.bindings:
                    r, _, off, n = binding
                    if 2 <= r < _PERSISTENT:
                        s = r-2
                        require(s < len(caps) and s in physical, f'missing CUDA parameter mapping or allocation for slot {s}')
                        p = physical[s]
                        require(0 <= p < len(parameters) and
                                off + n <= slot_size(parameters[p], rank) <= slot_size(parameters[p]) <= caps[s],
                                f'parameter or CUDA binding exceeds slot {s} extent')
                        task.slots[s] = p
                    else:
                        extent(rank, binding)
            windows[-1][rank].append(task)
    require(collectives == len(hcg), 'unsubmitted HCG groups')
    order, terminal = _order(windows, boundaries, bool(hcg) and target.transport == 'host_staged', policy, report)
    terminal = _transfer_edges(order, terminal, hcg)
    order = _prefetch(order, initialized or {}, policy.get('prefetch_distance'), report)
    if policy:
        validate_order(order, terminal, ranks, initialized or {})

    # A batch can consume a single-use FIFO edge, never an exported signal
    # or a new wait. Assign immutable site numbers only in this final order.
    uses = Counter(dep for task in order for dep in task.waits)
    uses.update(terminal)
    batches = []
    batch_bytes = 0
    for task in order:
        if task.kind == 'launch':
            first = len(sites)
            sites.append((False, task.args[0], task.rank, 0))
            size = _hds.record_bytes(task.args[0])
            if batches:
                prev = batches[-1]
                # At either recording limit leave the FIFO edge in SSA, so
                # the next batch waits on the preceding batch's completion.
                if (prev.kind == 'dispatch' and task.rank == prev.rank and task.waits == (prev,)
                        and uses[prev] == 1 and prev.args[1] < _hds.MAX_ASYNC_RANGE
                        and batch_bytes + size <= _hds.MAX_BYTES):
                    if prev.args[1] < policy.get('batch_limit', _hds.MAX_ASYNC_RANGE):
                        first = prev.args[0]
                        size += batch_bytes
                        task.waits = prev.waits
                        task.slots.update(prev.slots)
                        batches.pop()
                    elif report is not None:
                        report['split_batches'] += 1
                        if len(report['changes']) < 12:
                            report['changes'].append(dict(rank=task.rank, new_dispatch=first,
                                                         waits_for=prev.args[0], kernel=task.args[0].name))
            batch_bytes = size
            task.kind, task.args = 'dispatch', (first, len(sites)-first)
        batches.append(task)
    if report is not None:
        record_schedule(batches, terminal, sites, report, dump_dir)
        effects = {'prefetch_distance': 'moved_loads', 'batch_limit': 'split_batches',
                   'collective_lookahead': 'changed_forks', 'pair_gathers': 'regrouped_sources'}
        report['inactive'] = {k: 'no eligible change to this plan' for k, count in effects.items()
                              if k in policy and not report.get(count)}
    return batches, terminal, sites, sizes
