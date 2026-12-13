"""Physical CUDA scheduling. Pick completion edges *before* forming HDS ranges.

Compute is FIFO per rank, copies are versioned per (rank, slot), and there is
one ordered communication domain. Only commute work in a collective's local
neighbourhood: no global all-pairs graph or assumption of fresh scratch.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from . import _hds
from ._native_cuda_kernels import _PERSISTENT, _overlap
from ._native_math import require
from ._native_multigpu import _BROADCAST, _GATHER, _GATHER_LIMBS, _REDUCE


@dataclass(eq=False, slots=True)
class Task:
    kind: str
    rank: int
    args: tuple
    slots: dict = field(default_factory=dict)  # actual reads: slot -> parameter ordinal
    waits: tuple = ()                         # None denotes the input uploads


@dataclass(frozen=True, slots=True)
class Collective:
    index: int
    name: str
    root: int
    sends: tuple
    recvs: tuple

    def accesses(self, rank):
        send = self.sends[rank]
        if send[3]:
            yield send, False
        if self.recvs[rank][3]:
            yield self.recvs[rank], True


def collective(index, record, ranks, width):
    """Expand HCG1's implicit byte counts, including the full gathered output."""
    op, root, limbs, n, _, bindings = record
    names = {_BROADCAST: 'broadcast', _GATHER: 'all_gather', _REDUCE: 'all_reduce_mod',
             _GATHER_LIMBS: 'gather_limbs'}
    require(op in names and len(bindings) == ranks and 0 <= root < ranks and limbs > 0 and n > 0,
            'invalid physical collective')
    size = limbs * n * width
    sends, recvs = [], []
    for rank, (src, dst, soff, doff) in enumerate(bindings):
        send = size if op != _BROADCAST or rank == root else 0
        recv = size * ranks if op == _GATHER else size
        if op == _GATHER_LIMBS:
            send = len(range(rank, limbs, ranks)) * n * width
            recv = size if rank == root else 0
        require(src in (0, 1) and dst in (0, 1) and (send or src == soff == 0) and
                (recv or dst == doff == 0), 'invalid collective binding')
        sends.append((src, 0, soff, send))
        recvs.append((dst, 0, doff, recv))
    return Collective(index, names[op], root, tuple(sends), tuple(recvs))


def check_buffer_call(reads, writes, ranks):
    require(len(reads) == len(writes) == ranks, 'buffer call rank count mismatch')
    for src, dst in zip(reads, writes, strict=True):
        for resource, _, off, size in (src, dst):
            require(resource in (0, 1) and off >= 0 and size >= 0 and off + size < 2**63,
                    'invalid buffer call span')
        require(bool(src[3]) == bool(dst[3]), 'inconsistent empty buffer call shards')
        require(not src[3] or not _overlap(src, dst), 'overlapping buffer call input and output')


def _crosses(task, accesses, blocked_slots):
    # Called only within one rank. Slot loads can be rescheduled, but a
    # different occupant of the same physical slot is a version boundary.
    if task.kind != 'launch' or any(s in blocked_slots and blocked_slots[s] != p for s, p in task.slots.items()):
        return False
    site, = task.args
    return not any((write or other_write) and _overlap(binding, other)
                   for binding, write in zip(site.bindings, site.access, strict=True) if binding[0] < 2
                   for other, other_write in accesses)


def _partition(before, after, group, rank):
    """Separate A (must precede C), U (independent), B (must follow C)."""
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
        if i >= 32 or task.kind != 'launch':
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


def _order(windows, boundaries, staged):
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
        independent = []
        for r in range(ranks):
            prior, overlap, windows[i+1][r] = _partition(windows[i][r], windows[i+1][r], group, r)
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


def _prefetch(order):
    """Prefetch immediately after the old version's actual last reader.

    First-use staging can block on the pinned ring: admit preceding compute
    first, but don't strand the load behind a blocking collective or call.
    """
    resident, loads = {}, defaultdict(list)
    for i, task in enumerate(order):
        for slot, param in sorted(task.slots.items()):
            key = task.rank, slot
            prev = resident.get(key)
            if prev is None or prev[0] != param:
                pos = i
                if prev is None:
                    while pos and order[pos-1].kind in ('collective', 'buffer_call'):
                        pos -= 1
                else:
                    pos = prev[1] + 1
                load = Task('load', task.rank, (slot, param), waits=() if prev is None else (order[prev[1]],))
                loads[pos].append(load)
                task.waits += (load,)
            resident[key] = param, i
    return [node for i, task in enumerate(order) for node in (*loads[i], task)]


def schedule(groups, init, mappings, target, parameters, caps, hcg):
    """Return physical submissions, terminals, HDS sites and per-rank extents."""
    ranks = len(target.devices)
    sizes = [{s+2: size for s, size in enumerate(caps)} for _ in range(ranks)]
    sites, windows, boundaries = [], [[[] for _ in range(ranks)]], []
    collectives = calls = 0

    def check(rank, site):
        require(0 <= rank < ranks, f'expected CUDA rank 0..{ranks-1}')
        require(site.shared <= target.limits.shared_mem_per_block, 'CUDA launch exceeds shared memory capacity')

    def extent(rank, binding):
        r, _, off, n = binding
        sizes[rank][r] = max(sizes[rank].get(r, 0), off+n)

    for op, rank, site in init:
        require(op == 'launch', 'expected initialization launch')
        check(rank, site)
        sites.append((True, site, rank, 0))
    for group, mapping in zip(groups, mappings, strict=True):
        physical = {s: p for p, s in mapping.items()}
        require(len(physical) == len(mapping), 'two parameters assigned to the same slot at one logical site')
        for op, rank, *args in group:
            require(op in ('launch', 'buffer_call') or ranks > 1 and op in ('collective', 'fill'),
                    f'unsupported CUDA command: {op}')
            if op in ('collective', 'buffer_call'):
                index = rank  # site or HCG ordinal, NOT a rank
                if op == 'collective':
                    require(index == collectives < len(hcg), 'missing or out-of-order HCG group')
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
                for r in range(ranks):
                    extent(r, reads[r])
                    extent(r, writes[r])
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
                        require(0 <= p < len(parameters) and off + n <= parameters[p]['byte_length'] <= caps[s],
                                f'parameter or CUDA binding exceeds slot {s} extent')
                        task.slots[s] = p
                    else:
                        extent(rank, binding)
            windows[-1][rank].append(task)
    require(collectives == len(hcg), 'unsubmitted HCG groups')
    order, terminal = _order(windows, boundaries, bool(hcg) and target.transport == 'host_staged')
    order = _prefetch(order)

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
                    first = prev.args[0]
                    size += batch_bytes
                    task.waits = prev.waits
                    task.slots.update(prev.slots)
                    batches.pop()
            batch_bytes = size
            task.kind, task.args = 'dispatch', (first, len(sites)-first)
        batches.append(task)
    return batches, terminal, sites, sizes
