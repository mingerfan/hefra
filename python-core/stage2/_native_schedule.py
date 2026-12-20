"""Closed-interval arena allocation and parameter-load dependencies for CPU SSA."""
from collections import defaultdict
from graphlib import CycleError, TopologicalSorter
from heapq import heappop, heappush


def pack(sizes, starts, ends):
    """Byte intervals for already aligned, whole-word SSA buffers. End is inclusive:
    a dispatch cannot alias even a dying RO operand with one of its RW results.
    """
    # Small pointwise bodies are cheaper inline. The native Flow index calls
    # the C++ allocator directly without serializing its interval table.
    if len(sizes) >= 128:
        from . import _cpp_physical
        mode = _cpp_physical.backend()
        if mode != 'python':
            result = _cpp_physical.pack(sizes, starts, ends)
            if mode == 'shadow' and result != _python_pack(sizes, starts, ends):
                raise AssertionError('arena offsets or high-water mark differ from Python')
            return result
    return _python_pack(sizes, starts, ends)


def _python_pack(sizes, starts, ends):
    free, live, offsets = [], [], {}
    high = 0
    for v in sorted(sizes, key=starts.__getitem__):
        t, size = starts[v], sizes[v]
        if size <= 0 or size % 4 or ends[v] < t:
            raise ValueError('invalid arena interval')
        if live and live[0][0] < t:
            while live and live[0][0] < t:
                _, off, n = heappop(live)
                free.append((off, n))
            merged = []
            for off, n in sorted(free):
                if merged and sum(merged[-1]) == off:
                    merged[-1] = (merged[-1][0], merged[-1][1]+n)
                else:
                    merged.append((off, n))
            free = merged
        for i, (off, n) in enumerate(free):
            if size <= n:
                free[i:i+1] = [(off+size, n-size)] if n > size else []
                break
        else:
            off = high
            high += size
        offsets[v] = off
        heappush(live, (ends[v], off, size))
    return offsets, high


def prefetch(readers, num_slots):
    """Topological schedule of (load, parameter) and (dispatch, site) events.

    Assign new load versions round-robin; slot overwrite waits for *all*
    readers of its predecessor. Preserve CPU submission order. This captures
    cycles such as one consumer that needs two versions of a single slot.
    """
    if type(num_slots) is not int or num_slots <= 0:
        raise ValueError('parameter slot count must be positive')
    uses = defaultdict(list)
    for site, params in enumerate(readers):
        for p in dict.fromkeys(params):
            uses[p].append(site)
    graph = TopologicalSorter()
    prev = {}
    for i, (p, sites) in enumerate(uses.items()):
        slot = i % num_slots
        graph.add(('load', p), *(('dispatch', s) for s in prev.get(slot, ())))
        prev[slot] = sites
    for site, params in enumerate(readers):
        pred = [('dispatch', site-1)] if site else []
        graph.add(('dispatch', site), *pred, *(('load', p) for p in params))
    try:
        return tuple(graph.static_order())
    except CycleError as exc:
        raise ValueError('cyclic parameter slot dependencies; increase num_slots') from exc
