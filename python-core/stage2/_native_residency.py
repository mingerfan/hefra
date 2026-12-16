"""Offline placement of immutable CUDA parameters, after packing and rank expansion."""
from collections import Counter
from dataclasses import replace

from ._native_cuda_kernels import _PERSISTENT, slot_schedule
from ._native_math import require
from ._native_wire import slot_size


MAX_SLOTS = 4096  # PLAN_META resources.slot_bytes


def check_slots(caps, num_slots, budget):
    require(num_slots is None or type(num_slots) is int and num_slots >= 1, 'slot count must be positive')
    limit = min(MAX_SLOTS, num_slots or MAX_SLOTS)
    require(len(caps) <= limit, f'CUDA parameters require {len(caps)} slots, exceeding slot budget {limit}')
    require(sum(caps) <= budget,
            f'CUDA parameters require {sum(caps)} bytes per rank, exceeding parameter budget {budget}')


def auto_slots(readers, parameters, num_slots, budget):
    """Keep frequently used mounts and reserve legal streaming lanes first.

    For a given resident set, sort each site's remaining reads largest first.
    The column maxima are the minimum possible slot capacities: the j-th
    largest concurrent read needs at least j slots that can hold it. This
    handles a large key and small weights without charging every lane for
    the largest parameter. With unary reads we can use independent EVK
    and plaintext lanes, or ping-pong buffers for a shared pool.
    """
    check_slots([], num_slots, budget)
    limit = min(MAX_SLOTS, num_slots or MAX_SLOTS)
    sizes = [slot_size(p) for p in parameters]
    frequency = Counter(p for row in readers for p in row)
    if len(frequency) <= limit and sum(sizes[p] for p in frequency) <= budget:
        return None  # use the existing dedicated layout, including v2 slot order

    def by_size(row):
        return sorted(row, key=lambda p: (-sizes[p], p))

    patterns = {tuple(by_size(row)) for row in readers if row}
    pools = []
    if max(map(len, patterns)) == 1:
        # Hundreds of subviews of a packed slab can share a single upload.
        # Count runs in each streaming lane, not individual kernel reads.
        keys = {p for p in frequency if parameters[p].get('scope') == 'evk'}
        plain = frequency.keys() - keys
        if (keys and plain and limit >= 3 and
                max(sizes[p] for p in keys) + max(sizes[p] for p in plain) <= budget):
            pools = [keys, plain]
        last, frequency = {}, Counter()
        for row in readers:
            for p in row:
                lane = bool(pools) and p in keys
                if last.get(lane) != p:
                    frequency[p] += 1
                    last[lane] = p
    hot = sorted(frequency, key=lambda p: (-frequency[p], -sizes[p], p))

    def lanes(fixed):
        if pools:
            return [max(sizes[p] for p in remaining) for pool in pools if (remaining := pool - fixed)]
        caps = []
        for row in patterns:
            for j, p in enumerate(p for p in row if p not in fixed):
                if j == len(caps):
                    caps.append(sizes[p])
                else:
                    caps[j] = max(caps[j], sizes[p])
        return caps

    stream = lanes(set())
    check_slots(stream, limit, budget)  # even a completely streamed plan must fit
    # For unary sites, prefer two alternating lanes if at least the hottest
    # mount can still be retained. The absolute minimum remains one lane.
    ping_pong = (len(stream) == 1 and limit >= 3 and len(hot) >= 3 and
                 sizes[hot[0]] + 2 * max(sizes[p] for p in hot[1:]) <= budget)
    # Adding a dedicated slot cannot decrease the total minimum: that slot
    # could itself serve as a streaming lane. Binary search the hot prefix.
    lo, hi = 0, min(limit, len(hot))
    while lo < hi:
        count = (lo + hi + 1) // 2
        prefix = hot[:count]
        need = lanes(set(prefix))
        if count + len(need) <= limit and sum(sizes[p] for p in prefix) + sum(need) <= budget:
            lo, stream = count, need
        else:
            hi = count - 1
    keep = hot[:lo]
    available = budget - sum(sizes[p] for p in keep) - sum(stream)
    if ping_pong:
        # Removing the last hot mount also changes the maximum streamed
        # size, so use the actual remaining peak, not a global maximum.
        while len(keep) > 1 and (len(keep) + 2 > limit or stream[0] > available):
            released = sizes[keep.pop()]
            available += released + stream[0] - max(stream[0], released)
            stream[0] = max(stream[0], released)
        stream *= 2
        available -= stream[0]
    # A large next key can fail while smaller entries still fit the slack.
    for p in hot[len(keep):]:
        if len(keep) + len(stream) < limit and sizes[p] <= available:
            keep.append(p)
            available -= sizes[p]
    fixed = {p: i for i, p in enumerate(keep)}
    if pools:
        caps, assignment = [sizes[p] for p in keep], fixed.copy()
        for pool in pools:
            pending = pool - fixed.keys()
            if not pending:
                continue
            slot = len(caps)
            caps.append(max(sizes[p] for p in pending))
            assignment.update(dict.fromkeys(pending, slot))
            if len(pending) == 1:  # a single possible occupant never needs replacing
                p, = pending
                fixed[p] = slot
        return [{p: assignment[p] for p in row} for row in readers], caps, fixed
    remaining = [tuple(p for p in row if p not in fixed) for row in readers]
    if len(stream) == 2 and stream[0] == stream[1]:
        _, dynamic, stream = slot_schedule(remaining, parameters, 2)
    else:
        dynamic = [{p: j for j, p in enumerate(by_size(row))} for row in remaining]
    mappings = [{p: fixed[p] if p in fixed else len(fixed) + slots[p] for p in row}
                for row, slots in zip(readers, dynamic, strict=True)]
    return mappings, [sizes[p] for p in keep] + stream, fixed


def rebind(site, old, new):
    """Relocate only the parameter roots. Slab offsets and EVK indexing are fixed."""
    if old == new:
        return site
    roots = {slot+2: new[p]+2 for p, slot in old.items()}
    return replace(site, bindings=tuple((roots.get(r, r), fmt, off, n) for r, fmt, off, n in site.bindings))


def initialized_slots(groups, mappings, permanent):
    """Recover the actual (rank, slot) readers, including fused/slab launches.

    A logical site can disappear during expansion. Do not upload a parameter
    to idle ranks or assume that every rank reads every packed parameter.
    """
    initialized = {}
    for group, mapping in zip(groups, mappings, strict=True):
        if not mapping:
            continue
        physical = {s: p for p, s in mapping.items()}
        for op, rank, *args in group:
            if op != 'launch':
                continue
            for resource, *_ in args[0].bindings:
                if 2 <= resource < _PERSISTENT:
                    slot = resource - 2
                    param = physical[slot]
                    if param in permanent:
                        require(initialized.setdefault((rank, slot), param) == param,
                                'overlapping resident parameters')
    return initialized
