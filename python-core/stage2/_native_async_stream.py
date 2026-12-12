"""Schedule single-rank physical CUDA launches and parameter loads in Stream SSA."""
from dataclasses import dataclass, field

from ..mlir import ir
from ._native_cuda_kernels import _PERSISTENT
from ._native_hw import cuda_queue_count
from ._native_math import require
from ._native_mlir import _constant, _integer, _op
from ._native_stream import _function


@dataclass(slots=True)
class _Batch:
    first: int                       # global HDS site index (after the init prefix)
    count: int = 0
    read_slots: set = field(default_factory=set)
    loads: list = field(default_factory=list)     # (slot, parameter, replacing) to submit before compute
    waits: list = field(default_factory=list)     # freshly required slots at this compute batch


def _launch(command, target):
    # plan_rank_sites(G=1) expands even ModUp into launches. Fills and
    # collectives in the ranked planner are not dispatches and cannot be elided.
    require(command and command[0] == 'launch', f'unsupported single-rank CUDA command: {command[:1]}')
    _, rank, site = command
    require(rank == 0, 'single-rank Stream schedule requires CUDA rank 0')
    require(site.shared <= target.limits.shared_mem_per_block, 'CUDA launch exceeds shared memory capacity')
    return site


def _batches(groups, init, mappings, target, parameters, caps):
    sites = [(True, _launch(cmd, target), 0, 0) for cmd in init]
    init_order = [('hal.dispatch_range_async', 0, len(sites), 0, 1)] if sites else []
    sizes = {2 + slot: n for slot, n in enumerate(caps)}
    batches, resident = [], {}  # slot -> (parameter, batch containing its last actual read)
    for group, mapping in zip(groups, mappings, strict=True):
        physical = {s: p for p, s in mapping.items()}
        require(len(physical) == len(mapping), 'two parameters assigned to the same slot at one logical site')
        for cmd in group:
            site = _launch(cmd, target)
            slots = set()
            for r, _, off, n in site.bindings:
                if 2 <= r < _PERSISTENT:
                    s = r - 2
                    require(s < len(caps) and s in physical, f'missing CUDA parameter mapping or allocation for slot {s}')
                    p = physical[s]
                    require(0 <= p < len(parameters) and off + n <= parameters[p]['byte_length'] <= caps[s],
                            f'parameter or CUDA binding exceeds slot {s} extent')
                    slots.add(s)
                else:
                    # Only the inference footprint is needed to describe these
                    # views; allocation at runtime uses the actual HDS capacities.
                    sizes[r] = max(sizes.get(r, 0), off + n)

            fresh = sorted(s for s in slots if s not in resident or resident[s][0] != physical[s])
            if fresh or not batches:
                batches.append(_Batch(len(sites)))
            i = len(batches) - 1
            batch = batches[i]
            batch.count += 1
            batch.read_slots.update(slots)
            batch.waits.extend(fresh)
            for s in fresh:
                # As in schedule_async: submit a replacement right after the
                # former occupant's LAST reader, not at the next reader. A free
                # slot can be loaded immediately before its first reader with
                # no compute dependency at all.
                prev = resident.get(s)
                submit = i if prev is None else prev[1] + 1
                batches[submit].loads.append((s, physical[s], prev is not None))
            for s in slots:
                resident[s] = (physical[s], i)
            sites.append((False, site, 0, 0))
    return sites, batches, sizes, init_order


class _Operands:
    """Share physical views and scalar constants across all launches in the host."""
    def __init__(self, owner, sizes):
        self.owner = owner
        self.index, self.i64 = ir.IndexType.get(), ir.IntegerType.get_signless(64)
        self.constants, self.roots, self.views = {}, {}, {}
        types = {kind: ir.Type.parse(f'!stream.resource<{kind}>') for kind in ('persistent', 'transient', 'slot')}
        for r, n in sorted(sizes.items()):
            kind = 'persistent' if r == _PERSISTENT else ('transient' if r < 2 else 'slot')
            root = _op('stream.resource_alloc', results=[types[kind]], **self.extent(r, 0, n)).result
            self.roots[r] = self.views[r, 0, n] = root

    def extent(self, r, off, n):
        return dict(owner_device=self.owner, alloc_id=_integer(r), checked_abs_offset=_integer(off), length=_integer(n))

    def view(self, r, off, n):
        key = r, off, n
        if key not in self.views:
            root = self.roots[r]
            self.views[key] = _op('stream.resource_subview', [root], [root.type], **self.extent(*key)).result
        return self.views[key]

    def scalar(self, ty, n):
        key = ty, n
        if key not in self.constants:
            # HDS stores u64 bits; the MLIR binding accepts a signed int64.
            self.constants[key] = _constant(n if n < 1 << 63 else n - (1 << 64), ty)
        return self.constants[key]

    def dispatch(self, site):
        return [*(self.scalar(self.index, n) for n in (*site.grid, *site.block, site.shared)),
                *(self.view(r, off, n) for r, _, off, n in site.bindings),
                *(self.scalar(self.i64, n) for n in site.constants)]


def _execute(batch, sites, operands, affinity, wait):
    # Populate constants/views in the host and capture each distinct value
    # just once per isolated region, regardless of the number of dispatches.
    calls, captures = [], {}
    for j in range(batch.first, batch.first + batch.count):
        site = sites[j][1]
        args = operands.dispatch(site)
        captures.update(dict.fromkeys(args))
        calls.append((site, args))
    execute = _op('stream.cmd_execute', [wait, *captures], [wait.type], regions=1, affinity=affinity,
                  **{'hefra.first': _integer(batch.first, 32), 'hefra.count': _integer(batch.count, 32),
                     'hefra.read_slots': ir.DenseI32ArrayAttr.get(sorted(batch.read_slots))})
    block = ir.Block.create_at_start(execute.regions[0], [v.type for v in captures])
    local = dict(zip(captures, block.arguments, strict=True))
    with ir.InsertionPoint(block):
        for site, args in calls:
            _op('stream.cmd_dispatch', [local[v] for v in args], entry_point=ir.FlatSymbolRefAttr.get(site.name),
                operandSegmentSizes=ir.DenseI32ArrayAttr.get([1]*7 + [len(site.bindings), len(site.constants)]),
                binding_access=ir.DenseI8ArrayAttr.get(site.access),
                **{'hefra.image': _integer(site.image, 32),
                   'hefra.formats': ir.DenseI8ArrayAttr.get([fmt for _, fmt, _, _ in site.bindings])})
    return execute.result


def scheduled_stream(groups, init, mappings, target, parameters, caps, *, copy_queue=None):
    """Return the scheduled inference module, global HDS sites, and initializer order.

    Called in the active MLIR context/location after rank and slab binding. Only
    the actual launches read slots; a logical group's mapping is not a read set.
    """
    require(target.backend == 'cuda' and target.devices == (target.device,), 'expected a single-rank CUDA target')
    queues = cuda_queue_count(target)
    if copy_queue is None:
        copy_queue = int(queues > 1)
    require(type(copy_queue) is int and 0 <= copy_queue < queues, 'unavailable CUDA copy queue')
    sites, batches, sizes, init_order = _batches(groups, init, mappings, target, parameters, caps)

    module = ir.Module.create()
    with ir.InsertionPoint(module.body):
        host = _function('infer', [], [])
    owner = ir.FlatSymbolRefAttr.get(target.device)
    compute, copy = (ir.Attribute.parse(f'#flow.device_affinity<{owner}, [{q}]>') for q in (0, copy_queue))
    tp = ir.Type.parse('!stream.timepoint')
    with ir.InsertionPoint(ir.Block.create_at_start(host.regions[0])):
        operands = _Operands(owner, sizes)
        start = done = _op('stream.timepoint_immediate', results=[tp]).result
        ready = {}
        for batch in batches:
            for s, p, replacing in batch.loads:
                param = parameters[p]
                span = ir.ArrayAttr.get([_integer(n) for n in (0, param['byte_length'], 0)])
                ready[s] = _op('stream.param_load', [operands.roots[2 + s], done if replacing else start], [tp],
                               scope=ir.StringAttr.get(param['scope']), key=ir.StringAttr.get(param['key']),
                               spans=ir.ArrayAttr.get([span]), copy_affinity=copy, **{'hefra.param': _integer(p, 32)}).result
            waits = [ready[s] for s in batch.waits]
            if done != start or not waits:
                waits.insert(0, done)
            wait = waits[0] if len(waits) == 1 else _op('stream.timepoint_join', waits, [tp]).result
            done = _execute(batch, sites, operands, compute, wait)
        _op('stream.timepoint_await', [done])
        _op('func.return')
    module.operation.verify()
    return module, sites, init_order
