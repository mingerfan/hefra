"""Materialize the physical CUDA schedule as ranked Stream SSA."""
from ..mlir import ir
from ._native_async_schedule import schedule
from ._native_cuda_kernels import _PERSISTENT
from ._native_hw import cuda_queue_count
from ._native_math import require
from ._native_mlir import _constant, _integer, _op
from ._native_stream import _function


class _Operands:
    """Share physical views and scalar constants across launches on one rank."""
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
    first, count = batch.args
    for j in range(first, first + count):
        site = sites[j][1]
        args = operands.dispatch(site)
        captures.update(dict.fromkeys(args))
        calls.append((site, args))
    slots = sorted(batch.slots)
    execute = _op('stream.cmd_execute', [wait, *captures], [wait.type], regions=1, affinity=affinity,
                  **{'hefra.first': _integer(first, 32), 'hefra.count': _integer(count, 32),
                     'hefra.read_slots': ir.DenseI32ArrayAttr.get(slots),
                     'hefra.read_params': ir.DenseI32ArrayAttr.get([batch.slots[s] for s in slots])})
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


def _fill(task, operands, affinity, wait):
    r, off, size, value = task.args
    dst = operands.roots[r]
    execute = _op('stream.cmd_execute', [wait, dst], [wait.type], regions=1, affinity=affinity)
    body = ir.Block.create_at_start(execute.regions[0], [dst.type])
    with ir.InsertionPoint(body):
        _op('stream.cmd_fill', [body.arguments[0]], dst_offset=_integer(off), length=_integer(size), pattern=_integer(value))
    return execute.result


def _ranked_views(operands, reads, writes):
    return [operands[i].view(r, off, size) for spans in (reads, writes)
            for i, (r, _, off, size) in enumerate(spans)]


def _collective(group, operands, target, wait):
    n = len(operands)
    views = _ranked_views(operands, group.sends, group.recvs)
    # HCG/HVM1's group completion covers every sender and receiver. Any
    # result is therefore sufficient, including for reuse of a remote send.
    call = _op('stream.cmd_collective', [*views, *([wait]*n)], [wait.type]*n,
               operandSegmentSizes=ir.DenseI32ArrayAttr.get([n, n, n]),
               op=ir.StringAttr.get(group.name), domain=ir.FlatSymbolRefAttr.get(target.domain_id),
               seq_id=_integer(group.index), **{'hefra.root': _integer(group.root),
               'hefra.elem_format': ir.StringAttr.get(f'canonical_u{8*target.width}_le')})
    return call.results[0]


def scheduled_stream(groups, init, mappings, target, parameters, caps, *, copy_queue=None, hcg=()):
    """Emit the actual, post-packing inference program, plus HDS and initializer."""
    require(target.backend == 'cuda' and target.devices and target.devices[0] == target.device, 'expected CUDA ranks')
    queues = cuda_queue_count(target)
    if copy_queue is None:
        copy_queue = int(queues > 1)
    require(type(copy_queue) is int and 0 <= copy_queue < queues, 'unavailable CUDA copy queue')
    batches, terminal, sites, sizes = schedule(groups, init, mappings, target, parameters, caps, hcg)
    init_order = [('hal.dispatch_range_async', 0, len(init), 0, 1)] if init else []
    module = ir.Module.create()
    tp = ir.Type.parse('!stream.timepoint')
    owners = [ir.FlatSymbolRefAttr.get(name) for name in target.devices]
    # Host input uploads are a real dependency, unlike the immediate
    # timepoint for loading a free slot. Never infer this edge in HAL.
    inputs = [tp]
    with ir.InsertionPoint(module.body):
        host = _function('infer', inputs, [])
    host.attributes['hefra.devices'] = ir.ArrayAttr.get(owners)
    compute, copy = ([ir.Attribute.parse(f'#flow.device_affinity<{owner}, [{q}]>') for owner in owners]
                     for q in (0, copy_queue))
    body = ir.Block.create_at_start(host.regions[0], inputs)
    with ir.InsertionPoint(body):
        operands = [_Operands(owner, size) for owner, size in zip(owners, sizes, strict=True)]
        start = _op('stream.timepoint_immediate', results=[tp]).result
        done = {None: body.arguments[0]}
        joins, positions = {}, {}

        def join(deps):
            waits = tuple(done[d] for d in deps)
            if not waits:
                return start
            if len(waits) == 1:
                return waits[0]
            if waits not in joins:
                inputs = waits
                if len(waits) > 32:
                    # A wide frontier (e.g. fills on 63 empty ranks plus
                    # uploads) can exhaust the 63 usable VM fences before
                    # its join. Reduce prefixes as their producers finish,
                    # without introducing any inter-rank submission waits.
                    if not positions:
                        positions.update((task, i) for i, task in enumerate(batches))
                        positions[None] = -1
                    ordered = sorted(deps, key=positions.get)
                    partials = []
                    while len(ordered) > 32:
                        with ir.InsertionPoint(done[ordered[32]].owner):
                            partials.append(join(ordered[:32]))
                        ordered = ordered[32:]
                    inputs = (*partials, *(done[d] for d in ordered))
                joins[waits] = _op('stream.timepoint_join', inputs, [tp]).result
            return joins[waits]

        for task in batches:
            r, wait = task.rank, join(task.waits)
            if task.kind == 'load':
                s, p = task.args
                param = parameters[p]
                span = ir.ArrayAttr.get([_integer(n) for n in (0, param['byte_length'], 0)])
                done[task] = _op('stream.param_load', [operands[r].roots[2 + s], wait], [tp],
                                 scope=ir.StringAttr.get(param['scope']), key=ir.StringAttr.get(param['key']),
                                 spans=ir.ArrayAttr.get([span]), copy_affinity=copy[r], **{'hefra.param': _integer(p, 32)}).result
            elif task.kind == 'collective':
                done[task] = _collective(task.args[0], operands, target, wait)
            elif task.kind == 'buffer_call':
                index, reads, writes = task.args
                views = _ranked_views(operands, reads, writes)
                done[task] = _op('stream.sync_buffer_call', [*views, wait], [tp], site_id=_integer(index),
                                 operandSegmentSizes=ir.DenseI32ArrayAttr.get([len(reads), len(writes), 1])).result
            elif task.kind == 'fill':
                done[task] = _fill(task, operands[r], compute[r], wait)
            else:
                done[task] = _execute(task, sites, operands[r], compute[r], wait)
        _op('stream.timepoint_await', [join(terminal)])
        _op('func.return')
    module.operation.verify()
    return module, sites, init_order
