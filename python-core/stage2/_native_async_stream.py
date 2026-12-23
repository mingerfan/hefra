"""Materialize the physical CUDA schedule as ranked Stream SSA."""
from ..mlir import ir
from . import _hds
from ._native_async_schedule import schedule
from ._native_cuda_kernels import _PERSISTENT
from ._native_hw import cuda_queue_count
from ._native_math import require
from ._native_mlir import _block, _constant, _host, _integer, _op
from ._native_stream import _function, lower_tensor_transfer
from ._native_wire import load_spans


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
    # A native batch starts with an empty, verified cmd_execute skeleton.
    for j in range(first, first + count) if sites is not None else ():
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
    # Each direction is a separate port-major sequence, with no omission
    # of empty shards or deduplication of repeated read operands.
    return [operands[i % len(operands)].view(r, off, size) for spans in (reads, writes)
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


def _init_ranges(init):
    # Slot 1 is private to the initializer; each subsequent chunk waits
    # for the entire previous submission before replacing its signal.
    first = size = 0
    for i, (_, _, site) in enumerate(init):
        cost = _hds.record_bytes(site)
        if i - first == _hds.MAX_ASYNC_RANGE or size + cost > _hds.MAX_BYTES:
            yield ('hal.dispatch_range_async', first, i-first, int(first != 0), 1)
            first, size = i, 0
        size += cost
    if first < len(init):
        yield ('hal.dispatch_range_async', first, len(init)-first, int(first != 0), 1)


def placed_transfer_stream(flow, placements, target):
    """Lower a verified transfer-only Flow region after rank-local allocation.

    This is a physical lowering entry, not the logical RNS planner: callers
    supply the allocated SSA views. Never skip an unsupported producer.
    """
    flow.operation.verify()
    ops = [v.operation for v in _block(_host(flow)).operations]
    require(len(ops) >= 2 and ops[-1].name == 'func.return', 'expected a nonempty Flow transfer program')
    group, records = [], []
    for op in ops[:-1]:
        lower_tensor_transfer(op, placements, target, group, records)
    stream, _, _ = scheduled_stream([group], [], [{}], target, [], [], hcg=records)
    return stream, records


def scheduled_stream(groups, init, mappings, target, parameters, caps, *, copy_queue=None, hcg=(), initialized=None,
                     schedule_policy=None, report=None, dump_dir=None):
    """Emit the actual, post-packing inference program, plus HDS and initializer."""
    require(target.backend == 'cuda' and target.devices and target.devices[0] == target.device, 'expected CUDA ranks')
    queues = cuda_queue_count(target)
    if copy_queue is None:
        copy_queue = int(queues > 1)
    require(type(copy_queue) is int and 0 <= copy_queue < queues, 'unavailable CUDA copy queue')
    batches, terminal, sites, sizes = schedule(groups, init, mappings, target, parameters, caps, hcg,
                                               initialized=initialized, schedule_policy=schedule_policy,
                                               report=report, dump_dir=dump_dir)
    require(len(sites) <= _hds.MAX_SCHEDULE_SITES, 'too many HDS1 schedule sites')
    init_order = list(_init_ranges(init))
    # Reuse the initializer's one signal, including when there are no table
    # kernels. build_vm awaits it before returning; Session then drains and
    # resets the bank. No inference fence depends on an initializer fence.
    for (rank, slot), param in (initialized or {}).items():
        wait = int(bool(init_order))
        if len(target.devices) > 1 and copy_queue == int(queues > 1):
            init_order.append(('param.load_slot_async', rank, param, slot, wait, 1))
        else:
            init_order.append(('param.load_slot_async_on', rank, param, slot, copy_queue, wait, 1))
    from . import _cpp_physical

    def build(dispatches):
        return _stream_module(target, parameters, copy_queue, batches, terminal, dispatches, sizes)

    mode = _cpp_physical.backend()
    if (mode != 'python' and len(target.devices) == 1 and len(sites) - len(init) >= 128 and
            all(task.kind in ('load', 'dispatch') for task in batches)):
        module = _cpp_physical.scheduled(build(None), sites, len(init))
        if mode == 'shadow':
            from ._cpp_fusion import _compare
            _compare('scheduled Stream', build(sites), module)
    else:
        module = build(sites)
    return module, sites, init_order


def _stream_module(target, parameters, copy_queue, batches, terminal, sites, sizes):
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
        joins = {}

        def join(deps):
            waits = tuple(done[d] for d in deps)
            if not waits:
                return start
            if len(waits) == 1:
                return waits[0]
            if waits not in joins:
                joins[waits] = _op('stream.timepoint_join', waits, [tp]).result
            return joins[waits]

        for task in batches:
            r, wait = task.rank, join(task.waits)
            if task.kind == 'load':
                s, p = task.args
                param = parameters[p]
                spans = [ir.ArrayAttr.get([_integer(n) for n in span]) for span in load_spans(param, r)]
                done[task] = _op('stream.param_load', [operands[r].roots[2 + s], wait], [tp],
                                 scope=ir.StringAttr.get(param['scope']), key=ir.StringAttr.get(param['key']),
                                 spans=ir.ArrayAttr.get(spans), copy_affinity=copy[r], **{'hefra.param': _integer(p, 32)}).result
            elif task.kind == 'transfer':
                index, t = task.args
                views = [operands[rank].view(root, off, size) for rank, (root, _, off, size), _ in t.accesses()]
                done[task] = _op('stream.resource_transfer', [*views, wait], [tp], src_affinity=compute[t.src],
                                 dst_affinity=compute[t.dst], route=ir.StringAttr.get(target.transport),
                                 **{'hefra.transfer_id': _integer(index)}).result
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
    return module
