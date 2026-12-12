"""Lower a single-rank physical Stream schedule, without scheduling it again."""
from ..mlir import inspect_attr, ir
from ._native_math import require
from ._native_mlir import _block, _constant, _host, _integer, _new_host_stage, _op


def _nat(attrs, name):
    require(name in attrs and isinstance(attrs[name], ir.IntegerAttr) and int(attrs[name]) >= 0,
            f'expected nonnegative integer {name}')
    return int(attrs[name])


def _command_buffer(execute, device, cb_type, slots):
    """HDS1 owns the launch descriptors (including per-image entry ordinals).

    The one-shot buffer references its immutable global slice; do not invent an
    executable ordinal for a site, or mistake a site index for an entry ordinal.
    """
    a = execute.attributes
    first, count = (_nat(a, k) for k in ('hefra.first', 'hefra.count'))
    require(0 < count <= 262144 - first, 'invalid HDS1 site range')
    body = _block(execute)
    require(len(body.operations) == count, 'site range does not match dispatch count')
    bound_slots = {}
    for arg, outer in zip(body.arguments, execute.operands[1:], strict=True):
        if str(outer.type) == '!stream.resource<slot>':
            require(outer in slots, 'unresolved parameter slot capture')
            bound_slots[arg] = slots[outer]
    reads = set()
    for view in body.operations:
        cmd = view.operation
        require(cmd.name == 'stream.cmd_dispatch', 'expected dispatch-only physical command buffer')
        # Only bindings actually used by this command are reads. Captures may
        # also include geometry, constants and buffers used by other commands.
        access = cmd.attributes['binding_access']
        for operand, rw in zip(cmd.operands[7:7 + len(access)], access, strict=True):
            if operand in bound_slots:
                require(not rw, 'expected read-only parameter slot')
                reads.add(bound_slots[operand])
    k = 'hefra.read_slots'
    require(k in a and isinstance(a[k], ir.DenseI32ArrayAttr) and
            sorted(a[k]) == sorted(reads), 'hefra.read_slots must match actual dispatch slot reads')
    return _op('hal.command_buffer_create', [device], [cb_type], **{k: a[k] for k in
               ('hefra.first', 'hefra.count', 'hefra.read_slots')}).result


def _to_hal(stream, queue_count):
    stream.operation.verify()
    require(len(stream.body.operations) == 1, 'expected one physical schedule function')
    ops = [view.operation for view in _block(_host(stream)).operations]
    require(len(ops) >= 2 and ops[-2].name == 'stream.timepoint_await' and
            ops[-1].name == 'func.return' and not len(ops[-1].operands), 'expected terminal await and bare return')
    # Resolve the device even for a compute-only schedule with no allocated slots.
    owners, queues = set(), {}
    for op in ops:
        if op.name in ('stream.resource_alloc', 'stream.resource_subview'):
            owners.add(op.attributes['owner_device'].value)
        elif op.name in ('stream.cmd_execute', 'stream.param_load'):
            affinity = op.attributes['affinity' if op.name == 'stream.cmd_execute' else 'copy_affinity']
            if affinity not in queues:
                desc = inspect_attr(affinity)
                require(desc and desc['kind'] == 'flow.device_affinity' and len(desc['queues']) == 1,
                        'expected singleton queue affinity')
                q, = desc['queues']
                require(0 <= q < queue_count, 'physical queue index out of range')
                owners.add(desc['device'])
                queues[affinity] = _integer(q, 32)
    require(len(owners) == 1, 'physical schedule must use a single device')

    dev, buf, cb, fence = map(ir.Type.parse, ('!hal.device', '!hal.buffer', '!hal.command_buffer', '!hal.fence'))
    # Make the host ABI explicit: uploads produce the argument; download is the
    # consumer of the returned completion. Neither is an internal host await.
    hal, block = _new_host_stage(stream, [fence], [fence])
    env, slots, roots, immediates = {}, {}, set(), set()
    first_compute = True
    with ir.InsertionPoint(block):
        device = _op('hal.device_get', results=[dev], device_id=ir.FlatSymbolRefAttr.get(owners.pop())).result
        for op in ops[:-2]:
            a = op.attributes
            if op.name == 'stream.resource_alloc':
                r = int(a['alloc_id'])
                require(r not in roots, 'duplicate physical allocation ID')
                roots.add(r)
                is_slot = str(op.result.type) == '!stream.resource<slot>'
                require(r <= 0xffffffff and is_slot == (2 <= r < 0xffffffff), 'invalid physical resource ID')
                if is_slot:
                    require(int(a['checked_abs_offset']) == 0 and int(a['length']) > 0,
                            'invalid physical slot allocation')
                    slots[op.result] = r - 2
                    length = _constant(int(a['length']), ir.IntegerType.get_signless(64))
                    env[op.result] = _op('hal.allocator_allocate', [device, length], [buf],
                                         usage_flags=_integer(7, 32), **{'hefra.resource': a['alloc_id']}).result
            elif op.name == 'stream.resource_subview':
                if op.operands[0] in slots:
                    slots[op.result] = slots[op.operands[0]]
            elif op.name == 'arith.constant':
                pass  # already encoded in the HDS launch descriptor
            elif op.name == 'stream.timepoint_immediate':
                env[op.result] = _op('hal.fence_create', results=[fence]).result
                immediates.add(env[op.result])
            elif op.name == 'stream.param_load':
                dst, wait = op.operands
                require(dst in slots and dst in env, 'parameter loads require a whole allocated slot')
                _nat(a, 'hefra.param')
                require(a['hefra.param'].type == ir.IntegerType.get_signless(32), 'expected i32 parameter ordinal')
                spans = [[int(n) for n in span] for span in a['spans']]
                require(len(spans) == 1 and spans[0][0] == spans[0][2] == 0,
                        'physical load must select one full parameter span')
                env[op.result] = _op('hal.device_queue_param_load', [device, env[dst], env[wait]], [fence],
                                     queue=queues[a['copy_affinity']], **{k: a[k] for k in
                                     ('scope', 'key', 'spans', 'hefra.param')}).result
            elif op.name == 'stream.timepoint_join':
                waits = [env[v] for v in op.operands]
                # Materialize binary joins: HVM1 has two source fence operands.
                if waits:
                    value = waits[0]
                    for other in waits[1:]:
                        value = _op('hal.fence_join', [value, other], [fence]).result
                else:
                    value = _op('hal.fence_create', results=[fence]).result
                    immediates.add(value)
                env[op.result] = value
            elif op.name == 'stream.cmd_execute':
                wait = env[op.operands[0]]
                if first_compute:
                    upload = block.arguments[0]
                    wait = upload if wait in immediates else _op('hal.fence_join', [upload, wait], [fence]).result
                    first_compute = False
                cbv = _command_buffer(op, device, cb, slots)
                _op('hal.command_buffer_finalize', [cbv])
                env[op.result] = _op('hal.device_queue_execute', [device, wait, cbv], [fence],
                                     queue=queues[a['affinity']]).result
            else:
                raise ValueError(f'unsupported physical schedule operation {op.name}')
        _op('func.return', [env[ops[-2].operands[0]]])
    hal.operation.verify()
    return hal


class _Fences:
    """Map live HAL SSA fences to the runtime bank, including in-place last uses."""
    def __init__(self, upload, output):
        self.free = set(range(2, 64))  # 0 = immediate/discard; 1 initially holds the input uploads
        self.output = output
        self.live = {}
        self.bind(upload, 1, {-1: 1})

    def bind(self, value, index, clock):
        uses = sum(1 for _ in value.uses)
        if uses:
            self.live[value] = index, clock, uses

    def consume(self, value):
        i, clock, remaining = self.live[value]
        if remaining == 1:
            del self.live[value]
            if i:
                self.free.add(i)
        else:
            self.live[value] = i, clock, remaining - 1
        return i, clock

    def signal(self, value, clock):
        uses = sum(1 for _ in value.uses)
        if not uses:
            return 0  # no consumer; the submit itself still executes
        if value == self.output:
            require(1 in self.free, 'output fence would clobber a live dependency')
            index = 1
        else:
            require(self.free, 'physical schedule exceeds 64-entry VM fence bank')
            index = min(self.free)
        self.free.remove(index)
        self.live[value] = index, clock, uses
        return index


def _resolve(hal):
    """Interpret only HAL submission order, queue attributes and SSA wait edges.

    A clock has a serial compute lane (-1) and one lane per destination slot.
    We check order *before* advancing a lane; max at a join then describes the
    transitive dependencies without storing every ancestor of every submission.
    """
    block = _block(_host(hal))
    output, = block.operations[-1].operands
    bank = _Fences(block.arguments[0], output)
    writes, last_read, site_queues, commands = {}, {}, {}, []
    compute, last_compute, next_site = 1, None, None
    for view in block.operations:
        op = view.operation
        a = op.attributes
        if op.name == 'hal.fence_create':
            bank.bind(op.result, 0, {})
        elif op.name == 'hal.fence_join':
            (lhs, left), (rhs, right) = map(bank.consume, op.operands)
            clock = dict(left)
            for lane, version in right.items():
                clock[lane] = max(clock.get(lane, 0), version)
            commands.append(('hal.fence_join', bank.signal(op.result, clock), lhs, rhs))
        elif op.name == 'hal.device_queue_param_load':
            _, dst, wait = op.operands
            slot = int(dst.owner.attributes['hefra.resource']) - 2
            w, deps = bank.consume(wait)
            require(deps.get(-1, 0) >= last_read.get(slot, 0), 'slot overwrite does not wait for last reader')
            version = writes.get(slot, 0)
            require(deps.get(slot, 0) >= version, 'slot overwrite does not wait for previous load')
            writes[slot] = version + 1
            signal = bank.signal(op.result, {**deps, slot: version + 1})
            commands.append(('param.load_slot_async_on', 0, int(a['hefra.param']), slot, int(a['queue']), w, signal))
        elif op.name == 'hal.device_queue_execute':
            _, wait, cb = op.operands
            w, deps = bank.consume(wait)
            require(deps.get(-1, 0) == compute, 'compute does not wait for previous compute submission or uploads')
            ca = cb.owner.attributes
            compute += 1
            for slot in ca['hefra.read_slots']:
                require(slot in writes and deps.get(slot, 0) == writes[slot], 'compute does not wait for slot load')
                last_read[slot] = compute
            first, count = int(ca['hefra.first']), int(ca['hefra.count'])
            require(next_site is None or next_site == first, 'noncontiguous physical dispatch ranges')
            next_site = first + count
            site_queues.update(dict.fromkeys(range(first, next_site), int(a['queue'])))
            signal = bank.signal(op.result, {**deps, -1: compute})
            commands.append(('hal.dispatch_range_async', first, count, w, signal))
            last_compute = op.result
        elif op.name == 'func.return':
            require(output == last_compute, 'terminal await must select the final compute result')
            index, deps = bank.consume(output)
            require(index == 1 and all(deps.get(s, 0) == n for s, n in writes.items()),
                    'final compute does not cover outstanding parameter loads')
        else:
            require(op.name in ('hal.device_get', 'arith.constant', 'hal.allocator_allocate',
                                'hal.command_buffer_create', 'hal.command_buffer_finalize'), f'unexpected {op.name}')
    return commands, site_queues


def lower_schedule(stream, *, queue_count):
    """Return verified HAL SSA, asynchronous VM commands and HDS site queue assignments."""
    require(type(queue_count) is int and 1 <= queue_count <= 3, 'invalid physical CUDA queue count')
    hal = _to_hal(stream, queue_count)
    commands, site_queues = _resolve(hal)
    return hal, commands, site_queues
