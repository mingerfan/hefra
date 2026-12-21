"""Lower physical Stream SSA to HAL and resolve its edges, without rescheduling."""
from collections import defaultdict
import heapq

from ..mlir import inspect_attr, ir
from . import _hds
from ._native_async_schedule import check_buffer_call, check_buffer_segments
from ._native_communication import Collective, Transfer, TransferHazards, check_links, collective
from ._native_cuda_kernels import _overlap
from ._native_math import require
from ._native_mlir import _block, _constant, _host, _integer, _new_host_stage, _number, _op
from ._native_wire import FENCE_SLOTS


def _nat(attrs, name):
    require(name in attrs and isinstance(attrs[name], ir.IntegerAttr) and int(attrs[name]) >= 0,
            f'expected nonnegative integer {name}')
    return int(attrs[name])


def _buffer_segments(op, ranks):
    reads, writes, waits = op.attributes['operandSegmentSizes']
    check_buffer_segments(reads, writes, ranks)
    require(waits == 1 and reads + writes + 1 == len(op.operands), 'invalid buffer call segments')
    return reads, writes


def _command_buffer(execute, device, cb_type, slots, env, scalar, *, checked=False):
    """HDS1 owns dispatch descriptors. Fills instead carry their actual HAL operands."""
    a = execute.attributes
    body = _block(execute)
    is_fill = len(body.operations) == 1 and body.operations[0].operation.name == 'stream.cmd_fill'
    if is_fill or not checked:
        captures = dict(zip(body.arguments, execute.operands[1:], strict=True))
    if is_fill:
        fill = body.operations[0].operation
        dst = captures[fill.operands[0]]
        require(dst.owner.name == 'stream.resource_alloc', 'fill requires a physical allocation')
        cb = _op('hal.command_buffer_create', [device], [cb_type]).result
        _op('hal.command_buffer_fill', [cb, env[dst], *(scalar(int(fill.attributes[k]))
                                       for k in ('dst_offset', 'length', 'pattern'))])
        return cb
    first, count = (_nat(a, k) for k in ('hefra.first', 'hefra.count'))
    require(0 < count <= min(_hds.MAX_ASYNC_RANGE, _hds.MAX_SCHEDULE_SITES - first), 'invalid HDS1 site range')
    require(len(body.operations) == count, 'site range does not match dispatch count')
    fields = ('hefra.first', 'hefra.count', 'hefra.read_slots', 'hefra.read_params')
    if not checked:
        _check_dispatches(body, captures, slots, a)
    return _op('hal.command_buffer_create', [device], [cb_type], **{k: a[k] for k in fields if k in a}).result


def _check_dispatches(body, captures, slots, a):
    reads = set()
    for view in body.operations:
        cmd = view.operation
        require(cmd.name == 'stream.cmd_dispatch', 'expected dispatch-only physical command buffer')
        access = cmd.attributes['binding_access']
        for operand, rw in zip(cmd.operands[7:7 + len(access)], access, strict=True):
            outer = captures[operand]
            if str(outer.type) == '!stream.resource<slot>':
                require(outer in slots and not rw, 'expected read-only parameter slot')
                reads.add(slots[outer])
    k = 'hefra.read_slots'
    require(k in a and isinstance(a[k], ir.DenseI32ArrayAttr) and
            sorted(a[k]) == sorted(reads), 'hefra.read_slots must match actual dispatch slot reads')


def _to_hal(stream, queue_count, *, native_check=False):
    stream.operation.verify()
    checked = False
    if native_check:
        from . import _cpp_physical
        mode = _cpp_physical.backend()
        if mode != 'python':
            _cpp_physical.validate_commands(stream)
            checked = mode == 'native'  # shadow also replays the Python checks
    require(len(stream.body.operations) == 1, 'expected one physical schedule function')
    host = _host(stream)
    ops = [view.operation for view in _block(host).operations]
    require(len(ops) >= 2 and ops[-2].name == 'stream.timepoint_await' and
            ops[-1].name == 'func.return' and not len(ops[-1].operands), 'expected terminal await and bare return')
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
                queues[affinity] = desc['device'], _integer(q, 32)
    if 'hefra.devices' in host.attributes:
        names = [v.value for v in host.attributes['hefra.devices']]
        require(1 <= len(names) == len(set(names)) <= 64 and owners <= set(names), 'invalid device rank order')
    else:
        require(len(owners) == 1, 'physical schedule must use a single device')
        names = list(owners)
    n = len(names)
    dev, buf, cb, fence = map(ir.Type.parse, ('!hal.device', '!hal.buffer', '!hal.command_buffer', '!hal.fence'))
    hal, block = _new_host_stage(stream, [fence], [fence])
    inputs = _block(host).arguments
    require(len(inputs) == 1 and str(inputs[0].type) == '!stream.timepoint', 'expected explicit upload timepoint')
    env, slots, roots, constants = {inputs[0]: block.arguments[0]}, {}, set(), {}

    def scalar(value):
        if value not in constants:
            constants[value] = _constant(value, ir.IntegerType.get_signless(64))
        return constants[value]

    def join(waits):
        # HVM1 has two source fence operands per join.
        value = waits[0]
        for other in waits[1:]:
            value = _op('hal.fence_join', [value, other], [fence]).result
        return value

    def buffer(value):
        if value not in env:
            view = value.owner
            require(view.name == 'stream.resource_subview', 'unresolved physical buffer')
            a = view.attributes
            env[value] = _op('hal.buffer_subspan', [env[view.operands[0]], scalar(int(a['checked_abs_offset'])),
                                                    scalar(int(a['length']))], [buf]).result
        return env[value]

    with ir.InsertionPoint(block):
        devices = {name: _op('hal.device_get', results=[dev], device_id=ir.FlatSymbolRefAttr.get(name)).result
                   for name in names}
        channel = None
        for op in ops[:-2]:
            a = op.attributes
            if op.name == 'stream.resource_alloc':
                r, owner = int(a['alloc_id']), a['owner_device'].value
                require((owner, r) not in roots, 'duplicate physical allocation ID')
                roots.add((owner, r))
                is_slot = str(op.result.type) == '!stream.resource<slot>'
                require(r <= 0xffffffff and is_slot == (2 <= r < 0xffffffff), 'invalid physical resource ID')
                require(int(a['checked_abs_offset']) == 0, 'expected a root allocation')
                if is_slot:
                    require(int(a['length']) > 0, 'invalid physical slot allocation')
                    slots[op.result] = r - 2
                env[op.result] = _op('hal.allocator_allocate', [devices[owner], scalar(int(a['length']))], [buf],
                                     usage_flags=_integer(7 if is_slot else 23, 32), **{'hefra.resource': a['alloc_id']}).result
            elif op.name == 'stream.resource_subview':
                if op.operands[0] in slots:
                    slots[op.result] = slots[op.operands[0]]
            elif op.name == 'arith.constant':
                pass  # already encoded in the HDS launch descriptor
            elif op.name == 'stream.timepoint_immediate':
                env[op.result] = _op('hal.fence_create', results=[fence]).result
            elif op.name == 'stream.param_load':
                dst, wait = op.operands
                owner, q = queues[a['copy_affinity']]
                require(dst in slots and dst in env and dst.owner.attributes['owner_device'].value == owner,
                        'parameter loads require a whole local slot')
                _nat(a, 'hefra.param')
                require(a['hefra.param'].type == ir.IntegerType.get_signless(32), 'expected i32 parameter ordinal')
                spans = [[int(n) for n in span] for span in a['spans']]
                if a['scope'].value == 'evk':
                    end = 0
                    for _, length, offset in spans:
                        require(offset == end, 'projected EVK must fill a compact slot prefix')
                        end += length
                else:
                    require(len(spans) == 1 and spans[0][0] == spans[0][2] == 0,
                            'physical load must select one full parameter span')
                env[op.result] = _op('hal.device_queue_param_load', [devices[owner], env[dst], env[wait]], [fence],
                                     queue=q, **{k: a[k] for k in ('scope', 'key', 'spans', 'hefra.param')}).result
            elif op.name == 'stream.timepoint_join':
                waits = [env[v] for v in op.operands]
                env[op.result] = join(waits) if waits else _op('hal.fence_create', results=[fence]).result
            elif op.name == 'stream.cmd_execute':
                owner, q = queues[a['affinity']]
                require(all(v.owner.attributes['owner_device'].value == owner for v in op.operands[1:]
                            if str(v.type).startswith('!stream.resource')), 'nonlocal dispatch binding')
                wait = env[op.operands[0]]
                device = devices[owner]
                cbv = _command_buffer(op, device, cb, slots, env, scalar, checked=checked)
                _op('hal.command_buffer_finalize', [cbv])
                env[op.result] = _op('hal.device_queue_execute', [device, wait, cbv], [fence], queue=q).result
            elif op.name == 'stream.sync_buffer_call':
                reads, writes = _buffer_segments(op, n)
                views = [buffer(v) for v in op.operands[:reads+writes]]
                env[op.result] = _op('hal.sync_buffer_call', [*views, env[op.operands[-1]]], [fence],
                                     site_id=a['site_id'], operandSegmentSizes=a['operandSegmentSizes']).result
            elif op.name == 'stream.resource_transfer':
                src, dst, wait = op.operands
                require(all(inspect_attr(a[key])['queues'] == [0] for key in ('src_affinity', 'dst_affinity')),
                        'expected queue-zero transfer endpoint affinities')
                env[op.result] = _op('hal.device_queue_transfer', [buffer(src), buffer(dst), env[wait]], [fence],
                                     route=a['route'], transfer_id=_integer(_nat(a, 'hefra.transfer_id'))).result
            elif op.name == 'stream.cmd_collective':
                require(len(op.results) == n > 1, 'collective rank count mismatch')
                if channel is None:
                    channel = _op('hal.channel_get', results=[ir.Type.parse('!hal.channel')], domain=a['domain']).result
                require(channel.owner.attributes['domain'] == a['domain'], 'unexpected communication domain')
                views = [buffer(v) for v in op.operands[:2*n]]
                waits = [env[v] for v in op.operands[2*n:]]
                group = _op('hal.channel_collective_group', [channel, *views, *waits], [fence]*n,
                            operandSegmentSizes=ir.DenseI32ArrayAttr.get([1, n, n, n]), op=a['op'],
                            seq_id=a['seq_id'], elem_format=a['hefra.elem_format'], **{'hefra.root': a['hefra.root']})
                # HVM1 has one whole-group completion, not n independent receives.
                env.update(dict.fromkeys(op.results, group.results[0]))
            else:
                raise ValueError(f'unsupported physical schedule operation {op.name}')
        _op('func.return', [env[ops[-2].operands[0]]])
    hal.operation.verify()
    return hal


class _Fences:
    """Map live HAL SSA fences to the runtime bank, including in-place last uses."""
    def __init__(self, upload, output):
        # Min-heap: 0 is immediate/discard, 1 initially holds the input uploads.
        self.free = list(range(2, FENCE_SLOTS))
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
                heapq.heappush(self.free, i)
        else:
            self.live[value] = i, clock, remaining - 1
        return i, clock

    def signal(self, value, clock):
        uses = sum(1 for _ in value.uses)
        if not uses:
            return 0  # no consumer; the submit itself still executes
        if value == self.output:
            require(self.free and self.free[0] == 1, 'output fence would clobber a live dependency')
        if not self.free:
            raise ValueError(f'physical schedule exceeds {FENCE_SLOTS}-entry VM fence bank: '
                             f'{FENCE_SLOTS - 1} signals still live across all ranks; slot 0 is reserved')
        index = heapq.heappop(self.free)
        self.live[value] = index, clock, uses
        return index


def _span(value, device):
    op = value.owner
    if op.name == 'hal.buffer_subspan':
        root, off, length = op.operands
        op, off, length = root.owner, _number(off), _number(length)
    else:
        off, length = 0, _number(op.operands[1])
    require(op.name == 'hal.allocator_allocate' and op.operands[0] == device, 'nonlocal physical buffer')
    require(off >= 0 and length >= 0 and off + length <= _number(op.operands[1]), 'physical buffer out of bounds')
    return int(op.attributes['hefra.resource']), 0, off, length


def _resolve(hal, *, launches=None, hcg=None, target=None, initialized=None):
    """Validate transitive waits with lanes for ranks, slot versions, uploads
    (-1), the communication domain (-2) and synchronous buffer calls (-3).

    The immutable HDS/HCG tables are used for validation, not for scheduling.
    Recheck both directions of a fork: compute can be submitted before C
    (blocking channel) or after C (nonblocking channel).
    """
    block = _block(_host(hal))
    output, = block.operations[-1].operands
    bank = _Fences(block.arguments[0], output)
    devices = {v.result: v.attributes['device_id'].value for v in block.operations if v.operation.name == 'hal.device_get'}
    ranks = {dev: r for r, dev in enumerate(devices)}
    if target is not None:
        require(tuple(devices.values()) == target.devices, 'device order disagrees with CUDA target')
    devs = tuple(devices)
    n = len(devs)
    writes, last_read, site_queues, commands, fills = {}, {}, {}, [], {}
    compute, pending = [0]*n, defaultdict(list)
    initialized = initialized or {}
    occupants, ranges = dict(initialized), {}
    last_work, next_site, previous = None, None, None
    seq = ordinal = calls = 0
    transfers = {}
    hazards = TransferHazards(hcg or ())
    if target is not None:
        check_links(target, hcg)

    def verify_access(deps, accesses, lane, version, *, transfer=False):
        needed = hazards.record(accesses, lane, version, transfer=transfer)
        require(all(deps.get(key, 0) >= v for key, v in needed.items()), 'unordered transfer resource hazard')

    def complete(deps):
        return (deps.get(-1) == 1 and deps.get(-2, 0) == seq and deps.get(-3, 0) == calls and
                all(deps.get(key, 0) == v for key, v in transfers.items()) and
                all(deps.get(r, 0) == v for r, v in enumerate(compute)))

    def ranked_spans(op, start, count=n):
        return tuple(_span(v, devs[i % n]) for i, v in enumerate(op.operands[start:start+count]))

    def check_overlap(group, rank, access):
        require(not any((w or other_w) and _overlap(b, other) for b, w in access if b[0] < 2
                        for other, other_w in group.accesses(rank)), 'unordered collective resource hazard')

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
            signal = bank.signal(op.result, clock)
            # The ranked HVM1 range already joins its constituent (rank, queue)
            # completions. Fold adjacent same-wait fan-out + single-use join;
            # never hide a producer signal needed independently by a consumer.
            # Match SSA producers AND waits, not recycled integer fence slots.
            x, y = op.operands
            if x in ranges and y in ranges:
                i, wait, left_size = ranges[x]
                j, other_wait, right_size = ranges[y]
                if (i == len(commands)-2 and j == i+1 and wait == other_wait and
                        commands[i][2] + commands[j][2] <= _hds.MAX_ASYNC_RANGE and
                        left_size + right_size <= _hds.MAX_BYTES and
                        all(sum(1 for _ in value.uses) == 1 for value in (x, y))):
                    left_cmd, right_cmd = commands[-2:]
                    commands[-2:] = [('hal.dispatch_range_async', left_cmd[1], left_cmd[2] + right_cmd[2],
                                      left_cmd[-2], signal)]
                    ranges[op.result] = i, wait, left_size + right_size
                    continue
            commands.append(('hal.fence_join', signal, lhs, rhs))
        elif op.name == 'hal.device_queue_param_load':
            device, dst, wait = op.operands
            r = ranks[device]
            s = int(dst.owner.attributes['hefra.resource']) - 2
            slot = r, s
            require(slot not in initialized, 'overwrite of an initialized parameter slot')
            w, deps = bank.consume(wait)
            require(deps.get(r, 0) >= last_read.get(slot, 0), 'slot overwrite does not wait for last reader')
            version = writes.get(slot, 0)
            require(deps.get(slot, 0) >= version, 'slot overwrite does not wait for previous load')
            writes[slot] = version + 1
            signal = bank.signal(op.result, {**deps, slot: version + 1})
            p, q = int(a['hefra.param']), int(a['queue'])
            occupants[slot] = p
            if n > 1 and target is not None and q == int(target.limits.queues > 1):
                commands.append(('param.load_slot_async', r, p, s, w, signal))
            else:
                commands.append(('param.load_slot_async_on', r, p, s, q, w, signal))
        elif op.name == 'hal.command_buffer_fill':
            cb, dst, off, size, value = op.operands
            require(cb not in fills and dst.owner.name == 'hal.allocator_allocate', 'invalid physical fill')
            fills[cb] = int(dst.owner.attributes['hefra.resource']), _number(off), _number(size), _number(value)
        elif op.name == 'hal.device_queue_execute':
            device, wait, cb = op.operands
            r = ranks[device]
            w, deps = bank.consume(wait)
            require(deps.get(-1) == 1 and deps.get(r, 0) == compute[r],
                    'compute does not wait for previous compute submission or uploads')
            require(deps.get(-3, 0) == calls, 'compute does not wait for buffer call')
            ca = cb.owner.attributes
            compute[r] += 1
            access = []
            if cb in fills:
                resource, off, size, value = fills.pop(cb)
                require(int(a['queue']) == 0 and resource in (0, 1) and value == 0, 'invalid fill queue or buffer')
                access.append(((resource, 0, off, size), True))
                cmd = ('hal.fill_rank', r, resource, off, size, value)
            else:
                slots = ca['hefra.read_slots']
                if launches is not None or 'hefra.read_params' in ca:
                    require('hefra.read_params' in ca and list(ca['hefra.read_params']) ==
                            [occupants.get((r, s)) for s in slots], 'wrong physical parameter slot occupant')
                for s in slots:
                    slot = r, s
                    require(slot in initialized or slot in writes and deps.get(slot, 0) == writes[slot],
                            'compute does not wait for slot load')
                    last_read[slot] = compute[r]
                first, count = int(ca['hefra.first']), int(ca['hefra.count'])
                require(next_site is None or next_site == first, 'noncontiguous physical dispatch ranges')
                next_site = first + count
                site_queues.update(dict.fromkeys(range(first, next_site), int(a['queue'])))
                size = 0
                if launches is not None:
                    require(next_site <= len(launches), 'incomplete HDS1 site range')
                    for _, site, rank, _ in launches[first:next_site]:
                        require(r == rank, 'dispatch affinity disagrees with HDS rank')
                        size += _hds.record_bytes(site)
                        if hcg:
                            access.extend(zip(site.bindings, site.access, strict=True))
                require(size <= _hds.MAX_BYTES, 'expanded dispatch range too large')
                cmd = ('hal.dispatch_range_async', first, count)
                ranges[op.result] = len(commands), wait, size
            if seq > deps.get(-2, 0):
                require(deps.get(-2, 0) == seq-1, 'compute bypassed multiple collective groups')
                check_overlap(previous, r, access)
            if hcg:
                if hazards.cuts:
                    verify_access(deps, ((r, b, rw) for b, rw in access), r, compute[r])
                pending[r].append((compute[r], access))
            signal = bank.signal(op.result, {**deps, r: compute[r]})
            commands.append((*cmd, w, signal))
            last_work = op.result
        elif op.name == 'hal.sync_buffer_call':
            require(int(a['site_id']) == calls, 'missing or out-of-order buffer call site')
            nreads, nwrites = _buffer_segments(op, n)
            check_buffer_call(ranked_spans(op, 0, nreads), ranked_spans(op, nreads, nwrites), n)
            w, deps = bank.consume(op.operands[-1])
            require(complete(deps), 'incomplete buffer call wait')
            calls += 1
            pending.clear()  # no prior compute can be unordered with a later collective
            hazards.cells.clear()
            commands.append(('sync.buffers', calls-1, w, bank.signal(op.result, {**deps, -3: calls})))
            last_work = op.result
        elif op.name == 'hal.device_queue_transfer':
            require(int(a['transfer_id']) == ordinal and hcg and ordinal < len(hcg) and
                    isinstance(hcg[ordinal], Transfer) and target is not None and launches is not None,
                    'missing or out-of-order HCG transfer')
            t = hcg[ordinal]
            t.check(n, target.width)
            src, dst, wait = op.operands
            require(a['route'].value == target.transport and _span(src, devs[t.src]) == t.send and
                    _span(dst, devs[t.dst]) == t.recv, 'transfer disagrees with HCG')
            w, deps = bank.consume(wait)
            lane = ('transfer', t.dst)
            version = transfers.get(lane, 0)
            require(deps.get(-1) == 1 and deps.get(-3, 0) == calls and deps.get(lane, 0) == version,
                    'transfer does not wait for uploads, buffer call or previous destination transfer')
            transfers[lane] = version + 1
            verify_access(deps, t.accesses(), lane, version + 1, transfer=True)
            signal = bank.signal(op.result, {**deps, lane: version + 1})
            commands.append(('hal.transfer_async', ordinal, w, signal))
            ordinal += 1
        elif op.name == 'hal.channel_collective_group':
            require(len(op.results) == n and int(a['seq_id']) == ordinal and hcg and ordinal < len(hcg)
                    and launches is not None and target is not None, 'missing or out-of-order HCG group')
            sends, recvs = ranked_spans(op, 1), ranked_spans(op, 1+n)
            actual = Collective(ordinal, a['op'].value, int(a['hefra.root']), sends, recvs)
            require(actual == collective(ordinal, hcg[ordinal], n, target.width) and
                    a['elem_format'].value == f'canonical_u{8*target.width}_le' and
                    op.operands[0].owner.attributes['domain'].value == target.domain_id, 'collective disagrees with HCG')
            waits = op.operands[1+2*n:]
            require(len(set(waits)) == 1, 'HVM1 requires a joined group wait')
            for wait in waits:
                w, deps = bank.consume(wait)
            require(deps.get(-1) == 1 and deps.get(-2, 0) == seq, 'missing collective upload or sequence dependency')
            require(deps.get(-3, 0) == calls, 'collective does not wait for buffer call')
            for r in range(n):
                for version, access in pending[r]:
                    if version > deps.get(r, 0):
                        check_overlap(actual, r, access)
                pending[r] = [(v, acc) for v, acc in pending[r] if v > deps.get(r, 0)]
            previous, seq = actual, seq+1
            if hazards.cuts:
                verify_access(deps, ((r, b, rw) for r in range(n) for b, rw in actual.accesses(r)), -2, seq)
            commands.append(('hal.collective_async', ordinal, w, bank.signal(op.results[0], {**deps, -2: seq})))
            ordinal += 1
        elif op.name == 'func.return':
            index, deps = bank.consume(output)
            require((n > 1 or output == last_work) and complete(deps), 'incomplete terminal await')
            require(index == 1 and all(deps.get(s, 0) == v for s, v in writes.items()),
                    'final compute does not cover outstanding parameter loads')
            require(not fills and ordinal == len(hcg or ()), 'unsubmitted physical fill or HCG group')
        else:
            require(op.name in ('arith.constant', 'hal.device_get', 'hal.allocator_allocate', 'hal.channel_get',
                                'hal.buffer_subspan', 'hal.command_buffer_create', 'hal.command_buffer_finalize'),
                    f'unexpected {op.name}')
    return commands, site_queues


def lower_schedule(stream, *, queue_count, launches=None, hcg=None, target=None, initialized=None):
    """Return verified HAL SSA, asynchronous VM commands and HDS site queue assignments."""
    require(type(queue_count) is int and 1 <= queue_count <= 3, 'invalid physical CUDA queue count')
    native_check = target is not None and len(target.devices) == 1 and launches is not None and len(launches) >= 128
    hal = _to_hal(stream, queue_count, native_check=native_check)
    commands, site_queues = _resolve(hal, launches=launches, hcg=hcg, target=target, initialized=initialized)
    return hal, commands, site_queues
