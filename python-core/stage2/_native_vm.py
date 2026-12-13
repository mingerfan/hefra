"""Resolve HAL submissions into HDS1 sites and an executable VM SSA function."""
from ._native_mlir import _block, _host, _integer, _number, _op
from ._native_geometry import read_launch_geometry
from ..mlir import ir
from ._native_host import host_abi
from ._native_hal import kernel
from ._native_math import require


def _resolve(hal, ctx, parameters, *, reusable_slots=False, externals=None):
    host = _host(hal)
    roots, spans, pending = {}, {}, {}
    sites, order, kernels, loads = [], [], {}, []
    previous = None
    loaded = {}
    identities = {(p['scope'], p['key']): i for i, p in enumerate(parameters)}
    for v in _block(host).operations:
        op = v.operation
        a, args = op.attributes, list(op.operands)
        if op.name == 'hal.allocator_allocate':
            r, n = int(a['hefra.resource']), _number(args[1])
            require(r not in roots and n > 0, 'invalid HAL root')
            roots[r] = n
            spans[op.result] = (r, 0, n)
        elif op.name == 'hal.buffer_subspan':
            r, start, n = spans[args[0]]
            off, length = map(_number, args[1:])
            require(0 <= off and 0 < length <= n-off, 'HAL binding out of bounds')
            spans[op.result] = (r, start+off, length)
        elif op.name == 'hal.fence_create':
            require(previous is None, 'expected one initial fence')
            previous = op.result
        elif op.name == 'hal.device_queue_param_load':
            r, off, n = spans[args[1]]
            require(args[2] == previous and 2 <= r < 2+len(parameters), 'invalid HAL parameter load')
            ordinal = identities[a['scope'].value, a['key'].value]
            p = parameters[ordinal]
            require((reusable_slots or r-2 == ordinal) and off == 0 and
                    [[int(x) for x in s] for s in a['spans']] == [[0, p['byte_length'], 0]] and n >= p['byte_length'],
                    'HAL load must select the full immutable parameter')
            loads.append((ordinal, r-2))
            order.append(('param.load_slot', ordinal, r-2) if reusable_slots else ('param.load', ordinal))
            loaded[r] = ordinal
            previous = op.result
        elif op.name == 'hal.command_buffer_dispatch':
            ordinal, ref = int(a['entry_ordinal']), a['hefra.entry']
            launch = read_launch_geometry(args[2:9], allow_shared=isinstance(ref, ir.FlatSymbolRefAttr))
            if ordinal not in kernels:
                if isinstance(ref, ir.FlatSymbolRefAttr):
                    impl = (externals or {}).get(ref.value)
                    require(impl is not None and launch == (impl.geometry.grid, impl.geometry.block, impl.geometry.shared_bytes),
                            'unresolved external HAL dispatch')
                else:
                    impl = kernel(hal, ref, ctx, launch)
                kernels[ordinal] = ((ref, launch), impl)
            require((ref, launch) == kernels[ordinal][0] and args[0] not in pending, 'invalid HAL executable contract')
            bindings = []
            for val, fmt, rw in zip(args[9:], a['hefra.formats'], a['hefra.access'], strict=True):
                r, off, n = spans[val]
                require(r < 2 or r in loaded and not rw and off+n <= parameters[loaded[r]]['byte_length'],
                        'dispatch uses unloaded, undersized or writable parameter')
                if rw:
                    require(all(rr != r or e+l <= off or off+n <= e for rr, _, e, l in bindings),
                            'overlapping writable binding in HAL command')
                bindings.append((r, fmt, off, n))
            pending[args[0]] = (ordinal, f'k{ordinal}', *launch, bindings)
        elif op.name == 'hal.device_queue_execute':
            require(args[1] == previous and int(a['queue']) == 0, 'nonlinear or nonlocal HAL submit')
            order.append(('hal.dispatch', len(sites)))
            sites.append(pending.pop(args[2]))
            previous = op.result
        elif op.name == 'hal.fence_await':
            require(args == [previous], 'incorrect final CPU fence')
        elif op.name == 'func.return':
            result, = (spans[v] for v in args)
        else:
            require(op.name in ('arith.constant', 'hal.device_get', 'hal.command_buffer_create',
                                'hal.command_buffer_finalize'), f'unsupported HAL op {op.name}')
    require(not pending and result[0] == 0, 'incomplete HAL plan')
    return order, result, [kernels[i][1] for i in range(len(kernels))], sites, roots, loads


def to_vm(hal, ctx, width, params, pipeline, summary, host_view_contracts, *, externals=None):
    order, result, kernels, sites, roots, loads = _resolve(hal, ctx, params, externals=externals)
    vm = build_vm(hal, width, result, order, pipeline, summary, host_view_contracts)
    return vm, kernels, sites, roots, loads


def build_vm(hal, width, result, order, pipeline, summary, host_view_contracts, *, init_order=(),
             rank_count=1, async_mode=False, input_lengths=None, output_length=None):
    """Expand each ciphertext port into rank-ordered HOST_VIEWs, argument first.

    Length overrides are padded bytes *on one rank*, one size per logical port.
    The HAL offsets remain relative to each rank's own arena. A template (if
    needed) and the optional host extension operand are shared, not sharded.
    """
    r, off, length = result
    fn = _host(hal)
    name = fn.attributes['sym_name'].value
    lengths, offsets = (list(fn.attributes['hefra.'+k]) for k in ('input_lengths', 'input_offsets'))
    nct = len(lengths)
    require(type(rank_count) is int and 1 <= rank_count <= 64 and (rank_count == 1 or async_mode),
            'multiple ranks require the async VM ABI (up to 64 ranks)')
    if input_lengths is not None:
        lengths = list(input_lengths)
    if output_length is not None:
        length = output_length
    require(len(lengths) == nct and width in (4, 8) and
            all(type(n) is int and n > 0 and n % width == 0 for n in (*lengths, length)),
            'expected whole residue words in each padded host view')
    pipeline, contracts, has_summary = host_abi(pipeline, name, nct, summary, host_view_contracts)
    require(len(set(lengths)) == 1, 'HIM1 hal.upload requires a uniform input HOST_VIEW contract')
    view = ir.Type.parse('!vm.ref<8>')
    i64 = ir.IntegerType.get_signless(64)
    template = rank_count * (lengths.index(length) if length in lengths else nct)
    nargs = nct * rank_count + (length not in lengths) + has_summary
    require(max(nargs, rank_count + has_summary) <= 64, 'ranked host signature exceeds HVM1 register bank')
    module = ir.Module.create()
    with ir.InsertionPoint(module.body):
        mod = _op('vm.module', regions=1, sym_name=ir.StringAttr.get('m0'))
    with ir.InsertionPoint(ir.Block.create_at_start(mod.regions[0])):
        ty = ir.FunctionType.get([view]*nargs, [view]*(rank_count+has_summary))
        init = _op('vm.initializer', regions=1) if init_order else None
        func = _op('vm.func', regions=1, sym_name=ir.StringAttr.get(name), function_type=ir.TypeAttr.get(ty))
        _op('vm.export', entry=ir.FlatSymbolRefAttr.get(name))
    block = ir.Block.create_at_start(func.regions[0], ty.inputs)
    imports = {}

    def contract(n):
        return ir.TypeAttr.get(ir.RankedTensorType.get([n//width], ir.IntegerType.get_unsigned(width*8)))

    def call(symbol, args, rets=(), views=()):
        typ = ir.FunctionType.get([v.type for v in args], rets)
        desc = ir.ArrayAttr.get(views)
        if symbol not in imports:
            with ir.InsertionPoint(func):
                _op('vm.import', sym_name=ir.StringAttr.get(symbol), function_type=ir.TypeAttr.get(typ), views=desc)
            imports[symbol] = typ, desc
        require(imports[symbol] == (typ, desc), f'inconsistent HIM1 signature for {symbol}')
        return _op('vm.call_import', args, rets, callee=ir.FlatSymbolRefAttr.get(symbol))

    # Reuse common ranks, slots, fence indices and counts. Never pin an
    # unbounded set of site ordinals/offsets in HVM1's 64 integer registers.
    small = {}

    def imm(x):
        require(type(x) is int and -(1 << 63) <= x < 1 << 64, 'expected a 64-bit VM immediate')
        if x in small:
            return small[x]
        value = _op('vm.const_i64', results=[i64], value=_integer(x if x < 1 << 63 else x-(1 << 64))).result
        if async_mode and 0 <= x < 32:
            small[x] = value
        return value

    def submit(commands):
        # The async scheduler already supplies the complete operand list and
        # range boundaries. Only coalesce legacy zero-constant dispatches.
        i = 0
        while i < len(commands):
            symbol, index, *args = commands[i]
            end = i+1
            if symbol == 'hal.dispatch':
                while end < len(commands) and commands[end] == (symbol, index+end-i):
                    end += 1
            if end-i > 1:
                call('hal.dispatch_range', [imm(index), imm(end-i)])
            else:
                call(symbol, [imm(index), *map(imm, args)])
            i = end

    if init is not None:
        with ir.InsertionPoint(ir.Block.create_at_start(init.regions[0])):
            submit(init_order)
            if async_mode and init_order[-1] != ('hal.fence_await', 1):
                call('hal.fence_await', [imm(1)])
            _op('vm.return')
        small.clear()  # SSA values never cross function boundaries
    with ir.InsertionPoint(block):
        ports = list(block.arguments)
        values = {i: ports[i*rank_count:(i+1)*rank_count] for i in range(nct)}
        if has_summary:
            values[nct] = [ports[-1]]
        for step in pipeline['ops']:
            args = [values[arg['value']] for arg in step['operands']]
            dest, = step['results']
            if step['op'] == 'ext_call':
                symbol = step['callee']
                views = [ir.TypeAttr.get(ir.RankedTensorType.get([n], ir.F64Type.get())) for n in contracts[symbol]]
                src, = args  # unary host operand, never a sharded ciphertext
                values[dest] = [call(symbol, src, [view], views).result]
                continue
            # Rank-local arenas are disjoint. Keep argument order on each
            # rank, but never wait for another rank's input. Fold each tail
            # into the schedule's entry fence (1); scratch slot 2 is dead
            # before submit(order), even for domains wider than the bank.
            for rank in range(rank_count):
                wait, tail = 0, 1 if rank == 0 else 2
                for shards, n, start in zip(args, lengths, offsets, strict=True):
                    if async_mode:
                        call('hal.upload_rank', [*map(imm, (rank, 0, start, wait, tail)), shards[rank]], views=[contract(n)])
                        wait = tail
                    else:
                        call('hal.upload', [imm(0), imm(start), shards[rank]], views=[contract(n)])
                if rank:
                    call('hal.fence_join', [imm(1), imm(1), imm(tail)])
            submit(order)
            result_views = [contract(length)]*2
            if async_mode:
                values[dest] = [call('hal.download_like_rank', [*map(imm, (rank, r, off, 1)), ports[template]],
                                     [view], result_views).result for rank in range(rank_count)]
            else:
                values[dest] = [call('hal.download_like', [imm(r), imm(off), ports[template]], [view],
                                     result_views).result]
        _op('vm.return', [v for x in pipeline['returns'] for v in values[x['value']]])
    module.operation.verify()
    return module
