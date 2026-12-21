"""Resolve HAL submissions into HDS1 sites and an executable VM SSA function."""
from math import prod

from ._native_mlir import _block, _host, _integer, _number, _op
from ._native_geometry import read_launch_geometry
from ..mlir import ir
from ._native_host import host_abi
from ._native_hal import kernel
from ._native_math import require
from ._sync_host import BufferPort, HostSite, LinkedHostEntry, schedule_host_views
from ..mlir import inspect_type


def _resolve(hal, ctx, parameters, *, reusable_slots=False, externals=None):
    from . import _cpp_physical

    def oracle():
        return _python_resolve(hal, ctx, parameters, reusable_slots, externals)

    if reusable_slots and not externals:
        mode = _cpp_physical.backend()
        if mode != 'python':
            return _cpp_physical.resolve(hal, ctx, parameters, mode, oracle)
    return oracle()


def _python_resolve(hal, ctx, parameters, reusable_slots, externals):
    host = _host(hal)
    symbols = ir.SymbolTable(hal.operation)
    roots, spans, pending = {}, {}, {}
    sites, order, kernels, loads = [], [], {}, []
    has_views = any(isinstance(v, LinkedHostEntry) and not v.buffers for v in (externals or {}).values())
    accesses, host_sites = [], []
    previous = None
    loaded = {}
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
            ordinal = int(a['hefra.param'])
            require(0 <= ordinal < len(parameters), 'invalid logical parameter ordinal')
            p = parameters[ordinal]
            require((p['scope'], p['key']) == (a['scope'].value, a['key'].value) and
                    (reusable_slots or r-2 == ordinal) and off == 0 and
                    [[int(x) for x in s] for s in a['spans']] == [[0, p['byte_length'], 0]] and n >= p['byte_length'],
                    'HAL load must select the full immutable parameter')
            loads.append((ordinal, r-2))
            order.append(('param.load_slot', ordinal, r-2) if reusable_slots else ('param.load', ordinal))
            loaded[r] = ordinal
            previous = op.result
        elif op.name in ('hal.sync_host_call', 'hal.sync_buffer_call'):
            multi = op.name == 'hal.sync_buffer_call'
            entry = (externals or {}).get(a['hefra.binding' if multi else 'binding'].value)
            require(isinstance(entry, LinkedHostEntry) and entry.v3 == multi and args[-1] == previous,
                    'invalid sync host call dependency or binding')
            if multi:
                n, m = len(entry.input_types), len(entry.output_types)
                require(tuple(a['operandSegmentSizes']) == (n, m, 1), 'invalid buffer port segments')
                ports = []
                for ty, arg in zip((*entry.input_types, *entry.output_types), args[:-1], strict=True):
                    root, off, size = spans[arg]
                    require(root == 0 and (len(ports) < n or all(
                        p.offset + p.size <= off or off + size <= p.offset for p in ports)),
                        'overlapping or non-arena buffer ports')
                    ports.append(BufferPort(ty, off, size))
                site = HostSite(entry, 0, 0, 0, len(host_sites), inputs=tuple(ports[:n]), outputs=tuple(ports[n:]))
            else:
                src, dst = (spans[v] for v in args[:2])
                require(src[0] == dst[0] == 0 and src[2] == dst[2] and abs(src[1]-dst[1]) >= src[2],
                        'invalid sync host call arena ports')
                site = HostSite(entry, src[1], dst[1], src[2], len(host_sites))
            host_sites.append(site)
            if entry.buffers and reusable_slots:
                # Keep the logical boundary through physical rank planning, without an HDS ordinal.
                order.append(('sync.buffers', len(sites)))
                sites.append(site)
            elif entry.buffers:
                order.append((entry.symbol, site.index, 0, 0))  # CPU uses the implicit fence chain
            else:
                order.append(('sync.host_call', site))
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
                    impl = kernel(hal, ref, ctx, launch, symbols=symbols)
                kernels[ordinal] = ((ref, launch), impl)
            require((ref, launch) == kernels[ordinal][0] and args[0] not in pending, 'invalid HAL executable contract')
            if not isinstance(ref, ir.FlatSymbolRefAttr):
                entry = kernels[ordinal][1]
                if not isinstance(entry[0], tuple) and 'hefra.ntt_crt' in entry[0].attributes:
                    from ._native_kernels import check_ntt_crt_dispatch
                    check_ntt_crt_dispatch(entry, ctx, a['hefra.access'])
            bindings = []
            for val, fmt, rw in zip(args[9:], a['hefra.formats'], a['hefra.access'], strict=True):
                r, off, n = spans[val]
                require(r < 2 or r in loaded and not rw and off+n <= parameters[loaded[r]]['byte_length'],
                        'dispatch uses unloaded, undersized or writable parameter')
                if rw:
                    require(all(rr != r or e+size <= off or off+n <= e for rr, _, e, size in bindings),
                            'overlapping writable binding in HAL command')
                bindings.append((r, fmt, off, n))
            site = (ordinal, f'k{ordinal}', *launch, bindings)
            uses = [(r, off, n, bool(w)) for (r, _, off, n), w in
                    zip(bindings, a['hefra.access'], strict=True)] if has_views else ()
            pending[args[0]] = site, uses
        elif op.name == 'hal.device_queue_execute':
            require(args[1] == previous and int(a['queue']) == 0, 'nonlinear or nonlocal HAL submit')
            order.append(('hal.dispatch', len(sites)))
            site, uses = pending.pop(args[2])
            sites.append(site)
            if has_views:
                accesses.append(uses)
            previous = op.result
        elif op.name == 'hal.fence_await':
            require(args == [previous], 'incorrect final CPU fence')
        elif op.name == 'func.return':
            results = [spans[v] for v in args]
        else:
            require(op.name in ('arith.constant', 'hal.device_get', 'hal.command_buffer_create',
                                'hal.command_buffer_finalize'), f'unsupported HAL op {op.name}')
    require(not pending and results and all(r == 0 for r, _, _ in results), 'incomplete HAL plan')
    if has_views:
        schedule_host_views(order, accesses, results)
    buffers = [s for s in host_sites if s.impl.buffers]
    return order, results, [kernels[i][1] for i in range(len(kernels))], sites, roots, loads, buffers


def to_vm(hal, ctx, width, params, pipeline, summary, host_view_contracts, *, externals=None):
    order, results, kernels, sites, roots, loads, buffers = _resolve(hal, ctx, params, externals=externals)
    for site in buffers:
        if site.impl.v3:
            for p in (*site.inputs, *site.outputs):
                t = inspect_type(p.type)
                require(p.size == t.get('ncomp', 1) * ctx.N * len(t['basis']) * width,
                        'invalid CPU buffer port extent')
        else:
            require(site.size == prod(site.impl.shape) * width, 'invalid CPU buffer call extent')
    vm, spans = build_vm(hal, width, results, order, pipeline, summary, host_view_contracts)
    return vm, kernels, sites, roots, loads, spans, buffers


def build_vm(hal, width, results, order, pipeline, summary, host_view_contracts, *, init_order=(),
             rank_count=1, async_mode=False, input_lengths=None, buffer_sites=()):
    """Inputs may be striped. Each return is one complete, unpadded HOST_VIEW.

    Results are (owner rank, arena offset, bytes); before rank placement all
    resolved HAL results are in resource 0, the sole device's arena. Keep the
    old one-device, one-result download_like ABI and its optional template.
    """
    nresults = len(results)
    complete = rank_count > 1 or nresults > 1
    fn = _host(hal)
    name = fn.attributes['sym_name'].value
    lengths, offsets = (list(fn.attributes['hefra.'+k]) for k in ('input_lengths', 'input_offsets'))
    nct = len(lengths)
    require(type(rank_count) is int and 1 <= rank_count <= 64 and (rank_count == 1 or async_mode),
            'multiple ranks require the async VM ABI (up to 64 ranks)')
    if input_lengths is not None:
        lengths = list(input_lengths)
    sizes = [size for _, _, size in results]
    require(nresults and len(lengths) == nct and width in (4, 8) and
            all(type(n) is int and n > 0 and n % width == 0 for n in (*lengths, *sizes)) and
            all(0 <= rank < rank_count and off >= 0 and off % width == 0 for rank, off, _ in results),
            'invalid ciphertext host view')
    pipeline, contracts, has_summary = host_abi(pipeline, name, nct, summary, host_view_contracts, nresults=nresults)
    # The VM charges all allocations, including intermediate extension results.
    host_bytes = sum(8 * contracts[op['callee']][1] for op in pipeline['ops'] if op['op'] == 'ext_call')
    require(sum(sizes) + host_bytes <= 64 << 20, 'host results exceed the VM 64 MiB allocation budget')
    require(len(set(lengths)) == 1, 'HIM1 hal.upload requires a uniform input HOST_VIEW contract')
    view = ir.Type.parse('!vm.ref<8>')
    i64 = ir.IntegerType.get_signless(64)
    nargs = nct * rank_count + (not complete and sizes[0] not in lengths) + has_summary
    require(max(nargs, nresults + has_summary) <= 64, 'ranked host signature exceeds HVM1 register bank')
    module = ir.Module.create()
    with ir.InsertionPoint(module.body):
        mod = _op('vm.module', regions=1, sym_name=ir.StringAttr.get('m0'))
    with ir.InsertionPoint(ir.Block.create_at_start(mod.regions[0])):
        ty = ir.FunctionType.get([view]*nargs, [view]*(nresults+has_summary))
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

    shape_ids = {}

    def submit(commands):
        # The async scheduler already supplies the complete operand list and
        # range boundaries. Only coalesce legacy zero-constant dispatches.
        i = 0
        host_values, host_result = {}, None
        while i < len(commands):
            symbol, index, *args = commands[i]
            if symbol == 'sync.buffers':
                require(async_mode and 0 <= index < len(buffer_sites), 'invalid scheduled buffer call')
                symbol = buffer_sites[index].impl.symbol
            if symbol in ('sync.host_call', 'sync.host_result'):
                site = index
                shape = site.impl.shape
                require(not async_mode and prod(shape)*width == site.size, 'invalid whole-ciphertext host span')
                sid = shape_ids.setdefault(shape, len(shape_ids))
                elem = ir.IntegerType.get_unsigned(width*8)
                typed = ir.TypeAttr.get(ir.RankedTensorType.get(list(shape), elem))
                if symbol == 'sync.host_result':
                    host_result = call(f'hal.rns_flatten.{sid}', [host_values[site.index]], [view],
                                       [typed, contract(site.size)]).result
                else:
                    if site.source_site is None:
                        src = call(f'hal.rns_download.{sid}', list(map(imm, (site.src, width, *shape))),
                                   [view], [typed]).result
                    else:
                        src = host_values[site.source_site]
                    out = call(site.impl.symbol, [src], [view], [typed, typed]).result
                    host_values[site.index] = out
                    if site.upload:
                        call(f'hal.rns_upload.{sid}', [imm(0), imm(site.dst), out], views=[typed])
                i += 1
                continue
            end = i+1
            if symbol == 'hal.dispatch':
                while end < len(commands) and commands[end] == (symbol, index+end-i):
                    end += 1
            if end-i > 1:
                call('hal.dispatch_range', [imm(index), imm(end-i)])
            else:
                call(symbol, [imm(index), *map(imm, args)])
            i = end
        return host_result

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
            if step['op'] == 'ext_call':
                dest, = step['results']
                symbol = step['callee']
                views = [ir.TypeAttr.get(ir.RankedTensorType.get([n], ir.F64Type.get())) for n in contracts[symbol]]
                src, = args  # unary host operand, never a sharded ciphertext
                values[dest] = [call(symbol, src, [view], views).result]
                continue
            # Rank-local arenas are disjoint. Keep argument order on each
            # rank, but never wait for another rank's input. Fold each tail
            # into the schedule's entry fence (1). Scratch slot 2 is reusable
            # by the next rank and then by the physical schedule.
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
            host_result = submit(order)
            if complete:
                # One statically typed import handles heterogeneous lengths;
                # no output-shaped dummy arguments or per-shard return slots.
                outputs = call('hal.download_results', [imm(int(async_mode))], [view]*nresults,
                               [contract(n) for n in sizes]).results
            elif host_result is not None:
                outputs = [host_result]
            else:
                (_, off, length), = results
                template = ports[lengths.index(length) if length in lengths else nct]
                symbol = 'hal.download_like_rank' if async_mode else 'hal.download_like'
                loc = (0, 0, off, 1) if async_mode else (0, off)
                outputs = call(symbol, [*map(imm, loc), template], [view], [contract(length)]*2).results
            for dest, output in zip(step['results'], outputs, strict=True):
                values[dest] = [output]
        _op('vm.return', [v for x in pipeline['returns'] for v in values[x['value']]])
    module.operation.verify()
    return module, results if complete else ()
