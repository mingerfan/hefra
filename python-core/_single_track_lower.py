"""Straight-line S0 host lowering. Only MLIR values cross stage boundaries.

The arena ABI is [a, b, result], each consisting of two consecutive polys.
A CPU image exports a whole-poly entry at ordinal zero. An EXEC_META, unlike
an image, specializes a *call site* (in particular its binding subspans).
"""

import re

from hefra.mlir import ir


_CAST = "builtin.unrealized_conversion_cast"
_SUMMARY = "ext_hefra_host_summary_l2_stats"
_ID = "hal.exec_meta_id"
_ENTRY = "hal.entry_point"
_CT_VIEW = "hefra.ciphertext_view"


def _require(test, message):
    if not test:
        raise ValueError(f"S0 lowering: {message}")


def _op(name, operands=(), results=(), *, regions=0, **attrs):
    _require(ir.Context.current.is_registered_operation(name), f"operation is not registered: {name}")
    return ir.Operation.create(name, operands=operands, results=results, regions=regions, attributes=attrs)


def _integer(n, width=64):
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(width), n)


def _constant(n, ty):
    return _op("arith.constant", results=[ty], value=ir.IntegerAttr.get(ty, n)).result


def _name(op):
    name = op.operation.name
    _require(op.context.is_registered_operation(name), f"unregistered operation {name}")
    return name


def _block(op):
    _require(len(op.regions) == 1 and len(op.regions[0].blocks) == 1, f"expected single block in {_name(op)}")
    return op.regions[0].blocks[0]


def _host(module):
    funcs = []
    for op in module.body.operations:
        if _name(op) == "func.func":
            funcs.append(op.operation)
        else:
            _require(_name(op) == "flow.executable", f"unsupported top-level {_name(op)}")
    _require(len(funcs) == 1, "expected one host function")
    return funcs[0]


def _new_host_stage(source, inputs, results, arg_attrs=None):
    """Keep the actual device symbol table alongside the lowered host."""
    module = ir.Module.create()
    if "rns.crypto_context" in source.operation.attributes:
        module.operation.attributes["rns.crypto_context"] = source.operation.attributes["rns.crypto_context"]
    with ir.InsertionPoint(module.body):
        for op in source.body.operations:
            if _name(op) == "flow.executable":
                op.operation.clone()
        fn = _op("func.func", regions=1, sym_name=_host(source).attributes["sym_name"],
                 function_type=ir.TypeAttr.get(ir.FunctionType.get(inputs, results)))
        if arg_attrs is not None:
            fn.attributes["arg_attrs"] = ir.ArrayAttr.get(arg_attrs)
    return module, ir.Block.create_at_start(fn.regions[0], inputs)


def _def(value, name):
    _require(isinstance(value, ir.OpResult) and _name(value.owner) == name, f"expected value defined by {name}")
    return value.owner.operation


def _number(value):
    attr = _def(value, "arith.constant").attributes["value"]
    _require(isinstance(attr, ir.IntegerAttr), "expected static integer constant")
    return int(attr)


def _geometry(values):
    dims = tuple(map(_number, values))
    # Each CPU invocation computes the *entire* result polynomial. Multiple
    # workgroups would race on it; the image supports no dynamic shared bytes.
    _require(dims == (1, 1, 1, 1, 1, 1, 0), f"unsupported whole-poly CPU launch {dims}")
    return dims


def _queue(affinity):
    for q in range(3):
        if affinity == ir.Attribute.parse(f"#flow.device_affinity<@cpu0, [{q}]>"):
            return q
    raise ValueError(f"S0 lowering: expected a single CPU queue on @cpu0, got {affinity}")


def _poly_cast(op):
    _require(len(op.operands) == len(op.results) == 1, "expected one-to-one polynomial box/unbox")
    a, b = op.operands[0].type, op.result.type
    if isinstance(a, ir.RankedTensorType):
        a, b = b, a
    _require(str(a).startswith("!rns.poly<") and isinstance(b, ir.RankedTensorType)
             and b.rank == 0 and b.encoding is None and b.element_type == a, "invalid polynomial box/unbox")


def _unbox(value):
    while isinstance(value, ir.OpResult) and _name(value.owner) == _CAST:
        _poly_cast(value.owner.operation)
        value = value.owner.operands[0]
    return value


def layout(module, word_bytes):
    block = _block(_host(module))
    _require(len(block.arguments) == 2 and block.arguments[0].type == block.arguments[1].type,
             "expected two ciphertexts with identical layout")
    ty = str(block.arguments[0].type)
    # Custom RNS types do not have Python field accessors. Read just these
    # fields of the verified type, never parse op assembly to recover SSA.
    match = re.search(r", basis = #rns\.basis<ids = \[([\d, ]+)\]>, ncomp = 2, domain = (?:ntt|coeff), scale = [^>]+>$", ty)
    _require(ty.startswith("!rns.ct<") and match, "expected two-component RNS ciphertext")
    ids = tuple(map(int, match[1].split(",")))
    ctx = module.operation.attributes["rns.crypto_context"]
    degree = int(ctx["ring"]["N"])
    _require(degree >= 2 and not degree & (degree - 1), "expected a power-of-two degree")
    _require(ctx['scheme'].value == 'CKKS' and ctx['arith_convention'].value == 'canonical',
             'expected canonical CKKS arithmetic')
    catalog = {}
    limit = {4: 1 << 30, 8: 1 << 60}[word_bytes]
    for key in ('working_prime_universe', 'ordered_P'):
        for item in ctx[key]:
            ident, q = (int(item['id']), int(item['value'])) if isinstance(item, ir.DictAttr) else (int(item), int(item))
            _require(2 < q < limit and q % (2 * degree) == 1, 'modulus outside the selected profile')
            if key == 'working_prime_universe':
                catalog[ident] = q
    moduli = tuple(catalog[i] for i in ids)
    _require(6 * degree * len(ids) * word_bytes < 1 << 63, "arena exceeds signed i64 byte range")
    return degree, moduli


def _entry(module, ref):
    _require(isinstance(ref, ir.SymbolRefAttr) and len(ref.value) == 2 and ref.value[1] == "entry",
             "expected a CPU executable reference @symbol::@entry")
    symbol, name = ref.value
    exe = ir.SymbolTable(module.operation)[symbol]
    _require(_name(exe) == "flow.executable", "expected a flow executable")
    decls = list(_block(exe).operations)
    exports = [op for op in decls if _name(op) == "flow.executable_export"]
    _require(len(decls) == 2 and len(exports) == 1 and exports[0].attributes["entry"].value == name,
             "expected one CPU export at ordinal zero")
    fn = ir.SymbolTable(exe.operation)[name]
    _require(_name(fn) == "func.func", "expected a CPU function definition")
    for op in _block(fn).operations:
        if _name(op) == _CAST:
            _poly_cast(op.operation)
        else:
            _require(_name(op) in {"rns.poly_add", "rns.poly_sub", "rns.poly_neg", "func.return"},
                     f"unsupported CPU instruction {_name(op)}")
    return fn


def _to_stream(flow, degree, moduli, word_bytes):
    src = _block(_host(flow))
    poly_bytes = degree * len(moduli) * word_bytes
    ret = src.operations[-1]
    _require(_name(ret) == "func.return" and len(ret.operands) == 1 and ret.operands[0].type == src.arguments[0].type,
             "expected one returned ciphertext of the input layout")
    pack = _def(ret.operands[0], "rns.ct_pack")
    # Destination-passing: assign each defining dispatch its slice based on
    # the *returned pack operand index*, not on its ordinal or input order.
    outputs = {_unbox(v): (4 + i) * poly_bytes for i, v in enumerate(pack.operands)}
    _require(len(outputs) == 2, "result components must have distinct producers")
    for v in outputs:
        _def(v, "flow.dispatch")

    res = ir.Type.parse("!stream.resource<transient>")
    tp = ir.Type.parse("!stream.timepoint")
    stream, dst = _new_host_stage(flow, [], [res])
    # Runtime host refs erase element types and shapes. Preserve the static
    # view ABI in the IR until it can be attached to the VM imports.
    flat = ir.RankedTensorType.get([2 * degree * len(moduli)], ir.IntegerType.get_unsigned(8 * word_bytes))
    stream.operation.attributes[_CT_VIEW] = ir.TypeAttr.get(flat)
    with ir.InsertionPoint(dst):
        owner = ir.FlatSymbolRefAttr.get("cpu0")

        def extent(off, length):
            return dict(owner_device=owner, alloc_id=_integer(0), checked_abs_offset=_integer(off),
                        length=_integer(length))

        root = _op("stream.resource_alloc", results=[res], **extent(0, 6 * poly_bytes)).result
        views = {}

        def view(off, length):
            if (off, length) not in views:
                views[off, length] = _op("stream.resource_subview", [root], [res], **extent(off, length)).result
            return views[off, length]

        done = _op("stream.timepoint_immediate", results=[tp]).result
        indices = {}  # map source index constants to their lowered SSA values
        count = 0
        for op in src.operations:
            name = _name(op)
            if name == "arith.constant":
                _require(isinstance(op.result.type, ir.IndexType), "only static launch indices are supported")
                indices[op.result] = _constant(_number(op.result), op.result.type)
            elif name == _CAST:
                _poly_cast(op.operation)
            elif name == "rns.ct_unpack":
                _require(op.operands[0] in src.arguments and len(op.results) == 2, "unsupported ciphertext source")
            elif name == "rns.ct_pack":
                _require(op.operation == pack, "unexpected intermediate ciphertext pack")
            elif name == "flow.dispatch":
                _require(len(op.results) == 1 and op.result in outputs, "dispatch must define a returned component")
                affinity = op.attributes["affinity"]
                _queue(affinity)
                callee = op.attributes["callee"]
                _entry(flow, callee)
                geom = list(op.operands)[:7]
                _geometry(geom)
                bindings = []
                for v in list(op.operands)[7:]:
                    v = _unbox(v)
                    unpack = _def(v, "rns.ct_unpack")
                    arg = ir.BlockArgument(unpack.operands[0])
                    bindings.append(view((2 * arg.arg_number + v.result_number) * poly_bytes, poly_bytes))
                bindings.append(view(outputs[op.result], poly_bytes))
                operands = [indices[v] for v in geom] + bindings
                captures = list(dict.fromkeys(operands))
                execute = _op("stream.cmd_execute", [done, *captures], [tp], affinity=affinity, regions=1)
                body = ir.Block.create_at_start(execute.regions[0], [v.type for v in captures])
                args = dict(zip(captures, body.arguments, strict=True))
                with ir.InsertionPoint(body):
                    _op("stream.cmd_dispatch", [args[v] for v in operands], entry_point=callee,
                        binding_access=ir.DenseI8ArrayAttr.get([0] * (len(bindings) - 1) + [1]),
                        operandSegmentSizes=ir.DenseI32ArrayAttr.get([1] * 7 + [len(bindings), 0]),
                        **{_ID: _integer(6 + count, 32)})
                count += 1
                done = execute.result
            else:
                _require(name == "func.return", f"unsupported Flow host instruction {name}")
        _require(count == len(outputs), "expected one dispatch per returned component")
        _op("stream.timepoint_await", [done])
        _op("func.return", [view(4 * poly_bytes, 2 * poly_bytes)])
    stream.operation.verify()
    return stream


def _to_hal(stream):
    src = _block(_host(stream))
    # The registered HAL has no executable-lookup op. Use actual executable
    # arguments with symbol-reference attributes (one per distinct export).
    entries = {}
    for op in src.operations:
        if _name(op) == "stream.cmd_execute":
            cmd, = _block(op).operations
            entries.setdefault(cmd.attributes["entry_point"], len(entries))
    buf, exe, cb, fence, dev = [ir.Type.parse("!hal." + t) for t in
                                ("buffer", "executable", "command_buffer", "fence", "device")]
    hal, dst = _new_host_stage(stream, [exe] * len(entries), [buf], [ir.DictAttr.get({_ENTRY: e}) for e in entries])
    hal.operation.attributes[_CT_VIEW] = stream.operation.attributes[_CT_VIEW]
    i64 = ir.IntegerType.get_signless(64)
    values = {}
    with ir.InsertionPoint(dst):
        for op in src.operations:
            name = _name(op)
            if name == "stream.resource_alloc":
                device = _op("hal.device_get", results=[dev], device_id=op.attributes["owner_device"]).result
                length = _constant(int(op.attributes["length"]), i64)
                values[op.result] = _op("hal.allocator_allocate", [device, length], [buf], usage_flags=_integer(7, 32)).result
            elif name == "stream.resource_subview":
                source, = op.operands
                offset = int(op.attributes["checked_abs_offset"]) - int(source.owner.attributes["checked_abs_offset"])
                bounds = [_constant(n, i64) for n in (offset, int(op.attributes["length"]))]
                values[op.result] = _op("hal.buffer_subspan", [values[source], *bounds], [buf]).result
            elif name == "arith.constant":
                values[op.result] = _constant(_number(op.result), i64)
            elif name == "stream.timepoint_immediate":
                values[op.result] = _op("hal.fence_create", results=[fence]).result
            elif name == "stream.cmd_execute":
                body = _block(op)
                captured = dict(zip(body.arguments, list(op.operands)[1:], strict=True))
                buffer = _op("hal.command_buffer_create", [device], [cb]).result
                for cmd in body.operations:
                    _require(_name(cmd) == "stream.cmd_dispatch", f"unsupported stream command {_name(cmd)}")
                    ref = cmd.attributes["entry_point"]
                    sizes = list(cmd.attributes["operandSegmentSizes"])
                    _require(sizes[-1] == 0 and list(cmd.attributes["binding_access"]) == [0] * (sizes[-2] - 1) + [1],
                             "unsupported stream binding/constant ABI")
                    args = [values[captured[v]] for v in cmd.operands]
                    _op("hal.command_buffer_dispatch", [buffer, dst.arguments[entries[ref]], *args],
                        operandSegmentSizes=ir.DenseI32ArrayAttr.get([1, 1, *sizes]), entry_ordinal=_integer(0, 32),
                        **{_ID: cmd.attributes[_ID]})
                _op("hal.command_buffer_finalize", [buffer])
                values[op.result] = _op("hal.device_queue_execute", [device, values[op.operands[0]], buffer], [fence],
                                        queue=_integer(_queue(op.attributes["affinity"]), 32)).result
            elif name == "stream.timepoint_await":
                _op("hal.fence_await", [values[op.operands[0]]])
            elif name == "func.return":
                _op(name, [values[v] for v in op.operands])
            else:
                raise ValueError(f"S0 lowering: unsupported Stream host instruction {name}")
    hal.operation.verify()
    return hal


def _span(value, root, extent):
    sub = _def(value, "hal.buffer_subspan")
    base, off, length = sub.operands
    off, length = _number(off), _number(length)
    _require(base == root and 0 <= off and 0 < length <= extent - off, "binding outside the root arena")
    return off, length


def _arena(block):
    allocs = [op for op in block.operations if _name(op) == "hal.allocator_allocate"]
    _require(len(allocs) == 1, "expected one HAL arena")
    alloc = allocs[0]
    extent = _number(alloc.operands[1])
    _require(extent > 0 and extent % 6 == 0, "arena must hold three full ciphertexts")
    flat = block.owner.parent.attributes[_CT_VIEW].value
    _require(isinstance(flat, ir.RankedTensorType) and flat.rank == 1 and flat.has_static_shape
             and flat.encoding is None and isinstance(flat.element_type, ir.IntegerType)
             and flat.element_type.is_unsigned and flat.element_type.width in (32, 64)
             and flat.shape[0] * (flat.element_type.width // 8) == extent // 3,
             "flat ciphertext view does not match the arena")
    ret = block.operations[-1]
    _require(_name(ret) == "func.return" and len(ret.operands) == 1, "expected HAL result subspan")
    _require(_span(ret.operands[0], alloc.result, extent) == (extent * 2 // 3, extent // 3), "incorrect result subspan")
    return alloc, extent


def contracts(hal_module):
    """Yield static launch contracts in submission order, resolving HAL SSA.

    May be called on a reloaded module. No dependency on lower()'s Python
    state, original Flow operations, or their traversal order.
    """
    hal_module.operation.verify()
    host = _host(hal_module)
    block = _block(host)
    alloc, extent = _arena(block)
    device = alloc.operands[0]
    _require(_def(device, "hal.device_get").attributes["device_id"].value == "cpu0", "expected CPU device")
    poly = extent // 6
    writes = set()
    commands = {}
    previous = None
    awaited = None
    for op in block.operations:
        name = _name(op)
        if name == "hal.command_buffer_dispatch":
            cb = op.operands[0]
            _require(cb not in commands, "expected one dispatch per command buffer")
            commands[cb] = op
        elif name == "hal.device_queue_execute":
            dev, wait, cb = op.operands
            _require(dev == device and _def(cb, "hal.command_buffer_create").operands[0] == device,
                     "command buffer and arena must use the submitted device")
            if previous is None:
                _def(wait, "hal.fence_create")
            else:
                _require(wait == previous, "expected a linear fence chain")
            previous = op.result
            _require(cb in commands, "expected a recorded dispatch before submission")
            cmd = commands.pop(cb)
            ident = int(cmd.attributes[_ID])
            _require(ident == 6 + len(writes) and int(cmd.attributes["entry_ordinal"]) == 0,
                     "unexpected EXEC_META id or CPU entry ordinal")
            handle = cmd.operands[1]
            _require(isinstance(handle, ir.BlockArgument) and handle.owner == block, "expected executable parameter")
            ref = host.attributes["arg_attrs"][handle.arg_number][_ENTRY]
            entry = _entry(hal_module, ref)
            arity = len(_block(entry).arguments)
            _require(list(cmd.attributes["operandSegmentSizes"])[-2:] == [arity + 1, 0], "CPU binding count mismatch")
            dims = _geometry(list(cmd.operands)[2:9])
            bindings = [_span(v, alloc.result, extent) for v in list(cmd.operands)[9:]]
            _require(all(n == poly and off % poly == 0 for off, n in bindings), "expected full polynomial bindings")
            out = bindings[-1][0]
            _require(all(off < 4 * poly for off, n in bindings[:-1]) and out >= 4 * poly and out not in writes,
                     "invalid ciphertext input/output bindings")
            writes.add(out)
            queue = int(op.attributes["queue"])
            _require(0 <= queue <= 2, "unsupported queue")
            yield ident, *ref.value, dims[:3], dims[3:6], dims[6], queue, bindings
        elif name == "hal.fence_await":
            awaited, = op.operands
        else:
            _require(name in {"hal.device_get", "arith.constant", "hal.allocator_allocate", "hal.buffer_subspan",
                              "hal.fence_create", "hal.command_buffer_create", "hal.command_buffer_finalize", "func.return"},
                     f"unsupported HAL host instruction {name}")
    _require(not commands and len(writes) == 2 and awaited == previous, "incomplete HAL submission")


def _to_vm(hal, summary):
    host = _host(hal)
    _, extent = _arena(_block(host))
    view = ir.Type.parse("!vm.ref<8>")  # HEFRA_REF_HOST_VIEW
    i64 = ir.IntegerType.get_signless(64)
    module = ir.Module.create()
    with ir.InsertionPoint(module.body):
        vm = _op("vm.module", regions=1, sym_name=ir.StringAttr.get("s0"))
    decls = ir.Block.create_at_start(vm.regions[0])
    inputs = [view] * (3 if summary else 2)
    results = [view] * (2 if summary else 1)
    name = host.attributes["sym_name"]
    with ir.InsertionPoint(decls):
        fn = _op("vm.func", regions=1, sym_name=name, function_type=ir.TypeAttr.get(ir.FunctionType.get(inputs, results)))
        _op("vm.export", entry=ir.FlatSymbolRefAttr.get(name.value))
    body = ir.Block.create_at_start(fn.regions[0], inputs)
    imports = set()

    flat = hal.operation.attributes[_CT_VIEW]
    # HIM1 requires exact, static HOST_VIEW contracts. The optional S0 demo
    # summary port uses the extension's three-element f64 example vector.
    stats = ir.TypeAttr.get(ir.RankedTensorType.get([3], ir.F64Type.get()))

    def call(symbol, args, rets=(), *, views=()):
        if symbol not in imports:
            with ir.InsertionPoint(fn):
                sig = ir.FunctionType.get([v.type for v in args], rets)
                _op("vm.import", sym_name=ir.StringAttr.get(symbol), function_type=ir.TypeAttr.get(sig),
                    views=ir.ArrayAttr.get(views))
            imports.add(symbol)
        return _op("vm.call_import", args, rets, callee=ir.FlatSymbolRefAttr.get(symbol))

    with ir.InsertionPoint(body):
        def imm(n):
            return _op("vm.const_i64", results=[i64], value=_integer(n)).result

        zero = imm(0)
        a, b = body.arguments[:2]
        call("hal.upload", [zero, zero, a], views=[flat])
        call("hal.upload", [zero, imm(extent // 3), b], views=[flat])
        for ident, *_ in contracts(hal):
            call(f"hal.dispatch.{ident}.0", [])
        out = [call("hal.download_like", [zero, imm(2 * extent // 3), a], [view], views=[flat, flat]).result]
        if summary:
            out.append(call(_SUMMARY, [body.arguments[2]], [view], views=[stats, stats]).result)
        _op("vm.return", out)
    module.operation.verify()
    return module


def lower(flow_module, *, word_bytes: int, include_host_summary: bool):
    """Lower a verified, component-outlined Flow host to Stream, HAL and VM modules."""
    _require(type(include_host_summary) is bool, "expected boolean host summary option")
    with flow_module.context, ir.Location.unknown(flow_module.context):
        flow_module.operation.verify()
        stream = _to_stream(flow_module, *layout(flow_module, word_bytes), word_bytes)
        hal = _to_hal(stream)
        return stream, hal, _to_vm(hal, include_host_summary)
