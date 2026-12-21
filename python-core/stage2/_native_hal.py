"""Lower explicit Stream resources, captures and timepoints into HAL SSA."""
from ..mlir import ir
from ._native_mlir import _block, _constant, _host, _integer, _new_host_stage, _number, _op
from ._native_geometry import LaunchGeometry
from ._native_kernels import workspace_size
from ._native_math import require
from ._native_stream import _types

_IO = ('hefra.input_offsets', 'hefra.input_lengths', 'hefra.naive_arena_bytes')


def to_hal(stream):
    from . import _cpp_physical
    mode = _cpp_physical.backend()
    if mode != 'python':
        return _cpp_physical.hal(stream, mode, _python_to_hal)
    return _python_to_hal(stream)


def _python_to_hal(stream):
    host = _host(stream)
    dev, buf, exe, cb, fence = map(ir.Type.parse, ('!hal.device', '!hal.buffer', '!hal.executable',
                                                     '!hal.command_buffer', '!hal.fence'))
    nresults = len(host.attributes['function_type'].value.results)
    require(nresults > 0, 'expected at least one Stream result')
    module, dst = _new_host_stage(stream, [exe], [buf] * nresults)
    for key in _IO:
        dst.owner.attributes[key] = host.attributes[key]
    env = {}
    i64 = ir.IntegerType.get_signless(64)
    with ir.InsertionPoint(dst):
        constants = {}

        def imm(n):
            if n not in constants:
                constants[n] = _constant(n, i64)
            return constants[n]

        owners = {v.attributes['owner_device'] for v in _block(host).operations if v.operation.name == 'stream.resource_alloc'}
        owner, = owners
        device = _op('hal.device_get', results=[dev], device_id=owner).result
        for view in _block(host).operations:
            op = view.operation
            a = op.attributes
            args = [env[v] for v in op.operands]
            if op.name == 'stream.resource_alloc':
                value = _op('hal.allocator_allocate', [device, imm(int(a['length']))], [buf],
                            usage_flags=_integer(7, 32), **{'hefra.resource': a['alloc_id']}).result
            elif op.name == 'stream.resource_subview':
                value = _op('hal.buffer_subspan', [*args, imm(int(a['checked_abs_offset'])), imm(int(a['length']))],
                            [buf]).result
            elif op.name == 'arith.constant':
                value = imm(_number(op.result))
            elif op.name == 'stream.timepoint_immediate':
                value = _op('hal.fence_create', results=[fence]).result
            elif op.name == 'stream.sync_host_call':
                value = _op('hal.sync_host_call', args, [fence], binding=a['binding']).result
            elif op.name == 'stream.sync_buffer_call':
                value = _op('hal.sync_buffer_call', args, [fence], site_id=a['site_id'],
                            operandSegmentSizes=a['operandSegmentSizes'], **{'hefra.binding': a['hefra.binding']}).result
            elif op.name == 'stream.param_load':
                slot, wait = args
                value = _op('hal.device_queue_param_load', [device, slot, wait], [fence], queue=_integer(0, 32),
                            **{k: a[k] for k in ('scope', 'key', 'spans', 'hefra.param')}).result
            elif op.name == 'stream.cmd_execute':
                body = _block(op)
                captures = dict(zip(body.arguments, args[1:], strict=True))
                cmd, = body.operations
                require(cmd.operation.name == 'stream.cmd_dispatch', 'expected exactly one dispatch per submit')
                c = cmd.attributes
                cbv = _op('hal.command_buffer_create', [device], [cb]).result
                _op('hal.command_buffer_dispatch', [cbv, dst.arguments[0], *(captures[v] for v in cmd.operands)],
                    entry_ordinal=c['hefra.ordinal'], operandSegmentSizes=ir.DenseI32ArrayAttr.get(
                        [1, 1, *c['operandSegmentSizes']]), **{'hefra.formats': c['hefra.formats'],
                        'hefra.entry': c['entry_point'], 'hefra.access': c['binding_access']})
                _op('hal.command_buffer_finalize', [cbv])
                value = _op('hal.device_queue_execute', [device, args[0], cbv], [fence], queue=_integer(0, 32)).result
            elif op.name == 'stream.timepoint_await':
                _op('hal.fence_await', args)
                continue
            elif op.name == 'func.return':
                _op(op.name, args)
                continue
            else:
                raise ValueError(f'unsupported Stream operation {op.name}')
            env[op.result] = value
    module.operation.verify()
    return module


def kernel(hal, ref, ctx, launch, *, symbols=None):
    """Resolve the actual HAL symbol reference, including the selected encoding cut."""
    symbol, entry = ref.value
    if symbols is None:
        symbols = ir.SymbolTable(hal.operation)
    exe = symbols[symbol].operation
    fn = ir.SymbolTable(exe)[entry].operation
    b = _block(fn)
    impl = exe
    if 'hefra.primitive' in exe.attributes:
        primitive, _ = b.operations
        impl = primitive.operation
        mode = exe.attributes['hefra.primitive'].value
        if impl.name == 'rns.encode_ckks':
            impl = (impl, mode)
        else:
            require(impl.name == mode, 'primitive symbol contract mismatch')
    outputs = _types(b.operations[-1].operands)
    geometry = LaunchGeometry(*launch, *(int(exe.attributes['hefra.' + k]) for k in
                                         ('tile_n', 'local_scratch_bytes', 'local_scratch_align')))
    return impl, _types(b.arguments), outputs, workspace_size(impl, ctx), geometry
