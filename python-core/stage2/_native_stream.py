"""Resolve the verified Flow host and pack its MLIR SSA values into Stream resources."""
from math import prod

from ..mlir import inspect_attr, inspect_type, ir
from ._native_mlir import _block, _constant, _host, _integer, _op
from ._native_fusion import basis_conv_auto
from ._native_geometry import CRT_LIFTS, plan_geometry, read_launch_geometry
from ._native_kernels import scratch_count, workspace_size
from ._native_math import require
from ._native_schedule import _python_pack, pack, prefetch
from ._sync_host import LinkedHostEntry


def _attrs(op):
    return dict(op.attributes)


def _types(vs):
    return tuple(v.type for v in vs)


def _info(t):
    if isinstance(t, ir.RankedTensorType) and not t.rank:
        t = t.element_type
    return inspect_type(t)


def _size(v, ctx, width):
    if isinstance(v.type, ir.RankedTensorType) and v.type.rank and isinstance(v.type.element_type, ir.IntegerType):
        bits = v.type.element_type.width
        require(v.type.has_static_shape and bits in (32, 64), 'invalid integral accumulator')
        return prod(v.type.shape)*(bits//8)
    t = _info(v.type)
    require(t and t['kind'] in ('rns.poly', 'rns.ct', 'rns.pt'), 'expected a static RNS data port')
    return width * ctx.N * len(t['basis']) * t.get('ncomp', 1)


def _function(symbol, inputs, outputs):
    return _op('func.func', regions=1, sym_name=ir.StringAttr.get(symbol),
               function_type=ir.TypeAttr.get(ir.FunctionType.get(inputs, outputs)))


def _entry(module, ordinal, impl, ins, outs, route, geometry, attrs):
    """Materialize the device implementation in the output module's symbol table."""
    symbol = f'm0_k{ordinal}'
    with ir.InsertionPoint(module.body):
        if impl.name == 'flow.executable':
            exe = impl.clone()
            exe.attributes['hefra.flow_symbol'] = impl.attributes['sym_name']
            exe.attributes['sym_name'] = ir.StringAttr.get(symbol)
        else:
            exe = _op('flow.executable', regions=1, sym_name=ir.StringAttr.get(symbol),
                      **{'hefra.primitive': ir.StringAttr.get(route or impl.name)})
            with ir.InsertionPoint(ir.Block.create_at_start(exe.regions[0])):
                _op('flow.executable_export', entry=ir.FlatSymbolRefAttr.get('entry'))
                fn = _function('entry', ins, outs)
            b = ir.Block.create_at_start(fn.regions[0], ins)
            with ir.InsertionPoint(b):
                op = _op(impl.name, b.arguments, outs, **attrs)
                _op('func.return', op.results)
    # The launch operands belong to the site; these constants specialize
    # the executable and travel with its symbol through HAL cloning.
    for field in ('tile_n', 'local_scratch_bytes', 'local_scratch_align'):
        exe.attributes[f'hefra.{field}'] = _integer(getattr(geometry, field))
    return ir.SymbolRefAttr.get([symbol, 'entry'])


def lower_tensor_transfer(op, placements, target, commands, hcg):
    """Bufferize a placed Flow transfer into the ranked Stream schedule.

    The allocator supplies exact (rank, resource, byte offset, byte length)
    views for the input and result SSA values. A padded shard is not a dense
    tensor: the layout planner must split it into contiguous rows first.
    """
    from ._native_communication import append_transfer
    require(op.name == 'flow.tensor_transfer' and op.verify(), 'expected a verified Flow tensor transfer')
    require(op.attributes['route'].value == target.transport, 'transfer route disagrees with target')
    ty = op.result.type
    require(isinstance(ty, ir.RankedTensorType) and ty.has_static_shape and
            isinstance(ty.element_type, ir.IntegerType) and ty.element_type.width == target.width * 8,
            'expected a static tensor of target residue words')
    size = prod(ty.shape) * target.width
    endpoints = []
    for value, attr in ((op.operands[0], 'src_affinity'), (op.result, 'dst_affinity')):
        require(value in placements, 'missing transfer placement')
        rank, resource, offset, length = placements[value]
        loc = inspect_attr(op.attributes[attr])
        require(0 <= rank < len(target.devices) and loc['device'] == target.devices[rank] and loc['queues'] == [0],
                'transfer affinity disagrees with placement')
        require(length == size, 'non-contiguous or wrong-size transfer placement')
        endpoints.append((rank, (resource, 0, offset, length)))
    (src, send), (dst, recv) = endpoints
    append_transfer(commands, hcg, src, dst, send, recv)


def _sites(src, external, materialized):
    """Materialize slot-backed PTs with the normal pt_unpack copy kernel.

    This is a real scheduled parameter read, including slab/slot dependencies.
    Only the resulting arena allocation can escape into the callback. Online
    encodes already produce an arena value and need no copy.
    """
    from ..stage1._native_contracts import _basis_attr
    for view in list(src.operations):
        op = view.operation
        if op.name == 'flow.buffer_call':
            for v in op.operands:
                if v not in external or v in materialized:
                    continue
                t = _info(v.type)
                require(t['kind'] == 'rns.pt', 'only plaintext slots can be borrowed')
                ty = ir.Type.parse(f"!rns.poly<ctx={ir.FlatSymbolRefAttr.get(t['ctx'])}, "
                                   f"basis={_basis_attr(t['basis'])}, domain=ntt>")
                with op.location, ir.InsertionPoint(op):
                    copy = _op('rns.pt_unpack', [v], [ty])
                materialized[v] = copy.result
                yield copy
        yield op


def _pt_readers(src, out, ctx, width):
    """Count distinct logical whole-polynomial RO sites, following Flow boxing only.

    No uses is NOT a proof: _sites creates copies with implicit buffer_call
    readers. A host/public/unknown use anywhere rejects the entire alias.
    """
    pt, poly = _info(src.type), _info(out.type)
    if not (pt['kind'] == 'rns.pt' and poly['kind'] == 'rns.poly' and
            pt['ctx'] == poly['ctx'] and pt['basis'] == poly['basis'] and
            pt['domain'] == poly['domain'] == 'ntt' and
            _size(src, ctx, width) == _size(out, ctx, width) == width * ctx.N * len(pt['basis'])):
        return 0
    pending, readers = [out], set()
    while pending:
        for use in pending.pop().uses:
            user = use.owner.operation
            if user.name == 'builtin.unrealized_conversion_cast':
                pending.append(user.result)
            elif user.name in ('rns.poly_add', 'rns.poly_sub', 'rns.poly_neg', 'rns.poly_mul', 'rns.poly_madd',
                               'rns.automorphism', 'rns.drop_limbs', 'rns.intt', 'rns.ct_pack', 'flow.dispatch'):
                readers.add(user)
            else:
                return 0
    return len(readers)


def _canonical_pt(src, params, index):
    """Prove the logical item canonical *before* it can become part of a raw slab."""
    rec = params.parameters[index]
    pt = _info(src.type)
    ctx, width = params.ctx, params.word_bytes
    desc = rec['descriptor']
    catalog = ctx.working_prime_universe + ctx.ordered_P
    if not (rec['scope'] == 'pt' and rec['byte_length'] == _size(src, ctx, width) and
            desc.get('context_id') == ctx.context_id and desc.get('residue_format') == f'canonical_u{8*width}_le' and
            desc.get('scale_bits') == f"{pt['scale_bits']:016x}" and
            desc.get('ordered_prime_ids') == [catalog.index(q) for q in pt['basis']]):
        return False
    if src.owner.name == 'rns.encode_ckks':
        return True  # ParamPlanner's offline encoder produces canonical residues.
    if src.owner.name != 'rns.pt_ref':
        return False
    # Gate 1B checks the type and size, not arbitrary same-width PT words.
    # Only narrowing and staged QP sources already checked every residue.
    if src.owner.attributes['pt_id'].value in params._qp:
        return True
    if int(src.owner.attributes['byte_len']) != rec['byte_length']:
        return width == 4 and int(src.owner.attributes['byte_len']) == 2 * rec['byte_length']
    import numpy as np
    from ._native_params import _verified_bytes
    data = _verified_bytes(rec, params._sources[index])
    rows = np.frombuffer(data, dtype=f'<u{width}').reshape(len(pt['basis']), ctx.N)
    return all(int(row.max()) < q for row, q in zip(rows, pt['basis'], strict=True))


def _basis_conv_shape(impl, ctx):
    if impl.name == 'flow.executable':
        # NTT-CRT has no logical scratch. The checked body removes exactly
        # the suffix after the retained rows, even with a trailing add.
        sig = ir.SymbolTable(impl)['entry'].attributes['function_type'].value
        limbs = len(_info(sig.results[0])['basis'])
        return len(_info(sig.inputs[0])['basis']) - limbs, limbs
    # scratch_count uses the same _crt_indices as CUDA projection, including
    # the active intersection of a global digit and the full ModRaise basis.
    return scratch_count(impl, ctx), len(_info(impl.result.type)['basis'])


def to_stream(flow, ctx, width, params, num_slots, slot_bytes, *, hw=None, force_single_workgroup=False,
              reusable_slots=False, externals=None, fusion_policy=None, cuda_sm=None):
    from . import _cpp_physical

    def oracle(planner, evidence=None):
        return _python_to_stream(flow, ctx, width, planner, num_slots, slot_bytes, hw, force_single_workgroup,
                                 reusable_slots, externals, fusion_policy, evidence)

    native = reusable_slots and not externals and not force_single_workgroup and slot_bytes is None
    mode = _cpp_physical.backend() if native else 'python'
    stream = (oracle(params) if mode == 'python' else
              _cpp_physical.stream(flow, ctx, width, params, num_slots, hw, fusion_policy, mode, oracle))
    # Attach physical policy only to the outlined copies, after either Stream
    # builder. HAL clones these into both the v2 and ranked CUDA planners.
    # Never inherit a fusion request from the input artifact.
    if reusable_slots:
        mode = fusion_policy.basis_conv if fusion_policy is not None else 'off'
        if mode == 'auto':
            # The image is specialized on the complete Q || P catalogue,
            # not the subset of primes visible at one conversion.
            prime_bits = max(ctx.working_prime_universe + ctx.ordered_P).bit_length()
        for view in stream.body.operations:
            exe = view.operation
            if exe.name != 'flow.executable':
                continue
            if 'hefra.primitive' in exe.attributes and exe.attributes['hefra.primitive'].value in CRT_LIFTS:
                impl = _block(ir.SymbolTable(exe)['entry']).operations[0].operation
            elif 'hefra.ntt_crt' in exe.attributes:
                impl = exe
            else:
                continue
            if mode == 'on' or (mode == 'auto' and basis_conv_auto(
                    cuda_sm, ctx.N, width, prime_bits, *_basis_conv_shape(impl, ctx))):
                impl.attributes['hefra.basis_conv'] = ir.UnitAttr.get()
            elif 'hefra.basis_conv' in impl.attributes:
                del impl.attributes['hefra.basis_conv']
    return stream


def _python_to_stream(flow, ctx, width, params, num_slots, slot_bytes, hw, force_single_workgroup,
                      reusable_slots, externals, fusion_policy, evidence):
    pt_view = fusion_policy.pt_view if fusion_policy is not None else 'off'
    fn = _host(flow)
    src = _block(fn)
    # 'resident' excludes streaming at policy validation. With only one
    # possible mount even budgeted auto must dedicate it or reject the plan.
    # This proof also works before v2 (single-queue) and cyclic rank binding.
    sole_mount = reusable_slots and pt_view == 'resident' and sum(
        v.operation.name in ('rns.pt_ref', 'rns.evk_ref', 'rns.encode_ckks') for v in src.operations) == 1
    module = ir.Module.create()
    module.operation.attributes['rns.crypto_context'] = flow.operation.attributes['rns.crypto_context']
    fmt = 1 if width == 4 else 2
    starts = {v: -1 for v in src.arguments}
    ends = starts.copy()
    sizes = {v: _size(v, ctx, width) for v in src.arguments}
    inputs = list(src.arguments)
    # Slot references participate in scheduling but never in arena liveness.
    aliases, external, entries, sites, readers = {}, {}, {}, [], []
    max_work = 0
    affinity = flow.operation.attributes['flow.affinity']
    materialized = {}
    symbols = ir.SymbolTable(flow.operation)
    for op in _sites(src, external, materialized):
        route = None
        impl = op
        args, outputs = tuple(op.operands), tuple(op.results)
        if op.name == 'func.return':
            require(args and all((_info(v.type) or {}).get('kind') == 'rns.ct' for v in args),
                    'expected one or more returned ciphertexts')
            # Keep every ABI position, even when several resolve to the same live value.
            returned = [aliases.get(v, v) for v in args]
            for v in returned:
                ends[v] = len(sites)
            continue
        if op.name in ('arith.constant', 'rns.raw_ref'):
            continue
        if op.name == 'builtin.unrealized_conversion_cast':
            arg, = args
            require(_info(arg.type) == _info(op.result.type), 'invalid polynomial boxing cast')
            aliases[op.result] = aliases.get(arg, arg)
            continue
        if op.name in ('rns.pt_ref', 'rns.evk_ref'):
            external[op.result] = params.external(op)
            continue
        if op.name == 'rns.encode_ckks':
            route, index = params.encode(op)
            if route == 'pt':
                external[op.result] = index
                continue
        elif op.name == 'flow.dispatch':
            # Typed composites (MAC and NTT-CRT) capture whole SSA values here,
            # before slot scheduling and closed-interval arena placement. Only
            # the physical CUDA planner may split a capture into row slices.
            read_launch_geometry(args[:7])
            require(op.attributes['affinity'] == affinity, 'nonlocal CPU dispatch')
            symbol, entry = op.attributes['callee'].value
            require(entry == 'entry', 'unknown pointwise export')
            impl = symbols[symbol].operation
            args = args[7:]
        elif op.name in ('rns.opaque_call', 'flow.buffer_call'):
            multi = op.name == 'flow.buffer_call'
            binding = op.attributes['binding' if multi else 'hefra.host_binding'].value
            entry = (externals or {}).get(binding)
            require(isinstance(entry, LinkedHostEntry) and entry.v3 == multi, 'unresolved sync host binding')
            if multi:
                require((_types(args), _types(outputs)) == (entry.input_types, entry.output_types),
                        'changed buffer call port contract')
            # A closed interval for every output, including unused outputs,
            # prevents output/output and last-read/input aliasing at the call.
            t = len(sites)
            reads, writes = [], []
            for arg in args:
                v = materialized.get(arg, aliases.get(arg, arg))
                require(v in starts, 'missing buffer input materialization')
                ends[v] = t
                reads.append((0, fmt, v))
            for v in outputs:
                starts[v] = ends[v] = t
                sizes[v] = _size(v, ctx, width)
                writes.append((0, fmt, v))
            readers.append(())
            sites.append((None, binding, None, reads, writes))
            continue
        elif op.name == 'flow.extern_kernel':
            key = op.attributes['manifest_ref'].value
            entry = (externals or {}).get(key)
            require(entry is not None and entry.entry == op.attributes['callee'].value, 'unresolved external kernel')
            placed = getattr(entry, 'placement', None)
            loc = inspect_attr(op.attributes['affinity'])
            require((loc['device'] == placed.device and loc['queues'] == [0]) if placed is not None else
                    op.attributes['affinity'] == affinity, 'external dispatch affinity mismatch')
            g = entry.geometry
            require(read_launch_geometry(args[:7], allow_shared=True) == (g.grid, g.block, g.shared_bytes),
                    'external kernel geometry mismatch')
            args = args[7:]
        elif op.name not in ('rns.poly_neg', 'rns.poly_add', 'rns.poly_sub', 'rns.poly_mul', 'rns.poly_madd',
                             'rns.drop_limbs', 'rns.automorphism', 'rns.ntt', 'rns.intt', 'rns.mod_up', 'rns.mod_raise',
                             'rns.key_switch_inner', 'rns.mod_down', 'rns.embed_p', 'rns.rescale_last', 'rns.rescale_basis',
                             'rns.ct_pack', 'rns.ct_unpack', 'rns.pt_unpack', 'rns.mod_reduce'):
            raise ValueError(f'unsupported CPU instruction {op.name}')
        ins, outs = _types(args), _types(outputs)
        attrs = _attrs(impl)
        # Reader counts and file coordinates describe this physical plan, not
        # the logical program (which may have been rewritten by author passes).
        if op.name == 'rns.pt_unpack':
            attrs.pop('hefra.pt_readers', None)
        if op.name == 'rns.pt_unpack' and pt_view != 'off' and params.word_bytes == width:
            source = aliases.get(args[0], args[0])
            count = _pt_readers(source, op.result, ctx, width)
            if count and source in starts and getattr(source.owner, 'name', None) == 'rns.encode_ckks':
                # Only coeff/raw reach the arena. Keep the consumer's poly
                # signature, but extend the encoder's interval at EVERY use.
                aliases[op.result] = source
                continue
            if (count and reusable_slots and pt_view in ('resident', 'auto') and source in external
                    and _canonical_pt(source, params, external[source])):
                if sole_mount:
                    # Each real consumer now registers its own logical RO
                    # operand; parameter_uses/bind_parameters project it.
                    aliases[op.result] = source
                    continue
                # Neither logical_limit nor 'resident' alone proves permanence:
                # async streaming also plans unlimited logical slots, and
                # auto residency may evict. Keep a real scheduled fallback
                # until the initializer's final (rank, slot) map is known.
                attrs['hefra.pt_readers'] = _integer(count, 32)
        if op.name == 'rns.key_switch_inner':
            # Carry the resolved single-device cap on the outlined primitive.
            # Both v2 and the G=1 rank planner consume the same HAL clone.
            attrs.pop('hefra.ks_digits', None)
            attrs.pop('hefra.evk_source', None)
            if reusable_slots and fusion_policy is not None and fusion_policy.ks_width > 1:
                attrs['hefra.ks_digits'] = _integer(fusion_policy.ks_width, 32)
            # Bind before outlining: the cloned primitive sees only an entry
            # block argument, and equal EVK types can have different files.
            evk = params.parameters[external[args[-1]]]['evk']
            if 'storage' in evk:
                attrs['hefra.evk_source'] = ir.DictAttr.get(dict(
                    basis=ir.DenseI64ArrayAttr.get(evk['basis']), digits=ir.DenseI32ArrayAttr.get(evk['active_digits']),
                    scheme_id=ir.StringAttr.get(evk['storage']['scheme_id'])))
        key = (impl.name, ins, outs, tuple(sorted(attrs.items())), route)
        if key not in entries:
            i = len(entries)
            if impl.name == 'flow.executable' and 'hefra.ntt_crt' in attrs:
                # Verify the actual call types before they become byte spans.
                # Equal lengths alone cannot distinguish two ordered bases.
                fn_type = ir.SymbolTable(impl)['entry'].attributes['function_type'].value
                require(reusable_slots and fn_type == ir.FunctionType.get(ins, outs),
                        'invalid NTT-CRT dispatch placement or capture types')
            if op.name == 'flow.extern_kernel':
                # A flat ref names a linked image export, not a generated MLIR function.
                geometry, ref, work = entry.geometry, ir.FlatSymbolRefAttr.get(op.attributes['manifest_ref'].value), 0
            else:
                geometry = plan_geometry(impl.name, ctx.N, len(_info(outs[0])['basis']), width,
                                         scratch_count(impl, ctx), hw, force_single_workgroup=force_single_workgroup)
                ref = _entry(module, i, impl, ins, outs, route, geometry, attrs)
                work = workspace_size((impl, route) if route else impl, ctx)
            entries[key] = (i, ref, work, geometry)
            max_work = max(max_work, work)
        ordinal, ref, work, geometry = entries[key]
        reads = []
        for arg in args:
            v = aliases.get(arg, arg)
            if route or v in external:
                p = index if route else external[v]
                rec = params.parameters[p]
                form = {'coeff': 3, 'raw': 4}.get(rec['scope'], fmt)
                reads.append((p+2, form, rec['byte_length']))
            else:
                ends[v] = len(sites)
                reads.append((0, 0 if impl.name == 'rns.mod_reduce' else fmt, v))
        writes = [(0, fmt, v) for v in outputs]
        if work:
            writes.append((1, 0, work))
        for v in outputs:
            starts[v] = ends[v] = len(sites)
            sizes[v] = _size(v, ctx, width)
        readers.append(tuple(r-2 for r, _, _ in reads if r >= 2))
        sites.append((ordinal, ref, geometry, reads, writes))

    # ABI v1 maps each distinct parameter identity to a dedicated typed root.
    # Never silently allocate more physical slots than a caller's hard cap.
    nparams = len(params.parameters)
    num_slots = max(nparams, 1) if num_slots is None else num_slots
    if reusable_slots:
        from ._native_cuda_kernels import slot_schedule
        schedule, mappings, caps = slot_schedule(readers, params.parameters, num_slots)
    else:
        schedule = [(event, i, i) for event, i in prefetch(readers, num_slots)]
        require(nparams <= num_slots, 'HDS1 v1 needs one physical slot per parameter; slot count exceeds budget')
        caps = [p['byte_length'] for p in params.parameters]
    if slot_bytes is not None:
        require(type(slot_bytes) is int and slot_bytes > 0 and all(n <= slot_bytes for n in caps),
                'parameter does not fit slot byte capacity')
    # The shadow liveness oracle must not call the allocator under test.
    allocate = pack if evidence is None else _python_pack
    offsets, arena = allocate(sizes, starts, ends)
    if evidence is not None:
        evidence.extend((starts[v], ends[v], size, offsets[v]) for v, size in sizes.items())
    res, slot, tp = map(ir.Type.parse, ('!stream.resource<transient>', '!stream.resource<slot>', '!stream.timepoint'))
    with ir.InsertionPoint(module.body):
        host = _function(fn.attributes['sym_name'].value, [], [res] * len(returned))
    host.attributes['hefra.input_offsets'] = ir.DenseI64ArrayAttr.get([offsets[v] for v in inputs])
    host.attributes['hefra.input_lengths'] = ir.DenseI64ArrayAttr.get([sizes[v] for v in inputs])
    host.attributes['hefra.naive_arena_bytes'] = _integer(sum(sizes.values()))
    with ir.InsertionPoint(ir.Block.create_at_start(host.regions[0])):
        placement = inspect_attr(affinity)
        require(placement['queues'] == [0], 'CPU dispatch requires a single queue')
        owner = ir.FlatSymbolRefAttr.get(placement['device'])

        def extent(resource, off, length):
            return dict(owner_device=owner, alloc_id=_integer(resource), checked_abs_offset=_integer(off), length=_integer(length))

        roots, views = {}, {}
        for r, cap in enumerate((arena, max_work, *caps)):
            if cap:
                ty = slot if r >= 2 else res
                roots[r] = _op('stream.resource_alloc', results=[ty], **extent(r, 0, cap)).result

        def resource(r, off, length):
            key = r, off, length
            if key not in views:
                root = roots[r]
                views[key] = _op('stream.resource_subview', [root], [root.type], **extent(*key)).result
            return views[key]

        constants = {}

        def index_constant(n):
            if n not in constants:
                constants[n] = _constant(n, ir.IndexType.get())
            return constants[n]

        done = _op('stream.timepoint_immediate', results=[tp]).result
        for event, i, physical_slot in schedule:
            if event == 'load':
                p = params.parameters[i]
                span = ir.ArrayAttr.get([_integer(n) for n in (0, p['byte_length'], 0)])
                done = _op('stream.param_load', [roots[2+physical_slot], done], [tp], scope=ir.StringAttr.get(p['scope']),
                           key=ir.StringAttr.get(p['key']), spans=ir.ArrayAttr.get([span]), copy_affinity=affinity,
                           **{'hefra.param': _integer(i, 32)}).result
                continue
            ordinal, ref, geometry, reads, writes = sites[i]
            ports, formats, spans = [], [], []
            for j, (r, form, value) in enumerate((*reads, *writes)):
                if reusable_slots and r >= 2:
                    r = 2 + mappings[i][r-2]
                off, n = (offsets[value], sizes[value]) if r == 0 else (0, value)
                if j >= len(reads):
                    require(all(r != rr or end <= off or off+n <= start for rr, start, end in spans),
                            'aliased CPU dispatch result or workspace')
                spans.append((r, off, off+n))
                ports.append(resource(r, off, n))
                formats.append(form)
            if ordinal is None:
                if externals[ref].v3:
                    done = _op('stream.sync_buffer_call', [*ports, done], [tp], site_id=_integer(i),
                               operandSegmentSizes=ir.DenseI32ArrayAttr.get([len(reads), len(writes), 1]),
                               **{'hefra.binding': ir.StringAttr.get(ref)}).result
                else:
                    done = _op('stream.sync_host_call', [*ports, done], [tp], binding=ir.StringAttr.get(ref)).result
                continue
            geom = (*geometry.grid, *geometry.block, geometry.shared_bytes)
            operands = [index_constant(n) for n in geom] + ports
            captures = list(dict.fromkeys(operands))
            execute = _op('stream.cmd_execute', [done, *captures], [tp], regions=1, affinity=affinity)
            body = ir.Block.create_at_start(execute.regions[0], _types(captures))
            mapping = dict(zip(captures, body.arguments, strict=True))
            with ir.InsertionPoint(body):
                _op('stream.cmd_dispatch', [mapping[v] for v in operands], entry_point=ref,
                    binding_access=ir.DenseI8ArrayAttr.get([0]*len(reads)+[1]*len(writes)),
                    operandSegmentSizes=ir.DenseI32ArrayAttr.get([1]*7+[len(ports), 0]),
                    **{'hefra.ordinal': _integer(ordinal, 32), 'hefra.formats': ir.DenseI8ArrayAttr.get(formats)})
            done = execute.result
        _op('stream.timepoint_await', [done])
        _op('func.return', [resource(0, offsets[v], sizes[v]) for v in returned])
    module.operation.verify()
    return module
