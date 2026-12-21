"""Private C2 batch bridge. No retained native pointers or per-site callbacks."""
from itertools import islice
import os
from struct import Struct, error as StructError, pack as binary
import sys

from .._native.compiler_abi import (CompilerCapability, CompilerNativeError, CompilerStatus,
                                    CompilerUnsupportedError, compiler_backend)
from .._native.compile_limits import read_compile_limits

_U32 = Struct('<I')
_U64 = Struct('<Q')
_SPAN = Struct('<IIQQ')


def backend():
    # Pure-Python tools (including HDS inspection) must not load/build MLIR.
    mode = compiler_backend() if 'HEFRA_COMPILER_BACKEND' in os.environ else 'native'
    if mode == 'python' or 'hefra.mlir' not in sys.modules:
        return 'python'
    from ..mlir import _registration
    if not _registration._compiler_capabilities_v1() & CompilerCapability.PHYSICAL_PLAN:
        return 'python'
    return mode


def _run(control, module=None, *, layouts=None, images=b''):
    from ..mlir import _registration as reg, ir
    if module is None:
        # ABI v1 requires a module even for table-only requests. Use a private
        # empty builtin module; never retain a compilation's owner or context.
        ctx = ir.Context.current or ir.Context()
        module = ir.Module.create(ir.Location.unknown(ctx))
    try:
        handle, result = reg._physical_begin_v1(module, bytes(control), (), read_compile_limits())
        try:
            if layouts is not None:
                result = reg._physical_bind_v1(handle, bytes(layouts))
            final = reg._physical_finish_v1(handle, images, b'')
            return final if control[:4] == b'C2D1' else result
        finally:
            reg._physical_release_v1(handle)
    except CompilerNativeError as exc:
        if exc.status == CompilerStatus.MEMORY_LIMIT:
            raise MemoryError(exc.diagnostic) from exc
        if exc.status in (CompilerStatus.INVALID_ARGUMENT, CompilerStatus.DIAGNOSTIC):
            raise ValueError(exc.diagnostic) from exc
        raise


def pack(sizes, starts, ends):
    """Standalone interface to the same allocator used directly by Flow."""
    data = bytearray(binary('<4sI', b'C2A1', len(sizes)))
    interval = Struct('<qqQ').pack
    try:
        for v, n in sizes.items():
            data.extend(interval(starts[v], ends[v], n))
    except StructError as exc:
        raise ValueError('invalid arena interval') from exc
    report, _, _ = _run(data)
    peak, *offsets = (x for x, in _U64.iter_unpack(report))
    by_id = dict(zip(sizes, offsets, strict=True))
    return {v: by_id[v] for v in sorted(sizes, key=starts.__getitem__)}, peak


def _text(value):
    raw = value.encode('utf-8')
    return _U32.pack(len(raw)) + raw


def _ids(values, fmt='Q'):
    return binary(f'<I{len(values)}{fmt}', len(values), *values)


def _catalogue(data, parameters, *, source=False):
    data.extend(_U32.pack(len(parameters)))
    for rec in parameters:
        data.extend(_text(rec['scope']) + _text(rec['key']) + _U64.pack(rec['byte_length']))
        if source:
            evk = rec.get('evk', {})
            if 'storage' in evk:
                data.extend(_text(evk['storage']['scheme_id']))
                data.extend(_ids(evk['basis']) + _ids(evk['active_digits'], 'I'))
            else:
                data.extend(_U32.pack(0))


class _Replay:
    """Shadow only: never run ParamPlanner or an external provider twice."""
    def __init__(self, planner):
        self.planner = planner
        self.assigned = {}

    def __getattr__(self, name):
        return getattr(self.planner, name)

    def external(self, op):
        return self.assigned[op][1]

    def encode(self, op):
        return self.assigned[op]


def stream(flow, ctx, width, params, num_slots, hw, policy, mode, oracle):
    from ..mlir import ir
    from ._native_mlir import _block, _host
    from ._native_stream import _canonical_pt
    if num_slots is not None and (type(num_slots) is not int or num_slots <= 0):
        raise ValueError('parameter slot count must be positive')
    view = ('off', 'arena', 'auto', 'resident').index(policy.pt_view) if policy and params.word_bytes == width else 0
    replay = _Replay(params) if mode == 'shadow' else None
    refs = bytearray()
    # Only ParamPlanner owns payload authorization and route selection. Visit
    # names, not dispatch attributes, SSA operands, use lists or port types.
    for item in _block(_host(flow)).operations:
        op = item.operation
        name = op.name
        if name == 'rns.encode_ckks':
            route, p = params.encode(op)
        elif name in ('rns.pt_ref', 'rns.evk_ref'):
            p = params.external(op)
            route = params.parameters[p]['scope']
        else:
            continue
        if replay is not None:
            replay.assigned[op] = route, p
        canonical = view >= 2 and route == 'pt' and _canonical_pt(op.result, params, p)
        refs.extend(binary('<II', p, canonical))
    limit = max(1, len(params.parameters))
    data = bytearray(binary('<4s7I', b'C2L1', ctx.N, width, hw.compute_units if hw else 1,
                            view, policy.ks_width if policy else 1, min(limit, num_slots or limit), replay is not None))
    data.extend(_ids(ctx.working_prime_universe))
    data.extend(_U32.pack(len(ctx.digit_partition)))
    for row in ctx.digit_partition:
        data.extend(_ids(row))
    _catalogue(data, params.parameters, source=True)
    data.extend(_U32.pack(len(refs)//8))
    data.extend(refs)
    report, code, _ = _run(data, flow)
    result = ir.Module.parse(code)
    if replay is not None:
        from ._cpp_fusion import _compare
        evidence = []
        _compare('physical Stream', oracle(replay, evidence), result)
        if evidence != list(Struct('<qqQQ').iter_unpack(report)):
            raise AssertionError('Flow liveness, sizes or arena offsets differ from Python')
    return result


def hal(stream, mode, oracle):
    from ..mlir import ir
    try:
        _, code, _ = _run(b'C2H1', stream)
    except CompilerUnsupportedError:  # preflight: sync host or linked external dispatch
        return oracle(stream)
    result = ir.Module.parse(code)
    if mode == 'shadow':
        from ._cpp_fusion import _compare
        _compare('logical HAL', oracle(stream), result)
    return result


def resolve(hal, ctx, parameters, mode, oracle):
    from ..mlir import ir
    from ._native_hal import kernel
    from ._native_kernels import check_ntt_crt_dispatch
    data = bytearray(b'C2R1')
    _catalogue(data, parameters)
    report, _, _ = _run(data, hal)
    symbols = ir.SymbolTable(hal.operation)
    roots, loads, order, kernels, sites, launches = {}, [], [], [], [], []
    pos = 0
    while pos < len(report):
        tag, = _U32.unpack_from(report, pos)
        pos += 4
        if tag == 0:
            root, n = _ROOT.unpack_from(report, pos)
            pos += _ROOT.size
            roots[root] = n
        elif tag == 1:
            p, slot = _PAIR.unpack_from(report, pos)
            pos += _PAIR.size
            order.append(('param.load_slot', p, slot))
            loads.append((p, slot))
        elif tag == 2:
            dims = _DIMS.unpack_from(report, pos)
            pos += _DIMS.size
            launch = dims[:3], dims[3:6], dims[6]
            ref = ir.SymbolRefAttr.get([f'm0_k{len(kernels)}', 'entry'])
            entry = kernel(hal, ref, ctx, launch, symbols=symbols)
            if not isinstance(entry[0], tuple) and 'hefra.ntt_crt' in entry[0].attributes:
                check_ntt_crt_dispatch(entry, ctx, report[pos:pos+dims[7]])
            pos += dims[7]
            kernels.append(entry)
            launches.append(launch)
        elif tag == 3:
            ordinal, n = _PAIR.unpack_from(report, pos)
            pos += _PAIR.size
            end = pos + n * _SPAN.size
            bindings = list(_SPAN.iter_unpack(report[pos:end]))
            pos = end
            order.append(('hal.dispatch', len(sites)))
            sites.append((ordinal, f'k{ordinal}', *launches[ordinal], bindings))
        elif tag == 4:
            n, = _U32.unpack_from(report, pos)
            pos += 4
            if pos + 16*n != len(report):
                raise RuntimeError('invalid HAL result table')
            results = [(0, off, size) for off, size in _RESULT.iter_unpack(report[pos:])]
            actual = order, results, kernels, sites, roots, loads, []
            if mode == 'shadow' and actual != oracle():
                raise AssertionError('physical HAL resolution differs from Python')
            return actual
        else:
            raise RuntimeError('unknown HAL report record')
    raise RuntimeError('missing HAL results')


_ROOT = Struct('<IQ')
_PAIR = Struct('<II')
_DIMS = Struct('<8I')
_RESULT = Struct('<QQ')


def _recipe(planner, entry, ports, evk, schema):
    """Specialize once on *distinct* symbolic whole ports, never real addresses.

    The reference planner owns typed body checks, table first-use order and
    scratch high water. Actual aliasing is unknown until native bind. Even
    identical RO operands need distinct relocations for later invocations.
    """
    from ._native_math import require
    nreads, count = len(entry[1]), len(entry[1]) + len(entry[2])
    require(len(ports) == count + bool(entry[3]), 'CUDA logical binding count mismatch')
    symbolic, end = [], 0
    for _, fmt, _, size in ports[:count]:
        require(size > 0, 'invalid CUDA logical binding format or extent')
        symbolic.append((0, fmt, end, size))
        end += (size + 63) & -64
    # The schedule budget is charged during replay, including the init cost
    # at first use and credits from earlier cross-site down/add fusions.
    planner.site_count = 0
    planner.site(entry, symbolic + ports[count:], None, evk)
    schema.extend(binary('<3I', count, nreads, len(planner.group)))
    for _, fmt, _, size in symbolic:
        schema.extend(_ROOT.pack(fmt, size))
    for launch in planner.group:
        schema.extend(_U32.pack(len(launch.bindings)))
        for (r, fmt, off, size), align, rw in zip(launch.bindings, launch.aligns, launch.access, strict=True):
            parent = 0
            if not r:
                parent = next(i for i, (_, _, start, n) in enumerate(symbolic) if start <= off and off+size <= start+n)
                off -= symbolic[parent][2]
            schema.extend(binary('<IIQQIII', r, fmt, off, size, parent, align, rw))
    return tuple(planner.group), count


def cuda(planner, kernels, sites, evks):
    from ._native_cuda_kernels import CudaPlan, Launch
    from ._native_math import require
    require(len(sites) <= planner.site_limit, 'expanded CUDA plan exceeds the HDS1 site limit')
    schema, rows = bytearray(b'C2C1' + bytes(8)), bytearray()
    recipes, selections = {}, []
    emit = _SPAN.pack
    for i, (ordinal, _, _, _, _, operands) in enumerate(sites):
        require(0 <= ordinal < len(kernels), 'unknown logical CUDA kernel ordinal')
        layout = evks.get(i)
        key = ordinal, (layout.basis, layout.digits, layout.size) if layout is not None else None
        before = len(planner.init)
        if key not in recipes:
            group, n = _recipe(planner, kernels[ordinal], list(operands), layout, schema)
            recipes[key] = len(recipes), group, n, len(operands)
        index, group, n, expected = recipes[key]
        require(len(operands) == expected, 'CUDA logical binding count mismatch')
        selections.append((group, len(planner.init) - before))
        rows.extend(_U32.pack(index))
        try:
            for span in operands[:n]:
                rows.extend(emit(*span))
        except StructError as exc:
            raise ValueError('invalid CUDA logical binding format or extent') from exc
    _PAIR.pack_into(schema, 4, len(recipes), len(sites))
    expanded, _, _ = _run(schema, layouts=rows)
    spans = _SPAN.iter_unpack(expanded)
    groups = []
    planner.site_count = 0
    for site, (recipe, new_init) in zip(sites, selections, strict=True):
        planner.site_count += len(recipe) + new_init
        require(planner.site_count <= planner.site_limit, 'expanded CUDA plan exceeds the HDS1 site limit')
        planner.group = []
        for t in recipe:
            parent = None
            if t.first_read_parent is not None and site[-1][0][0] == 0:
                parent = tuple(site[-1][0])
            bindings = tuple(islice(spans, len(t.bindings)))
            if len(bindings) != len(t.bindings):
                raise RuntimeError('truncated CUDA expansion')
            planner.group.append(Launch(t.image, t.name, t.grid, t.block, t.shared, bindings, t.access,
                                        t.aligns, t.constants, t.pt_readers, parent))
        # This cross-site rule depends on real offsets, including last reads.
        planner.fuse_down_add(groups)
        groups.append(tuple(planner.group))
    if next(spans, None) is not None:
        raise RuntimeError('unexpected CUDA expansion size')
    return CudaPlan(tuple(planner.init), tuple(groups), planner.persist.peak, planner.scratch.peak)


def scheduled(skeleton, sites, first):
    from ..mlir import ir
    data = bytearray(binary('<4sI', b'C2S1', first))
    header, span = Struct('<10I').pack, Struct('<IIQQI').pack
    names = {}
    for _, s, _, _ in islice(sites, first, None):
        if s.name not in names:
            names[s.name] = _text(s.name)
        data.extend(names[s.name])
        data.extend(header(s.image, len(s.bindings), len(s.constants), *s.grid, *s.block, s.shared))
        for binding, rw in zip(s.bindings, s.access, strict=True):
            data.extend(span(*binding, rw))
        data.extend(binary(f'<{len(s.constants)}Q', *s.constants))
    _, code, _ = _run(data, skeleton)
    return ir.Module.parse(code)


def validate_commands(stream):
    _run(b'C2V1', stream)


def hds(records, count):
    data = bytearray()
    for i, record in enumerate(records):
        if i >= count:
            raise ValueError('HDS1 record count mismatch')
        data.extend(_U32.pack(len(record)))
        data.extend(record)
    return _run(binary('<4sII', b'C2D1', count, 0), images=data)[0]


def cuda_hds(images, sites, columns, ordinals, cuda_ids):
    """Pass compact checked launch columns, not padded v3 wire records."""
    from ._native_math import require
    from ._native_wire import uint
    schema = bytearray(binary('<4sII', b'C2D1', len(sites), len(ordinals)))
    entries = {}
    for (image, name), ordinal in ordinals.items():
        k = images[image][1][name]
        block, access, aligns = tuple(k['fixed_block_dim']), tuple(k['binding_access']), tuple(k['binding_min_align'])
        n, c = k['binding_count'], k['constant_count']
        entries[image, name] = len(entries), block, access, aligns, n, c, Struct(f'<{c}Q').pack
        schema.extend(binary('<8I', cuda_ids(image)[0], ordinal, *block, k['max_dynamic_shared_bytes'], c, n))
        schema.extend(_text(name))
        schema.extend(bytes(k['binding_format']))
    header, span = Struct('<8I').pack, _SPAN.pack
    data = bytearray()
    for row in sites:
        init, s = row[0], row[1]
        rank, queue = (row[2], row[3]) if columns == 4 else (0, 0)
        require(type(init) is bool, 'expected boolean init_only flag')
        index, block, access, aligns, n, c, constants = entries[s.image, s.name]
        if (s.block != block or s.access != access or s.aligns != aligns or len(s.bindings) != n or
                len(s.constants) != c or s.shared > images[s.image][1][s.name]['max_dynamic_shared_bytes']):
            raise ValueError(f'CUDA launch disagrees with contract: {s.name}')
        data.extend(header(index, init, uint(rank, 32), uint(queue, 32), *s.grid, s.shared))
        for binding in s.bindings:
            data.extend(span(*binding))
        data.extend(constants(*s.constants))
    return _run(schema, images=data)[0]
