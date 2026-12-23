"""Emit HFR0 bundles from verified VM SSA and static dispatch sites.

HIM1 describes imports, HVM1 describes their invocation, and HDS1 describes
launch geometry/bindings. None of these grant trust to an import or image.
"""

from collections.abc import Mapping
import heapq
from math import prod
import re
import struct

from .._native.ffi import serialize_sections
from ._native_hw import cuda_queue_count
from ._native_math import require as _require
from . import _hds, _native_wire as wire
from ._native_wire import canonical_json as _json, uint as _uint

# runtime/include/hefra_rt/{runtime.h,vm.h}
_VM_MAX_INSTRUCTIONS = 1 << 18
_VM_MAX_SECTION = 64 << 20
_HOST_VIEW = 8
_CONST, _RELEASE, _CALL_IMPORT, _RETURN = 1, 9, 15, 16
_DTYPES = {'i64': (1, 8), 'ui64': (2, 8), 'f64': (3, 8), 'i32': (4, 4),
           'f32': (5, 4), 'ui8': (6, 1), 'ui32': (7, 4)}

# Session-level builtins from runtime/src/c_api.cpp::prepare_vm. Counts are
# (i64 args, ref args, i64 results, ref results); all refs here are HOST_VIEW.
_INT_BUILTINS = {
    'hal.dispatch': 1, 'hal.dispatch_range': 2, 'param.load_slot': 2,
    'hal.dispatch_async': 3, 'hal.dispatch_range_async': 4,
    'param.load_slot_async': 5, 'param.load_slot_async_on': 6,
    'hal.fence_join': 3, 'hal.fence_await': 1, 'hal.collective_async': 3, 'hal.transfer_async': 3,
    'hal.fill_rank': 7, 'hal.copy_rank': 8,
    **{f'hal.dispatch_c{k}': k+1 for k in range(1, 5)},
    **{f'hal.dispatch_async_c{k}': k+3 for k in range(1, 5)},
}
_SCHEDULED_SIGNATURES = {name: (n, 0, 0, 0) for name, n in _INT_BUILTINS.items()}
_SCHEDULED_SIGNATURES.update({'hal.upload_rank': (5, 1, 0, 0), 'hal.download_like_rank': (4, 1, 0, 1)})
_SESSION_SIGNATURES = {'hal.upload': (2, 1, 0, 0), 'hal.download_like': (2, 1, 0, 1),
                       'hal.read_i64': (2, 0, 1, 0), 'hal.fill': (4, 0, 0, 0),
                       'hal.copy': (5, 0, 0, 0), 'param.load': (1, 0, 0, 0)}


def _sig(op):
    from ..mlir import ir
    return ir.FunctionType(ir.TypeAttr(op.attributes['function_type']).value)


def _is_ref(typ):
    from ..mlir import ir
    if isinstance(typ, ir.IntegerType) and typ.is_signless and typ.width == 64:
        return False
    _require(str(typ) == '!vm.ref<8>', f'unsupported VM slot type: {typ}')
    return True


def _signature(sig):
    counts = []
    for types in (sig.inputs, sig.results):
        refs = sum(_is_ref(t) for t in types)
        counts.extend((len(types) - refs, refs))
    _require(max(counts) <= 64, 'VM signature exceeds 64 slots per bank')
    return bytes(counts) + bytes([_HOST_VIEW] * (counts[1] + counts[3]))


def _view_contracts(decl, count):
    from ..mlir import ir
    views = decl.attributes['views'] if 'views' in decl.attributes else ()
    _require(isinstance(views, (ir.ArrayAttr, tuple)) and len(views) == count,
             'vm.import needs one static views contract per HOST_VIEW')
    data = bytearray()
    for attr in views:
        t = ir.TypeAttr(attr).value
        _require(isinstance(t, ir.RankedTensorType) and t.encoding is None and t.has_static_shape and t.rank <= 8,
                 'expected an unencoded static tensor HOST_VIEW contract of rank <= 8')
        elem = str(t.element_type)
        _require(elem in _DTYPES, f'unsupported HOST_VIEW element type: {elem}')
        dtype, size = _DTYPES[elem]
        _require(size * prod(t.shape) <= 64 << 20, 'HOST_VIEW exceeds 64 MiB')
        data.extend(struct.pack(f'<BB{t.rank}q', dtype, t.rank, *t.shape))
    return data


def _check_session_import(name, signature, decl):
    # The linker still checks every name against the caller's trusted allowlist and registry.
    if not name.startswith(('hal.', 'param.')):
        return
    if name == 'hal.download_results':
        _require(tuple(signature[:3]) == (1, 0, 0) and signature[3] > 0, 'invalid ciphertext download signature')
        return
    typed = re.fullmatch(r'hal\.rns_(download|upload|flatten)\.(0|[1-9][0-9]?)', name)
    if typed and int(typed[2]) < 64:
        expected = {'download': (5, 0, 0, 1), 'upload': (2, 1, 0, 0), 'flatten': (0, 1, 0, 1)}[typed[1]]
        _require(tuple(signature[:4]) == expected, f'incorrect synchronous RNS transfer ABI: {name}')
        return
    _require(tuple(signature[:4]) == _SESSION_SIGNATURES.get(name),
             f'unsupported session builtin or signature: {name}')
    if name == 'hal.download_like':
        src, dst = decl.attributes['views']
        _require(src == dst, 'hal.download_like result contract must match its template')


def _emit_imports(mod, host_symbols, residue_format, buffer_symbols):
    from ..mlir import ir
    from ._native_mlir import _block
    imports = {}
    table = bytearray(b'HIM1\0')
    for view in _block(mod).operations:
        op = view.operation
        if op.name != 'vm.import':
            continue
        name = ir.StringAttr(op.attributes['sym_name']).value
        _require(re.fullmatch(r'[A-Za-z0-9_.]{1,255}', name) and name not in imports and len(imports) < 64,
                 f'invalid, duplicate or excessive VM import: {name}')
        sig = _sig(op)
        signature = _signature(sig)
        views = _view_contracts(op, signature[1] + signature[3])
        if name in _SCHEDULED_SIGNATURES:
            _require(tuple(signature[:4]) == _SCHEDULED_SIGNATURES[name], f'incorrect signature for {name}')
            if name == 'hal.download_like_rank':
                src, dst = op.attributes['views']
                _require(src == dst, 'hal.download_like_rank result contract must match its template')
        else:
            _require(not name.startswith('hal.dispatch'), 'expected scheduled HDS1 dispatch import')
            _check_session_import(name, signature, op)
        if name in buffer_symbols:
            # Only the session adapter sees these three integers. It materializes
            # the two borrowed List<Buffer> refs outside the VM register file.
            _require(tuple(signature[:4]) == (3, 0, 0, 0), 'expected site, wait and signal for buffer import')
        elif name in host_symbols:
            _require(tuple(signature[:4]) == (0, 1, 0, 1), 'expected a unary RNS host import signature')
            a, b = op.attributes['views']
            typ = ir.TypeAttr(a).value
            elem = {'canonical_u32_le': 'ui32', 'canonical_u64_le': 'ui64'}[residue_format]
            _require(a == b and typ.rank == 3 and min(typ.shape) > 0 and str(typ.element_type) == elem,
                     f'incorrect RNS host import view contracts: {name}')
        imports[name] = len(imports), sig
        table.extend(bytes([len(name)]) + name.encode('ascii') + signature)
        table.extend(views)
    _require((set(host_symbols) | buffer_symbols) <= imports.keys(), 'host binding without a VM import')
    table[4] = len(imports)
    return imports, bytes(table)


def emit_vm(vm, *, host_symbols=(), residue_format=None, buffer_sites=()) -> tuple[bytes, bytes]:
    """Encode an optional private initializer and one export. Return (HVM1, HIM1)."""
    from ..mlir import ir
    from ._native_mlir import _block, _name
    op = vm
    if isinstance(vm, ir.Module):
        vm.operation.verify()
        _require(len(vm.body.operations) == 1, 'expected exactly one vm.module')
        op = vm.body.operations[0]
    mod = op.operation
    _require(_name(mod) == 'vm.module', 'expected registered vm.module')
    mod.verify()
    decls = [v.operation for v in _block(mod).operations]
    _require(all(v.name in ('vm.func', 'vm.import', 'vm.export', 'vm.initializer') for v in decls),
             'unexpected HVM1 declaration')
    func, = (v for v in decls if v.name == 'vm.func')
    export, = (v for v in decls if v.name == 'vm.export')
    _require(export.attributes['entry'].value == func.attributes['sym_name'].value, 'wrong HVM1 export')
    initializers = [v for v in decls if v.name == 'vm.initializer']
    imports, table = _emit_imports(mod, host_symbols, residue_format, {s.impl.symbol for s in buffer_sites})
    functions = [_emit_function(f, imports, f == func) for f in (*initializers, func)]
    _require(sum(n for _, _, n in functions) <= _VM_MAX_INSTRUCTIONS, 'HVM1 module instruction budget exceeded')
    code = (b'HVM1' + bytes((len(functions), 0 if initializers else 255, 0, 0))
            + b''.join(h for h, _, _ in functions) + b''.join(body for _, body, _ in functions))
    _require(max(len(code), len(table)) <= _VM_MAX_SECTION, 'VM section exceeds 64 MiB')
    return code, table


def _emit_function(func, imports, exported):
    from ..mlir import ir
    from ._native_mlir import _block
    sig = _sig(func) if exported else ir.FunctionType.get([], [])
    signature = _signature(sig)
    block = _block(func)
    ops = [v.operation for v in block.operations]
    _require(0 < len(ops) <= _VM_MAX_INSTRUCTIONS and ops[-1].name == 'vm.return',
             'expected a bounded, terminated VM block')
    # Closed live intervals: a call's operands remain valid through the call.
    # Never clobber a borrowed argument with a result of the same instruction.
    last_use = {v: pc for pc, op in enumerate(ops) for v in op.operands}
    free = ([], [])
    counts = [0, 0]
    regs = {}
    body = bytearray()
    insns = 0

    def instruction(record):
        nonlocal insns
        insns += 1
        _require(insns <= _VM_MAX_INSTRUCTIONS, 'HVM1 instruction limit exceeded (including releases)')
        body.extend(record)

    def allocate(v):
        bank = int(_is_ref(v.type))
        if free[bank]:
            idx = heapq.heappop(free[bank])
        else:
            idx = counts[bank]
            _require(idx < 64, 'more than 64 simultaneously live VM registers in one bank')
            counts[bank] += 1
        regs[v] = bank, idx

    def expire(v):
        bank, idx = regs.pop(v)
        if bank:
            instruction(bytes((_RELEASE, idx)))
        heapq.heappush(free[bank], idx)

    def indices(values):
        return bytes(regs[v][1] for bank in (0, 1) for v in values if regs[v][0] == bank)

    # Allocate all ABI arguments before releasing unused ones: first n_iarg
    # and first n_rarg registers are initialized in declaration order.
    for v in block.arguments:
        allocate(v)
    for v in block.arguments:
        if v not in last_use:
            expire(v)
    for pc, op in enumerate(ops):
        if op.name == 'vm.return':
            _require(pc == len(ops)-1 and [v.type for v in op.operands] == list(sig.results), 'invalid vm.return')
            instruction(bytes([_RETURN]) + indices(op.operands))
            break  # RETURN transfers +1; frame teardown releases remaining refs.
        for v in op.results:
            allocate(v)
        if op.name == 'vm.const_i64':
            value = ir.IntegerAttr(op.attributes['value']).value
            instruction(struct.pack('<BBq', _CONST, regs[op.result][1], value))
        elif op.name == 'vm.call_import':
            name = ir.FlatSymbolRefAttr(op.attributes['callee']).value
            ordinal, target = imports[name]
            _require([v.type for v in op.operands] == list(target.inputs) and
                     [v.type for v in op.results] == list(target.results), f'incorrect call signature: {name}')
            instruction(bytes((_CALL_IMPORT, ordinal)) + indices(op.operands) + indices(op.results))
        else:
            raise ValueError(f'unsupported M0 VM instruction: {op.name}')
        # Include dead results, and release each operand only once (x may be
        # used more than once by this instruction).
        for v in dict.fromkeys((*op.operands, *op.results)):
            if last_use.get(v, pc) == pc:
                expire(v)
    header = bytes([int(exported), *counts]) + signature + bytes([_HOST_VIEW])*counts[1] + struct.pack('<I', len(body))
    return header, body, insns


def _cpu_images(elf, site_images, count):
    """Assign one EXEC_META/CPU_ELF pair per image, in first-site order."""
    _require(0 < count <= 262144, 'expected 1..262144 HDS1 dispatch sites')
    if site_images is None:
        site_images = (elf,) * count
    else:
        _require(elf is None, 'provide elf or site_images, not both')
        _require(isinstance(site_images, (list, tuple)) and len(site_images) == count,
                 'site_images must be a list or tuple with one ELF image per dispatch site')

    images, site_exec_ids = {}, []
    for image in site_images:
        _require(type(image) is bytes and image.startswith(b'\x7fELF'), 'expected an ELF image')
        if image not in images:
            # Preserve the legacy pair and keep additional IDs clear of the
            # fixed section IDs (including PARAM_INDEX and CUDA records).
            extra = 16 + 2 * (len(images) - 1)
            images[image] = (extra, extra + 1) if images else (wire.EXEC, wire.ELF)
        site_exec_ids.append(images[image][0])
    return images, site_exec_ids


def _dispatch_table(sites, target_hash, site_exec_ids):
    out = bytearray(struct.pack('<4sIIIQ', b'HDS1', 1, 0, len(sites), _uint(target_hash, 64)))
    for exec_id, (ordinal, name, grid, block, shared, bindings) in zip(site_exec_ids, sites, strict=True):
        _require(_uint(ordinal, 32) < 16384 and len(bindings) <= 4096, 'invalid HDS1 ordinal or binding count')
        _require(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]{0,254}', name),
                 'invalid CPU entry name')
        out.extend(struct.pack('<14I', exec_id, ordinal, 0, 0, *grid, *block, shared, 0, len(bindings), 0))
        for resource, fmt, offset, length in bindings:
            out.extend(struct.pack('<IIQQQQII', _uint(resource, 32), _uint(fmt, 32), _uint(offset, 64),
                                   _uint(length, 64), length, 0, 0, 0))
        out.extend(bytes([len(name)]) + name.encode('ascii'))
        _require(len(out) <= 64 << 20, 'HDS1 table exceeds 64 MiB')
    return bytes(out)


def _param_entries(parameters, slot_bytes, loads):
    # In bundle.h v1 an entry's ordinal is *also* its physical slot, and
    # param.load(i) loads that entry into resource 2+i. Fail closed rather
    # than silently emitting a plan that overwrites/reads the wrong slot.
    entries = [None] * len(slot_bytes)
    assigned = {}
    for param, slot in loads:
        _require(_uint(param, 32) < len(parameters) and _uint(slot, 32) < len(entries), 'invalid parameter load')
        if param in assigned:
            _require(assigned[param] == slot, 'v1 cannot load the same content into different slots')
            continue
        _require(entries[slot] is None, 'v1 cannot bind multiple parameters to one physical slot')
        entries[slot] = wire.parameter_entry(parameters[param], slot_bytes[slot])
        assigned[param] = slot
    _require(len(assigned) == len(parameters) and None not in entries, 'unbound parameter or unused v1 slot')
    return entries


def _output_spans(spans):
    return [dict(rank=_uint(rank, 32), offset=str(_uint(off, 64)), byte_length=str(_uint(n, 64)))
            for rank, off, n in spans]


_HOST_ELF = 10  # HEFRA_SECTION_HOST_ELF; never a CPU Dispatch executable


def _host_bindings(plan, sections, host_images, research, buffer_sites):
    """Embed snapshotted host bytes, deduplicated independently of device images."""
    if host_images is None:
        _require(not buffer_sites, 'buffer calls require explicit host bindings')
        return
    _require(research and isinstance(host_images, Mapping) and len(host_images) <= 64,
             'host_images requires a research plan and a mapping of VM import names')
    if buffer_sites:
        plan['host_buffer_sites'] = [site.record() for site in buffer_sites]
    records = plan['host_imports'] = []  # [] distinguishes the explicit preregistered-only path
    image_ids = {}
    for symbol, spec in sorted(host_images.items()):
        _require(isinstance(symbol, str) and re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.]{0,254}', symbol) and
                 not symbol.startswith(('hal.', 'param.')), f'invalid or reserved host import: {symbol}')
        _require(isinstance(spec, (list, tuple)) and len(spec) == 2, 'host_images expects (bytes, entry)')
        image, entry = spec
        _require(type(image) is bytes and image.startswith(b'\x7fELF') and isinstance(entry, str) and
                 re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]{0,254}', entry), 'invalid host image or entry')
        if image not in image_ids:
            # Device and collective section IDs are bounded below 65536.
            image_ids[image] = 65536 + len(image_ids)
            sections.append((_HOST_ELF, image_ids[image], image))
        records.append({'import': symbol, 'entry': entry, 'image_id': image_ids[image]})


def emit_bundle(vm, elf, sites, *, residue_format, target_hash, arena_bytes, workspace_bytes, slot_bytes,
                parameters, loads, numerical_status, site_images=None, research=False, research_images=None,
                output_spans=(), host_images=None, buffer_sites=()) -> bytes:
    """Serialize a single-plan CPU bundle using the runtime's validating writer.

    Pass one ELF containing all entries, or elf=None and an ordered list or
    tuple of ELF bytes in site_images. Each site's ordinal is image-local.
    Research plans require runtime opt-in and carry Unknown numerical status.
    For v1 the VM must pass the physical slot index to param.load. Parameters
    provide scope, key and byte_length; typed scopes also carry a `descriptor`.
    """
    if not sites and host_images is not None:
        _require(elf is None and site_images in (None, [], ()), 'surplus CPU image for host-only plan')
        images, site_exec_ids = {}, []
    else:
        images, site_exec_ids = _cpu_images(elf, site_images, len(sites))
    feature_bits = wire.features(residue_format, research=research)
    common = dict(version=1, feature_bits=str(feature_bits), residue_format=residue_format)
    if numerical_status == 'Verified':
        # v1 has no approval record for feature-bearing plans (bundle.cpp).
        numerical_status = 'Unknown' if feature_bits else 'Proven Safe'
    _require(not research or numerical_status == 'Unknown', 'research plans require Unknown numerical status')
    _require(numerical_status in ('Unknown', 'Proven Safe'), 'unsupported numerical status')
    entries = _param_entries(parameters, slot_bytes, loads)
    # Stream large files through a bounded staging chunk, not a second copy
    # of the largest parameter. Sizes on the JSON wire are decimal strings.
    chunk = min(1 << 20, max((int(e['byte_length']) for e in entries), default=0))
    resources = dict(device_kind='cpu', target_sm=0, arena_alignment=64, arena_bytes=str(_uint(arena_bytes, 64)),
                     workspace_bytes=str(_uint(workspace_bytes, 64)), queue_count=1, event_capacity=8,
                     staging_chunk_bytes=str(chunk), staging_chunks=int(bool(entries)))
    if output_spans:
        resources['output_spans'] = _output_spans(output_spans)
    plan = dict(common, numerical_status=numerical_status, resources=resources, vm_code_id=wire.CODE,
                imports_id=wire.IMPORTS, exec_meta_ids=[exe for exe, _ in images.values()])
    sections = [(wire.PLAN_INDEX, wire.PLAN_INDEX, struct.pack('<I', wire.PLAN))]
    _host_bindings(plan, sections, host_images, research, buffer_sites)
    code, imports = emit_vm(vm, host_symbols=host_images or (), residue_format=residue_format, buffer_sites=buffer_sites)
    sections.extend([(wire.CODE, wire.CODE, code), (wire.IMPORTS, wire.IMPORTS, imports)])
    if sites:
        plan['dispatch_table_id'] = wire.DISPATCH_TABLE
        sections.append((wire.DISPATCH_TABLE, wire.DISPATCH_TABLE, _dispatch_table(sites, target_hash, site_exec_ids)))
    marked = (set(images) if research and research_images is None and host_images is None
              else set(research_images or ()))
    # A research plan may consist of built-in kernels only (author passes): then
    # no executable is marked, since the runtime holds marked ones to the external unary ABI.
    _require(marked <= images.keys() and (research or not marked and host_images is None),
             'incorrect external CPU executable set')
    for image, (exec_id, image_id) in images.items():
        bits = wire.features(residue_format, research=image in marked)
        sections.extend([(wire.EXEC, exec_id, _json(dict(common, feature_bits=str(bits), image_id=image_id))),
                         (wire.ELF, image_id, image)])
    if entries:
        plan['param_index_id'] = wire.PARAM_INDEX
        sections.append((wire.PARAM_INDEX, wire.PARAM_INDEX, _json(dict(common, entries=entries))))
    sections.append((wire.PLAN, wire.PLAN, _json(plan)))
    return serialize_sections(sorted(sections))


# Section *ids* are global, not per-kind. The second executable (when
# present) is independent: no ordinal from the static library leaks into it.
def _cuda_ids(i):
    if i == 0:
        return wire.EXEC, 8, 11
    base = 12 if i == 1 else 16 + 3 * (i-2)  # 15 is reserved for collectives
    return base, base+1, base+2  # EXEC_META, CUDA_CUBIN, HCK1


_COLLECTIVE_TABLE = 15  # dedicated RODATA id (not a section kind)


def _cuda_tables(sm, images, sites, *, v3=False):
    """Encode HCK1 records in first-use order, then resolve HDS1 references."""
    sections, ordinals = [], {}
    _require(0 < len(images) <= 16384 and sites, 'invalid scheduled CUDA plan')
    columns = len(sites[0])
    _require(columns in (2, 4) and all(len(row) == columns for row in sites), 'inconsistent CUDA site layout')
    v3 = v3 or columns == 4
    _require(len(sites) <= (_hds.MAX_SCHEDULE_SITES if v3 else 16384), 'too many HDS1 sites')
    used_exports = [{} for _ in images]
    compact_bytes = 0
    for row in sites:
        s = row[1]
        if v3:
            compact_bytes += 32 + 24 * len(s.bindings) + 8 * len(s.constants)
        _require(type(s.image) is int and 0 <= s.image < len(images), 'unknown CUDA executable')
        used_exports[s.image][s.name] = None
    for image_idx, (_, contracts) in enumerate(images):
        used = used_exports[image_idx]
        _require(0 < len(used) <= 16384, 'empty or oversized CUDA executable contract')
        table = bytearray(struct.pack('<4s5I', b'HCK1', 1, 0, sm, 0, len(used)))
        for i, name in enumerate(used):
            _require(re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]{0,254}', name) and name in contracts,
                     f'unknown CUDA export: {name}')
            k = contracts[name]
            b, c = k['binding_count'], k['constant_count']
            access, formats, aligns = k['binding_access'], k['binding_format'], k['binding_min_align']
            pairs = k['in_place_pairs']
            _require(0 < b == len(access) == len(formats) == len(aligns) and 0 <= c <= 4,
                     'invalid packed CUDA kernel signature')
            table.extend(struct.pack('<8I', b, c, *k['fixed_block_dim'], k['max_dynamic_shared_bytes'], len(pairs), 0))
            table.extend(bytes(access) + bytes(formats) + struct.pack(f'<{b}I', *aligns))
            for pair in pairs:
                table.extend(struct.pack('<2H', *pair))
            table.extend(bytes([len(name)]) + name.encode('ascii'))
            ordinals[image_idx, name] = i
        sections.append((5, _cuda_ids(image_idx)[2], bytes(table)))

    def encode(row):
        init, s = row[:2]
        rank, queue = row[2:] if columns == 4 else (0, 0)
        _require(type(init) is bool, 'expected boolean init_only flag')
        k = images[s.image][1][s.name]
        _require(tuple(k['binding_access']) == s.access and tuple(k['binding_min_align']) == s.aligns and
                 tuple(k['binding_format']) == tuple(b[1] for b in s.bindings) and
                 k['constant_count'] == len(s.constants) and tuple(k['fixed_block_dim']) == s.block and
                 s.shared <= k['max_dynamic_shared_bytes'], f'CUDA launch disagrees with contract: {s.name}')
        flags = int(init) | (2 if v3 else 0)  # INIT_ONLY | STATIC_CONSTANTS
        record = bytearray(struct.pack('<14I', _cuda_ids(s.image)[0], ordinals[s.image, s.name],
                                       _uint(rank, 32), _uint(queue, 32), *s.grid, *s.block, s.shared,
                                       len(s.constants), len(s.bindings), flags))
        for resource, fmt, offset, length in s.bindings:
            record.extend(struct.pack('<IIQQQQII', resource, fmt, offset, length, length, 0, 0, 0))
        record.extend(bytes([len(s.name)]) + s.name.encode('ascii'))
        if v3:
            record.extend(struct.pack(f'<{len(s.constants)}Q', *s.constants))
        return bytes(record)

    if v3:
        # A highly repetitive v4 schedule can expand far beyond 64 MiB.
        # Keep the streaming encoder rather than allocate unbounded columns.
        launches = (images, sites, columns, ordinals, _cuda_ids) if compact_bytes <= _hds.MAX_BYTES else None
        dispatch = _hds.encode_static(map(encode, sites), len(sites), launches=launches)
    else:
        table = bytearray(_hds.HEADER.pack(b'HDS1', 2, 0, len(sites), 0))
        for row in sites:
            table.extend(encode(row))
            _require(len(table) <= 16 << 20, 'HDS1 table too large')
        dispatch = bytes(table)
    sections.append((5, wire.DISPATCH_TABLE, dispatch))
    return sections


def _collective_table(groups, rank_count, width):
    """HCG IDs follow VM issue order, distinct from channel sequence numbers."""
    from ._native_communication import SCATTER, TRANSFER, Transfer, collective
    _require(0 < len(groups) <= 16384, 'invalid HCG1 group count')
    version = 2 if any(isinstance(g, Transfer) or g[0] == SCATTER for g in groups) else 1
    table = bytearray(struct.pack('<4sIII', b'HCG1', version, 0, len(groups)))
    for i, record in enumerate(groups):
        if isinstance(record, Transfer):
            record.check(rank_count, width)
            _require(len(table) + 48 <= 16 << 20, 'HCG1 table too large')
            table.extend(struct.pack('<6I3Q', TRANSFER, record.src, record.dst, record.send[0], record.recv[0],
                                     0, record.send[2], record.recv[2], record.send[3]))
            continue
        op, root, limbs, coeffs, moduli, bindings, *extra = record
        collective(i, record, rank_count, width)
        _require(op in (1, 4) or root == 0, 'invalid HCG1 root')
        _require(len(moduli) == (limbs if op in (3, SCATTER) else 0), 'incorrect HCG1 modulus count')
        header = 32 if op == SCATTER else 24
        _require(len(table) + header + 8*len(moduli) + 24*rank_count <= 16 << 20, 'HCG1 table too large')
        table.extend(struct.pack('<4IQ', op, extra[0] if op == SCATTER else root, limbs, 0, coeffs))
        if op == SCATTER:
            table.extend(struct.pack('<Q', extra[1]))
        table.extend(struct.pack(f'<{len(moduli)}Q', *moduli))
        for binding in bindings:
            table.extend(struct.pack('<IIQQ', *binding))
    # The runtime serializer checks spans (including broadcast's unused sends),
    # alignments, moduli and non-overlap against the actual plan resources.
    return bytes(table)


def emit_cuda_bundle(vm, images, sites, *, sm, residue_format, arena_bytes, persistent_bytes, workspace_bytes,
                     slot_bytes, parameters, numerical_status, target=None, collective_groups=(), research=False,
                     output_spans=(), host_images=None, buffer_sites=()):
    """Use the target's queue budget and rank order for static HDS1 v3/v4 plans."""
    if not sites and (host_images is not None or collective_groups):
        _require(not images, 'surplus CUDA image for dispatch-free plan')
        sections = []
    else:
        sections = _cuda_tables(sm, images, sites, v3=target is not None)
    bits = wire.features(residue_format, research=research)
    common = dict(version=1, feature_bits=str(bits), residue_format=residue_format)
    entries = [wire.parameter_entry(p, wire.slot_size(p)) for p in parameters]
    rank_count = len(target.devices) if target is not None else 1
    _require(1 <= rank_count <= 64 and (target is None or target.sm == sm), 'invalid scheduled CUDA target')
    chunks = (4 if target is not None else 1) if entries else 0
    chunk_limit = (4 if target is not None else 1) << 20
    resources = dict(device_kind='cuda', target_sm=sm, arena_alignment=64,
                     queue_count=cuda_queue_count(target),
                     event_capacity=max(64, 16 * rank_count) if target is not None else 8,
                     arena_bytes=str(arena_bytes), workspace_bytes=str(workspace_bytes),
                     persistent_bytes=str(persistent_bytes), staging_chunks=chunks,
                     staging_chunk_bytes=str(min(chunk_limit, max(slot_bytes, default=0)) if entries else 0))
    if rank_count > 1:
        resources.update(logical_ranks=list(range(rank_count)), transport=target.transport)
    if output_spans:
        resources['output_spans'] = _output_spans(output_spans)
    if numerical_status == 'Verified':
        numerical_status = 'Unknown' if bits else 'Proven Safe'
    _require(not research or numerical_status == 'Unknown', 'research plans require Unknown numerical status')
    plan = dict(common, numerical_status=numerical_status, resources=resources, vm_code_id=wire.CODE,
                imports_id=wire.IMPORTS, exec_meta_ids=[])
    _require(host_images is None or rank_count == 1 or buffer_sites, 'v1 host imports require a single-device plan')
    _host_bindings(plan, sections, host_images, research, buffer_sites)
    code, imports = emit_vm(vm, host_symbols=host_images or (), residue_format=residue_format, buffer_sites=buffer_sites)
    if sites:
        plan['dispatch_table_id'] = wire.DISPATCH_TABLE
    if collective_groups:
        _require(rank_count > 1, 'HCG1 requires a multi-rank target')
        plan['collective_table_id'] = _COLLECTIVE_TABLE
        sections.append((5, _COLLECTIVE_TABLE, _collective_table(collective_groups, rank_count, target.width)))
    for i, (image, _) in enumerate(images):
        exe, img, hck = _cuda_ids(i)
        sections.extend([(wire.EXEC, exe, _json(dict(common, cuda_meta_id=hck, image_id=img))), (8, img, image)])
        plan['exec_meta_ids'].append(exe)
    if entries:
        resources['slot_bytes'] = list(map(str, slot_bytes))
        plan['param_index_id'] = wire.PARAM_INDEX
        sections.append((wire.PARAM_INDEX, wire.PARAM_INDEX, _json(dict(common, entries=entries))))
    sections.extend([(wire.PLAN_INDEX, wire.PLAN_INDEX, struct.pack('<I', wire.PLAN)),
                     (wire.CODE, wire.CODE, code), (wire.IMPORTS, wire.IMPORTS, imports),
                     (wire.PLAN, wire.PLAN, _json(plan))])
    return serialize_sections(sorted(sections))
