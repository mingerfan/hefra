"""Emit the single-CPU HFR0 profile from verified VM SSA and static CPU sites.

HIM1 describes imports, HVM1 describes their invocation, and HDS1 describes
launch geometry/bindings. None of these grant trust to an import or image.
"""

import heapq
import re
import struct

from ..mlir import ir
from .._single_track_emit import (
    _block, _check_session_import, _entry, _is_ref, _require, _sig, _signature,
    _verified, _view_contracts, _HOST_VIEW, _CALL_IMPORT, _CONST, _RETURN,
)
from .._single_track_runtime import serialize_sections
from . import _native_wire as wire
from ._native_wire import canonical_json as _json, uint as _uint

_RELEASE = 9  # HEFRA_VM_RELEASE


def _emit_imports(mod):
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
        if name in ('hal.dispatch', 'hal.dispatch_range'):
            n = 1 if name == 'hal.dispatch' else 2
            _require(signature == bytes([n, 0, 0, 0]), f'incorrect signature for {name}')
        else:
            _require(not name.startswith('hal.dispatch'), 'expected single-CPU HDS1 dispatch imports')
            _check_session_import(name, signature, op)
        imports[name] = len(imports), sig
        table.extend(bytes([len(name)]) + name.encode('ascii') + signature)
        table.extend(views)
    table[4] = len(imports)
    return imports, bytes(table)


def emit_vm(vm) -> tuple[bytes, bytes]:
    """Encode one straight-line exported function. Return (HVM1, HIM1)."""
    op = vm
    if isinstance(vm, ir.Module):
        vm.operation.verify()
        _require(len(vm.body.operations) == 1, 'expected exactly one vm.module')
        op = vm.body.operations[0]
    mod = _verified(op, 'vm.module')
    func, _ = _entry(mod, 'vm.func', 'vm.export')
    imports, table = _emit_imports(mod)
    sig = _sig(func)
    signature = _signature(sig)
    block = _block(func)
    ops = [v.operation for v in block.operations]
    _require(0 < len(ops) <= 8192 and ops[-1].name == 'vm.return', 'expected a bounded, terminated VM block')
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
        _require(insns <= 8192, 'HVM1 instruction limit exceeded (including releases)')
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
    code = (b'HVM1' + bytes([1, 255, 0, 0, 1, *counts]) + signature + bytes([_HOST_VIEW]) * counts[1]
            + struct.pack('<I', len(body)) + body)
    _require(max(len(code), len(table)) <= 1 << 20, 'VM section exceeds 1 MiB')
    return bytes(code), table


def _dispatch_table(sites, target_hash):
    _require(0 < len(sites) <= 16384, 'expected 1..16384 HDS1 dispatch sites')
    out = bytearray(struct.pack('<4sIIIQ', b'HDS1', 1, 0, len(sites), _uint(target_hash, 64)))
    for ordinal, name, grid, block, shared, bindings in sites:
        _require(_uint(ordinal, 32) < 16384 and len(bindings) <= 4096, 'invalid HDS1 ordinal or binding count')
        _require(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]{0,254}', name),
                 'invalid CPU entry name')
        out.extend(struct.pack('<14I', wire.EXEC, ordinal, 0, 0, *grid, *block, shared, 0, len(bindings), 0))
        for resource, fmt, offset, length in bindings:
            out.extend(struct.pack('<IIQQQQII', _uint(resource, 32), _uint(fmt, 32), _uint(offset, 64),
                                   _uint(length, 64), length, 0, 0, 0))
        out.extend(bytes([len(name)]) + name.encode('ascii'))
        _require(len(out) <= 16 << 20, 'HDS1 table exceeds 16 MiB')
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


def emit_bundle(vm, elf, sites, *, residue_format, target_hash, arena_bytes, workspace_bytes, slot_bytes,
                parameters, loads, numerical_status) -> bytes:
    """Serialize a single-plan CPU bundle using the runtime's validating writer.

    One native ELF contains all site entries. For v1 the VM must pass the
    physical slot index to param.load. Parameters provide scope, key and
    byte_length; typed scopes also carry a `descriptor` per bundle.h.
    """
    _require(isinstance(elf, bytes) and elf.startswith(b'\x7fELF'), 'expected an ELF image')
    common = dict(version=1, feature_bits=str(wire.features(residue_format)), residue_format=residue_format)
    if numerical_status == 'Verified':
        # v1 has no approval record for feature-bearing plans (bundle.cpp).
        numerical_status = 'Unknown' if wire.features(residue_format) else 'Proven Safe'
    _require(numerical_status in ('Unknown', 'Proven Safe'), 'unsupported numerical status')
    entries = _param_entries(parameters, slot_bytes, loads)
    # Stream large files through a bounded staging chunk, not a second copy
    # of the largest parameter. Sizes on the JSON wire are decimal strings.
    chunk = min(1 << 20, max((int(e['byte_length']) for e in entries), default=0))
    resources = dict(device_kind='cpu', target_sm=0, arena_alignment=64, arena_bytes=str(_uint(arena_bytes, 64)),
                     workspace_bytes=str(_uint(workspace_bytes, 64)), queue_count=1, event_capacity=8,
                     staging_chunk_bytes=str(chunk), staging_chunks=int(bool(entries)))
    plan = dict(common, numerical_status=numerical_status, resources=resources, vm_code_id=wire.CODE,
                imports_id=wire.IMPORTS, exec_meta_ids=[wire.EXEC], dispatch_table_id=wire.DISPATCH_TABLE)
    code, imports = emit_vm(vm)
    sections = [(wire.PLAN_INDEX, wire.PLAN_INDEX, struct.pack('<I', wire.PLAN)),
                (wire.CODE, wire.CODE, code), (wire.IMPORTS, wire.IMPORTS, imports),
                (wire.DISPATCH_TABLE, wire.DISPATCH_TABLE, _dispatch_table(sites, target_hash)),
                (wire.EXEC, wire.EXEC, _json(dict(common, image_id=wire.ELF))), (wire.ELF, wire.ELF, elf)]
    if entries:
        plan['param_index_id'] = wire.PARAM_INDEX
        sections.append((wire.PARAM_INDEX, wire.PARAM_INDEX, _json(dict(common, entries=entries))))
    sections.append((wire.PLAN, wire.PLAN, _json(plan)))
    return serialize_sections(sorted(sections))
