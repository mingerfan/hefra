"""Native S0 backends: emit directly from verified Flow and VM SSA.

A CPU entry takes boxed polynomials in capture order; its sole result is the
last binding. A VM import's ``views`` array contains static ranked tensor type
attributes, one per HOST_VIEW argument then result, in signature order (e.g.
``{views = [tensor<16xui64>, tensor<16xui64>]}``). These describe the HIM1
shape contracts which are *not* part of !vm.ref<8> itself.
"""

import math
import os
from pathlib import Path
import platform
import re
import struct
import subprocess
import tempfile

from .mlir import ir


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _verified(op, name):
    op = op.operation  # Accept both an Operation and its OpView.
    _require(op.name == name and op.context.is_registered_operation(name), f"expected registered {name}")
    op.verify()
    return op


def _block(op):
    _require(len(op.regions) == 1 and len(op.regions[0].blocks) == 1,
             f"S0 needs exactly one block in {op.name}")
    return op.regions[0].blocks[0]


def _sig(op):
    return ir.FunctionType(ir.TypeAttr(op.attributes['function_type']).value)


def _entry(op, func_name, export_name):
    func = export = None
    for view in _block(op).operations:
        decl = view.operation
        if decl.name == func_name and func is None:
            func = decl
        elif decl.name == export_name and export is None:
            export = decl
        elif op.name != 'vm.module' or decl.name != 'vm.import':
            raise ValueError(f"unexpected {op.name} declaration: {decl.name}")
    _require(func is not None and export is not None, f"expected one exported {func_name}")
    name = ir.StringAttr(func.attributes['sym_name']).value
    _require(ir.FlatSymbolRefAttr(export.attributes['entry']).value == name, "wrong export target")
    return func, name


def _poly_body(func, limb_count):
    block = _block(func)
    sig = _sig(func)
    _require(0 < len(sig.inputs) < 4096 and len(sig.results) == 1,
             "expected poly captures and one poly result")
    port = sig.results[0]
    _require(isinstance(port, ir.RankedTensorType) and port.rank == 0 and port.encoding is None
             and all(t == port for t in sig.inputs), "expected uniform tensor<!rns.poly> ports")
    poly = port.element_type
    # RNS custom types have no Python parameter accessors. Inspect just the
    # registered type's ordered basis length; never parse an operation's asm.
    spelling = str(poly)
    basis = re.search(r'#rns\.basis<ids\s*=\s*\[([0-9, ]+)\]>\s*,\s*domain\s*=\s*(?:coeff|ntt)>$', spelling)
    _require(spelling.startswith('!rns.poly<') and basis and len(basis[1].split(',')) == limb_count,
             "expected one modulus per ordered !rns.poly basis limb")

    # Keys are MLIR Values, not printed names or positions in a guessed tree.
    names = {}
    lines = []
    for i, arg in enumerate(block.arguments):
        names[arg] = f'v{i}'
        lines.extend((f'word v{i};', f'memcpy(&v{i}, (const char *)s->binding_ptrs[{i}] + off, sizeof(word));',
                      f'if (v{i} >= q) return HEFRA_STATUS_INVALID_ARGUMENT;'))
    arith = {'rns.poly_add': ('add_mod', 2), 'rns.poly_sub': ('sub_mod', 2), 'rns.poly_neg': ('neg_mod', 1)}
    for view in block.operations:
        op = view.operation
        if op.name == 'builtin.unrealized_conversion_cast':
            _require(len(op.operands) == len(op.results) == 1 and
                     (op.operands[0].type, op.result.type) in ((port, poly), (poly, port)),
                     "expected one boxing/unboxing cast of the same poly")
            names[op.result] = names[op.operands[0]]
        elif op.name in arith:
            fn, arity = arith[op.name]
            _require(len(op.operands) == arity and len(op.results) == 1 and op.result.type == poly and
                     all(v.type == poly for v in op.operands), f"unexpected signature for {op.name}")
            dest = f'v{len(names)}'
            sources = ', '.join(names[v] for v in op.operands)
            lines.append(f'word {dest} = {fn}({sources}, q);')
            names[op.result] = dest
        elif op.name == 'func.return':
            _require(len(op.operands) == 1 and op.operands[0].type == port, "expected one boxed poly return")
            lines.append(f'memcpy((char *)s->binding_ptrs[{len(block.arguments)}] + off, '
                         f'&{names[op.operands[0]]}, sizeof(word));')
        else:
            raise ValueError(f"unsupported S0 CPU operation: {op.name}")
    _require(block.operations[-1].operation.name == 'func.return', 'expected func.return')
    return len(block.arguments), '\n      '.join(lines)


def _include_dir():
    from .build import ROOT as project_root, is_packaged_install

    include = Path(__file__).resolve().parent / 'include'
    if not (include / 'hefra/DispatchABI.h').is_file() and not is_packaged_install():
        include = project_root / 'include'
    if not (include / 'hefra/DispatchABI.h').is_file():
        raise FileNotFoundError(f"missing dispatch ABI header under {include}")
    return include


def compile_elf(executable_op, *, degree, moduli, word_bytes, target_hash) -> bytes:
    """Compile one flow.executable exporting @entry, given primes in basis order.

    The caller resolves stable basis IDs to prime values and the ring degree
    against its verified context; the physical limb order is never sorted.
    """
    exe = _verified(executable_op, 'flow.executable')
    func, name = _entry(exe, 'func.func', 'flow.executable_export')
    _require(name == 'entry', 'S0 CPU export must be @entry')
    _require(type(word_bytes) is int and word_bytes in (4, 8), 'expected a u32/u64 word')
    _require(type(target_hash) is int and 0 <= target_hash < 2**64, 'invalid target hash')
    moduli = tuple(moduli)
    _require(moduli and all(type(q) is int and 1 < q < 1 << (8 * word_bytes) for q in moduli),
             'modulus out of range for residue format')
    _require(type(degree) is int and degree > 0 and degree * len(moduli) * word_bytes < 2**63,
             'invalid polynomial byte length')
    inputs, statements = _poly_body(func, len(moduli))
    bits = word_bytes * 8
    bindings = inputs + 1
    primes = ', '.join(f'UINT{bits}_C({q})' for q in moduli)
    access = ', '.join(['HEFRA_BINDING_RO'] * inputs + ['HEFRA_BINDING_RW'])
    formats = ', '.join([f'HEFRA_FORMAT_CANONICAL_U{bits}_LE'] * bindings)
    aligns = ', '.join([str(word_bytes)] * bindings)
    source = f'''#include <hefra/DispatchABI.h>
#include <hefra/ExtFunc.h>
#include <string.h>

typedef uint{bits}_t word;
static const word moduli[] = {{{primes}}};
static inline word add_mod(word a, word b, word q) {{ return a >= q-b ? a-(q-b) : a+b; }}
static inline word sub_mod(word a, word b, word q) {{ return a >= b ? a-b : q-(b-a); }}
static inline word neg_mod(word a, word q) {{ return a ? q-a : 0; }}
static int32_t entry(const HefraCpuDispatchState *s, const HefraCpuWorkgroupState *wg) {{
  if (!s || s->abi_version != HEFRA_DISPATCH_ABI_VERSION || s->struct_size < sizeof(*s) ||
      !wg || wg->struct_size < sizeof(*wg) || s->binding_count != {bindings} ||
      s->constant_count || !s->binding_ptrs || !s->binding_lengths) return HEFRA_STATUS_INVALID_ARGUMENT;
  for (unsigned d = 0; d < 3; ++d)
    if (s->workgroup_count[d] != 1 || s->workgroup_size[d] != 1 || wg->workgroup_id[d]) return HEFRA_STATUS_INVALID_ARGUMENT;
  for (unsigned i = 0; i < {bindings}; ++i)
    if (!s->binding_ptrs[i] || (uintptr_t)s->binding_ptrs[i] % sizeof(word) ||
        s->binding_lengths[i] != UINT64_C({degree * len(moduli) * word_bytes})) return HEFRA_STATUS_INVALID_ARGUMENT;
  for (size_t limb = 0; limb < {len(moduli)}; ++limb) {{
    const word q = moduli[limb];
    for (size_t k = 0; k < UINT64_C({degree}); ++k) {{
      size_t off = (limb * UINT64_C({degree}) + k) * sizeof(word);
      {statements}
    }}
  }}
  return 0;
}}
static const uint8_t access[] = {{{access}}}, formats[] = {{{formats}}};
static const uint32_t aligns[] = {{{aligns}}};
static const HefraCpuKernelMeta kernel = {{
  .entry_name = "entry", .fn = entry, .binding_count = {bindings}, .binding_access = access,
  .binding_format = formats, .binding_min_align = aligns, .expected_block_dim = {{1, 1, 1}}
}};
static const HefraCpuExportTable table = {{
  .abi_version = HEFRA_DISPATCH_ABI_VERSION, .struct_size = sizeof(HefraCpuExportTable),
  .target_triple_hash = UINT64_C({target_hash}), .kernel_count = 1, .kernels = &kernel
}};
__attribute__((visibility("default"))) const HefraCpuExportTable *hefra_cpu_executable_query_v1(void) {{
  return &table;
}}
'''
    with tempfile.TemporaryDirectory(prefix='hefra-s0-') as tmp:
        image = Path(tmp) / 'entry.so'
        march = {'x86_64': 'x86-64', 'aarch64': 'armv8-a'}[platform.machine()]
        cmd = [os.environ.get('CC', 'cc'), '-std=c11', '-O2', '-shared', '-fPIC', f'-march={march}',
               '-fvisibility=hidden', '-I', str(_include_dir()), '-x', 'c', '-', '-o', str(image)]
        subprocess.run(cmd, input=source, text=True, check=True)
        data = image.read_bytes()
    _require(data.startswith(b'\x7fELF'), 'S0 CPU compilation did not produce ELF')
    return data


# runtime/include/hefra_rt/{runtime.h,vm.h}. LIST is 7; HOST_VIEW is 8.
_HOST_VIEW = 8
_CONST, _CALL_IMPORT, _RETURN = 1, 15, 16
_DTYPES = {'i64': (1, 8), 'ui64': (2, 8), 'f64': (3, 8), 'i32': (4, 4),
           'f32': (5, 4), 'ui8': (6, 1), 'ui32': (7, 4)}


def _is_ref(typ):
    if isinstance(typ, ir.IntegerType) and typ.is_signless and typ.width == 64:
        return False
    _require(str(typ) == '!vm.ref<8>', f'unsupported S0 VM slot type: {typ}')
    return True


def _signature(sig):
    counts = []
    for types in (sig.inputs, sig.results):
        refs = sum(_is_ref(t) for t in types)
        counts.extend((len(types) - refs, refs))
    _require(max(counts) <= 64, 'VM signature exceeds 64 slots per bank')
    return bytes(counts) + bytes([_HOST_VIEW] * (counts[1] + counts[3]))


def _view_contracts(decl, count):
    views = decl.attributes['views'] if 'views' in decl.attributes else ()
    _require(isinstance(views, (ir.ArrayAttr, tuple)) and len(views) == count,
             'vm.import needs one static views contract per HOST_VIEW')
    wire = bytearray()
    for attr in views:
        t = ir.TypeAttr(attr).value
        _require(isinstance(t, ir.RankedTensorType) and t.encoding is None and t.has_static_shape and t.rank <= 8,
                 'expected an unencoded static tensor HOST_VIEW contract of rank <= 8')
        elem = str(t.element_type)
        _require(elem in _DTYPES, f'unsupported HOST_VIEW element type: {elem}')
        dtype, size = _DTYPES[elem]
        _require(size * math.prod(t.shape) <= 64 << 20, 'HOST_VIEW exceeds 64 MiB')
        wire.extend(struct.pack(f'<BB{t.rank}q', dtype, t.rank, *t.shape))
    return wire


def _check_session_import(name, signature, decl):
    # The linker still checks every name against the caller's trusted allowlist
    # and registry. Catch mismatched S0 session builtin declarations at emission.
    if not name.startswith(('hal.', 'param.')):
        return
    if re.fullmatch(r'hal\.dispatch\.[0-9]+\.0', name):
        expected = (0, 0, 0, 0)  # S0 kernels have no constants
    else:
        expected = {'hal.upload': (2, 1, 0, 0), 'hal.download_like': (2, 1, 0, 1),
                    'hal.read_i64': (2, 0, 1, 0), 'hal.fill': (4, 0, 0, 0),
                    'hal.copy': (5, 0, 0, 0), 'param.load': (1, 0, 0, 0)}.get(name)
    _require(tuple(signature[:4]) == expected, f'unsupported session builtin or signature: {name}')
    if name == 'hal.download_like':
        src, dst = decl.attributes['views']
        _require(src == dst, 'hal.download_like result contract must match its template')


def emit_vm(vm_module) -> tuple[bytes, bytes]:
    """Emit packed HVM1/HIM1 from a straight-line, single-export vm.module."""
    op = vm_module
    if isinstance(vm_module, ir.Module):
        vm_module.operation.verify()
        _require(len(vm_module.body.operations) == 1, 'expected a single vm.module in the IR module')
        op = vm_module.body.operations[0]  # Keep vm_module (the owner) alive.
    mod = _verified(op, 'vm.module')
    func, _ = _entry(mod, 'vm.func', 'vm.export')
    imports = {}
    table = bytearray(b'HIM1\0')
    for view in _block(mod).operations:
        decl = view.operation
        if decl.name != 'vm.import':
            continue
        name = ir.StringAttr(decl.attributes['sym_name']).value
        _require(re.fullmatch(r'[A-Za-z0-9_.]{1,255}', name) and name not in imports and len(imports) < 64,
                 f'invalid, duplicate or excessive VM import: {name}')
        sig = _sig(decl)
        imports[name] = len(imports), sig
        signature = _signature(sig)
        table.extend(bytes([len(name)]) + name.encode('ascii') + signature)
        table.extend(_view_contracts(decl, signature[1] + signature[3]))
        _check_session_import(name, signature, decl)
    table[4] = len(imports)

    block = _block(func)
    sig = _sig(func)
    signature = _signature(sig)
    registers = {}
    counts = [0, 0]  # i64, ref

    def allocate(v):
        bank = _is_ref(v.type)
        _require(counts[bank] < 64, 'S0 VM exceeds 64 registers per bank')
        registers[v] = counts[bank]
        counts[bank] += 1

    def indices(values):
        # HIM1 calls/returns always group integer slots before reference slots.
        return bytes(registers[v] for ref in (False, True) for v in values if _is_ref(v.type) == ref)

    for arg in block.arguments:
        allocate(arg)
    body = bytearray()
    _require(len(block.operations) <= 8192, 'VM exceeds instruction limit')
    for view in block.operations:
        op = view.operation
        if op.name == 'vm.const_i64':
            allocate(op.result)
            body.extend(struct.pack('<BBq', _CONST, registers[op.result], ir.IntegerAttr(op.attributes['value']).value))
        elif op.name == 'vm.call_import':
            name = ir.FlatSymbolRefAttr(op.attributes['callee']).value
            ordinal, target = imports[name]
            _require([v.type for v in op.operands] == list(target.inputs) and
                     [v.type for v in op.results] == list(target.results), f'wrong signature for call to {name}')
            for result in op.results:
                allocate(result)
            body.extend(bytes([_CALL_IMPORT, ordinal]) + indices(op.operands) + indices(op.results))
        elif op.name == 'vm.return':
            _require([v.type for v in op.operands] == list(sig.results), 'wrong vm.return signature')
            body.extend(bytes([_RETURN]) + indices(op.operands))
        else:
            raise ValueError(f'unsupported S0 VM operation: {op.name}')
    _require(block.operations[-1].operation.name == 'vm.return', 'expected vm.return')
    # One function, no initializer/globals; function 0 is the sole export.
    code = (b'HVM1' + bytes([1, 255, 0, 0, 1, *counts]) + signature + bytes([_HOST_VIEW] * counts[1])
            + struct.pack('<I', len(body)) + body)
    _require(max(len(code), len(table)) <= 1 << 20, 'VM section exceeds 1 MiB')
    return code, bytes(table)
