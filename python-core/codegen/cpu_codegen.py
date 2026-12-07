"""Branch A: offline C11 CPU DSO and a synchronous ctypes verification harness."""

import ctypes as ct
from hashlib import sha256
from itertools import product
from math import prod
from pathlib import Path
import shutil

from . import (ABI_VERSION, _arithmetic, _cache_key, _cached_build, _compiler,
               _require, _run, _uint, _validate_spans)

_ALIGNMENT = 64
_FORMAT_ENUM = {"canonical_u32_le": 1, "canonical_u64_le": 2}
_QUERY = "hefra_cpu_executable_query_v1"
_INCLUDE = Path(__file__).resolve().parents[2] / "include"


def generate_cpu_source(kernel, *, target_triple_hash):
    """Emit one query table and one workgroup function using the real ABI header."""
    _require(_uint(target_triple_hash, 2**64 - 1), "invalid target_triple_hash")
    b, c = len(kernel.access), len(kernel.basis)
    gx, gy, gz = kernel.grid
    bx, by, bz = kernel.block
    lanes = prod(kernel.block)
    multiply = "__uint128_t" if kernel.bits == 64 else "uint64_t"
    modulus_check = "d->constants[c] < 2"
    if kernel.bits == 32:
        modulus_check += " || d->constants[c] > UINT32_MAX"
    helpers = _arithmetic("static inline", f"  return ({multiply})a * b % m;")
    bindings = "\n".join(f"  uint8_t* binding_{i} = d->binding_ptrs[{i}];" for i in range(b))
    access = ", ".join(f"HEFRA_BINDING_{a}" for a in kernel.access)
    fmt = f"HEFRA_FORMAT_CANONICAL_U{kernel.bits}_LE"
    formats = ", ".join([fmt] * b)
    align = ", ".join([str(_ALIGNMENT)] * b)
    pairs = kernel.in_place_pairs
    pair_array = ", ".join(f"{{{ro}, {rw}}}" for ro, rw in pairs)
    pair_decl = f"static const uint16_t pairs[][2] = {{{pair_array}}};" if pairs else ""
    return f"""#include "hefra/DispatchABI.h"
#include "hefra/ExtFunc.h"

{helpers}
static int32_t hefra_workgroup(const HefraCpuDispatchState *d, const HefraCpuWorkgroupState *w) {{
  if (!d || !w || d->abi_version != HEFRA_DISPATCH_ABI_VERSION ||
      d->struct_size != sizeof(*d) || w->struct_size != sizeof(*w) || w->reserved ||
      d->binding_count != {b}u || d->constant_count != {c}u ||
      !d->binding_ptrs || !d->binding_lengths || !d->constants ||
      d->workgroup_count[0] != {gx}u || d->workgroup_count[1] != {gy}u || d->workgroup_count[2] != {gz}u ||
      d->workgroup_size[0] != {bx}u || d->workgroup_size[1] != {by}u || d->workgroup_size[2] != {bz}u ||
      w->workgroup_id[0] >= {gx}u || w->workgroup_id[1] >= {gy}u || w->workgroup_id[2] >= {gz}u)
    return HEFRA_STATUS_INVALID_ARGUMENT;
  // The dispatch validator checks formats and overlap before workgroup fanout.
  for (uint32_t b = 0; b < {b}u; ++b) {{
    uintptr_t ptr = (uintptr_t)d->binding_ptrs[b];
    uint64_t len = d->binding_lengths[b];
    if (!ptr || ptr % {_ALIGNMENT}u || len < UINT64_C({kernel.byte_length}) || len > UINTPTR_MAX - ptr)
      return HEFRA_STATUS_INVALID_ARGUMENT;
  }}
  for (uint32_t c = 0; c < {c}u; ++c)
    if ({modulus_check})
      return HEFRA_STATUS_INVALID_ARGUMENT;
{bindings}
  uint64_t group = (w->workgroup_id[2] * UINT64_C({gy}) + w->workgroup_id[1]) * {gx}u + w->workgroup_id[0];
  uint64_t begin = group * UINT64_C({lanes});
  for (uint64_t i = begin; i < begin + UINT64_C({lanes}) && i < UINT64_C({kernel.elements}); ++i) {{
    uint64_t m = d->constants[i / UINT64_C({kernel.degree}) % {c}u];
{kernel.lane_code('    ')}
  }}
  return HEFRA_STATUS_OK;
}}

static const uint8_t access[] = {{{access}}};
static const uint8_t format[] = {{{formats}}};
static const uint32_t alignment[] = {{{align}}};
{pair_decl}
static const HefraCpuKernelMeta kernel = {{
  .entry_name = "{kernel.entry_name}", .fn = hefra_workgroup,
  .binding_count = {b}, .constant_count = {c},
  .binding_access = access, .binding_format = format, .binding_min_align = alignment,
  .expected_block_dim = {{{bx}, {by}, {bz}}},
  .local_scratch_bytes = 0, .local_scratch_align = 1,
  .in_place_pair_count = {len(pairs)}, .in_place_pairs = {'pairs' if pairs else 'NULL'},
}};
static const HefraCpuExportTable exports = {{
  .abi_version = HEFRA_DISPATCH_ABI_VERSION, .struct_size = sizeof(HefraCpuExportTable),
  .target_triple_hash = UINT64_C({target_triple_hash}), .kernel_count = 1, .kernels = &kernel,
}};
__attribute__((visibility("default")))
const HefraCpuExportTable *{_QUERY}(void) {{ return &exports; }}
"""


def compile_cpu(kernel, cache_dir, *, cc=None, include_dir=_INCLUDE):
    """Build or reuse a host PIC .so in the trusted offline Kernel Cache."""
    compiler = _compiler(cc if cc is not None else ("cc" if shutil.which("cc") else "clang"))
    triple = _run([compiler, "-dumpmachine"])
    isa = "compiler-default"
    fingerprint = _run([compiler, "--version"])
    triple_hash = int.from_bytes(sha256(f"{triple}\0{isa}".encode()).digest()[:8], "little")
    source = generate_cpu_source(kernel, target_triple_hash=triple_hash)
    include_dir = Path(include_dir).resolve()
    headers = {name: sha256((include_dir / "hefra" / name).read_bytes()).hexdigest()
               for name in ("DispatchABI.h", "ExtFunc.h")}
    flags = ("-std=c11", "-O2", "-fPIC", "-shared", "-fvisibility=hidden")
    key = _cache_key(kernel, source=source, alignment=_ALIGNMENT, triple=triple, isa=isa,
                     sm=None, options=dict(headers=headers, flags=flags),
                     toolchain=fingerprint, profile="cpu-aot")

    def build(work, output):
        c = work / "kernel.c"
        c.write_text(source, encoding="ascii")
        _run([compiler, *flags, f"-I{include_dir}", c, "-o", output / "kernel.so"])

    path, = _cached_build(cache_dir, key, ("kernel.so",), build)
    return path


_U32 = ct.c_uint32
_U64 = ct.c_uint64
_Dim = _U32 * 3
_Pair = ct.c_uint16 * 2


class HefraCpuDispatchState(ct.Structure):
    _fields_ = [("abi_version", _U32), ("struct_size", _U32), ("workgroup_count", _Dim),
                ("workgroup_size", _Dim), ("binding_count", _U32), ("constant_count", _U32),
                ("binding_ptrs", ct.POINTER(ct.c_void_p)), ("binding_lengths", ct.POINTER(_U64)),
                ("constants", ct.POINTER(_U64))]


class HefraCpuWorkgroupState(ct.Structure):
    _fields_ = [("struct_size", _U32), ("workgroup_id", _Dim), ("worker_id", _U32),
                ("reserved", _U32), ("local_scratch", ct.c_void_p), ("local_scratch_bytes", _U64)]


HefraCpuKernelFn = ct.CFUNCTYPE(ct.c_int32, ct.POINTER(HefraCpuDispatchState), ct.POINTER(HefraCpuWorkgroupState))


class HefraCpuKernelMeta(ct.Structure):
    _fields_ = [("entry_name", ct.c_char_p), ("fn", HefraCpuKernelFn), ("binding_count", _U32),
                ("constant_count", _U32), ("binding_access", ct.POINTER(ct.c_uint8)),
                ("binding_format", ct.POINTER(ct.c_uint8)), ("binding_min_align", ct.POINTER(_U32)),
                ("expected_block_dim", _Dim), ("local_scratch_bytes", _U32), ("local_scratch_align", _U32),
                ("in_place_pair_count", _U32), ("in_place_pairs", ct.POINTER(_Pair))]


class HefraCpuExportTable(ct.Structure):
    _fields_ = [("abi_version", _U32), ("struct_size", _U32), ("target_triple_hash", _U64),
                ("kernel_count", _U32), ("reserved", _U32), ("kernels", ct.POINTER(HefraCpuKernelMeta))]


def aligned_buffer(nbytes):
    """Allocate writable storage suitable for the CPU verification harness."""
    raw = bytearray(nbytes + _ALIGNMENT - 1)
    start = -ct.addressof(ct.c_char.from_buffer(raw)) % _ALIGNMENT
    return memoryview(raw)[start:start + nbytes]


class CpuExecutable:
    """Load a *trusted* generated DSO and check its metadata before invocation."""

    def __init__(self, path, kernel):
        self._kernel = kernel
        self._library = ct.CDLL(str(Path(path).resolve()))
        query = getattr(self._library, _QUERY)
        query.argtypes = []
        # Read the stable version/size prefix before accessing the full table.
        query.restype = ct.POINTER(_U32)
        ptr = query()
        _require(ptr and ptr[0] == ABI_VERSION and ptr[1] == ct.sizeof(HefraCpuExportTable),
                 "invalid CPU export table version or size")
        self.table = ct.cast(ptr, ct.POINTER(HefraCpuExportTable)).contents
        _require(self.table.kernel_count == 1 and not self.table.reserved and self.table.kernels,
                 "invalid CPU export table")
        meta = self.meta = self.table.kernels[0]
        b, c = len(kernel.access), len(kernel.basis)
        pairs = kernel.in_place_pairs
        _require(meta.entry_name == kernel.entry_name.encode() and meta.fn
                 and meta.binding_count == b and meta.constant_count == c and tuple(meta.expected_block_dim) == kernel.block
                 and meta.local_scratch_bytes == 0 and meta.local_scratch_align == 1
                 and meta.binding_access and meta.binding_format and meta.binding_min_align
                 and meta.in_place_pair_count == len(pairs) and bool(meta.in_place_pairs) == bool(pairs),
                 "CPU kernel metadata mismatch")
        _require(meta.binding_access[:b] == [int(a == "RW") for a in kernel.access]
                 and meta.binding_format[:b] == [_FORMAT_ENUM[kernel.binding_format]] * b
                 and meta.binding_min_align[:b] == [_ALIGNMENT] * b
                 and tuple(tuple(meta.in_place_pairs[i]) for i in range(len(pairs))) == pairs,
                 "CPU binding metadata mismatch")

    def invoke(self, bindings, constants, *, formats):
        """Call all workgroups synchronously on caller-owned writable buffers.

        ``formats`` supply physical format tags, not guesses from buffer size.
        Like the native launch boundary, the caller must keep buffers alive and
        not access them concurrently during dispatch.
        """
        kernel = self._kernel
        b, c = len(kernel.access), len(kernel.basis)
        _require(tuple(formats) == (kernel.binding_format,) * b, "CPU binding_format mismatch")
        _require(len(bindings) == b and len(constants) == c
                 and all(_uint(m, 2**kernel.bits - 1, 2) for m in constants), "invalid CPU bindings or moduli")
        views = [memoryview(buf).cast("B") for buf in bindings]
        _require(all(not v.readonly and v.nbytes for v in views), "expected nonempty writable CPU buffers")
        spans = tuple((ct.addressof(ct.c_char.from_buffer(v)), v.nbytes) for v in views)
        _validate_spans(spans, kernel.access, (_ALIGNMENT,) * b, (kernel.byte_length,) * b, kernel.in_place_pairs)
        d = HefraCpuDispatchState(ABI_VERSION, ct.sizeof(HefraCpuDispatchState), _Dim(*kernel.grid),
                                  _Dim(*kernel.block), b, c, (ct.c_void_p * b)(*(p for p, _ in spans)),
                                  (_U64 * b)(*(n for _, n in spans)), (_U64 * c)(*constants))
        w = HefraCpuWorkgroupState(ct.sizeof(HefraCpuWorkgroupState))
        fn = self.meta.fn
        for z, y, x in product(*(range(n) for n in reversed(kernel.grid))):
            w.workgroup_id[:] = x, y, z
            status = fn(ct.byref(d), ct.byref(w))
            if status:
                raise RuntimeError(f"{kernel.entry_name}: workgroup {(x, y, z)} failed with status {status}")
