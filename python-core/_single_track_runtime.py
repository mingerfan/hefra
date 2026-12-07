"""S0 CPU bundle writer and session client (runtime.h, vm.h and bundle.h v1)."""

from array import array
from contextlib import contextmanager
import ctypes as ct
from functools import cache
from operator import index
from pathlib import Path
import sys


_U32 = ct.c_uint32
_U64 = ct.c_uint64
_I64 = ct.c_int64
_P = ct.POINTER
_Bytes = _P(ct.c_uint8)
_Handle = ct.c_void_p  # opaque HefraSession* or HefraVmRef*


class _Status(ct.Structure):
    _fields_ = [("code", ct.c_int), ("message", ct.c_char * 256)]


class _Section(ct.Structure):
    _fields_ = [("kind", _U32), ("id", _U32), ("alignment", _U32),
                ("data", _Bytes), ("length", ct.c_size_t)]


class _Options(ct.Structure):
    _fields_ = [("abi_version", _U32), ("struct_size", _U32), ("enabled_features", _U64),
                ("force_plan_id", _U32), ("allow_count", _U32), ("allowlist", _P(ct.c_char_p)),
                ("bundle_sha256", _Bytes), ("deployment_count", _U32), ("reserved", _U32),
                ("deployments", ct.c_void_p), ("domain_count", _U32), ("reserved2", _U32),
                ("domains", ct.c_void_p)]


class _View(ct.Structure):
    _fields_ = [("struct_size", _U32), ("dtype", _U32), ("data", ct.c_void_p),
                ("byte_length", _U64), ("rank", _U32), ("is_writable", ct.c_uint8),
                ("reserved", ct.c_uint8 * 3), ("shape", _I64 * 8)]


class _Args(ct.Structure):
    _fields_ = [("i64_args", _P(_I64)), ("num_i64_args", _U32), ("ref_args", _P(_Handle)),
                ("num_ref_args", _U32), ("i64_rets", _P(_I64)), ("num_i64_rets", _U32),
                ("ref_rets", _P(_Handle)), ("num_ref_rets", _U32)]


class HefraSessionStats(ct.Structure):
    """Owned snapshot from hefra_session_inspect, valid after session destruction."""

    _fields_ = [(name, _U32) for name in (
        "plan_id", "candidates_tried", "device_kind", "quarantined",
    )] + [(name, _U64) for name in (
        "invocations_completed", "arena_bytes", "workspace_bytes", "slot_bytes", "staging_bytes",
        "file_bytes_read", "live_allocations", "free_events", "dispatch_submissions", "parameter_loads",
    )]


@cache
def _runtime():
    from .mlir import ir  # bootstrap the selected native profile, including its host registry

    if sys.byteorder != "little" or ct.sizeof(_Handle) != 8:
        raise RuntimeError("Hefra runtime ABI v1 requires a little-endian 64-bit host")
    name = "libhefra_runtime.dylib" if sys.platform == "darwin" else "libhefra_runtime.so"
    # Resolve the *directory*: in editable builds ir.py can symlink to LLVM sources.
    lib = ct.CDLL(str(Path(ir.__file__).parent.resolve() / "_mlir_libs" / name))

    def bind(symbol, result, *arguments):
        fn = getattr(lib, symbol)
        fn.argtypes = arguments
        fn.restype = result

    bind("hefra_runtime_abi_version", _U32)
    if lib.hefra_runtime_abi_version() != 1:
        raise RuntimeError("unsupported Hefra runtime ABI (expected v1)")
    bind("hefra_bundle_serialize", _Status, _P(_Section), _U32, _P(_Bytes), _P(ct.c_size_t))
    bind("hefra_bundle_free", None, ct.c_void_p)
    bind("hefra_session_open", _Status, _Bytes, ct.c_size_t, _P(_Options), _P(_Handle))
    bind("hefra_session_invoke", _Status, _Handle, _U32, _P(_Args))
    bind("hefra_session_inspect", _Status, _Handle, _P(HefraSessionStats))
    bind("hefra_session_close", _Status, _Handle)
    bind("hefra_session_destroy", None, _Handle)
    bind("hefra_vm_alloc_host_view", _Handle, _U32, _U32, _P(_I64), _P(_View))
    bind("hefra_vm_inspect_host_view", ct.c_int32, _Handle, _P(_View))
    bind("hefra_vm_ref_release", None, _Handle)
    return lib


def _check(status: _Status, where: str):
    if status.code:
        message = status.message.decode("utf-8", errors="replace")
        raise RuntimeError(f"{where} failed ({status.code}): {message}")


def _byte_ptr(data: bytes):
    # The c_char_p retains the immutable bytes. Binary lengths are always passed explicitly.
    return ct.cast(ct.c_char_p(data), _Bytes)


def _uint32(value):
    value = index(value)
    if not 0 <= value < 2**32:
        raise ValueError("section kind/id must fit uint32")
    return value


def serialize_sections(sections: list[tuple[int, int, bytes]]) -> bytes:
    """Write (kind, id, payload) sections in order with the native HFR0 serializer."""
    if not 1 <= len(sections) <= 65536:
        raise ValueError("expected 1..65536 bundle sections")
    records = (_Section * len(sections))()
    for i, (kind, section_id, data) in enumerate(sections):
        if type(data) is not bytes:
            raise TypeError("section payload must be bytes")
        records[i] = _Section(_uint32(kind), _uint32(section_id), 64, _byte_ptr(data), len(data))

    lib = _runtime()
    output, size = _Bytes(), ct.c_size_t()
    try:
        _check(lib.hefra_bundle_serialize(records, len(records), ct.byref(output), ct.byref(size)),
               "hefra_bundle_serialize")
        if not output or not size.value:
            raise RuntimeError("hefra_bundle_serialize returned no bundle")
        return ct.string_at(output, size.value)
    finally:
        if output:
            lib.hefra_bundle_free(output)


def _options(digest, allowlist):
    if type(digest) is not bytes or len(digest) != 32:
        raise ValueError("bundle_sha256 must be 32 raw digest bytes from a trusted source")
    if not isinstance(allowlist, tuple):
        raise TypeError("allowlist must be a tuple of import names")
    if len(allowlist) > 64:
        raise ValueError("at most 64 allowed imports")
    names = []
    for name in allowlist:
        if not isinstance(name, str) or "\0" in name:
            raise ValueError("expected a NUL-free import name")
        names.append(name.encode("ascii"))
    # All omitted fields zero/NULL, in particular deployments and domains. ctypes
    # keeps both pointer fields' backing objects alive with the options record.
    return _Options(abi_version=1, struct_size=ct.sizeof(_Options), bundle_sha256=_byte_ptr(digest),
                    allowlist=(ct.c_char_p * len(names))(*names) if names else None, allow_count=len(names))


@contextmanager
def _session(lib, bundle, options):
    handle = _Handle()
    try:
        _check(lib.hefra_session_open(_byte_ptr(bundle), len(bundle), ct.byref(options), ct.byref(handle)),
               "hefra_session_open")
        if not handle:
            raise RuntimeError("hefra_session_open returned no session")
        yield handle
    finally:
        if handle:
            lib.hefra_session_destroy(handle)  # closes on the error path too


# HefraHostDType numbers (NOT HefraBindingFormat numbers) and native array types.
_RESIDUES = {"canonical_u32_le": (7, "I"), "canonical_u64_le": (2, "Q")}
_F64 = 3


def _check_view(view, dtype, count, nbytes):
    if (view.struct_size != ct.sizeof(_View) or view.dtype != dtype or view.rank != 1
            or view.shape[0] != count or view.byte_length != nbytes or (nbytes and not view.data)):
        raise RuntimeError("unexpected host view descriptor (type, shape, or storage)")


def _read_result(lib, ref, dtype, code, count):
    view = _View()
    if not ref or not lib.hefra_vm_inspect_host_view(ref, ct.byref(view)):
        raise RuntimeError("expected a host view result from hefra_session_invoke")
    values = array(code)
    _check_view(view, dtype, count, count * values.itemsize)
    if view.byte_length:
        values.frombytes(ct.string_at(view.data, view.byte_length))
    return values.tolist()


def run_self_describing_bundle(path, a, b, summary=None, *, bundle_sha256: bytes, residue_format: str,
                               allowlist: tuple[str, ...]) -> tuple[list[int], list[float] | None, HefraSessionStats]:
    """Invoke S0 export 0 with two flat component/limb/coeff vectors and an optional f64 vector.

    Supply the independently approved digest and allowed import names; session_open can
    execute trusted native code. Register any allowed host extension before calling.
    The returned stats include measured live allocations after native close.
    """
    options = _options(bundle_sha256, allowlist)
    if residue_format not in _RESIDUES:
        raise ValueError(f"unsupported residue format: {residue_format!r}")
    dtype, code = _RESIDUES[residue_format]
    # array's integer conversions reject negative/out-of-width words (ctypes would wrap).
    vectors = [(dtype, array(code, iter(a))), (dtype, array(code, iter(b)))]
    count = len(vectors[0][1])
    if len(vectors[1][1]) != count:
        raise ValueError("residue vectors must have equal lengths")
    if summary is not None:
        vectors.append((_F64, array("d", iter(summary))))

    lib = _runtime()
    inputs = (_Handle * len(vectors))()
    outputs = (_Handle * (1 if summary is None else 2))()  # VM requires initially NULL slots
    stats = HefraSessionStats()
    with _session(lib, Path(path).read_bytes(), options) as session:
        try:
            for i, (input_dtype, values) in enumerate(vectors):
                view = _View()
                shape = _I64(len(values))
                inputs[i] = lib.hefra_vm_alloc_host_view(input_dtype, 1, ct.byref(shape), ct.byref(view))
                if not inputs[i]:
                    raise RuntimeError(f"hefra_vm_alloc_host_view failed for argument {i}")
                _check_view(view, input_dtype, len(values), len(values) * values.itemsize)
                if not view.is_writable:
                    raise RuntimeError("new host view is not writable")
                if view.byte_length:
                    ct.memmove(view.data, values.buffer_info()[0], view.byte_length)
            args = _Args(ref_args=inputs, num_ref_args=len(inputs), ref_rets=outputs, num_ref_rets=len(outputs))
            _check(lib.hefra_session_invoke(session, 0, ct.byref(args)), "hefra_session_invoke")
            result = _read_result(lib, outputs[0], dtype, code, count)
            host_summary = None if summary is None else _read_result(lib, outputs[1], _F64, "d", 3)
        finally:
            # Inputs were borrowed by invoke. Each successful result slot holds
            # its own +1, even if an export returned a reference to an input.
            for slots in (outputs, inputs):
                for ref in slots:
                    if ref:
                        lib.hefra_vm_ref_release(ref)
        _check(lib.hefra_session_close(session), "hefra_session_close")
        _check(lib.hefra_session_inspect(session, ct.byref(stats)), "hefra_session_inspect")
    return result, host_summary, stats
