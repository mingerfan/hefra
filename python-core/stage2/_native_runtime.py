"""Invoke a single-device HDS1 bundle using caller-approved paths and policy."""

from array import array
import ctypes as ct
from functools import cache
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from uuid import UUID

from ..cache import ContentStore
from .._single_track_runtime import (
    HefraSessionStats, _Args, _Bytes, _F64, _Handle, _I64, _Options, _P, _RESIDUES,
    _Section, _Status, _U32, _U64, _View, _byte_ptr, _check, _check_view,
    _options, _read_result, _runtime, _session,
)
from . import _native_wire as wire


class _Mount(ct.Structure):
    _fields_ = [('immutable_path', ct.c_char_p), ('manifest_entry', _U32), ('binding_format', _U32)]


class _Deployment(ct.Structure):
    _fields_ = [('plan_id', _U32), ('exec_count', _U32), ('executables', ct.c_void_p), ('cpu_target_hash', _U64),
                ('cuda_uuid', ct.c_uint8 * 16), ('manifest_bytes', _Bytes), ('manifest_size', ct.c_size_t),
                ('manifest_id', _U32), ('mount_count', _U32), ('mounts', _P(_Mount))]


class HefraSessionInspection(ct.Structure):
    """Owned post-close snapshot; v1 counters accessible as .stats.foo or .foo."""

    _anonymous_ = ('stats',)
    _fields_ = [('stats', HefraSessionStats)] + [(k, _U64) for k in (
        'invocation_wall_ns', 'h2d_bytes', 'd2h_bytes', 'validation_bytes_read', 'reserved_vram_bytes',
        'current_vram_bytes', 'collective_cpu_copy_bytes', 'collective_local_d2d_bytes', 'collective_p2p_bytes',
        'collective_d2h_bytes', 'collective_h2d_bytes',
    )] + [('rank_count', _U32), ('transport', _U32)]


@cache
def _library(runtime_lib=None):
    sizes = tuple(ct.sizeof(t) for t in (_Handle, _Options, _Mount, _Deployment, HefraSessionInspection))
    if sys.byteorder != 'little' or sizes != (8, 72, 16, 72, 192):
        raise RuntimeError('unsupported native runtime structure layout')
    # CPU keeps using the wheel runtime and its host function registry. CUDA
    # opens an independent DSO: all native calls, even PARAM_INDEX serialization
    # and VM reference release, must use that same library.
    lib = _runtime() if runtime_lib is None else ct.CDLL(runtime_lib)

    def bind(symbol, ret, *args):
        try:
            fn = getattr(lib, symbol)
        except AttributeError as exc:
            raise RuntimeError(f'incompatible Hefra runtime: missing {symbol}') from exc
        fn.argtypes, fn.restype = args, ret
        return fn

    if bind('hefra_runtime_abi_version', _U32)() != 1:
        raise RuntimeError('unsupported Hefra runtime ABI (expected v1)')
    bind('hefra_bundle_serialize', _Status, _P(_Section), _U32, _P(_Bytes), _P(ct.c_size_t))
    bind('hefra_bundle_free', None, ct.c_void_p)
    bind('hefra_bundle_verify', _Status, _Bytes, ct.c_size_t, _U64, _P(_Handle))
    bind('hefra_bundle_find', _Status, _Handle, _U32, _P(_Section))
    bind('hefra_bundle_destroy', None, _Handle)
    bind('hefra_session_open', _Status, _Bytes, ct.c_size_t, _P(_Options), _P(_Handle))
    bind('hefra_session_invoke', _Status, _Handle, _U32, _P(_Args))
    bind('hefra_session_close', _Status, _Handle)
    bind('hefra_session_inspect_full', _Status, _Handle, _P(HefraSessionInspection))
    bind('hefra_session_destroy', None, _Handle)
    bind('hefra_vm_alloc_host_view', _Handle, _U32, _U32, _P(_I64), _P(_View))
    bind('hefra_vm_inspect_host_view', ct.c_int32, _Handle, _P(_View))
    bind('hefra_vm_ref_release', None, _Handle)
    return lib


def _read_plan(lib, bundle, residue_format, backend):
    """Let bundle.h verify the directory, schema and references before decoding JSON."""
    handle = _Handle()

    def section(ident, kind):
        view = _Section()
        _check(lib.hefra_bundle_find(handle, ident, ct.byref(view)), 'hefra_bundle_find')
        if view.kind != kind:
            raise ValueError('incorrect section kind')
        return view

    def record(ident, kind):
        view = section(ident, kind)
        return json.loads(ct.string_at(view.data, view.length))

    try:
        _check(lib.hefra_bundle_verify(_byte_ptr(bundle), len(bundle), wire.features(residue_format),
                                      ct.byref(handle)), 'hefra_bundle_verify')
        plan = record(wire.PLAN, wire.PLAN)
        if plan['residue_format'] != residue_format:
            raise ValueError('plan residue format differs from caller policy')
        if plan['resources']['device_kind'] != backend:
            raise ValueError(f'expected a {backend} plan; no backend fallback')
        index = plan.get('param_index_id')
        entries = record(index, wire.PARAM_INDEX)['entries'] if index else []
        ordinal = 0
        if backend == 'cuda':
            if not plan.get('dispatch_table_id'):
                raise ValueError('scheduled CUDA execution requires an embedded HDS1 table')
            vm = section(plan['vm_code_id'], wire.CODE)
            header = ct.string_at(vm.data, min(vm.length, 8))
            if len(header) != 8 or not header.startswith(b'HVM1'):
                raise ValueError('expected HVM1 bytecode')
            # Export ordinals are *function* ordinals. Some emitters place
            # the private initializer first, others keep inference at zero.
            ordinal = int(header[5] == 0)
        return plan, entries, ordinal
    finally:
        if handle:
            lib.hefra_bundle_destroy(handle)


def _catalog(lib, directory, bundle, entries, index, residue_format):
    # A publisher can supply descriptor metadata independently from the plan.
    # In this case let C compare it field by field at open, including the exact
    # encoding scale and ordered prime/digit IDs. Mount order is plan order;
    # manifest_entry is an independent ordinal into this trusted catalog.
    path = None if directory is None else Path(directory) / 'manifest.json'
    if path is None or not path.exists():
        # An explicit trusted identity->file mapping (or a trusted scoped
        # content store) and the pinned bundle jointly attest these descriptors.
        catalog, data = entries, bundle
    else:
        manifest = json.loads(path.read_bytes())
        if manifest.get('version') != 1:
            raise ValueError('unsupported ParamStore manifest version')
        catalog = [wire.parameter_entry(p, p['byte_length']) for p in manifest['parameters']]
        encoded = wire.canonical_json(dict(version=1, feature_bits=str(wire.features(residue_format)),
                                           residue_format=residue_format, entries=catalog))
        section = _Section(wire.PARAM_INDEX, index, 64, _byte_ptr(encoded), len(encoded))
        data_ptr, size = _Bytes(), ct.c_size_t()
        try:
            _check(lib.hefra_bundle_serialize(ct.byref(section), 1, ct.byref(data_ptr), ct.byref(size)),
                   'hefra_bundle_serialize')
            data = ct.string_at(data_ptr, size.value)
        finally:
            if data_ptr:
                lib.hefra_bundle_free(data_ptr)
    return data, {(e['scope'], e['content_id']): i for i, e in enumerate(catalog)}


def _attach_mounts(options, lib, bundle, digest, residue_format, mounts, directory, *, backend='cpu', cuda_uuid=None):
    # The caller's approval binds the *whole* descriptor catalog. Never
    # discover paths or keys from unauthenticated bytes, even in directory
    # mode. (session_open independently checks the same digest before dlopen.)
    if sha256(bundle).digest() != digest:
        raise RuntimeError('bundle SHA-256 does not match trusted bundle_sha256')
    plan, entries, ordinal = _read_plan(lib, bundle, residue_format, backend)
    deployment = _Deployment(plan_id=wire.PLAN)  # no executable contracts or target hash overrides
    roots = ()
    if backend == 'cuda':
        r = plan['resources']
        deployment.cuda_uuid[:] = _discover_cuda_uuid(r['target_sm']) if cuda_uuid is None else cuda_uuid
        # HDS1 v2 reserves *physical* slots; several mounted entries may use
        # a single slot. Without the optional array, retain the 1:1 ABI.
        slots = r['slot_bytes'] if 'slot_bytes' in r else [e['slot_bytes'] for e in entries]
        roots = tuple(map(int, (r['arena_bytes'], r['workspace_bytes'], r.get('persistent_bytes', 0), *slots)))
    if entries:
        _mount_entries(deployment, lib, bundle, residue_format, mounts, directory, plan['param_index_id'], entries)
    elif mounts:
        raise ValueError('unused parameter mounts (plan has no parameters)')
    if entries or backend == 'cuda':
        options.deployment_count = 1
        options.deployments = ct.cast(ct.pointer(deployment), ct.c_void_p)  # keeps backing objects alive
    return ordinal, roots


def _mount_entries(deployment, lib, bundle, residue_format, mounts, directory, index, entries):
    explicit = dict(mounts) if mounts is not None else {}
    manifest, ordinals = _catalog(lib, directory, bundle, entries, index, residue_format)
    records = (_Mount * len(entries))()
    for i, e in enumerate(entries):
        identity = (e['scope'], e['content_id'])
        if identity in explicit:
            path = explicit.pop(identity)
        elif directory is not None:
            # Scope and lowercase SHA are schema-validated. ContentStore only
            # stats the file: it never hashes/faults parameter payloads here.
            path = ContentStore(Path(directory) / e['scope']).validate(e['content_id'], int(e['byte_length']))
        else:
            raise ValueError(f'missing parameter mount: {identity}')
        path = os.fsencode(path)
        if not path or b'\0' in path:
            raise ValueError('mount path must be nonempty and NUL-free')
        if identity not in ordinals:
            raise ValueError(f'parameter missing from trusted manifest: {identity}')
        records[i] = _Mount(path, ordinals[identity], wire.binding_format(e, residue_format))
    if explicit:
        raise ValueError(f'unused parameter mounts: {tuple(explicit)!r}')
    deployment.manifest_bytes, deployment.manifest_size = _byte_ptr(manifest), len(manifest)
    deployment.manifest_id, deployment.mount_count, deployment.mounts = index, len(records), records


def run_cpu_bundle(path, *ciphertexts, summary=None, bundle_sha256, residue_format, allowlist,
                   mounts=None, output_words=None, param_store_dir=None):
    """Invoke export zero with flat residue vectors and optional f64 summary input.

    If output_words is supplied, append a fresh residue shape template of
    that length between ciphertext arguments and the optional summary view.
    Otherwise read the result using the first ciphertext's length. Return
    (residue words, optional f64 host result, HefraSessionInspection).

    The digest and allowlist are independent deployment approvals. Mounts
    maps (scope, key) to immutable paths; param_store_dir optionally resolves
    remaining identities as <scope>/<key>.bin. If present its manifest.json
    supplies independently trusted descriptors. Callers attest these mounts,
    including the full EVK content ID (validation checks size and metadata, not the
    payload hash). Native executable images and host extensions are trusted.
    """
    return _run_bundle(path, ciphertexts, summary, bundle_sha256, residue_format, allowlist,
                       mounts, output_words, param_store_dir, cuda_uuid=None, runtime_lib=None)


def _uuid_bytes(value):
    """Normalize a full caller-supplied UUID, never a CUDA ordinal or UUID prefix."""
    if isinstance(value, str):
        value = UUID(value.removeprefix('GPU-'))
    if isinstance(value, UUID):
        value = value.bytes
    try:
        raw = memoryview(value)  # also accepts CUuuid as a ctypes byte array, not an ordinal
    except TypeError:
        raw = None
    if raw is None or raw.itemsize != 1 or raw.nbytes != 16 or not any(value := raw.tobytes()):
        raise ValueError('cuda_uuid requires a nonzero 16-byte CUDA UUID')
    return value


def _discover_cuda_uuid(target_sm):
    """Choose the first exact-SM device in driver-visible order, without creating a context."""
    driver = ct.CDLL('libcuda.so.1')
    p_int = _P(ct.c_int)
    uuid = (ct.c_uint8 * 16)()

    def check(status, fn, args):
        if status:
            raise RuntimeError(f'{fn.__name__} failed with CUDA error {status} while selecting sm_{target_sm}')
        return status

    # Use the same v2 UUID API as the runtime's final UUID + SM check at open.
    for name, args in [('cuInit', (ct.c_uint,)), ('cuDeviceGetCount', (p_int,)),
                       ('cuDeviceGet', (p_int, ct.c_int)), ('cuDeviceGetAttribute', (p_int, ct.c_int, ct.c_int)),
                       ('cuDeviceGetUuid_v2', (_P(type(uuid)), ct.c_int))]:
        try:
            fn = getattr(driver, name)
        except AttributeError as exc:
            raise RuntimeError(f'CUDA driver lacks {name}') from exc
        fn.argtypes, fn.restype, fn.errcheck = args, ct.c_int, check

    driver.cuInit(0)
    count, device, major, minor = (ct.c_int() for _ in range(4))
    driver.cuDeviceGetCount(ct.byref(count))
    for i in range(count.value):
        driver.cuDeviceGet(ct.byref(device), i)
        driver.cuDeviceGetAttribute(ct.byref(major), 75, device)  # COMPUTE_CAPABILITY_MAJOR
        driver.cuDeviceGetAttribute(ct.byref(minor), 76, device)  # COMPUTE_CAPABILITY_MINOR
        if 10 * major.value + minor.value == target_sm:
            driver.cuDeviceGetUuid_v2(ct.byref(uuid), device)
            return _uuid_bytes(uuid)
    raise RuntimeError(f'no visible CUDA device matches exact sm_{target_sm}')


def run_cuda_bundle(path, *ciphertexts, cuda_uuid=None, runtime_lib=None, summary=None, bundle_sha256,
                    residue_format, allowlist, mounts=None, output_words=None, param_store_dir=None):
    """Invoke a single GPU plan; inputs and mounts match run_cpu_bundle.

    Return (output_words, stats), or (output_words, host_result, stats) when
    summary is supplied. cuda_uuid pins a device by its exact 16 raw bytes
    or full (GPU-)UUID string. If omitted, select the first visible device
    matching the verified plan's exact SM in CUDA driver enumeration order.
    runtime_lib overrides HEFRA_RUNTIME_LIB; both designate a trusted
    standalone CUDA runtime, not the compiler's CPU-only runtime. Host
    imports must be allowlisted and registered in that same runtime before
    session open; registration in the CPU wheel alone is not sufficient.
    """
    uuid = None if cuda_uuid is None else _uuid_bytes(cuda_uuid)
    path_to_lib = os.environ.get('HEFRA_RUNTIME_LIB') if runtime_lib is None else runtime_lib
    if not path_to_lib:
        raise ValueError('provide runtime_lib or HEFRA_RUNTIME_LIB for the standalone CUDA runtime')
    lib_path = str(Path(path_to_lib).expanduser().resolve(strict=True))
    words, host_result, stats = _run_bundle(path, ciphertexts, summary, bundle_sha256, residue_format, allowlist,
                                            mounts, output_words, param_store_dir, cuda_uuid=uuid, runtime_lib=lib_path)
    return (words, stats) if summary is None else (words, host_result, stats)


def _inspect(lib, session):
    snapshot = HefraSessionInspection()
    _check(lib.hefra_session_inspect_full(session, ct.byref(snapshot)), 'hefra_session_inspect_full')
    return snapshot


def _check_reservations(info, roots):
    if (info.device_kind != 2 or info.arena_bytes != roots[0] or info.workspace_bytes != roots[1]
            or info.slot_bytes != sum(roots[3:]) or info.reserved_vram_bytes != sum(roots)
            or info.current_vram_bytes != info.reserved_vram_bytes
            or info.live_allocations != sum(bool(n) for n in roots) or info.validation_bytes_read):
        raise RuntimeError('CUDA runtime allocations do not match the plan reservations')


def _run_bundle(path, ciphertexts, summary, bundle_sha256, residue_format, allowlist,
                mounts, output_words, param_store_dir, *, cuda_uuid, runtime_lib):
    opts = _options(bundle_sha256, allowlist)
    opts.enabled_features = wire.features(residue_format)
    opts.force_plan_id = wire.PLAN  # same single-plan ID used to prepare mounts
    dtype, code = _RESIDUES[residue_format]
    if len(ciphertexts) + (output_words is not None) + (summary is not None) > 64:
        raise ValueError('too many HOST_VIEW arguments')
    vectors = [(dtype, array(code, iter(values))) for values in ciphertexts]
    if output_words is not None:
        width = array(code).itemsize
        if type(output_words) is not int or not 0 <= output_words <= (64 << 20) // width:
            raise ValueError('output_words must be a valid HOST_VIEW word count')
        count = output_words
        vectors.append((dtype, array(code, [0]) * count))
    elif vectors:
        count = len(vectors[0][1])
    else:
        raise ValueError('a result-shape template or ciphertext is required')
    if summary is not None:
        vectors.append((_F64, array('d', iter(summary))))

    lib = _library(runtime_lib) if runtime_lib is not None else _library()
    bundle = Path(path).read_bytes()
    backend = 'cuda' if runtime_lib is not None else 'cpu'
    ordinal, roots = _attach_mounts(opts, lib, bundle, bundle_sha256, residue_format, mounts, param_store_dir,
                                    backend=backend, cuda_uuid=cuda_uuid)
    inputs = (_Handle * len(vectors))()
    outputs = (_Handle * (1 + (summary is not None)))()  # +1 ref result slots must start NULL
    with _session(lib, bundle, opts) as session:
        if backend == 'cuda':
            _check_reservations(_inspect(lib, session), roots)
        try:
            for i, (tag, values) in enumerate(vectors):
                view, shape = _View(), _I64(len(values))
                inputs[i] = lib.hefra_vm_alloc_host_view(tag, 1, ct.byref(shape), ct.byref(view))
                if not inputs[i]:
                    raise RuntimeError(f'hefra_vm_alloc_host_view failed for argument {i}')
                _check_view(view, tag, len(values), len(values) * values.itemsize)
                if not view.is_writable:
                    raise RuntimeError('new host view is not writable')
                if view.byte_length:
                    ct.memmove(view.data, values.buffer_info()[0], view.byte_length)
            args = _Args(ref_args=inputs, num_ref_args=len(inputs), ref_rets=outputs, num_ref_rets=len(outputs))
            _check(lib.hefra_session_invoke(session, ordinal, ct.byref(args)), 'hefra_session_invoke')
            result = _read_result(lib, outputs[0], dtype, code, count)
            stats_vector = None
            if summary is not None:
                host_view = _View()
                if (not lib.hefra_vm_inspect_host_view(outputs[1], ct.byref(host_view)) or host_view.rank != 1
                        or not 0 < host_view.shape[0] <= (64 << 20)//8):
                    raise RuntimeError('invalid host pipeline result')
                stats_vector = _read_result(lib, outputs[1], _F64, 'd', host_view.shape[0])
        finally:
            for slots in (outputs, inputs):
                for ref in slots:
                    if ref:
                        lib.hefra_vm_ref_release(ref)
        if backend == 'cuda':
            _check_reservations(_inspect(lib, session), roots)
        _check(lib.hefra_session_close(session), 'hefra_session_close')
        snapshot = _inspect(lib, session)
        if snapshot.live_allocations or snapshot.current_vram_bytes:
            raise RuntimeError('session_close left live device allocations')
        if snapshot.validation_bytes_read:
            raise RuntimeError('parameter validation accessed payload bytes')
    return result, stats_vector, snapshot
