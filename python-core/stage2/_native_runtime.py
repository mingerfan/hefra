"""Invoke scheduled HDS1 bundles using caller-approved paths and policy."""

from array import array
from contextlib import contextmanager, ExitStack
import ctypes as ct
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import resource
import stat
from struct import unpack_from
import sys
from uuid import UUID

from ..cache import BlobRange, ContentStore
from .._native.ffi import (
    HefraSessionStats, _Args, _Bytes, _F64, _Handle, _I64, _Options, _P, _RESIDUES,
    _Section, _Status, _U32, _U64, _View, _byte_ptr, _check, _check_view,
    _options, _read_result, _runtime, _session,
)
from . import _hds, _native_wire as wire


# Convenience policies, never implicit grants. User extensions require a
# separate, explicit allowlist entry even when a plan imports them.
CUDA_ASYNC_BUILTINS = ('hal.upload_rank', 'hal.download_like_rank', 'hal.download_results', 'hal.fill_rank', 'hal.copy_rank',
                       'hal.fence_join', 'hal.fence_await', 'param.load_slot_async', 'hal.dispatch_async',
                       'hal.dispatch_range_async', 'param.load_slot_async_on')
MULTIGPU_BUILTINS = (*CUDA_ASYNC_BUILTINS, 'hal.collective_async', 'hal.transfer_async')


class _SessionRank(ct.Structure):
    _fields_ = [('logical_rank', _U32), ('uuid', ct.c_uint8 * 16)]


class _DomainDeployment(ct.Structure):
    _fields_ = [('plan_id', _U32), ('rank_count', _U32), ('ranks', _P(_SessionRank)),
                ('collective_count', _U32), ('reserved', _U32), ('collectives', ct.c_void_p)]


class _Mount(ct.Structure):
    _fields_ = [('immutable_path', ct.c_char_p), ('manifest_entry', _U32), ('binding_format', _U32)]


_Lease = ct.CFUNCTYPE(None, ct.c_void_p)


class _PinnedMount(ct.Structure):
    # ABI v1 memory sidecar. Only CPU accepts ordinary read-only mappings;
    # CUDA requires portable page-locked memory and always keeps file mounts.
    _fields_ = [('plan_id', _U32), ('mount_index', _U32), ('data', ct.c_void_p),
                ('byte_length', _U64), ('owner', ct.c_void_p), ('retain', _Lease), ('release', _Lease)]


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
    sizes = tuple(ct.sizeof(t) for t in (_Handle, _Options, _Mount, _Deployment, _SessionRank, _DomainDeployment, HefraSessionInspection))
    if (sys.byteorder != 'little' or sizes != (8, 72, 16, 72, 20, 32, 192)
            or _Options.domain_count.offset != 56 or _Options.domains.offset != 64
            or _DomainDeployment.collectives.offset != 24 or _SessionRank.uuid.offset != 4):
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
    bind('hefra_session_inspect_timing', _Status, _Handle, _P(_U64), _P(_U64))
    bind('hefra_session_destroy', None, _Handle)
    bind('hefra_vm_alloc_host_view', _Handle, _U32, _U32, _P(_I64), _P(_View))
    bind('hefra_vm_inspect_host_view', ct.c_int32, _Handle, _P(_View))
    bind('hefra_vm_ref_release', None, _Handle)
    return lib


def _read_plan(lib, bundle, residue_format, backend, enabled_features):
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
        _check(lib.hefra_bundle_verify(_byte_ptr(bundle), len(bundle), enabled_features,
                                      ct.byref(handle)), 'hefra_bundle_verify')
        plan = record(wire.PLAN, wire.PLAN)
        if plan['residue_format'] != residue_format:
            raise ValueError('plan residue format differs from caller policy')
        if plan['resources']['device_kind'] != backend:
            raise ValueError(f'expected a {backend} plan; no backend fallback')
        index = plan.get('param_index_id')
        entries = record(index, wire.PARAM_INDEX)['entries'] if index else []
        ordinal, nargs, degree = 0, None, None
        if backend == 'cuda' or 'output_spans' in plan['resources']:
            host_only = 'host_imports' in plan and (
                'logical_ranks' not in plan['resources'] or plan.get('host_buffer_sites'))
            communication_only = plan.get('collective_table_id') and plan['resources'].get('output_spans')
            if not plan.get('dispatch_table_id') and not (
                    not plan['exec_meta_ids'] and (host_only or communication_only)):
                raise ValueError('scheduled execution requires an embedded HDS1 table')
            vm = section(plan['vm_code_id'], wire.CODE)
            header = ct.string_at(vm.data, min(vm.length, 1024))
            if len(header) < 8 or not header.startswith(b'HVM1'):
                raise ValueError('expected HVM1 bytecode')
            # Export ordinals are *function* ordinals. Some emitters place
            # the private initializer first, others keep inference at zero.
            ordinal = int(header[5] == 0)
            # The export may reuse an input as the download shape template.
            nargs = _export_nargs(header, ordinal)
            if plan.get('host_buffer_sites'):
                degree = plan['host_buffer_sites'][0]['degree']
            if 'logical_ranks' in plan['resources'] and 'dispatch_table_id' in plan:
                table = section(plan['dispatch_table_id'], wire.DISPATCH_TABLE)
                # Borrow this already verified section only until handle destroy.
                data = ct.cast(table.data, _P(ct.c_uint8 * table.length)).contents
                compiled = _scheduled_degree(memoryview(data).cast('B'))
                if degree and compiled and degree != compiled:
                    raise ValueError('host call degree differs from CUDA modulus initializer')
                degree = compiled or degree
        return plan, entries, ordinal, nargs, degree
    finally:
        if handle:
            lib.hefra_bundle_destroy(handle)


def _export_nargs(code, ordinal):
    # HVM1 prefix: globals, then function headers, separately from bodies.
    # Only the first or second header is needed (one optional initializer).
    off = 8 + code[7]
    for i in range(ordinal + 1):
        if off + 7 > len(code):
            raise ValueError('truncated HVM1 function header')
        public, _, nref, ni, na, no, nr = code[off:off+7]
        if i == ordinal:
            if public != 1 or ni or no or max(na, nr) > 64:
                raise ValueError('expected a ranked HOST_VIEW export')
            return na
        off += 11 + nref + na + nr


def _scheduled_degree(table):
    # In the S3c static CUDA library init_mod(N,q) binds the ring degree.
    # Runtime verified first-use order: scanning the v4 dictionary finds the
    # same first initializer as the flat schedule, without expanding it.
    version, _, descriptors, off = _hds.layout(table)
    if version not in (3, 4):
        raise ValueError('explicit CUDA domains require HDS1 v3 or v4')
    for _ in range(descriptors):
        constants, bindings, flags = unpack_from('<III', table, off + 44)
        off += 56 + 48 * bindings
        length = table[off]
        name = table[off+1:off+1+length]
        off += 1 + length
        if flags & 2:
            if flags & 1 and constants == 2 and name in (b'hefra_init_mod_u64', b'hefra_init_mod_u32'):
                degree = unpack_from('<Q', table, off)[0]
                if degree < 2 or degree & (degree - 1):
                    raise ValueError('invalid compiled CUDA ring degree')
                return degree
            off += 8 * constants
    return None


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
    by_descriptor = {wire.parameter_identity(e): i for i, e in enumerate(catalog)}
    if len(by_descriptor) != len(catalog):
        raise ValueError('duplicate parameter descriptor in trusted manifest')
    try:
        return data, [by_descriptor[wire.parameter_identity(e)] for e in entries]
    except KeyError as error:
        raise RuntimeError('parameter descriptor missing from trusted manifest') from error


def _attach_mounts(options, lib, bundle, digest, residue_format, mounts, directory, *, backend='cpu', cuda_uuids=None):
    # The caller's approval binds the *whole* descriptor catalog. Never
    # discover paths or keys from unauthenticated bytes, even in directory
    # mode. (session_open independently checks the same digest before dlopen.)
    if sha256(bundle).digest() != digest:
        raise RuntimeError('bundle SHA-256 does not match trusted bundle_sha256')
    plan, entries, ordinal, nargs, degree = _read_plan(lib, bundle, residue_format, backend, options.enabled_features)
    deployment = _Deployment(plan_id=wire.PLAN)  # no executable contracts or target hash overrides
    roots, rank_count, transport = (), 1, 0
    if backend == 'cuda':
        r = plan['resources']
        logical = r.get('logical_ranks')
        if logical is not None:
            rank_count = len(logical)
            transport = {'host_staged': 1, 'p2p': 2}.get(r.get('transport'))
            if not transport or not 1 <= rank_count <= 64 or len(set(logical)) != rank_count:
                raise ValueError('invalid CUDA collective domain or unsupported transport')
        elif 'transport' in r:
            raise ValueError('CUDA transport requires explicit logical_ranks')
        if cuda_uuids is None:
            cuda_uuids = _discover_cuda_uuids(r['target_sm'], rank_count)
        if len(cuda_uuids) != rank_count or len(set(cuda_uuids)) != rank_count:
            raise ValueError('expected one distinct CUDA UUID per logical rank in plan order')
        if logical is None:
            deployment.cuda_uuid[:] = cuda_uuids[0]
        else:
            ranks = (_SessionRank * rank_count)()
            for rec, rank, uuid in zip(ranks, logical, cuda_uuids, strict=True):
                rec.logical_rank, rec.uuid[:] = rank, uuid
            # Explicit domains MUST NOT also populate deployment.cuda_uuid.
            # Groups, if any, come only from the plan, never from the caller.
            domain = _DomainDeployment(plan_id=wire.PLAN, rank_count=rank_count, ranks=ranks)
            options.domain_count = 1
            options.domains = ct.cast(ct.pointer(domain), ct.c_void_p)
        # HDS1 v2 reserves *physical* slots; several mounted entries may use
        # a single slot. Without the optional array, retain the 1:1 ABI.
        slots = r['slot_bytes'] if 'slot_bytes' in r else [e['slot_bytes'] for e in entries]
        roots = tuple(map(int, (r['arena_bytes'], r['workspace_bytes'], r.get('persistent_bytes', 0), *slots)))
    if entries:
        spans = _mount_entries(deployment, lib, bundle, residue_format, mounts, directory,
                               plan['param_index_id'], entries)
        if backend == 'cpu':
            soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
            # Native file mounts retain a descriptor per inode until close.
            # Bound that cost without changing process-wide resource limits.
            mapped = bool(spans) or len(entries) >= 512
            if not mapped and soft != resource.RLIM_INFINITY:
                try:
                    used = len(os.listdir('/proc/self/fd'))
                except OSError:
                    used = 0
                mapped = used + len(entries) + 32 >= soft
            if mapped:
                options._cpu_sources = spans, [int(e['byte_length']) for e in entries]
        elif spans:
            raise ValueError('CUDA requires whole-file parameter mounts')
    elif mounts:
        raise ValueError('unused parameter mounts (plan has no parameters)')
    if entries or backend == 'cuda':
        options.deployment_count = 1
        options.deployments = ct.cast(ct.pointer(deployment), ct.c_void_p)  # keeps backing objects alive
    output_bytes = tuple(int(v['byte_length']) for v in plan['resources'].get('output_spans', ()))
    return ordinal, roots, rank_count, transport, nargs, degree, output_bytes


def _mount_entries(deployment, lib, bundle, residue_format, mounts, directory, index, entries):
    explicit = dict(mounts) if mounts is not None else {}
    manifest, ordinals = _catalog(lib, directory, bundle, entries, index, residue_format)
    records = (_Mount * len(entries))()
    unused = set(explicit)
    stores, spans = {}, {}
    for i, e in enumerate(entries):
        # Paths identify physical files; multiple logical entries may share one.
        identity = (e['scope'], e['content_id'])
        if identity in explicit:
            path = explicit[identity]
            unused.discard(identity)
        elif directory is not None:
            # Scope and lowercase SHA are schema-validated. ContentStore only
            # stats the file: it never hashes/faults parameter payloads here.
            scope = e['scope']
            if scope not in stores:
                stores[scope] = ContentStore(Path(directory) / scope)
            path = stores[scope].validate(e['content_id'], int(e['byte_length']))
            if isinstance(path, BlobRange):
                spans[i] = path
                path = path.path
        else:
            raise ValueError(f'missing parameter mount: {identity}')
        path = os.fsencode(path)
        if not path or b'\0' in path:
            raise ValueError('mount path must be nonempty and NUL-free')
        records[i] = _Mount(path, ordinals[i], wire.binding_format(e, residue_format))
    if unused:
        raise ValueError(f'unused parameter mounts: {tuple(unused)!r}')
    deployment.manifest_bytes, deployment.manifest_size = _byte_ptr(manifest), len(manifest)
    deployment.manifest_id, deployment.mount_count, deployment.mounts = index, len(records), records
    return spans


@contextmanager
def _mapped_cpu_session(lib, bundle, options):
    """Borrow file-backed CPU ranges, closing each source fd immediately.

    POSIX mmap keeps the inode alive without an fd (Python 3.12 mmap would
    dup it). No MAP_POPULATE: startup validation still faults no payloads.
    CPU invocation and destruction are synchronous; retain the independent
    owner for the whole session, including failed opens and invoke errors.
    """
    libc = ct.CDLL(None, use_errno=True)
    libc.mmap.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_int, ct.c_int, ct.c_int64]
    libc.mmap.restype = ct.c_void_p
    libc.munmap.argtypes = [ct.c_void_p, ct.c_size_t]
    open_session = lib['hefra_session_open_with_pinned']
    open_session.argtypes = [_Bytes, ct.c_size_t, _P(_Options), _P(_PinnedMount), _U32, _P(_Handle)]
    open_session.restype = _Status
    deployment = ct.cast(options.deployments, _P(_Deployment)).contents
    spans, sizes = options._cpu_sources
    pins = (_PinnedMount * len(sizes))()
    mappings = {}
    # An independent lease outlives every native lease for this synchronous
    # CPU-only session. The runtime can retain/release without Python I/O.
    lease = _Lease(lambda _: None)
    with ExitStack() as stack:
        for i, size in enumerate(sizes):
            mount = deployment.mounts[i]
            path = mount.immutable_path
            span = spans.get(i)
            extent = span.shard_size if span else size
            if (path, extent) not in mappings:
                fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
                try:
                    st = os.fstat(fd)
                    if not stat.S_ISREG(st.st_mode) or st.st_size != extent or not extent:
                        raise ValueError('CPU parameter mount length or type mismatch')
                    base = libc.mmap(None, extent, mmap.PROT_READ, mmap.MAP_PRIVATE, fd, 0)
                    if base == ct.c_void_p(-1).value:
                        raise OSError(ct.get_errno(), 'cannot map CPU parameter')
                    stack.callback(libc.munmap, base, extent)
                    mappings[path, extent] = base
                finally:
                    os.close(fd)
            data = mappings[path, extent] + (span.offset if span else 0)
            pins[i] = _PinnedMount(wire.PLAN, i, data, size, None, lease, lease)
            mount.immutable_path = None
        handle = _Handle()
        try:
            _check(open_session(_byte_ptr(bundle), len(bundle), ct.byref(options), pins, len(pins), ct.byref(handle)),
                   'hefra_session_open_with_pinned')
            if not handle:
                raise RuntimeError('hefra_session_open_with_pinned returned no session')
            yield handle
        finally:
            if handle:
                lib.hefra_session_destroy(handle)


def run_cpu_bundle(path, *ciphertexts, summary=None, bundle_sha256, residue_format, allowlist,
                   mounts=None, output_words=None, param_store_dir=None, allow_research=False):
    """Invoke export zero with flat residue vectors and optional f64 summary input.

    Return (residue words, optional f64 host result, HefraSessionInspection).
    Multiple ciphertexts return a tuple of independent vectors in declaration
    order. Their sizes come from the verified plan; output_words may be a
    list/tuple of expected word counts. Allowlist hal.download_results for
    these plans. A legacy single result still uses output_words to supply a
    shape template if its length differs from the first input's.

    Research plans additionally require allow_research=True; this does not
    replace digest, import or parameter approvals. Mounts
    maps (scope, key) to immutable paths; param_store_dir optionally resolves
    remaining identities as <scope>/<key>.bin or a trusted pack in that
    scope. Large catalogues and packed ranges use CPU-only file mappings
    rather than retaining one descriptor per key. If present manifest.json
    supplies independently trusted descriptors. Callers attest these mounts,
    including the full EVK content ID (validation checks size and metadata, not the
    payload hash). Native executable images and host extensions are trusted.
    """
    return _run_bundle(path, ciphertexts, summary, bundle_sha256, residue_format, allowlist,
                       mounts, output_words, param_store_dir, cuda_uuids=None, runtime_lib=None,
                       allow_research=allow_research)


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


def _discover_cuda_uuids(target_sm, count):
    """Select distinct, exact-SM UUIDs in driver-visible order without creating contexts."""
    if type(count) is not int or not 1 <= count <= 64:
        raise ValueError('expected 1..64 CUDA devices')
    found = []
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
    visible, device, major, minor = (ct.c_int() for _ in range(4))
    driver.cuDeviceGetCount(ct.byref(visible))
    for i in range(visible.value):
        driver.cuDeviceGet(ct.byref(device), i)
        driver.cuDeviceGetAttribute(ct.byref(major), 75, device)  # COMPUTE_CAPABILITY_MAJOR
        driver.cuDeviceGetAttribute(ct.byref(minor), 76, device)  # COMPUTE_CAPABILITY_MINOR
        if 10 * major.value + minor.value == target_sm:
            driver.cuDeviceGetUuid_v2(ct.byref(uuid), device)
            raw = _uuid_bytes(uuid)
            if raw in found:
                raise RuntimeError('CUDA driver reported a duplicate UUID')
            found.append(raw)
            if len(found) == count:
                return tuple(found)
    raise RuntimeError(f'need {count} visible CUDA device(s) matching exact sm_{target_sm}; found {len(found)}')


def _discover_cuda_uuid(target_sm):
    return _discover_cuda_uuids(target_sm, 1)[0]


def run_cuda_bundle(path, *ciphertexts, cuda_uuid=None, cuda_uuids=None, runtime_lib=None, summary=None, bundle_sha256,
                    residue_format, allowlist, mounts=None, output_words=None, param_store_dir=None,
                    ncomp_in=2, ncomp_out=2, poly_degree=None, allow_research=False):
    """Invoke a CUDA plan (including explicit domains); inputs and mounts match run_cpu_bundle.

    Return (output_words, stats), or (output_words, host_result, stats) when
    summary is supplied. cuda_uuid pins a device by its exact 16 raw bytes
    or full (GPU-)UUID string. If omitted, select the first visible device
    matching the verified plan's exact SM in CUDA driver enumeration order.
    runtime_lib overrides HEFRA_RUNTIME_LIB; both designate a trusted
    standalone CUDA runtime, not the compiler's CPU-only runtime. Host
    imports must be allowlisted. For non-embedded callbacks, register in
    that same runtime before session open, not just in the CPU wheel.
    """
    if cuda_uuid is not None:
        if cuda_uuids is not None:
            raise ValueError('provide cuda_uuid or cuda_uuids, not both')
        cuda_uuids = (cuda_uuid,)
    return run_multigpu_bundle(path, *ciphertexts, cuda_uuids=cuda_uuids, runtime_lib=runtime_lib,
                               bundle_sha256=bundle_sha256, residue_format=residue_format, allowlist=allowlist,
                               mounts=mounts, output_words=output_words, param_store_dir=param_store_dir,
                               ncomp_in=ncomp_in, ncomp_out=ncomp_out, poly_degree=poly_degree, summary=summary,
                               allow_research=allow_research)


def run_multigpu_bundle(path, *ciphertexts, cuda_uuids=None, runtime_lib=None, bundle_sha256, residue_format,
                        allowlist, mounts=None, output_words=None, param_store_dir=None, ncomp_in=2, ncomp_out=2,
                        poly_degree=None, summary=None, allow_research=False):
    """Invoke a 1..64-rank CUDA plan and return (flat residue words, post-close inspection).

    Each output is one complete [component][limb][coefficient] vector.
    Multiple outputs return a tuple of vectors. For plans with output_spans,
    output_words is an optional assertion (one count or a sequence in order).
    For single-device legacy plans provide the logical count when it differs
    from the input. Recompile older multi-device plans with sharded returns.
    cuda_uuids pins full UUIDs in PLAN_META logical_ranks order. Omit to
    discover exact-SM devices, without any transport or backend fallback.
    poly_degree is N; when omitted, use a compiled modulus initializer or
    the verified degree of the borrowed-buffer sites. A communication-only
    plan has neither; pass poly_degree explicitly (byte ranges do not encode N).
    A host pipeline's optional summary view is shared (not sharded); when
    supplied, the host result is returned between the words and inspection.
    """
    if cuda_uuids is not None:
        if not isinstance(cuda_uuids, (list, tuple)) or not 1 <= len(cuda_uuids) <= 64:
            raise ValueError('cuda_uuids must be an ordered list or tuple of 1..64 full CUDA UUIDs')
        cuda_uuids = tuple(map(_uuid_bytes, cuda_uuids))
        if len(set(cuda_uuids)) != len(cuda_uuids):
            raise ValueError('duplicate CUDA UUIDs in cuda_uuids')
    path_to_lib = os.environ.get('HEFRA_RUNTIME_LIB') if runtime_lib is None else runtime_lib
    if not path_to_lib:
        raise ValueError('provide runtime_lib or HEFRA_RUNTIME_LIB for the standalone CUDA runtime')
    lib_path = str(Path(path_to_lib).expanduser().resolve(strict=True))
    words, host_result, stats = _run_bundle(path, ciphertexts, summary, bundle_sha256, residue_format, allowlist,
                                            mounts, output_words, param_store_dir, cuda_uuids=cuda_uuids,
                                            runtime_lib=lib_path, ncomp_in=ncomp_in, ncomp_out=ncomp_out,
                                            poly_degree=poly_degree, allow_research=allow_research)
    return (words, stats) if summary is None else (words, host_result, stats)


def _inspect(lib, session):
    snapshot = HefraSessionInspection()
    _check(lib.hefra_session_inspect_full(session, ct.byref(snapshot)), 'hefra_session_inspect_full')
    execution, total = _U64(), _U64()
    _check(lib.hefra_session_inspect_timing(session, ct.byref(execution), ct.byref(total)), 'inspect_timing')
    snapshot.execution_ns, snapshot.end_to_end_ns = execution.value, total.value
    return snapshot


def _check_reservations(info, roots, ranks, transport, *, closed=False):
    reserved = ranks * sum(roots)
    if (info.device_kind != 2 or info.rank_count != ranks or info.transport != transport
            or info.arena_bytes != ranks * roots[0] or info.workspace_bytes != ranks * roots[1]
            or info.slot_bytes != ranks * sum(roots[3:]) or info.reserved_vram_bytes != reserved
            or info.current_vram_bytes != (0 if closed else reserved)
            or info.live_allocations != (0 if closed else ranks * sum(bool(n) for n in roots))
            or info.validation_bytes_read):
        raise RuntimeError('CUDA runtime topology or allocations do not match the plan reservations')


@dataclass(frozen=True)
class _ShardLayout:
    """Uniform [component,ceil(L/G),N], with each component padded separately."""
    words: int
    components: int
    degree: int
    ranks: int

    def __post_init__(self):
        if self.words <= 0 or self.words % (self.components * self.degree):
            raise ValueError('word count is not a positive whole number of component/limb polynomials')

    @property
    def limbs(self):
        return self.words // (self.components * self.degree)

    @property
    def local_limbs(self):
        return (self.limbs + self.ranks - 1) // self.ranks

    @property
    def shard_words(self):
        return self.components * self.local_limbs * self.degree

    def rows(self):
        for rank in range(self.ranks):
            owned = range(rank, self.limbs, self.ranks)
            for c in range(self.components):
                for j, k in enumerate(owned):
                    start = (c * self.limbs + k) * self.degree
                    local = (c * self.local_limbs + j) * self.degree
                    yield rank, slice(start, start + self.degree), slice(local, local + self.degree)

    def split(self, words):
        parts = [array(words.typecode, [0]) * self.shard_words for _ in range(self.ranks)]
        for rank, whole, shard in self.rows():
            parts[rank][shard] = words[whole]
        return parts


def _run_bundle(path, ciphertexts, summary, bundle_sha256, residue_format, allowlist,
                mounts, output_words, param_store_dir, *, cuda_uuids, runtime_lib, ncomp_in=2, ncomp_out=2,
                poly_degree=None, allow_research=False):
    opts = _options(bundle_sha256, allowlist)
    opts.enabled_features = wire.features(residue_format, research=allow_research)
    opts.force_plan_id = wire.PLAN  # same single-plan ID used to prepare mounts
    dtype, code = _RESIDUES[residue_format]
    if any(type(c) is not int or c < 1 for c in (ncomp_in, ncomp_out)):
        raise ValueError('component counts must be positive integers')
    if poly_degree is not None and (type(poly_degree) is not int or poly_degree < 2 or poly_degree & (poly_degree-1)):
        raise ValueError('poly_degree must be a power of two >= 2')
    expected = None
    if output_words is not None:
        expected = tuple(output_words) if isinstance(output_words, (tuple, list)) else (output_words,)
        if not expected or any(type(n) is not int or n < 0 for n in expected):
            raise ValueError('output_words must be a nonnegative integer or an ordered sequence of counts')
    lib = _library(runtime_lib) if runtime_lib is not None else _library()
    bundle = Path(path).read_bytes()
    backend = 'cuda' if runtime_lib is not None else 'cpu'
    ordinal, roots, ranks, transport, nargs, degree, output_bytes = _attach_mounts(
        opts, lib, bundle, bundle_sha256, residue_format, mounts, param_store_dir, backend=backend, cuda_uuids=cuda_uuids)
    width = array(code).itemsize
    counts = tuple(n // width for n in output_bytes)
    if counts:
        if expected is not None and expected != counts:
            raise ValueError('output_words differs from the ordered ciphertext results in the plan')
    elif ranks > 1:
        raise ValueError('recompile this multi-device plan: sharded ciphertext returns are not supported')
    elif expected is not None and len(expected) != 1:
        raise ValueError('expected a single output_words count for a legacy plan')
    base_args = ranks * len(ciphertexts) + (summary is not None)
    template = int(expected is not None) if nargs is None else nargs - base_args
    nrets = len(counts) or 1
    if (template not in (0, 1) or (counts and template) or base_args + template > 64 or
            nrets + (summary is not None) > 64):
        raise ValueError('inputs do not match the bounded HOST_VIEW export signature')
    if template and output_words is None:
        raise ValueError('output_words is required for the result shape template')
    if not ciphertexts and not counts and output_words is None:
        raise ValueError('a result-shape template or ciphertext is required')
    max_words = (64 << 20) // array(code).itemsize  # bound each actual HOST_VIEW, not the logical tensor
    if ranks > 1:
        if degree is not None and poly_degree not in (None, degree):
            raise ValueError('poly_degree differs from the compiled ring degree')
        degree = degree if poly_degree is None else poly_degree
        if degree is None:
            raise ValueError('provide poly_degree to shard the ciphertext into whole limbs')
    vectors = []
    count = expected[0] if expected else None
    for values in ciphertexts:
        words = array(code, iter(values))
        if count is None:
            count = len(words)
        layout = _ShardLayout(len(words), ncomp_in, degree, ranks) if ranks > 1 else None
        if (layout.shard_words if layout else len(words)) > max_words:
            raise ValueError('input exceeds the per-rank HOST_VIEW size limit')
        vectors.extend((dtype, shard) for shard in (layout.split(words) if layout else (words,)))
    if not counts:
        counts = (count,)  # legacy single-device result
    if max(counts) > max_words:
        raise ValueError('output_words exceeds the HOST_VIEW size limit')
    if template:
        vectors.append((dtype, array(code, [0]) * counts[0]))
    if summary is not None:
        vectors.append((_F64, array('d', iter(summary))))
    inputs = (_Handle * len(vectors))()
    outputs = (_Handle * (nrets + (summary is not None)))()  # +1 ref result slots must start NULL
    open_session = _mapped_cpu_session if hasattr(opts, '_cpu_sources') else _session
    with open_session(lib, bundle, opts) as session:
        if backend == 'cuda':
            _check_reservations(_inspect(lib, session), roots, ranks, transport)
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
            results = tuple(_read_result(lib, outputs[i], dtype, code, size) for i, size in enumerate(counts))
            result = results[0] if nrets == 1 else results
            stats_vector = None
            if summary is not None:
                host_view = _View()
                if (not lib.hefra_vm_inspect_host_view(outputs[nrets], ct.byref(host_view)) or host_view.rank != 1
                        or not 0 < host_view.shape[0] <= (64 << 20)//8):
                    raise RuntimeError('invalid host pipeline result')
                stats_vector = _read_result(lib, outputs[nrets], _F64, 'd', host_view.shape[0])
        finally:
            for slots in (outputs, inputs):
                for ref in slots:
                    if ref:
                        lib.hefra_vm_ref_release(ref)
        if backend == 'cuda':
            _check_reservations(_inspect(lib, session), roots, ranks, transport)
        _check(lib.hefra_session_close(session), 'hefra_session_close')
        snapshot = _inspect(lib, session)
        if backend == 'cuda':
            _check_reservations(snapshot, roots, ranks, transport, closed=True)
        if snapshot.live_allocations or snapshot.current_vram_bytes:
            raise RuntimeError('session_close left live device allocations')
        if snapshot.validation_bytes_read:
            raise RuntimeError('parameter validation accessed payload bytes')
    return result, stats_vector, snapshot
