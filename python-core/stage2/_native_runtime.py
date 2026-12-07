"""Invoke a standalone M0 CPU bundle. Only callers (never bundles) supply paths."""

from array import array
import ctypes as ct
from functools import cache
from hashlib import sha256
import json
import os
from pathlib import Path

from ..cache import ContentStore
from .._single_track_runtime import (
    HefraSessionStats, _Args, _Bytes, _F64, _Handle, _I64, _P, _RESIDUES,
    _Section, _Status, _U32, _U64, _View, _byte_ptr, _check, _check_view,
    _options, _read_result, _runtime, _session, serialize_sections,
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
def _library():
    lib = _runtime()
    if (ct.sizeof(_Mount), ct.sizeof(_Deployment), ct.sizeof(HefraSessionInspection)) != (16, 72, 192):
        raise RuntimeError('unsupported native runtime structure layout')
    for fn, ret, args in (
        (lib.hefra_bundle_verify, _Status, [_Bytes, ct.c_size_t, _U64, _P(_Handle)]),
        (lib.hefra_bundle_find, _Status, [_Handle, _U32, _P(_Section)]),
        (lib.hefra_bundle_destroy, None, [_Handle]),
        (lib.hefra_session_inspect_full, _Status, [_Handle, _P(HefraSessionInspection)]),
    ):
        fn.argtypes, fn.restype = args, ret
    return lib


def _entries(lib, bundle, residue_format):
    """Let bundle.h verify the directory, schema and references before decoding JSON."""
    handle = _Handle()

    def record(ident, kind):
        view = _Section()
        _check(lib.hefra_bundle_find(handle, ident, ct.byref(view)), 'hefra_bundle_find')
        if view.kind != kind:
            raise ValueError('incorrect section kind')
        return json.loads(ct.string_at(view.data, view.length))

    try:
        _check(lib.hefra_bundle_verify(_byte_ptr(bundle), len(bundle), wire.features(residue_format),
                                      ct.byref(handle)), 'hefra_bundle_verify')
        plan = record(wire.PLAN, wire.PLAN)
        if plan['residue_format'] != residue_format:
            raise ValueError('plan residue format differs from caller policy')
        index = plan.get('param_index_id')
        return (index, record(index, wire.PARAM_INDEX)['entries']) if index else (None, [])
    finally:
        if handle:
            lib.hefra_bundle_destroy(handle)


def _catalog(directory, bundle, entries, index, residue_format):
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
        data = serialize_sections([(wire.PARAM_INDEX, index, encoded)])
    return data, {(e['scope'], e['content_id']): i for i, e in enumerate(catalog)}


def _attach_mounts(options, lib, bundle, digest, residue_format, mounts, directory):
    # The caller's approval binds the *whole* descriptor catalog. Never
    # discover paths or keys from unauthenticated bytes, even in directory
    # mode. (session_open independently checks the same digest before dlopen.)
    if sha256(bundle).digest() != digest:
        raise RuntimeError('bundle SHA-256 does not match trusted bundle_sha256')
    index, entries = _entries(lib, bundle, residue_format)
    explicit = dict(mounts) if mounts is not None else {}
    if not entries:
        if explicit:
            raise ValueError('unused parameter mounts (plan has no parameters)')
        return  # deployments=NULL, including for a valid empty PARAM_INDEX
    manifest, ordinals = _catalog(directory, bundle, entries, index, residue_format)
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
    # No executable contracts, target overrides, or domains.
    deployment = _Deployment(plan_id=wire.PLAN, manifest_bytes=_byte_ptr(manifest), manifest_size=len(manifest),
                             manifest_id=index, mount_count=len(records), mounts=records)
    options.deployment_count = 1
    options.deployments = ct.cast(ct.pointer(deployment), ct.c_void_p)  # ctypes keeps all backing storage alive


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

    lib = _library()
    bundle = Path(path).read_bytes()
    if mounts or param_store_dir is not None:
        _attach_mounts(opts, lib, bundle, bundle_sha256, residue_format, mounts, param_store_dir)
    inputs = (_Handle * len(vectors))()
    outputs = (_Handle * (1 + (summary is not None)))()  # +1 ref result slots must start NULL
    snapshot = HefraSessionInspection()
    with _session(lib, bundle, opts) as session:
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
            _check(lib.hefra_session_invoke(session, 0, ct.byref(args)), 'hefra_session_invoke')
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
        _check(lib.hefra_session_close(session), 'hefra_session_close')
        _check(lib.hefra_session_inspect_full(session, ct.byref(snapshot)), 'hefra_session_inspect_full')
    return result, stats_vector, snapshot
