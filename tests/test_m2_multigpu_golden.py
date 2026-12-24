"""S3d golden handoff: publish on a compiler host, verify on a bare CUDA host.

    python tests/test_m2_multigpu_golden.py --export-multigpu DIR --suite all --target-sm 70 --wrong-sm 80
    python3 -IS DIR/test_m2_multigpu_golden.py --verify-exported DIR --runtime-lib LIB --report-json results.json

Opt-in sharded keyswitch, complete ordered outputs and compute/broadcast profiling packs:
    python tests/test_m2_multigpu_golden.py --export-multigpu DIR --target-sm 80 --skip-wrong-sm --m2-ranks 2 3 4 8 --m2-outputs --m2-compute --no-fuse
    python3 -IS DIR/test_m2_multigpu_golden.py --verify-exported DIR --runtime-lib LIB --case m2_compute_u64_8x_p2p

DIR (including the CKKS client for benchmark packs) and LIB must be trusted
publisher inputs. No compiler, site-packages, or other source files are used
by the verifier. Each session is opened once with one warmup and --repeat
checked steady invocations (default 1). JSON separates Session open and the
first invocation from steady samples and medians for execution (including
output gathers) and end-to-end time (including downloads).
With --phase-timing at verification time, a second Session using a BUILD_TESTING
runtime drains after the upload prefix to measure resident-input computation.
"""
import argparse
from array import array
from collections import Counter
from contextlib import contextmanager
import ctypes as ct
from dataclasses import dataclass
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
from statistics import median
import struct
import sys
import tempfile
from time import perf_counter_ns

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parent.parent
U32, U64 = 'canonical_u32_le', 'canonical_u64_le'
_WORD = {U32: ('I', 7), U64: ('Q', 2)}  # array typecode, HefraHostDType
_M2_RANKS = (2, 3, 4, 8)
_M2_TRANSPORTS = ('p2p', 'host_staged')
_M2_ADD_STEPS = 8

# Caller approvals, not parsed imports and not supplied by the manifest.
CUDA_ASYNC_BUILTINS = ('hal.upload_rank', 'hal.download_like_rank', 'hal.download_results', 'hal.fill_rank', 'hal.copy_rank',
                       'hal.fence_join', 'hal.fence_await', 'param.load_slot_async', 'param.load_slot_async_on',
                       'hal.dispatch_async', 'hal.dispatch_range_async')
_COMMUNICATION = ('hal.collective_async', 'hal.transfer_async')
MULTIGPU_BUILTINS = (*CUDA_ASYNC_BUILTINS, *_COMMUNICATION)
CUDA_SYNC_BUILTINS = ('hal.upload', 'hal.download_like', 'hal.download_results', 'hal.copy', 'hal.fill',
                      'param.load_slot', 'hal.dispatch', 'hal.dispatch_c1', 'hal.dispatch_c2',
                      'hal.dispatch_c3', 'hal.dispatch_c4', 'hal.dispatch_range')

U, L, I64, H, P = ct.c_uint32, ct.c_uint64, ct.c_int64, ct.c_void_p, ct.POINTER
B, _Uuid = P(ct.c_uint8), ct.c_uint8 * 16


class _Status(ct.Structure):
    _fields_ = [('code', ct.c_int), ('message', ct.c_char * 256)]


class _Mount(ct.Structure):
    _fields_ = [('path', ct.c_char_p), ('manifest_entry', U), ('binding_format', U)]


class _Deployment(ct.Structure):
    _fields_ = [('plan_id', U), ('exec_count', U), ('executables', H), ('cpu_target_hash', L),
                ('cuda_uuid', _Uuid), ('manifest_bytes', B), ('manifest_size', ct.c_size_t),
                ('manifest_id', U), ('mount_count', U), ('mounts', P(_Mount))]


class _SessionRank(ct.Structure):
    _fields_ = [('logical_rank', U), ('uuid', _Uuid)]


class _DomainDeployment(ct.Structure):
    _fields_ = [('plan_id', U), ('rank_count', U), ('ranks', P(_SessionRank)),
                ('collective_count', U), ('reserved', U), ('collectives', H)]


class _Options(ct.Structure):
    _fields_ = [('abi_version', U), ('struct_size', U), ('enabled_features', L), ('force_plan_id', U),
                ('allow_count', U), ('allowlist', P(ct.c_char_p)), ('bundle_sha256', B),
                ('deployment_count', U), ('reserved', U), ('deployments', P(_Deployment)),
                ('domain_count', U), ('reserved2', U), ('domains', P(_DomainDeployment))]


class _View(ct.Structure):
    _fields_ = [('struct_size', U), ('dtype', U), ('data', H), ('byte_length', L), ('rank', U),
                ('writable', ct.c_uint8), ('reserved', ct.c_uint8 * 3), ('shape', I64 * 8)]


class _Args(ct.Structure):
    _fields_ = [('i64_args', P(I64)), ('num_i64_args', U), ('ref_args', P(H)), ('num_ref_args', U),
                ('i64_rets', P(I64)), ('num_i64_rets', U), ('ref_rets', P(H)), ('num_ref_rets', U)]


class _Inspection(ct.Structure):
    _fields_ = ([(k, U) for k in ('plan_id', 'candidates_tried', 'device_kind', 'quarantined')]
                + [(k, L) for k in ('invocations_completed', 'arena_bytes', 'workspace_bytes', 'slot_bytes',
                                    'staging_bytes', 'file_bytes_read', 'live_allocations', 'free_events',
                                    'dispatch_submissions', 'parameter_loads', 'invocation_wall_ns', 'h2d_bytes',
                                    'd2h_bytes', 'validation_bytes_read', 'reserved_vram_bytes', 'current_vram_bytes',
                                    'collective_cpu_copy_bytes', 'collective_local_d2d_bytes', 'collective_p2p_bytes',
                                    'collective_d2h_bytes', 'collective_h2d_bytes')]
                + [('rank_count', U), ('transport', U)])


def _abi_check():
    assert sys.byteorder == 'little' and ct.sizeof(H) == 8
    assert array('I').itemsize == 4 and array('Q').itemsize == 8
    for typ, size, field, offset in (
        (_Status, 260, 'message', 4), (_Mount, 16, 'manifest_entry', 8), (_Deployment, 72, 'mounts', 64),
        (_SessionRank, 20, 'uuid', 4), (_DomainDeployment, 32, 'collectives', 24),
        (_Options, 72, 'domain_count', 56), (_Options, 72, 'domains', 64), (_View, 96, 'shape', 32),
        (_Args, 64, 'num_ref_rets', 56), (_Inspection, 192, 'invocation_wall_ns', 96),
        (_Inspection, 192, 'rank_count', 184),
    ):
        assert (ct.sizeof(typ), getattr(typ, field).offset) == (size, offset), typ.__name__


def _library(path):
    _abi_check()
    lib = ct.CDLL(str(Path(path).resolve(strict=True)))
    for name, result, args in (
        ('runtime_abi_version', U, []), ('session_open', _Status, [B, ct.c_size_t, P(_Options), P(H)]),
        ('session_invoke', _Status, [H, U, P(_Args)]), ('session_close', _Status, [H]),
        ('session_inspect_full', _Status, [H, P(_Inspection)]), ('session_inspect_timing', _Status, [H, P(L), P(L)]),
        ('session_destroy', None, [H]),
        ('vm_alloc_host_view', H, [U, U, P(I64), P(_View)]), ('vm_inspect_host_view', ct.c_int32, [H, P(_View)]),
        ('vm_ref_release', None, [H]),
    ):
        fn = getattr(lib, 'hefra_' + name)
        fn.restype, fn.argtypes = result, args
    assert lib.hefra_runtime_abi_version() == 1, 'expected runtime ABI v1'
    return lib


def _gpus(target_sm, count) -> list[bytes]:
    """Exact-SM UUIDs, in driver-visible order. Never substitute CUDA ordinals."""
    assert type(count) is int and 1 <= count <= 64
    driver = ct.CDLL('libcuda.so.1')
    pi = P(ct.c_int)

    def check(status, func, args):
        if status:
            raise RuntimeError(f'{func.__name__}: CUDA error {status}')
        return status

    for name, args in [('cuInit', [ct.c_uint]), ('cuDeviceGetCount', [pi]), ('cuDeviceGet', [pi, ct.c_int]),
                       ('cuDeviceGetAttribute', [pi, ct.c_int, ct.c_int]), ('cuDeviceGetUuid_v2', [P(_Uuid), ct.c_int])]:
        fn = getattr(driver, name)
        fn.argtypes, fn.restype, fn.errcheck = args, ct.c_int, check
    driver.cuInit(0)
    visible, device, major, minor = (ct.c_int() for _ in range(4))
    driver.cuDeviceGetCount(ct.byref(visible))
    result = []
    for i in range(visible.value):
        driver.cuDeviceGet(ct.byref(device), i)
        driver.cuDeviceGetAttribute(ct.byref(major), 75, device)
        driver.cuDeviceGetAttribute(ct.byref(minor), 76, device)
        if 10 * major.value + minor.value == target_sm:
            uuid = _Uuid()
            driver.cuDeviceGetUuid_v2(ct.byref(uuid), device)
            raw = bytes(uuid)
            assert any(raw) and raw not in result, 'invalid or duplicate CUDA UUID'
            result.append(raw)
            if len(result) == count:
                return result
    raise RuntimeError(f'need {count} visible CUDA device(s) matching exact sm_{target_sm}; found {len(result)}')


def _check(st, operation):
    if st.code:
        raise RuntimeError(f'{operation}: [{st.code}] {st.message.decode(errors="replace")}')


def _ptr(data):
    return ct.cast(ct.c_char_p(data), B)  # ctypes keeps the bytes alive


def _pack_path(root, relative):
    path = Path(relative)
    assert not path.is_absolute() and '..' not in path.parts and path.parts, relative
    return root / path


def _options(root, row, uuids, digest, allow, mount_paths):
    dep = _Deployment(plan_id=2)
    if row['mounts']:
        data = _pack_path(root, row['catalog']).read_bytes()
        mounts = (_Mount * len(row['mounts']))()
        for slot, (rel, ordinal, fmt) in zip(mounts, row['mounts']):
            path = mount_paths[rel] if rel in mount_paths else _pack_path(root, rel)
            encoded = os.fsencode(path)
            assert encoded and b'\0' not in encoded, 'invalid mount path'
            slot.path, slot.manifest_entry, slot.binding_format = encoded, ordinal, fmt
        dep.manifest_id, dep.manifest_bytes, dep.manifest_size = 9, _ptr(data), len(data)
        dep.mount_count, dep.mounts = len(mounts), mounts
    assert len(uuids) == row['ranks'] and all(len(raw) == 16 and any(raw) for raw in uuids)
    assert len(digest) == 32 and row['residue_format'] in _WORD
    opts = _Options(abi_version=1, struct_size=ct.sizeof(_Options), force_plan_id=2,
                    enabled_features=int(row['residue_format'] == U32), bundle_sha256=_ptr(digest),
                    allow_count=len(allow), allowlist=(ct.c_char_p * len(allow))(*(s.encode('ascii') for s in allow)))
    if len(uuids) == 1:
        # The single-rank async emitter has no explicit plan domain.
        assert row['transport'] == 0
        dep.cuda_uuid[:] = uuids[0]
    else:
        assert row['transport'] in (1, 2)
        ranks = (_SessionRank * len(uuids))()
        logical = row['logical_ranks']
        assert len(logical) == len(set(logical)) == len(uuids)
        for rec, rank, raw in zip(ranks, logical, uuids, strict=True):
            rec.logical_rank, rec.uuid[:] = rank, raw
        domain = _DomainDeployment(plan_id=2, rank_count=len(ranks), ranks=ranks,
                                   collective_count=0, collectives=None)
        # HCG1 comes from the pinned bundle. No caller-provided collectives.
        opts.domain_count, opts.domains = 1, ct.pointer(domain)
    opts.deployment_count, opts.deployments = 1, ct.pointer(dep)
    return opts


@contextmanager
def _opened(lib, root, row, uuids, mount_paths, fault=None, *, allow_research=False):
    """A negative gate changes just ONE input to the actual C open call."""
    data = _pack_path(root, row['bundle']).read_bytes()
    digest = bytes.fromhex(row['bundle_sha256'])
    assert sha256(data).digest() == digest, f"corrupted handoff: {row['bundle']}"
    allow = MULTIGPU_BUILTINS if len(uuids) > 1 else CUDA_ASYNC_BUILTINS
    if row.get('suite') == 'b473' and not row.get('async_queues', True):
        assert len(uuids) == 1
        allow = CUDA_SYNC_BUILTINS
    uuids = list(uuids)
    if fault == 'tamper':
        data = data[:-1] + bytes([data[-1] ^ 1])
    elif fault == 'digest':
        digest = bytes([digest[0] ^ 1]) + digest[1:]
    elif fault == 'dup_uuid':
        uuids[1] = uuids[0]
    elif fault == 'bad_uuid':
        uuids[0] = bytes(b ^ 255 for b in uuids[0])
    elif fault in ('allowlist', 'transfer_allowlist'):
        denied = 'hal.transfer_async' if fault == 'transfer_allowlist' else 'hal.collective_async'
        allow = tuple(name for name in allow if name != denied)  # deny just one communication primitive
    opts, session = _options(root, row, uuids, digest, allow, mount_paths), H()
    if allow_research is True:
        opts.enabled_features |= 1 << 2  # HEFRA_FEATURE_OPAQUE_CALL_RESEARCH, caller opt-in only
    try:
        start = perf_counter_ns()
        st = lib.hefra_session_open(_ptr(data), len(data), ct.byref(opts), ct.byref(session))
        open_ms = (perf_counter_ns() - start) / 1e6
        if fault:
            reason = {'tamper': b'hash mismatch', 'digest': b'SHA-256', 'dup_uuid': b'duplicate rank UUID',
                      'bad_uuid': b'UUID is not visible', 'allowlist': b'unauthorized',
                      'transfer_allowlist': b'unauthorized', 'wrong_sm': b'SM mismatch'}[fault]
            assert st.code and not session and reason in st.message, (fault, st.code, st.message)
            print(f'PASS {fault}: open rejected ({st.message.decode()})', flush=True)
        else:
            _check(st, 'open ' + row['bundle'])
            assert session
        yield session, data, open_ms
    finally:
        if session:
            lib.hefra_session_destroy(session)


@dataclass(frozen=True)
class _ShardLayout:
    """Logical [2,L,N] -> G equally sized [2,ceil(L/G),N] host views."""
    limbs: int
    degree: int
    ranks: int

    def __post_init__(self):
        assert self.limbs > 0 and self.degree >= 2 and not self.degree & (self.degree - 1)
        assert 1 <= self.ranks <= 64

    @property
    def words(self):
        return 2 * self.limbs * self.degree

    @property
    def shard_words(self):
        return 2 * ((self.limbs + self.ranks - 1) // self.ranks) * self.degree

    def _rows(self):
        n = self.degree
        for c in range(2):
            for k in range(self.limbs):
                whole = (c * self.limbs + k) * n
                local = c * (self.shard_words // 2) + (k // self.ranks) * n
                yield k % self.ranks, slice(whole, whole + n), slice(local, local + n)

    def split(self, words):
        assert len(words) == self.words
        if self.ranks == 1:
            return [words]
        parts = [array(words.typecode, [0]) * self.shard_words for _ in range(self.ranks)]
        for rank, whole, local in self._rows():
            parts[rank][local] = words[whole]
        return parts

    def join(self, parts):
        assert len(parts) == self.ranks and all(len(p) == self.shard_words for p in parts)
        if self.ranks == 1:
            return parts[0]
        flat = array(parts[0].typecode, [0]) * self.words
        for rank, whole, local in self._rows():
            flat[whole] = parts[rank][local]
        return flat


def _inspect(lib, session, row, n, *, closed=False):
    s = _Inspection()
    _check(lib.hefra_session_inspect_full(session, ct.byref(s)), 'inspect_full')
    r, roots = row['ranks'], row['root_bytes']
    assert len(roots) >= 3 and all(type(x) is int and x >= 0 for x in roots)
    assert s.plan_id == 2 and s.device_kind == 2 and not s.quarantined
    assert (s.rank_count, s.transport, s.invocations_completed) == (r, row['transport'], n)
    assert s.validation_bytes_read == 0 and s.collective_cpu_copy_bytes == 0
    assert (s.arena_bytes, s.workspace_bytes, s.slot_bytes) == (r*roots[0], r*roots[1], r*sum(roots[3:]))
    assert s.reserved_vram_bytes == r * sum(roots) > 0
    assert s.current_vram_bytes == (0 if closed else s.reserved_vram_bytes)
    assert s.live_allocations == (0 if closed else r * sum(x > 0 for x in roots))
    execution, end_to_end = L(), L()
    _check(lib.hefra_session_inspect_timing(session, ct.byref(execution), ct.byref(end_to_end)), 'inspect_timing')
    assert end_to_end.value == s.invocation_wall_ns
    if not n:
        assert execution.value == end_to_end.value == 0
    return s, execution.value


def _check_view(v, tag, count, width):
    assert v.struct_size == ct.sizeof(_View) and v.data and v.rank == 1 and v.dtype == tag
    assert v.byte_length == count * width and v.shape[0] == count


_TRAFFIC = ('h2d_bytes', 'd2h_bytes', 'collective_p2p_bytes', 'collective_d2h_bytes', 'collective_h2d_bytes')


def _output_layouts(row):
    """Check physical spans against logical ports, never infer a result shape from padding."""
    sizes = row['output_limbs']
    if type(sizes) is int:  # existing single-ciphertext fixtures and benchmark segments
        sizes = [sizes]
    ranks = row['ranks']
    assert 1 <= len(sizes) <= 64 and all(type(n) is int and n > 0 for n in sizes)
    layouts = [_ShardLayout(n, row['N'], ranks) for n in sizes]
    width = array(_WORD[row['residue_format']][0]).itemsize
    assert sum(layout.words for layout in layouts) * width <= 64 << 20
    if ranks == len(layouts) == 1:
        assert not row.get('output_spans')
        return layouts
    spans = row['output_spans']
    assert len(spans) == len(layouts)
    for i, (span, layout) in enumerate(zip(spans, layouts)):
        rank, offset = span['rank'], int(span['offset'])
        assert type(rank) is int and rank == i % ranks
        assert span['offset'] == str(offset) and offset % width == 0
        assert span['byte_length'] == str(layout.words * width)
        assert 0 <= offset <= row['root_bytes'][0] - layout.words * width
    return layouts


def _run_session(lib, root, row, uuids, inputs, *, repeat, expected=None, mount_paths=None, phase_timing=False,
                 trace_path=None, allow_research=False, adaptive=False):
    if adaptive and (repeat != 3 or phase_timing or trace_path):
        raise ValueError('adaptive screening requires two or three untraced steady invocations')
    result, stats = _measure(lib, root, row, uuids, inputs, repeat, expected, mount_paths, trace_path=trace_path,
                             allow_research=allow_research, adaptive=adaptive)
    if phase_timing:
        # Re-open the SAME artifact. Do not change the normal invocation's
        # overlap or create partial exports that bypass complete-result checks.
        uploads = _phase_prefix(root, row)
        reference = list(result) if isinstance(result, tuple) else [result]
        _, probe = _measure(lib, root, row, uuids, inputs, repeat, reference, mount_paths, uploads,
                            allow_research=allow_research)
        for key in (*_TRAFFIC, 'steady_bytes', 'dispatch_submissions', 'parameter_loads', 'file_bytes_read'):
            assert stats[key] == probe[key], (row['bundle'], key, stats[key], probe[key])
        for phase in ('upload', 'compute', 'download'):
            stats[phase + '_samples_ms'] = samples = probe[phase + '_samples_ms']
            stats[phase + '_ms'] = median(samples)
    return result, stats


def _measure(lib, root, row, uuids, inputs, repeat, expected, mount_paths, uploads=0, *, trace_path=None,
             allow_research=False, adaptive=False):
    """Arguments are ciphertext-major; VM uploads are rank-major. Read one view per result."""
    if uploads:
        probe = getattr(lib, 'hefra_test_invoke_phased', None)
        if probe is None:
            raise ValueError('--phase-timing requires a BUILD_TESTING runtime')
        probe.restype, probe.argtypes = _Status, [H, U, P(_Args), U, P(L)]
        upload_ns, upload, compute, download = L(), [], [], []
    code, tag = _WORD[row['residue_format']]
    width = array(code).itemsize
    layouts = _output_layouts(row)
    assert len(inputs) == len(row['input_limbs']) and inputs
    vectors = []
    for v, limbs in zip(inputs, row['input_limbs']):
        assert v.typecode == code
        vectors.extend(_ShardLayout(limbs, row['N'], row['ranks']).split(v))
    if not row.get('output_spans') and all(len(v) != layouts[0].words for v in vectors):
        vectors.append(array(code, [0]) * layouts[0].words)  # legacy one-device, one-result template
    assert len(vectors) <= 64 and max(len(v) * width for v in vectors) <= 64 << 20
    refs, out = (H * len(vectors))(), (H * len(layouts))()
    args = _Args(ref_args=refs, num_ref_args=len(refs), ref_rets=out, num_ref_rets=len(out))
    with _opened(lib, root, row, uuids, mount_paths or {}, allow_research=allow_research) as (session, image, open_ms):
        _, records = _wire_schedule(image, row)
        planned = _communication_bytes(records, row)
        previous, prev_exec = _inspect(lib, session, row, 0)
        init_bytes, init_loads = previous.file_bytes_read, previous.parameter_loads
        assert previous.h2d_bytes == init_bytes  # no ciphertext or collective transfers at open
        try:
            for i, v in enumerate(vectors):
                view = _View()
                refs[i] = lib.hefra_vm_alloc_host_view(tag, 1, ct.byref(I64(len(v))), ct.byref(view))
                assert refs[i] and view.writable
                _check_view(view, tag, len(v), width)
                ct.memmove(view.data, v.buffer_info()[0], view.byte_length)
            reference, samples, wall_samples, wall_times_ns = expected, [], [], []
            for n in range(1, repeat+2):
                if uploads:
                    status = probe(session, row['export_ordinal'], ct.byref(args), uploads, ct.byref(upload_ns))
                elif n == 2 and trace_path is not None:
                    os.environ['HEFRA_TRACE_FILE'] = str(trace_path)
                    try:
                        status = lib.hefra_session_invoke(session, row['export_ordinal'], ct.byref(args))
                    finally:
                        os.environ.pop('HEFRA_TRACE_FILE', None)
                else:
                    status = lib.hefra_session_invoke(session, row['export_ordinal'], ct.byref(args))
                _check(status, 'invoke ' + row['bundle'])
                actual = []
                for i, handle in enumerate(out):
                    view = _View()
                    assert handle and lib.hefra_vm_inspect_host_view(handle, ct.byref(view))
                    _check_view(view, tag, layouts[i].words, width)
                    actual.append(array(code, ct.string_at(view.data, view.byte_length)))
                    lib.hefra_vm_ref_release(handle)
                    out[i] = None
                if reference is None:
                    reference = actual  # CKKS: identical ciphertext on the repeat; decrypt/check below
                else:
                    for i, (got, want) in enumerate(zip(actual, reference, strict=True)):
                        if got != want:
                            first = next((j for j, (a, b) in enumerate(zip(got, want)) if a != b),
                                         min(len(got), len(want)))
                            raise AssertionError((row['bundle'], n, i, 'logical ciphertext mismatch', first,
                                                  sha256(got).hexdigest(), sha256(want).hexdigest()))
                after, execution = _inspect(lib, session, row, n)
                exec_ns = execution - prev_exec
                wall_ns = after.invocation_wall_ns - previous.invocation_wall_ns
                assert 0 < exec_ns < wall_ns, (row['bundle'], 'final download not excluded', exec_ns, wall_ns)
                traffic = {k: getattr(after, k) - getattr(previous, k) for k in _TRAFFIC}
                assert min(traffic['h2d_bytes'], traffic['d2h_bytes']) > 0
                param_bytes = after.file_bytes_read - previous.file_bytes_read
                input_bytes = sum(len(v) * width for v in vectors[:len(inputs)*row['ranks']])
                assert traffic['h2d_bytes'] == input_bytes + traffic['collective_h2d_bytes'] + param_bytes
                if 'planned_loads' in row:
                    assert [init_bytes, param_bytes] == row['planned_loads'], 'incorrect physical parameter traffic'
                if row.get('parameter_residency') == 'resident':
                    assert init_loads > 0 and not param_bytes and after.parameter_loads == init_loads
                elif row.get('parameter_residency') in ('auto', 'partial'):
                    assert init_loads > 0 and param_bytes > 0 and after.parameter_loads > previous.parameter_loads
                # Staged communication is charged to both collective and total traffic.
                assert traffic['d2h_bytes'] - traffic['collective_d2h_bytes'] == sum(v.words for v in layouts) * width
                if n == 1:
                    first_exec, first_wall = exec_ns / 1e6, wall_ns / 1e6
                else:
                    samples.append(exec_ns / 1e6)
                    wall_samples.append(wall_ns / 1e6)
                    wall_times_ns.append(wall_ns)
                    if uploads:
                        # Three boundaries of ONE diagnostic call: HAL drained
                        # after uploads, compute awaited, terminal result D2H.
                        assert 0 < upload_ns.value < exec_ns
                        upload.append(upload_ns.value / 1e6)
                        compute.append((exec_ns - upload_ns.value) / 1e6)
                        download.append((wall_ns - exec_ns) / 1e6)
                assert after.dispatch_submissions > previous.dispatch_submissions
                if row.get('suite') == 'async_overlap':
                    assert after.parameter_loads - previous.parameter_loads >= row['slab_count'] > 1
                for key, expected_bytes in planned.items():
                    assert traffic[key] == expected_bytes, (row['bundle'], key, traffic[key], expected_bytes)
                previous, prev_exec = after, execution
                if adaptive and len(wall_times_ns) == 2 and _stable_pair(*wall_times_ns):
                    break
        finally:
            for handle in (*out, *refs):
                if handle:
                    lib.hefra_vm_ref_release(handle)
        _check(lib.hefra_session_close(session), 'close')
        closed, execution = _inspect(lib, session, row, len(samples)+1, closed=True)
        assert (execution, closed.invocation_wall_ns) == (prev_exec, previous.invocation_wall_ns)
    stats = {k: getattr(closed, k) for k, _ in closed._fields_}
    stats.update(execution_ns=execution, end_to_end_ns=closed.invocation_wall_ns,
                 initialization_ms=open_ms, first_exec_ms=first_exec, first_end_to_end_ms=first_wall,
                 initialization_parameter_bytes=init_bytes, initialization_parameter_loads=init_loads,
                 steady_parameter_bytes=param_bytes, steady_exec_ms=median(samples), steady_samples_ms=samples, steady_bytes=traffic,
                 steady_end_to_end_ms=median(wall_samples), steady_end_to_end_samples_ms=wall_samples)
    # Per-invocation HCG records, not DMA transaction or CUDA kernel counts.
    stats.update(invoke_ms=median(wall_samples), invoke_samples_ms=wall_samples,
                 communication=_communication_breakdown(records, row))
    if adaptive:
        stats['steady_end_to_end_samples_ns'] = wall_times_ns
    if uploads:
        stats.update(upload_samples_ms=upload, compute_samples_ms=compute, download_samples_ms=download)
    return (actual[0] if len(actual) == 1 else tuple(actual)), stats


def _stable_pair(first_ns, second_ns):
    return 10 * abs(first_ns - second_ns) <= min(first_ns, second_ns)


def _ckks_module(root):
    """Load only the pack's standalone stdlib client. Name it for pool workers."""
    spec = importlib.util.spec_from_file_location('_ckks_client', root / '_ckks_client.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _benchmark_mounts(root, seg, client, cache):
    records = seg['evk_records']
    expected, sizes = {}, {}
    for rec in records:
        name, key, size = rec['key_name'], rec['expected_sha256'], rec['byte_length']
        assert len(key) == 64 and bytes.fromhex(key).hex() == key and type(size) is int and size > 0
        # Stage 1 may reference the same key at many levels; don't silently
        # overwrite a conflicting digest/extent when collapsing the records.
        assert expected.get(name, key) == key and sizes.get(key, size) == size
        expected[name], sizes[key] = key, size
    paths = {}
    for rel, _, _ in seg['mounts']:
        p = Path(rel)
        if p.parent.name == 'evk' or p.stem in sizes:
            assert p.suffix == '.bin' and p.stem in sizes
            paths[rel] = p.stem
    assert set(paths.values()) == sizes.keys(), 'EVK records and mounts disagree'
    if seg['evk_mode'] == 'regenerate':
        # provision_evks checks the content hash on both a cache hit and a miss.
        # Spawn/forkserver workers (unlike Linux 3.10 fork) import a fresh
        # copy by name. Expose just the trusted pack, only while in the pool.
        sys.path.append(str(root))
        try:
            ids, files = client.provision_evks(records, cache, expected_digests=expected)
        finally:
            sys.path.pop()
        assert ids == expected
        overrides = {rel: Path(files['evk', key]) for rel, key in paths.items()}
    else:
        assert seg['evk_mode'] == 'bundled', seg['evk_mode']
        overrides = {rel: _pack_path(root, rel) for rel in paths}
        for rel, path in overrides.items():
            digest = sha256()
            with path.open('rb') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    digest.update(chunk)
            assert digest.hexdigest() == paths[rel], f'EVK digest mismatch: {rel}'
    for rel, path in overrides.items():
        assert path.stat().st_size == sizes[paths[rel]], f'EVK size mismatch: {rel}'
    return overrides


def _metrics(name, seg, stats):
    target = seg.get('target', 'sm_' + str(seg['target_sm']))
    catalog = seg.get('catalog_name', seg['residue_format'])
    transport = {0: 'none', 1: 'host_staged', 2: 'p2p'}[stats['transport']]
    traffic = ' '.join(f'{stats["steady_bytes"][k]:12d}' for k in _TRAFFIC)
    comparison = f"{stats['max_abs_error']:.3e}" if 'max_abs_error' in stats else 'bit-exact'
    print(f"{name:<28} {target:<22} {stats['rank_count']:5d} {transport:<11} {catalog:<16} "
          f"{stats['steady_exec_ms']:14.3f} {stats['steady_end_to_end_ms']:13.3f} "
          f"{stats['reserved_vram_bytes']:14d} {traffic}  {comparison}", flush=True)


@contextmanager
def _profile_exported(row, repeat, phase_timing):
    # The verifier must still run under python -IS, without importing Hefra.
    # Capture the first steady invoke per segment, not the synchronized probe.
    if not os.getenv('_HEFRA_TRACE_MEASURED'):
        yield {}
        return
    wanted = os.getenv('_HEFRA_TRACE_SEGMENT')
    entries = [(i, s['name']) for i, s in enumerate(row['segments']) if not wanted or s['name'] == wanted]
    if not entries:
        raise ValueError(f'no exported segment {wanted!r}')
    original = os.environ.pop('HEFRA_TRACE_FILE')
    invoke = os.environ.pop('HEFRA_TRACE_INVOKE', None)
    try:
        output = Path(original).parent
        stride = (repeat + 1) * (2 if phase_timing else 1)
        plan = [dict(sample=0, segment=name, invoke=i * stride + 2) for i, name in entries]
        (output / 'segments.json').write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
        os.environ['HEFRA_TRACE_SERIES'] = '1'
        yield {i: output / ('trace.pftrace' if len(entries) == 1 else f'trace-{k:04d}.pftrace')
               for k, (i, _) in enumerate(entries, 1)}
    finally:
        os.environ['HEFRA_TRACE_FILE'] = original
        os.environ.pop('HEFRA_TRACE_SERIES', None)
        if invoke is not None:
            os.environ['HEFRA_TRACE_INVOKE'] = invoke


def _benchmark_verify(root, row, lib, runtime_lib, cache, ckks, repeat, phase_timing=False, *, traces=None):
    segments = row['segments']
    assert len(segments) == (7 if row['suite'] == 'b3' else 1)
    slots = row['input']
    results = []
    for i, seg in enumerate(segments):
        n = seg['ctx_spec']['N']
        basis, scale = seg['input_basis'], seg['input_scale']
        out_basis, out_scale = seg['output_basis'], seg['output_scale']
        # The port recipes alone fix N and L even in a pack without redundant counts.
        for key, value in [('N', n), ('input_limbs', [len(basis)]), ('output_limbs', len(out_basis))]:
            assert seg.get(key, value) == value
        exe = dict(seg, suite=row['suite'], N=n, input_limbs=[len(basis)], output_limbs=len(out_basis))
        client = ckks.CkksClient(seg['ctx_spec'], seg['residue_format'], seed=seg['evk_seed'], runtime_lib=runtime_lib)
        try:
            paths = _benchmark_mounts(root, seg, client, cache)
            # P02: encrypt the *actual* previous decryption, not the plaintext reference.
            encrypted = client.encrypt(slots, basis, scale, nonce=i)
            actual, stats = _run_session(lib, root, exe, _gpus(seg['target_sm'], seg['ranks']),
                                         [encrypted], mount_paths=paths, repeat=repeat, phase_timing=phase_timing,
                                         trace_path=traces.get(i) if traces else None)
            stats['ciphertext_sha256'] = sha256(actual).hexdigest()
            slots = client.decrypt(actual, out_basis, out_scale, ncomp=2)
        finally:
            client.close()
        ref = seg['expected_slots']
        assert 0 < len(ref) <= len(slots) == n // 2
        errors = [abs(v - want) for v, want in zip(slots, ref)]
        assert all(math.isfinite(e) for e in errors)
        err = max(errors)
        assert err < 1e-7, (row['name'], i, 'max_abs_error', err)
        label = row['name'] + '/' + seg.get('name', str(i + 1))
        stats.update(name=label, target=seg['target'], catalog=seg['catalog_name'], max_abs_error=err)
        _metrics(label, seg, stats)
        results.append(stats)
    summary = dict(name=row['name'], suite=row['suite'], segments=results,
                   max_abs_error=max(s['max_abs_error'] for s in results),
                   steady_exec_ms=sum(s['steady_exec_ms'] for s in results),
                   steady_end_to_end_ms=sum(s['steady_end_to_end_ms'] for s in results),
                   reserved_vram_bytes=max(s['reserved_vram_bytes'] for s in results),
                   steady_bytes={k: sum(s['steady_bytes'][k] for s in results) for k in _TRAFFIC})
    by_op = {}
    for s in results:
        for op, counts in s['communication'].items():
            by_op.setdefault(op, Counter()).update(counts)
    summary['communication'] = by_op
    summary['invoke_ms'] = summary['steady_end_to_end_ms']
    if phase_timing:
        for key in ('upload_ms', 'compute_ms', 'download_ms'):
            summary[key] = sum(s[key] for s in results)
    if row['suite'] == 'b3':
        # CIFAR-10: ignore padding if the publisher supplies the entire
        # zero-padded reference vector rather than just the ten logits.
        assert len(ref) >= 10
        top = max(range(10), key=lambda j: slots[j].real)
        poly_top = max(range(10), key=ref.__getitem__)
        poly_agree = int(top == poly_top)
        exact_agree = int(top == row['exact_top1'])
        summary.update(ckks_top1=top, polynomial_top1=poly_top,
                       exact_relu_top1=row['exact_top1'],
                       poly_top1_agreement=f'{poly_agree}/1',
                       exact_relu_top1_agreement=f'{exact_agree}/1')
        print(f"{row['name']} aggregate: poly_top1_agreement={poly_agree}/1 exact_relu_top1_agreement={exact_agree}/1 "
              f"steady_exec_ms={summary['steady_exec_ms']:.3f} end_to_end_ms={summary['steady_end_to_end_ms']:.3f} "
              f"reserved_vram_bytes={summary['reserved_vram_bytes']} "
              f"steady_bytes={summary['steady_bytes']}", flush=True)
    return summary


def _m2_expected(root, row):
    code = _WORD[row['residue_format']][0]
    layouts = _output_layouts(row)
    if row['suite'] == 'bootstrap_fft':
        # CPU was decrypted against the original complex input by the publisher.
        # The deployment verifier has neither the secret nor a decryption path.
        assert row['N'] in (1024, 4096) and row['input_limbs'] == [1]
        assert row['output_limbs'] == {1: [3, 1], 2: [3, 1, 2]}[row.get('refreshes', 1)]
        results = []
        for layout, path, digest in zip(layouts, row['cpu_expected'], row['cpu_sha256'], strict=True):
            data = _pack_path(root, path).read_bytes()
            assert sha256(data).hexdigest() == digest
            words = array(code, data)
            assert len(words) == layout.words
            results.append(words)
        return results
    oracle, cpu = row['expected'], row['cpu_expected']
    if row['suite'] == 'm2_outputs':
        assert len(layouts) == 6
    elif row['suite'] == 'bootstrap':
        assert row['input_limbs'] == [1]
        assert row['output_limbs'] == {8: [3, 1, 2], 16: [3, 1]}[row['N']]
    else:
        assert len(layouts) == 1
        oracle, cpu = [oracle], [cpu]
    results = []
    for i, (layout, opath, cpath) in enumerate(zip(layouts, oracle, cpu, strict=True)):
        data = _pack_path(root, opath).read_bytes()
        assert data == _pack_path(root, cpath).read_bytes(), (row['name'], i, 'CPU != Oracle')
        words = array(code, data)
        assert len(words) == layout.words
        results.append(words)
    if row['suite'] == 'm2_outputs':
        assert results[3] == results[4] and len({v.tobytes() for v in results}) == 5
    return results


def _verify(root, runtime_lib, evk_cache_dir=None, report_json=None, case=None, repeat=1, phase_timing=False):
    if not __debug__:
        raise RuntimeError('verification requires enabled assertions; do not use -O')
    root, runtime_lib = Path(root).resolve(strict=True), str(Path(runtime_lib).resolve(strict=True))
    manifest = json.loads((root / 'manifest.json').read_bytes())
    rows = manifest['cases']
    assert manifest['version'] == 1 and rows
    if case is not None:
        rows = [row for row in rows if row['name'] == case]
        if len(rows) != 1:
            raise ValueError(f'expected exactly one exported case named {case!r}')
    if os.getenv('_HEFRA_TRACE_MEASURED') and len(rows) != 1:
        raise ValueError('profiling a multi-case pack requires --case NAME or an explicit --invoke')
    lib = _library(runtime_lib)
    report = dict(version=1, cases=[], negatives=[])
    print('Case                         Target                 Ranks Transport   Catalog          '
          ' steady_exec_ms end_to_end_ms  reserved_VRAM_B        H2D_B        D2H_B    col_P2P_B    col_D2H_B    col_H2D_B  error')
    with tempfile.TemporaryDirectory(prefix='hefra-evks-') as tmp:
        cache = Path(evk_cache_dir or tmp).resolve()
        ckks = None
        for row in rows:
            suite = row['suite']
            if suite in ('m2', 'm2_compute', 'm2_params', 'm2_outputs', 'async_overlap', 'mod_raise',
                         'bootstrap', 'bootstrap_fft'):
                if row['ranks'] == 1:
                    assert suite in ('async_overlap', 'm2_outputs', 'm2', 'mod_raise', 'bootstrap', 'bootstrap_fft')
                    assert row['transport'] == 0
                else:
                    assert row['ranks'] in _M2_RANKS and row['transport'] in (1, 2)
                uuids = _gpus(row['target_sm'], row['ranks'])
                code = _WORD[row['residue_format']][0]
                inputs = [array(code, _pack_path(root, p).read_bytes()) for p in row['inputs']]
                expected = _m2_expected(root, row)
                _, stats = _run_session(lib, root, row, uuids, inputs, expected=expected, repeat=repeat,
                                        phase_timing=phase_timing)
                _metrics(row['name'], row, stats)
                report['cases'].append(dict(stats, name=row['name'], suite=suite, target_sm=row['target_sm'],
                                            residue_format=row['residue_format']))
            elif suite in ('b1', 'b2', 'b3'):
                if ckks is None:
                    ckks = _ckks_module(root)
                with _profile_exported(row, repeat, phase_timing) as traces:
                    report['cases'].append(_benchmark_verify(root, row, lib, runtime_lib, cache, ckks, repeat,
                                                              phase_timing, traces=traces))
            else:
                raise ValueError(f'unknown golden suite: {suite!r}')
    m2 = next((row for row in rows if row['suite'] == 'm2' and row['ranks'] > 1), None)
    if m2 is not None and case is None:
        wrong = manifest['wrong_sm']
        faults = ['tamper', 'digest', 'dup_uuid', 'bad_uuid', 'allowlist']
        transfer = next((r for r in rows if r.get('transfer_count', 0)), None)
        if transfer is not None:
            faults.append('transfer_allowlist')
        if wrong is not None:
            assert wrong['target_sm'] != m2['target_sm']
            faults.insert(0, 'wrong_sm')
        for fault in faults:
            row = {'wrong_sm': wrong, 'transfer_allowlist': transfer}.get(fault, m2)
            # Bind the known GOOD host UUID(s) even to the bundle for the wrong SM.
            with _opened(lib, root, row, _gpus(m2['target_sm'], row['ranks']), {}, fault=fault):
                report['negatives'].append(fault)
    assert not any(name.partition('.')[0] in ('hefra', 'pytest', 'numpy', 'oracle') for name in sys.modules)
    if report_json is not None:
        Path(report_json).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    # CKKS logits must match the exact float64 polynomial ResNet-20 top-1 class.
    for case in report['cases']:
        if case['suite'] == 'b3':
            assert case['poly_top1_agreement'] == '1/1', (
                case['name'], case['ckks_top1'], case['polynomial_top1'], case['exact_relu_top1'])
    return report


# Compiler-side export helpers, pytest tests and CLI follow below. Keep all
# imports of the compiler, numerical stack, oracle and pytest local to them.


# Compiler/publisher side. In particular, do not import the test fixtures or
# native compiler when a deployment host imports this file under python -IS.
def _m2_target(work, sm, ranks, transport):
    from test_m1_gpu_golden import ROOT, TARGET
    if ranks == 1:
        assert transport is None
        return TARGET[sm]
    assert ranks in _M2_RANKS and transport in _M2_TRANSPORTS
    suffix = '_staged' if transport == 'host_staged' else ''
    mesh = ROOT / 'targets' / f'{ranks}x_v100_pcie{suffix}.toml'
    if sm == 70 and mesh.is_file():
        return mesh
    target = work / f'{ranks}x_sm{sm}_{transport}.toml'
    if ranks in (2, 3):
        # Retain the existing conservative SM80 test meshes.
        assert sm == 80
        text = mesh.read_text()
        assert text.count('"cuda-sm70"') == ranks
        target.write_text(text.replace('"cuda-sm70"', '"cuda-sm80"'))
        return target
    # Replicate the checked-in limits and host links. Supply all directed
    # pairs so even dense reductions have a legal route without fallback.
    _, cpu, gpu, *host_links = TARGET[sm].read_text().strip().split('\n\n')
    members = [f'gpu{i}' for i in range(ranks)]
    blocks = [f'schema_version = 1\nname = "{target.stem}"\nspmd_multi_node = false', cpu]
    blocks.extend(gpu.replace('gpu0', dev) for dev in members)
    blocks.append(f'[[collective_domains]]\nid = "gpu_mesh"\nordered_members = {json.dumps(members)}\n'
                  f'transport = "{transport}"')
    peer = transport == 'p2p'
    link = 'pcie' if peer else 'host_staged'
    profile = ('pcie4_x16' if sm == 80 else 'pcie3_pix_x16') if peer else 'host_staged'
    for src in members:
        blocks.extend(link.replace('gpu0', src) for link in host_links)
        for dst in members:
            if src != dst:
                blocks.append(f'[[links]]\nsrc = "{src}"\ndst = "{dst}"\n'
                              f'transport = "{link}"\n'
                              f'peer_access = {json.dumps(peer)}\nprofile_key = "{profile}"')
    target.write_text('\n\n'.join(blocks) + '\n')
    return target


def _m2_masks(overlap):
    from test_m0_golden import WEIGHTS
    # Six distinct biases. Two [8] i64 polynomials fit per 128-byte slab,
    # even at N=8. The final multiply forces a real inter-rank rescale.
    return [tuple(v * i / 32 for v in WEIGHTS) for i in range(1, 7 if overlap else 2)]


def _m2_wide_fields(fmt, n):
    from benchmarks._native_dsl_engine import _ntt_primes
    # Keep at least eight working rows *after* rescale. One digit per
    # working prime makes every rank contribute to both exact reductions.
    drop = 2 if fmt == U32 else 1
    q = _ntt_primes(n, 30 if fmt == U32 else 45, 8 + drop)
    p = _ntt_primes(n, 29 if fmt == U32 else 55, 2)
    levels = tuple(q[:i] for i in range(drop, len(q) + 1, drop))
    return n, q, p, levels, tuple((m,) for m in q)


_U32_PROFILES = ('lazy30', 'fast31', 'full32', 'wide_p')


def _u32_fields(profile, n=1024):
    from benchmarks._native_dsl_engine import _ntt_primes
    # N=1024 exercises both tile launches. In full32 include Poseidon ConvBN
    # primes, a mixed middle pair and a last divisor above INT64_MAX. In
    # wide_p only auxiliary limbs need full-width arithmetic.
    bits = {'lazy30': 30, 'fast31': 31, 'full32': 32, 'wide_p': 30}[profile]
    q = _ntt_primes(n, bits, 7)
    if profile == 'full32':
        q = (4267442177, 4266393601, 4265476097, 2147352577, 1073479681, *q[-2:])
    p = _ntt_primes(n, 32 if profile in ('full32', 'wide_p') else 29, 3)
    return n, q, p, (q[:3], q[:5], q), tuple(q[i:i+2] for i in range(0, len(q), 2))


def _m2_trace(s1, fmt, overlap, *, wide=False, u32_profile=None):
    import struct
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import CryptoContext, Profile, compile_stage1
    from test_m0_golden import WEIGHTS, _divisor
    from test_m1_gpu_golden import U32, _fields
    if u32_profile:
        assert not overlap and fmt == U32
        fields = _u32_fields(u32_profile)
    else:
        fields = _m2_wide_fields(fmt, 8) if wide else _fields('x4_u32' if fmt == U32 else 'x4_u64')
    # Even on the original single-prime catalog all THREE ranks own nonempty
    # digits during the top-level switch. Use full RLWE switch keys for both.
    if not wide and fmt != U32:
        fields = (*fields[:-1], tuple((q,) for q in fields[1]))
    masks = _m2_masks(overlap)

    @fhe_func(logN=fields[0].bit_length()-1, input_bounds={'x': .5})
    def program(x: fhe.Ciphertext):
        z = x if overlap else fhe.rotate(x * x, -1)
        for i, weights in enumerate(masks):
            pt = fhe.const_raw('bias' + str(i), data=struct.pack('<4d', *weights), shape=(4,))
            z = fhe.add_plain(z, pt)
        if overlap:
            scale = fhe.const_raw('weights', data=struct.pack('<4d', *WEIGHTS), shape=(4,))
            z = fhe.mul_plain(z, scale)
        return z

    ctx = CryptoContext(*fields, 'dual' if fmt == U32 else 'single', 'test-only-ternary')
    compile_stage1(program, s1, context=ctx, profile=Profile(bottom_scale=_divisor(fields[3], 1)))
    return fields


def _m2_scales(levels):
    from test_m0_golden import _divisor
    scales = [_divisor(levels, 1)]
    for i in range(1, len(levels)):
        scales.append(math.sqrt(_divisor(levels, i) * scales[-1]))
    return scales


def _m2_vectors(fields, overlap):
    from dataclasses import replace
    from oracle import ckks
    from oracle.crypto_context import CryptoContext
    from oracle.rns_math import poly_add
    from test_m0_golden import WEIGHTS, _divisor, _flatten
    ctx = CryptoContext(*fields)
    levels = ctx.basis_at_level
    middle, top = _m2_scales(levels)[-2:]
    sk = ckks.keygen(ctx, 17)
    x = ckks.encrypt((-.25+.0625j, .125j, -.1875j, .0625-.125j), levels[-1], top, sk, ctx, 23)
    z, keys = x, []
    if not overlap:
        relin, rot = ckks.evk_gen_relin(sk, ctx, 31), ckks.evk_gen_rot(-1, sk, ctx, 37)
        keys = [relin, rot]
        product = ckks.mul(x, x)
        assert all(any(row) for row in product.components[2].limbs)
        z = ckks.rotate(ckks.rescale_next(ckks.relin(product, relin)), -1, rot)
    for bias in _m2_masks(overlap):
        pt = ckks.encode_pt(bias, z.basis, z.scale, ctx=ctx)
        z = replace(z, components=(poly_add(z.components[0], pt), z.components[1]))
    if overlap:
        s = _divisor(levels, len(levels) - 1) * middle / z.scale
        z = ckks.rescale_next(ckks.mul_plain(z, ckks.encode_pt(WEIGHTS, z.basis, s, ctx=ctx), s))
    return _flatten(x.components), _flatten(z.components), keys


def _m2_compute(s1, fmt):
    """Two live branches: rescale x (broadcast) and independently add y.

    The branches meet only at the checked sum. This is a profiling workload,
    not evidence of measured overlap; use the CUDA timeline for that.
    """
    from dataclasses import replace
    from random import Random
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import CryptoContext, Profile, compile_stage1
    from oracle import ckks
    from oracle.crypto_context import CryptoContext as OracleContext
    from oracle.rns_math import Poly, ntt
    from test_m0_golden import _divisor, _flatten
    log_n = 14
    fields = _m2_wide_fields(fmt, 1 << log_n)
    n, q, _, levels, _ = fields
    divisor = _divisor(levels, len(levels) - 1)

    @fhe_func(logN=log_n, input_bounds={'x': .5, 'y': .5})
    def program(x: fhe.Ciphertext, y: fhe.Ciphertext):
        # Materialize the independent operand before x's scratch is reused.
        # Keep two terms live in the add chain after rescale in source order
        # so some adds can move across the last broadcast without aliasing it.
        u = v = fhe.mod_drop(y, len(levels) - 2)
        raw = fhe.const_raw('quarter', data=struct.pack('<d', .25) * (n // 2), shape=(n // 2,))
        z = fhe.rescale_next(fhe.mul_plain(x, fhe.encode(raw, scale=divisor)))
        for _ in range(_M2_ADD_STEPS):
            u, v = v, v + u
        return z + v

    ctx = CryptoContext(*fields, 'dual' if fmt == U32 else 'single', 'test-only-ternary')
    profile = Profile(bottom_scale=_divisor(levels, 1))
    compile_stage1(program, s1, context=ctx, profile=profile)
    scale = _m2_scales(levels)[-1]
    oracle = OracleContext(*fields)
    sk = ckks.keygen(oracle, 17)
    secret = ntt(Poly.from_coeffs(sk.coeffs, q, oracle))

    def encrypt(value, seed):
        # As in M1's large oracle, avoid the quadratic slot embedding, not
        # the full RLWE samples. A constant slot vector is exactly DC.
        pt = ntt(Poly.from_coeffs((round(scale * value),) + (0,) * (n - 1), q, oracle))
        return ckks.Ciphertext(ckks._rlwe(pt, secret, Random(seed)), scale, sk.keyset)

    x, y = encrypt(.125, 23), encrypt(-.0625, 29)
    weight = ntt(Poly.from_coeffs((round(divisor * .25),) + (0,) * (n - 1), q, oracle))
    z = ckks.rescale_next(ckks.mul_plain(x, weight, divisor))
    assert abs(z.scale - scale) <= 8 * 2**-52 * scale
    u = v = ckks.mod_drop(y, z.basis)
    for _ in range(_M2_ADD_STEPS):
        u, v = v, ckks.add(v, u)
    out = ckks.add(z, replace(v, scale=z.scale))
    return fields, [_flatten(x.components), _flatten(y.components)], _flatten(out.components)


def _m2_params(s1):
    """Exercise the new frontend and two typed aliases without slab packing."""
    from benchmarks._native_dsl_engine import _ntt_primes
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1.native import CryptoContext, Profile, Recipe, RecipeRegistry, RecipeStep, compile_stage1
    from oracle import ckks
    from oracle.crypto_context import CryptoContext as OracleContext
    from test_m0_golden import _flatten
    from test_stage1_native import _evaluate
    n = 8
    q = _ntt_primes(n, 45, 11)  # three drops, leaving one full row per rank on eight GPUs
    fields = n, q, _ntt_primes(n, 55, 2), tuple(q[:i] for i in range(1, 12)), tuple((p,) for p in q)
    ctx = CryptoContext(*fields, 'single', 'test-only-ternary')
    profile = Profile(bottom_scale=2.**45)
    scale = ctx.ladder(profile.bottom_scale)[-1]
    recipes = RecipeRegistry((
        Recipe('hefra.exp@1', 'test.linear@1', (0., .125), .01,
               (RecipeStep('poly_eval', (0,), ('monomial', (1., 1.))),), 'Taylor remainder <= exp(.125)/128'),
        Recipe('hefra.inv_sqrt@1', 'test.tangent@1', (1., 1.125), .006,
               (RecipeStep('poly_eval', (0,), ('monomial', (1.5, -.5))),), 'Taylor remainder <= 3/512'),
    ))

    @fhe_func(logN=3, input_bounds={'x': (-.25, .25)})
    def params(x: fhe.Ciphertext):
        # Exercise HVM1 beyond its old instruction limit on wide meshes. The
        # distinct dyadics cancel in pairs, not via compile-time x-x or CSE.
        for i in range(1, 257):
            x = fhe.add_plain(fhe.add_plain(x, i / 4096), -i / 4096)
        a = fhe.add_plain(fhe.add_plain(x, 1.e-16), .5)
        b = fhe.rescale_next(fhe.mul_plain(a, fhe.encode(.25, scale=2*scale)))
        t = fhe.poly_eval(b, [0., 1.], domain=(-2., 2.), normalize_domain=True)
        return fhe.exp(t, profile='test.linear@1') + fhe.inv_sqrt(t + 1., profile='test.tangent@1')

    artifact = compile_stage1(params, s1, context=ctx, profile=profile, recipes=recipes)
    assert artifact.manifest['numerical_status'] == 'Verified'
    oracle = OracleContext(*fields)
    sk = ckks.keygen(oracle, 17)
    slots = (-.25, -.125, .125, .25)
    x = ckks.encrypt(slots, q, scale, sk, oracle, 23)
    y, = _evaluate(artifact, [x])
    assert max(abs(a - (2 + (b + .5)/16)) for a, b in zip(ckks.decrypt(y, sk, oracle), slots, strict=True)) < 1.e-7
    return fields, [_flatten(x.components)], _flatten(y.components)


def _m2_outputs(s1, fmt):
    """Six real ciphertexts, including a passthrough, a repeated SSA result and two drops."""
    from benchmarks._native_dsl_engine import _ntt_primes
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1.native import CryptoContext, Profile, compile_stage1
    from oracle import ckks
    from oracle.crypto_context import CryptoContext as OracleContext
    from test_m0_golden import _flatten
    from test_stage1_native import _evaluate
    n, dual = 8, fmt == U32
    # Odd, partial groups and even empty senders (including an empty owner)
    # exercise different cyclic component strides on the same invocation.
    sizes = (3, 5, 7) if dual else (1, 2, 3, 4)
    q = _ntt_primes(n, 30 if dual else 45, sizes[-1])
    fields = n, q, _ntt_primes(n, 29 if dual else 55, 2), tuple(q[:i] for i in sizes), tuple((p,) for p in q)
    ctx = CryptoContext(*fields, 'dual' if dual else 'single', 'test-only-ternary')
    profile = Profile(bottom_scale=2.**(60 if dual else 45))

    @fhe_func(logN=3, input_bounds={'x': (-.25, .25)})
    def outputs(x: fhe.Ciphertext):
        y = x * .25
        return x, x + x, -x, y, y, y * .5

    artifact = compile_stage1(outputs, s1, context=ctx, profile=profile)
    assert artifact.manifest['numerical_status'] == 'Verified'
    oracle = OracleContext(*fields)
    sk = ckks.keygen(oracle, 17)
    slots = (-.25, -.125, .125, .25)
    x = ckks.encrypt(slots, q, ctx.ladder(profile.bottom_scale)[-1], sk, oracle, 23)
    results = _evaluate(artifact, [x])  # interpret Stage 1 RNS operations, independent of Stage 2
    assert [len(y.basis) for y in results] == [sizes[-1]] * 3 + [sizes[-2]] * 2 + [sizes[-3]]
    for y, factor in zip(results, (1., 2., -1., .25, .25, .125), strict=True):
        assert max(abs(a - b*factor) for a, b in zip(ckks.decrypt(y, sk, oracle), slots, strict=True)) < 1.e-7
    return fields, [_flatten(x.components)], tuple(_flatten(y.components) for y in results)


def _m2_fixture(root, work, fmt, *, overlap=False, wide=False, compute=False, params=False, outputs=False,
                u32_profile=None):
    """Compile M0 once per logical case, not once per target. Never use GPU answers as goldens."""
    from hashlib import sha256
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    from test_m0_golden import BUILTINS, _evk_blob
    from test_m1_gpu_golden import _words
    assert sum((overlap, compute, params, outputs)) <= 1
    kind = 'outputs' if outputs else 'params' if params else 'compute' if compute else 'overlap' if overlap else 'keyswitch'
    stem = kind + '-' + (u32_profile or fmt)
    src = work / stem
    src.mkdir(parents=True)
    s1 = src / 'program.s1'
    if outputs:
        fields, inputs, expected = _m2_outputs(s1, fmt)
        keys = []
    elif params:
        assert fmt == U64
        fields, inputs, expected = _m2_params(s1)
        keys = []
    elif compute:
        fields, inputs, expected = _m2_compute(s1, fmt)
        keys = []
    else:
        fields = _m2_trace(s1, fmt, overlap, wide=wide, u32_profile=u32_profile)
        x, expected, keys = _m2_vectors(fields, overlap)
        inputs = [x]
    ids, mounts = {}, {}
    keydir = root / 'm2-evks'
    keydir.mkdir(exist_ok=True)
    for key in keys:
        blob = _evk_blob(key, fmt)
        digest = sha256(blob).hexdigest()
        ids['ks0.' + key.kind + ('' if key.galois_elt is None else f'.{key.galois_elt}')] = digest
        path = mounts['evk', digest] = keydir / (digest + '.bin')
        path.write_bytes(blob)
    options = dict(residue_format=fmt, evk_content_ids=ids, encode_route='coeff' if overlap or params or outputs else 'pt')
    store = src / 'cpu-params'
    cpu = compile_stage2_cpu(s1, src / 'cpu.hefra', param_store_dir=store, **options)
    counts = [len(v) for v in expected] if outputs else len(expected)
    words, _, info = run_cpu_bundle(cpu, *inputs, bundle_sha256=sha256(cpu.read_bytes()).digest(),
                                    residue_format=fmt, allowlist=BUILTINS, output_words=counts,
                                    mounts=mounts, param_store_dir=store)
    assert info.invocations_completed == 1 and info.validation_bytes_read == info.live_allocations == 0
    assert words == expected, (stem, 'CPU M0 disagrees with the independent integer Oracle')
    vectors = root / 'm2-vectors'
    vectors.mkdir(exist_ok=True)

    def save(label, values):
        path = vectors / f'{stem}.{label}.bin'
        path.write_bytes(_words(fmt, values))
        return str(path.relative_to(root))

    n = fields[0]
    assert all(len(v) == 2 * n * len(fields[3][-1]) for v in inputs)
    suite = {'keyswitch': 'm2', 'overlap': 'async_overlap'}.get(kind, 'm2_' + kind)
    row = dict(suite=suite, N=n, residue_format=fmt, input_limbs=[len(fields[3][-1])] * len(inputs),
               inputs=[save(label, v) for label, v in zip('xy', inputs)])
    if keys:
        # Preserve the input digit partition independently of the chosen ModUp route.
        row.update(digit_rows=[[fields[1].index(q) for q in digit] for digit in fields[4]],
                   special_limbs=len(fields[2]))
    if outputs:
        assert all(count % (2*n) == 0 for count in counts)
        row.update(output_limbs=[count // (2*n) for count in counts],
                   expected=[save(f'oracle.{i}', v) for i, v in enumerate(expected)],
                   cpu_expected=[save(f'cpu.{i}', v) for i, v in enumerate(words)])
    else:
        limbs = len(fields[3][-4 if params else -2])
        assert len(expected) == 2 * n * limbs
        row.update(output_limbs=limbs, expected=save('oracle', expected), cpu_expected=save('cpu', words))
    return s1, options, mounts, row


def _m2_calls(code, him, *, outputs=None, input_count=None, initializer=False):
    """Decode actual import calls in one HVM1 body, including integer register reuse."""
    import struct
    assert him[:4] == b'HIM1'
    pos, imports = 5, []
    for _ in range(him[4]):
        length = him[pos]
        name = him[pos+1:pos+1+length].decode('ascii')
        pos += 1 + length
        ni, nr, oi, ore = him[pos:pos+4]
        assert oi == 0
        if name in _COMMUNICATION:
            assert (ni, nr, ore) == (3, 0, 0)
        elif name == 'hal.upload_rank':
            assert (ni, nr, ore) == (5, 1, 0)
        imports.append((name, ni, ni+nr+ore))
        pos += 4
        if name == 'hal.download_results':
            assert (ni, nr, oi) == (1, 0, 0) and ore > 0
            assert him[pos:pos+ore] == bytes([8]) * ore  # HOST_VIEW
            if outputs is not None:
                assert ore == len(outputs)
        pos += nr + ore
        for i in range(nr + ore):
            if name == 'hal.download_results' and outputs is not None:
                tag, count = outputs[i]
                assert struct.unpack_from('<BBq', him, pos) == (tag, 1, count)
            pos += 2 + 8 * him[pos+1]
    assert pos == len(him) and code[:4] == b'HVM1'
    assert (code[4], code[5]) in ((1, 255), (2, 0), (2, 1))  # pure copies need no initializer
    pos, functions = 8 + code[7], []
    for i in range(code[4]):
        public, _, nref, ni, nrarg, oi, ore = code[pos:pos+7]
        assert bool(public) == (i != code[5])
        if public and outputs is not None:
            assert (ni, nrarg, oi, ore) == (0, input_count, 0, len(outputs))
        pos += 7 + nrarg + ore + nref
        length, = struct.unpack_from('<I', code, pos)
        functions.append((length, oi+ore))
        pos += 4
    assert pos + sum(n for n, _ in functions) == len(code)
    if initializer and code[4] == 1:
        return
    ordinal = code[5] if initializer else (0 if code[4] == 1 else 1 - code[5])
    pos += sum(n for n, _ in functions[:ordinal])
    end = pos + functions[ordinal][0]
    regs, uploads = {}, []
    while pos < end:
        opcode = code[pos]
        if opcode == 1:  # CONST_I64
            regs[code[pos+1]], = struct.unpack_from('<q', code, pos+2)
            pos += 10
        elif opcode == 15:  # CALL_IMPORT
            name, ni, nargs = imports[code[pos+1]]
            args = tuple(regs[r] for r in code[pos+2:pos+2+ni])
            if name == 'hal.upload_rank':
                uploads.append((args[0], code[pos+2+ni]))  # rank, source HOST_VIEW register
            yield name, args
            pos += 2 + nargs
        elif opcode == 9:  # RELEASE ref register
            pos += 2
        else:
            assert opcode == 16 and pos + 1 + functions[ordinal][1] == end
            if uploads:
                ranks = 1 + max(rank for rank, _ in uploads)
                assert 1 <= ranks <= len(uploads) <= 64
                # Calls are rank-major, but arguments remain ciphertext-major.
                assert uploads == [(r, i) for r in range(ranks) for i in range(r, len(uploads), ranks)]
            return
    raise AssertionError('unterminated inference export')


@dataclass(frozen=True, slots=True)
class _AsyncDescriptor:
    record: memoryview
    rank: int
    name: str
    nconst: int
    nbind: int
    flags: int


def _async_hds(hds, ranks):
    """Independent CUDA HDS1 decoder. Keep the v4 dictionary separate from logical site IDs."""
    data = memoryview(hds)
    assert 24 <= len(data) <= 64 << 20
    magic, version, flags, count, cpu_hash = struct.unpack_from('<4sIIIQ', data)
    assert (magic, flags, cpu_hash) == (b'HDS1', 0, 0) and version in (3, 4)
    assert 0 < count <= 1 << 21
    if version == 4:
        assert len(data) >= 32
        ndesc, size = struct.unpack_from('<II', data, 24)
        assert len(data) == 32 + size + 4*count
        records = data[32:32+size]  # a malformed record must not consume schedule bytes
    else:
        ndesc, records = count, data[24:]
    assert 0 < ndesc <= min(count, 262144) and 58*ndesc <= len(records)
    pos, descriptors = 0, []
    for _ in range(ndesc):
        start = pos
        assert pos + 56 <= len(records)
        _, _, rank, queue, *_, nconst, nbind, flags = struct.unpack_from('<14I', records, pos)
        assert rank < ranks and queue == 0 and not flags & ~3
        pos += 56 + 48*nbind
        assert pos < len(records) and records[pos]
        name_start, name_end = pos + 1, pos + 1 + records[pos]
        pos = name_end + (8*nconst if flags & 2 else 0)
        assert pos <= len(records)
        name = bytes(records[name_start:name_end]).decode('ascii')
        descriptors.append(_AsyncDescriptor(records[start:pos], rank, name, nconst, nbind, flags))
    assert pos == len(records)
    if version == 3:
        return version, descriptors, range(count)
    order, next_id = array('I'), 0
    for index, in struct.iter_unpack('<I', data[32+size:]):
        assert index < ndesc and index <= next_id
        if index == next_id:
            next_id += 1
        order.append(index)
    assert next_id == ndesc
    return version, descriptors, order


def _m2_sites(descriptors, order):
    sites = []
    for d in descriptors:
        roots = (struct.unpack_from('<I', d.record, 56+48*j)[0] for j in range(d.nbind))
        sites.append((d.rank, [r-2 for r in roots if 2 <= r < 0xffffffff], d.name))
    # HVM1 range starts include initializer positions. Repeat references, not decoded bindings.
    return [sites[i] for i in order]


def _check_upload_fanout(calls, ranks, inputs):
    """Prove the upload-only prefix and its entry fence; ignore scratch slot reuse later."""
    clocks, local = {0: set()}, [set() for _ in range(ranks)]
    for pc, (name, args) in enumerate(calls):
        if name == 'hal.fence_join':
            dst, lhs, rhs = args
            clocks[dst] = clocks[lhs] | clocks[rhs]
        elif name == 'hal.upload_rank':
            rank, _, _, wait, signal = args
            assert signal and clocks[wait] == local[rank], 'input upload waits on the wrong rank or version'
            local[rank] = clocks[signal] = clocks[wait] | {pc}
        else:
            break
    assert all(len(uploads) == inputs for uploads in local)
    assert clocks[1] == set.union(*local), 'entry fence does not cover every input'
    assert sum(op == 'hal.upload_rank' for op, _ in calls) == ranks * inputs


def _wire_schedule(image, row):
    """Read only the pinned plan's VM and HCG sections; also works under python -IS."""
    offset, count = struct.unpack_from('<QI', image, 16)
    sections = {}
    for kind, ident, start, size, *_ in struct.iter_unpack('<IIQQII32s', image[offset:offset+64*count]):
        assert ident not in sections
        sections[ident] = kind, memoryview(image)[start:start+size]
    kind, payload = sections[2]
    assert kind == 2  # PLAN_META
    meta = json.loads(bytes(payload))
    code, him = (sections[meta[k]] for k in ('vm_code_id', 'imports_id'))
    assert (code[0], him[0]) == (3, 4)
    calls = list(_m2_calls(code[1], bytes(him[1])))
    records = []
    if 'collective_table_id' in meta:
        kind, table = sections[meta['collective_table_id']]
        assert kind == 5  # RODATA
        records = _decode_hcg(table, struct.unpack_from('<I', table, 12)[0], row)
    _check_communication_calls(records, calls)
    if 'transfer_count' in row:
        assert sum(r.op == 5 for r in records) == row['transfer_count']
    _result_prefix(records, row, _output_layouts(row))
    return calls, records


def _phase_prefix(root, row):
    """Only support the verifier's single-plan straight-line CUDA fixtures."""
    image = _pack_path(root, row['bundle']).read_bytes()
    assert sha256(image).hexdigest() == row['bundle_sha256']
    calls, _ = _wire_schedule(image, row)
    ranks, inputs = row['ranks'], len(row['input_limbs'])
    _check_upload_fanout(calls, ranks, inputs)
    terminal = 'hal.download_results' if row.get('output_spans') else 'hal.download_like_rank'
    assert calls[-1][0] == terminal and all(not name.startswith('hal.download') for name, _ in calls[:-1])
    return ranks * inputs


def _m2_compute_windows(calls, sites, ranks, transport, last_rescale):
    """Static fork/join witness, distinct from both prefetch and measured overlap."""
    clocks, deps, adds = {0: set()}, {}, [[] for _ in range(ranks)]
    c = None
    for pc, (op, a) in enumerate(calls):
        if op == 'hal.fence_join':
            dst, src, other = a
            clocks[dst] = clocks[src] | clocks[other]
            continue
        if op == 'hal.download_results':
            break
        assert op in ('hal.upload_rank', 'param.load_slot_async', 'hal.dispatch_range_async',
                      'hal.fill_rank', 'hal.copy_rank', *_COMMUNICATION), op
        wait, signal = a[-2:]
        deps[pc] = clocks[wait]  # reusable slots: snapshot before publishing
        clocks[signal] = deps[pc] | {pc}
        if op in _COMMUNICATION and a[0] == last_rescale:
            c = pc  # the last rescale communication, not a final result submission
        if op == 'hal.dispatch_range_async':
            for rank, _, kernel in sites[a[0]:a[0]+a[1]]:
                if kernel.startswith('hefra_poly_add_'):
                    adds[rank].append(pc)
    # U and C must be unordered, then both feed the final sum B. Staging
    # may block on the host, so only U submitted before C counts there.
    assert c is not None
    witnesses = []
    for rank, commands in enumerate(adds):
        assert len(commands) == 2 * (_M2_ADD_STEPS + 1)  # chain + final sum, two CT components
        b = commands[-1]
        if any(c not in deps[u] and u not in deps[c] and {u, c} <= deps[b]
               and (transport == 'p2p' or u < c) for u in commands[:-2]):
            witnesses.append(rank)
    return witnesses


def _m2_overlap_proof(plan, calls, sites, ranks, copy_queue=1):
    """Witness on each rank: Q0 reads A, Q1 loads B with no edge from that
    dispatch and no intervening host wait, then Q0 actually consumes B.
    Merely declaring the async import or preloading two slabs does not pass.
    """
    slabs = plan['param_index']['entries']
    assert len(slabs) > 1 and all(p['scope'] == 'raw' and 'dtype' not in p for p in slabs)
    assert len(plan['metadata']['resources']['slot_bytes']) == 2
    # Fences are reusable integer *slots*: snapshot provenance before writing
    # the signal. Joins merge clocks without blocking. Await/download and the
    # potentially blocking staged collective end the window conservatively.
    clocks, resident, readers, candidates = {0: set()}, {}, {}, set()
    last_read = {}
    witnesses, consumed = set(), set()
    for pc, (op, a) in enumerate(calls):
        if op == 'hal.fence_join':
            dst, src, other = a
            clocks[dst] = clocks[src] | clocks[other]
        elif op in ('param.load_slot_async', 'param.load_slot_async_on'):
            if ranks == 1:
                assert op == 'param.load_slot_async_on'
                rank, ordinal, slot, q, wait, signal = a
                assert q == copy_queue
            else:
                assert op == 'param.load_slot_async'
                rank, ordinal, slot, wait, signal = a
            assert 0 <= ordinal < len(slabs) and slot in (0, 1) and signal
            if (rank, slot) in last_read:
                assert last_read[rank, slot] in clocks[wait], 'slab overwritten before its last reader finished'
            if rank in readers:
                before, used = readers[rank]
                if before not in clocks[wait] and any(s != slot and p != ordinal for s, p in used):
                    candidates.add(pc)
            resident[rank, slot] = ordinal, pc
            clocks[signal] = clocks[wait] | {pc}
        elif op == 'hal.dispatch_range_async':
            start, nsite, wait, signal = a
            assert nsite > 0 and 0 <= start < start+nsite <= len(sites)
            reads = {}
            for rank, slots, _ in sites[start:start+nsite]:
                for slot in slots:
                    ordinal, load = resident[rank, slot]
                    assert load in clocks[wait], 'compute not gated on the load of its current slab'
                    consumed.add(ordinal)
                    last_read[rank, slot] = pc
                    if load in candidates:
                        witnesses.add(rank)
                    reads.setdefault(rank, set()).add((slot, ordinal))
            readers.update((rank, (pc, used)) for rank, used in reads.items())
            clocks[signal] = clocks[wait] | {pc}
        else:
            assert op in ('hal.upload_rank', 'hal.download_like_rank', 'hal.download_results', 'hal.fill_rank',
                          'hal.copy_rank', *_COMMUNICATION, 'hal.fence_await'), op
            readers.clear()
            if op not in ('hal.fence_await', 'hal.download_like_rank', 'hal.download_results'):
                wait, signal = a[-2:]
                clocks[signal] = clocks[wait] | {pc}
    assert witnesses == set(range(ranks)), ('no independent prefetch during a slab reader', witnesses)
    assert consumed == set(range(len(slabs)))
    return len(slabs)


@dataclass(frozen=True, slots=True)
class _Collective:
    op: int
    root: int
    limbs: int
    n: int
    bindings: tuple
    q: int = 0
    contributors: int = 0


@dataclass(frozen=True, slots=True)
class _Transfer:
    src: int
    dst: int
    src_resource: int
    dst_resource: int
    src_offset: int
    dst_offset: int
    length: int
    op = 5


def _decode_hcg(table, count, row):
    """Decode the shared ordinal space, including implicit legacy byte extents."""
    ranks, roots = row['ranks'], row['root_bytes']
    width = array(_WORD[row['residue_format']][0]).itemsize
    magic, version, flags, groups = struct.unpack_from('<4sIII', table)
    assert (magic, flags, groups) == (b'HCG1', 0, count) and 0 < count <= 16384 and ranks > 1

    def span(resource, offset, size):
        assert resource in (0, 1) and offset % width == size % width == 0
        assert offset + size <= roots[resource] and (size or resource == offset == 0)

    records, pos = [], 16
    for _ in range(count):
        op, = struct.unpack_from('<I', table, pos)
        if op == 5:
            _, src, dst, sr, dr, reserved, soff, doff, size = struct.unpack_from('<6I3Q', table, pos)
            assert src < ranks and dst < ranks and src != dst and reserved == 0 and size > 0
            span(sr, soff, size)
            span(dr, doff, size)
            records.append(_Transfer(src, dst, sr, dr, soff, doff, size))
            pos += 48
            continue
        op, root, limbs, reserved, n = struct.unpack_from('<4IQ', table, pos)
        assert limbs and n == row['N'] and not reserved
        pos += 24
        q = contributors = 0
        if op == 6:  # P2P ReduceScatterMod: cyclic Q, replicated P, two components
            q, root = root, 0
            contributors, = struct.unpack_from('<Q', table, pos)
            assert row['transport'] == 2 and 0 < q < limbs and 0 < contributors < 1 << ranks
            pos += 8
        else:
            assert op in (1, 2, 3, 4) and root < ranks and (op in (1, 4) or not root)
        if op in (3, 6):
            pos += 8 * limbs
        payload = limbs * n * width
        bindings = []
        for rank in range(ranks):
            sr, dr, soff, doff = struct.unpack_from('<IIQQ', table, pos)
            send = payload if op != 1 or rank == root else 0
            recv = ranks * payload if op == 2 else payload
            if op == 4:
                send = len(range(rank, limbs, ranks)) * n * width
                recv = payload if rank == root else 0
            elif op == 6:
                send = 2 * payload if contributors & (1 << rank) else 0
                local = len(range(rank, q, ranks))
                recv = 2 * (local + limbs - q) * n * width if local else 0
            span(sr, soff, send)
            span(dr, doff, recv)
            bindings.append((sr, dr, soff, doff))
            pos += 24
        records.append(_Collective(op, root, limbs, n, tuple(bindings), q, contributors))
    assert pos == len(table) and version == 1 + any(r.op in (5, 6) for r in records)
    return records


def _check_communication_calls(records, calls):
    actual = [(name, a[0]) for name, a in calls if name in _COMMUNICATION]
    assert actual == [('hal.transfer_async' if r.op == 5 else 'hal.collective_async', i)
                      for i, r in enumerate(records)]


def _plan_hcg(plan, table, row, calls):
    count = plan['collective_groups']
    if count:
        records = _decode_hcg(table, count, row)
        transfers = sum(r.op == 5 for r in records)
        scatters = sum(r.op == 6 for r in records)
        assert (plan['collective_format'], plan['collective_version'], plan['transfer_count'],
                plan['reduce_scatter_count']) == ('HCG1', 1 + bool(transfers or scatters), transfers, scatters)
    else:
        assert table is None and 'collective_table_id' not in plan['metadata']
        assert plan['collective_format'] is plan['collective_version'] is None
        assert plan['transfer_count'] == plan['reduce_scatter_count'] == 0
        records = []
    _check_communication_calls(records, calls)
    return records


def _communication_bytes(records, row):
    """Per-invocation Session counters, including op 5 but not rank-local HAL copies."""
    ranks = row['ranks']
    width = array(_WORD[row['residue_format']][0]).itemsize
    p2p = d2h = h2d = 0
    for r in records:
        if r.op == 5:
            p2p += r.length
            d2h += r.length
            h2d += r.length
        elif r.op == 6:
            for dst in range(min(r.q, ranks)):
                sources = (r.contributors & ~(1 << dst)).bit_count()
                local = len(range(dst, r.q, ranks)) + r.limbs - r.q
                p2p += sources * 2 * local * r.n * width
        elif r.op == 4:
            # Staging includes the root's own rows; P2P counts only remote rows.
            p2p += (r.limbs - len(range(r.root, r.limbs, ranks))) * r.n * width
            d2h += r.limbs * r.n * width
            h2d += r.limbs * r.n * width
        else:
            payload = r.limbs * r.n * width
            sends = 1 if r.op == 1 else ranks
            p2p += sends * (ranks - 1) * payload
            d2h += sends * payload
            h2d += (ranks if r.op != 2 else ranks * ranks) * payload
    return dict(collective_p2p_bytes=p2p if row['transport'] == 2 else 0,
                collective_d2h_bytes=d2h if row['transport'] == 1 else 0,
                collective_h2d_bytes=h2d if row['transport'] == 1 else 0)


def _communication_breakdown(records, row):
    names = {1: 'broadcast', 2: 'all_gather', 3: 'all_reduce_mod', 4: 'gather_limbs',
             5: 'transfer', 6: 'reduce_scatter_mod'}
    by_op = {}
    for record in records:
        by_op.setdefault(names[record.op], []).append(record)
    return {name: dict(calls=len(batch), **_communication_bytes(batch, row)) for name, batch in by_op.items()}


def _result_prefix(records, row, layouts):
    """Strip only the exact ordered suffix that materializes public results."""
    ranks = row['ranks']
    if ranks == 1:
        assert not records
        return []
    width = array(_WORD[row['residue_format']][0]).itemsize
    outputs = list(zip(layouts, row['output_spans'], strict=True))
    prefix = len(records) - sum(2 if layout.limbs > 1 else int(span['rank'] != 0) for layout, span in outputs)
    assert prefix >= 0 and all(r.op != 4 for r in records[:prefix])
    suffix = iter(records[prefix:])
    for layout, span in outputs:
        owner, offset = span['rank'], int(span['offset'])
        if layout.limbs == 1:
            if owner:
                # Both components are contiguous on rank zero; exactly one transfer.
                r = next(suffix)
                assert r.op == 5 and r == _Transfer(0, owner, 0, 0, r.src_offset, offset, layout.words * width)
            continue
        for component in range(2):
            r = next(suffix)
            assert r.op == 4 and (r.root, r.limbs, r.n) == (owner, layout.limbs, layout.degree)
            if not component:
                base = r.bindings[0][2]  # rank zero always sends
            src = base + component * (layout.shard_words // 2) * width
            dst = offset + component * r.limbs * r.n * width
            for rank, binding in enumerate(r.bindings):
                assert binding == (0, 0, src if rank < r.limbs else 0, dst if rank == owner else 0)
    return records[:prefix]


def _m2_collectives(table, count, row, layouts):
    """Compatibility helper for the synchronous host-buffer handoff."""
    return [r.op for r in _result_prefix(_decode_hcg(table, count, row), row, layouts)]


def _check_arithmetic(prefix, row, descriptors, order, calls):
    """Audit the small straight-line fixtures using actual inference launches.

    Each rank's rescale kernels visit nonincreasing Q levels; a rank with an
    empty shard drops out. The KS payload instead contains both Q||P components.
    """
    ranks, n = row['ranks'], row['N']
    width = array(_WORD[row['residue_format']][0]).itemsize
    rescales = [[] for _ in range(ranks)]
    mod_up, inner = Counter(), Counter()
    for name, args in calls:
        if name != 'hal.dispatch_range_async':
            continue
        start, count = args[:2]
        assert 0 <= start < start + count <= len(order)
        for i in order[start:start+count]:
            d = descriptors[i]
            assert not d.flags & 1
            rows, = struct.unpack_from('<I', d.record, 20)  # grid.y
            if d.name.startswith('hefra_rescale_'):
                assert d.nconst == 2 and d.flags & 2
                degree, drop = struct.unpack_from('<2Q', d.record, len(d.record)-16)
                assert degree == n and drop == (2 if row['residue_format'] == U32 else 1)
                resource, _, base = struct.unpack_from('<IIQ', d.record, 56)  # kept source rows
                assert resource == 0
                rescales[d.rank].append((rows, drop, base))
            elif d.name.startswith('hefra_mod_up_'):
                mod_up[d.rank, rows] += 1
            elif d.name.startswith('hefra_key_switch_inner_'):
                inner[d.rank, rows] += 1

    # A local dropped limb needs no cross-rank communication. Count only
    # the live destinations, never a full broadcast to an empty shard.
    broadcasts, dropped, levels = Counter(), Counter(), []
    for i, (_, drop, base) in enumerate(rescales[0]):
        live = [lane[i] for lane in rescales if i < len(lane)]
        limbs = sum(rows for rows, _, _ in live)
        assert live == [(len(range(r, limbs, ranks)), drop, base) for r in range(min(limbs, ranks))]
        levels.append(limbs)
        for k in range(limbs, limbs + drop):
            src, offset = k % ranks, base + (k // ranks) * n * width
            if limbs >= ranks:
                broadcasts[src, offset] += 1
            else:
                dropped.update((src, dst, offset) for dst in range(limbs) if dst != src)
    assert levels and all(len(lane) == sum(r < limbs for limbs in levels) for r, lane in enumerate(rescales))
    assert Counter((r.root, r.bindings[r.root][2]) for r in prefix if r.op == 1 and r.limbs == 1) == broadcasts
    transfers = Counter((r.src, r.dst, r.src_offset) for r in prefix if r.op == 5)
    assert dropped <= transfers, 'missing rescale transfer or incorrect dropped-row offset'

    # One AllGather per nonlocal source OR direct remote digit rows. A fully
    # local digit partition needs neither. Verify the digit owners independently
    # against both ModUp and KeySwitchInner, not a hard-coded all-rank set.
    expected, digit_transfers, gather = Counter(), Counter(), None
    for r in prefix:
        if r.op == 5:
            assert (r.src_resource, r.dst_resource, r.length) == (0, 1, n * width)
        elif r.op == 2:
            assert gather is None and all(b[:2] == (0, 1) for b in r.bindings)
            gather = r
        elif r.op in (3, 6) or r.op == 1 and r.limbs > 1:
            extended, rem = divmod(r.limbs, 1 if r.op == 6 else 2)
            q = extended - row['special_limbs']
            assert not rem and q > 0
            owners, remote = set(), Counter()
            for digit, indices in enumerate(row['digit_rows']):
                active = [k for k in indices if k < q]
                if active:
                    owner = digit % ranks
                    owners.add(owner)
                    expected[owner, extended] += 1
                    remote.update((k % ranks, owner) for k in active if k % ranks != owner)
            if len(owners) == 1:
                assert (r.op, r.root) == (1, min(owners))
            elif row['transport'] == 2:
                assert (r.op, r.q, r.contributors) == (6, q, sum(1 << rank for rank in owners))
            else:
                assert r.op == 3
            if gather is None:
                digit_transfers.update(remote)
            else:
                assert remote and gather.limbs == (q + ranks - 1) // ranks
                gather = None
    assert gather is None and mod_up == inner == expected
    assert Counter((src, dst) for src, dst, _ in (transfers - dropped).elements()) == digit_transfers
    if 'digit_rows' in row:
        assert expected and any(r.op in (3, 6) for r in prefix)
    return levels


def _m2_variant(root, work, args, fixture, sm, ranks, transport, name, *, copy_queue=None, ir_dump_dir=None,
                residency='streaming', bootstrap_switches=None):
    from hefra.stage2 import compile_stage2_cuda, inspect_bundle
    s1, options, mounts, row = fixture
    out = root / name
    out.mkdir()
    bundle, store = out / 'program.hefra', out / 'params'
    overlap = row['suite'] == 'async_overlap'
    target = _m2_target(work, sm, ranks, transport)
    compile_stage2_cuda(s1, bundle, hw_query=target, async_queues=True, pack_slabs=row['suite'] != 'm2_params',
                        slot_bytes=128 if overlap else None, cache_dir=args.cache_dir or work / 'cache',
                        kernel_dir=os.environ.get('HEFRA_CUDA_KERNEL_DIR', ROOT / 'runtime/cuda'),
                        fuse_pointwise_nvptx=not args.no_fuse, param_store_dir=store, param_copy_queue=copy_queue,
                        ir_dump_dir=ir_dump_dir, parameter_residency=residency,
                        num_slots=2 if residency == 'auto' else None, **options)
    record = _publish_wire(root, bundle, store, mounts, row['residue_format'])
    assert (record['ranks'], record['target_sm'], record['transport']) == (
        ranks, sm, {None: 0, 'host_staged': 1, 'p2p': 2}[transport])
    # Pin the actual VM signature, transfer calls and ordered collective submissions.
    record.update(row, name=name)
    layouts = _output_layouts(record)
    report = inspect_bundle(bundle)
    plan, = report['plans'].values()
    image = bundle.read_bytes()
    sections = {r['id']: image[r['offset']:r['offset'] + r['length']] for r in report['toc']}
    meta = plan['metadata']
    if row['suite'] in ('bootstrap', 'bootstrap_fft'):
        assert plan['vm_format'] == 'HVM1' and meta['numerical_status'] == 'Unknown'
    assert record['output_spans'] == meta['resources'].get('output_spans', [])
    uploads = ranks * len(row['inputs'])
    views = [(_WORD[row['residue_format']][1], layout.words) for layout in layouts]
    calls = list(_m2_calls(sections[meta['vm_code_id']], sections[meta['imports_id']],
                           outputs=views if record['output_spans'] else None, input_count=uploads))
    _check_upload_fanout(calls, ranks, len(row['inputs']))
    downloads = [(op, a) for op, a in calls if op.startswith('hal.download')]
    if record['output_spans']:
        assert downloads == [('hal.download_results', (1,))] and calls[-1] == downloads[0]
    else:
        assert len(downloads) == 1 and downloads[0][0] == 'hal.download_like_rank'
    records = _plan_hcg(plan, sections.get(meta.get('collective_table_id')), record, calls)
    record['transfer_count'] = sum(r.op == 5 for r in records)
    prefix = _result_prefix(records, record, layouts)
    _, descriptors, order = _async_hds(sections[meta['dispatch_table_id']], ranks)
    sites = _m2_sites(descriptors, order)
    assert len(sites) == plan['dispatch_sites']
    if row['suite'] in ('bootstrap', 'bootstrap_fft'):
        # These fixtures raise Q and share digit decompositions, unlike the
        # monotonically decreasing, unhoisted M2 graphs in _check_arithmetic.
        assert bootstrap_switches
        expected = Counter((d % ranks, rows) for rows, digits in bootstrap_switches for d in digits)
        actual = Counter()
        for op, a in calls:
            if op == 'hal.dispatch_range_async':
                for i in order[a[0]:a[0]+a[1]]:
                    desc = descriptors[i]
                    if desc.name.startswith('hefra_key_switch_inner_'):
                        rows, = struct.unpack_from('<I', desc.record, 20)  # grid.y
                        actual[desc.rank, rows] += 1
        assert actual == expected, ('incorrect bootstrap digit owners', actual, expected)
        if ranks > 1:
            reductions = Counter()
            for rows, digits in bootstrap_switches:
                owners = {d % ranks for d in digits}
                if len(owners) == 1:
                    reductions[1, 2*rows, min(owners), 0] += 1
                elif transport == 'p2p':
                    reductions[6, rows, 0, sum(1 << r for r in owners)] += 1
                else:
                    reductions[3, 2*rows, 0, 0] += 1
            assert reductions == Counter((r.op, r.limbs, r.root, r.contributors) for r in prefix
                                         if r.op in (3, 6) or r.op == 1 and r.limbs > 1)
    elif ranks > 1 and row['suite'] != 'm2_params':
        levels = _check_arithmetic(prefix, record, descriptors, order, calls)
        if row['suite'] == 'm2_outputs':
            assert levels == [layouts[3].limbs] * 2 + [layouts[5].limbs] * 2
        else:
            assert set(levels) == {layouts[0].limbs}
    if overlap:
        record['slab_count'] = _m2_overlap_proof(plan, calls, sites, ranks, 1 if copy_queue is None else copy_queue)
    else:
        # These checks deliberately exclude final result materialization.
        load = 'param.load_slot_async_on' if ranks == 1 else 'param.load_slot_async'
        init = list(_m2_calls(sections[meta['vm_code_id']], sections[meta['imports_id']], initializer=True))
        init_loads = [a[:3] for op, a in init if op == load]
        infer_loads = [a[:3] for op, a in calls if op == load]
        if residency != 'streaming':
            record['parameter_residency'] = residency
            assert bool(infer_loads) == (residency == 'auto')
            assert len(set(init_loads)) == len(init_loads) > 0
            assert {p for _, p, _ in init_loads + infer_loads} == set(range(len(record['mounts'])))
            assert not {(r, s) for r, _, s in init_loads}.intersection((r, s) for r, _, s in infer_loads)
        else:
            assert not init_loads and infer_loads
        if row['suite'] == 'm2_params':
            entries = plan['param_index']['entries']
            assert all(e['scope'] == 'coeff' and e['content_id'] != sha256(bytes(64)).hexdigest() for e in entries)
            assert len({e['content_id'] for e in entries}) < len({(e['content_id'], e['scale_bits']) for e in entries})
            assert prefix and all(r.op == 1 and r.limbs == 1 for r in prefix)
            from test_stage2_multigpu import _vm_counts
            count, _ = _vm_counts(sections[meta['vm_code_id']], sections[meta['imports_id']])
            record['hvm1_instructions'] = count
            print(f'{name}: {count} HVM1 instructions, {len(entries)} typed mounts', flush=True)
        elif row['suite'] == 'm2_compute':
            assert len(levels) == 2 and all(r.op in (1, 5) for r in prefix)
            last = max(i for i, r in enumerate(prefix) if r.op == 5 or r.op == 1 and r.limbs == 1)
            windows = _m2_compute_windows(calls, sites, ranks, transport, last)
            record['compute_window_ranks'] = windows
            print(f'{name}: HVM1 permits independent add/broadcast on {len(windows)}/{ranks} ranks', flush=True)
    return record


def _publish_m2(root, work, args, manifest):
    from test_m1_gpu_golden import U32, U64
    fmts = {'both': (U64, U32), 'single': (U64,), 'dual': (U32,)}[args.catalogs]
    if args.wrong_sm == args.target_sm:
        raise ValueError('--wrong-sm must differ from --target-sm')
    sizes = args.m2_ranks or (2, 3)
    transports = args.m2_transports or _M2_TRANSPORTS
    manifest['wrong_sm'] = None  # explicitly skipped for single-SM toolchains
    variants = [('m2_01', dict(wide=max(sizes) > 3))]
    if args.m2_compute:
        variants.append(('m2_compute', dict(compute=True)))
    if args.m2_outputs:
        variants.append(('m2_outputs', dict(outputs=True)))
    for fmt in fmts:
        for prefix, options in variants:
            fixture = _m2_fixture(root, work, fmt, **options)
            if prefix == 'm2_outputs' and not (args.m2_ranks or args.m2_transports):
                name = f'{prefix}_{fmt.split("_")[1]}_1x'
                manifest['cases'].append(_m2_variant(root, work, args, fixture, args.target_sm, 1, None, name))
            for ranks in sizes:
                for transport in transports:
                    name = f'{prefix}_{fmt.split("_")[1]}_{ranks}x_{transport}'
                    row = _m2_variant(root, work, args, fixture, args.target_sm, ranks, transport, name)
                    manifest['cases'].append(row)
                    if args.m2_residency and prefix == 'm2_01':
                        for mode in ('resident', 'auto'):
                            manifest['cases'].append(_m2_variant(root, work, args, fixture, args.target_sm, ranks,
                                                                 transport, name + '_' + mode, residency=mode))
            if args.m2_residency and prefix == 'm2_01':
                for mode in ('resident', 'auto'):
                    manifest['cases'].append(_m2_variant(root, work, args, fixture, args.target_sm, 1, None,
                                                         f'{prefix}_{fmt}_1x_{mode}', residency=mode))
            if fmt == fmts[0] and prefix == 'm2_01' and args.wrong_sm is not None:
                manifest['wrong_sm'] = _m2_variant(root, work, args, fixture, args.wrong_sm,
                                                   sizes[0], transports[0], 'wrong_sm')
    if args.m2_u32_profiles:
        if U32 not in fmts:
            raise ValueError('--m2-u32-profiles requires the dual u32 catalog')
        for profile in _U32_PROFILES:
            fixture = _m2_fixture(root, work, U32, u32_profile=profile)
            for ranks, transport in [(1, None), *((r, t) for r in sizes for t in transports)]:
                name = f'u32_{profile}_{ranks}x' + (f'_{transport}' if transport else '')
                manifest['cases'].append(_m2_variant(root, work, args, fixture, args.target_sm, ranks, transport, name))
    if args.m2_params:
        if U64 not in fmts:
            raise ValueError('--m2-params requires the single-prime u64 catalog')
        fixture = _m2_fixture(root, work, U64, params=True)
        for ranks in sizes:
            for transport in transports:
                name = f'm2_params_u64_{ranks}x_{transport}'
                manifest['cases'].append(_m2_variant(root, work, args, fixture, args.target_sm, ranks, transport, name))
    if args.m2_ranks or args.m2_transports:
        return  # explicit topology matrix: do not require other devices or P2P
    fixture = _m2_fixture(root, work, fmts[0], overlap=True)
    for ranks, transport in ((1, None), (2, 'p2p')):
        manifest['cases'].append(_m2_variant(root, work, args, fixture, args.target_sm, ranks, transport,
                                             f'async_overlap_{ranks}x'))


def test_u32_profiles_cpu_oracle(tmp_path):
    import pytest
    if os.environ.get('HEFRA_TEST_NATIVE') != '1':
        pytest.skip('set HEFRA_TEST_NATIVE=1 for CPU AOT')
    for profile in _U32_PROFILES:
        _m2_fixture(tmp_path, tmp_path / 'compiler', U32, u32_profile=profile)


def test_m2_abi_and_fail_closed_compile(tmp_path):
    import os
    _abi_check()
    for ranks in (1, *_M2_RANKS):
        for limbs in (1, 2, 3, 4, 5, 8, 9, 10):  # empty ranks, partial last rank group, exact division
            layout = _ShardLayout(limbs, 8, ranks)
            logical = array('I', range(layout.words))
            parts = layout.split(logical)
            assert all(len(part) == layout.shard_words for part in parts)
            assert layout.join(parts) == logical
    if os.environ.get('HEFRA_TEST_NATIVE') != '1':
        return
    import pytest
    from hefra.stage2 import compile_stage2_cuda
    from test_m1_gpu_golden import U64
    s1 = tmp_path / 'model.s1'
    _m2_trace(s1, U64, overlap=True)
    mesh = _m2_target(tmp_path, 70, 2, 'p2p').read_text()
    for old, new, reason in [('transport = "p2p"', 'transport = "nccl"', '(?i)nccl'),
                             ('peer_access = true', 'peer_access = false', 'peer_access')]:
        assert old in mesh
        invalid, out = tmp_path / 'invalid.toml', tmp_path / 'invalid.hefra'
        invalid.write_text(mesh.replace(old, new, 1))
        with pytest.raises(ValueError, match=reason):
            compile_stage2_cuda(s1, out, hw_query=invalid)
        assert not out.exists(), 'rejected mesh must not publish a fallback plan'


def test_mixed_hcg_ordinals_and_bytes():
    import pytest
    row = dict(ranks=2, N=8, root_bytes=[512, 512], residue_format=U64, transport=2)
    # A one-row transfer, exact two-row reduction (including its moduli),
    # and a complete two-component transfer share a single ordinal space.
    send = struct.pack('<6I3Q', 5, 1, 0, 0, 1, 0, 64, 0, 64)
    reduce = struct.pack('<4I3Q', 3, 0, 2, 0, 8, 97, 113) + struct.pack('<IIQQ', 1, 1, 0, 128)*2
    result = struct.pack('<6I3Q', 5, 0, 1, 0, 0, 0, 128, 256, 128)
    table = struct.pack('<4sIII', b'HCG1', 2, 0, 3) + send + reduce + result
    records = _decode_hcg(table, 3, row)
    calls = [('hal.transfer_async', (0, 1, 2)), ('hal.collective_async', (1, 2, 1)),
             ('hal.transfer_async', (2, 1, 1))]
    _check_communication_calls(records, calls)
    with pytest.raises(AssertionError):
        _check_communication_calls(records, [(calls[1][0], calls[0][1]), (calls[0][0], calls[1][1]), calls[2]])
    with pytest.raises(AssertionError):
        _decode_hcg(struct.pack('<4sIII', b'HCG1', 1, 0, 3) + table[16:], 3, row)
    by_op = _communication_breakdown(records, row)
    assert by_op['transfer']['calls'] == sum(r.op == 5 for r in records)
    assert sum(counter['collective_p2p_bytes'] for counter in by_op.values()) == 448
    assert _communication_bytes(records, row) == dict(collective_p2p_bytes=448, collective_d2h_bytes=0,
                                                       collective_h2d_bytes=0)
    assert _communication_bytes(records, dict(row, transport=1)) == dict(
        collective_p2p_bytes=0, collective_d2h_bytes=448, collective_h2d_bytes=448)


def test_phase_upload_dependencies():
    import pytest
    upload = 'hal.upload_rank'
    prefix = [(upload, (0, 0, 0, 0, 1)), (upload, (0, 0, 8, 1, 1)),
              (upload, (1, 0, 0, 0, 2)), (upload, (1, 0, 8, 2, 2)), ('hal.fence_join', (1, 1, 2))]
    _check_upload_fanout(prefix, 2, 2)
    with pytest.raises(AssertionError, match='wrong rank'):
        _check_upload_fanout([*prefix[:2], (upload, (1, 0, 0, 1, 2)), *prefix[3:]], 2, 2)
    with pytest.raises(AssertionError, match='entry fence'):
        _check_upload_fanout(prefix[:-1], 2, 2)
    with pytest.raises(AssertionError):
        _check_upload_fanout([*prefix, ('param.load_slot_async', ()), prefix[0]], 2, 2)


def test_m2_wide_handoff_offline(tmp_path):
    import subprocess
    import pytest
    if os.environ.get('HEFRA_TEST_NATIVE') != '1':
        pytest.skip('set HEFRA_TEST_NATIVE=1 for offline AOT (no driver required)')
    from test_stage2_multigpu import _verify as verify_bundle
    root = tmp_path / 'pack'
    subprocess.run([sys.executable, str(SCRIPT), '--export-multigpu', str(root), '--target-sm', '80',
                    '--skip-wrong-sm', '--m2-ranks', '4', '8', '--m2-compute', '--m2-params', '--no-fuse'],
                   check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    manifest = json.loads((root / 'manifest.json').read_bytes())
    assert manifest['wrong_sm'] is None and (root / SCRIPT.name).read_bytes() == SCRIPT.read_bytes()
    rows = manifest['cases']
    expected = {(suite, fmt, ranks, t) for suite in ('m2', 'm2_compute') for fmt in (U32, U64)
                for ranks in (4, 8) for t in (1, 2)}
    expected.update(('m2_params', U64, ranks, t) for ranks in (4, 8) for t in (1, 2))
    assert len(rows) == len(expected)
    assert {(r['suite'], r['residue_format'], r['ranks'], r['transport']) for r in rows} == expected
    for row in rows:
        verify_bundle((root / row['bundle']).read_bytes(), row['residue_format'])
        assert row['logical_ranks'] == list(range(row['ranks'])) and row['output_limbs'] >= row['ranks']
        assert len(_m2_expected(root, row)) == 1  # complete view, CPU and Oracle byte-for-byte
        assert _phase_prefix(root, row) == row['ranks'] * len(row['inputs'])
        if row['suite'] == 'm2_params' and row['ranks'] == 8:
            assert 8192 < row['hvm1_instructions'] <= 262144
        if row['suite'] == 'm2_compute':
            assert len(row['inputs']) == 2 and row['compute_window_ranks'] == row['logical_ranks']


def test_m2_outputs_handoff_offline(tmp_path, monkeypatch):
    import pytest
    if os.environ.get('HEFRA_TEST_NATIVE') != '1':
        pytest.skip('set HEFRA_TEST_NATIVE=1 for offline AOT (no driver required)')
    from types import SimpleNamespace
    from test_stage2_multigpu import _verify as verify_bundle
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    root, work = tmp_path / 'export', tmp_path / 'work'
    root.mkdir()
    work.mkdir()
    args = SimpleNamespace(cache_dir=None, no_fuse=True)
    for fmt, levels in ((U64, [4, 4, 4, 3, 3, 2]), (U32, [7, 7, 7, 5, 5, 3])):
        fixture = _m2_fixture(root, work, fmt, outputs=True)
        for ranks in (1, *_M2_RANKS):
            for transport in ((None,) if ranks == 1 else _M2_TRANSPORTS):
                row = _m2_variant(root, work, args, fixture, 80, ranks, transport, f'{fmt}_{ranks}x_{transport}')
                verify_bundle((root / row['bundle']).read_bytes(), fmt)
                assert row['suite'] == 'm2_outputs' and row['N'] == 8 and row['output_limbs'] == levels
                assert row['logical_ranks'] == list(range(ranks))
                assert [s['rank'] for s in row['output_spans']] == [i % ranks for i in range(6)]
                assert _phase_prefix(root, row) == ranks * len(row['inputs'])
                results = _m2_expected(root, row)
                assert results[0].tobytes() == (root / row['inputs'][0]).read_bytes()
                assert [len(y) for y in results] == [2 * n * 8 for n in levels]


def test_m2_async_overlap_schedule_offline(tmp_path, monkeypatch):
    import os
    import pytest
    if os.environ.get('HEFRA_TEST_NATIVE') != '1':
        pytest.skip('set HEFRA_TEST_NATIVE=1 for offline AOT (no driver required)')
    from types import SimpleNamespace
    from test_m1_gpu_golden import U64
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    root, work = tmp_path / 'export', tmp_path / 'work'
    root.mkdir()
    work.mkdir()
    fixture = _m2_fixture(root, work, U64, overlap=True)
    args = SimpleNamespace(cache_dir=None, no_fuse=False)
    for ranks, transport, queue in ((1, None, None), (1, None, 2), (2, 'p2p', None)):
        row = _m2_variant(root, work, args, fixture, 80, ranks, transport, f'async_overlap_{ranks}x_{queue}',
                          copy_queue=queue, ir_dump_dir=work / 'ir' if queue == 2 else None)
        assert row['slab_count'] > 1
    from hefra.mlir import ir, create_context
    with create_context():
        for name in ('logical.stream', 'scheduled.stream', 'scheduled.hal'):
            text = (work / 'ir' / (name + '.mlir')).read_text()
            assert ir.Module.parse(text).operation.verify()


def _m2_gpu_env(gate):
    import os
    from pathlib import Path
    import pytest
    if os.environ.get(gate) != '1':
        pytest.skip(f'set {gate}=1 for hardware acceptance')
    assert os.environ.get('HEFRA_RUNTIME_LIB'), 'provide the standalone CUDA runtime via HEFRA_RUNTIME_LIB'
    return str(Path(os.environ['HEFRA_RUNTIME_LIB']).resolve(strict=True))


def test_m2_gpu_golden_single(tmp_path):
    from types import SimpleNamespace
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys
    lib = _m2_gpu_env('HEFRA_TEST_M2_GPU')
    from test_m1_gpu_golden import ROOT, TARGET, U64, _gpu
    sm, uuid = _gpu()
    root, work = tmp_path / 'export', tmp_path / 'work'
    root.mkdir()
    work.mkdir()
    args = SimpleNamespace(cache_dir=tmp_path / 'cache', no_fuse=False)
    fixture = _m2_fixture(root, work, U64, overlap=True)
    row = _m2_variant(root, work, args, fixture, sm, 1, None, 'async_overlap_1x')
    outputs = _m2_fixture(root, work, U64, outputs=True)
    multi = _m2_variant(root, work, args, outputs, sm, 1, None, 'm2_outputs_u64_1x')
    (root / 'manifest.json').write_text(json.dumps(dict(version=1, cases=[row, multi], target_sm=sm)))
    subprocess.run([sys.executable, '-IS', str(Path(__file__).resolve()), '--verify-exported', str(root),
                    '--runtime-lib', lib, '--repeat', '2'], check=True, env=dict(os.environ, PATH='', PYTHONPATH=''))
    for catalog in ('single', 'dual'):
        for bench in ('bsgs_conv_block', 'resnet20_stage', 'resnet20_staged'):
            result = subprocess.run([sys.executable, '-m', f'benchmarks.{bench}.run', '--small', '--backend', 'cuda',
                                     '--catalog', catalog, '--target', str(TARGET[sm]), '--cache-dir', str(args.cache_dir),
                                     '--runtime-lib', lib, '--cuda-uuids', uuid.hex()], cwd=ROOT, text=True,
                                    stdout=subprocess.PIPE, check=True)
            print(result.stdout)
            if bench == 'resnet20_staged':
                assert 'poly_top1_agreement=1/1' in result.stdout


def test_m2_gpu_golden_multigpu(tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys
    import pytest
    lib = _m2_gpu_env('HEFRA_TEST_M2_MULTIGPU')
    import json
    from test_m1_gpu_golden import U32, U64
    for sm in (70, 80):
        if os.environ.get('HEFRA_CUDA_ARCH') not in (None, str(sm)):
            continue
        try:
            _gpus(sm, 3)
        except RuntimeError as exc:
            if 'visible CUDA device(s) matching exact' not in str(exc):
                raise
        else:
            break
    else:
        pytest.skip('requires three visible devices of the same supported SM')
    script = str(Path(__file__).resolve())
    pack = str(tmp_path / 'handoff')
    subprocess.run([sys.executable, script, '--suite', 'm2', '--catalogs', 'both', '--export-multigpu', pack,
                    '--target-sm', str(sm), '--wrong-sm', str(150-sm), '--m2-outputs'], check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    result = tmp_path / 'report.json'
    phases = ['--phase-timing'] if hasattr(_library(lib), 'hefra_test_invoke_phased') else []
    subprocess.run([sys.executable, '-IS', script, '--verify-exported', pack, '--runtime-lib', lib,
                    '--repeat', '2', '--report-json', str(result), *phases], check=True,
                   env=dict(os.environ, PATH='', PYTHONPATH=''))
    report = json.loads(result.read_bytes())
    for suite in ('m2', 'm2_outputs'):
        expected = {(fmt, ranks, t) for fmt in (U64, U32) for ranks in (2, 3) for t in (1, 2)}
        if suite == 'm2_outputs':
            expected.update((fmt, 1, 0) for fmt in (U64, U32))
        assert {(r['residue_format'], r['rank_count'], r['transport']) for r in report['cases']
                if r['suite'] == suite} == expected
    for r in report['cases']:
        assert r['invocations_completed'] == 3
        assert len(r['steady_samples_ms']) == len(r['steady_end_to_end_samples_ms']) == 2
        assert 0 < r['steady_exec_ms'] < r['steady_end_to_end_ms'] == r['invoke_ms']
        assert 0 < r['execution_ns'] < r['end_to_end_ns'] == r['invocation_wall_ns']
        if phases:
            for name in ('upload', 'compute', 'download'):
                samples = r[name + '_samples_ms']
                assert len(samples) == 2 and 0 < median(samples) == r[name + '_ms']
    assert {r['name'] for r in report['cases'] if r['suite'] == 'async_overlap'} == {'async_overlap_1x', 'async_overlap_2x'}
    assert set(report['negatives']) == {'wrong_sm', 'digest', 'tamper', 'dup_uuid', 'bad_uuid', 'allowlist',
                                        'transfer_allowlist'}


def test_ckks_client_matches_oracle(tmp_path, monkeypatch):
    """Change only the Oracle's random tape; compare its arithmetic and wire bytes."""
    from hashlib import sha256, shake_256
    import json
    from pathlib import Path
    import struct
    import pytest
    from benchmarks._ckks_client import CkksClient, context_spec_dict
    from hefra.stage1.native import CryptoContext
    from oracle import ckks
    from oracle.crypto_context import CryptoContext as OracleContext
    from test_m0_golden import _catalog, _evk_blob, _flatten

    n, seed, nonce = 16, 9, 13
    def use_tape(labels, basis):
        def draws():
            for label in labels:
                for q in basis:
                    wanted, block = n, 0
                    while wanted:
                        data = shake_256(f'{label}:a:{q}:{block}'.encode()).digest(wanted * 8)
                        for x, in struct.iter_unpack('<Q', data):
                            if x < 2**64 - 2**64 % q:
                                yield (q,), x % q
                                wanted -= 1
                        block += 1
                for x in shake_256((label + ':e').encode()).digest(n):
                    yield (-1, 2), x % 3 - 1
        class Tape:
            def __init__(self, _):
                self.it = draws()
            def randrange(self, *bounds):
                expected, x = next(self.it)
                assert bounds == expected
                return x
        monkeypatch.setattr(ckks, 'Random', Tape)

    slots = (.125 + .375j, -.25, .5 - .25j, -.1875j, .4375)
    coeffs = tuple(x % 3 - 1 for x in shake_256(f'hefra:ckks:sk:v1:{seed}:{n}'.encode()).digest(n))
    for fmt, catalog, code in [('canonical_u64_le', 'single', 'Q'), ('canonical_u32_le', 'dual', 'I')]:
        _, q, p, levels, digits = _u32_fields('full32', n) if fmt == U32 else _catalog(fmt)
        ctx = OracleContext(n, q, p, levels, digits)
        native = CryptoContext(n, q, p, levels, digits, catalog, 'test-only-ternary')
        spec = context_spec_dict(native)
        assert spec == json.loads(json.dumps(spec))
        client = CkksClient(native if code == 'Q' else spec, fmt, seed=seed)
        assert tuple(client.sk) == coeffs
        sk = ckks.SecretKey(ctx, coeffs, 0)
        # Complex and zero-padded inputs, short and large CRT, Horner for 2
        # and 3 components. At the high scale u32 requires a true CRT lift.
        for basis, scale in [(q, 2.**48), (q[:1], 2.**20)]:
            use_tape([f'hefra:ckks:enc:v1:{seed}:{n}:{nonce}'], basis)
            ct = ckks.encrypt(slots, basis, scale, sk, ctx, nonce)
            words = client.encrypt(slots, basis, scale, nonce=nonce)
            assert words.typecode == code and words.tolist() == _flatten(ct.components)
            assert words != client.encrypt(slots, basis, scale, nonce=nonce+1)
            got = client.decrypt(words, basis, scale)
            assert max(abs(a-b) for a, b in zip(got, slots + (0,)*(n//2-len(slots)), strict=True)) < n / scale
            assert max(abs(a-b) for a, b in zip(got, ckks.decrypt(ct, sk, ctx), strict=True)) < 1e-12
            if basis == q:
                sq = ckks.mul(ct, ct)
                got = client.decrypt(_flatten(sq.components), basis, sq.scale, ncomp=3)
                assert max(abs(a-b) for a, b in zip(got, ckks.decrypt(sq, sk, ctx), strict=True)) < 1e-12

        records, expected = [], {}
        for kind, g in [('relin', None), ('rot', 5), ('rot', 13), ('conj', 2*n-1)]:
            labels = [f'hefra:ckks:evk:v1:{seed}:{n}:{kind}:{g}:{d}' for d in range(len(digits))]
            use_tape(labels, q + p)
            want = _evk_blob(ckks._evk_gen(sk, ctx, kind, g, seed), fmt)
            name = f'ks0.{kind}' + ('' if g is None else f'.{g}')
            assert client.evk_blob(kind, g) == want
            expected[name] = sha256(want).hexdigest()
            records.append(dict(key_name=name, kind=kind, galois_elt=g))

        cache = tmp_path / catalog
        ids, mounts = client.provision_evks(records, cache, workers=2)
        assert ids == expected and all(sha256(Path(path).read_bytes()).hexdigest() == digest
                                       for (_, digest), path in mounts.items())
        with monkeypatch.context() as m:
            def no_regeneration(*args):
                raise AssertionError('valid cache entry regenerated')
            m.setattr(client, '_evk_chunks', no_regeneration)
            assert client.provision_evks(records[:1], cache)[0]['ks0.relin'] == ids['ks0.relin']
        path = Path(mounts['evk', ids['ks0.relin']])
        path.write_bytes(bytes(path.stat().st_size))  # same length, wrong content
        client.provision_evks(records[:1], cache, expected_digests=ids)
        assert sha256(path.read_bytes()).hexdigest() == ids['ks0.relin']
        with pytest.raises(ValueError, match='digest mismatch'):
            client.provision_evks(records[:1], cache, expected_digests={'ks0.relin': '0'*64})
        client.close()


def _publish_wire(root, bundle, store, mount_paths, fmt):
    from benchmarks._single_track_driver import publish_wire
    return publish_wire(root, bundle, store, mount_paths, fmt)


def _publish(args, suites):
    # This is strictly a compiler-host path; direct script execution puts
    # tests/ (not the parent of benchmarks/) on sys.path.
    sys.path.insert(0, str(ROOT))
    from benchmarks._single_track_driver import empty_export_dir, finish_pack
    from importlib import import_module
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ.setdefault('HEFRA_CUDA_KERNEL_DIR', str(ROOT / 'runtime/cuda'))
    root = empty_export_dir(args.export_multigpu)
    manifest = dict(version=1, cases=[], target_sm=args.target_sm)
    with tempfile.TemporaryDirectory(prefix='hefra-publish-') as tmp:
        work = Path(tmp)
        if args.cache_dir is None:
            args.cache_dir = work / 'cache'
        cache = args.cache_dir.resolve()
        if cache == root or cache.is_relative_to(root):
            raise ValueError('keep the compiler cache outside the export directory')
        if 'm2' in suites:
            _publish_m2(root, work, args, manifest)
        modules = {'b1': 'bsgs_conv_block', 'b2': 'resnet20_stage', 'b3': 'resnet20_staged'}
        for suite in suites:
            if suite not in modules:
                continue
            benchmark = import_module('benchmarks.' + modules[suite] + '.run')
            if args.targets:
                targets = [stem for group in args.targets for stem in group.split(',')]
            elif args.target_sm == 80:
                targets = ['1x_a800_pcie']
            else:
                targets = ['1x_v100_pcie']
                for ranks in ((2, 3) if suite == 'b1' else (2,)):
                    targets.extend([f'{ranks}x_v100_pcie', f'{ranks}x_v100_pcie_staged'])
            for stem in targets:
                if not stem or Path(stem).name != stem:
                    raise ValueError('--targets expects TOML stems, not paths')
                target = (ROOT / 'targets' / (stem + '.toml')).resolve(strict=True)
                for catalog in (('single', 'dual') if args.catalogs == 'both' else (args.catalogs,)):
                    argv = ['--backend', 'cuda', '--target', str(target), '--catalog', catalog, '--cache-dir', str(cache)]
                    if args.small:
                        argv.append('--small')
                    if args.no_fuse:
                        argv.append('--no-fuse')
                    if benchmark.main(argv, publish=(root, manifest['cases'])):
                        raise RuntimeError(f'{suite}: export failed')
    finish_pack(root, manifest)
    print(f"Published {len(manifest['cases'])} cases to {root}")


def _main():
    if not __debug__:
        raise RuntimeError('do not disable verification assertions with -O')
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--export-multigpu', type=Path, metavar='DIR')
    mode.add_argument('--verify-exported', type=Path, metavar='DIR')
    p.add_argument('--suite', default='m2', help='m2, b1, b2, b3, comma-separated selection, or all')
    p.add_argument('--target-sm', type=int, choices=(70, 80), default=70)
    negative = p.add_mutually_exclusive_group()
    negative.add_argument('--wrong-sm', type=int, choices=(70, 80), default=80)
    negative.add_argument('--skip-wrong-sm', dest='wrong_sm', action='store_const', const=None,
                          help='omit only the wrong-SM rejection gate on single-SM compiler hosts')
    p.add_argument('--m2-ranks', nargs='+', type=int, choices=_M2_RANKS,
                   help='export just these M2 mesh sizes instead of the default 2/3 + prefetch cases')
    p.add_argument('--m2-transports', nargs='+', choices=_M2_TRANSPORTS,
                   help='export just these M2 transports (default both)')
    p.add_argument('--m2-params', action='store_true', help='also exercise typed aliases and nonlinear DSL (u64)')
    p.add_argument('--m2-residency', action='store_true', help='also check resident and two-slot mixed placement')
    p.add_argument('--m2-compute', action='store_true',
                   help='also export independent compute + rescale broadcasts at N=16384')
    p.add_argument('--m2-outputs', action='store_true',
                   help='also export six ordered ciphertexts at three levels, including a duplicate')
    p.add_argument('--m2-u32-profiles', action='store_true', help='also check 30/31/32-bit and wide-P-only KeySwitch')
    p.add_argument('--phase-timing', action='store_true',
                   help='verify again with a synchronized input boundary (requires a BUILD_TESTING runtime)')
    p.add_argument('--case', help='verify only this exact case name, without negative opens (for profiling)')
    p.add_argument('--repeat', type=int, default=1, help='checked steady invokes per Session after warmup (report median)')
    p.add_argument('--catalogs', choices=('single', 'dual', 'both'), default='both')
    p.add_argument('--targets', nargs='+', help='target TOML stems for benchmarks (space or comma separated)')
    p.add_argument('--small', action='store_true', help='use N=512 benchmark fixtures instead of full size')
    p.add_argument('--no-fuse', action='store_true')
    p.add_argument('--cache-dir', type=Path)
    p.add_argument('--runtime-lib', type=Path, default=os.getenv('HEFRA_RUNTIME_LIB'))
    p.add_argument('--evk-cache-dir', type=Path)
    p.add_argument('--report-json', type=Path)
    args = p.parse_args()
    m2_options = (args.m2_ranks or args.m2_transports or args.m2_compute or args.m2_params or args.m2_outputs
                  or args.m2_residency or args.m2_u32_profiles)
    if args.verify_exported:
        if m2_options:
            p.error('--m2-* options select cases at export time; use --case for verification')
        if not args.runtime_lib:
            p.error('provide --runtime-lib or HEFRA_RUNTIME_LIB')
        os.environ['PATH'] = ''
        if args.repeat < 1:
            p.error('--repeat must be positive')
        _verify(args.verify_exported, args.runtime_lib, args.evk_cache_dir, args.report_json, args.case, args.repeat,
                args.phase_timing)
    else:
        if args.case or args.repeat != 1 or args.phase_timing:
            p.error('--case, --repeat and --phase-timing require --verify-exported')
        known = ['m2', 'b1', 'b2', 'b3']
        suites = known if args.suite == 'all' else args.suite.split(',')
        if set(suites) - set(known) or len(suites) != len(set(suites)):
            p.error('expected a unique comma-separated selection of m2,b1,b2,b3, or all')
        if m2_options and 'm2' not in suites:
            p.error('--m2-* options require the m2 suite')
        for selection in (args.m2_ranks, args.m2_transports):
            if selection and len(set(selection)) != len(selection):
                p.error('expected unique ranks and transports')
        if 'm2' in suites and args.wrong_sm == args.target_sm:
            p.error('--wrong-sm must differ from --target-sm for m2')
        _publish(args, suites)


if __name__ == '__main__':
    _main()
