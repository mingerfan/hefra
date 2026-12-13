"""S3d golden handoff: publish on a compiler host, verify on a bare CUDA host.

    python tests/test_m2_multigpu_golden.py --export-multigpu DIR --suite all --target-sm 70 --wrong-sm 80
    python3 -IS DIR/test_m2_multigpu_golden.py --verify-exported DIR --runtime-lib LIB --report-json results.json

Opt-in sharded keyswitch and two-input compute/broadcast profiling packs:
    python tests/test_m2_multigpu_golden.py --export-multigpu DIR --target-sm 80 --skip-wrong-sm --m2-ranks 8 --m2-compute --no-fuse
    python3 -IS DIR/test_m2_multigpu_golden.py --verify-exported DIR --runtime-lib LIB --case m2_compute_u64_8x_p2p

DIR (including the CKKS client for benchmark packs) and LIB must be trusted
publisher inputs. No compiler, site-packages, or other source files are used
by the verifier. Each session is opened once with one warmup and --repeat
checked steady invocations (default 1). JSON includes samples and the median.
Export with --phase-timing to also run a separate diagnostic Session with
synchronous upload, compute and download boundaries. Never deploy that bundle.
"""
import argparse
from array import array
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

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parent.parent
U32, U64 = 'canonical_u32_le', 'canonical_u64_le'
_WORD = {U32: ('I', 7), U64: ('Q', 2)}  # array typecode, HefraHostDType
_M2_RANKS = (2, 3, 4, 8)
_M2_TRANSPORTS = ('p2p', 'host_staged')
_M2_ADD_STEPS = 8

# Caller approvals, not parsed imports and not supplied by the manifest.
CUDA_ASYNC_BUILTINS = ('hal.upload_rank', 'hal.download_like_rank', 'hal.fill_rank', 'hal.copy_rank',
                       'hal.fence_join', 'hal.fence_await', 'param.load_slot_async', 'param.load_slot_async_on',
                       'hal.dispatch_async', 'hal.dispatch_range_async')
MULTIGPU_BUILTINS = (*CUDA_ASYNC_BUILTINS, 'hal.collective_async')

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
        ('session_inspect_full', _Status, [H, P(_Inspection)]), ('session_destroy', None, [H]),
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
        # The single-rank HDS1 v3 emitter has no explicit plan domain.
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
def _opened(lib, root, row, uuids, mount_paths, fault=None):
    """A negative gate changes just ONE input to the actual C open call."""
    data = _pack_path(root, row['bundle']).read_bytes()
    digest = bytes.fromhex(row['bundle_sha256'])
    assert sha256(data).digest() == digest, f"corrupted handoff: {row['bundle']}"
    allow = MULTIGPU_BUILTINS if len(uuids) > 1 else CUDA_ASYNC_BUILTINS
    uuids = list(uuids)
    if fault == 'tamper':
        data = data[:-1] + bytes([data[-1] ^ 1])
    elif fault == 'digest':
        digest = bytes([digest[0] ^ 1]) + digest[1:]
    elif fault == 'dup_uuid':
        uuids[1] = uuids[0]
    elif fault == 'bad_uuid':
        uuids[0] = bytes(b ^ 255 for b in uuids[0])
    elif fault == 'allowlist':
        allow = CUDA_ASYNC_BUILTINS  # omit ONLY hal.collective_async
    opts, session = _options(root, row, uuids, digest, allow, mount_paths), H()
    try:
        st = lib.hefra_session_open(_ptr(data), len(data), ct.byref(opts), ct.byref(session))
        if fault:
            reason = {'tamper': b'hash mismatch', 'digest': b'SHA-256', 'dup_uuid': b'duplicate rank UUID',
                      'bad_uuid': b'UUID is not visible', 'allowlist': b'unauthorized', 'wrong_sm': b'SM mismatch'}[fault]
            assert st.code and not session and reason in st.message, (fault, st.code, st.message)
            print(f'PASS {fault}: open rejected ({st.message.decode()})', flush=True)
        else:
            _check(st, 'open ' + row['bundle'])
            assert session
        yield session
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
    return s


def _check_view(v, tag, count, width):
    assert v.struct_size == ct.sizeof(_View) and v.data and v.rank == 1 and v.dtype == tag
    assert v.byte_length == count * width and v.shape[0] == count


_TRAFFIC = ('h2d_bytes', 'd2h_bytes', 'collective_p2p_bytes', 'collective_d2h_bytes', 'collective_h2d_bytes')
_PHASES = ('upload', 'compute', 'download')


def _run_session(lib, root, row, uuids, inputs, *, repeat, expected=None, mount_paths=None):
    # Keep the unmodified end-to-end measurement independent of the two
    # additional synchronization points in the optional diagnostic run.
    actual, stats = _measure(lib, root, row, uuids, inputs, repeat, expected, mount_paths, split=False)
    stats['invoke_ms'] = stats['steady_exec_ms']
    if 'phase_bundle' in row:
        profile = dict(row, bundle=row['phase_bundle'], bundle_sha256=row['phase_sha256'])
        _, measured = _measure(lib, root, profile, uuids, inputs, repeat, actual, mount_paths, split=True)
        for key in ('steady_bytes', 'dispatch_submissions', 'parameter_loads', 'file_bytes_read'):
            assert measured[key] == stats[key], (key, measured[key], stats[key])
        for phase in _PHASES:
            for suffix in ('_ms', '_samples_ms'):
                stats[phase + suffix] = measured[phase + suffix]
    return actual, stats


def _check_phase(phase, before, after, input_bytes, output_bytes):
    assert after.invocation_wall_ns > before.invocation_wall_ns
    d2h = (after.d2h_bytes - before.d2h_bytes) - (after.collective_d2h_bytes - before.collective_d2h_bytes)
    assert d2h == (output_bytes if phase == 'download' else 0)
    if phase == 'compute':
        assert after.dispatch_submissions > before.dispatch_submissions
        return  # includes param/EVK uploads and all collective transports
    assert after.h2d_bytes - before.h2d_bytes == (input_bytes if phase == 'upload' else 0)
    for key in ('dispatch_submissions', 'parameter_loads', *_TRAFFIC[2:]):
        assert getattr(after, key) == getattr(before, key), (phase, key)


def _measure(lib, root, row, uuids, inputs, repeat, expected, mount_paths, *, split):
    """Return (logical output residue array, post-close counters + steady invoke metrics).

    `inputs` and optional `expected` are unpadded logical word arrays. Inputs
    are packed argument-first, then rank; only the optional template is shared.
    """
    code, tag = _WORD[row['residue_format']]
    width = array(code).itemsize
    layout = _ShardLayout(row['output_limbs'], row['N'], row['ranks'])
    assert len(inputs) == len(row['input_limbs']) and inputs
    vectors = []
    for v, limbs in zip(inputs, row['input_limbs']):
        assert v.typecode == code
        vectors.extend(_ShardLayout(limbs, layout.degree, layout.ranks).split(v))
    input_bytes = sum(len(v)*width for v in vectors)
    if all(len(v) != layout.shard_words for v in vectors):
        vectors.append(array(code, [0]) * layout.shard_words)
    assert len(vectors) <= 64 and max(len(v) * width for v in vectors) <= 64 << 20
    refs, out = (H * len(vectors))(), (H * layout.ranks)()
    args = _Args(ref_args=refs, num_ref_args=len(refs), ref_rets=out, num_ref_rets=len(out))
    with _opened(lib, root, row, uuids, mount_paths or {}) as session:
        previous = _inspect(lib, session, row, 0)
        try:
            for i, v in enumerate(vectors):
                view = _View()
                refs[i] = lib.hefra_vm_alloc_host_view(tag, 1, ct.byref(I64(len(v))), ct.byref(view))
                assert refs[i] and view.writable
                _check_view(view, tag, len(v), width)
                ct.memmove(view.data, v.buffer_info()[0], view.byte_length)
            reference, samples = expected, []
            phases = {k: [] for k in _PHASES} if split else {}
            if split:
                calls = [(1, _Args(ref_args=refs, num_ref_args=len(refs))), (2, _Args()), (3, args)]
            else:
                calls = [(row['export_ordinal'], args)]
            for n in range(1, repeat+2):
                before = previous
                for j, (ordinal, arguments) in enumerate(calls, 1):
                    _check(lib.hefra_session_invoke(session, ordinal, ct.byref(arguments)), 'invoke ' + row['bundle'])
                    after = _inspect(lib, session, row, (n-1)*len(calls) + j)
                    if split:
                        phase = _PHASES[j-1]
                        _check_phase(phase, before, after, input_bytes, layout.shard_words*layout.ranks*width)
                        if n > 1:
                            phases[phase].append((after.invocation_wall_ns - before.invocation_wall_ns) / 1e6)
                        before = after
                parts = []
                for i, handle in enumerate(out):
                    view = _View()
                    assert handle and lib.hefra_vm_inspect_host_view(handle, ct.byref(view))
                    _check_view(view, tag, layout.shard_words, width)
                    parts.append(array(code, ct.string_at(view.data, view.byte_length)))
                    lib.hefra_vm_ref_release(handle)
                    out[i] = None
                actual = layout.join(parts)
                if reference is None:
                    reference = actual  # CKKS: identical ciphertext on the repeat; decrypt/check below
                else:
                    assert actual == reference, (row['bundle'], n, 'logical ciphertext mismatch')
                steady_ms = (after.invocation_wall_ns - previous.invocation_wall_ns) / 1e6
                traffic = {k: getattr(after, k) - getattr(previous, k) for k in _TRAFFIC}
                assert steady_ms > 0 and min(traffic['h2d_bytes'], traffic['d2h_bytes']) > 0
                if n > 1:  # exclude the first invocation and Session creation
                    samples.append(steady_ms)
                assert after.dispatch_submissions > previous.dispatch_submissions
                if row.get('suite') == 'async_overlap':
                    assert after.parameter_loads - previous.parameter_loads >= row['slab_count'] > 1
                for key, transport in [('collective_p2p_bytes', 2), ('collective_d2h_bytes', 1),
                                       ('collective_h2d_bytes', 1)]:
                    if after.transport != transport:
                        assert traffic[key] == 0, (row['bundle'], key, traffic[key])
                    elif row.get('suite') in ('m2', 'm2_compute', 'b1', 'b2', 'b3') and after.rank_count > 1:
                        assert traffic[key] > 0, (row['bundle'], key, traffic[key])
                previous = after
        finally:
            for handle in (*out, *refs):
                if handle:
                    lib.hefra_vm_ref_release(handle)
        _check(lib.hefra_session_close(session), 'close')
        closed = _inspect(lib, session, row, (repeat+1)*len(calls), closed=True)
    stats = {k: getattr(closed, k) for k, _ in closed._fields_}
    stats.update(steady_exec_ms=median(samples), steady_samples_ms=samples, steady_bytes=traffic)
    for name, values in phases.items():
        stats[name + '_ms'] = median(values)
        stats[name + '_samples_ms'] = values
    return actual, stats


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
          f"{stats['steady_exec_ms']:14.3f} {stats['reserved_vram_bytes']:14d} {traffic}  {comparison}", flush=True)
    if 'compute_ms' in stats:
        print('  independent phases: ' + '  '.join(f'{k}={stats[k]:.3f}' for k in
              ('upload_ms', 'compute_ms', 'download_ms')), flush=True)


def _benchmark_verify(root, row, lib, runtime_lib, cache, ckks, repeat):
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
                                         [encrypted], mount_paths=paths, repeat=repeat)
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
                   reserved_vram_bytes=max(s['reserved_vram_bytes'] for s in results),
                   steady_bytes={k: sum(s['steady_bytes'][k] for s in results) for k in _TRAFFIC})
    summary['invoke_ms'] = summary['steady_exec_ms']
    if 'compute_ms' in results[0]:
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
              f"steady_exec_ms={summary['steady_exec_ms']:.3f} reserved_vram_bytes={summary['reserved_vram_bytes']} "
              f"steady_bytes={summary['steady_bytes']}", flush=True)
    return summary


def _verify(root, runtime_lib, evk_cache_dir=None, report_json=None, case=None, repeat=1):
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
    lib = _library(runtime_lib)
    report = dict(version=1, cases=[], negatives=[])
    print('Case                         Target                 Ranks Transport   Catalog          '
          ' steady_exec_ms  reserved_VRAM_B        H2D_B        D2H_B    col_P2P_B    col_D2H_B    col_H2D_B  error')
    with tempfile.TemporaryDirectory(prefix='hefra-evks-') as tmp:
        cache = Path(evk_cache_dir or tmp).resolve()
        ckks = None
        for row in rows:
            suite = row['suite']
            if suite in ('m2', 'm2_compute', 'async_overlap'):
                if suite != 'async_overlap':
                    assert row['ranks'] in _M2_RANKS and row['transport'] in (1, 2)
                uuids = _gpus(row['target_sm'], row['ranks'])
                code = _WORD[row['residue_format']][0]
                inputs = [array(code, _pack_path(root, p).read_bytes()) for p in row['inputs']]
                want = _pack_path(root, row['expected']).read_bytes()
                assert want == _pack_path(root, row['cpu_expected']).read_bytes(), 'CPU != Oracle'
                _, stats = _run_session(lib, root, row, uuids, inputs, expected=array(code, want), repeat=repeat)
                _metrics(row['name'], row, stats)
                report['cases'].append(dict(stats, name=row['name'], suite=suite, target_sm=row['target_sm'],
                                            residue_format=row['residue_format']))
            elif suite in ('b1', 'b2', 'b3'):
                if ckks is None:
                    ckks = _ckks_module(root)
                report['cases'].append(_benchmark_verify(root, row, lib, runtime_lib, cache, ckks, repeat))
            else:
                raise ValueError(f'unknown golden suite: {suite!r}')
    m2 = next((row for row in rows if row['suite'] == 'm2'), None)
    if m2 is not None and case is None:
        wrong = manifest['wrong_sm']
        faults = ['tamper', 'digest', 'dup_uuid', 'bad_uuid', 'allowlist']
        if wrong is not None:
            assert wrong['target_sm'] != m2['target_sm']
            faults.insert(0, 'wrong_sm')
        for fault in faults:
            row = wrong if fault == 'wrong_sm' else m2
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
    # Replicate the checked-in GPU limits and both host links. The P2P
    # contract requires *every* directed pair; no implicit staged fallback.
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


def _m2_trace(s1, fmt, overlap, *, wide=False):
    import struct
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import CryptoContext, Profile, compile_stage1
    from test_m0_golden import WEIGHTS, _divisor
    from test_m1_gpu_golden import U32, _fields
    fields = _m2_wide_fields(fmt, 8) if wide else _fields('x4_u32' if fmt == U32 else 'x4_u64')
    # Even on the original single-prime catalog all THREE ranks own nonempty
    # digits during the top-level switch. Use full RLWE switch keys for both.
    if not wide and fmt != U32:
        fields = (*fields[:-1], tuple((q,) for q in fields[1]))
    masks = _m2_masks(overlap)

    @fhe_func(logN=3, input_bounds={'x': .5})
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


def _m2_fixture(root, work, fmt, *, overlap=False, wide=False, compute=False):
    """Compile M0 once per logical case, not once per target. Never use GPU answers as goldens."""
    from hashlib import sha256
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    from test_m0_golden import BUILTINS, _evk_blob
    from test_m1_gpu_golden import _words
    stem = ('compute' if compute else 'overlap' if overlap else 'keyswitch') + '-' + fmt
    src = work / stem
    src.mkdir(parents=True)
    s1 = src / 'program.s1'
    if compute:
        fields, inputs, expected = _m2_compute(s1, fmt)
        keys = []
    else:
        fields = _m2_trace(s1, fmt, overlap, wide=wide)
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
    options = dict(residue_format=fmt, evk_content_ids=ids, encode_route='coeff' if overlap else 'pt')
    store = src / 'cpu-params'
    cpu = compile_stage2_cpu(s1, src / 'cpu.hefra', param_store_dir=store, **options)
    words, _, info = run_cpu_bundle(cpu, *inputs, bundle_sha256=sha256(cpu.read_bytes()).digest(),
                                    residue_format=fmt, allowlist=BUILTINS, output_words=len(expected),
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
    assert all(len(v) == 2 * n * len(fields[3][-1]) for v in inputs) and len(expected) == 2 * n * len(fields[3][-2])
    row = dict(suite='m2_compute' if compute else 'async_overlap' if overlap else 'm2', N=n, residue_format=fmt,
               input_limbs=[len(fields[3][-1])] * len(inputs), output_limbs=len(fields[3][-2]),
               inputs=[save(label, v) for label, v in zip('xy', inputs)],
               expected=save('oracle', expected), cpu_expected=save('cpu', words))
    return s1, options, mounts, row


def _m2_program(code, him):
    """The publisher emits one private initializer and one straight-line export."""
    assert him[:4] == b'HIM1'
    pos, imports = 5, []
    for _ in range(him[4]):
        length = him[pos]
        name = him[pos+1:pos+1+length].decode('ascii')
        pos += 1 + length
        ni, nr, oi, ore = him[pos:pos+4]
        assert oi == 0
        imports.append((name, ni, ni+nr+ore))
        pos += 4 + nr + ore
        for _ in range(nr + ore):
            pos += 2 + 8 * him[pos+1]
    assert pos == len(him) and code[:5] == b'HVM1\x02' and code[5] in (0, 1) and code[6:8] == bytes(2)
    pos, headers, lengths = 8, [], []
    for i in range(2):
        public, _, nref, ia, nrarg, oi, ore = code[pos:pos+7]
        assert bool(public) == (i != code[5]) and ia == oi == 0
        end = pos + 7 + nrarg + ore + nref
        headers.append(code[pos:end])
        lengths.append(struct.unpack_from('<I', code, end)[0])
        pos = end + 4
    assert pos + sum(lengths) == len(code)
    bodies = code[pos:pos+lengths[0]], code[pos+lengths[0]:]
    init = code[5]
    return imports, (headers[init], bodies[init]), (headers[1-init], bodies[1-init])


def _instructions(imports, header, body):
    pos = 0
    while pos < len(body):
        opcode, name, ni = body[pos], None, 0
        if opcode == 15:  # CALL_IMPORT
            name, ni, nargs = imports[body[pos+1]]
            length = 2 + nargs
        elif opcode in (1, 9):  # CONST_I64 / RELEASE
            length = 10 if opcode == 1 else 2
        else:
            assert opcode == 16 and pos + 1 + header[6] == len(body)
            yield None, (), body[pos:]
            return
        assert pos + length <= len(body)
        yield name, body[pos+2:pos+2+ni], body[pos:pos+length]
        pos += length
    raise AssertionError('unterminated inference export')


def _m2_calls(code, him):
    """Decode actual import calls in the exported body, including integer register reuse."""
    imports, _, export = _m2_program(code, him)
    for name, args, _ in _decoded_calls(imports, *export):
        yield name, args


def _decoded_calls(imports, header, body):
    regs = {}
    for name, args, insn in _instructions(imports, header, body):
        if insn[0] == 1:
            regs[insn[1]], = struct.unpack_from('<q', insn, 2)
        elif name:
            yield name, tuple(regs[r] for r in args), insn[2+len(args):]


def _phase_vm(code, him):
    """Test-only HVM1. Three ordered invokes on the same private Session arena.

    Keep real call operands and register reuse. Only constants can cross a
    boundary in the integer bank; the download template is a host argument.
    Each invoke drains, so fence slots are correctly empty on the next entry.
    Never produce this diagnostic interface for general host pipelines.
    """
    imports, init, (header, body) = _m2_program(code, him)
    upload, compute, download = parts = [bytearray() for _ in range(3)]
    phase, constants, defined = 0, {}, {}
    seen = [False]*3
    for name, args, insn in _instructions(imports, header, body):
        if insn[0] == 1:
            constants[insn[1]] = insn
            continue
        if name:
            assert name in MULTIGPU_BUILTINS
            if name == 'hal.upload_rank':
                assert phase == 0
            elif name == 'hal.download_like_rank':
                assert phase >= 1 and insn[2+len(args)] < header[4]
                phase = 2
            elif name == 'hal.fence_join' and phase == 0:
                assert seen[0]
            else:
                assert phase != 2 and seen[0]
                phase = 1
            if not seen[phase]:
                defined.clear()
                seen[phase] = True
            for r in args:
                if defined.get(r) != constants[r]:
                    parts[phase].extend(constants[r])
                    defined[r] = constants[r]
        parts[phase].extend(insn)
    assert all(seen) and header[4] and header[6]
    # Upload has the same inputs but no outputs. Compute is () -> ().
    nrarg, nrret = header[4], header[6]
    up_header = header[:6] + b'\0' + header[7:7+nrarg] + header[7+nrarg+nrret:]
    compute_header = bytes([1, header[1], 0, 0, 0, 0, 0])
    functions = [init, (up_header, upload + b'\x10'), (compute_header, compute + b'\x10'), (header, download)]
    assert sum(1 for h, b in functions for _ in _instructions(imports, h, b)) <= 8192
    # Rematerializing integer constants must preserve every import operand,
    # including overwritten registers, and the original HOST_VIEW indices.
    assert [call for h, b in functions[1:] for call in _decoded_calls(imports, h, b)] == list(
        _decoded_calls(imports, header, body))
    result = (b'HVM1\x04\0\0\0' + b''.join(h + struct.pack('<I', len(b)) for h, b in functions)
              + b''.join(b for _, b in functions))
    assert len(result) <= 1 << 20
    return result


def _publish_phases(root, row):
    from hefra._native.ffi import serialize_sections
    from hefra.stage2 import inspect_bundle
    from hefra.stage2._inspect import _KINDS
    path = _pack_path(root, row['bundle'])
    src = path.read_bytes()
    assert sha256(src).hexdigest() == row['bundle_sha256']
    report = inspect_bundle(path)
    plan, = report['plans'].values()
    meta = plan['metadata']
    sections = {r['id']: src[r['offset']:r['offset'] + r['length']] for r in report['toc']}
    vm = meta['vm_code_id']
    sections[vm] = _phase_vm(sections[vm], sections[meta['imports_id']])
    image = serialize_sections([(_KINDS.index(r['kind']), r['id'], sections[r['id']]) for r in report['toc']])
    dest = path.with_suffix('.phases.hefra')
    dest.write_bytes(image)
    row.update(phase_bundle=str(dest.relative_to(root)), phase_sha256=sha256(image).hexdigest())


def _m2_sites(hds, ranks):
    magic, version, _, count, _ = struct.unpack_from('<4sIIIQ', hds)
    assert (magic, version) == (b'HDS1', 3)
    pos, sites = 24, []
    for _ in range(count):
        _, _, rank, queue, *_, nconst, nbind, flags = struct.unpack_from('<14I', hds, pos)
        assert queue == 0 and 0 <= rank < ranks
        pos += 56
        roots = [struct.unpack_from('<I', hds, pos+48*j)[0] for j in range(nbind)]
        pos += 48 * nbind
        name = hds[pos+1:pos+1+hds[pos]].decode('ascii')
        sites.append((rank, [r-2 for r in roots if 2 <= r < 0xffffffff], name))
        pos += 1 + hds[pos] + (8*nconst if flags & 2 else 0)
    assert pos == len(hds)
    return sites


def _check_upload_fanout(calls, ranks, inputs):
    """Replay fence slots up to the physical schedule's input timepoint."""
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


def _m2_compute_windows(calls, sites, ranks, transport):
    """Static fork/join witness, distinct from both prefetch and measured overlap."""
    clocks, deps, adds = {0: set()}, {}, [[] for _ in range(ranks)]
    c = None
    for pc, (op, a) in enumerate(calls):
        if op == 'hal.fence_join':
            dst, src, other = a
            clocks[dst] = clocks[src] | clocks[other]
            continue
        if op == 'hal.download_like_rank':
            break
        assert op in ('hal.upload_rank', 'param.load_slot_async', 'hal.dispatch_range_async',
                      'hal.fill_rank', 'hal.collective_async'), op
        wait, signal = a[-2:]
        deps[pc] = clocks[wait]  # reusable slots: snapshot before publishing
        clocks[signal] = deps[pc] | {pc}
        if op == 'hal.collective_async':
            c = pc  # last broadcast of the second component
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


def _m2_overlap_proof(bundle, ranks, copy_queue=1):
    """Witness on each rank: Q0 reads A, Q1 loads B with no edge from that
    dispatch and no intervening host wait, then Q0 actually consumes B.
    Merely declaring the async import or preloading two slabs does not pass.
    """
    from hefra.stage2 import inspect_bundle
    image = bundle.read_bytes()
    report = inspect_bundle(bundle)
    plan, = report['plans'].values()
    records = {r['id']: r for r in report['toc']}

    def section(key):
        r = records[plan['metadata'][key]]
        return image[r['offset']:r['offset'] + r['length']]

    slabs = plan['param_index']['entries']
    assert len(slabs) > 1 and all(p['scope'] == 'raw' and 'dtype' not in p for p in slabs)
    assert len(plan['metadata']['resources']['slot_bytes']) == 2
    sites = _m2_sites(section('dispatch_table_id'), ranks)
    # Fences are reusable integer *slots*: snapshot provenance before writing
    # the signal. Joins merge clocks without blocking. Await/download and the
    # potentially blocking staged collective end the window conservatively.
    clocks, resident, readers, candidates = {0: set()}, {}, {}, set()
    last_read = {}
    witnesses, consumed = set(), set()
    for pc, (op, a) in enumerate(_m2_calls(section('vm_code_id'), section('imports_id'))):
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
            assert op in ('hal.upload_rank', 'hal.download_like_rank', 'hal.fill_rank', 'hal.collective_async',
                          'hal.fence_await'), op
            readers.clear()
            if op not in ('hal.fence_await', 'hal.download_like_rank'):
                wait, signal = a[-2:]
                clocks[signal] = clocks[wait] | {pc}
    assert witnesses == set(range(ranks)), ('no independent prefetch during a slab reader', witnesses)
    assert consumed == set(range(len(slabs)))
    return len(slabs)


def _m2_variant(root, work, args, fixture, sm, ranks, transport, name, *, copy_queue=None, ir_dump_dir=None):
    from hefra.stage2 import compile_stage2_cuda, inspect_bundle
    import struct
    s1, options, mounts, row = fixture
    out = root / name
    out.mkdir()
    bundle, store = out / 'program.hefra', out / 'params'
    overlap = row['suite'] == 'async_overlap'
    target = _m2_target(work, sm, ranks, transport)
    compile_stage2_cuda(s1, bundle, hw_query=target, async_queues=True, pack_slabs=True,
                        slot_bytes=128 if overlap else None, cache_dir=args.cache_dir or work / 'cache',
                        kernel_dir=os.environ.get('HEFRA_CUDA_KERNEL_DIR', ROOT / 'runtime/cuda'),
                        fuse_pointwise_nvptx=not args.no_fuse, param_store_dir=store, param_copy_queue=copy_queue,
                        ir_dump_dir=ir_dump_dir, **options)
    record = _publish_wire(root, bundle, store, mounts, row['residue_format'])
    assert (record['ranks'], record['target_sm'], record['transport']) == (
        ranks, sm, {None: 0, 'host_staged': 1, 'p2p': 2}[transport])
    if overlap:
        record['slab_count'] = _m2_overlap_proof(bundle, ranks, 1 if copy_queue is None else copy_queue)
    else:
        # Pin actual uploads and collective submissions, not just declarations
        # or the output of an equivalent replicated path. KS requires rescale
        # broadcasts, digit gathers AND exact modular reductions. The two-input
        # profiling workload uses only the broadcasts from one CT rescale.
        report = inspect_bundle(bundle)
        plan, = report['plans'].values()
        image = bundle.read_bytes()
        sections = {r['id']: image[r['offset']:r['offset'] + r['length']] for r in report['toc']}
        meta = plan['metadata']
        table = sections[meta['collective_table_id']]
        ops, pos = [], 16
        for _ in range(plan['collective_groups']):
            op, _, limbs, _, _ = struct.unpack_from('<4IQ', table, pos)
            ops.append(op)
            pos += 24 + (8 * limbs if op == 3 else 0) + 24 * ranks
        assert pos == len(table)
        calls = list(_m2_calls(sections[meta['vm_code_id']], sections[meta['imports_id']]))
        assert [a[0] for op, a in calls if op == 'hal.collective_async'] == list(range(len(ops)))
        _check_upload_fanout(calls, ranks, len(row['inputs']))
        assert {op for op, _ in calls if op.startswith('param.load_slot')} == {'param.load_slot_async'}
        sites = _m2_sites(sections[meta['dispatch_table_id']], ranks)
        if row['suite'] == 'm2_compute':
            assert ops == [1] * (4 if row['residue_format'] == U32 else 2)
            windows = _m2_compute_windows(calls, sites, ranks, transport)
            record['compute_window_ranks'] = windows
            print(f'{name}: HVM1 permits independent add/broadcast on {len(windows)}/{ranks} ranks', flush=True)
        else:
            assert set(ops) == {1, 2, 3}
            owners = {r for op, a in calls if op == 'hal.dispatch_range_async'
                      for r, _, kernel in sites[a[0]:a[0]+a[1]] if kernel.startswith('hefra_key_switch_inner_')}
            assert owners == set(range(ranks)), ('missing key-switch compute', owners)
    return dict(record, **row, name=name)


def _publish_m2(root, work, args, manifest):
    from test_m1_gpu_golden import U32, U64
    fmts = {'both': (U64, U32), 'single': (U64,), 'dual': (U32,)}[args.catalogs]
    if args.wrong_sm == args.target_sm:
        raise ValueError('--wrong-sm must differ from --target-sm')
    sizes = args.m2_ranks or (2, 3)
    transports = args.m2_transports or _M2_TRANSPORTS
    manifest['wrong_sm'] = None  # explicitly skipped for single-SM toolchains
    for fmt in fmts:
        for compute in ((False, True) if args.m2_compute else (False,)):
            fixture = _m2_fixture(root, work, fmt, wide=max(sizes) > 3, compute=compute)
            prefix = 'm2_compute' if compute else 'm2_01'
            for ranks in sizes:
                for transport in transports:
                    name = f'{prefix}_{fmt.split("_")[1]}_{ranks}x_{transport}'
                    row = _m2_variant(root, work, args, fixture, args.target_sm, ranks, transport, name)
                    manifest['cases'].append(row)
            if fmt == fmts[0] and not compute and args.wrong_sm is not None:
                manifest['wrong_sm'] = _m2_variant(root, work, args, fixture, args.wrong_sm,
                                                   sizes[0], transports[0], 'wrong_sm')
    if args.m2_ranks or args.m2_transports:
        return  # explicit topology matrix: do not require other devices or P2P
    fixture = _m2_fixture(root, work, fmts[0], overlap=True)
    for ranks, transport in ((1, None), (2, 'p2p')):
        manifest['cases'].append(_m2_variant(root, work, args, fixture, args.target_sm, ranks, transport,
                                             f'async_overlap_{ranks}x'))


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


def test_m2_wide_handoff_offline(tmp_path):
    import subprocess
    import pytest
    if os.environ.get('HEFRA_TEST_NATIVE') != '1':
        pytest.skip('set HEFRA_TEST_NATIVE=1 for offline AOT (no driver required)')
    from test_stage2_multigpu import _verify as verify_bundle
    root = tmp_path / 'pack'
    subprocess.run([sys.executable, str(SCRIPT), '--export-multigpu', str(root), '--target-sm', '80',
                    '--skip-wrong-sm', '--m2-ranks', '4', '8', '--m2-compute', '--no-fuse', '--phase-timing'],
                   check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    manifest = json.loads((root / 'manifest.json').read_bytes())
    assert manifest['wrong_sm'] is None and (root / SCRIPT.name).read_bytes() == SCRIPT.read_bytes()
    rows = manifest['cases']
    assert len(rows) == 16 and {(r['suite'], r['residue_format'], r['ranks'], r['transport']) for r in rows} == {
        (suite, fmt, ranks, t) for suite in ('m2', 'm2_compute') for fmt in (U32, U64)
        for ranks in (4, 8) for t in (1, 2)}
    for row in rows:
        verify_bundle((root / row['bundle']).read_bytes(), row['residue_format'])
        phase_image = (root / row['phase_bundle']).read_bytes()
        assert sha256(phase_image).hexdigest() == row['phase_sha256'] != row['bundle_sha256']
        verify_bundle(phase_image, row['residue_format'])
        assert row['logical_ranks'] == list(range(row['ranks'])) and row['output_limbs'] >= row['ranks']
        assert (root / row['expected']).read_bytes() == (root / row['cpu_expected']).read_bytes()
        if row['suite'] == 'm2_compute':
            assert len(row['inputs']) == 2 and row['compute_window_ranks'] == row['logical_ranks']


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
    (root / 'manifest.json').write_text(json.dumps(dict(version=1, cases=[row], target_sm=sm)))
    subprocess.run([sys.executable, '-IS', str(Path(__file__).resolve()), '--verify-exported', str(root),
                    '--runtime-lib', lib], check=True, env=dict(os.environ, PATH='', PYTHONPATH=''))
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
    subprocess.run([sys.executable, script, '--suite', 'm2', '--catalogs', 'both', '--export-multigpu', pack, '--phase-timing',
                    '--target-sm', str(sm), '--wrong-sm', str(150-sm)], check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    result = tmp_path / 'report.json'
    subprocess.run([sys.executable, '-IS', script, '--verify-exported', pack, '--runtime-lib', lib,
                    '--report-json', str(result)], check=True, env=dict(os.environ, PATH='', PYTHONPATH=''))
    report = json.loads(result.read_bytes())
    assert {(r['residue_format'], r['rank_count'], r['transport']) for r in report['cases'] if r['suite'] == 'm2'} == {
        (fmt, ranks, t) for fmt in (U64, U32) for ranks in (2, 3) for t in (1, 2)}
    assert {r['name'] for r in report['cases'] if r['suite'] == 'async_overlap'} == {'async_overlap_1x', 'async_overlap_2x'}
    assert set(report['negatives']) == {'wrong_sm', 'digest', 'tamper', 'dup_uuid', 'bad_uuid', 'allowlist'}
    for row in report['cases']:
        assert row['invoke_ms'] == row['steady_exec_ms']
        for phase in _PHASES:
            assert row[phase + '_samples_ms'] == [row[phase + '_ms']]
            assert row[phase + '_ms'] > 0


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
        _, q, p, levels, digits = _catalog(fmt)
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
    if args.phase_timing:
        for case in manifest['cases']:
            for row in case.get('segments', [case]):
                _publish_phases(root, row)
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
    p.add_argument('--m2-compute', action='store_true',
                   help='also export independent compute + rescale broadcasts at N=16384')
    p.add_argument('--phase-timing', action='store_true',
                   help='export additional test-only upload/compute/download entry points in a separate bundle')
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
    m2_options = args.m2_ranks or args.m2_transports or args.m2_compute
    if args.verify_exported:
        if m2_options or args.phase_timing:
            p.error('--m2-* and --phase-timing are export options; use --case for verification')
        if not args.runtime_lib:
            p.error('provide --runtime-lib or HEFRA_RUNTIME_LIB')
        os.environ['PATH'] = ''
        if args.repeat < 1:
            p.error('--repeat must be positive')
        _verify(args.verify_exported, args.runtime_lib, args.evk_cache_dir, args.report_json, args.case, args.repeat)
    else:
        if args.case or args.repeat != 1:
            p.error('--case and --repeat require --verify-exported')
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
