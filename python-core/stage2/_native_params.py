"""Plan immutable parameter loads from verified native RNS SSA.

Immutable data lives at ``<store>/<scope>/<key>.bin``; PARAM_INDEX and the
ordered ``manifest.json`` contain no payloads or Stage 1 paths. The runtime
mounts a regular file of exactly ``byte_length`` bytes. CUDA EVK slots may
be smaller: transfer spans gather the required rows from that same file.
HEFRA_SLAB_MAX_MIB overrides the default 128 MiB CUDA slab ceiling; a
smaller physical slot budget always takes precedence.

All keys, including EVKs, are the SHA-256 of the actual file. Distinct typed
parameters may reference the same immutable file. Stage 1 does
not possess evaluation keys: the caller supplies an independently provisioned
keyset catalog {logical key_name: content SHA-256}. A key is mounted ONCE,
not once per use/level. The EVK file order is [stored digit][stored Q||P
limb][component=b,a][N]. Without explicit storage metadata it is the full
v0 layout. Device projections never change the mounted source identity.
"""
from collections import deque
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
import ctypes as ct
import errno
from functools import lru_cache
from hashlib import file_digest, sha256
from io import BytesIO
from itertools import batched
import os
from pathlib import Path
import resource
import tempfile
from threading import BoundedSemaphore
from weakref import finalize

from .._native import offline
from .._native.compile_limits import _positive_env, read_compile_limits
from .._native.compiler_abi import CompilerNativeError, CompilerStatus
from ..cache import BlobRange, ContentStore, blob_reader, canonical_json
from ..mlir import inspect_type
from ..stage1._native_data import scale_bits
from ._coeff_cache import CoeffCache, MAX_BATCH
from ._native_math import encode_constant, require, validate_basis
from ._native_wire import parameter_entry, parameter_identity, slot_size


_ROUTES = ('raw', 'coeff', 'pt', 'auto')
SLAB_MAX_BYTES = 128 << 20
_CUDA_SPOOL_BYTES = 32 << 20  # Host-side catalogue threshold, independent of device slot capacity.


@lru_cache(maxsize=64)
def _zero_digest(length):
    # Never trust a file length as an allocation size. Only called for
    # validated compact slots or encoder results of known ring dimensions.
    block = bytes(min(length, 65536))
    digest = sha256()
    while length:
        digest.update(block[:length])
        length -= min(length, len(block))
    return digest.hexdigest()


def _align64(n):
    return (n + 63) & ~63


def _ordered_map(fn, inputs, workers):
    """Bound both pending snapshots and futures; observe failures in source order."""
    if workers == 1:
        yield from map(fn, inputs)
        return
    pending = deque()
    inputs = iter(inputs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            try:
                item = next(inputs)
            except StopIteration:
                break
            except Exception:
                # A later read/validation error must not mask an earlier worker.
                for future in pending:
                    future.result()
                raise
            pending.append(pool.submit(fn, item))
            del item
            if len(pending) == workers:
                yield pending.popleft().result()
        for future in pending:
            yield future.result()


@dataclass(frozen=True, slots=True)
class _EvkSource:
    basis: tuple  # physical column -> prime value
    digits: tuple  # physical row -> original digit ID
    special: tuple
    partition: tuple

    def check_use(self, basis, active):
        require(self.special and tuple(basis[-len(self.special):]) == self.special,
                'KeySwitch requires the stored ordered P suffix')
        work = tuple(basis[:-len(self.special)])
        qs = set(work)
        require(work and work == tuple(q for q in self.basis[:-len(self.special)] if q in qs),
                'EVK storage does not cover the ordered working basis')
        require(tuple(active) == tuple(d for d, row in enumerate(self.partition) if qs.intersection(row)),
                'invalid original EVK digits for working basis')


def _evk_source(ctx, storage):
    """Resolve explicit Stage 1 coordinates, never infer a layout from the file size or use level."""
    q, p = ctx.working_prime_universe, ctx.ordered_P
    if storage is None:
        return _EvkSource(q + p, tuple(range(len(ctx.digit_partition))), p, ctx.digit_partition)

    fields = {'version', 'context_id', 'scheme_id', 'storage_Q', 'ordered_P', 'digit_partition', 'digit_ids'}
    require(isinstance(storage, dict) and set(storage) == fields and type(storage['version']) is int and
            storage['version'] == 1 and storage['context_id'] == ctx.context_id, 'invalid EVK storage metadata')
    scheme = storage['scheme_id']
    require(isinstance(scheme, str) and len(scheme) == 64 and all(c in '0123456789abcdef' for c in scheme),
            'invalid EVK storage scheme_id')

    def coords(row):
        require(isinstance(row, (list, tuple)) and row and all(type(x) is int for x in row),
                'invalid EVK storage coordinates')
        return tuple(row)

    work, special, digits = (coords(storage[k]) for k in ('storage_Q', 'ordered_P', 'digit_ids'))
    require(work == tuple(x for x in q if x in work) and special == p[:len(special)], 'invalid EVK storage basis')
    require(isinstance(storage['digit_partition'], (list, tuple)), 'invalid EVK storage partition')
    partition = tuple(map(coords, storage['digit_partition']))
    flat = tuple(x for row in partition for x in row)
    require(len(flat) == len(q) and set(flat) == set(q), 'invalid EVK storage partition')
    require(digits == tuple(i for i, row in enumerate(partition) if any(x in work for x in row)),
            'invalid EVK storage digit IDs')
    return _EvkSource(work + special, digits, special, partition)


@dataclass(frozen=True, slots=True)
class EvkLayout:
    basis: tuple  # compact row -> prime, including this key's P
    digits: tuple  # local digit -> original digit ID
    spans: tuple  # (source byte offset, length, destination byte offset)
    size: int


def project_evk(ctx, width, ranks, uses, storage=None):
    """Union live KS coordinates per digit owner, not per kernel ordinal.

    For nested Q bases this is the highest level actually used by each
    rank. Keep catalog order even for sparse bases and digit partitions.
    The target basis is NOT striped: each owner computes a full partial.
    """
    source = _evk_source(ctx, storage)
    needed = [(set(), set()) for _ in range(ranks)]
    for basis, active in uses:
        source.check_use(basis, active)
        for d in active:
            primes, digits = needed[d % ranks]
            primes.update(basis)
            digits.add(d)
    layouts = []
    pair = 2 * ctx.N * width  # [b,a][N]
    for primes, digits in needed:
        basis = tuple(q for q in source.basis if q in primes)
        spans, size = [], 0
        for row, d in enumerate(source.digits):
            if d not in digits:
                continue
            for j, q in enumerate(source.basis):
                if q not in primes:
                    continue
                src = (row * len(source.basis) + j) * pair
                if spans and spans[-1][0] + spans[-1][1] == src:
                    start, n, dst = spans[-1]
                    spans[-1] = (start, n + pair, dst)
                else:
                    spans.append((src, pair, size))
                size += pair
        layouts.append(EvkLayout(basis, tuple(sorted(digits)), tuple(spans), size))
    return tuple(layouts)


def _rank_layout(record, ranks, row_bytes):
    """Offsets within one item, and its actual extent (no trailing item padding)."""
    if record['scope'] == 'evk':
        return [(0, layout.size) for layout in record['_layouts']], slot_size(record)
    size = record['byte_length']
    if record['scope'] != 'pt':
        return [(0, size)] * ranks, size
    limbs = len(record['descriptor']['ordered_prime_ids'])
    if not limbs or limbs * row_bytes != size:
        raise ValueError('plaintext length does not match its RNS basis')
    slices, end = [], 0
    for rank in range(ranks):
        length = len(range(rank, limbs, ranks)) * row_bytes
        if length:
            start = _align64(end)
            slices.append((start, length))
            end = start + length
        else:
            slices.append((0, 0))
    return slices, end


@dataclass(frozen=True)
class _NarrowPT:
    """Fixed little-endian [ordered limb][N] u64 -> u32 conversion.

    For packs the BlobRange binds the exact source extent. Scale and PT ID
    belong to the logical reference, not this byte conversion.
    """
    path: Path | BlobRange
    digest: str
    basis: tuple
    n: int

    def read(self, dest=None, *, io_slots=None):
        from contextlib import nullcontext
        import numpy as np
        transfer = nullcontext() if io_slots is None else io_slots
        h = sha256()
        shape = (len(self.basis), self.n)
        out = np.empty(shape, dtype='<u4') if dest is None else np.frombuffer(dest, dtype='<u4').reshape(shape)
        data = bytearray(8*self.n)
        words = np.frombuffer(data, dtype='<u8')
        with transfer:
            stream = self.path.open('rb')
        with stream as src:
            for q, row in zip(self.basis, out, strict=True):
                with transfer:
                    count = src.readinto(data)
                if count != len(data):
                    raise ValueError('pt_ref: truncated u64 source')
                h.update(data)
                if int(words.max()) >= q:
                    raise ValueError('pt_ref: noncanonical u64 residue')
                row[:] = words
            with transfer:
                extra = src.read(1)
            if extra or h.hexdigest() != self.digest:
                raise ValueError('pt_ref: immutable u64 source length or digest mismatch')
        return out.tobytes() if dest is None else dest


class _SnapshotSpool:
    """Single compiler-owned append cursor. Workers only pread completed extents."""
    def __init__(self, directory):
        self.file = tempfile.TemporaryFile(dir=directory, buffering=0)
        self.stamp = self.snapshot()

    def snapshot(self):
        st = os.fstat(self.file.fileno())
        return st.st_size, st.st_ctime_ns, st.st_mtime_ns

    def check(self):
        if self.snapshot() != self.stamp:
            raise ValueError('private parameter spool changed or truncated')

    def append(self, data, digest):
        self.check()
        offset = self.stamp[0]
        if os.pwrite(self.file.fileno(), data, offset) != len(data):
            raise OSError('short parameter spool write')
        self.stamp = self.snapshot()
        return _SpoolRange(self, offset, len(data), digest)


@dataclass(frozen=True, slots=True)
class _SpoolRange:
    """One immutable extent of our anonymous snapshot, never a caller path."""
    spool: _SnapshotSpool
    offset: int
    size: int
    digest: str

    def read(self, dest=None):
        fd = self.spool.file.fileno()
        if dest is None:
            data = os.pread(fd, self.size, self.offset)
            count = len(data)
        else:
            data = dest
            count = os.preadv(fd, [dest], self.offset)
        self.spool.check()
        if count != self.size:
            raise ValueError('truncated private parameter range')
        return data

    def read_bytes(self):
        return self.read()


def _verified_bytes(record, source, dest=None):
    """Read directly into a contiguous slab slice. Even private files can be damaged."""
    size = record['byte_length']
    error = f"{record['scope']}: immutable parameter payload length or digest mismatch"
    if dest is not None and len(dest) != size:
        raise ValueError(error)
    if isinstance(source, _SpoolRange):
        if source.size != size or source.digest != record['key']:
            raise ValueError(error)
        # The anonymous spool is still writable while planning. Its stamp
        # catches truncation, not every same-length change. Authenticate the
        # actual bytes consumed by this mount, before hashing an outer slab.
        data = source.read(dest)
    elif isinstance(source, _NarrowPT):
        data = source.read(dest)
    elif isinstance(source, (Path, BlobRange)):
        with source.open('rb') as f:
            if dest is None:
                data = f.read(size)
            else:
                if f.readinto(dest) != size:
                    raise ValueError(error)
                data = dest
            if f.read(1):
                raise ValueError(error)
    elif isinstance(source, bytes):
        data = source
    else:
        raise ValueError(error)
    if len(data) != size or sha256(data).hexdigest() != record['key']:
        raise ValueError(error)
    if dest is not None and data is not dest:
        dest[:] = data
    return data


class _EncodeCall(ct.Structure):
    # HefraRnsCall, runtime/include/hefra_rt/rns_kernels.h
    _fields_ = [(k, ct.c_uint32) for k in ('abi', 'size', 'op', 'arg', 'count')] + [
        (k, ct.c_void_p) for k in ('indices', 'a', 'b', 'c', 'out', 'out1')] + [('scale', ct.c_double)]


class _CoeffEncoder:
    """Use the existing certified CPU encoder for large offline slab catalogs.

    ONLINE_ENCODE optionally returns its exact i64 coefficients before the
    NTT. A single scratch modulus suffices; coefficients are independent of
    the requested working level. No GPU context or compiler-host probing.
    """
    def __init__(self, n, q, width):
        from .._native.ffi import _runtime
        lib = _runtime()
        ptr, u32 = ct.c_void_p, ct.c_uint32
        if ct.sizeof(_EncodeCall) != 80 or _EncodeCall.indices.offset != 24:
            raise RuntimeError('unsupported RNS encoder ABI')
        lib.hefra_rns_create.argtypes = [u32, u32, ct.POINTER(ct.c_uint64), u32, ct.POINTER(ptr)]
        lib.hefra_rns_create.restype = ct.c_int
        lib.hefra_rns_cpu.argtypes, lib.hefra_rns_cpu.restype = [ptr, ct.POINTER(_EncodeCall)], ct.c_int
        lib.hefra_rns_destroy.argtypes, lib.hefra_rns_destroy.restype = [ptr], None
        self.context = ptr()
        if lib.hefra_rns_create(n, 1, ct.byref(ct.c_uint64(q)), 1 if width == 4 else 2, ct.byref(self.context)):
            raise ValueError('cannot initialize the certified coefficient encoder')
        finalize(self, lib.hefra_rns_destroy, self.context)
        self.encode = lib.hefra_rns_cpu
        self.slots = (ct.c_double * (n // 2))()
        self.ntt = (ct.c_uint64 * n)()
        self.coeff = (ct.c_int64 * n)()

    def __call__(self, data, scale):
        length = ct.sizeof(self.slots)
        if not 0 < len(data) <= length or len(data) % 8:
            raise ValueError('invalid compact f64 slot length')
        ct.memmove(self.slots, data, len(data))
        ct.memset(ct.addressof(self.slots) + len(data), 0, length - len(data))
        call = _EncodeCall(abi=1, size=80, op=16, a=ct.addressof(self.slots), out=ct.addressof(self.ntt),
                           out1=ct.addressof(self.coeff), scale=scale)
        if rc := self.encode(self.context, ct.byref(call)):
            raise ValueError(f'coefficient encoder failed ({rc}); cannot certify i64 plaintext')
        return bytes(self.coeff)


def _native_coeffs(tasks, outputs, limits, *, ordinals=None):
    """Return None only when the exact integer encoder must adjudicate a numeric refusal."""
    try:
        # Stage 2 shadow uses _CoeffEncoder, not the Stage 1 WideEncoder oracle.
        return offline.run_batch(tasks, outputs=outputs, limits=limits, backend='native')
    except CompilerNativeError as exc:
        diagnostic = exc.diagnostic
        prefix, _, reason = diagnostic.partition(': ')
        if ordinals is not None and prefix.startswith('Offline ordinal '):
            diagnostic = f'Offline ordinal {ordinals[int(prefix.split()[-1])]}: {reason}'
        if exc.status == CompilerStatus.MEMORY_LIMIT:
            raise MemoryError(diagnostic) from exc
        if exc.status == CompilerStatus.DIAGNOSTIC and reason in (
                'cannot certify CKKS rounding to signed i64',
                'CPU ONLINE_ENCODE failed; expected finite CKKS slots and representable signed i64 coefficients'):
            return None
        raise ValueError(diagnostic) from exc


@contextmanager
def _coeff_pack(directory, length):
    """Keep the closed, read-only shard in the planner's private temporary directory."""
    file = tempfile.NamedTemporaryFile(dir=directory, prefix='.coeff-', buffering=0, delete=False)
    try:
        with file:
            yield file
            stat = os.fstat(file.fileno())
            if stat.st_size != length or not os.path.samestat(stat, os.lstat(file.name)):
                raise ValueError('private coefficient pack length or identity mismatch')
            os.fchmod(file.fileno(), 0o400)
    except BaseException:
        Path(file.name).unlink(missing_ok=True)
        raise


class ParamPlanner:
    def __init__(self, artifact, word_bytes, encode_route, param_store_dir, *, evk_content_ids=None, slot_bytes=None,
                 prefer_coeff=False, cache_dir=None):
        if type(word_bytes) is not int or word_bytes not in (4, 8):
            raise ValueError('word_bytes must be 4 or 8')
        self.artifact = artifact
        self.ctx = artifact.context
        self.word_bytes = word_bytes
        self._keyset = dict(evk_content_ids or {})
        self._capacity = slot_bytes
        self._prefer_coeff = prefer_coeff
        self._payloads = {}
        self._coeff_encoder = None
        self._finalized = False
        if slot_bytes is not None and (type(slot_bytes) is not int or slot_bytes <= 0):
            raise ValueError('slot byte capacity must be positive')
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self._cache_dir is not None and self._cache_dir.resolve().is_relative_to(artifact.root.resolve()):
            raise ValueError('cache directory must be outside the immutable Stage 1 artifact')
        self._directory = Path(param_store_dir) if param_store_dir is not None else None
        if self._directory is not None and self._directory.resolve().is_relative_to(artifact.root.resolve()):
            raise ValueError('parameter store must be outside the immutable Stage 1 artifact')
        self._prime_ids = {q: i for i, q in enumerate((*self.ctx.working_prime_universe, *self.ctx.ordered_P))}
        self._blobs = self._evk_views = None
        self._evk_refs = {}
        for ref in getattr(artifact, 'manifest', {}).get('evks', ()):
            name, storage = ref['key_name'], ref.get('storage')
            require('storage' not in ref or isinstance(storage, dict), f'{name}: invalid EVK storage metadata')
            require(self._evk_refs.setdefault(name, ref).get('storage') == storage,
                    f'{name}: conflicting EVK storage layouts')
        # Optional per-raw_id overrides; an unlisted constant takes the exact,
        # offline baseline. This also wins auto with no calibrated alternatives.
        self._route = dict(encode_route) if isinstance(encode_route, Mapping) else encode_route
        routes = self._route.values() if isinstance(self._route, dict) else (self._route,)
        if any(route not in _ROUTES for route in routes):
            raise ValueError('encode route must be raw, coeff, pt or auto')
        self.parameters = []
        self._indices = {}
        self._sources = {}
        self._narrowed = {}
        self._slab_tmp = None
        self._encodes = {}
        self._coeff_zero = {}
        self._qp = {}
        self._snapshots = None
        self._retained = 0
        self._stores = {scope: ContentStore(artifact.root / scope) for scope in ('raw', 'pt')}
        # Snapshot the packed inventory once per immutable handoff. Avoid
        # negative lookups of thousands of nonexistent loose filenames.
        self._ranges = {scope: store.packed_ranges() for scope, store in self._stores.items()}
        self._limits = read_compile_limits()

    def _spool(self):
        if self._slab_tmp is None:
            if self._directory is not None:
                self._directory.mkdir(parents=True, exist_ok=True)
            self._slab_tmp = tempfile.TemporaryDirectory(dir=self._directory, prefix='.pt-')
        return ContentStore(Path(self._slab_tmp.name), durable=False)

    def _snapshot(self, data, digest):
        if self._snapshots is None:
            self._snapshots = _SnapshotSpool(self._spool().directory)
        return self._snapshots.append(data, digest)

    def stage_packed_plaintexts(self, flow):
        """Prefetch ordinary PT conversions, never parameter identities or ordinals."""
        from ._native_mlir import _block, _host
        limits, ranges = self._limits, self._ranges['pt']
        if self.word_bytes != 4 or limits.jobs < 2 or len(ranges) < 2:
            return
        # One open source per worker, plus the shared anonymous spool.
        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        workers = min(limits.jobs, 32)
        if soft != resource.RLIM_INFINITY:
            workers = min(workers, soft // 4 - 1)
        if workers < 2:
            return

        # Read the *final* host, not the Stage 1 catalogue or private bodies.
        # Keep only plain values; neither workers nor the spool retain MLIR.
        pending = {}
        n = self.ctx.N
        fixed = sum(len(b) for b in self._payloads.values() if isinstance(b, bytes))
        for view in _block(_host(flow)).operations:
            op = view.operation
            if op.name != 'rns.pt_ref' or not any(op.result.uses):
                continue
            if self._qp and op.attributes['pt_id'].value in self._qp:
                continue
            key = op.attributes['sha256'].value
            path = ranges.get(key)
            if not isinstance(path, BlobRange) or path.size != op.attributes['byte_len'].value:
                continue
            port = inspect_type(op.result.type)
            basis = tuple(port['basis'])
            if (port['domain'] != 'ntt' or basis not in self.ctx.basis_at_level or
                    path.size != 8*n*len(basis) or max(basis) >= 1 << 32):
                continue
            source = _NarrowPT(path, key, basis, n)
            if source not in self._narrowed and source not in pending:
                pending[source] = None
                fixed += 1024 + 64*len(basis)
                if fixed >= limits.memory_bytes:
                    return
        if len(pending) < 2:
            return
        # One u64 row, the u32 array and its immutable copy, plus buffered
        # IO and task overhead. Completed results occupy the same window.
        peak = 8*n + max(s.path.size for s in pending) + (64 << 10)
        workers = min(workers, limits.worker_budget(len(pending), peak, fixed))
        if workers < 2:
            return
        transfers = BoundedSemaphore(limits.io_depth)

        def narrow(source):
            data = source.read(io_slots=transfers)
            return sha256(data).hexdigest(), data

        results = _ordered_map(narrow, pending, workers)
        try:
            for source in pending:
                try:
                    digest, data = next(results)
                    with transfers:
                        self._narrowed[source] = digest, self._snapshot(data, digest)
                    del data
                except Exception as exc:
                    # Earlier EVKs, encodes and reference metadata still take
                    # precedence. Don't retain a worker's arrays via traceback.
                    self._narrowed[source] = exc.with_traceback(None)
                    break
        finally:
            results.close()

    def stage_qp_plaintexts(self):
        """Consume once into a private spool; never reopen a checked Stage 1 PT."""
        import numpy as np
        from ..stage1 import consume_qp_plaintexts
        from ..stage1._native_c2s import qp_prefetch_workers
        # Use the verified static ports, not the expanded call count or a
        # prefix guessed from byte_len. P retains its global prime IDs.
        special = self.ctx.ordered_P
        bases = {work + special for work in self.ctx.basis_at_level}
        pending = {r['pt_id']: (tuple(r['port']['basis']), r['port']['scale_bits'], r['sha256'])
                   for r in self.artifact.manifest['pt_blobs'] if tuple(r['port']['basis']) in bases}
        require(special and pending and not self._qp, 'expected unstaged C2S QP plaintexts')
        # The ordered Stage 1 consumer checks derivation, size and SHA, then
        # yields immutable bytes, NOT paths. Never queue the whole catalogue.
        n, width = self.ctx.N, self.word_bytes
        largest = max(len(basis) for basis, _, _ in pending.values()) * n * 8
        # Include the producer's previous snapshot during read_bytes(), and
        # one private destination for the narrowing cast.
        peak = largest + (largest // 2 if width == 4 else 0)
        readers = qp_prefetch_workers(self._limits, largest)
        fixed = (readers + 1) * largest
        workers = min(self._limits.jobs - readers, self._limits.worker_budget(len(pending), peak, fixed))
        if not workers:
            raise MemoryError(f'QP staging needs at least {peak + fixed} working bytes')
        store = self._spool()
        # Keep the original concurrent loose path for tiny catalogues. Real
        # C2S layers (32/63 entries each) always share one private descriptor.
        stream = len(pending) > 8
        writes = BoundedSemaphore(self._limits.io_depth)

        def snapshots():
            for name, data in consume_qp_plaintexts(self.artifact):
                require(name in pending, 'unexpected or repeated C2S QP plaintext')
                basis, scale, digest = pending.pop(name)
                require(max(basis) < 1 << (8*width), 'QP basis exceeds target residue width')
                yield name, data, basis, scale, digest
            require(not pending, 'missing C2S QP plaintext')

        def stage(item):
            name, data, basis, scale, digest = item
            rows = np.frombuffer(data, dtype='<u8').reshape(len(basis), n)
            require(all(int(x) < q for x, q in zip(rows.max(axis=1), basis, strict=True)),
                    'noncanonical C2S QP residue')
            if width == 8:
                packed = data
            else:
                buf = BytesIO(bytes(len(data) // 2))
                with buf.getbuffer() as view:
                    np.frombuffer(view, dtype='<u4').reshape(rows.shape)[:] = rows
                packed = buf.getvalue()
            # consume_qp_plaintexts already checked the immutable u64 bytes.
            key = digest if width == 8 else sha256(packed).hexdigest()
            if stream:
                return name, (basis, scale, digest, key, packed)
            with writes:
                store.put_bytes(packed, verified_sha256=key)
            return name, (basis, scale, digest, key, store.path(key))

        results = _ordered_map(stage, snapshots(), workers)
        if not stream:
            self._qp = dict(results)
            return
        # Materialization order is independent of completion order. Keep no
        # named temporary keys and no per-item second hashing pass. preadv
        # below can fill concurrent, disjoint final slab views directly.
        staged = {}
        try:
            for name, (basis, scale, digest, key, payload) in results:
                staged[name] = basis, scale, digest, key, self._snapshot(payload, key)
                del payload
        finally:
            results.close()  # join workers even if the sequential writer failed
        self._qp = staged

    def author_resources(self):
        """Link author references by identity, not by their former SSA sites."""
        self._evk_views = {}
        # The same bytes may have multiple views (e.g. two scales a ULP
        # apart). Bind the stored rows, not the author's arithmetic scale.
        self._blobs = {(scope, ref[scope + '_id'], ref['sha256'], ref['byte_len'],
                        tuple(ref['port']['basis']) if scope == 'pt' else ())
                       for scope in ('raw', 'pt') for ref in self.artifact.manifest[scope + '_blobs']}

    def resolve_evk(self, op, ty=None):
        """Resolve a live view before provisioning. Flow may later use another view."""
        name = op.attributes['key_name'].value
        views = self._evk_views
        if views is not None and (name, op.result.type) in views:
            return views[name, op.result.type]
        ref = self._evk_refs.get(name)
        require(ref is not None, f'{name}: missing EVK reference in Stage 1 manifest')
        if ty is None:
            ty = inspect_type(op.result.type)
        if views is not None:
            fields = ('ctx', 'keyset', 'galois_elt', 'src', 'dst')
            require(ty['evk_kind'] == ref['kind'] and all(ty[k] == ref[k] for k in fields),
                    f'{name}: EVK identity mismatch')
        source = _evk_source(self.ctx, ref.get('storage'))
        source.check_use(ty['basis'], ty['active_digits'])
        if views is not None:
            views[name, op.result.type] = source
        return source

    def bind_evks(self, content_ids):
        if not isinstance(content_ids, Mapping) or self._keyset or self._finalized or self.parameters:
            raise ValueError('expected a content ID mapping before parameter linking')
        self._keyset = dict(content_ids)

    def _add(self, scope, key, size, descriptor, source=None, evk=None):
        if self._finalized:
            raise ValueError('parameter planning is already finalized')
        # Only `descriptor` enters the PARAM_INDEX typed fields. Full keys
        # additionally carry off-wire information for the mount provider.
        rec = dict(scope=scope, key=key, byte_length=size, descriptor=descriptor)
        if evk is not None:
            rec.update(evk=evk, level=descriptor['level'])
        ident = parameter_identity(parameter_entry(rec, size))
        if ident in self._indices:
            idx = self._indices[ident]
            if rec != self.parameters[idx]:
                raise ValueError(f'{scope}/{key}: conflicting off-wire parameter metadata')
            return idx
        idx = self._indices[ident] = len(self.parameters)
        self.parameters.append(rec)
        if source is not None:
            self._sources[idx] = self._payloads.setdefault((scope, key, size), source)
        return idx

    def _rns(self, basis, *, special=()):
        if special:
            # The source covers the highest frozen use, not necessarily the
            # highest one left after simplification. IDs stay catalog-global.
            work = set(basis[:-len(special)])
            level = max(i for i, b in enumerate(self.ctx.basis_at_level) if work.issuperset(b))
        else:
            level = self.ctx.basis_at_level.index(tuple(basis))
        return dict(residue_format=f'canonical_u{8*self.word_bytes}_le', level=level,
                    ordered_prime_ids=[self._prime_ids[q] for q in basis])

    def _encoding(self, scale):
        # Wire names cannot contain '/'. This name denotes the frozen CKKS
        # convention from CryptoContext; context_id also binds its full text.
        crypto = self.artifact.manifest['crypto_context']
        return dict(context_id=self.ctx.context_id, encoder_convention=crypto['encoder_convention'].replace('/', '.'),
                    slot_order=crypto['slot_map'], scale_bits=scale_bits(scale))

    def _reference(self, op, scope):
        key, length = op.attributes['sha256'].value, op.attributes['byte_len'].value
        if self._blobs is not None:
            name = op.attributes[scope + '_id'].value
            rows = tuple(inspect_type(op.result.type)['basis']) if scope == 'pt' else ()
            require((scope, name, key, length, rows) in self._blobs, f'{name}: unknown Stage 1 {scope} payload')
        source = self._ranges[scope].get(key)
        if source is None:
            source = self._stores[scope].validate(key, length)
        elif source.size != length:
            raise ValueError('packed parameter length mismatch')
        return key, length, source

    def external(self, op):
        """Return a stable slot index for an rns.pt_ref or an rns.evk_ref."""
        op = op.operation
        if op.name not in ('rns.pt_ref', 'rns.evk_ref'):
            raise ValueError(f'not an external PT/EVK reference: {op.name}')
        ty = inspect_type(op.results[0].type)
        basis = list(ty['basis'])
        row_bytes = self.ctx.N * self.word_bytes
        if op.name == 'rns.pt_ref':
            size = len(basis) * row_bytes
            special = self.ctx.ordered_P
            qp = special and tuple(basis[-len(special):]) == special
            if qp or (self._qp and op.attributes['pt_id'].value in self._qp):
                name = op.attributes['pt_id'].value
                require(name in self._qp, 'unverified C2S QP plaintext')
                expected, scale, digest, key, path = self._qp[name]
                require(tuple(basis) == expected and scale_bits(ty['scale']) == scale and
                        digest == op.attributes['sha256'].value and
                        op.attributes['byte_len'].value == 8*len(basis)*self.ctx.N, 'C2S QP handle changed')
                descriptor = self._encoding(ty['scale']) | self._rns(basis, special=special)
                return self._add('pt', key, size, descriptor, path)
            key, length, path = self._reference(op, 'pt')
            descriptor = self._encoding(ty['scale']) | self._rns(basis)
            if self.word_bytes == 4 and length == 2*size:
                if not basis or max(basis) >= 1 << 32:
                    raise ValueError('pt_ref: basis is not representable in u32')
                source = _NarrowPT(path, key, tuple(basis), self.ctx.N)
                if source not in self._narrowed:
                    data = source.read()
                    digest = sha256(data).hexdigest()
                    # Packed u64 input has already been authenticated and
                    # narrowed. Do not reopen and cast it again for each slab.
                    payload = self._snapshot(data, digest) if isinstance(path, BlobRange) else source
                    self._narrowed[source] = digest, payload
                staged = self._narrowed[source]
                if isinstance(staged, Exception):
                    raise self._narrowed.pop(source)
                digest, payload = staged
                return self._add('pt', digest, size, descriptor, payload)
            if length != size:
                raise ValueError('pt_ref byte length does not match the selected residue format')
            return self._add('pt', key, length, descriptor, path)

        name = op.attributes['key_name'].value
        source = self.resolve_evk(op, ty)
        storage = self._evk_refs[name].get('storage')
        basis, digits = list(source.basis), list(source.digits)
        evk = dict(key_name=name, keyset=ty['keyset'], kind=ty['evk_kind'], galois_elt=ty['galois_elt'],
                   src=ty['src'], dst=ty['dst'], active_digits=digits, basis=basis)
        gadget = 'hybrid-crt-idempotent'
        if storage is not None:
            # Equal coordinates need not imply equal digit partitions. Bind
            # the verified scheme in an existing typed wire identity field.
            gadget += '.v1.' + storage['scheme_id']
            evk['storage'] = storage
        key = self._keyset.get(name)
        if not isinstance(key, str) or len(key) != 64 or any(c not in '0123456789abcdef' for c in key):
            raise ValueError(f'{name}: supply the immutable EVK content SHA-256 in evk_content_ids')
        if ty['evk_kind'] == 'cross':
            direction = 'cross'
            keyset = sha256(canonical_json(['hefra:wire-cross:v1', ty['src'], ty['dst']])).hexdigest()
        else:
            direction = {('s^2', 's'): 's2-to-s', ('s', 'inv_sigma_s'): 's-to-inv_sigma_s'}[ty['src'], ty['dst']]
            keyset = ty['keyset']
        # Stage 1 logical names may contain '@' or exceed the wire's 255-char
        # name limit. Bind such keysets by digest instead of sanitizing them
        # lossily. The exact logical identity is still present in evk and key.
        if '@' in keyset or len(keyset) > 255:
            keyset = sha256(canonical_json(['hefra:wire-keyset:v1', keyset])).hexdigest()
        desc = dict(context_id=self.ctx.context_id, keyset_id=keyset, gadget=gadget,
                    evk_direction=direction, digit_ids=digits) | self._rns(basis, special=source.special)
        return self._add('evk', key, 2 * len(digits) * len(basis) * row_bytes, desc, evk=evk)

    def encode(self, op):
        """Assign a mount only for encodes still live after RNS simplification."""
        record = self._constant(op)
        return record[0], self._add(*record)

    def encodes_zero(self, op):
        """Check the chosen representation exactly, without reading raw-route data."""
        route, key, length, _, _ = self._constant(op)
        if route == 'coeff' and key in self._coeff_zero:
            return self._coeff_zero[key]
        return key == _zero_digest(length)

    def _constant_spec(self, op):
        op = op.operation
        if op.name != 'rns.encode_ckks':
            raise ValueError(f'not an rns.encode_ckks: {op.name}')
        raw = getattr(op.operands[0].owner, 'operation', None)
        if raw is None or raw.name != 'rns.raw_ref':
            raise ValueError('constant encoding requires a direct rns.raw_ref operand')
        requested = (self._route.get(raw.attributes['raw_id'].value, 'auto')
                     if isinstance(self._route, dict) else self._route)
        key, length, path = self._reference(raw, 'raw')
        pt = inspect_type(op.results[0].type)
        if requested == 'auto':
            # Prefer offline cryptographic work. Under a slot budget choose the
            # cheapest legal cut, never materializing all three representations.
            sizes = dict(pt=len(pt['basis'])*self.ctx.N*self.word_bytes, coeff=8*self.ctx.N, raw=length)
            # Large weight sets may opt into compact coefficient slabs. An
            # explicit route is never overridden by this heuristic.
            order = ('coeff', 'pt', 'raw') if self._prefer_coeff else ('pt', 'coeff', 'raw')
            route = next((r for r in order if self._capacity is None or sizes[r] <= self._capacity), None)
            if route is None:
                raise ValueError('no encoding route fits slot byte capacity')
        else:
            route = requested
        return route, key, length, path, pt

    @staticmethod
    def _raw_bytes(key, length, path, read=None):
        if read is None:
            with blob_reader() as single:
                data = single(path, length)
        else:
            data = read(path, length)
        if len(data) != length or sha256(data).hexdigest() != key:
            raise ValueError('immutable raw payload differs from Stage 1 digest')
        return data

    def _certified_coeff(self, data, scale, q):
        if self._coeff_encoder is None:
            self._coeff_encoder = _CoeffEncoder(self.ctx.N, q, self.word_bytes)
        return self._coeff_encoder(data, scale)

    def _serial_encoding(self, raw, scale, basis, route, *, exact=False):
        if not exact and route == 'coeff' and self._prefer_coeff and self.ctx.N >= 1024:
            data = self._certified_coeff(raw, scale, basis[0])
        else:
            data = encode_constant(raw, scale, basis, self.ctx, self.word_bytes, route)
        expected = self.ctx.N * (8 if route == 'coeff' else len(basis)*self.word_bytes)
        if type(data) is not bytes or len(data) != expected:
            raise ValueError('constant encoder produced an invalid parameter blob')
        return data

    def preencode_coeffs(self, ops):
        """Precompute values, not mounts: only live encodes receive ordinals."""
        n = self.ctx.N
        if self._route in ('raw', 'pt') or n > 65536:
            return
        if self._route == 'auto' and not self._prefer_coeff and self._capacity is None:
            return  # every auto route is PT; leave the original exact path alone
        pending = {}
        for op in ops:
            route, key, length, path, pt = self._constant_spec(op)
            if route != 'coeff':
                continue
            # Gate 1B binds each raw_id to one digest. Sharing by digest also
            # covers distinct IDs for the same bytes, after route selection.
            cache_key = route, key, scale_bits(pt['scale']), None
            if cache_key not in self._encodes and cache_key not in pending:
                basis = tuple(pt['basis'])
                validate_basis(n, basis, self.word_bytes)
                pending[cache_key] = length, path, pt['scale'], basis
        if not pending:
            return

        backend, limits = offline.offline_backend(), self._limits
        size = n * 8
        total = len(pending) * size
        # Leave room for at least one FFT before reading any snapshots. Bound
        # Python metadata + raw bytes per task, and reserve retained results
        # separately from the two transient copies in the in-memory ABI.
        scratch = offline.worker_scratch(n, 1, self.word_bytes, reference=backend == 'shadow')
        available = limits.memory_bytes - scratch - 8192
        per_task = 4096 + max(length for length, *_ in pending.values())
        if available < per_task:
            raise MemoryError(f'coefficient batch needs at least {scratch + 8192 + per_task} working bytes')
        # An explicit trusted CUDA cache doubles as a bounded, immutable FD
        # spool. Python and shadow always compute the reference independently.
        if self._cache_dir is not None and backend == 'native':
            count = min(MAX_BATCH, max(1, min(available, limits.memory_bytes // 4) // per_task))
            overlap = len(pending) > count and limits.jobs >= 4 and limits.io_depth >= 2
            ready = []
            with CoeffCache(self._cache_dir, self.ctx, overlap=overlap) as cache:
                for batch in batched(pending.items(), count):
                    ready.extend(self._cached_coeff_batch(batch, cache, cache.batch_limits(limits)))
            # A failed flush must not leave a zero or span visible to planning.
            for row in ready:
                self._remember_coeff(*row)
            return
        spool = (self._directory is not None and total >= _CUDA_SPOOL_BYTES) or 3*total + per_task > available
        if not spool:
            limits = replace(limits, memory_bytes=limits.memory_bytes - total)
            available -= total
            per_task += 2*size
        # Don't spend the entire remaining budget on input snapshots: keep
        # most of it available for parallel FFT workers on large rings.
        window = min(available, max(per_task, limits.memory_bytes // 4))
        count = min(MAX_BATCH, window // per_task)
        # Tiny batches can still be linked directly into a CPU store. Larger
        # windows (including their final tail) borrow just one fd per batch.
        packed = spool and backend != 'python' and min(count, len(pending)) > 8
        if spool and backend != 'python' and not packed:
            soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
            if soft != resource.RLIM_INFINITY:
                count = min(count, soft // 4)
                if not count:
                    raise OSError(errno.EMFILE, 'insufficient file descriptors for coefficient spool')
        store = self._spool() if spool else None
        for batch in batched(pending.items(), count):
            self._coeff_batch(batch, backend, store, limits, packed=packed)

    def _coeff_snapshots(self, batch, limits, *, cache=None):
        # Budget the entire input batch: even the earliest snapshots stay
        # alive until the synchronous Offline call (and any replay) returns.
        n, width = self.ctx.N, self.word_bytes
        fixed = 8192 + sum(4096 + spec[0] for _, spec in batch)
        workers = limits.worker_budget(len(batch), 8*n, fixed)
        if not workers:
            raise MemoryError('insufficient working memory for coefficient snapshots')

        def snapshot(item):
            (_, digest, bits, _), (length, path, scale, basis) = item
            data = self._raw_bytes(digest, length, path, read_raw)
            task = offline.OfflineTask('coeff', n, (basis[0],), scale, data, word_bytes=width)
            key = cache.derivation(digest, length, bits) if cache is not None else None
            return key, task

        if workers == 1 and cache is None:
            # Preserve single-reader shard reuse on the serial uncached path.
            with blob_reader() as read_raw:
                keys, tasks = zip(*map(snapshot, batch), strict=True)
        else:
            # blob_reader has a mutable shard cursor. Open an independent
            # reader per transfer and return the credit *before* hashing.
            _, streams = limits.stream_budget(limits.io_depth)
            reads = BoundedSemaphore(streams)

            def read_raw(path, length):
                with reads, blob_reader() as read:
                    return read(path, length)

            keys, tasks = zip(*_ordered_map(snapshot, batch, workers), strict=True)
        return keys, tasks, workers

    def _cached_coeff_batch(self, batch, cache, limits):
        # Read every source even on a hit. Validate the original encoding
        # contract before a cached zero can participate in simplification.
        keys, tasks, workers = self._coeff_snapshots(batch, limits, cache=cache)

        def encode(ordinals, outputs):
            # The native admission check only sees misses. Hit snapshots
            # remain alive until we return, including on a partial rebuild.
            misses = set(ordinals)
            retained = sum(4096 + len(t.data) for i, t in enumerate(tasks) if i not in misses)
            budget = replace(limits, memory_bytes=limits.memory_bytes - retained)
            rows = _native_coeffs([tasks[i] for i in ordinals], outputs, budget, ordinals=ordinals)
            if rows is not None:
                return [row.sha256 for row in rows]
            # Re-adjudicate a numeric refusal with the exact encoder, replacing
            # *every* partial native write before the batch is committed.
            digests = []
            for i, (fd, offset, size) in zip(ordinals, outputs, strict=True):
                task = tasks[i]
                data = self._serial_encoding(task.data, task.scale, batch[i][1][3], 'coeff', exact=True)
                if os.pwrite(fd, data, offset) != size:
                    raise OSError('short coefficient cache write')
                digests.append(sha256(data).hexdigest())
            return digests

        results = cache.resolve(keys, encode, workers, limits.io_depth)
        return [(key, scale, digest, digest == _zero_digest(cache.size), span)
                for (key, (_, _, scale, _)), (digest, span) in zip(batch, results, strict=True)]

    def _coeff_batch(self, batch, backend, store, limits, *, packed):
        size = self.ctx.N * 8
        # Keep the Python and shadow oracles serial and independent of the cache.
        read_limits = limits if backend == 'native' else replace(limits, jobs=1)
        _, tasks, _ = self._coeff_snapshots(batch, read_limits)
        with ExitStack() as stack:
            files = []
            outputs = None
            if packed:
                length = len(tasks) * size
                pack = stack.enter_context(_coeff_pack(store.directory, length))
                path = Path(pack.name)
                outputs = [(pack.fileno(), i*size, size) for i in range(len(tasks))]
            elif store is not None and backend != 'python':
                files = [stack.enter_context(tempfile.NamedTemporaryFile(dir=store.directory, buffering=0))
                         for _ in tasks]
                outputs = [(f.fileno(), 0, size) for f in files]
            rows = None if backend == 'python' else _native_coeffs(tasks, outputs, limits)
            ready = []
            for i, task in enumerate(tasks):
                cache_key, (_, _, scale, basis) = batch[i]
                if rows is None:
                    # Discard partial FD writes. Exact replay of the bounded
                    # batch still rejects non-finite or non-i64 coefficients.
                    data = self._serial_encoding(task.data, scale, basis, 'coeff', exact=backend != 'python')
                    if backend == 'shadow':
                        continue  # replay through the first rejection before declaring a mismatch
                    digest = sha256(data).hexdigest()
                    zero = digest == _zero_digest(size)
                    if packed:
                        # Replace *all* ranges, including successful native writes.
                        if os.pwrite(pack.fileno(), data, i*size) != size:
                            raise OSError('short coefficient pack write')
                    elif store is not None:
                        store.put_bytes(data, verified_sha256=digest)
                        data = store.path(digest)
                else:
                    row = rows[i]
                    digest, zero, data = row.sha256, row.is_zero, row.data
                    if backend == 'shadow':
                        ref = self._certified_coeff(task.data, scale, basis[0])
                        actual = os.pread(outputs[i][0], size, outputs[i][1]) if outputs else data
                        if (actual != ref or zero != (not any(ref)) or digest != sha256(ref).hexdigest()):
                            raise AssertionError(f'Stage 2 coefficient shadow mismatch at ordinal {i}')
                    if files:
                        f = files[i]
                        os.fchmod(f.fileno(), 0o444)
                        data = store.path(digest)
                        try:
                            os.link(f.name, data)
                        except FileExistsError:
                            pass  # Identical coefficients can have distinct scales.
                        store.validate(digest, size)
                if packed:
                    data = BlobRange(path, i*size, size, length)
                ready.append((cache_key, scale, digest, zero, data))
            if rows is None and backend == 'shadow':
                raise AssertionError('Stage 2 coefficient shadow: native batch rejected')

        # Do not expose a prefix of a failed replay or shadow comparison.
        for row in ready:
            self._remember_coeff(*row)

    def _remember_coeff(self, cache_key, scale, digest, zero, data):
        size = self.ctx.N * 8
        payload = self._payloads.setdefault(('coeff', digest, size), data)
        self._encodes[cache_key] = 'coeff', digest, size, self._encoding(scale), payload
        self._coeff_zero[digest] = zero

    def _constant(self, op):
        route, key, length, path, pt = self._constant_spec(op)
        if route == 'raw':
            # No read, round-trip, or padding here: compact f64 is itself the
            # operand. The encoder kernel zero-extends absent slots.
            return route, key, length, dict(dtype='f64_le', shape=[length // 8]), path

        scale, basis = pt['scale'], tuple(pt['basis'])
        desc = self._encoding(scale)
        if route == 'pt':
            desc.update(self._rns(basis))
        # Coefficients do not depend on which level will receive mod-q/NTT.
        cache_key = route, key, desc['scale_bits'], basis if route == 'pt' else None
        if cache_key not in self._encodes:
            raw_bytes = self._raw_bytes(key, length, path)
            data = self._serial_encoding(raw_bytes, scale, basis, route)
            expected = len(data)
            digest = sha256(data).hexdigest()
            identity = route, digest, expected
            if identity not in self._payloads:
                # Explicit PT routes can expand a small raw library manyfold.
                if self._retained + expected > min(_CUDA_SPOOL_BYTES, self._limits.memory_bytes // 4):
                    self._payloads[identity] = self._snapshot(data, digest)
                else:
                    self._retained += expected
                    self._payloads[identity] = data
            payload = self._payloads[identity]
            self._encodes[cache_key] = route, digest, expected, desc, payload
        return self._encodes[cache_key]

    def check_capacity(self, extent):
        if self._capacity is not None and extent > self._capacity:
            raise ValueError('parameter does not fit slot byte capacity')

    def finalize_cuda(self, first_use, rank_count, pack_slabs):
        """Replace logical parameters with whole-slot mounts in first-use order.

        Offsets in the returned per-logical-ordinal slice table are relative to
        the start of the loaded slot. EVKs retain their full typed descriptor
        but each rank sees only its projected rows.
        """
        if self._finalized:
            raise ValueError('parameter planning is already finalized')
        if type(rank_count) is not int or not 1 <= rank_count <= 64:
            raise ValueError('expected 1..64 CUDA ranks')
        mib = _positive_env('HEFRA_SLAB_MAX_MIB')
        limit = SLAB_MAX_BYTES if mib is None else mib << 20
        limit = min(limit, self._capacity or limit)
        row_bytes = self.ctx.N * self.word_bytes
        rank_slices, packed, aliases = {}, {}, {}
        groups = []  # first-use ordered mounts, each with its logical items
        open_slab, slab_end = None, 0
        for i in first_use:
            if type(i) is not int or not 0 <= i < len(self.parameters):
                raise ValueError(f'invalid logical parameter ordinal: {i!r}')
            if i in rank_slices:
                continue
            rec = self.parameters[i]
            spans, extent = _rank_layout(rec, rank_count, row_bytes)
            self.check_capacity(extent)
            if pack_slabs and rec['scope'] != 'evk':
                # A slab contains untyped bytes. Reuse the slice, not the
                # logical parameter, when the physical rank layout agrees.
                key = rec['scope'], rec['key'], tuple(spans)
                first = packed.setdefault(key, i)
                if first != i:
                    rank_slices[i] = rank_slices[first]
                    aliases[i] = first
                    continue
                if extent > limit:
                    raise ValueError('plaintext exceeds CUDA slab capacity')
                start = _align64(slab_end)
                if open_slab is None or start + extent > limit:
                    open_slab, start = [], 0
                    groups.append(open_slab)
                open_slab.append(i)
                slab_end = start + extent
            else:
                groups.append([i])
                start = 0
            rank_slices[i] = [(start + off, length) for off, length in spans]

        def mount_size(items):
            return max(off + length for off, length in rank_slices[items[-1]])

        # Decide before materializing the first mount. Count actual packed
        # extents (including alignment), not logical aliases or external EVKs.
        # Many small same-width slabs can also add up to a multi-GiB library.
        work = [(items, mount_size(items)) for items in groups if self.parameters[items[0]]['scope'] != 'evk']
        total = sum(size for _, size in work)
        limits = self._limits
        spool = bool(self._narrowed) or total >= min(_CUDA_SPOOL_BYTES, limits.memory_bytes // 4)
        workers = 1
        if total:
            # Rank striping needs a canonical source alongside the output;
            # narrowing can also hold an intermediate u32 array. Contiguous
            # paths go straight into the slab, needing no second slab buffer.
            def scratch(i):
                item = self.parameters[i]
                striped = item['scope'] == 'pt' and rank_count > 1
                if isinstance(self._sources[i], _NarrowPT):
                    # One u64 input row, plus the temporary canonical array
                    # and its bytes if we cannot narrow directly into a slab.
                    return 8*self.ctx.N + (2*item['byte_length'] if striped or not pack_slabs else 0)
                return item['byte_length'] if striped else 0

            peak = max(size + max(map(scratch, items)) for items, size in work)
            fixed = sum(len(data) for data in self._payloads.values() if isinstance(data, bytes))
            if self._directory is not None and not spool:
                fixed += total
            workers = limits.worker_budget(len(work), peak, fixed)
            if not workers:
                raise MemoryError(f'CUDA parameter packing needs at least {fixed + peak} working bytes')
        tmp = self._spool() if total and spool and self._directory is not None else None
        writes = BoundedSemaphore(limits.io_depth)

        def copy_item(i, slab):
            item = self.parameters[i]
            spans = rank_slices[i]
            if item['scope'] == 'pt' and rank_count > 1:
                data = memoryview(_verified_bytes(item, self._sources[i]))
                for rank, (dst, length) in enumerate(spans):
                    for j in range(length // row_bytes):
                        src = (rank + j * rank_count) * row_bytes
                        slab[dst:dst + row_bytes] = data[src:src + row_bytes]
                        dst += row_bytes
            else:
                dst, length = spans[0]
                _verified_bytes(item, self._sources[i], slab[dst:dst + length])

        def assemble(group):
            items, size = group
            first = items[0]
            rec = self.parameters[first]
            if not pack_slabs and (rank_count == 1 or rec['scope'] != 'pt'):
                source = _verified_bytes(rec, self._sources[first])
            else:
                # A rank-grouped PT must be mounted as untyped bytes. Release
                # every view before getvalue(): CPython can then return the
                # immutable backing bytes without copying an entire slab.
                buf = BytesIO(bytes(size))
                with buf.getbuffer() as slab:
                    for i in items:
                        copy_item(i, slab)
                source = buf.getvalue()
                rec = dict(scope='raw', key=sha256(source).hexdigest(), byte_length=size, descriptor={})
            if self._directory is None:
                return rec, None  # pure planning still checks every payload
            if tmp is not None:
                with writes:
                    tmp.put_bytes(source, expected_size=size, verified_sha256=rec['key'])
                source = tmp.path(rec['key'])
            return rec, source

        # Join before interning. EVKs never occupy worker/queue slots even if
        # they are interleaved with every slab in first-use order.
        mounts = deque(_ordered_map(assemble, work, workers))
        parameters, sources, indices, index_map = [], {}, {}, {}
        for items in groups:
            rec = self.parameters[items[0]]
            rec, source = (rec, None) if rec['scope'] == 'evk' else mounts.popleft()
            ident = parameter_identity(parameter_entry(rec, slot_size(rec)))
            if ident in indices:
                ordinal = indices[ident]
                if parameters[ordinal] != rec:
                    raise ValueError(f'{ident}: conflicting parameter mount descriptors')
            else:
                ordinal = indices[ident] = len(parameters)
                parameters.append(rec)
                if source is not None:
                    sources[ordinal] = source
            for i in items:
                index_map[i] = ordinal

        index_map.update((i, index_map[first]) for i, first in aliases.items())
        self._payloads.clear()
        self.parameters, self._sources, self._indices = parameters, sources, indices
        self._encodes.clear()
        self._coeff_zero.clear()
        self._finalized = True
        return index_map, rank_slices

    def publish(self):
        try:
            self._publish()
        finally:
            if self._snapshots is not None:
                self._snapshots.file.close()
                self._snapshots = None

    def _publish(self):
        """Publish immutable blobs first, then atomically replace the manifest.

        EVKs are mount requirements only. For a planning-only invocation with
        no directory, nothing is written. All published paths survive removal
        of the original Stage 1 artifact (never symlink into its directory).
        """
        if self._directory is None:
            if self._slab_tmp is not None:
                self._slab_tmp.cleanup()
                self._slab_tmp = None
            return
        self._directory.mkdir(parents=True, exist_ok=True)
        synced_scopes = set()
        for i, source in self._sources.items():
            rec = self.parameters[i]
            scope = rec['scope']
            store = ContentStore(self._directory / scope, durable=False)
            synced_scopes.add(scope)
            key, nbytes = rec['key'], rec['byte_length']
            dest = store.path(key)
            if dest.exists() or dest.is_symlink():
                store.validate(key, nbytes)
                with dest.open('rb') as f:
                    require(file_digest(f, 'sha256').hexdigest() == key,
                            f'{scope}: immutable parameter payload length or digest mismatch')
            elif isinstance(source, (BlobRange, _SpoolRange, _NarrowPT)):
                # CPU ABI v1 mounts one exact regular file per key. Never link
                # a shard in place of one of its individual extents.
                store.put_bytes(_verified_bytes(rec, source), expected_size=nbytes, verified_sha256=key)
            elif isinstance(source, Path):
                if scope == 'coeff' and not self._finalized:
                    # CPU plans do not pass through the CUDA slab verifier.
                    _verified_bytes(rec, source)
                store.directory.mkdir(exist_ok=True)
                try:
                    # The verified Stage 1 content store is immutable. A link
                    # onto its inode avoids reading multi-GB weights a second time.
                    os.link(source, dest, follow_symlinks=False)
                except FileExistsError:
                    # A concurrent publisher won. Length alone is not proof.
                    store.validate(key, nbytes)
                    _verified_bytes(rec, dest)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    with source.open('rb') as src:
                        store.put(src, expected_sha256=key, expected_size=nbytes)
                store.validate(key, nbytes)
            else:
                # finalize_cuda just verified or hashed these immutable bytes.
                store.put_bytes(source, expected_sha256=key, expected_size=nbytes,
                                verified_sha256=key if self._finalized else None)
            if self._slab_tmp is not None:
                self._sources[i] = dest

        for scope in sorted(synced_scopes):
            ContentStore(self._directory / scope).sync()

        if self._slab_tmp is not None:
            self._slab_tmp.cleanup()
            self._slab_tmp = None
        manifest = dict(version=1, context_id=self.ctx.context_id, word_bytes=self.word_bytes,
                        parameters=[{k: v for k, v in p.items() if k != '_layouts'} for p in self.parameters])
        with tempfile.NamedTemporaryFile(dir=self._directory, prefix='.manifest-', delete=False) as f:
            tmp = Path(f.name)
            try:
                f.write(canonical_json(manifest))
                f.flush()
                os.fsync(f.fileno())
                f.close()
                os.replace(tmp, self._directory / 'manifest.json')
            finally:
                tmp.unlink(missing_ok=True)
