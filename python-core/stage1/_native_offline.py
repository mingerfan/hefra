"""Stage 1 authority, private spool and trusted-local derived PT index.

Nothing in the derived index is serialized in the artifact. Private compiles
append to a pack; shared caches still use a locked, immutable per-blob CAS.
"""
from contextlib import ExitStack, contextmanager
import fcntl
from hashlib import file_digest, sha256
from io import BytesIO
import os
import stat
import struct
import tempfile

from .._native import offline
from .._native.compile_limits import read_compile_limits
from .._native.compiler_abi import CompilerNativeError, CompilerStatus
from .._native.inspect_cache import active_scope
from ..cache import BlobRange, PackWriter, canonical_json
from ._native_data import Stage1Error, positive, require, scale_bits
from .nonlinear import digest


def template_task(ctx, q, scale, value, *, joint=False):
    require(q in ctx.basis_at_level, 'expected an ordered working basis at a catalog level')
    require(not joint or (ctx.ordered_P and type(value) is bytes), 'invalid QP plaintext')
    require(type(value) in (bytes, complex, float), 'expected a frozen template literal')
    slots = type(value) is bytes
    data = value if slots else struct.pack('<dd', value.real, value.imag)
    try:
        return offline.OfflineTask('wide' if slots else 'scalar', ctx.N, q, positive(scale), data,
                                   ctx.ordered_P if joint else (), complex_slots=slots)
    except ValueError as exc:
        raise Stage1Error(str(exc)) from exc


def _key(ctx, task, recipe):
    # Not an i64 coeff_key: monomials may exceed i64, and QP is a joint
    # centered proof with replay, not a Q plaintext lifted to another basis.
    return sha256(canonical_json([
        'hefra:offline-template:pow5-rne-certified-v1', ctx.context_id, task.n,
        recipe, task.kind, task.q, task.p, scale_bits(task.scale), task.word_bytes,
        'ntt/bitrev/limb-major/le', task.complex_slots, task.replay or bool(task.p),
        sha256(task.data).hexdigest(),
    ])).hexdigest()


def _template_keys(ctx, tasks, recipe, backend):
    # Only the last ordinary batch. OfflineTask is frozen, its scale is a
    # positive finite float, and literal bytes compare exactly (including
    # signed scalar zero). Shared S2C rows need no second scan or SHA pass.
    scope = active_scope()
    request = None
    if (scope is not None and backend == 'native' and os.environ.get('HEFRA_E1_REUSE') != '0' and
            type(recipe) is str and len(tasks) <= 512 and
            all(type(t) is offline.OfflineTask and not t.p and type(t.data) is bytes for t in tasks)):
        request = ctx.context_id, recipe, tuple(tasks)
        cached = scope.pt_refs.get(_template_keys)
        if cached is not None and cached[0] == request:
            return cached[1]
    keys = tuple(_key(ctx, task, recipe) for task in tasks)
    if request is not None:
        scope.pt_refs[_template_keys] = request, keys
    return keys


def _trusted(path, *, directory=False):
    if directory:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = path.lstat()
    check = stat.S_ISDIR if directory else stat.S_ISREG
    require(check(st.st_mode) and st.st_uid == os.geteuid() and not st.st_mode & (0o022 if directory else 0o222),
            f'untrusted offline cache path: {path}')
    return st.st_size


def verify_blob(store, h, size):
    if isinstance(store, PackWriter):
        require(store.entries[h]['size'] == size, 'offline PT blob length mismatch')
        return
    path = store.validate(h, size)
    if isinstance(path, BlobRange):
        _trusted(path.path)
        stream = path.open()
    else:
        _trusted(path)
        stream = os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), 'rb')
    with stream:
        require(file_digest(stream, 'sha256').hexdigest() == h, 'offline PT blob digest mismatch')


@contextmanager
def _locked_index(store, keys):
    if isinstance(store, PackWriter):
        # Private to the compilation: no cross-process stripes, fsyncs or
        # one-file-per-recipe index. Only memoize completed batch handles.
        store.directory.mkdir(parents=True, exist_ok=True)
        scope = active_scope()
        yield scope.pt_refs.setdefault(store, {}) if scope is not None else {}
        return
    _trusted(store.directory, directory=True)
    index = store.directory / '.offline-v1'
    _trusted(index, directory=True)
    # Fixed lock stripes, acquired in global order even for reversed batches.
    # At most 16 descriptors, independent of the number of sites or literals.
    with ExitStack() as stack:
        for stripe in sorted({k[0] for k in keys}):
            directory = index / stripe
            _trusted(directory, directory=True)
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            stack.callback(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield index


def _record(key, h, size):
    body = bytes.fromhex(key) + bytes.fromhex(h) + struct.pack('<Q', size)
    return body + sha256(body).digest()


def _lookup(index, store, key, size):
    if isinstance(index, dict):
        return index.get(key)
    path = index / key
    try:
        length = _trusted(path)
    except FileNotFoundError:
        return None
    require(length == 104, 'offline PT index length mismatch')
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), 'rb') as src:
        raw = src.read(105)
    h = raw[32:64].hex()
    require(raw == _record(key, h, size), 'offline PT index binding mismatch')
    verify_blob(store, h, size)
    return h


def _publish(index, key, h, size):
    with tempfile.NamedTemporaryFile(dir=index) as tmp:
        tmp.write(_record(key, h, size))
        tmp.flush()
        os.fchmod(tmp.fileno(), 0o444)
        os.fsync(tmp.fileno())
        os.link(tmp.name, index / key)  # no replace, only after CAS validation


class _Slice:
    def __init__(self, spool, size):
        self.spool, self.remaining = spool, size

    def read(self, n):
        data = self.spool.read(min(n, self.remaining, 4 << 20))
        self.remaining -= len(data)
        return data


def _limits():
    # The Stage 1 entry owns a per-compilation inspection scope. Snapshot
    # once for all sites/definitions; never retain the caller's MLIR context.
    scope = active_scope()
    if scope is None:
        return read_compile_limits()
    if _limits not in scope.pt_refs:
        scope.pt_refs[_limits] = read_compile_limits()
    return scope.pt_refs[_limits]


def _encode(tasks, spool, backend):
    limits = _limits()
    retained = sum(t.size for t in tasks)
    outputs = None
    if retained > min(32 << 20, limits.memory_bytes // 8) or not offline.fits_in_memory(tasks, limits, backend):
        offset, outputs = 0, []
        for task in tasks:
            outputs.append((spool.fileno(), offset, task.size))
            offset += task.size
    try:
        return offline.run_batch(tasks, outputs=outputs, limits=limits, backend=backend)
    except CompilerNativeError as exc:
        if exc.status == CompilerStatus.MEMORY_LIMIT:
            raise MemoryError(exc.diagnostic) from exc
        raise Stage1Error(exc.diagnostic) from exc


def stage_templates(ctx, store, tasks, *, recipe, expected=None):
    """Submit misses once; verify the ordered QP root before any publication."""
    backend = offline.offline_backend()
    keys = _template_keys(ctx, tasks, recipe, backend)
    unique = dict(zip(keys, tasks, strict=True))
    with _locked_index(store, unique) as index, tempfile.TemporaryFile(dir=store.directory) as spool:
        hashes, pending, misses = {}, {}, set()
        for key, task in unique.items():
            h = _lookup(index, store, key, task.size)
            if h is None:
                misses.add(key)
            else:
                hashes[key] = h
            if h is None or backend == 'shadow':
                pending[key] = task
        results = _encode(tuple(pending.values()), spool, backend) if pending else ()
        for key, result in zip(pending, results, strict=True):
            require(hashes.setdefault(key, result.sha256) == result.sha256, 'conflicting offline PT cache entry')
        if expected is not None:
            require(digest([hashes[k] for k in keys]) == expected, 'noncanonical C2S QP PT derivation')
        if isinstance(store, PackWriter):
            # _encode requests either all FD outputs or all immutable bytes.
            # Do not expose a recipe hit until the whole ordered batch succeeded.
            if results and results[0].data is None:
                fixed = sum(len(t.data) + 2048 for t in pending.values())
                store._put_spool(spool.fileno(), ((r.sha256, r.size) for r in results), _limits(),
                                 fixed_bytes=fixed)
            else:
                for result in results:
                    store.put_bytes(result.data, expected_size=result.size, verified_sha256=result.sha256)
            index.update((key, hashes[key]) for key in pending)
        else:
            for key, result in zip(pending, results, strict=True):
                h, size = result.sha256, result.size
                src = BytesIO(result.data) if result.data is not None else _Slice(spool, size)
                if not store.path(h).exists():
                    store.put(src, expected_sha256=h, expected_size=size)
                elif result.data is None:
                    spool.seek(size, os.SEEK_CUR)
                verify_blob(store, h, size)  # put() may also have lost a race
                if key in misses:
                    _publish(index, key, h, size)
        return [(hashes[k], unique[k].size) for k in keys]
