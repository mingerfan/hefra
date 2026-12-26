"""Content identities for offline compilation (roadmap 05, section 3).

Callers supply normalized IR and validated, normalized contracts/configurations.
Object order is immaterial; array order is preserved. Paths and filesystem
metadata are used by StatIndex only, not by the content key builders.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
import fcntl
from hashlib import sha256
import io
from itertools import batched
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile
from threading import BoundedSemaphore
import time
from typing import BinaryIO


_CHUNK_SIZE = 1024 * 1024
_STAT_FIELDS = ("dev", "ino", "size", "mtime_ns", "ctime_ns")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SCALE_BITS = re.compile(r"[0-9a-f]{16}")
_RESIDUE_FORMATS = ("canonical_u32_le", "canonical_u64_le")
_CONCLUSIONS = ("Proven Safe", "Unknown", "Proven Broken")


class CacheError(ValueError):
    """A cache object or source cannot safely be used."""


def canonical_json(value) -> bytes:
    """Sorted, compact UTF-8 JSON; no key coercion or non-finite numbers.

    Tuples are accepted as JSON arrays. Typed quantities such as scale_bits
    must already have been converted to their canonical string representation.
    """
    def check(item, ancestors):
        if type(item) in (dict, list, tuple):
            identity = id(item)
            if identity in ancestors:
                raise ValueError("cyclic JSON value")
            if type(item) is dict and any(type(key) is not str for key in item):
                raise ValueError("JSON object keys must be strings")
            ancestors.add(identity)
            for child in item.values() if type(item) is dict else item:
                check(child, ancestors)
            ancestors.remove(identity)
        elif item is not None and type(item) not in (str, bool, int, float):
            raise ValueError(f"not a JSON value: {type(item).__name__}")

    check(value, set())
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _key(kind, fields):
    return sha256(canonical_json([f"hefra:{kind}:v1", fields])).hexdigest()


def _digest(value, field):
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{field}: expected a lowercase SHA-256 digest")
    return value


def _byte_digest(value, field):
    if type(value) is not bytes:
        raise ValueError(f"{field}: expected immutable bytes")
    return sha256(value).hexdigest()


def _uint(value, field):
    if type(value) is not int or value < 0:
        raise ValueError(f"{field}: expected a nonnegative integer")
    return value


def _text(value, field):
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{field}: expected a nonempty string without surrounding whitespace")
    return value


def _choice(value, field, choices):
    if type(value) is not str or value not in choices:
        raise ValueError(f"{field}: expected one of {', '.join(choices)}")
    return value


def _array(value, field):
    if type(value) not in (list, tuple):
        raise ValueError(f"{field}: expected an ordered array")
    return value


def _object(value, field):
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ValueError(f"{field}: expected a string-keyed object")
    return value


def _record(value, field, fields):
    _object(value, field)
    if value.keys() != set(fields):
        raise ValueError(f"{field}: expected exactly {', '.join(fields)}")
    return value


def _scale(value):
    # Positive finite IEEE binary64, including subnormals; never parse through a float.
    if (type(value) is not str or _SCALE_BITS.fullmatch(value) is None
            or not 0 < int(value, 16) < 0x7FF0000000000000):
        raise ValueError("scale_bits: expected 16 lowercase hex digits for a positive finite binary64")
    return value


def _shape(value):
    for dim in _array(value, "shape"):
        _uint(dim, "shape dimension")


def _ids(value, field, *, nonempty=False):
    values = _array(value, field)
    for item in values:
        _text(item, field)
    if (nonempty and not values) or len(set(values)) != len(values):
        raise ValueError(f"{field}: expected distinct ordered IDs{' (nonempty)' if nonempty else ''}")


def _binding_format(value):
    # Scalar format for a uniform contract, or one format per ordered binding.
    formats = [value] if type(value) is str else _array(value, "binding_format")
    for fmt in formats:
        _text(fmt, "binding_format")


def _stream_digest(stream, destination=None, *, expected_size=None):
    digest = sha256()
    size = 0
    while True:
        chunk = stream.read(_CHUNK_SIZE)
        if not isinstance(chunk, bytes):
            raise CacheError("expected a binary stream")
        if not chunk:
            break
        size += len(chunk)
        if expected_size is not None and size > expected_size:
            raise CacheError(f"blob length mismatch: expected {expected_size}, got at least {size}")
        digest.update(chunk)
        if destination is not None:
            destination.write(chunk)
    if expected_size is not None and size != expected_size:
        raise CacheError(f"blob length mismatch: expected {expected_size}, got {size}")
    return digest.hexdigest(), size


_PACK_INDEX = 'pack-index.json'


def _regular(path, size=None):
    try:
        info = path.lstat()
    except FileNotFoundError as exc:
        raise CacheError(f'missing blob: {path}') from exc
    if not stat.S_ISREG(info.st_mode):
        raise CacheError(f'not a regular blob: {path}')
    if size is not None and info.st_size != size:
        raise CacheError(f'blob length mismatch: expected {size}, got {info.st_size}: {path}')
    return info


def _open_regular(path, size):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            raise CacheError(f'blob type or length mismatch: {path}')
        return os.fdopen(fd, 'rb', buffering=0)
    except BaseException:
        os.close(fd)
        raise


class _RangeReader(io.RawIOBase):
    """An independent cursor with EOF at the blob boundary, not the shard's."""

    def __init__(self, span):
        self.remaining = span.size
        self.file = _open_regular(span.path, span.shard_size)
        self.file.seek(span.offset)

    def readable(self):
        return True

    def readinto(self, buf):
        count = self.file.readinto(memoryview(buf).cast('B')[:self.remaining])
        self.remaining -= count
        return count

    def close(self):
        if hasattr(self, 'file'):
            self.file.close()
        super().close()


@dataclass(frozen=True, slots=True)
class BlobRange:
    """A bounded read-only source. Deliberately not PathLike: never mount the whole shard."""
    path: Path
    offset: int
    size: int
    shard_size: int

    def open(self, mode='rb', buffering=-1):
        if mode != 'rb':
            raise ValueError('pack ranges are read-only binary streams')
        raw = _RangeReader(self)
        return raw if not buffering else io.BufferedReader(raw)

    def read_bytes(self):
        with self.open(buffering=0) as f:
            data = f.read(self.size)
        if len(data) != self.size:
            raise CacheError('truncated pack range')
        return data


@contextmanager
def blob_reader():
    """Bound a serial snapshot producer to one open shard, even across a huge batch.

    Return raw bytes, not a proof: the consumer checks its own expected digest.
    The returned snapshots do not borrow the file or depend on its cursor.
    """
    current = stream = None

    def read(source, size):
        nonlocal current, stream
        if not isinstance(source, BlobRange):
            with _open_regular(source, size) as f:
                return f.read(size)
        if source.size != size:
            raise CacheError('pack range length mismatch')
        if current != source.path:
            if stream is not None:
                stream.close()
            stream = _open_regular(source.path, source.shard_size)
            current = source.path
        return os.pread(stream.fileno(), size, source.offset)

    try:
        yield read
    finally:
        if stream is not None:
            stream.close()


def _copy_spool_shard(fd, target, whole, spans, chunk, io_slots):
    """One writer per shard; never share a file cursor or a hash state."""
    buffer = memoryview(bytearray(chunk))
    for expected, offset, remaining in spans:
        blob = sha256()
        while remaining:
            with io_slots:
                n = os.preadv(fd, [buffer[:remaining]], offset)
            if not n:
                raise CacheError('truncated private PT spool')
            data = buffer[:n]
            blob.update(data)
            whole.update(data)
            with io_slots:
                if target.write(data) != n:
                    raise OSError('short private PT shard write')
            offset += n
            remaining -= n
        if blob.hexdigest() != expected:
            raise CacheError('private PT spool digest mismatch')
    return whole


def _write_raw_shard(target, whole, spans, io_slots):
    """Hash the already-owned, immutable DSL snapshots in shard order."""
    for _, data, size in spans:
        whole.update(data)
        with io_slots:
            if target.write(data) != size:
                raise OSError('short private raw shard write')
    return whole


@dataclass
class _RawBatch:
    limits: object
    executor: ThreadPoolExecutor
    pending: dict[str, bytes]


class PackWriter:
    """Single producer for a fresh, private directory. Publish the index last.

    Ordinary puts stream into one file. For ordered private spool batches the
    producer can delegate independent shards, with one chunk per active copy.
    The caller owns the staging directory and discards it on failure.
    """

    def __init__(self, directory, shard_bytes=64 << 20, durable=False):
        self.directory = Path(directory)
        if not _uint(shard_bytes, 'shard_bytes') or type(durable) is not bool:
            raise ValueError('expected positive shard_bytes and boolean durable')
        self.shard_bytes, self.durable = shard_bytes, durable
        self.entries, self.shards = {}, []
        self._published = {}
        self._hashed_inputs = True
        self._file = None
        self._closed = self._aborted = False
        self._size = 0
        self._raw_batch = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *args):
        if exc_type is None:
            self.close()
        elif self._file is not None:
            self._file.close()

    def _temporary(self, *, buffering=_CHUNK_SIZE):
        self.directory.mkdir(parents=True, exist_ok=True)
        if not stat.S_ISDIR(self.directory.lstat().st_mode):
            raise CacheError('expected a regular pack directory')
        return tempfile.NamedTemporaryFile(dir=self.directory, prefix='.pack-', buffering=buffering)

    def _publish(self, f, name):
        f.flush()
        os.fchmod(f.fileno(), 0o444)
        if self.durable:
            os.fsync(f.fileno())
        os.link(f.name, self.directory / name)

    def _stamp(self, name):
        st = _regular(self.directory / name)
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    def link_into(self, destination):
        """Link only our own sealed files. Return whether we hashed every input."""
        self.close()
        if self._aborted:
            raise CacheError('private pack aborted')
        for name, stamp in self._published.items():
            if self._stamp(name) != stamp:
                raise CacheError('private pack changed before publication')
            os.link(self.directory / name, destination / name, follow_symlinks=False)
        return self._hashed_inputs

    def _finish_shard(self):
        if self._file is not None:
            with self._file as f:
                self._publish(f, self._name)
                # Track our link even if closing the temporary name or
                # obtaining its final stamp fails in a private batch.
                self._published[self._name] = None
            self._published[self._name] = self._stamp(self._name)
            self.shards.append(dict(name=self._name, byte_len=self._size, sha256=self._hash.hexdigest()))
            self._size, self._file = 0, None

    def close(self):
        if self._closed:
            return
        self._flush_raw()
        self._finish_shard()
        if self.entries:
            data = canonical_json(dict(version=1, shards=self.shards, entries=self.entries))
            with self._temporary() as f:
                f.write(data)
                self._publish(f, _PACK_INDEX)
            self._published[_PACK_INDEX] = self._stamp(_PACK_INDEX)
            if self.durable:
                ContentStore(self.directory).sync()
        self._closed = True

    def put_bytes(self, data, *, expected_sha256=None, expected_size=None, verified_sha256=None):
        if type(data) is not bytes:
            raise CacheError('expected immutable bytes')
        if expected_size is not None and _uint(expected_size, 'expected_size') != len(data):
            raise CacheError('blob length mismatch')
        if verified_sha256 is None:
            h = sha256(data).hexdigest()
        else:
            self._hashed_inputs = False
            h = _digest(verified_sha256, 'verified_sha256')
        if expected_sha256 is not None and h != _digest(expected_sha256, 'expected_sha256'):
            raise CacheError('blob digest mismatch')
        return self._append((data,), len(data), h, None)

    def put(self, stream, *, expected_sha256=None, expected_size=None, verified_sha256=None):
        if expected_sha256 is not None:
            _digest(expected_sha256, 'expected_sha256')
        if verified_sha256 is not None:
            _digest(verified_sha256, 'verified_sha256')
            self._hashed_inputs = False
        if expected_size is None:
            # Non-seekable input of unknown size must be delimited before we
            # can choose the shard. Never accumulate it in an unbounded bytes.
            with self._temporary() as tmp:
                h, size = _stream_digest(stream, tmp)
                if expected_sha256 is not None and h != expected_sha256:
                    raise CacheError('blob digest mismatch')
                tmp.seek(0)
                return self._append(iter(lambda: tmp.read(_CHUNK_SIZE), b''), size, h, None)
        return self._put(stream, expected_sha256, expected_size, verified=verified_sha256)

    def _put(self, stream, expected_sha256, expected_size, check_source=None, *, verified=None):
        def chunks():
            yield from iter(lambda: stream.read(_CHUNK_SIZE), b'')
            if check_source is not None:
                check_source()  # StatIndex requires this before committing even a single extent.

        return self._append(chunks(), _uint(expected_size, 'expected_size'), verified, expected_sha256)

    @contextmanager
    def _stage_raw(self, limits):
        """Only for the primary private DSL trace, which retains its own raw bytes.

        Drain before returning to the compiler (host traces do not retain their
        sources). Never buffer generic puts, file sources or planner literals.
        """
        if self._closed or self._raw_batch is not None:
            raise CacheError('expected an open, idle private raw pack')
        _, workers = limits.stream_budget(32)
        if workers == 1:
            yield
            return
        try:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='hefra-literal') as executor:
                self._raw_batch = _RawBatch(limits, executor, {})
                yield
            self._flush_raw()
        except BaseException:
            self._abort_batch()
            raise
        finally:
            self._raw_batch = None

    def _stage_literal(self, data, digest):
        # Only called after the DSL has validated and retained this snapshot.
        # Bound extra planning metadata independently of the source table.
        if self._closed or self._raw_batch is None:
            raise CacheError('expected an active private raw batch')
        if type(data) is not bytes:
            raise CacheError('expected immutable bytes')
        self._hashed_inputs = False
        batch = self._raw_batch
        previous = self.entries.get(digest)
        size = previous['size'] if previous is not None else len(batch.pending.setdefault(digest, data))
        if size != len(data):
            raise CacheError('blob length mismatch')
        if len(batch.pending) >= min(32768, batch.limits.memory_bytes // 1024):
            self._flush_raw()

    def _flush_raw(self):
        batch = self._raw_batch
        if batch is not None and batch.pending:
            self._put_ordered(None, batch.pending.items(), batch.limits)
            batch.pending.clear()

    def _put_spool(self, fd, rows, limits, *, fixed_bytes=0):
        if fd is None:
            raise CacheError('expected a private PT spool descriptor')
        self._put_ordered(fd, rows, limits, fixed_bytes=fixed_bytes)

    def _put_ordered(self, fd, rows, limits, *, fixed_bytes=0):
        """Append ordered (digest, size) spool ranges or (digest, bytes) DSL snapshots.

        Plan before submitting work, including the partial shard carried from
        the preceding batch. Only the producer assigns names or publishes. A
        failed copy/publication invalidates the entire private staging writer.
        """
        if self._closed:
            raise CacheError('pack writer is closed')
        plans = [[]] if self._file is not None else []
        entries, offset, used = {}, 0, self._size
        for h, source in rows:
            if fd is None:
                _digest(h, 'raw digest')
                if type(source) is not bytes:
                    raise CacheError('expected immutable raw snapshots')
                size = len(source)
            else:
                _digest(h, 'PT digest')
                size = _uint(source, 'PT length')
            previous = self.entries.get(h) or entries.get(h)
            if previous is not None:
                if previous['size'] != size:
                    raise CacheError('blob length mismatch')
            else:
                if (not plans or used >= self.shard_bytes or used + size > self.shard_bytes
                        or size >= self.shard_bytes):
                    plans.append([])
                    used = 0
                name = f'shard-{len(self.shards) + len(plans) - 1:03d}.pack'
                entries[h] = dict(shard=name, offset=used, size=size)
                plans[-1].append((h, source if fd is None else offset, size))
                used += size
            offset += size  # Duplicates still occupy their own spool extent.
        if fd is not None and os.fstat(fd).st_size != offset:
            raise CacheError('private PT spool length mismatch')
        # The DSL hashed its snapshots, not this writer. PT still requires
        # independent verification: deduplication did not read every extent.
        self._hashed_inputs = False
        if not entries:
            return
        chunk, workers = limits.stream_budget(len(plans), fixed_bytes)
        io_slots = BoundedSemaphore(limits.io_depth)
        pool = (ThreadPoolExecutor(max_workers=workers, thread_name_prefix='hefra-pack')
                if workers > 1 else nullcontext())

        def copy(job):
            f, initial, spans = job
            if fd is None:
                return _write_raw_shard(f, initial, spans, io_slots)
            return _copy_spool_shard(fd, f, initial, spans, chunk, io_slots)

        try:
            # The executor joins before closing files on any failure. Windows
            # bound both outstanding futures and open (even completed) files.
            with ExitStack() as files, pool as executor:
                for window in batched(plans, workers):
                    jobs = []
                    for spans in window:
                        if self._file is not None and not jobs:
                            f, initial = self._file, self._hash.copy()
                        else:
                            f = files.enter_context(self._temporary(buffering=0))
                            initial = sha256()
                        jobs.append((f, initial, spans))
                    results = map(copy, jobs) if executor is None else executor.map(copy, jobs)
                    for (f, _, spans), whole in zip(jobs, results, strict=True):
                        self._file, self._hash = f, whole
                        self._name = f'shard-{len(self.shards):03d}.pack'
                        self._size += sum(size for _, _, size in spans)
                        if spans is not plans[-1] or self._size >= self.shard_bytes:
                            with io_slots:
                                self._finish_shard()
                    files.pop_all()  # sealed files closed; only the tail may remain open
            self.entries.update(entries)
        except BaseException:
            self._abort_batch()
            raise

    def _abort_batch(self):
        if self._aborted:
            return
        self._closed = self._aborted = True
        if self._file is not None:
            self._file.close()
            self._file = None
        self.entries.clear()
        for name in self._published:
            (self.directory / name).unlink(missing_ok=True)

    def _append(self, chunks, size, verified, expected):
        if self._closed:
            raise CacheError('pack writer is closed')
        self._flush_raw()  # preserve order across synchronous file snapshots
        if verified in self.entries:
            if self.entries[verified]['size'] != size:
                raise CacheError('blob length mismatch')
            return verified
        if self._size + size > self.shard_bytes or size >= self.shard_bytes:
            self._finish_shard()
        new_shard = self._file is None
        if new_shard:
            self._file = self._temporary()
            self._name = f'shard-{len(self.shards):03d}.pack'
            self._hash = sha256()
        blob = None if verified else sha256()
        shard = self._hash.copy()
        total = 0
        try:
            for chunk in chunks:
                if not isinstance(chunk, bytes):
                    raise CacheError('expected a binary stream')
                total += len(chunk)
                if total > size:
                    raise CacheError('blob length mismatch')
                if blob is not None:
                    blob.update(chunk)
                shard.update(chunk)
                if self._file.write(chunk) != len(chunk):
                    raise OSError('short pack shard write')
            h = verified or blob.hexdigest()
            if total != size:
                raise CacheError('blob length mismatch')
            if expected is not None and expected != h:
                raise CacheError('blob digest mismatch')
            if h in self.entries:
                return h
            self.entries[h] = dict(shard=self._name, offset=self._size, size=size)
            self._hash, self._size = shard, self._size + size
        finally:
            if self._hash is not shard:  # duplicate stream or failed expectation
                if new_shard:
                    self._file.close()
                    self._file = None
                else:
                    self._file.truncate(self._size)
                    self._file.seek(self._size)
        if self._size >= self.shard_bytes:
            self._finish_shard()
        return h


def _parse_pack(data):
    index = json.loads(data)
    _record(index, 'pack index', ('version', 'shards', 'entries'))
    if canonical_json(index) != data or type(index['version']) is not int or index['version'] != 1:
        raise CacheError('expected canonical pack index version 1')
    shards, groups = {}, {}
    for i, shard in enumerate(_array(index['shards'], 'shards')):
        _record(shard, 'shard', ('name', 'byte_len', 'sha256'))
        name = shard['name']
        if name != f'shard-{i:03d}.pack':
            raise CacheError('invalid shard name or order')
        _digest(shard['sha256'], 'shard SHA-256')
        _uint(shard['byte_len'], 'shard byte_len')
        shards[name], groups[name] = shard, []
    entries = _object(index['entries'], 'entries')
    for h, entry in entries.items():
        _digest(h, 'blob SHA-256')
        _record(entry, 'pack entry', ('shard', 'offset', 'size'))
        name = _text(entry['shard'], 'shard')
        off, size = _uint(entry['offset'], 'offset'), _uint(entry['size'], 'size')
        if name not in shards or off + size > shards[name]['byte_len']:
            raise CacheError('pack entry out of bounds')
        groups[name].append((off, size, h))
    for name, spans in groups.items():
        spans.sort()
        end = 0
        for off, size, _ in spans:
            if off != end:
                raise CacheError('overlapping or discontiguous pack entries')
            end += size
        if not spans or end != shards[name]['byte_len']:
            raise CacheError('incomplete pack shard')
    return shards, entries, groups


class ContentStore:
    """Immutable loose blobs and/or a v1 pack; loose files take precedence."""

    def __init__(self, directory, *, durable: bool = True):
        if type(durable) is not bool:
            raise ValueError("durable must be a boolean")
        self.directory = Path(directory)
        self.durable = durable
        self._pack = self._index_stamp = None

    def sync(self) -> None:
        """Flush directory metadata once at a publication boundary."""
        if not self.directory.is_dir():
            return
        directory_fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def path(self, content_sha256: str) -> Path:
        return self.directory / f"{_digest(content_sha256, 'content_sha256')}.bin"

    def _index(self):
        path = self.directory / _PACK_INDEX
        try:
            st = path.lstat()
        except FileNotFoundError:
            if self._pack is not None:
                raise CacheError('missing pack index') from None
            return {}, {}, {}
        if not stat.S_ISDIR(self.directory.lstat().st_mode) or not stat.S_ISREG(st.st_mode):
            raise CacheError('expected a regular pack index and directory')
        stamp = st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
        if stamp != self._index_stamp:
            with _open_regular(path, st.st_size) as f:
                try:
                    pack = _parse_pack(f.read())
                except (ValueError, RecursionError) as exc:
                    raise CacheError(f'invalid pack index: {exc}') from exc
            # A hard-link publication can change ctime but never the index.
            if self._pack is not None and pack != self._pack:
                raise CacheError('immutable pack index changed')
            self._pack, self._index_stamp = pack, stamp
        return self._pack

    def packed_ranges(self):
        """Snapshot packed sources for batch readers of an immutable store."""
        shards, entries, _ = self._index()
        if not entries:
            return {}
        for name, shard in shards.items():
            _regular(self.directory / name, shard['byte_len'])
        loose = set(os.listdir(self.directory))
        return {h: BlobRange(self.directory / e['shard'], e['offset'], e['size'], shards[e['shard']]['byte_len'])
                for h, e in entries.items() if f'{h}.bin' not in loose}

    def __contains__(self, digest):
        path = self.path(digest)
        return path.exists() or path.is_symlink() or digest in self._index()[1]

    def validate(self, content_sha256: str, expected_size: int, *,
                 offset: int = 0, length: int | None = None) -> Path | BlobRange:
        """Check a manifest reference and optional span without opening the payload."""
        path = self.path(content_sha256)
        _uint(expected_size, 'expected_size')
        _uint(offset, 'offset')
        if length is not None:
            _uint(length, 'length')
        if offset > expected_size or (length is not None and length > expected_size - offset):
            raise CacheError('blob span out of bounds')
        if self.directory.is_symlink():
            raise CacheError('expected a regular blob directory')
        if path.exists() or path.is_symlink():
            _regular(path, expected_size)
            return path
        try:
            shards, entries, _ = self._index()
            entry = entries[content_sha256]
        except (FileNotFoundError, KeyError) as exc:
            raise CacheError(f'missing blob: {path}') from exc
        if entry['size'] != expected_size:
            raise CacheError('blob length mismatch in pack index')
        name = entry['shard']
        size = shards[name]['byte_len']
        _regular(self.directory / name, size)
        return BlobRange(self.directory / name, entry['offset'], expected_size, size)

    def open_range(self, content_sha256, expected_size):
        """Return the physical (path, base offset, byte count) for a borrowed FD range."""
        source = self.validate(content_sha256, expected_size)
        if isinstance(source, BlobRange):
            return source.path, source.offset, source.size
        return source, 0, expected_size

    def read_bytes(self, content_sha256, expected_size):
        source = self.validate(content_sha256, expected_size)
        with blob_reader() as read:
            data = read(source, expected_size)
        if len(data) != expected_size or sha256(data).hexdigest() != content_sha256:
            raise CacheError('blob length or digest mismatch')
        return data

    def check_inventory(self, references):
        """Gate 1B: exact inventory, one stat per physical file, no payload reads."""
        shards, entries, _ = self._index()
        files = set(shards)
        if shards:
            files.add(_PACK_INDEX)
        for name, shard in shards.items():
            _regular(self.directory / name, shard['byte_len'])
        seen = {}
        for h, size in references:
            _uint(size, 'blob length')
            if h in seen and seen[h] != size:
                raise CacheError('conflicting blob lengths')
            seen[h] = size
        if entries.keys() - seen.keys():
            raise CacheError('unexpected packed blobs')
        for h, size in seen.items():
            if h in entries:
                if entries[h]['size'] != size:
                    raise CacheError('blob length mismatch in pack index')
            else:
                path = self.path(h)
                _regular(path, size)
                files.add(path.name)
        if set(os.listdir(self.directory)) != files:
            raise CacheError(f'unexpected {self.directory.name} blobs')

    def verify_all_shards(self, workers=None):
        """One sequential read per shard; bind both the shard and every indexed range."""
        shards, _, groups = self._index()
        if {p.name for p in self.directory.glob('*.pack')} != shards.keys():
            raise CacheError('unexpected or missing pack shard')

        def check(name):
            shard = shards[name]
            path = self.directory / name
            _regular(path, shard['byte_len'])
            whole = sha256()
            with _open_regular(path, shard['byte_len']) as f:
                for _, remaining, expected in groups[name]:
                    blob = sha256()
                    while remaining:
                        chunk = f.read(min(_CHUNK_SIZE, remaining))
                        if not chunk:
                            raise CacheError('truncated pack shard')
                        blob.update(chunk)
                        whole.update(chunk)
                        remaining -= len(chunk)
                    if blob.hexdigest() != expected:
                        raise CacheError('packed blob digest mismatch')
                if f.read(1) or whole.hexdigest() != shard['sha256']:
                    raise CacheError('shard length or digest mismatch')

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(check, shards):
                pass

    def put_bytes(self, data: bytes, *, expected_sha256: str | None = None,
                  expected_size: int | None = None, verified_sha256: str | None = None) -> str:
        """Publish an immutable bytes payload in one write without BytesIO chunking."""
        if not isinstance(data, bytes):
            raise CacheError("expected immutable bytes")
        if expected_sha256 is not None:
            _digest(expected_sha256, "expected_sha256")
        if expected_size is not None:
            _uint(expected_size, "expected_size")
        size = len(data)
        if expected_size is not None and size != expected_size:
            raise CacheError(f"blob length mismatch: expected {expected_size}, got {size}")
        if verified_sha256 is not None:
            digest = _digest(verified_sha256, "verified_sha256")
        else:
            digest = sha256(data).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise CacheError(f"blob digest mismatch: expected {expected_sha256}, got {digest}")
        target = self.path(digest)
        if target.exists() or target.is_symlink():
            self.validate(digest, size)
            return digest
        self.directory.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=self.directory, prefix='.blob-')
        temporary = Path(name)
        try:
            with os.fdopen(fd, 'wb') as output:
                output.write(data)
                output.flush()
                os.fchmod(output.fileno(), 0o444)
                if self.durable:
                    os.fsync(output.fileno())
            self._publish_temp(temporary, digest, size)
            return digest
        finally:
            temporary.unlink(missing_ok=True)

    def put(self, stream: BinaryIO, *, expected_sha256: str | None = None,
            expected_size: int | None = None) -> str:
        """Hash/copy stream once and publish only after verifying expectations."""
        return self._put(stream, expected_sha256, expected_size)

    def _publish_temp(self, temporary: Path, digest: str, size: int) -> None:
        # Serialize no-replace publication between cooperating writers.
        # Lock the directory inode, so raw_blobs contains no lock file.
        directory_fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX)
            target = self.path(digest)
            if target.exists() or target.is_symlink():
                self.validate(digest, size)
            else:
                temporary.rename(target)
        finally:
            os.close(directory_fd)

    def _put(self, stream, expected_sha256, expected_size, check_source=None):
        if expected_sha256 is not None:
            _digest(expected_sha256, "expected_sha256")
        if expected_size is not None:
            _uint(expected_size, "expected_size")
        self.directory.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=self.directory, prefix='.blob-')
        temporary = Path(name)
        try:
            with os.fdopen(fd, 'wb') as output:
                digest, size = _stream_digest(stream, output, expected_size=expected_size)
                if check_source is not None:
                    check_source()
                if expected_sha256 is not None and digest != expected_sha256:
                    raise CacheError(f"blob digest mismatch: expected {expected_sha256}, got {digest}")
                output.flush()
                os.fchmod(output.fileno(), 0o444)
                if self.durable:
                    os.fsync(output.fileno())
            self._publish_temp(temporary, digest, size)
            return digest
        finally:
            temporary.unlink(missing_ok=True)


def _mount_scope(fd):
    """Scope Linux mount IDs to this boot and mount namespace; otherwise miss."""
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
        namespace = os.stat("/proc/self/ns/mnt")
        with Path(f"/proc/self/fdinfo/{fd}").open(encoding="ascii") as info:
            for line in info:
                if line.startswith("mnt_id:"):
                    mount = line.split(":", 1)[1].strip()
                    if mount.isdecimal():
                        return f"{boot}:{namespace.st_dev}:{namespace.st_ino}:{mount}"
    except OSError:
        pass
    return None


def _snapshot(fd):
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode):
        raise CacheError("raw source is not a regular file")
    return {field: getattr(info, f"st_{field}") for field in _STAT_FIELDS}


def _reject_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key in stat index")
    return result


class StatIndex:
    """Persistent metadata fast path for local editable raw weights.

    The default two-second racy window is conservative for local filesystems;
    configure a wider window if the filesystem clock granularity or skew
    requires it. Racy entries are never trusted, even after they age: a fresh
    stable observation must replace them. Unsupported mount identity means no
    metadata reuse. As with other stat caches, the source filesystem must
    expose edits through ctime/mtime on that timescale.
    """

    def __init__(self, path, *, racy_window_ns: int = 2_000_000_000):
        self.path = Path(path)
        self.racy_window_ns = _uint(racy_window_ns, "racy_window_ns")

    def _load(self):
        try:
            data = json.loads(self.path.read_bytes(), object_pairs_hook=_unique_object,
                              parse_constant=_reject_constant)
            if (type(data) is dict and type(data.get("version")) is int and data["version"] == 1
                    and type(data.get("racy_window_ns")) is int
                    and data["racy_window_ns"] == self.racy_window_ns
                    and type(data.get("mounts")) is dict):
                return data["mounts"]
        except (FileNotFoundError, ValueError, RecursionError):
            # The index is only a memo; it can be regenerated from the source.
            pass
        return {}

    def _save_entry(self, scope, path, entry):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # The lock inode remains stable across atomic replacement of the JSON.
        with self.path.with_name(self.path.name + ".lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            mounts = self._load()
            if type(mounts.get(scope)) is not dict:
                mounts[scope] = {}
            mounts[scope][path] = entry
            data = {"version": 1, "racy_window_ns": self.racy_window_ns, "mounts": mounts}
            with tempfile.NamedTemporaryFile(dir=self.path.parent, prefix=".stat-", delete=False) as tmp:
                temporary = Path(tmp.name)
                try:
                    # Filesystem paths may contain surrogate-escaped bytes.
                    tmp.write(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode("ascii"))
                    tmp.close()
                    os.replace(temporary, self.path)
                finally:
                    temporary.unlink(missing_ok=True)

    def digest(self, path, *, store: ContentStore | PackWriter | None = None, expected_size: int | None = None) -> str:
        """Return a raw file's SHA-256, optionally copying it into an immutable store.

        With store supplied, the copy's bytes determine the identity and are
        hashed in the same pass. If the open file changes while streaming, no
        blob or index entry is published for that observation.
        """
        canonical = str(Path(path).resolve(strict=True))
        # A standalone index may canonicalize aliases. When ingesting a
        # witness, check the actual supplied leaf without following a link.
        source = canonical if store is None else path
        with os.fdopen(os.open(source, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), "rb") as stream:
            fd = stream.fileno()
            scope = _mount_scope(fd)
            entries = self._load().get(scope) if scope is not None else None
            entry = entries.get(canonical) if type(entries) is dict else None
            started_ns = time.time_ns()
            before = _snapshot(fd)
            if expected_size is not None and _uint(expected_size, 'expected_size') != before['size']:
                raise CacheError('raw source byte length does not match its declared shape and dtype')
            if (type(entry) is dict and entry.get("racy_flag") is False
                    and all(type(entry.get(k)) is int and entry[k] == v for k, v in before.items())):
                try:
                    known = _digest(entry.get("content_sha256"), "content_sha256")
                except ValueError:
                    pass
                else:
                    if store is None:
                        return known
                    if isinstance(store, PackWriter):
                        if known in store.entries and store.entries[known]['size'] == before['size']:
                            return known
                    elif known in store:
                        store.validate(known, before['size'])
                        return known

            def check_source():
                if _snapshot(fd) != before:
                    raise CacheError(f"raw source changed while reading: {canonical}")

            if store is not None:
                digest = store._put(stream, None, before["size"], check_source)
            else:
                digest, _ = _stream_digest(stream, expected_size=before["size"])
                check_source()
            if scope is not None:
                racy = max(before["mtime_ns"], before["ctime_ns"]) >= started_ns - self.racy_window_ns
                self._save_entry(scope, canonical, dict(before, racy_flag=racy, content_sha256=digest))
            return digest


def _raw_ref(ref, *, with_size=False):
    fields = ("sha256", "shape", "dtype", "size") if with_size else ("sha256", "shape", "dtype")
    _record(ref, "raw reference", fields)
    _digest(ref["sha256"], "raw sha256")
    _shape(ref["shape"])
    _text(ref["dtype"], "dtype")
    if with_size:
        _uint(ref["size"], "size")


def stage1_key(*, source_ir, raw_weights, input_contract, output_budget,
               orchestration_contract, parameter_catalog, basis_at_level, security_policy,
               rel_tol, rn64_version, planning_version, analysis_version, encoder_convention,
               nonlinear_recipes, custom_calls, passes, extensions, hefra_build_id) -> str:
    """Build a logical Stage 1 key. Recipe digests can cover canonical manifests.

    Route A references the checked RNS template; Route B references only its
    logical import. Pass options, policies and contracts are logical data.
    """
    fields = locals().copy()
    if type(source_ir) is str:
        source_ir = source_ir.encode("utf-8")
    fields["source_ir"] = _byte_digest(source_ir, "source_ir")
    for ref in _array(raw_weights, "raw_weights"):
        _raw_ref(ref)
    if (type(rel_tol) not in (int, float) or rel_tol < 0
            or (type(rel_tol) is float and not math.isfinite(rel_tol))):
        raise ValueError("rel_tol: expected a finite nonnegative number")
    for name in ("rn64_version", "planning_version", "analysis_version", "encoder_convention", "hefra_build_id"):
        _text(fields[name], name)
    for recipe in _array(nonlinear_recipes, "nonlinear_recipes"):
        digests = ("recipe_sha256", "coefficients_sha256", "template_sha256", "evidence_sha256")
        _record(recipe, "nonlinear recipe", ("recipe_id", *digests))
        _text(recipe["recipe_id"], "recipe_id")
        for name in digests:
            _digest(recipe[name], name)
    for call in _array(custom_calls, "custom_calls"):
        route = _choice(_object(call, "custom call").get("route"), "route", ("A", "B"))
        implementation = "rns_template_sha256" if route == "A" else "logical_import"
        _record(call, "custom call", ("semantic_id", "contract_sha256", "numerical_transfer_sha256",
                                       "authorization_policy", "route", implementation))
        _text(call["semantic_id"], "semantic_id")
        _digest(call["contract_sha256"], "contract_sha256")
        if call["numerical_transfer_sha256"] is not None:
            _digest(call["numerical_transfer_sha256"], "numerical_transfer_sha256")
        if route == "A":
            _digest(call[implementation], implementation)
        else:
            _text(call[implementation], implementation)
    for item in _array(passes, "passes"):
        _record(item, "pass", ("name", "options"))
        _text(item["name"], "pass name")
        _object(item["options"], "pass options")
    for name, fingerprint in _object(extensions, "extensions").items():
        _text(name, "extension name")
        _text(fingerprint, "extension fingerprint")
    return _key("stage1", fields)


def stage1_root_digest(*, control_artifacts, blob_refs) -> str:
    """Hash verified control bytes and the canonical raw reference list, not payloads."""
    controls = {_text(name, "control artifact name"): _byte_digest(data, name)
                for name, data in _object(control_artifacts, "control_artifacts").items()}
    if not controls:
        raise ValueError("control_artifacts: expected at least one control artifact")
    for ref in _array(blob_refs, "blob_refs"):
        _raw_ref(ref, with_size=True)
    return _key("stage1-root", {"controls": controls, "blob_refs": blob_refs})


def coeff_key(*, raw_sha256, raw_dtype, raw_shape, context_id, slot_map,
              scale_bits, encoder_ver, coeff_format="i64") -> str:
    fields = locals().copy()
    _digest(raw_sha256, "raw_sha256")
    _text(raw_dtype, "raw_dtype")
    _shape(raw_shape)
    _text(context_id, "context_id")
    _scale(scale_bits)
    _text(encoder_ver, "encoder_ver")
    _choice(coeff_format, "coeff_format", ("i64",))
    return _key("coeff", fields)


def pt_key(*, coeff_key, ordered_prime_ids, residue_format, domain, physical_layout) -> str:
    fields = locals().copy()
    _digest(coeff_key, "coeff_key")
    _ids(ordered_prime_ids, "ordered_prime_ids", nonempty=True)
    _choice(residue_format, "residue_format", _RESIDUE_FORMATS)
    _choice(domain, "domain", ("coeff", "ntt"))
    return _key("pt", fields)


def kernel_key(*, dispatch_abi_version, bindings, aliasing, binding_format, launch,
               triple, isa, sm, feature_flags, codegen_options, toolchain_fingerprint,
               build_profile, executable_ir=None, external_kind=None, kernel_bytes=None,
               sidecar_bytes=None) -> str:
    """Use either complete executable IR or actual external kernel and sidecar bytes."""
    fields = {"dispatch_abi_version": _uint(dispatch_abi_version, "dispatch_abi_version"),
              "bindings": bindings, "aliasing": aliasing, "binding_format": binding_format,
              "launch": launch, "triple": _text(triple, "triple"), "isa": _text(isa, "isa"),
              "sm": _uint(sm, "sm") if sm is not None else None,
              "feature_flags": feature_flags, "codegen_options": codegen_options,
              "toolchain_fingerprint": _text(toolchain_fingerprint, "toolchain_fingerprint"),
              "build_profile": _text(build_profile, "build_profile")}
    _ids(feature_flags, "feature_flags")
    _binding_format(binding_format)
    if executable_ir is not None:
        if any(value is not None for value in (external_kind, kernel_bytes, sidecar_bytes)):
            raise ValueError("executable IR and external kernel are mutually exclusive")
        if type(executable_ir) is str:
            executable_ir = executable_ir.encode("utf-8")
        fields["executable_ir_sha256"] = _byte_digest(executable_ir, "executable_ir")
    else:
        fields.update(external_kind=_choice(external_kind, "external_kind", ("cu", "so", "cubin")),
                      kernel_sha256=_byte_digest(kernel_bytes, "kernel_bytes"),
                      sidecar_sha256=_byte_digest(sidecar_bytes, "sidecar_bytes"))
    return _key("kernel", fields)


_PROVIDER_BINDING_FIELDS = ("provider_id", "entry", "contract_sha256", "numerical_transfer_sha256",
                            "static_parameters", "catalog_sha256", "ports", "target", "binding_format")
_PROVIDER_PLAN_FIELDS = ("provider_id", "kernel_sha256", "sidecar_sha256", "subject_sha256",
                         "approval_record_sha256", "approval_policy_sha256", "approval_status",
                         "numerical_conclusion")


def _provider_subject(kernel_bytes, sidecar_bytes, binding):
    _record(binding, "provider binding", _PROVIDER_BINDING_FIELDS)
    for field in ("provider_id", "entry"):
        _text(binding[field], field)
    for field in ("contract_sha256", "catalog_sha256"):
        _digest(binding[field], field)
    if binding["numerical_transfer_sha256"] is not None:
        _digest(binding["numerical_transfer_sha256"], "numerical_transfer_sha256")
    _binding_format(binding["binding_format"])
    identity = {"kernel_sha256": _byte_digest(kernel_bytes, "kernel_bytes"),
                "sidecar_sha256": _byte_digest(sidecar_bytes, "sidecar_bytes")}
    return dict(identity, subject_sha256=_key("provider-subject", dict(identity, binding=binding)))


def provider_approval_subject(*, kernel_bytes: bytes, sidecar_bytes: bytes, binding: dict) -> str:
    """Identify exactly the code, sidecar/tables and binding that an approval covers.

    The normalized binding includes the catalog, ordered port bases and exact
    scales, target, binding format, entry, contracts and static parameters.
    Pass the same immutable byte snapshots that will be packaged.
    """
    return _provider_subject(kernel_bytes, sidecar_bytes, binding)["subject_sha256"]


def provider_plan_identity(*, kernel_bytes: bytes, sidecar_bytes: bytes, binding: dict,
                           trusted_approvals: dict, approval_policy_sha256: str,
                           callsite_conclusion: str) -> dict:
    """Build a Plan provider record after ABI and research authorization checks.

    The compiler supplies the current trusted subject-digest -> approval record
    mapping, never a provider claim. Each record has status 'approved' or
    'revoked', plus any canonical policy-defined evidence. Only an active
    approval satisfies the implementation condition, not the call-site proof.
    Unknown must propagate to dependent outputs and the Plan's final conclusion.
    """
    identity = _provider_subject(kernel_bytes, sidecar_bytes, binding)
    _digest(approval_policy_sha256, "approval_policy_sha256")
    _choice(callsite_conclusion, "callsite_conclusion", _CONCLUSIONS)
    approvals = _object(trusted_approvals, "trusted_approvals")
    for subject, record in approvals.items():
        _digest(subject, "approval subject")
        status = _object(record, "approval record").get("status")
        _choice(status, "approval status", ("approved", "revoked"))
    record = approvals.get(identity["subject_sha256"])
    approval_digest = _key("provider-approval", record) if record is not None else None
    status = record["status"] if record is not None else "unapproved"
    conclusion = callsite_conclusion
    if conclusion == "Proven Safe" and (status != "approved" or binding["numerical_transfer_sha256"] is None):
        conclusion = "Unknown"
    return dict(identity, provider_id=binding["provider_id"], approval_record_sha256=approval_digest,
                approval_policy_sha256=approval_policy_sha256, approval_status=status,
                numerical_conclusion=conclusion)


def _validate_provider(provider):
    _record(provider, "Plan provider", _PROVIDER_PLAN_FIELDS)
    _text(provider["provider_id"], "provider_id")
    for name in ("kernel_sha256", "sidecar_sha256", "subject_sha256", "approval_policy_sha256"):
        _digest(provider[name], name)
    status = _choice(provider["approval_status"], "approval_status", ("approved", "revoked", "unapproved"))
    if status != "unapproved":
        _digest(provider["approval_record_sha256"], "approval_record_sha256")
    elif provider["approval_record_sha256"] is not None:
        raise ValueError("unapproved provider must not have an approval record")
    conclusion = _choice(provider["numerical_conclusion"], "numerical_conclusion", _CONCLUSIONS)
    if status != "approved" and conclusion == "Proven Safe":
        raise ValueError("an unapproved provider cannot be Proven Safe")
    return conclusion


def plan_numerical_conclusion(analysis_conclusion: str, *, providers) -> str:
    """Combine Plan analysis with provider outcomes without upgrading a proof."""
    _choice(analysis_conclusion, "analysis_conclusion", _CONCLUSIONS)
    conclusions = [_validate_provider(provider) for provider in _array(providers, "providers")]
    return max([analysis_conclusion, *conclusions], key=_CONCLUSIONS.index)


def plan_key(*, stage1_root_sha256, target, topology, domain_rank_order, placement, profile,
             residue_format, reduction_width_policy, plain_encode, planner_version, providers,
             budgets, communication, scheduler_version, packer_version, vm_version, kernel_refs,
             derived_blob_refs, import_signatures, hefra_build_id) -> str:
    """Build a Stage 2 key from normalized configs and provider_plan_identity records."""
    fields = locals().copy()
    _digest(stage1_root_sha256, "stage1_root_sha256")
    _choice(residue_format, "residue_format", _RESIDUE_FORMATS)
    _choice(plain_encode, "plain_encode", ("offline_rns", "coeff_gpu", "online_gpu", "auto"))
    for domain, rank_order in _object(domain_rank_order, "domain_rank_order").items():
        _text(domain, "domain ID")
        _ids(rank_order, "domain rank order", nonempty=True)
    for name in ("planner_version", "scheduler_version", "packer_version", "vm_version", "hefra_build_id"):
        _text(fields[name], name)
    for provider in _array(providers, "providers"):
        _validate_provider(provider)
    _record(budgets, "budgets", ("memory_bytes", "workspace_bytes", "inflight_slots"))
    for name, budget in budgets.items():
        if type(budget) is dict and budget:
            for scope, amount in _object(budget, name).items():
                _text(scope, "budget scope")
                _uint(amount, name)
        else:
            _uint(budget, name)
    for digest in _array(kernel_refs, "kernel_refs"):
        _digest(digest, "kernel reference")
    for digest in _array(derived_blob_refs, "derived_blob_refs"):
        _digest(digest, "derived blob reference")
    for name, signature in _object(import_signatures, "import_signatures").items():
        _text(name, "import name")
        _digest(signature, "import signature")
    return _key("plan", fields)
