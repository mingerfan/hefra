"""Trusted, local, cross-target cache of certified Stage 2 i64 coefficients.

A native batch writes directly into an unpublished, fixed-record pack. The
first 64*count bytes are (derivation SHA, payload SHA) pairs. The rest are
count outputs of exactly 8*N bytes each, in that order. No caller-supplied
paths, variable offsets or zero flags. The directory entry commits both the
index and data in one operation; readers never follow a mutable 'latest'.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
import fcntl
from hashlib import sha256
import os
from pathlib import Path
from threading import BoundedSemaphore
import stat
import struct

from ..cache import BlobRange, CacheError, _open_regular, coeff_key


_ROW = struct.Struct('32s32s')
MAX_BATCH = 256


class CoeffCache:
    def __init__(self, directory, ctx, *, overlap=False):
        # This is a derived-value index, not a source of authority for an
        # untrusted cache. Only use an explicitly supplied local cache root.
        root = Path(directory) / 'coeff-v1'
        self.directory = root / ctx.context_id
        for path in (root, self.directory):
            path.mkdir(parents=True, exist_ok=True, mode=0o700)
            st = path.lstat()
            if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
                raise CacheError('expected a private coefficient cache directory')
        self.size = ctx.N * 8
        self._context_id = ctx.context_id
        self._slot_map = ctx.to_dict()['slot_map']
        self._seen = set()
        self._entries = {}
        self._refresh()
        self._stack = ExitStack()
        self._lock = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='hefra-coeff-sync') if overlap else None
        self._pending = None
        self._slot = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        with self._stack:
            self._finish()

    def _finish(self):
        if self._pending is not None:
            pending, self._pending = self._pending, None
            pending.result()

    def batch_limits(self, limits):
        if self._pending is None:
            return limits
        if self._pending.done():
            self._finish()
            return limits
        return replace(limits, jobs=limits.jobs - 1, io_depth=limits.io_depth - 1)

    def _begin_write(self):
        # Readers of previously committed packs need no lock. Only one writer
        # per context can own the two alternating scratch names. The next
        # writer can safely discard either file left behind by a crashed one.
        if self._lock is not None:
            return
        fd = os.open(self.directory, os.O_DIRECTORY | os.O_NOFOLLOW)
        self._stack.callback(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX)
        self._lock = fd
        if self._pool is not None:
            self._stack.enter_context(self._pool)
        for slot in (0, 1):
            (self.directory / f'.partial-{slot}').unlink(missing_ok=True)
        self._refresh()  # another compiler may have won the race

    def derivation(self, raw_sha256, raw_size, scale_bits):
        # context_id commits N and the complete slot/encoding convention. A
        # scratch modulus, selected SM or final residue width cannot change i64.
        return coeff_key(raw_sha256=raw_sha256, raw_dtype='f64_le', raw_shape=[raw_size // 8],
                         context_id=self._context_id, slot_map=self._slot_map, scale_bits=scale_bits,
                         encoder_ver='ckks-certified-compact-real-i64-le-v1')

    def _refresh(self):
        for path in self.directory.glob('*.pack'):
            if path in self._seen:
                continue
            st = path.lstat()
            count, remainder = divmod(st.st_size, self.size + _ROW.size)
            if (not stat.S_ISREG(st.st_mode) or st.st_mode & 0o222 or remainder
                    or not 1 <= count <= MAX_BATCH):
                raise CacheError('invalid coefficient pack type or length')
            start = count * _ROW.size
            index = BlobRange(path, 0, start, st.st_size).read_bytes()
            if path.name != sha256(index).hexdigest() + '.pack':
                raise CacheError('coefficient pack index digest mismatch')
            for i, (key, digest) in enumerate(_ROW.iter_unpack(index)):
                span = BlobRange(path, start + i*self.size, self.size, st.st_size)
                if key in self._entries:
                    raise CacheError('conflicting coefficient derivation')
                self._entries[key] = digest.hex(), span
            self._seen.add(path)

    def _publish(self, missing, encode, verify):
        # Pipeline at most one durable commit with the next FFT batch. Keep
        # only the paths and length in the future, never the source snapshots.
        tmp = self.directory / f'.partial-{self._slot}'
        self._slot ^= 1
        try:
            with tmp.open('xb+', buffering=0) as f:
                count = len(missing)
                start = count * _ROW.size
                outputs = [(f.fileno(), start + i*self.size, self.size) for i in range(count)]
                digests = encode([i for i, _ in missing], outputs)
                index = b''.join(_ROW.pack(key, bytes.fromhex(h))
                                 for (_, key), h in zip(missing, digests, strict=True))
                length = start + self.size*count
                if f.write(index) != start or f.seek(0, os.SEEK_END) != length:
                    raise CacheError('incomplete coefficient pack')
                os.fchmod(f.fileno(), 0o400)
                verify([(h, BlobRange(tmp, start + i*self.size, self.size, length)) for i, h in enumerate(digests)])
            path = self.directory / (sha256(index).hexdigest() + '.pack')
            self._finish()
            if self._pool is None:
                self._commit(tmp, path, length)
            else:
                self._pending = self._pool.submit(self._commit, tmp, path, length)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        for i, (_, key) in enumerate(missing):
            self._entries[key] = digests[i], BlobRange(path, start + i*self.size, self.size, length)
        self._seen.add(path)

    def _commit(self, tmp, path, length):
        try:
            with _open_regular(tmp, length) as f:
                os.fsync(f.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        os.fsync(self._lock)

    def resolve(self, keys, encode, workers, io_depth):
        """Resolve disjoint batches. Consume returned spans only after __exit__."""
        keys = list(map(bytes.fromhex, keys))
        if not 1 <= len(keys) <= MAX_BATCH or len(set(keys)) != len(keys):
            raise CacheError('invalid coefficient batch')
        reads = BoundedSemaphore(io_depth)

        def check(entry):
            digest, span = entry
            with reads:
                data = span.read_bytes()
            if sha256(data).hexdigest() != digest:
                raise CacheError('coefficient pack payload digest mismatch')

        def verify(entries):
            if min(workers, len(entries)) <= 1:
                for entry in entries:
                    check(entry)
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    list(pool.map(check, entries))

        # Even zero-folded results are checked. Live ranges are checked again
        # when copied to final slabs, not trusted across a later reopen.
        if any(k not in self._entries for k in keys):
            self._begin_write()
        missing = [(i, k) for i, k in enumerate(keys) if k not in self._entries]
        verify([self._entries[k] for k in keys if k in self._entries])
        if missing:
            self._publish(missing, encode, verify)

        return [self._entries[k] for k in keys]
