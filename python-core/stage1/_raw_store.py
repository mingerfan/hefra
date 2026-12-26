"""Gate 1A reads snapshots by SSA content ID, never by an author's pathname."""
from contextlib import ExitStack, contextmanager
import os
import resource
import tempfile
from typing import NamedTuple

from ..cache import BlobRange, ContentStore, PackWriter, _open_regular
from ._native_data import Stage1Error, require


class StoredRaw(NamedTuple):
    """The trace's immutable content binding, with no author pathname."""
    digest: str
    size: int


def file_witness(sources, key, digest, size, refs=None):
    """One raw_id must denote the same content on every visible SSA edge."""
    if sources is not None:
        if key not in sources or type(sources[key]) is bytes:
            return False
        if type(sources[key]) is StoredRaw:
            require(sources[key] == (digest, size), 'constant content mismatch')
    if refs is not None:
        ref = StoredRaw(digest, size)
        require(refs.setdefault(key, ref) == ref, 'constant content mismatch')
    return True


def read_store(store):
    if type(store) is PackWriter:
        require(store._closed and not store._aborted, 'expected a sealed raw pack')
        return ContentStore(store.directory, durable=False)
    require(store is None or type(store) is ContentStore, 'expected a ContentStore or sealed PackWriter')
    return store


def read_literal(store, digest, size):
    try:
        # One bounded read. ContentStore checks length and hashes the same
        # immutable bytes that NumPy will view, including for a packed range.
        return store.read_bytes(digest, size)
    except (OSError, ValueError) as exc:
        raise Stage1Error('constant content mismatch') from exc


@contextmanager
def borrow_literals(store, refs):
    """Pin one fd per physical file for the synchronous native batch.

    If many loose files would exhaust the process, stream the excess into
    one private temporary file. The native consumer still checks each SSA
    digest against the actual bytes it uses, including spooled ranges.
    """
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    budget = 128 if soft == resource.RLIM_INFINITY else min(128, soft // 4)
    if soft != resource.RLIM_INFINITY:
        try:
            budget = min(budget, soft - len(os.listdir('/proc/self/fd')) - 4)
        except OSError:
            pass  # Without procfs, still leave three quarters for the caller.
    files, ranges, inputs = {}, {}, {}
    spool = None
    with ExitStack() as stack:
        def borrow(digest, size):
            nonlocal spool
            try:
                src = store.validate(digest, size)
            except (OSError, ValueError):
                # Every legal raw tensor has positive length. Keep a failing
                # span in the table so native reports the length error at
                # this SSA, after any earlier rejection. Omitting the key
                # would instead turn a broken witness into an unbound input.
                return b''
            span = src if isinstance(src, BlobRange) else BlobRange(src, 0, size, size)
            file = span.path, span.shard_size
            if file not in files and len(files) < budget:
                files[file] = stack.enter_context(_open_regular(*file))
            if file in files:
                return files[file].fileno(), span.offset, size
            if spool is None:
                spool = stack.enter_context(tempfile.TemporaryFile())
            offset = spool.tell()
            with span.open(buffering=0) as stream:
                while chunk := stream.read(64 << 10):
                    spool.write(chunk)
            require(spool.tell() - offset == size, 'constant content mismatch')
            return spool.fileno(), offset, size

        try:
            for key, ref in refs.items():
                if ref not in ranges:
                    ranges[ref] = borrow(*ref)
                inputs[key] = ranges[ref]
            if spool is not None:
                spool.flush()
        except (OSError, ValueError) as exc:
            raise Stage1Error('constant content mismatch') from exc
        yield inputs
