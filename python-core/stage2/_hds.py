"""HDS1 wire layout and independent table/recording budgets (no native imports)."""
from itertools import chain
from struct import Struct

HEADER = Struct('<4sIIIQ')
INDEXED_HEADER = Struct('<4sIIIQII')
ID = Struct('<I')
MAX_BYTES = 64 << 20
MAX_DESCRIPTORS = 1 << 18
MAX_SCHEDULE_SITES = 1 << 21
MAX_ASYNC_RANGE = 1 << 18


def record_bytes(launch):
    """Expanded cost of one static CUDA launch, including its entry name."""
    return 56 + 48 * len(launch.bindings) + 1 + len(launch.name) + 8 * len(launch.constants)


def encode_static(records, count, *, launches=None):
    """Intern complete v3 CUDA records. Never construct an oversized flat table."""
    if not 0 < count <= MAX_SCHEDULE_SITES:
        raise ValueError(f'invalid HDS1 schedule length: {count}')
    # Keep the streaming oracle for unbounded generators, scaled test budgets
    # and pure Python users. Compiler launches use compact, pre-wire columns.
    if (MAX_BYTES, MAX_DESCRIPTORS, MAX_SCHEDULE_SITES) == (64 << 20, 1 << 18, 1 << 21):
        from . import _cpp_physical
        mode = _cpp_physical.backend()
        if mode != 'python' and (launches is not None or
                                 isinstance(records, (tuple, list)) and sum(map(len, records)) <= MAX_BYTES):
            table = (_cpp_physical.cuda_hds(*launches) if launches is not None
                     else _cpp_physical.hds(records, count))
            if mode == 'shadow' and table != _encode_static(records, count):
                raise AssertionError('HDS1 bytes differ from Python')
            return table
    return _encode_static(records, count)


def _encode_static(records, count):
    ids = {}
    schedule = bytearray()
    flat = HEADER.size
    overhead = INDEXED_HEADER.size + ID.size * count
    size = 0
    for record in records:
        flat += len(record)
        index = ids.get(record)
        if index is None:
            index = ids[record] = len(ids)
            size += len(record)
        # Both sizes are monotone. Don't reject a nearly full v3 table
        # just because adding the index would put it over the limit.
        flat_ok = count <= MAX_DESCRIPTORS and flat <= MAX_BYTES
        indexed_ok = len(ids) <= MAX_DESCRIPTORS and overhead + size <= MAX_BYTES
        if not flat_ok and not indexed_ok:
            raise ValueError(f'HDS1 table exceeds capacity: sites={count}, descriptors={len(ids)}, '
                             f'descriptor_bytes={size} so far (max {MAX_DESCRIPTORS} descriptors, 64 MiB)')
        schedule.extend(ID.pack(index))
    if len(schedule) != ID.size * count:
        raise ValueError('HDS1 record count mismatch')
    if count <= MAX_DESCRIPTORS and flat <= min(overhead + size, MAX_BYTES):
        header = HEADER.pack(b'HDS1', 3, 0, count, 0)
        pool = tuple(ids)
        return b''.join(chain((header,), (pool[i] for i, in ID.iter_unpack(schedule))))
    header = INDEXED_HEADER.pack(b'HDS1', 4, 0, count, 0, len(ids), size)
    return b''.join(chain((header,), ids, (schedule,)))


def layout(table):
    """Read the envelope only. Kernel, span and reference checks belong to Runtime."""
    if len(table) < HEADER.size:
        raise ValueError('truncated HDS1 dispatch table')
    magic, version, flags, sites, _ = HEADER.unpack_from(table)
    if magic != b'HDS1' or version not in (1, 2, 3, 4) or flags or not sites or len(table) > MAX_BYTES:
        raise ValueError('invalid HDS1 dispatch header')
    if version == 4:
        if len(table) < INDEXED_HEADER.size:
            raise ValueError('truncated HDS1 dictionary header')
        descriptors, size = INDEXED_HEADER.unpack_from(table)[-2:]
        if (sites > MAX_SCHEDULE_SITES or not 0 < descriptors <= min(sites, MAX_DESCRIPTORS, size // 58)
                or INDEXED_HEADER.size + size + ID.size * sites != len(table)):
            raise ValueError('invalid HDS1 dictionary size')
        return version, sites, descriptors, INDEXED_HEADER.size
    if sites > MAX_DESCRIPTORS or (version == 2 and (sites > 16384 or len(table) > 16 << 20)):
        raise ValueError('invalid HDS1 dispatch header')
    return version, sites, sites, HEADER.size
