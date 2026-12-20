"""Private offline encoder ABI. No native import until the first batch.

HOFF v1, little endian: magic, version, task count, basis word count;
40 bytes/task (ordinal, kind, N, residue width in bytes, Q/P counts, flags,
basis word offset, binary64 scale), followed by ordered u64 Q||P words.
Input and output buffers are indexed by ordinal. b'' requests an in-memory
output. FD ranges must be private/stable until return; the caller publishes
only on success. HORP v1 returns count, unique count, LSB-first zero bitmap,
then (ordinal, first equivalent ordinal, byte length, SHA-256) per item.
The third CAPI span concatenates only the requested in-memory results.
"""

from dataclasses import dataclass
from hashlib import sha256
import os
import struct
import sys

from .compile_limits import CompileLimits, read_compile_limits
from .compiler_abi import compiler_backend

_HEADER = struct.Struct('<4sIII')
_TASK = struct.Struct('<8Id')
_ROW = struct.Struct('<IIQ32s')
_KINDS = {'wide': 1, 'coeff': 2, 'scalar': 3}
FileRange = tuple[int, int, int]


def offline_backend():
    # Only this track has graduated from the F0 python default.
    return compiler_backend() if 'HEFRA_COMPILER_BACKEND' in os.environ else 'native'


def _length(data):
    if type(data) is bytes:
        return len(data)
    if (type(data) is not tuple or len(data) != 3 or any(type(x) is not int or x < 0 for x in data)
            or data[0] >= 1 << 31 or data[1] + data[2] >= 1 << 63):
        raise ValueError('expected bytes or a borrowed (fd, offset, size)')
    return data[2]


@dataclass(frozen=True, slots=True)
class OfflineTask:
    """wide: full f64/c128 slots; scalar: one c128; coeff: compact f64.

    Coeff uses a single scratch modulus, never a centered-capacity check.
    QP wide requests always replay COEFF_TO_NTT, regardless of replay.
    """
    kind: str
    n: int
    q: tuple[int, ...]
    scale: float
    data: bytes | FileRange
    p: tuple[int, ...] = ()
    word_bytes: int = 8
    complex_slots: bool = False
    replay: bool = False

    def __post_init__(self):
        n, width = self.n, self.word_bytes
        if (self.kind not in _KINDS or type(n) is not int or not 2 <= n <= 65536 or n & (n-1)
                or type(width) is not int or width not in (4, 8) or type(self.complex_slots) is not bool
                or type(self.replay) is not bool):
            raise ValueError('invalid offline kind, degree, flags or word width')
        if type(self.scale) not in (float, int) or not 0 < self.scale <= sys.float_info.max:
            raise ValueError('expected positive finite binary64 scale')
        object.__setattr__(self, 'scale', float(self.scale))
        if type(self.q) is not tuple or type(self.p) is not tuple or not self.q or len(self.q) + len(self.p) > 1024:
            raise ValueError('invalid ordered basis')
        primes = self.q + self.p
        if (any(type(q) is not int or not 2 < q < 1 << min(8*width, 60) or q % (2*n) != 1 for q in primes)
                or len(set(primes)) != len(primes)):
            raise ValueError('invalid modulus for ring or width')
        length = _length(self.data)
        if self.kind != 'wide' and (self.p or self.complex_slots or self.replay):
            raise ValueError('only wide tasks accept P or flags')
        if self.kind == 'wide' and length != n * (8 if self.complex_slots else 4):
            raise ValueError('expected exactly N/2 slots')
        if self.kind == 'scalar' and length != 16:
            raise ValueError('expected one complex128 scalar')
        if self.kind == 'coeff' and (len(self.q) != 1 or not 0 < length <= n*4 or length % 8):
            raise ValueError('expected compact f64 slots and one scratch modulus')

    @property
    def size(self):
        return self.n * (8 if self.kind == 'coeff' else self.word_bytes * (len(self.q) + len(self.p)))


@dataclass(frozen=True, slots=True)
class OfflineResult:
    ordinal: int
    first: int
    size: int
    sha256: str
    is_zero: bool
    data: bytes | None


def _control(tasks):
    words = sum(len(t.q) + len(t.p) for t in tasks)
    table = bytearray(_HEADER.pack(b'HOFF', 1, len(tasks), words))
    pool = bytearray()
    for i, t in enumerate(tasks):
        table.extend(_TASK.pack(i, _KINDS[t.kind], t.n, t.word_bytes, len(t.q), len(t.p),
                                t.complex_slots | (t.replay << 1), len(pool)//8, t.scale))
        pool.extend(struct.pack(f'<{len(t.q)+len(t.p)}Q', *t.q, *t.p))
    table.extend(pool)
    return bytes(table)


def worker_scratch(n, limbs, word_bytes, *, reference=False):
    """Per-worker bound, also usable before reading a batch of input snapshots."""
    peak = 32768 + 32*limbs + n*(128 + limbs*(16 + 2*word_bytes))
    if reference:  # serial NumPy u64 oracle, optional replay + conversion
        peak = max(peak, 65536 + n*(192 + 64*limbs))
    return peak


def _workers(tasks, limits, retained, *, reference=False):
    # Same upper bounds as Batch.cpp. Include Python rows and marshalling;
    # native code independently enforces admission even for raw CAPI users.
    fixed = 8192 + 2*retained + len(tasks)*2048
    peak = 0
    for t in tasks:
        limbs = len(t.q) + len(t.p)
        fixed += 128 + 32*limbs + (len(t.data) if type(t.data) is bytes else 0)
        peak = max(peak, worker_scratch(t.n, limbs, t.word_bytes, reference=reference))
    workers = limits.worker_budget(len(tasks), peak, fixed)
    if not workers:
        raise MemoryError(f'offline batch needs at least {fixed+peak} working bytes')
    return workers


def fits_in_memory(tasks, limits, backend):
    """Check before allocating a private spool or entering native code."""
    try:
        _workers(tasks, limits, sum(t.size for t in tasks), reference=backend != 'native')
    except MemoryError:
        return False
    return True


def _native(tasks, outputs, limits):
    from ..mlir import _registration
    report, module, payload = _registration._offline_run_v1(
        _control(tasks), tuple(t.data for t in tasks), outputs, limits)
    count = len(tasks)
    bitmap = (count+7)//8
    if module is not None or len(report) != _HEADER.size + bitmap + count*_ROW.size:
        raise RuntimeError('invalid offline result length')
    magic, version, total, unique = _HEADER.unpack_from(report)
    if (magic, version, total) != (b'HORP', 1, count):
        raise RuntimeError('invalid offline result header')
    rows, offset = [], 0
    for i, (t, out) in enumerate(zip(tasks, outputs, strict=True)):
        ordinal, first, size, digest = _ROW.unpack_from(report, _HEADER.size + bitmap + i*_ROW.size)
        zero = bool(report[_HEADER.size + i//8] & (1 << (i % 8)))
        if ordinal != i or first > i or size != t.size:
            raise RuntimeError('invalid offline result ordinal or extent')
        data = None
        if not out:
            data = payload[offset:offset+size]
            offset += size
        row = OfflineResult(i, first, size, digest.hex(), zero, data)
        if first != i:
            leader = rows[first]
            if (leader.first, leader.size, leader.sha256, leader.is_zero) != (first, size, row.sha256, zero):
                raise RuntimeError('inconsistent offline single-flight result')
        rows.append(row)
    if offset != len(payload) or unique != sum(r.ordinal == r.first for r in rows):
        raise RuntimeError('invalid offline payload or unique count')
    return tuple(rows)


def _read(data):
    if type(data) is bytes:
        return data
    fd, offset, size = data
    value = os.pread(fd, size, offset)
    if len(value) != size:
        raise ValueError('truncated offline file range')
    return value


def _check_reference_files(tasks, outputs, shadow):
    """The serial oracle must not write past a range or overwrite a source."""
    import fcntl
    import stat
    inputs, writes = set(), []
    for t, out in zip(tasks, outputs, strict=True):
        for writing, data in ((False, t.data), (True, out)):
            if type(data) is bytes:
                continue
            fd, start, size = data
            st = os.fstat(fd)
            file = (st.st_dev, st.st_ino)
            flags = fcntl.fcntl(fd, fcntl.F_GETFL)
            mode = flags & os.O_ACCMODE
            if not stat.S_ISREG(st.st_mode):
                raise ValueError('expected regular offline file')
            if writing:
                if flags & os.O_APPEND or mode == os.O_RDONLY or (shadow and mode != os.O_RDWR):
                    raise ValueError('invalid offline output file mode')
                writes.append((file, start, start + size))
            else:
                if mode == os.O_WRONLY or start + size > st.st_size:
                    raise ValueError('invalid offline input range')
                inputs.add(file)
    previous, end = None, 0
    for file, start, stop in sorted(writes):
        if file in inputs or (file == previous and start < end):
            raise ValueError('overlapping offline file ranges')
        previous, end = file, stop


def _reference(tasks, outputs, native):
    from ..stage1._native_wide_encoding import reference_encodings
    rows, leaders = [], {}
    for i, (t, out, value) in enumerate(zip(tasks, outputs, reference_encodings(tasks, _read), strict=True)):
        digest = sha256(value).hexdigest()
        zero = not any(value)
        if native is not None:
            row = native[i]
            if ((row.size, row.sha256, row.is_zero) != (len(value), digest, zero)
                    or value != (row.data if not out else _read(out))):
                raise AssertionError(f'offline shadow mismatch at ordinal {i}')
        else:
            if out:
                fd, offset, size = out
                if os.pwrite(fd, value, offset) != size:
                    raise OSError('short offline write')
            identity = (t.kind, t.n, t.q, t.p, t.scale, t.word_bytes, t.complex_slots, t.replay,
                        sha256(_read(t.data)).digest())
            first = leaders.setdefault(identity, i)
            rows.append(OfflineResult(i, first, len(value), digest, zero, None if out else value))
    return native if native is not None else tuple(rows)


def run_batch(tasks, *, outputs=None, limits=None, backend=None):
    """Encode a synchronous batch. No diagnostic is a Python fallback signal."""
    tasks = tuple(tasks)
    outputs = (b'',)*len(tasks) if outputs is None else tuple(outputs)
    if len(tasks) > 1 << 19 or len(outputs) != len(tasks):
        raise ValueError('invalid offline batch length')
    backend = offline_backend() if backend is None else backend
    if backend not in ('native', 'python', 'shadow'):
        raise ValueError('invalid offline backend')
    if not tasks:
        return ()
    retained = 0
    for task, out in zip(tasks, outputs, strict=True):
        if not isinstance(task, OfflineTask):
            raise TypeError('expected OfflineTask')
        if type(out) is bytes and not out:
            retained += task.size
        elif type(out) is not tuple or _length(out) != task.size:
            raise ValueError('expected b"" or an exact private offline output range')
    limits = read_compile_limits() if limits is None else limits
    jobs = _workers(tasks, limits, retained, reference=backend != 'native')
    if backend != 'native':
        _check_reference_files(tasks, outputs, backend == 'shadow')
    native = None
    if backend != 'python':
        native = _native(tasks, outputs, CompileLimits(jobs, limits.memory_bytes, min(jobs, limits.io_depth)))
    return native if backend == 'native' else _reference(tasks, outputs, native)
