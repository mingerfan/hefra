"""Compiler working-set limits, independent of source builds and GPU memory."""

from dataclasses import dataclass
import os
from pathlib import Path
import resource

_MIB = 1 << 20
_GIB = 1 << 30
_CGROUP = Path('/sys/fs/cgroup')
_PROC = Path('/proc')


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding='ascii').strip()
    except (OSError, UnicodeError):
        return ''


def _groups(controller: str):
    """Current cgroup and its ancestors, including namespace/mount roots."""
    for row in _read(_PROC / 'self/cgroup').splitlines():
        fields = row.split(':', 2)
        if len(fields) != 3:
            continue
        _, controllers, name = fields
        if controllers and controller not in controllers.split(','):
            continue
        root = _CGROUP
        if controllers:  # v1: the CPU controller may be mounted with cpuacct.
            root = _CGROUP / controller
            if controller == 'cpu' and not root.is_dir():
                root = _CGROUP / 'cpu,cpuacct'
        path = Path(name.lstrip('/'))
        if '..' not in path.parts:
            while path.parts:
                yield root / path
                path = path.parent
        yield root
        return
    yield _CGROUP


def _cpu_limit() -> int:
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    for group in _groups('cpu'):
        quota = _read(group / 'cpu.max').split()
        if not quota:
            quota = [_read(group / 'cpu.cfs_quota_us'), _read(group / 'cpu.cfs_period_us')]
        if len(quota) == 2 and all(q.isdecimal() for q in quota):
            budget, period = map(int, quota)
            if budget and period:
                cpus = min(cpus, max(1, budget // period))
    return max(1, cpus)


def _available_memory_bytes() -> int | None:
    available = []
    for line in _read(_PROC / 'meminfo').splitlines():
        match line.split():
            case ['MemAvailable:', amount, 'kB'] if amount.isdecimal():
                available.append(int(amount) * 1024)
                break
    if not available:
        try:
            pages, size = os.sysconf('SC_AVPHYS_PAGES'), os.sysconf('SC_PAGE_SIZE')
            if pages >= 0 and size > 0:
                available.append(pages * size)
        except (AttributeError, OSError, ValueError):
            pass
    for group in _groups('memory'):
        limit = _read(group / 'memory.max')
        if limit:
            used = _read(group / 'memory.current')
        else:
            limit = _read(group / 'memory.limit_in_bytes')
            used = _read(group / 'memory.usage_in_bytes')
        if limit.isdecimal() and used.isdecimal():
            available.append(max(0, int(limit) - int(used)))
    return min(available, default=None)


def _positive_env(name: str) -> int | None:
    text = os.environ.get(name)
    if text is None:
        return None
    if text.isascii() and text.isdecimal():
        try:
            value = int(text)
            if value > 0:
                return value
        except ValueError:
            pass  # Excessive digit count: report the variable, not int's internals.
    raise ValueError(f'{name} must be a positive integer')


@dataclass(frozen=True, slots=True)
class CompileLimits:
    jobs: int
    memory_bytes: int
    io_depth: int = 1

    def __post_init__(self) -> None:
        for field, bits in (('jobs', 32), ('memory_bytes', 64), ('io_depth', 32)):
            value = getattr(self, field)
            if type(value) is not int or not 0 < value < 1 << bits:
                raise ValueError(f'{field} must be a positive uint{bits}')

    def worker_budget(self, task_count: int, peak_per_task_bytes: int,
                      fixed_bytes: int = 0, reserve_bytes: int = 0) -> int:
        """Return zero when a task cannot fit; stream or reject before launch."""
        for name, value in (('task_count', task_count), ('fixed_bytes', fixed_bytes),
                            ('reserve_bytes', reserve_bytes)):
            if type(value) is not int or value < 0:
                raise ValueError(f'{name} must be a non-negative integer')
        if type(peak_per_task_bytes) is not int or peak_per_task_bytes <= 0:
            raise ValueError('peak_per_task_bytes must be a positive integer')
        remaining = max(0, self.memory_bytes - fixed_bytes - reserve_bytes)
        return min(self.jobs, task_count, remaining // peak_per_task_bytes)

    def stream_budget(self, task_count: int, fixed_bytes: int = 0) -> tuple[int, int]:
        """One reusable chunk and one open payload file per active stream.

        Reserve most FDs for the caller, MLIR, staging and control files. IO
        depth is enforced around transfers, independently of hashing workers.
        """
        chunk = min(_MIB, self.memory_bytes - fixed_bytes)
        if chunk <= 0:
            raise MemoryError('no working memory for streaming compiler payloads')
        workers = self.worker_budget(task_count, chunk, fixed_bytes)
        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft != resource.RLIM_INFINITY:
            workers = min(workers, max(1, soft // 4))
        return chunk, min(workers, 32)


def read_compile_limits() -> CompileLimits:
    """Snapshot once per compilation. Overrides are budgets, not RSS limits."""
    requested = _positive_env('HEFRA_JOBS') or 2
    memory_mib = _positive_env('HEFRA_COMPILE_MEMORY_MIB')
    jobs = min(requested, _cpu_limit())
    if memory_mib is not None:
        memory = memory_mib * _MIB
        if memory >= 1 << 64:
            raise ValueError('HEFRA_COMPILE_MEMORY_MIB overflows uint64 bytes')
    else:
        available = _available_memory_bytes()
        memory = 2 * _GIB if available is None else min(8 * _GIB, available // 2)
        if not memory:
            raise MemoryError('no available compiler working memory')
    return CompileLimits(jobs, memory, min(2, jobs))


def worker_budget(task_count: int, peak_per_task_bytes: int,
                  fixed_bytes: int = 0, reserve_bytes: int = 0) -> int:
    """One-shot version; use limits.worker_budget for multiple phases."""
    return read_compile_limits().worker_budget(task_count, peak_per_task_bytes, fixed_bytes, reserve_bytes)
