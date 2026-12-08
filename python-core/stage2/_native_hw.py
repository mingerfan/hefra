"""Hard legality checks for single-rank CPU and CUDA plans (never probe the compiler host)."""
from dataclasses import dataclass
import json
from os import PathLike

from ..hw import DeviceLimits, HwQuery, NativeHwQuery, load_query
from ._native_math import degree, validate_basis


# Portable offline default. Do not size the plan from the *compiler host's*
# available RAM (and do not depend on a target TOML outside the wheel).
_DEFAULT = [1, [['cpu', 'cpu', ['llvm-cpu'], 0, 'unprofiled',
                 [8 << 30, 1, 1, None]]], [], [], [], [], []]


@dataclass(frozen=True, slots=True)
class Target:
    device: str
    backend: str
    sm: int  # zero on CPU (PLAN_META.target_sm)
    width: int  # residue word size in bytes, not bits
    limits: DeviceLimits


def _query_and_placement(query):
    if isinstance(query, (str, PathLike)):
        query = load_query(query)
    if isinstance(query, HwQuery):
        config = query.normalized
        if config['target']['spmd_multi_node']:
            raise ValueError('Stage 2 AOT requires a single-node topology')
        # A native snapshot does not contain value-specific placement rules.
        # Keep these across conversion and check them against the selected device.
        placements = (config['placement'] or {}).get('placements', {})
        return query.to_native(), placements.values()
    if query is None:
        query = NativeHwQuery(json.dumps(_DEFAULT))
    if not isinstance(query, NativeHwQuery):
        raise TypeError('expected a target TOML path, HwQuery or NativeHwQuery')
    return query, ()


def select_target(hw_query, context, word_bytes, *, backend=None, device=None, collective_domain=None):
    """Select one executable target; return its device ID, backend, SM, width and limits.

    An unspecified backend selects the sole GPU in a host+GPU topology, or
    the CPU in a CPU-only topology. CUDA execution requires both directed
    host links and a single supported SM. Never select an arbitrary rank,
    ignore a placement, or use profile costs to grant legality.
    """
    if backend not in (None, 'cpu', 'cuda'):
        raise ValueError(f'unknown Stage 2 backend: {backend!r}')
    # Check the complete Q and P catalog, not only the active working level.
    # q < 2^30 for u32 and q < 2^60 for u64, irrespective of catalog label.
    primes = (*context.working_prime_universe, *context.ordered_P)
    n = degree(context)
    validate_basis(n, primes, word_bytes)
    levels = context.basis_at_level
    if any(len(hi) - len(lo) not in (1, 2) or not set(lo) < set(hi) for lo, hi in zip(levels, levels[1:])):
        raise ValueError('Stage 2 AOT supports only nested single/dual prime drops, not rational rescale')

    query, placements = _query_and_placement(hw_query)
    devices = query.devices()
    if len({d.node_id for d in devices}) != 1:
        raise ValueError('Stage 2 AOT requires a single-node topology')
    if collective_domain is not None:
        if not query.has_collective_domain(collective_domain):
            raise ValueError(f'unknown collective domain {collective_domain!r}')
        members = query.domain_members(collective_domain)
        for src in members:
            for dst in members:
                if src != dst and query.query_link(src, dst) is None:
                    raise ValueError(f'missing directed link {src}->{dst}; no implicit forwarding')
        ranks = len(members)
    else:
        ranks = 1 if device is not None else sum(d.backend == 'cuda' for d in devices) or len(devices)
    if word_bytes == 4 and any(ranks * (q - 1) >= 1 << 32 for q in primes):
        raise ValueError('u32 collective overflow requires a widened u64 reduction or gather + mod-add')
    if collective_domain is not None:
        raise ValueError('single-device HDS1 plans cannot lower collective dispatches')

    candidates = [d for d in devices if device is None or d.id == device]
    if backend is None:
        backend = 'cuda' if any(d.backend == 'cuda' for d in candidates) else 'cpu'
    if backend == 'cuda':
        gpus = [d for d in devices if d.backend == 'cuda']
        hosts = [d for d in devices if d.backend == 'cpu']
        if len(gpus) != 1 or len(hosts) != 1 or gpus[0] not in candidates:
            raise ValueError('CUDA AOT requires one GPU and one host; no multi-device or CUDA fallback')
        selected, host = gpus[0], hosts[0]
        for src, dst in ((host.id, selected.id), (selected.id, host.id)):
            if query.query_link(src, dst) is None:
                raise ValueError(f'missing directed link {src}->{dst}; no implicit forwarding')
        archs = [sm for sm in (70, 80) if query.supports_exec_target(selected.id, f'cuda-sm{sm}')]
        if len(archs) != 1:
            raise ValueError(f'{selected.id}: expected one supported CUDA target (cuda-sm70 or cuda-sm80)')
        sm, = archs
        if n > 65536:
            raise ValueError('CUDA AOT supports N <= 65536')
    else:
        if len(candidates) != 1 or candidates[0].backend != 'cpu':
            raise ValueError('S1d CPU AOT requires a single CPU target; no multi-device or CUDA fallback')
        selected, = candidates
        if not query.supports_exec_target(selected.id, 'llvm-cpu'):
            raise ValueError(f'{selected.id}: missing llvm-cpu execution target')
        sm = 0
    if any(p.get('device') != selected.id for p in placements):
        raise ValueError('distributed or conflicting placement is not supported by a single-device plan')
    limits = query.device_limits(selected.id)
    if limits.queues < 1:
        raise ValueError(f'selected {backend} device lacks a dispatch queue')
    return Target(selected.id, backend, sm, word_bytes, limits)


def select_cuda_limits(hw_query, context, word_bytes, *, device=None, collective_domain=None):
    return select_target(hw_query, context, word_bytes, backend='cuda', device=device,
                         collective_domain=collective_domain)


def select_cpu_limits(hw_query, context, word_bytes, *, device=None, collective_domain=None):
    """Compatibility API: return (CPU device ID, DeviceLimits)."""
    t = select_target(hw_query, context, word_bytes, backend='cpu', device=device, collective_domain=collective_domain)
    return t.device, t.limits


def select_cpu(hw_query, context, word_bytes, *, device=None, collective_domain=None):
    dev, limits = select_cpu_limits(hw_query, context, word_bytes, device=device, collective_domain=collective_domain)
    return dev, limits.memory_bytes
