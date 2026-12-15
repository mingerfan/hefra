"""Offline legality checks for single-node CPU and CUDA plans."""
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
    devices: tuple[str, ...] = ()  # logical rank order; device is rank zero
    transport: str | None = None
    domain_id: str | None = None
    peer_access: frozenset[tuple[int, int]] | None = None  # accessor rank -> peer rank


def cuda_queue_count(target):
    """Number of logical queues actually exported by the CUDA plan (legacy: one)."""
    return min(3, target.limits.queues) if target is not None else 1


def _query_and_placement(query):
    if isinstance(query, (str, PathLike)):
        query = load_query(query)
    if isinstance(query, HwQuery):
        config = query.normalized
        if config['target']['spmd_multi_node']:
            raise ValueError('Stage 2 AOT requires a single-node topology')
        # The native API cannot enumerate domains or query their transports,
        # and the snapshot does not carry value-specific placement rules.
        domains = {d['id']: d for d in config['target']['collective_domains']}
        placements = (config['placement'] or {}).get('placements', {})
        return query.to_native(), placements.values(), domains
    if query is None:
        query = NativeHwQuery(json.dumps(_DEFAULT))
    if not isinstance(query, NativeHwQuery):
        raise TypeError('expected a target TOML path, HwQuery or NativeHwQuery')
    return query, (), None


def _require_link(query, src, dst):
    link = query.query_link(src, dst)
    if link is None:
        raise ValueError(f'missing directed link {src}->{dst}; no implicit forwarding')
    return link


def _cuda_domain(query, domains, gpus, domain_id):
    if domains is None:
        raise ValueError('multi-GPU domain selection requires a target TOML or HwQuery with transport metadata')
    if domain_id is None:
        matches = [d for d in domains.values() if set(d['ordered_members']) == gpus.keys()]
        if len(domains) != 1 or len(matches) != 1:
            raise ValueError('expected a unique collective domain covering all GPUs; select a domain explicitly')
        domain_id = matches[0]['id']
    transport = domains[domain_id]['transport']
    if transport == 'nccl':
        raise ValueError('NCCL collective transport is deferred in v0 (P01); use p2p or host_staged')
    if transport not in ('p2p', 'host_staged'):
        raise ValueError(f'unsupported CUDA collective transport: {transport!r}')
    members = query.domain_members(domain_id)
    if not 2 <= len(members) <= 64 or not all(dev in gpus for dev in members):
        raise ValueError('a CUDA collective domain requires 2..64 CUDA devices')
    return members, transport, domain_id


def select_target(hw_query, context, word_bytes, *, backend=None, device=None, collective_domain=None):
    """Select one CPU, one CUDA device, or an ordered homogeneous CUDA domain.

    Without an explicit domain, a multi-GPU topology must identify exactly
    one domain covering every GPU. Never use profile costs to grant legality.
    """
    if backend not in (None, 'cpu', 'cuda'):
        raise ValueError(f'unknown Stage 2 backend: {backend!r}')
    # Check the complete Q and P catalog, not only the active working level.
    # q < 2^32 for u32 and q < 2^60 for u64, irrespective of catalog label.
    primes = (*context.working_prime_universe, *context.ordered_P)
    n = degree(context)
    validate_basis(n, primes, word_bytes)
    levels = context.basis_at_level
    if any(len(hi) - len(lo) not in (1, 2) or not set(lo) < set(hi) for lo, hi in zip(levels, levels[1:])):
        raise ValueError('Stage 2 AOT supports only nested single/dual prime drops, not rational rescale')

    query, placements, domains = _query_and_placement(hw_query)
    devices = query.devices()
    if len({d.node_id for d in devices}) != 1:
        raise ValueError('Stage 2 AOT requires a single-node topology')
    if collective_domain is not None and not query.has_collective_domain(collective_domain):
        raise ValueError(f'unknown collective domain {collective_domain!r}')
    candidates = [d for d in devices if device is None or d.id == device]
    transport = None
    if backend is None:
        backend = 'cuda' if any(d.backend == 'cuda' for d in devices) else 'cpu'
    if backend == 'cuda':
        gpus = {d.id: d for d in devices if d.backend == 'cuda'}
        hosts = [d.id for d in devices if d.backend == 'cpu']
        if not gpus or len(hosts) != 1:
            raise ValueError('CUDA AOT requires at least one GPU and exactly one host CPU; no multi-device or CUDA fallback')
        if device is not None:
            if collective_domain is not None or device not in gpus:
                raise ValueError('select an individual GPU or a collective domain, not both')
            members = (device,)
        elif len(gpus) > 1 or collective_domain is not None:
            members, transport, collective_domain = _cuda_domain(query, domains, gpus, collective_domain)
            if any(tuple(b) != tuple(context.working_prime_universe[:len(b)]) for b in levels):
                raise ValueError('cyclic limb sharding requires prefix working bases')
            if placements:
                raise ValueError('explicit value placements are not supported by the CUDA domain planner')
        else:
            members = tuple(gpus)
        selected = gpus[members[0]]
        sm = None
        for member in members:
            _require_link(query, hosts[0], member)
            _require_link(query, member, hosts[0])
            archs = [a for a in (70, 80) if query.supports_exec_target(member, f'cuda-sm{a}')]
            if len(archs) != 1 or sum(t.startswith('cuda-sm') for t in gpus[member].exec_targets) != 1:
                raise ValueError(f'{member}: expected one supported CUDA target (cuda-sm70 or cuda-sm80)')
            if sm is not None and archs[0] != sm:
                raise ValueError('CUDA collective members must target the same SM')
            if gpus[member].limits != selected.limits:
                raise ValueError('CUDA collective members must have identical device limits')
            sm, = archs
        if n > 65536:
            raise ValueError('CUDA AOT supports N <= 65536')
    else:
        # Preserve the single-CPU diagnostics, including their order. Unlike
        # legacy integer-sum collectives, P01 CUDA transports use exact mod-add.
        if collective_domain is not None:
            members = query.domain_members(collective_domain)
            for src in members:
                for dst in members:
                    if src != dst:
                        _require_link(query, src, dst)
            ranks = len(members)
        else:
            ranks = 1 if device is not None else sum(d.backend == 'cuda' for d in devices) or len(devices)
        if word_bytes == 4 and any(ranks * (q - 1) >= 1 << 32 for q in primes):
            raise ValueError('u32 collective overflow requires a widened u64 reduction or gather + mod-add')
        if collective_domain is not None:
            raise ValueError('single-device HDS1 plans cannot lower collective dispatches')
        if len(candidates) != 1 or candidates[0].backend != 'cpu':
            raise ValueError('S1d CPU AOT requires a single CPU target; no multi-device or CUDA fallback')
        selected, = candidates
        members = (selected.id,)
        if not query.supports_exec_target(selected.id, 'llvm-cpu'):
            raise ValueError(f'{selected.id}: missing llvm-cpu execution target')
        sm = 0
    if any(p.get('device') != selected.id for p in placements):
        raise ValueError('distributed or conflicting placement is not supported by a single-device plan')
    limits = query.device_limits(selected.id)
    if limits.queues < 1:
        raise ValueError(f'selected {backend} device lacks a dispatch queue')
    # A domain is not an all-to-all algorithm. Check required edges once the
    # actual transfers, contributors and receivers have been selected.
    peers = None
    if transport == 'p2p':
        peers = frozenset((i, j) for i, src in enumerate(members) for j, dst in enumerate(members)
                          if i != j and (link := query.query_link(src, dst)) and link.peer_access)
    return Target(selected.id, backend, sm, word_bytes, limits, members, transport, collective_domain, peers)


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
