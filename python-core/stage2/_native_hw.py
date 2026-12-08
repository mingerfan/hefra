"""Hard legality checks for the single-rank S1d CPU executable.

A topology is a contract, not a suggestion to silently run a distributed
program on the host. Costs do not participate in any of these checks.
"""
import json
from os import PathLike

from ..hw import HwQuery, NativeHwQuery, load_query
from ._native_math import degree, validate_basis


# Portable offline default. Do not size the plan from the *compiler host's*
# available RAM (and do not depend on a target TOML outside the wheel).
_DEFAULT = [1, [['cpu', 'cpu', ['llvm-cpu'], 0, 'unprofiled',
                 [8 << 30, 1, 1, None]]], [], [], [], [], []]


def select_cpu_limits(hw_query, context, word_bytes, *, device=None, collective_domain=None):
    """Return the selected CPU and its target limits, or reject the requested plan.

    Accept a target TOML path, a validated Python query, a native snapshot,
    or None. Check the complete Q and P catalog, not only the largest
    *active working* level. hefra_rns_create requires q < 2^30 for u32 and
    q < 2^60 for u64, independent of the logical single/dual catalog label.
    """
    primes = (*context.working_prime_universe, *context.ordered_P)
    validate_basis(degree(context), primes, word_bytes)
    levels = context.basis_at_level
    if any(len(hi) - len(lo) not in (1, 2) or not set(lo) < set(hi) for lo, hi in zip(levels, levels[1:])):
        raise ValueError('CPU AOT supports only nested single/dual prime drops, not rational rescale')

    if isinstance(hw_query, (str, PathLike)):
        hw_query = load_query(hw_query)
    if isinstance(hw_query, HwQuery):
        config = hw_query.normalized
        if config['target']['spmd_multi_node']:
            raise ValueError('S1d CPU AOT requires a single-node topology')
        # The native snapshot encodes device/link/domain capabilities, not
        # value-specific placement overrides. Never discard a sharding rule.
        for placement in (config['placement'] or {}).get('placements', {}).values():
            if 'device' not in placement or device is not None and placement['device'] != device:
                raise ValueError('distributed placement is not supported by the single CPU plan')
        hw_query = hw_query.to_native()
    elif hw_query is None:
        hw_query = NativeHwQuery(json.dumps(_DEFAULT))
    elif not isinstance(hw_query, NativeHwQuery):
        raise TypeError('expected a target TOML path, HwQuery or NativeHwQuery')

    devices = hw_query.devices()
    if len({d.node_id for d in devices}) != 1:
        raise ValueError('S1d CPU AOT requires a single-node topology')
    # The M0 binary contains no widened collective or gather+mod-add kernel.
    # In particular an 8 x u32 sum of individually canonical residues need
    # not fit in u32; check the real moduli, including every special P prime.
    if collective_domain is not None:
        if not hw_query.has_collective_domain(collective_domain):
            raise ValueError(f'unknown collective domain {collective_domain!r}')
        members = hw_query.domain_members(collective_domain)
        for src in members:
            for dst in members:
                if src != dst and hw_query.query_link(src, dst) is None:
                    raise ValueError(f'missing directed link {src}->{dst}; no implicit forwarding')
        ranks = len(members)
    else:
        ranks = 1 if device is not None else sum(d.backend == 'cuda' for d in devices) or len(devices)
    if word_bytes == 4 and any(ranks * (q - 1) >= 1 << 32 for q in primes):
        raise ValueError('u32 collective overflow requires a widened u64 reduction or gather + mod-add')
    if collective_domain is not None:
        raise ValueError('HDS1 CPU plans cannot lower collective dispatches')
    if device is not None:
        devices = tuple(d for d in devices if d.id == device)
    if len(devices) != 1 or devices[0].backend != 'cpu':
        raise ValueError('S1d CPU AOT requires a single CPU target; no multi-device or CUDA fallback')
    dev = devices[0].id
    if not hw_query.supports_exec_target(dev, 'llvm-cpu'):
        raise ValueError(f'{dev}: missing llvm-cpu execution target')
    limits = hw_query.device_limits(dev)
    if limits.queues < 1:
        raise ValueError('selected CPU lacks a dispatch queue')
    return dev, limits


def select_cpu(hw_query, context, word_bytes, *, device=None, collective_domain=None):
    dev, limits = select_cpu_limits(hw_query, context, word_bytes, device=device, collective_domain=collective_domain)
    return dev, limits.memory_bytes
