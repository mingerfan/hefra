"""Offline placement of immutable CUDA parameters, after packing and rank expansion."""
from ._native_cuda_kernels import _PERSISTENT
from ._native_math import require


MAX_SLOTS = 4096  # PLAN_META resources.slot_bytes


def check_slots(caps, num_slots, budget):
    require(num_slots is None or type(num_slots) is int and num_slots >= 1, 'slot count must be positive')
    limit = min(MAX_SLOTS, num_slots or MAX_SLOTS)
    require(len(caps) <= limit, f'CUDA parameters require {len(caps)} slots, exceeding slot budget {limit}')
    require(sum(caps) <= budget,
            f'CUDA parameters require {sum(caps)} bytes per rank, exceeding parameter budget {budget}')


def initialized_slots(groups, mappings, permanent):
    """Recover the actual (rank, slot) readers, including fused/slab launches.

    A logical site can disappear during expansion. Do not upload a parameter
    to idle ranks or assume that every rank reads every packed parameter.
    """
    initialized = {}
    for group, mapping in zip(groups, mappings, strict=True):
        if not mapping:
            continue
        physical = {s: p for p, s in mapping.items()}
        for op, rank, *args in group:
            if op != 'launch':
                continue
            for resource, *_ in args[0].bindings:
                if 2 <= resource < _PERSISTENT:
                    slot = resource - 2
                    param = physical[slot]
                    if param in permanent:
                        require(initialized.setdefault((rank, slot), param) == param,
                                'overlapping resident parameters')
    return initialized
