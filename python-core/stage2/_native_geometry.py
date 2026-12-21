"""Static CPU work ownership. X partitions coefficients; Y partitions RNS limbs."""
from dataclasses import dataclass
from math import prod

from ..hw import DeviceLimits

from ._native_math import require


@dataclass(frozen=True, slots=True)
class LaunchGeometry:
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    shared_bytes: int
    tile_n: int
    local_scratch_bytes: int
    local_scratch_align: int


CPU_WORKERS_MAX = 16  # hal_cpu.cpp Workers
CRT_LIFTS = frozenset(('rns.mod_up', 'rns.mod_raise'))
CRT = CRT_LIFTS | {'rns.mod_down', 'rns.rescale_last', 'rns.rescale_basis'}


def geometry_for_tile(name, n, limbs, tile_n, digits, single=False) -> LaunchGeometry:
    """Given the entry specialization, determine its only legal dispatch shape."""
    require(0 < tile_n <= n and 0 < limbs < 2**32, 'invalid CPU tile or limb count')
    require(0 <= digits < 2**29 and (digits > 0) == (name in CRT), 'invalid CPU CRT scratch size')
    gx = (n + tile_n - 1) // tile_n
    gy = 1 if name in CRT else limbs
    if single or name == 'rns.encode_ckks':
        gx = gy = 1
        tile_n = n
    elif name in ('rns.ntt', 'rns.intt'):
        gx, tile_n = 1, n
    return LaunchGeometry((gx, gy, 1), (1, 1, 1), 0, tile_n, 8 * digits, 8 if digits else 0)


def plan_geometry(name, n, limbs, width, digits=0, hw: DeviceLimits | None = None, *,
                  force_single_workgroup=False) -> LaunchGeometry:
    # Keep a small working set (roughly four concurrent streams of words),
    # but offer at least two tiles and, where possible, one per target unit.
    # The runtime pool caps parallelism at 16, irrespective of compiler host.
    lanes = max(2, min(CPU_WORKERS_MAX, hw.compute_units if hw is not None else 1))
    cache_tile = (16 << 10) // (4 * width)
    target = max(256, min(1024, cache_tile, n // lanes))
    tile = min(n, 1 << (target.bit_length() - 1))
    if n >= 256:
        tile = min(n // 2, tile)  # N=256 is the one sub-256 tiled case
    return geometry_for_tile(name, n, limbs, tile, digits, force_single_workgroup)


def read_launch_geometry(values, *, allow_shared=False):
    """Read HDS1 u32 dimensions from verified arith.constant SSA definitions."""
    from ._native_mlir import _number
    dims = tuple(map(_number, values))
    require(len(dims) == 7 and all(0 < d < 2**32 for d in dims[:6]), 'invalid static launch dimensions')
    grid, block, shared = dims[:3], dims[3:6], dims[6]
    require(prod(grid) < 2**64 and prod(block) < 2**64, 'CPU launch dimension product overflows u64')
    require(0 <= shared < 2**32 if allow_shared else shared == 0, 'invalid dynamic shared memory')
    return grid, block, shared
