"""Contracts for explicit, synchronous, whole-ciphertext host imports."""
from dataclasses import dataclass
from math import prod
from pathlib import Path
import platform
import re

from ._native_math import require


@dataclass(frozen=True, slots=True)
class SyncHostFunction:
    """A synchronous HefraHostFn, NOT a Python callback or a CPU dispatch export.

    Both HOST_VIEWs have the declared unsigned dtype and dense C-order shape
    [component][ordered basis][coefficient]. `basis` contains the ordered IDs
    from the call port. Omit both image and entry for a pre-registered import.
    With a DSO, `entry` is an export in its host query table; `symbol` is the
    separately authorized import name in this Plan.
    """
    symbol: str
    residue_format: str
    basis: tuple[int, ...]
    shape: tuple[int, int, int]
    image: str | Path | None = None
    entry: str | None = None


@dataclass(frozen=True, slots=True)
class LinkedHostEntry:
    symbol: str
    shape: tuple[int, int, int]
    basis: tuple[int, ...]
    image: bytes | None
    entry: str | None


@dataclass(slots=True)
class HostSite:
    """Logical schedule marker. Never assigned an HDS1 site or image ID."""
    impl: LinkedHostEntry
    src: int  # byte offsets in the rank-zero transient arena
    dst: int
    size: int
    index: int
    source_site: int | None = None
    upload: bool = False


def schedule_host_views(order, accesses, result):
    """Forward host-to-host edges by reaching definition, NOT arena offset alone.

    A later device use forces publication of that producer to its assigned
    arena span. A final host result stays on the host (flatten at export).
    """
    live = {}  # physically live host-produced spans -> HostSite

    def clobber(off, size):
        for start, length in list(live):
            if start < off + size and off < start + length:
                del live[start, length]

    for symbol, index, *_ in order:
        if symbol == 'sync.host_call':
            site = index
            prior = live.get((site.src, site.size))
            if prior is not None:
                require(prior.impl.shape == site.impl.shape and prior.impl.basis == site.impl.basis,
                        'incompatible host-to-host view')
                site.source_site = prior.index
            clobber(site.dst, site.size)
            live[site.dst, site.size] = site
        elif symbol == 'hal.dispatch':
            for r, off, n, write in accesses[index]:
                if r != 0:
                    continue
                if write:
                    clobber(off, n)
                elif (off, n) in live:
                    live[off, n].upload = True
    final = live.get(result[1:])
    if final is not None:
        order.append(('sync.host_result', final))


def resolve_host(desc, port, ctx, target, fmt, paths):
    require(len(target.devices) == 1, 'sync host function requires one device: sharded ports are not supported')
    require(type(desc.symbol) is str and re.fullmatch(r'(ext|bench|example)_[A-Za-z0-9_]{1,247}', desc.symbol),
            'invalid synchronous host import symbol')
    require(desc.residue_format == fmt, 'sync host residue format mismatch')
    basis = tuple(port['basis'])
    require(type(desc.basis) is tuple and all(type(n) is int for n in desc.basis) and desc.basis == basis,
            'sync host ordered basis mismatch')
    shape = (port['ncomp'], len(basis), ctx.N)
    require(type(desc.shape) is tuple and all(type(n) is int for n in desc.shape) and desc.shape == shape and
            0 < prod(shape) * target.width <= 64 << 20, 'sync host shape mismatch or HOST_VIEW exceeds 64 MiB')
    image = None
    if desc.image is None:
        require(desc.entry is None, 'registered host import cannot specify an image entry')
    else:
        from ._native_cpu_image import audit_host_image
        require(type(desc.entry) is str and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,254}', desc.entry),
                'embedded host image needs an explicit export entry')
        path = Path(desc.image).resolve(strict=True)
        if path not in paths:
            require(path.is_file(), 'expected a regular host image file')
            image = path.read_bytes()
            audit_host_image(image, platform.machine())
            paths[path] = image
        image = paths[path]
    return LinkedHostEntry(desc.symbol, shape, basis, image, desc.entry)
