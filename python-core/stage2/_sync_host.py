"""Contracts for explicit, synchronous, whole-ciphertext host imports."""
from dataclasses import dataclass, field
from math import prod
from pathlib import Path
import platform
import re

from ._native_math import require, validate_basis


@dataclass(frozen=True, slots=True)
class SyncHostFunction:
    """A synchronous HefraHostFn, NOT a Python callback or a CPU dispatch export.

    The query exported by the DSO identifies its contract. New functions
    borrow two rank-ordered lists of buffers (input, preallocated output);
    the author manages all transfers. Shape and basis describe the logical
    ciphertext, NOT the padded physical layout. Use registered() when the
    new function is supplied by the serving runtime instead of a DSO.
    Existing v1 HOST_VIEW images and image-less v1 bindings are unchanged.
    """
    symbol: str
    residue_format: str
    basis: tuple[int, ...]
    shape: tuple[int, int, int]
    image: str | Path | None = None
    entry: str | None = None
    _registered_buffers: bool = field(default=False, init=False, repr=False)

    @classmethod
    def registered(cls, *, symbol, residue_format, basis, shape):
        """Bind a hefra_register_buffer_fn declaration without embedding code."""
        binding = cls(symbol, residue_format, basis, shape)
        object.__setattr__(binding, '_registered_buffers', True)
        return binding


@dataclass(frozen=True, slots=True)
class LinkedHostEntry:
    symbol: str
    shape: tuple[int, int, int]
    basis: tuple[int, ...]
    image: bytes | None
    entry: str | None
    buffers: bool
    port_type: object


@dataclass(slots=True)
class HostSite:
    """Logical schedule marker. Never assigned an HDS1 site or image ID."""
    impl: LinkedHostEntry
    src: int  # byte offsets in each rank's transient arena 0
    dst: int
    size: int
    index: int
    source_site: int | None = None
    upload: bool = False
    src_padded: bool = False
    dst_padded: bool = False
    name = 'sync.host_call'

    def record(self):
        # Compact cyclic layout: rank r owns basis positions r::rank_count.
        # Arena-0 offsets are common to all ranks; padding belongs to the
        # reaching definition, so source and destination can differ.
        return {'version': 2, 'import': self.impl.symbol,
                'basis': list(map(str, self.impl.basis)), 'degree': self.impl.shape[2],
                'ncomp': self.impl.shape[0], 'src': str(self.src), 'dst': str(self.dst),
                'src_padded': int(self.src_padded), 'dst_padded': int(self.dst_padded)}


def schedule_host_views(order, accesses, results):
    """Forward host-to-host edges by reaching definition, NOT arena offset alone.

    A later device use forces publication of that producer to its assigned
    arena span. A single final host result stays on the host (flatten at
    export). Multiple results use the common atomic download from arena spans.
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
    for result in results:
        final = live.get(result[1:])
        if final is not None:
            if len(results) == 1:
                order.append(('sync.host_result', final))
            else:
                final.upload = True


def resolve_host(desc, port, ctx, target, fmt, paths, port_type):
    require(type(desc.symbol) is str and re.fullmatch(r'(ext|bench|example)_[A-Za-z0-9_]{1,247}', desc.symbol),
            'invalid synchronous host import symbol')
    require(desc.residue_format == fmt, 'sync host residue format mismatch')
    basis = tuple(port['basis'])
    require(type(desc.basis) is tuple and all(type(n) is int for n in desc.basis) and desc.basis == basis,
            'sync host ordered basis mismatch')
    shape = (port['ncomp'], len(basis), ctx.N)
    require(type(desc.shape) is tuple and all(type(n) is int for n in desc.shape) and desc.shape == shape and
            prod(shape) > 0, 'sync host shape mismatch')
    image, buffers = None, desc._registered_buffers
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
            paths[path] = image, audit_host_image(image, platform.machine(), cuda=target.backend == 'cuda')
        image, buffers = paths[path]
    if buffers:
        validate_basis(ctx.N, basis, target.width)
        require(set(basis).issubset(ctx.working_prime_universe), 'buffer calls require unreplicated working limbs')
    else:
        require(len(target.devices) == 1, 'v1 host views require a single device: sharded ports are not supported')
        require(prod(shape) * target.width <= 64 << 20, 'HOST_VIEW exceeds 64 MiB')
    return LinkedHostEntry(desc.symbol, shape, basis, image, desc.entry, buffers, port_type)
