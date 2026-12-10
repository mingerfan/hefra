"""Resolve author-selected CUDA exports offline. Only audited bytes and ABI data survive."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .._native.cuda_image import _audit_cuda_image, validate_cuda_sidecar
from ._native_geometry import LaunchGeometry
from ._native_math import require
from ._native_wire import RESIDUES, canonical_json


@dataclass(frozen=True, slots=True)
class CudaKernel:
    """One prebuilt CUBIN export with disjoint whole-ciphertext RO/RW bindings.

    Grid and constants are per call. The block is fixed by the schema-v1
    sidecar. Neither path is used for discovery or read by the runtime.
    """
    image: Path
    entry: str
    sidecar: Path
    grid: tuple[int, int, int]
    constants: tuple[int, ...] = ()
    shared_bytes: int = 0
    device: str | None = None  # required logical device; default is the first domain member


@dataclass(frozen=True, slots=True)
class LocalCudaCall:
    """Compile-time port identity for the current equal-type unary import ABI."""
    name = 'flow.extern_kernel'
    semantic_id: str
    rank: int
    device: str
    port_type: object


@dataclass(frozen=True, slots=True)
class LinkedCudaEntry:
    image: bytes
    entry: str
    contract: dict
    geometry: LaunchGeometry
    constants: tuple[int, ...]
    byte_length: int
    placement: LocalCudaCall | None = None


def _snapshot(path):
    path = Path(path)
    require(path.is_file(), f'missing or non-regular CUDA input: {path}')
    return path.read_bytes()


def resolve_cuda(kernel, target, fmt, byte_length, images_cache):
    """Return a site specialization key and its audited export. Cache by content, not path."""
    require(type(kernel) is CudaKernel, 'binding did not select a CudaKernel')
    require(target.backend == 'cuda' and len(target.devices) == 1 and target.sm in (70, 80),
            'external CUDA kernels require one supported CUDA target')
    require(fmt in RESIDUES and target.width == (4 if RESIDUES[fmt] == 1 else 8),
            'external CUDA binding residue format mismatch')
    require(type(byte_length) is int and 0 < byte_length < 2**63 and byte_length % target.width == 0,
            'invalid external CUDA ciphertext byte length')
    require(2 * byte_length <= target.limits.memory_bytes, 'disjoint external CUDA ciphertexts exceed GPU memory capacity')
    image, sidecar = _snapshot(kernel.image), _snapshot(kernel.sidecar)
    audit_key = target.sm, sha256(image).hexdigest(), sha256(sidecar).hexdigest()
    if audit_key not in images_cache:
        # The schema validator takes a path. Give it a private copy; the ELF
        # auditor accepts bytes, so there is no second read of either input.
        with TemporaryDirectory() as tmp:
            meta = Path(tmp) / 'image.meta.json'
            meta.write_bytes(sidecar)
            declarations = validate_cuda_sidecar(meta)['kernels']
        _audit_cuda_image(image, target.sm, declarations)  # verifies every declared export and parameter area
        images_cache[audit_key] = image, {k['entry_name']: k for k in declarations}
    image, exports = images_cache[audit_key]
    require(type(kernel.entry) is str and kernel.entry in exports, 'unknown external CUDA entry')
    k = exports[kernel.entry]
    require(k['binding_count'] == 2 and k['binding_access'] == ['RO', 'RW'] and not k['in_place_pairs'],
            'external CUDA kernel requires one disjoint RO ciphertext and one RW ciphertext, no workspace')
    require(k['binding_format'] == [fmt, fmt], 'external CUDA binding residue format mismatch')
    # HDS1 reserves a 64-byte-aligned arena; subspan offsets are checked at
    # each physical site, independent of the allocation's actual base address.
    require(all(target.width <= a <= 64 for a in k['binding_min_align']), 'unsupported external CUDA binding alignment')
    grid, constants, shared = kernel.grid, kernel.constants, kernel.shared_bytes
    require(type(grid) is tuple and len(grid) == 3 and all(type(d) is int and 0 < d <= limit
            for d, limit in zip(grid, (2**31-1, 65535, 65535))), 'invalid external CUDA grid')
    block = tuple(k['fixed_block_dim'])
    require(all(block), 'external CUDA kernel requires a fixed block')  # sidecar validator checks axis/product limits
    require(type(constants) is tuple and len(constants) == k['constant_count'] <= 4 and
            all(type(c) is int and 0 <= c < 2**64 for c in constants), 'invalid external CUDA constants')
    require(type(shared) is int and target.limits.shared_mem_per_block is not None and
            0 <= shared <= k['max_dynamic_shared_bytes'] <= target.limits.shared_mem_per_block,
            'external CUDA dynamic shared memory exceeds sidecar or target limit')
    contract = dict(k, binding_access=[0, 1], binding_format=[RESIDUES[fmt]] * 2)
    geometry = LaunchGeometry(grid, block, shared, 0, 0, 0)
    specialization = [audit_key, kernel.entry, fmt, grid, shared, constants, byte_length]
    key = 'cuda_' + sha256(canonical_json(specialization)).hexdigest()
    return key, LinkedCudaEntry(image, kernel.entry, contract, geometry, constants, byte_length)
