"""Bind verified logical imports to author-built images for one compilation.

Selectors are trusted Python supplied by the compile driver, never recovered from
Stage 1. Only byte snapshots and export references survive selection; no path or
Python callback is needed when the bundle is opened.
"""
from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
from math import prod
from pathlib import Path
import platform
import re

from ._native_mlir import _block, _constant, _host, _op
from ..mlir import inspect_type, ir
from ..stage1._native_mlir import unpack
from ._native_geometry import LaunchGeometry
from ._native_math import require
from ._native_wire import canonical_json
from ._sync_host import SyncHostFunction, _PortBinding, resolve_host


@dataclass(frozen=True)
class CpuKernel:
    """A prebuilt CPU export: one RO ciphertext, one disjoint RW ciphertext.

    The ordinal is the index in *this DSO's* HefraCpuExportTable (not a Plan
    ordinal). ABI v1 here has no constants, additional buffers or local scratch;
    the fixed logical block is (1,1,1). The author owns any grid partitioning.
    """
    image: str | Path
    entry: str
    ordinal: int = 0
    residue_format: str = 'canonical_u64_le'
    grid: tuple[int, int, int] = (1, 1, 1)


@dataclass(frozen=True)
class KernelCall:
    """Detached call-site data; no live IR objects are passed to selectors."""
    semantic_id: str
    contract_sha256: str
    params: dict
    ring_degree: int
    context_id: str
    inputs: tuple[dict, ...]
    outputs: tuple[dict, ...]


@dataclass(frozen=True)
class LinkedCpuEntry:
    image: bytes
    entry: str
    ordinal: int
    geometry: LaunchGeometry


def _resolve_cpu(name, kernel, fmt, single_workgroup, paths, images, names, ordinals):
    from ._native_cpu_image import audit_cpu_image

    require(type(kernel) is CpuKernel, f'{name}: binding did not select a CpuKernel for {fmt}')
    require(kernel.residue_format == fmt, f'{name}: CPU binding residue format mismatch')
    require(isinstance(kernel.entry, str) and re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]{0,254}', kernel.entry)
            and type(kernel.ordinal) is int and 0 <= kernel.ordinal < 16384, f'{name}: invalid CPU export')
    grid = kernel.grid
    require(type(grid) is tuple and len(grid) == 3 and all(type(d) is int and 0 < d < 2**32 for d in grid)
            and prod(grid) < 2**64 and (not single_workgroup or grid == (1, 1, 1)), f'{name}: invalid CPU grid')
    path = Path(kernel.image).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f'{name}: expected a regular CPU image file')
    if path not in paths:
        image = path.read_bytes()
        digest = sha256(image).hexdigest()
        if digest not in images:
            audit_cpu_image(image, platform.machine())
            images[digest] = image
        paths[path] = digest
    digest = paths[path]
    require(names.setdefault((digest, kernel.entry), kernel.ordinal) == kernel.ordinal and
            ordinals.setdefault((digest, kernel.ordinal), kernel.entry) == kernel.entry,
            f'{name}: conflicting CPU export name/ordinal within one image')
    key = 'cpu_' + sha256(canonical_json([digest, kernel.entry, kernel.ordinal, fmt, grid])).hexdigest()
    geometry = LaunchGeometry(grid, (1, 1, 1), 0, 0, 0, 0)
    return key, LinkedCpuEntry(images[digest], kernel.entry, kernel.ordinal, geometry)


NATIVE = object()


def select_site(call, target, selectors, *, native):
    name, digest = call.semantic_id, call.contract_sha256
    select = selectors.get((name, digest)) if selectors is not None else None
    require(callable(select), f'missing {target.backend.upper()} kernel binding for {name} ({digest})')
    kernel = select(deepcopy(call), target)
    require(kernel is not None, f'{name}: selector returned None')
    require(native or kernel is not NATIVE, f'{name}: custom imports have no NATIVE implementation')
    # A trusted author may reuse a scratch dictionary between selector calls.
    if type(kernel) is _PortBinding:
        kernel = replace(kernel, params=deepcopy(kernel.params))
    return kernel


def bind_external_calls(flow, context, target, fmt, selectors, *, allow_research, single_workgroup, direct=None):
    """Link selected FHE sites and verified RNS imports without repeating selection."""
    if selectors is not None and not isinstance(selectors, Mapping):
        raise TypeError('kernel_bindings must map (semantic_id, contract_sha256) to selectors')
    externals, paths, images, names, ordinals, cuda_cache = {}, {}, {}, {}, {}, {}
    host_paths, host_bindings = {}, {}
    calls = []
    pending = deque(direct or ())
    affinity = flow.operation.attributes['flow.affinity']
    for view in list(_block(_host(flow)).operations):
        op = view.operation
        if op.name != 'rns.opaque_call':
            continue
        inputs, outputs = tuple(op.operands), tuple(op.results)
        require(1 <= len(inputs) <= 256 and 1 <= len(outputs) <= 256, 'expected 1..256 input and output ports')
        ins, outs = (tuple(inspect_type(v.type) for v in vs) for vs in (inputs, outputs))
        require(all(t['kind'] in ('rns.ct', 'rns.pt') for t in (*ins, *outs)),
                'external calls require CT/PT ports, no implicit EVK operands')
        require(allow_research is True, 'external kernels require research opt-in')
        name = op.attributes['callee'].value
        params = unpack(op.attributes['params']) if 'params' in op.attributes else {}
        if direct is not None:
            require(pending, 'unexpected FHE call after conversion')
            slot, call, kernel = pending.popleft()
            require(name == slot and (ins, outs) == (call.inputs, call.outputs), f'{name}: lowered port signature mismatch')
            if name == call.semantic_id:
                require(canonical_json(params) == canonical_json(call.params), f'{name}: changed site parameters')
            name, contract = call.semantic_id, call.contract_sha256
        else:
            contract = op.attributes['contract_sha256'].value
            call = KernelCall(name, contract, params, context.N, context.context_id, ins, outs)
            kernel = select_site(call, target, selectors, native=False)
        if type(kernel) is not _PortBinding:
            require(len(inputs) == len(outputs) == 1 and inputs[0].type == outputs[0].type and ins[0]['kind'] == 'rns.ct',
                    f'{name}: expected one ciphertext and one identical result type; use SyncHostFunction.ports for v3')
        if type(kernel) in (SyncHostFunction, _PortBinding):
            impl = resolve_host(kernel, inputs, outputs, context, target, fmt, host_paths, call.params)
            binding = (impl.buffers, impl.v3, impl.image, impl.entry)
            require(host_bindings.setdefault(impl.symbol, binding) == binding,
                    f'{name}: conflicting host binding for {impl.symbol}')
            # One implementation may serve different layouts/levels at distinct v2 sites.
            key = f'host_site_{len(externals)}' if impl.buffers else 'host_' + impl.symbol
            require(externals.setdefault(key, impl) == impl, f'{name}: conflicting host binding for {impl.symbol}')
            calls.append((call, key))
            if impl.v3:
                with op.location, ir.InsertionPoint(op):
                    site = _op('flow.buffer_call', inputs, impl.output_types, binding=ir.StringAttr.get(key),
                               semantic_id=ir.StringAttr.get(name), contract_sha256=ir.StringAttr.get(contract))
                for old, new in zip(outputs, site.results, strict=True):
                    old.replace_all_uses_with(new)
                op.erase()
            else:
                op.attributes['hefra.host_binding'] = ir.StringAttr.get(key)
            continue
        launch_affinity = affinity
        if target.backend == 'cuda':
            from ._external_cuda import CudaKernel, LocalCudaCall, resolve_cuda
            require(type(kernel) is CudaKernel, f'{name}: binding did not select a CudaKernel')
            device = target.device if kernel.device is None else kernel.device
            require(device in target.devices, f'{name}: dispatch device {device!r} is not in {target.devices}')
            local = replace(target, device=device, devices=(device,), domain_id=None, transport=None)
            port = inspect_type(inputs[0].type)
            size = context.N * len(port['basis']) * port['ncomp'] * target.width
            key, entry = resolve_cuda(kernel, local, fmt, size, cuda_cache)
            if len(target.devices) > 1:
                # Equal-sized ports need not have the same ordered basis or placement.
                # Specialize the logical ref, NOT the CUBIN's content identity.
                ty = inputs[0].type
                place = LocalCudaCall(name, target.devices.index(device), device, ty)
                key = 'cuda_' + sha256(canonical_json([key, name, device, str(ty)])).hexdigest()
                entry = replace(entry, placement=place)
                owner = ir.FlatSymbolRefAttr.get(device)
                launch_affinity = ir.Attribute.parse(f'#flow.device_affinity<{owner}, [0]>')
        else:
            key, entry = _resolve_cpu(name, kernel, fmt, single_workgroup, paths, images, names, ordinals)
        geometry = entry.geometry
        externals[key] = entry
        calls.append((call, key))
        with op.location, ir.InsertionPoint(op):
            box = ir.RankedTensorType.get([], inputs[0].type)
            arg = _op('builtin.unrealized_conversion_cast', inputs, [box]).result
            dims = [_constant(n, ir.IndexType.get()) for n in (*geometry.grid, *geometry.block, geometry.shared_bytes)]
            launch = _op('flow.extern_kernel', [*dims, arg], [box], callee=ir.FlatSymbolRefAttr.get(kernel.entry),
                         manifest_ref=ir.StringAttr.get(key), affinity=launch_affinity)
            value = _op('builtin.unrealized_conversion_cast', launch.results, [outputs[0].type]).result
            outputs[0].replace_all_uses_with(value)
        op.erase()
    require(len({b[0] for b in host_bindings.values()}) <= 1,
            'cannot mix legacy HOST_VIEW and borrowed buffer calls in one plan')
    require(not pending, 'a selected FHE call was lost during conversion')
    return externals, tuple(calls)


def link_cpu_sites(kernels, sites, generated_image):
    """Resolve each original site to an image-local ordinal; do not reorder launches."""
    exported = []
    next_local = 0
    for k in kernels:
        if isinstance(k, LinkedCpuEntry):
            exported.append((k.image, k.ordinal, k.entry))
        else:
            exported.append((generated_image, next_local, f'k{next_local}'))
            next_local += 1
    linked, images = [], []
    for i, _, *launch in sites:
        image, ordinal, name = exported[i]
        linked.append((ordinal, name, *launch))
        images.append(image)
    return linked, images
