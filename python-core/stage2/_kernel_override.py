"""Link audited CUDA exports to static kernels or typed pointwise Flow regions.

A static override names an export of the static library (``runtime/cuda``), such as
``hefra_poly_add_u64``, and an author CUBIN export with exactly the same
binding, constant, block and shared-memory contract. Every launch of that
export in the plan, initializers included, is redirected to the author image.
A Flow override instead names a live executable. Its typed inputs and output
supply the ABI before site planning; its body remains the reference program.

The compiler checks the ABI only. Whether the author kernel computes the same
function is the author's claim: RNS arithmetic is exact, so the claim is
tested by comparing outputs bit for bit against the built-in plan. A plan with
an override is a research plan (``Unknown`` numerical status, research
feature bit), like a plan with an external kernel.
"""
from collections.abc import Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ._native_math import require

_FORMATS = ('raw_bytes', 'canonical_u32_le', 'canonical_u64_le', 'i64_le', 'f64_le', 'f32_le')
_BUILTIN = re.compile(r'hefra_[a-z0-9_]+')


@dataclass(frozen=True, slots=True)
class KernelOverride:
    """An author CUBIN export for a static kernel or pointwise Flow symbol."""
    image: Path
    entry: str
    sidecar: Path


def _normalize(kernel):
    """Same integer encoding as the static library contracts (native._static_cuda)."""
    return dict(kernel, binding_access=[('RO', 'RW').index(a) for a in kernel['binding_access']],
                binding_format=[_FORMATS.index(f) for f in kernel['binding_format']])


def _abi(contract):
    return {k: v for k, v in contract.items() if k != 'entry_name'}


def check_overrides(overrides, *, flow=False):
    """Shape checks that need no toolkit or image; run before planning."""
    if overrides is None:
        return {}
    option, kind = ('flow_overrides', 'Flow symbol') if flow else ('kernel_overrides', 'static export name')
    require(isinstance(overrides, Mapping), f'{option} must map a {kind} to a KernelOverride')
    for name, item in overrides.items():
        require(isinstance(name, str) and name and (flow or _BUILTIN.fullmatch(name)), f'invalid {kind} {name!r}')
        require(type(item) is KernelOverride, f'{name}: expected a KernelOverride')
        require(isinstance(item.entry, str) and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,254}', item.entry),
                f'{name}: invalid override entry name')
    return dict(overrides)


def _audit(item, sm, cache):
    from .._native.cuda_image import _audit_cuda_image, validate_cuda_sidecar
    image_path, sidecar_path = Path(item.image), Path(item.sidecar)
    require(image_path.is_file() and sidecar_path.is_file(), f'missing override image or sidecar: {item}')
    image, sidecar = image_path.read_bytes(), sidecar_path.read_bytes()
    key = sm, sha256(image).hexdigest(), sha256(sidecar).hexdigest()
    if key not in cache:
        with TemporaryDirectory() as tmp:
            meta = Path(tmp) / 'image.meta.json'
            meta.write_bytes(sidecar)
            declarations = validate_cuda_sidecar(meta)['kernels']
        _audit_cuda_image(image, sm, declarations)
        cache[key] = image, {k['entry_name']: _normalize(k) for k in declarations}
    return cache[key]


def _export(name, item, sm, cache, expected, origin):
    image, exports = _audit(item, sm, cache)
    require(item.entry in exports, f'{name}: override image does not export {item.entry!r}')
    mine = exports[item.entry]
    if _abi(mine) != _abi(expected):
        diff = {k: (expected.get(k), mine.get(k)) for k in _abi(expected).keys() | _abi(mine).keys()
                if expected.get(k) != mine.get(k)}
        raise ValueError(f'{name}: override ABI differs from the {origin} (expected, override): {diff}')
    return image, mine


@dataclass(frozen=True, slots=True)
class LinkedFlowKernel:
    image: int
    entry: str


def link_flow_overrides(overrides, names, kernels, sm, width, first_slot):
    """Bind live Flow symbols before site expansion, independently of NVPTX availability.

    Keep one logical image slot per symbol so counts survive shared implementations.
    Emission compacts identical CUBINs after scheduling, as for other providers.
    """
    from ._native_kernels import _info
    selected, sources, cache = {}, {}, {}
    by_name = {name: kernels[i] for i, name in names.items()}
    for symbol, item in sorted(overrides.items()):
        require(symbol in by_name, f'flow_overrides: no pointwise dispatch for @{symbol}')
        _, inputs, outputs, *_ = by_name[symbol]
        require(inputs and len(outputs) == 1 and (_info(outputs[0]) or {}).get('kind') == 'rns.poly'
                and all(t == outputs[0] for t in inputs),
                f'flow_overrides: @{symbol} requires same-type polynomial inputs and one result')
        n = len(inputs)
        fmt = _FORMATS.index(f'canonical_u{width*8}_le')
        # K input polynomials, the ordered static Mod table, output; then N.
        abi = dict(binding_count=n+2, constant_count=1, binding_access=[0]*(n+1)+[1],
                   binding_format=[fmt]*n+[0, fmt], binding_min_align=[width]*(n+2),
                   fixed_block_dim=[256, 1, 1], max_dynamic_shared_bytes=0, in_place_pairs=[])
        image, contract = _export(symbol, item, sm, cache, abi, 'pointwise Flow contract')
        slot = first_slot + len(sources)
        selected[symbol] = LinkedFlowKernel(slot, item.entry)
        sources[slot] = image, {item.entry: contract}
    return selected, sources


def apply_overrides(launches, overrides, builtin, sm, first_slot):
    """Redirect static-image launches; return (launches, {slot: (image, contracts)}, counts).

    ``launches`` are emission rows ``(init_only, Launch, *rest)`` where image 0
    is the static library. ``builtin`` is that library's contract table.
    An override that matches no launch is an error: it would test nothing.
    """
    cache, slots, sources, redirect, counts = {}, {}, {}, {}, {}
    for name, item in sorted(overrides.items()):
        require(name in builtin, f'{name}: not an export of the static CUDA library')
        image, mine = _export(name, item, sm, cache, builtin[name], 'built-in export')
        slot = slots.setdefault(image, first_slot + len(slots))
        _, contracts = sources.setdefault(slot, (image, {}))
        require(contracts.setdefault(item.entry, mine) == mine, f'conflicting CUDA ABI for {item.entry} within one image')
        redirect[name] = slot, item.entry
        counts[name] = 0
    out = []
    for init_only, site, *rest in launches:
        target = redirect.get(site.name) if site.image == 0 else None
        if target is not None:
            counts[site.name] += 1
            site = replace(site, image=target[0], name=target[1])
        out.append((init_only, site, *rest))
    unused = sorted(name for name, n in counts.items() if n == 0)
    require(not unused, f'kernel override(s) {unused} match no launch in this plan')
    return out, sources, counts
