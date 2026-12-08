"""Single-track M0 AOT compiler. Only verified RNS bytecode crosses Gate 1B.

``compile_stage2_cpu`` returns a standalone bundle path. Deploy that file
with an independent digest, an import allowlist and, for parameterized
circuits, the projected immutable mounts described in the parameter catalog.
"""
from math import prod
from pathlib import Path
import platform
import sys

from ..mlir import ir, passmanager
from ..stage1.native import VerifiedNativeArtifact, verify_rns_artifact
from ._native_emit import emit_bundle
from ._native_geometry import CPU_WORKERS_MAX
from ._native_hal import to_hal
from ._native_hw import select_cpu_limits
from ._native_kernels import compile_elf
from ._native_params import ParamPlanner
from ._native_runtime import run_cpu_bundle
from ._native_stream import to_stream
from ._native_vm import to_vm

__all__ = ['compile_stage2_cpu', 'run_cpu_bundle']


def compile_stage2_cpu(s1_dir, out_hefra_path, *, hw_query=None, residue_format='canonical_u64_le',
                       encode_route='auto', num_slots=None, slot_bytes=None, param_store_dir=None,
                       include_host_summary=None, host_pipeline=None, allow_research=False,
                       evk_content_ids=None, device=None, collective_domain=None, host_view_contracts=None,
                       force_single_workgroup=False):
    """Emit one baseline CPU ELF and its HDS1 schedule inside a native bundle.

    ``hw_query`` is a validated snapshot, a target TOML path or None (baseline
    CPU); ``device`` can explicitly select one CPU from a larger topology.
    For a key switch, supply ``evk_content_ids`` mapping each Stage 1 logical
    ``key_name`` to the SHA-256 of its full immutable physical key. No key
    payload or secret key is needed at compile time. For unary f64 host
    extensions other than the standard summary, ``host_view_contracts`` maps
    each symbol to (input words, result words). ``num_slots`` bounds reserved typed parameter roots (default: exactly
    those required); ``slot_bytes`` bounds each root's capacity. ABI v1 loads
    entry i into resource 2+i, not into an arbitrary caller-selected slot.
    ``force_single_workgroup`` selects serial entries for differential testing.
    """
    directory = s1_dir.root if isinstance(s1_dir, VerifiedNativeArtifact) else s1_dir
    artifact = verify_rns_artifact(directory, allow_research=allow_research)
    targets = {'x86_64': 0xf5f1722889ca197a, 'aarch64': 0x23afebea58df38d8}
    if sys.platform != 'linux' or platform.machine() not in targets:
        raise ValueError('M0 ELF requires a baseline Linux x86_64/aarch64 compiler')
    target_hash = targets[platform.machine()]
    widths = {'canonical_u64_le': 8, 'canonical_u32_le': 4}
    if residue_format not in widths:
        raise ValueError('unsupported M0 residue format')
    width, ctx = widths[residue_format], artifact.context
    selected, limits = select_cpu_limits(hw_query, ctx, width, device=device, collective_domain=collective_domain)
    params = ParamPlanner(artifact, width, encode_route, param_store_dir,
                          evk_content_ids=evk_content_ids, slot_bytes=slot_bytes)
    flow = artifact.module
    with flow.context, ir.Location.unknown():
        owner = ir.FlatSymbolRefAttr.get(selected)
        flow.operation.attributes['flow.affinity'] = ir.Attribute.parse(f'#flow.device_affinity<{owner}, [0]>')
        passmanager.PassManager.parse('builtin.module(hefra-flow-fuse-pointwise)').run(flow.operation)
        flow.operation.verify()
        stream = to_stream(flow, ctx, width, params, num_slots, slot_bytes, hw=limits,
                           force_single_workgroup=force_single_workgroup)
        hal = to_hal(stream)
        pipeline = artifact.manifest['host_pipeline'] if host_pipeline is None else host_pipeline
        if hasattr(pipeline, 'trace'):
            pipeline = pipeline.trace(flow.context)
        vm, kernels, sites, roots, loads = to_vm(hal, ctx, width, params.parameters, pipeline,
                                                 include_host_summary, host_view_contracts)
        caps = [roots[i+2] for i in range(len(params.parameters))]
        # Workers allocates one scratch span per participating lane. Dispatches
        # are ordered on one queue, so budget the peak, not the sum over sites.
        scratch_peak = max(g.local_scratch_bytes * min(prod(g.grid), CPU_WORKERS_MAX) for *_, g in kernels)
        if sum(roots.values()) + min(max(caps, default=0), 1 << 20) + scratch_peak > limits.memory_bytes:
            raise ValueError('arena, workspace, slots, staging and worker scratch exceed CPU memory capacity')
        image = compile_elf(kernels, ctx, width, target_hash)
        bundle = emit_bundle(vm, image, sites, residue_format=residue_format, target_hash=target_hash,
                             arena_bytes=roots[0], workspace_bytes=roots.get(1, 0), slot_bytes=caps,
                             parameters=params.parameters, loads=loads, numerical_status=artifact.manifest['numerical_status'])
    params.publish()
    out = Path(out_hefra_path)
    out.write_bytes(bundle)
    return out
