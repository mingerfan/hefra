"""Offline AOT compilation of verified Stage 1 RNS bytecode for CPU or CUDA."""
from dataclasses import replace
from math import prod
import os
from pathlib import Path
import platform
import sys

from ..mlir import inspect_scope, ir, passmanager
from ..stage1.native import VerifiedNativeArtifact, verify_stage1_artifact
from ._native_fhe import NATIVE, ckks, lower_planned
from . import _native_wire as wire
from ._cuda_cache import _static_cuda
from ._external_cuda import CudaKernel
from ._kernel_override import KernelOverride, apply_overrides, check_overrides, link_flow_overrides
from ._native_emit import emit_bundle, emit_cuda_bundle
from ._native_external import CpuKernel, KernelCall, LinkedCpuEntry, bind_external_calls, link_cpu_sites
from ._native_fusion import FusionPolicy, resolve_fusions
from ._native_geometry import CPU_WORKERS_MAX
from ._native_hal import to_hal
from ._native_hw import cuda_queue_count, select_target
from ._value_names import value_names, value_table
from ._native_kernels import compile_elf
from ._native_mlir import _block, _host
from ._native_params import ParamPlanner
from ._native_simplify import cancel_inverse_pairs, contract_multiply_add_rns, materialize_passthrough, simplify_rns
from ._native_runtime import CUDA_ASYNC_BUILTINS, MULTIGPU_BUILTINS, run_cpu_bundle, run_cuda_bundle, run_multigpu_bundle
from ._native_stream import to_stream
from ._pass_policy import research_passes
from ._sync_host import LinkedHostEntry, SyncHostFunction
from ._native_vm import _resolve, build_vm, to_vm

__all__ = ['compile_stage2', 'compile_stage2_cpu', 'compile_stage2_cuda', 'run_cpu_bundle', 'run_cuda_bundle',
           'run_multigpu_bundle', 'CUDA_ASYNC_BUILTINS', 'MULTIGPU_BUILTINS', 'CpuKernel', 'CudaKernel', 'KernelCall',
           'SyncHostFunction', 'ckks', 'NATIVE', 'KernelOverride', 'flow_signature', 'value_table']


def _static_fusions(policy, kernel_dir, width):
    """An explicitly supplied, older CUDA SDK may lack optional exports."""
    root = kernel_dir or os.environ.get('HEFRA_CUDA_KERNEL_DIR')
    if not root or not (policy.mac_width or policy.ks_width > 1 or policy.ntt_crt or policy.basis_conv != 'off'):
        return policy
    from .._native.cuda_image import validate_cuda_sidecar
    source = Path(root) / 'rns_dispatch_kernels.cu'
    meta = validate_cuda_sidecar(source.with_suffix('.meta.json'), expected_source=source.name)
    names = {k['entry_name'] for k in meta['kernels']}
    # Greedy chunking needs every smaller width as a possible remainder.
    for d in range(2, policy.ks_width+1):
        if f'hefra_key_switch_inner_d{d}_u{8*width}' not in names:
            policy = replace(policy, ks_digits='off' if d == 2 else str(d-1))
            break
    for k in (4, 8):
        if k <= policy.mac_width and f'hefra_poly_mac{k}_u{8*width}' not in names:
            policy = replace(policy, multi_mac='off' if k == 4 else '4')
            break
    if policy.ntt_crt and not all(f'hefra_ntt_crt_{op}_u{8*width}' in names
                                  for op in ('center', 'correct', 'correct_add')):
        policy = replace(policy, ntt_mod_down='off', ntt_rescale='off')
    if policy.basis_conv != 'off' and f'hefra_basis_conv_u{8*width}' not in names:
        policy = replace(policy, basis_conv='off')
    return policy


def _host_images(externals):
    entries = [e for e in externals.values() if isinstance(e, LinkedHostEntry)]
    # None = legacy/device-only; {} = research host plan with only pre-registered imports.
    return {e.symbol: (e.image, e.entry) for e in entries if e.image} if entries else None


def _link_async_schedule(hal, launches, params, queues, buffer_sites=()):
    """Link the schedule's ordinal references to immutable dispatch, parameter and host tables."""
    from ._native_async_hal import _span
    from ._native_cuda_kernels import _PERSISTENT
    from ._native_math import require
    next_site = sum(initial for initial, *_ in launches)
    devices, calls = [], 0
    for view in _block(_host(hal)).operations:
        op = view.operation
        a = op.attributes
        if op.name == 'hal.device_get':
            devices.append(op.result)
        elif op.name == 'hal.sync_buffer_call':
            require(int(a['site_id']) == calls < len(buffer_sites), 'unresolved physical buffer call')
            site = buffer_sites[calls]
            # Recheck every physical operand against the cyclic descriptor
            # serialized in PLAN_META, not just the host import name.
            from ._native_kernels import _info
            ranks = len(devices)
            if site.impl.v3:
                n, m = len(site.inputs), len(site.outputs)
                ports = [(p.offset, p.size, p.padded, len(_info(p.type)['basis']))
                         for p in (*site.inputs, *site.outputs)]
            else:
                n = m = 1
                ports = [(off, site.size, pad, len(site.impl.basis))
                         for off, pad in ((site.src, site.src_padded), (site.dst, site.dst_padded))]
            require(tuple(a['operandSegmentSizes']) == (n*ranks, m*ranks, 1), 'invalid ranked buffer segments')
            for i, (off, size, pad, limbs) in enumerate(ports):
                for r, device in enumerate(devices):
                    local = len(range(r, limbs, ranks))
                    rows = (limbs + ranks - 1) // ranks if pad and local else local
                    require(_span(op.operands[i*ranks+r], device) == (0, 0, off, rows * (size // limbs)),
                            'physical buffer call disagrees with host site layout')
            calls += 1
        elif op.name == 'hal.device_queue_param_load':
            p = int(a['hefra.param'])
            require(0 <= p < len(params), 'invalid physical parameter ordinal')
            record = params[p]
            require((record['scope'], record['key']) == (a['scope'].value, a['key'].value) and
                    tuple(tuple(map(int, span)) for span in a['spans']) ==
                    wire.load_spans(record, devices.index(op.operands[0])),
                    'physical load disagrees with parameter table')
        elif op.name == 'hal.command_buffer_create' and 'hefra.first' in a:
            first, count = int(a['hefra.first']), int(a['hefra.count'])
            require(first == next_site and 0 < count <= len(launches) - first, 'invalid inference HDS range')
            slots = {r-2 for _, site, _, _ in launches[first:first+count]
                     for r, *_ in site.bindings if 2 <= r < _PERSISTENT}
            require(slots == set(a['hefra.read_slots']), 'schedule read set disagrees with HDS range')
            next_site += count
    require(next_site == len(launches), 'unsubmitted HDS inference sites')
    require(calls == len(buffer_sites), 'unsubmitted buffer call sites')
    return [(initial, site, rank, q if initial else queues[i])
            for i, (initial, site, rank, q) in enumerate(launches)]


def _cuda_bundle(flow, hal, target, params, pipeline, summary, host_views, status, fmt, fuse, kernel_dir, cache_dir,
                 nvcc, async_queues, pack_slabs, num_slots, externals, param_copy_queue, dump_dir,
                 parameter_residency, parameter_budget_bytes, overrides=None, flow_overrides=None, report=None,
                 schedule_policy=None, fusion_policy=None, research=False):
    from ._native_residency import auto_slots, check_slots, initialized_slots, rebind
    from ._native_kernels import _info
    from ._native_multigpu import bind_parameters, gather_results, parameter_uses, plan_rank_sites
    from ._native_cuda_kernels import plan_cuda_sites
    ctx, width, sm = params.ctx, target.width, target.sm
    from ._external_cuda import LinkedCudaEntry
    order, results, kernels, sites, roots, loads, buffers = _resolve(
        hal, ctx, params.parameters, reusable_slots=True, externals=externals)
    try:
        from .. import mlir as mlir_mod
        fused = fuse and getattr(mlir_mod, 'has_nvptx_codegen', lambda: False)()
    except (ImportError, AttributeError):
        fused = False
    ranks = len(target.devices)
    operands, evks = parameter_uses(order, sites, kernels, params, ranks)
    # NVPTX bakes the full basis into the image. Decompose on a mesh rather
    # than executing an unspecialized fused kernel against short rank shards.
    fused = fused and ranks == 1
    names = {i: k[0].attributes['hefra.flow_symbol'].value for i, k in enumerate(kernels)
             if (fused or flow_overrides) and not isinstance(k, LinkedCudaEntry) and not isinstance(k[0], tuple) and
             k[0].name == 'flow.executable' and 'hefra.mac_width' not in k[0].attributes and
             'hefra.ntt_crt' not in k[0].attributes}
    # Logical image slots 0/1 are reserved for static/fused kernels. Compact
    # only the images actually referenced by physical dispatches at emission.
    provider_slots, provider_images, external_indices = {}, {}, {}
    for i, k in enumerate(kernels):
        if isinstance(k, LinkedCudaEntry):
            idx = provider_slots.setdefault(k.image, 2 + len(provider_slots))
            external_indices[i] = idx
            _, contracts = provider_images.setdefault(idx, (k.image, {}))
            if contracts.setdefault(k.entry, k.contract) != k.contract:
                raise ValueError(f'conflicting CUDA ABI for {k.entry} within one image')
    if flow_overrides:
        # A Flow binding replaces code generation, not a particular static launch.
        # Resolve before planning so the allocator sees the actual table and scratch needs.
        bindings, flow_images = link_flow_overrides(flow_overrides, names, kernels, sm, width, 2 + len(provider_images))
        provider_images.update(flow_images)
        names = {i: bindings.get(symbol, symbol) for i, symbol in names.items() if fused or symbol in bindings}
    plain = sum(p['scope'] != 'evk' for p in params.parameters)
    if report is not None:
        from collections import Counter
        report['logical_parameter_scopes'] = dict(Counter(p['scope'] for p in params.parameters))
    use_async = (ranks > 1 or async_queues is True or pack_slabs is True
                 or (async_queues is None and plain > 8))
    plan = None
    if use_async and ranks == 1 and not buffers and any(isinstance(e, LinkedHostEntry) for e in externals.values()):
        raise ValueError('host view functions currently require a single queue without slab packing')
    if not use_async:
        plan = plan_cuda_sites(kernels, sites, ctx, width, names, v3=async_queues is None and not externals,
                               external_images=external_indices, evks={i: v[0] for i, v in evks.items()},
                               host_boundaries=any(isinstance(e, LinkedHostEntry) for e in externals.values()))
        use_async = not externals and async_queues is None and len(plan.init) + sum(map(len, plan.groups)) > 1024
    launches, init, infer = [], [], []

    def append(site, is_init):
        k = len(site.constants)
        if site.shared > target.limits.shared_mem_per_block:
            raise ValueError('CUDA launch exceeds target shared memory capacity')
        (init if is_init else infer).append((f'hal.dispatch_c{k}' if k else 'hal.dispatch',
                                              len(launches), *site.constants))
        launches.append((is_init, site))
    vm_options, wire_options = {}, {}
    dedicated = parameter_residency != 'streaming'

    def slot_budget(workspace, persistent):
        remaining = target.limits.memory_bytes - roots[0] - workspace - persistent
        if remaining < 0:
            raise ValueError('arena, workspace and persistent tables exceed GPU memory capacity')
        return remaining if parameter_budget_bytes is None else min(parameter_budget_bytes, remaining)

    packed = False
    if schedule_policy and not use_async:
        raise ValueError('schedule_policy requires the async CUDA path')
    if use_async:
        schedule_report = {} if report is not None or dump_dir is not None else None
        packed = plain > 8 if pack_slabs is None else pack_slabs
        views, mappings, caps = bind_parameters(operands, sites, params, target, num_slots, packed, dedicated=dedicated)
        fn = _block(_host(flow))
        lengths, offsets = (list(_host(hal).attributes['hefra.'+k]) for k in ('input_lengths', 'input_offsets'))
        groups, initial, workspace, persistent, hcg = plan_rank_sites(
            kernels, sites, ctx, width, ranks, views, [(0, o, n) for o, n in zip(offsets, lengths, strict=True)],
            results, names, evks=evks, tile_mappings=mappings if packed and plain > 32 else None,
            external_images=external_indices, transport=target.transport,
            schedule_policy=schedule_policy, report=schedule_report)
        if ranks > 1:
            results, roots[0] = gather_results(groups, hcg, ranks, results,
                                               [v.type for v in fn.operations[-1].operands], roots[0], ctx.N, width)
        # The first HAL supplies logical bindings/geometry. Only the scheduled
        # Stream determines inference submissions, for one or many ranks.
        from ._native_async_stream import scheduled_stream
        from ._native_async_hal import lower_schedule
        budget = slot_budget(workspace, persistent)
        permanent = range(len(params.parameters)) if dedicated else ()
        if parameter_residency == 'auto':
            placement = auto_slots(mappings, params.parameters, num_slots, budget)
            if placement is not None:
                selected, caps, permanent = placement
                for group, old, new in zip(groups, mappings, selected, strict=True):
                    if old != new:
                        for i, cmd in enumerate(group):
                            if cmd[0] == 'launch':
                                group[i] = ('launch', cmd[1], rebind(cmd[2], old, new))
                mappings = selected
        check_slots(caps, num_slots, budget)
        initialized = initialized_slots(groups, mappings, permanent) if permanent else {}
        scheduled, launches, init = scheduled_stream(groups, initial, mappings, target, params.parameters,
                                                     caps, copy_queue=param_copy_queue, hcg=hcg, initialized=initialized,
                                                     schedule_policy=schedule_policy, report=schedule_report,
                                                     dump_dir=dump_dir)
        if report is not None:
            report['schedule'] = schedule_report
        if dump_dir is not None:
            (dump_dir / 'scheduled.stream.mlir').write_text(str(scheduled) + '\n')
        physical_hal, infer, queues = lower_schedule(scheduled, queue_count=cuda_queue_count(target),
                                                     launches=launches, hcg=hcg, target=target, initialized=initialized)
        if dump_dir is not None:
            (dump_dir / 'scheduled.hal.mlir').write_text(str(physical_hal) + '\n')
        launches = _link_async_schedule(physical_hal, launches, params.parameters, queues, buffers)
        batch_limit = (schedule_policy or {}).get('batch_limit')
        if report is not None or batch_limit is not None:
            from ._schedule_policy import check_ranges
            ranges = check_ranges(infer, launches, batch_limit)
            if schedule_report is not None:
                schedule_report['dispatch_ranges'] = ranges

        def shard_size(ty):
            ct = _info(ty)
            rows = (len(ct['basis']) + ranks - 1) // ranks
            return ct['ncomp'] * rows * ctx.N * width

        vm_options.update(rank_count=ranks, async_mode=True, buffer_sites=buffers,
                          input_lengths=[shard_size(v.type) for v in fn.arguments])
        wire_options.update(target=target, collective_groups=hcg)
    else:
        for site in plan.init:
            append(site, True)
        # v2 uses the implicit fence chain. In auto mode the logical sites
        # start with dedicated slots, so their original roots are unambiguous.
        workspace, persistent = plan.workspace_bytes, plan.persistent_bytes
        budget = slot_budget(workspace, persistent)
        caps = [0] * sum(r >= 2 for r in roots)
        for p, slot in loads:
            caps[slot] = max(caps[slot], wire.slot_size(params.parameters[p]))
        params.check_capacity(max(caps, default=0))
        placement = None
        if parameter_residency == 'auto':
            slots = dict(loads)
            original = [{p: slots[p] for p in row.values()} for row in operands]
            placement = auto_slots(original, params.parameters, num_slots, budget)
            if placement is not None:
                selected, caps, fixed = placement
                init.extend(('param.load_slot', p, slot) for p, slot in fixed.items())
                occupants = {s: p for p, s in fixed.items()}
        check_slots(caps, num_slots, budget)
        for command in order:
            if command[0] == 'hal.dispatch':
                i = command[1]
                if placement is not None:
                    for p, slot in selected[i].items():
                        if occupants.get(slot) != p:
                            infer.append(('param.load_slot', p, slot))
                            occupants[slot] = p
                for site in plan.groups[i]:
                    append(rebind(site, original[i], selected[i]) if placement is not None else site, False)
            elif dedicated and command[0] == 'param.load_slot':
                if placement is None:
                    init.append(command)
            else:
                infer.append(command)
    if report is not None:
        from ._schedule_policy import cuda_report
        report['cuda_plan'] = cuda_report(target, params.parameters, caps, init, infer, use_async=use_async,
                                          packed=packed, launches=launches, roots=roots,
                                          workspace=workspace, persistent=persistent)
    vm, output_spans = build_vm(hal, width, results, infer, pipeline, summary, host_views, init_order=init, **vm_options)
    # Specialize once per image, never per thread. Include P even when
    # only a short working prefix appears at the model's public ports.
    bits = max(30, max(ctx.working_prime_universe + ctx.ordered_P).bit_length()) if width == 4 else None
    static = None
    if overrides:
        # Built-in contracts are the reference ABI. Redirect before images are compacted.
        static = _static_cuda(sm, kernel_dir, cache_dir, nvcc, bits, ring_degree=ctx.N)
        launches, override_images, counts = apply_overrides(launches, overrides, static[1], sm,
                                                            2 + len(provider_images))
        provider_images.update(override_images)
        if report is not None:
            report['kernel_overrides'] = counts
    used = sorted({row[1].image for row in launches})
    if flow_overrides:
        for symbol, binding in bindings.items():
            if binding.image not in used:
                raise ValueError(f'flow_overrides: no launch for @{symbol}')
        if report is not None:
            counts = Counter(row[1].image for row in launches)
            report['flow_overrides'] = {symbol: counts[binding.image] for symbol, binding in bindings.items()}
    sources = dict(provider_images)
    if 0 in used:
        sources[0] = static or _static_cuda(sm, kernel_dir, cache_dir, nvcc, bits, ring_degree=ctx.N)
    if 1 in used:
        # Only unbound regions belong in the NVPTX image.
        entries = names.values()
        if flow_overrides:
            entries = (name for name in entries if isinstance(name, str))
        entry_names = list(dict.fromkeys(entries))
        image, meta = mlir_mod.compile_flow_pointwise_cubin(flow, sm, width, entry_names=entry_names)
        contracts = {k['entry_name']: k for k in meta}
        if len(contracts) != len(meta) or set(contracts) != set(entry_names):
            raise ValueError('NVPTX codegen returned unexpected CUDA entry names')
        sources[1] = image, contracts
    images, indexes, by_bytes = [], {}, {}
    for i in used:
        image, contracts = sources[i]
        idx = by_bytes.setdefault(image, len(images))
        indexes[i] = idx
        if idx == len(images):
            images.append((image, dict(contracts)))
        else:
            for name, contract in contracts.items():
                if images[idx][1].setdefault(name, contract) != contract:
                    raise ValueError(f'conflicting CUDA ABI for {name} within one image')
    if any(key != value for key, value in indexes.items()):
        launches = [(init_only, replace(site, image=indexes[site.image]), *rest) for init_only, site, *rest in launches]
    return emit_cuda_bundle(vm, images, launches, sm=sm, residue_format=fmt, arena_bytes=roots[0],
                            persistent_bytes=persistent, workspace_bytes=workspace, output_spans=output_spans,
                            slot_bytes=caps, parameters=params.parameters,
                            numerical_status='Unknown' if overrides else status,
                            research=bool(research or externals or overrides),
                            host_images=_host_images(externals), buffer_sites=buffers, **wire_options)


def flow_signature(flow):
    """The host function's name, argument and result types: what extra passes must keep."""
    fn = _host(flow)
    block = _block(fn)
    ret = block.operations[len(block.operations) - 1]
    return (fn.attributes['sym_name'].value, tuple(str(a.type) for a in block.arguments),
            tuple(str(v.type) for v in ret.operands))


def _plaintext_count(flow):
    """Count distinct logical PT encodes before choosing a materialization route."""
    keys = set()
    for view in _block(_host(flow)).operations:
        op = view.operation
        if op.name == 'rns.encode_ckks':
            ref = op.operands[0].owner
            if getattr(ref, 'name', None) != 'rns.raw_ref':
                raise ValueError('constant encoding requires a direct rns.raw_ref operand')
        elif op.name == 'rns.pt_ref':
            ref = op
        else:
            continue
        keys.add((op.name, ref.attributes['sha256'].value, op.result.type))
    return len(keys)


def _slot_plaintexts(flow, params):
    """MAC captures that may need a simultaneous set of immutable mounts.

    Online encodes consume a slot earlier and produce ordinary arena values.
    Use the same cached route as Stream, without assigning parameter ordinals.
    """
    blocked = set()
    for view in _block(_host(flow)).operations:
        op = view.operation
        if op.name == 'rns.pt_unpack':
            source = op.operands[0].owner
            kind = getattr(source, 'name', None)
            if kind == 'rns.pt_ref' or (kind == 'rns.encode_ckks' and params._constant(source)[0] == 'pt'):
                blocked.add(op.result)
    return blocked


def compile_stage2(s1_dir, out_hefra_path, *, hw_query=None, residue_format='canonical_u64_le',
                   encode_route='auto', num_slots=None, slot_bytes=None, param_store_dir=None,
                   include_host_summary=None, host_pipeline=None, allow_research=False,
                   evk_content_ids=None, device=None, collective_domain=None, host_view_contracts=None,
                   force_single_workgroup=False, backend=None, fuse_pointwise_nvptx=True,
                   kernel_dir=None, cache_dir=None, nvcc=None, async_queues=None, pack_slabs=None,
                   kernel_bindings=None, param_copy_queue=None, ir_dump_dir=None,
                   parameter_residency='streaming', parameter_budget_bytes=None, c2s0_only=False,
                   stage2_fusions=None, expected_stage1_sha256=None,
                   rns_passes=(), extra_passes=(), kernel_overrides=None, flow_overrides=None, report=None,
                   schedule_policy=None):
    """Select the target offline; return a standalone HFR0 bundle path.

    expected_stage1_sha256 pins an independently approved root. Reopen the
    handoff and check its payloads before planning; never authorize based on
    a digest supplied by the cache itself. An explicit cache_dir must be
    trusted local storage. Native CUDA may reuse certified i64 coefficients
    across targets, independently of the final parameter layout.

    Multi-rank CUDA uses static HDS1 (v4 when smaller or required, else v3). Small single-device models
    retain v2 unless async queues or packing are requested. In auto mode
    larger plaintext catalogs are packed into content-addressed weight slabs.

    Supply the immutable EVK digests by name, matching the Stage 1 storage
    layout (full v0 when absent), or pass a trusted evk_content_ids(requirements)
    returning that mapping. It receives the post-selection native EVKs and
    detached ordered external sites once, after simplification and before
    parameter linking. CUDA gathers only each rank's live digit rows at the
    highest required basis (including its P);
    slot_bytes limits the projected slot, not the mounted key file. No key payloads,
    GPU driver or mounted device are needed to compile. CUDA uses reusable
    physical slots, an open-time table initializer and, when available, the
    native profile's fused pointwise compiler. ``kernel_dir`` designates the
    static CUDA SDK source directory (defaults to runtime/cuda in a checkout).
    param_copy_queue selects an explicit logical parameter-transfer queue on a
    single CUDA device and opts into async scheduling. Invalid queues are rejected.
    parameter_residency='streaming' (default) loads in inference. 'resident'
    gives each packed parameter a dedicated slot and uploads once per reading
    rank at Session open. 'auto' chooses full residency if it fits, otherwise
    keeps hot parameters and streams the rest using a static slot schedule.
    parameter_budget_bytes optionally caps the sum of
    physical slot capacities per GPU, in addition to the target memory limit.
    ir_dump_dir optionally receives the logical Stream and, for async CUDA,
    the post-packing Stream and HAL schedules in target rank order.
    c2s0_only=True is a research measurement ABI: after full Gate 1B,
    expose only the unique checked C2S L0 CT -> CT call, before real
    rescale. Multiple L0 call sites are ambiguous and rejected.
    For research imports, kernel_bindings maps (semantic_id, contract_sha256)
    to trusted (KernelCall, target) -> CpuKernel, CudaKernel or SyncHostFunction selectors for this compilation.

    ``rns_passes`` is a list or tuple of trusted MLIR pipelines on simplified
    v1 RNS, before EVK provisioning and built-in fusions. The full single-device
    CPU or CUDA host, including KeySwitch and expanded bootstrap arithmetic, is
    editable. External bindings and the isolated C2S timing ABI are excluded.
    Every nonempty request, even ``cse``, needs
    ``allow_research=True`` and produces an Unknown research plan. Only the
    interface and resource boundary are checked, not arithmetic equivalence.

    ``extra_passes`` are MLIR pass pipelines (registered names or full
    ``builtin.module(...)`` pipelines) run on the flow module after the
    built-in fusion and before stream lowering. They may rewrite the program
    but not its interface: the host function's argument and result types are
    checked afterwards, and stream lowering rejects anything it cannot lower.
    Neither check sees a changed result. Only plain ``cse`` and ``canonicalize``
    keep the Stage 1 verdict; any other pipeline needs ``allow_research=True``
    and yields an ``Unknown`` research plan, which the runtime runs only with
    its own opt-in. External kernels are already bound at this point, and
    the isolated C2S measurement ABI does not accept custom passes.

    ``kernel_overrides`` maps static CUDA export names (e.g. ``hefra_ntt_rows_u64``)
    to KernelOverride author exports with an identical ABI. With or without
    ``rns_passes``, this redirects every matching static launch in the final
    plan, not just author-fused sites. No match is an error. Research only:
    it needs ``allow_research=True`` and yields an ``Unknown`` research plan.
    ``flow_overrides`` maps a pointwise ``flow.executable`` symbol (without @)
    after ``extra_passes`` to a KernelOverride. On a single CUDA device, replace
    every dispatch of that symbol with one author kernel instead of generating
    NVPTX or expanding its arithmetic. Pass K same-type polynomial inputs, the
    ordered modulus table, one output, then N. Research only; no silent fallback.
    ``schedule_policy`` optionally bounds inference prefetch, collective
    lookahead, paired gathers and per-rank dispatch batches on async CUDA. Omit it
    for the original scheduler. ``report`` receives physical plan statistics.
    """
    from ._schedule_policy import validate_policy
    validate_policy(schedule_policy)
    directory = s1_dir.root if isinstance(s1_dir, VerifiedNativeArtifact) else s1_dir
    if type(rns_passes) not in (list, tuple):
        raise ValueError('rns_passes must be a list or tuple of MLIR pass pipeline strings')
    rns_passes = tuple(rns_passes)
    if rns_passes:
        if any(not isinstance(p, str) or not p.strip() for p in rns_passes):
            raise ValueError('rns_passes must contain nonempty MLIR pass pipeline strings')
        if allow_research is not True:
            raise ValueError('rns_passes require research opt-in (allow_research=True)')
        if kernel_bindings is not None:
            raise ValueError('rns_passes cannot be combined with kernel_bindings')
    extra_passes = tuple(extra_passes)
    if any(not isinstance(p, str) or not p for p in extra_passes):
        raise ValueError('extra_passes must be MLIR pass pipeline strings')
    custom_passes = research_passes(extra_passes)
    if custom_passes and allow_research is not True:
        raise ValueError(f'extra Stage 2 passes {list(custom_passes)} are not known to preserve the result: '
                         'they require research opt-in (allow_research=True)')
    kernel_overrides = check_overrides(kernel_overrides)
    if kernel_overrides and allow_research is not True:
        raise ValueError('kernel overrides require research opt-in (allow_research=True)')
    if flow_overrides is not None:
        flow_overrides = check_overrides(flow_overrides, flow=True)
        if flow_overrides and allow_research is not True:
            raise ValueError('flow_overrides require research opt-in (allow_research=True)')
    with inspect_scope():
        artifact = verify_stage1_artifact(directory, allow_research=allow_research)
        if expected_stage1_sha256 is not None:
            from ..stage1._native_artifact import verify_pinned_payloads
            verify_pinned_payloads(artifact, expected_stage1_sha256)
    widths = {'canonical_u64_le': 8, 'canonical_u32_le': 4}
    if residue_format not in widths:
        raise ValueError('unsupported Stage 2 residue format')
    width, ctx = widths[residue_format], artifact.context

    def values():  # scans the whole graph, so only for a query that names values
        with artifact.module.context:
            return value_names(artifact.module, artifact.manifest)
    target = select_target(hw_query, ctx, width, backend=backend, device=device, collective_domain=collective_domain,
                           values=values)
    if rns_passes:
        from . import _rns_passes
        _rns_passes.check_scope(artifact, target, out_hefra_path, ir_dump_dir, c2s0_only=c2s0_only,
                                host_pipeline=host_pipeline, host_view_contracts=host_view_contracts,
                                summary=include_host_summary)
    if report is not None:
        report.update(device=target.device, devices=list(target.devices), replicas=list(target.replicas))
    cuda = target.backend == 'cuda'
    if schedule_policy and (not cuda or target.replicas):
        raise ValueError('schedule_policy requires CUDA without batch replicas')
    if kernel_overrides and not cuda:
        raise ValueError('kernel overrides replace static CUDA exports; this plan targets the CPU')
    if flow_overrides and (not cuda or len(target.devices) != 1 or target.replicas):
        raise ValueError('flow_overrides require a single CUDA device without batch replicas')
    if parameter_residency not in ('streaming', 'resident', 'auto'):
        raise ValueError('parameter_residency must be streaming, resident or auto')
    if parameter_budget_bytes is not None and (type(parameter_budget_bytes) is not int or parameter_budget_bytes <= 0):
        raise ValueError('parameter_budget_bytes must be a positive integer')
    if not cuda and (parameter_residency != 'streaming' or parameter_budget_bytes is not None):
        raise ValueError('parameter residency and parameter budgets require CUDA')
    fusion_policy = resolve_fusions(
        stage2_fusions, backend=target.backend, ranks=len(target.devices),
        parameter_residency=parameter_residency if cuda else None,
        fuse_pointwise_nvptx=fuse_pointwise_nvptx if cuda else False,
    )
    if cuda:
        fusion_policy = _static_fusions(fusion_policy, kernel_dir, width)
    if cuda and force_single_workgroup:
        raise ValueError('force_single_workgroup is a CPU-only geometry')
    if any(x is not None and type(x) is not bool for x in (pack_slabs, async_queues)):
        raise ValueError('pack_slabs and async_queues must be booleans or None')
    if param_copy_queue is not None:
        if (not cuda or len(target.devices) != 1 or async_queues is False or type(param_copy_queue) is not int
                or not 0 <= param_copy_queue < cuda_queue_count(target)):
            raise ValueError('param_copy_queue must select an available queue on a single async CUDA device')
        async_queues = True
    dump_dir = Path(ir_dump_dir) if ir_dump_dir is not None else None
    flow = artifact.module
    with inspect_scope(), flow.context, ir.Location.unknown():
        from ._native_c2s import expand_c2s, isolate_c2s, cse_boundary
        if type(c2s0_only) is not bool:
            raise ValueError('c2s0_only must be a boolean')
        segments = expand_c2s(artifact, allow_research)
        if segments and len(target.devices) != 1:
            raise ValueError('C2S QP plaintexts require single-device placement')
        if c2s0_only:
            if host_pipeline is not None or artifact.manifest['host_pipeline']:
                raise ValueError('C2S measurement cannot inherit a host pipeline')
            flow, segments = isolate_c2s(flow, segments)
        if custom_passes and c2s0_only:
            raise ValueError('extra Stage 2 passes cannot be combined with c2s0_only')
        direct = lower_planned(artifact, target, kernel_bindings, allow_research)
        if custom_passes and (direct or artifact.manifest['imports']):
            raise ValueError(f'extra Stage 2 passes {list(custom_passes)} cannot be combined with external kernels')
        owner = ir.FlatSymbolRefAttr.get(target.device)
        flow.operation.attributes['flow.affinity'] = ir.Attribute.parse(f'#flow.device_affinity<{owner}, [0]>')
        externals, calls = {}, ()
        if artifact.manifest['imports'] or direct:
            externals, calls = bind_external_calls(flow, ctx, target, residue_format, kernel_bindings, direct=direct,
                                                   allow_research=allow_research, single_workgroup=force_single_workgroup)
            host_views_v1 = any(isinstance(e, LinkedHostEntry) and not e.buffers for e in externals.values())
            if cuda and any(isinstance(e, LinkedHostEntry) and e.buffers for e in externals.values()):
                if async_queues is False:
                    raise ValueError('borrowed buffer calls require scheduled CUDA execution')
                async_queues = True
            elif externals and cuda and len(target.devices) == 1:
                # Single-device imports default to the single-queue v2 path. For CUDA
                # kernels, async queues and slab packing are opt-in: the G=1 ranked
                # planner hands external sites to the same site planner as the v2 path.
                # The scheduled path has no boundary for v1 host views.
                if host_views_v1 and (async_queues or pack_slabs):
                    raise ValueError('host view functions currently require a single queue without slab packing')
                async_queues = False if async_queues is None else async_queues
                pack_slabs = False if pack_slabs is None else pack_slabs
        nplain = _plaintext_count(flow) if cuda else 0
        preplan_async = cuda and (len(target.devices) > 1 or async_queues is True or pack_slabs is True)
        can_pack = pack_slabs is True or (pack_slabs is None and nplain > 8 and (preplan_async or async_queues is None))
        params = ParamPlanner(artifact, width, encode_route, param_store_dir, prefer_coeff=can_pack and nplain > 32,
                              evk_content_ids=None if callable(evk_content_ids) else evk_content_ids, slot_bytes=slot_bytes,
                              cache_dir=cache_dir if cuda else None)
        if segments:
            params.stage_qp_plaintexts()
        with cse_boundary(flow, segments):
            simplify_rns(flow, params)
        if rns_passes or (custom_passes and segments):
            params.author_resources()
        if rns_passes:
            _rns_passes.run(artifact, rns_passes, dump_dir, params)
            if report is not None:
                report['rns_passes'] = list(rns_passes)
        if callable(evk_content_ids):
            from ._native_fhe import requirements
            request = requirements(artifact, target, calls, externals, flow=flow)
            params.bind_evks(evk_content_ids(request))
        if fusion_policy.cancel_ntt != 'off':
            cancel_inverse_pairs(flow, mode=fusion_policy.cancel_ntt)
        materialize_passthrough(flow)
        if fusion_policy.effective_madd(ranks=len(target.devices)):
            contract_multiply_add_rns(flow, mode=fusion_policy.madd or 'auto')
        if cuda and len(target.devices) == 1 and fusion_policy.ntt_crt:
            from ._native_ntt_crt import outline_ntt_crt
            outline_ntt_crt(flow, ctx, fusion_policy)
        if fusion_policy.mac_width:
            from ._native_mac import outline_mac_trees
            # A streaming slot can be overwritten between two unpack sites.
            # Don't require concurrent mounts in a budgeted/streaming plan.
            budgeted = num_slots is not None or parameter_budget_bytes is not None
            may_stream = parameter_residency == 'streaming' or (parameter_residency == 'auto' and budgeted)
            outline_mac_trees(flow, fusion_policy, blocked_pt=_slot_plaintexts(flow, params) if may_stream else set())
        passmanager.PassManager.parse('builtin.module(hefra-flow-fuse-pointwise)').run(flow.operation)
        flow.operation.verify()
        if extra_passes:
            before = flow_signature(flow)
            for pipeline in extra_passes:
                text = pipeline if pipeline.startswith('builtin.module(') else f'builtin.module({pipeline})'
                passmanager.PassManager.parse(text).run(flow.operation)
            flow.operation.verify()
            after = flow_signature(flow)
            if after != before:
                raise ValueError(f'extra Stage 2 passes changed the program interface: {before} -> {after}')
            if report is not None:
                report['extra_passes'] = list(extra_passes)
                if custom_passes:
                    report['research_passes'] = list(custom_passes)
        params.stage_packed_plaintexts(flow)
        # Async assigns physical slots *after* packing; logical siblings in
        # one slab may share one physical slot even in the very same kernel.
        # CUDA checks the byte budget after EVK projection, not on logical source files.
        logical_limit = None if preplan_async or parameter_residency != 'streaming' else num_slots
        stream = to_stream(flow, ctx, width, params, logical_limit,
                           None if cuda else slot_bytes, hw=target.limits,
                           force_single_workgroup=force_single_workgroup, reusable_slots=cuda, externals=externals,
                           fusion_policy=fusion_policy, cuda_sm=target.sm)
        if dump_dir is not None:
            dump_dir.mkdir(parents=True, exist_ok=True)
            (dump_dir / 'logical.flow.mlir').write_text(str(flow) + '\n')
            (dump_dir / 'logical.stream.mlir').write_text(str(stream) + '\n')
        hal = to_hal(stream)
        pipeline = artifact.manifest['host_pipeline'] if host_pipeline is None else host_pipeline
        if hasattr(pipeline, 'trace'):
            pipeline = pipeline.trace(flow.context)
        research = bool(rns_passes or custom_passes or flow_overrides)
        status = 'Unknown' if direct or research else artifact.manifest['numerical_status']
        if cuda:
            bundle = _cuda_bundle(flow, hal, target, params, pipeline, include_host_summary, host_view_contracts,
                                  status, residue_format, fuse_pointwise_nvptx, kernel_dir, cache_dir, nvcc,
                                  async_queues, pack_slabs, num_slots, externals, param_copy_queue, dump_dir,
                                  parameter_residency, parameter_budget_bytes, overrides=kernel_overrides,
                                  flow_overrides=flow_overrides, report=report, schedule_policy=schedule_policy,
                                  fusion_policy=fusion_policy, research=research)
        else:
            targets = {'x86_64': 0xf5f1722889ca197a, 'aarch64': 0x23afebea58df38d8}
            if sys.platform != 'linux' or platform.machine() not in targets:
                raise ValueError('M0 ELF requires a baseline Linux x86_64/aarch64 compiler')
            target_hash = targets[platform.machine()]
            vm, kernels, sites, roots, loads, outputs, buffers = to_vm(
                hal, ctx, width, params.parameters, pipeline, include_host_summary, host_view_contracts, externals=externals)
            caps = [roots[i+2] for i in range(len(params.parameters))]
            local = [k for k in kernels if not isinstance(k, LinkedCpuEntry)] if externals else kernels
            scratch_peak = max((g.local_scratch_bytes * min(prod(g.grid), CPU_WORKERS_MAX) for *_, g in local), default=0)
            if sum(roots.values()) + min(max(caps, default=0), 1 << 20) + scratch_peak > target.limits.memory_bytes:
                raise ValueError('arena, workspace, slots, staging and worker scratch exceed CPU memory capacity')
            image = compile_elf(local, ctx, width, target_hash) if local else None
            site_images = None
            if externals:
                sites, site_images = link_cpu_sites(kernels, sites, image)
                image = None
            bundle = emit_bundle(vm, image, sites, residue_format=residue_format, target_hash=target_hash,
                                 arena_bytes=roots[0], workspace_bytes=roots.get(1, 0), slot_bytes=caps,
                                 parameters=params.parameters, loads=loads, numerical_status=status,
                                 site_images=site_images, output_spans=outputs,
                                 research=bool(externals or research),
                                 research_images={e.image for e in externals.values() if isinstance(e, LinkedCpuEntry)},
                                 host_images=_host_images(externals), buffer_sites=buffers)
    params.publish()
    out = Path(out_hefra_path)
    out.write_bytes(bundle)
    return out


def compile_stage2_cpu(s1_dir, out_hefra_path, **options):
    """Compile a CPU-only HDS1 v1 plan. Never fall back from an unsupported topology."""
    return compile_stage2(s1_dir, out_hefra_path, backend='cpu', **options)


def compile_stage2_cuda(s1_dir, out_hefra_path, **options):
    """Compile one CUDA plan selected by ``hw_query`` (sm70 or sm80)."""
    return compile_stage2(s1_dir, out_hefra_path, backend='cuda', **options)
