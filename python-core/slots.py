"""Machine-readable list of the places an outside agent may change hefra's output.

Each slot names what may be written, how hefra picks it up (the hook), which
checks it must pass (gates), and its limits. Agents (Arthas's plan_server) read
this list instead of keeping their own, so a new slot needs no agent change.
``check_hooks()`` confirms that every hook named here exists in this build.

Writable paths use ``<name>`` for the slot directory ``arthas/<name>/``, the
opt-in layer registered in ``layers.py`` (default_enabled=False, packaged=False).
"""
import inspect

SCHEMA = 'hefra-slots/1'

SLOTS = (
    dict(id='mlir_pass.stage1_fhe', kind='mlir_pass', status='available', ir='fhe',
         writable=['arthas/<name>/*.cpp', 'arthas/<name>/*.h', 'arthas/<name>/hefra_ext.py'],
         hook='hefra.stage1.native.compile_stage1(extra_passes=...)',
         naming='arthas-<name-with-hyphens>-*',
         gates=['source_hygiene', 'nm_isolation', 'pass_prefix', 'gate_1a', 'gate_1b'],
         limits=['runs after level/scale planning, before Gate 1A',
                 'C++ passes need a process built with --extra-ext arthas/<name>']),
    dict(id='mlir_pass.stage2_flow', kind='mlir_pass', status='research', ir='flow',
         requires=['allow_research'],
         writable=['arthas/<name>/*.cpp', 'arthas/<name>/*.h', 'arthas/<name>/hefra_ext.py'],
         hook='hefra.stage2.compile_stage2(extra_passes=...)',
         naming='arthas-<name-with-hyphens>-*',
         gates=['source_hygiene', 'nm_isolation', 'pass_prefix', 'flow_signature', 'stream_lowering'],
         limits=['runs after hefra-flow-fuse-pointwise, before stream lowering',
                 'must keep the host function name, argument and result types',
                 'research plan (Unknown numerical status): the checks do not cover the arithmetic',
                 'not together with external kernels or C2S regions',
                 'C++ passes need a process built with --extra-ext arthas/<name>']),
    dict(id='cuda_kernel.device_only', kind='cuda_kernel', status='available',
         writable=['arthas/<name>/*.cu', 'arthas/<name>/*.cuh', 'arthas/<name>/*.meta.json',
                   'arthas/<name>/hefra_ext.py'],
         hook='ExtensionSpec(cuda_kernels=...) (aot-cuda profile) or an offline nvcc build',
         abi='cuda-sidecar/1', targets=['sm70', 'sm80'],
         gates=['sidecar_schema', 'cubin_audit'],
         limits=['an image alone does not enter a model: bind it with external_kernel or a kernel_override slot']),
    dict(id='external_kernel.custom_call', kind='external_kernel', status='research',
         requires=['allow_research'],
         writable=['arthas/<name>/*.cu', 'arthas/<name>/*.meta.json', 'arthas/<name>/*.py'],
         hook='hefra.stage2.compile_stage2(kernel_bindings={(semantic_id, contract_sha256): selector})',
         abi='cuda-sidecar/1: binding 0 RO input ciphertext, binding 1 RW output ciphertext, <= 4 u64 constants',
         gates=['contract_sha256', 'sidecar_schema', 'cubin_audit', 'placement_check'],
         limits=['one ciphertext in, one ciphertext of the same type out',
                 'single GPU: single queue by default; async_queues/pack_slabs are opt-in']),
    dict(id='kernel_override.rns', kind='kernel_override', status='research',
         requires=['allow_research'],
         writable=['arthas/<name>/*.cu', 'arthas/<name>/*.cuh', 'arthas/<name>/*.meta.json'],
         hook='hefra.stage2.compile_stage2(kernel_overrides={static_export: KernelOverride})',
         abi='identical to the replaced export of runtime/cuda/rns_dispatch_kernels.meta.json',
         replaceable='every export of runtime/cuda/rns_dispatch_kernels.meta.json',
         gates=['sidecar_schema', 'cubin_audit', 'abi_identical', 'used_by_plan', 'bitwise_vs_builtin'],
         limits=['CUDA only', 'research plan (Unknown numerical status)',
                 'bitwise_vs_builtin is run by the caller: compile with and without, compare output words']),
    dict(id='kernel_override.flow', kind='kernel_override', status='research',
         requires=['allow_research'],
         writable=['arthas/<name>/*.cu', 'arthas/<name>/*.cuh', 'arthas/<name>/*.meta.json'],
         hook='hefra.stage2.compile_stage2(flow_overrides={flow_symbol: KernelOverride})',
         abi='cuda-sidecar/1: K RO polynomials, RO Mod table, RW polynomial, u64 N',
         gates=['sidecar_schema', 'cubin_audit', 'flow_signature', 'used_by_plan', 'bitwise_vs_builtin'],
         limits=['single CUDA device', 'all dispatches of the named pointwise executable after extra_passes',
                 'same polynomial type on every port, no aliases, no reindexing',
                 'caller compares output words against the region without replacement']),
    dict(id='host_function', kind='host_function', status='available',
         writable=['arthas/<name>/*.cpp', 'arthas/<name>/hefra_ext.py'],
         hook="ExtensionSpec(registration_kinds=('host_funcs',))",
         naming='arthas_<name>_*', gates=['source_hygiene', 'nm_isolation'],
         limits=['synchronous calls only']),
    dict(id='placement.batch', kind='placement', status='available',
         hook='placement TOML [placements.<input>] kind="shard" axis="batch" over a collective domain',
         gates=['value_names', 'replica_limits'],
         limits=['interface inputs only', 'every replica runs the same single-device bundle',
                 'replica fan-out is a deployment choice, like --cuda-uuids; it is not stored in the .hefra']),
    dict(id='placement.value', kind='placement', status='proposed',
         hook='placement TOML [placements.v<k>] device=... in a multi-GPU plan',
         limits=['value names resolve (stage2.value_table); the CUDA domain planner still rejects them']),
)


def manifest(revision=None):
    """The list as plain data, ready for JSON."""
    return {'schema': SCHEMA, 'hefra_commit': revision, 'slots': [dict(s) for s in SLOTS]}


def check_hooks():
    """Names of hooks this build lacks (empty when the list matches the code)."""
    from .stage1.native import compile_stage1
    from .stage2.native import compile_stage2
    have = set(inspect.signature(compile_stage1).parameters) | {
        f'stage2:{p}' for p in inspect.signature(compile_stage2).parameters}
    missing = []
    for slot, needed in (('mlir_pass.stage1_fhe', 'extra_passes'), ('mlir_pass.stage2_flow', 'stage2:extra_passes'),
                         ('external_kernel.custom_call', 'stage2:kernel_bindings'),
                         ('kernel_override.rns', 'stage2:kernel_overrides'),
                         ('kernel_override.flow', 'stage2:flow_overrides')):
        if needed not in have:
            missing.append(slot)
    return missing
