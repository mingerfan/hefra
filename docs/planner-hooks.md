# Hooks for an outside planner

These hooks let an outside planner (Arthas, through `arthas/plan_server`) change
what Stage 2 emits without editing L0. Each one is listed, with its gates and
limits, in the machine-readable slot list `hefra.slots` (`python-core/slots.py`,
schema `hefra-slots/1`). `hefra.slots.check_hooks()` returns the slots whose hook
this build lacks.

## Stage 2 passes: `compile_stage2(extra_passes=...)`

MLIR pipelines, as registered names (`cse`) or full `builtin.module(...)` pipelines,
run on the flow module after `hefra-flow-fuse-pointwise` and before stream
lowering. A pass may rewrite the program but not its interface: the host
function's name and argument/result types are compared before and after. Stream
lowering rejects anything it cannot lower. A C++ pass from `arthas/<name>/`
must be registered in the compiling process (built with
`--extra-ext arthas/<name>`, then `hefra.arthas.<name>.register_passes()`).
With `report={}`, `report['extra_passes']` lists what ran.

## Replacing a static CUDA export: `compile_stage2(kernel_overrides=...)`

```python
from hefra.stage2.native import KernelOverride, compile_stage2_cuda
compile_stage2_cuda('model.s1', 'model.hefra', hw_query='targets/1x_a800_pcie.toml', allow_research=True,
                    kernel_overrides={'hefra_poly_add_u64': KernelOverride('add.cubin', 'my_add', 'add.meta.json')},
                    report=(report := {}))
report['kernel_overrides']  # {'hefra_poly_add_u64': <launches redirected>}
```

- The key is an export of `runtime/cuda/rns_dispatch_kernels.meta.json`; the
  value is an author CUBIN export whose schema-v1 sidecar declares **exactly**
  the same binding count, access, formats, alignment, constants, fixed block,
  dynamic shared memory and in-place pairs (only the entry name may differ).
  The image passes the usual CUBIN audit for the target SM.
- Every launch of that export in the plan, initializers included, uses the
  author image. An override that matches no launch is an error.
- The compiler checks the ABI, not the arithmetic. RNS arithmetic is exact, so
  the caller compares the plan with and without the override on the same input
  ciphertext, word for word. A plan with an override is a research plan
  (`Unknown` numerical status, research feature bit) and needs
  `allow_research=True` to compile and to run.
- CUDA only.

## Value names and batch placement

`stage2.value_table(module, manifest)` names every value of a verified `.s1`:
interface inputs by their recorded names, the k-th host operation's results
`v<k>` / `v<k>_<r>`, function results `out<i>`. The names depend on the artifact
alone. Stage 2 resolves `[placements.<name>]` keys against them and rejects an
unknown key (previously keys were ignored).

A batch shard of the interface inputs over a collective domain,

```toml
schema_version = 1
[placements.x]
domain = "gpu_mesh"
kind = "shard"
axis = "batch"
rank_map = [[0], [1], [2], [3]]
```

selects replicas instead of a ranked plan: Stage 2 emits the single-device plan
for the first replica, after checking that every replica has the same SM and
limits and host links. `report['replicas']` lists them. Running one session per
replica on its own inputs is a deployment choice, like `--cuda-uuids`; the
bundle does not record it. Per-value `device`, `limb` or `digit` placement in
a multi-GPU plan is still rejected by the CUDA domain planner (cyclic limb
sharding).

## External kernels on one GPU: async queues

`async_queues=True` / `pack_slabs=True` are now accepted with external kernels
on a single GPU: the G=1 ranked planner hands external sites to the same site
planner as the single-queue path. The default for imports stays single-queue.
This covers CUDA kernels. A v1 host view function (`SyncHostFunction` without
borrowed buffers) still needs the single queue: the scheduled path has no
boundary for it, so Stage 2 rejects the combination.

## Merge gate: `--role arthas --target <name>`

`scripts/check_merge_gate.py --role arthas --target <name>` allows changes only
under `arthas/<name>/` (never `arthas/plan_server/`) and builds the default
profile with `--extra-ext arthas/<name>` when the slot has C++ sources.
