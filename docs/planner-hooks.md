# Hooks for an outside planner

These hooks let an outside planner (Arthas, through `arthas/plan_server`) change
what Stage 2 emits without editing L0. Each one is listed, with its gates and
limits, in the machine-readable slot list `hefra.slots` (`python-core/slots.py`,
schema `hefra-slots/1`). `hefra.slots.check_hooks()` returns the slots whose hook
this build lacks.

<a id="schedule-policy"></a>

## Bounded CUDA inference scheduling

The `schedule_policy` argument of `compile_stage2` and `compile_stage2_cuda` controls
the asynchronous CUDA scheduler directly. This argument does not require a code slot.
Omit it to use the original planner. A policy must contain integer `version=1`,
`scope="inference"` and at least one control. Unknown controls, non-integer bounds,
CPU execution, synchronous scheduling and batch replicas are rejected.

```python
report = {}
compile_stage2_cuda(s1, bundle, hw_query=target, async_queues=True, report=report,
                    ir_dump_dir=directory, parameter_residency="auto",
                    parameter_budget_bytes=8 << 30,
                    schedule_policy={"version": 1, "scope": "inference",
                                     "prefetch_distance": 0, "batch_limit": 256})
```

| Control | Values | Effect |
|---|---|---|
| `prefetch_distance` | 0–64 | Limit how many unbatched tasks a load may precede its first reader. Zero submits just before that reader. The default uses the earliest safe position after the previous version's last reader, with separate first-use staging. |
| `collective_lookahead` | 0–64 | Bound the search for independent work following a collective. Default 32. Zero keeps both sides in program order. |
| `collective_index` | 0–16383 | Apply the requested lookahead to one collective by HCG ordinal. The ordinal must exist and denote a collective. |
| `pair_gathers` | boolean | Pair eligible two-rank gathers without changing cyclic limb ownership. Defaults on for P2P and off for host staging. |
| `batch_limit` | 1–262144 | Bound inference sites in one submission **of one rank**. It does not bound the final VM range: equal-wait submissions of several ranks still share one `hal.dispatch_range_async`, whose `count` is their sum, and the Runtime submits that range separately per rank and queue. All descriptor, byte and dependency limits still apply. |

HEFRA rebuilds transfer and parameter dependencies, validates slot versions,
collective order, rank intervals, alias hazards, queue capacity, memory and VM limits.
The wire format and Runtime ABI are unchanged. Clients cannot supply arbitrary edges
or change limb ownership via this interface.

`report["cuda_plan"]` records projected per-rank load bytes, launch counts, actual residency,
queues, post-packing slots and reserved device memory. `logical_parameter_scopes` records
the parameter representation before packing. `report["schedule"]` includes changed tasks,
inactive controls, wait counts, a sample and a SHA-256 digest of the complete task list.
`max_batch_sites` is the largest per-rank batch in that list. `dispatch_ranges` describes the
final VM commands: `vm_ranges`, `vm_range_max_sites`, `cross_rank_ranges` and
`rank_submission_max_sites`, the value that `batch_limit` bounds and the compiler checks.
With `ir_dump_dir`, the compiler emits `logical.flow.mlir`, `logical.stream.mlir`,
`scheduled.stream.mlir`, `scheduled.hal.mlir` and `tasks.jsonl`. Each JSON line names a
submission, its rank and direct waits. Wait ID -1 denotes the input frontier.
Dispatch ranges reference the HDS table. Communication tasks reference HCG ordinals.
These counts describe the emitted plan. Latency and overlap require separate measurements.

## Stage 2 passes: `compile_stage2(extra_passes=...)`

MLIR pipelines, as registered names (`cse`) or full `builtin.module(...)` pipelines,
run on the flow module after `hefra-flow-fuse-pointwise` and before stream
lowering. A pass may rewrite the program but not its interface: the host
function's name and argument/result types are compared before and after. Stream
lowering rejects anything it cannot lower. Neither check covers the arithmetic,
so only plain `cse` and `canonicalize` (also inside `builtin.module(...)`, without
options) keep Stage 1's numerical status. Any other pipeline is an author rewrite:
it needs `allow_research=True` to compile, yields a research plan (`Unknown`
numerical status, research feature bit) and needs the runtime's own opt-in to run.
It is rejected together with external kernels or the isolated `c2s0_only` timing ABI.
The full host may contain expanded C2S arithmetic. EVK provisioning has already
run; use [the RNS hook](stage2-rns-passes.md) to change requirements before it.
Compare the resulting program with an independent reference.
A C++ pass from `arthas/<name>/`
must be registered in the compiling process (built with
`--extra-ext arthas/<name>`, then `hefra.arthas.<name>.register_passes()`).
With `report={}`, `report['extra_passes']` lists what ran and `report['research_passes']`
the author pipelines among them.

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
  author image. An override that matches no launch is an error. On single-device
  CUDA this also works with [pre-fusion RNS passes](stage2-rns-passes.md): the
  final static launch list determines the matches, regardless of which pass
  produced them. Generated NVPTX regions are not static exports.
- The compiler checks the ABI, not the arithmetic. RNS arithmetic is exact, so
  the caller compares the plan with and without the override on the same input
  ciphertext, word for word. A plan with an override is a research plan
  (`Unknown` numerical status, research feature bit) and needs
  `allow_research=True` to compile and to run.
- CUDA only.

## Binding a pointwise Flow region: `compile_stage2(flow_overrides=...)`

```python
from hefra.stage2 import KernelOverride, compile_stage2_cuda

compile_stage2_cuda(
    s1, out / 'model.hefra', expected_stage1_sha256=approved_root,
    hw_query='targets/1x_a800_pcie.toml', param_store_dir=out / 'params',
    flow_overrides={'my_sum': KernelOverride('sum.cubin', 'my_sum_u64', 'sum.meta.json')},
    allow_research=True, report=(report := {}),
)
```

The key is the exact `flow.executable` symbol **without `@`**, after `extra_passes`.
Use a registered Flow pass to recognize the body and assign a stable symbol;
generated names like `pointwise_0` can change. All dispatches sharing a symbol
share its implementation. To change one site, split the symbol and retarget
that dispatch in the pass. An absent or unused target is an error. `None` and
`{}` request no replacement. See the [DOT2 example](../benchmarks/rns_fusion_demo/README.md#四输入-dot2-区域).

- This is a single-CUDA-device research hook (no batch replicas). The region
  must have K ≥ 1 inputs and one result, all the **same** RNS polynomial type
  (including domain and ordered basis). Ordinary boxing casts and pointwise
  add, sub, neg, mul and madd are supported. No reindexing, limb changes,
  MAC4/8 or NTT-CRT specializations. The original body remains in Flow.
- Use a schema-v1 CUDA sidecar and a CUBIN for the target SM. In order: K RO
  polynomial pointers in entry argument order, one RO `raw_bytes` modulus
  table pointer, one RW polynomial pointer, then one **u64** constant `N`.
  Polynomial data is `canonical_u32_le` or `canonical_u64_le` according to
  `residue_format`, limb-major `[limb][j]`. All pointers have word alignment.
  Table row `limb` is four residue words `(q, neg_inv, r2, inv_n)` as in
  [the static SDK](../runtime/cuda/rns_dispatch_kernels.cu). Hefra initializes
  the table and supplies its ordered slice. No in-place pairs, no dynamic
  shared memory. Block `(256,1,1)`, grid `(ceil(N/256),limbs,1)`; guard `j < N`.
  No stream argument, host callback, private allocation or new runtime ABI.
- A binding selects one physical launch per dispatch **before** scheduling.
  It works without NVPTX. Unbound regions keep their usual NVPTX or static
  lowering. Generated NVPTX uses a different ABI (data pointers only).
  `kernel_overrides` can still redirect remaining static exports, including
  initializers, but cannot redirect operations hidden inside the region.
  `report['flow_overrides']` counts launches per symbol, even for a shared CUBIN.
- As with static overrides, compile and execution require independent research
  opt-in. The plan is `Unknown` with the research bit. Review the image, bundle
  and parameters independently before execution. Compare **all** output words
  with the unreplaced region: a valid ABI does not establish semantic equivalence.

## Value names and batch placement

`stage2.value_table(module, manifest)` names every value of a verified `.s1`:
interface inputs by their recorded names, the k-th host operation's results
`v<k>` / `v<k>_<r>`, function results `out<i>`. An input whose recorded name repeats,
is not a bare TOML key or looks like a generated name gets `arg<i>`, or `arg<i>_<n>`
if another input is really called that. The names depend on the artifact
alone. Stage 2 builds the table only for a query with placements, resolves the
`[placements.<name>]` keys against it and rejects an unknown key (previously keys
were ignored).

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
under `arthas/<name>/` (excluding `arthas/plan_server/` and `arthas/planner/`) and builds the default
profile with `--extra-ext arthas/<name>` when the slot has C++ sources.
