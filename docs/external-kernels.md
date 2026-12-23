# Link an author-built CPU or CUDA kernel into a model

A research `fhe.custom_call` names a logical operation, not a Python callback
or a file. Compile Stage 1 with a `CustomCall(contract, 'B')` registration and
`allow_research=True`. To compile the resulting `.s1` for a device, supply a
trusted Python selector for **that semantic ID and contract digest**. No CMake
extension declaration, global provider manifest or kernel build hook is involved.
The author builds the final images separately. For multiple logical ports,
start with the [self-contained butterfly benchmark](../benchmarks/buffer_butterfly/README.md)
and the [v3 author contract](black-box-author.md). The single-device dispatch
example below uses the original unary interface.

```python
from pathlib import Path
from hefra.stage2 import CpuKernel, CudaKernel, compile_stage2_cpu, compile_stage2_cuda

images = Path(__file__).resolve().parent / 'dist'

def select(call, target):
    # The caller is responsible for implementing the logical contract on these
    # exact ports. In particular use the ordered per-limb primes, not one modulus
    # for every row. call.params holds the static FHE parameters.
    if target.width != 8:
        return None
    if target.backend == 'cpu':
        return CpuKernel(image=images/'double.so', entry='run', ordinal=0,
                         residue_format='canonical_u64_le')
    if target.backend == 'cuda' and target.sm == 80:
        port, = call.inputs
        count = port['ncomp'] * len(port['basis']) * call.ring_degree
        return CudaKernel(image=images/'double.sm80.cubin', entry='run',
                          sidecar=images/'double.meta.json',
                          grid=((count + 255)//256, 1, 1), constants=(count,))
    return None

bindings = {(contract.semantic_id, contract.sha256): select}
compile_stage2_cpu('model.s1', 'model.cpu.hefra', kernel_bindings=bindings, allow_research=True)
compile_stage2_cuda('model.s1', 'model.cuda.hefra', hw_query='targets/1x_a800_pcie.toml',
                    kernel_bindings=bindings, allow_research=True)
```

## Static multi-port functions

```python
from hefra.dsl import fhe, fhe_func
from hefra.stage1 import CustomCall, CustomContract, CustomRegistry, InputRule, OutputRule, compile_stage1
from hefra.stage2 import SyncHostFunction, compile_stage2_cpu

pair = CustomContract('bench.butterfly@1', inputs=('ct2', 'ct2'),
                      input_rules=(None, InputRule(same_as=0)),
                      outputs=(OutputRule(), OutputRule()))

@fhe_func(logN=3)
def transform(x: fhe.Ciphertext, y: fhe.Ciphertext):
    a, b = fhe.custom_call(pair.semantic_id, x, y, params={'site': 0},
                           result_types=(fhe.Ciphertext, fhe.Ciphertext))
    return a, b, a - b

def select_pair(call, target):
    if not supports(call, target):  # author check of all ports, params and target
        raise ValueError('unsupported butterfly')
    return SyncHostFunction.ports(symbol='bench_buffer_butterfly_run', image=image, entry='run')

# Supply your own catalogue, compiled image and supports predicate.
compile_stage1(transform, 'pair.s1', context=context, allow_research=True,
               custom_calls=CustomRegistry([CustomCall(pair, 'B')]))
compile_stage2_cpu('pair.s1', 'pair.hefra', allow_research=True,
                   kernel_bindings={(pair.semantic_id, pair.sha256): select_pair})
```

A `ct3` input fed directly by `x * y` or `fhe.square(x)` gets the raw
three-component product. On that edge the planner does not insert a native
relinearization or rescale. Ordinary uses of the same product retain their
usual automatic management; an exclusively CT3 consumer needs no native
relinearization key. A fused implementation must check the exact remaining
prime order and scale: dividing once by a rounded product is not in general
bit-equivalent to dividing twice.

`InputRule.same_as` compares level and exact scale, not CT component count.
`InputRule.exact(level, scale)` can also constrain a deferred `fhe.encode`.
`OutputRule.exact(level, scale, ncomp=2)` selects an ordered catalogue row;
it does not perform a rescale, prove a level increase or authorize a native
bootstrap. `ncomp=1` denotes an encoded PT, spelled `fhe.Plaintext` in
`result_types`; use an explicit CT reference input when deriving a CT.
`contract.specialize(steps=[1, -2])` returns a new contract binding **exactly**
that parameter dictionary (including array order) to the chosen static
signature. Build the output rules and `result_types` before tracing, not
inside the selector. Uncertified calls remain `Unknown`.

`ports` derives shapes from SSA, not the first input. Each side has 1–256
ports in declaration order. Registered implementations omit `image` and
`entry`. A v3 callback receives one canonical JSON parameter object per site
(default `call.params`, or an explicit `ports(..., params=...)` replacement)
and two immutable lists in port-major, rank-minor order. Repeated reads are
legal; outputs never alias anything live at entry or each other. Empty shards
are per port. Slot-backed PTs get an ordinary scheduled `pt_unpack` copy to
the transient arena, not a raw pointer into a reusable parameter slot. There
is one completion event even for unused results. This does not relax the VM's
public uniform input lengths, CT output, register or 64 MiB result limits.

## Planned FHE selection

```python
from hefra.stage2 import ckks, NATIVE, SyncHostFunction, compile_stage2_cuda

def choose(call, target):
    if call.params['step'] != 1:
        return NATIVE
    # The service registers a v3 callback before opening the model.
    return SyncHostFunction.ports(symbol='bench_rotation_step')

compile_stage1(model, 'model.s1', context=context, preserve_fhe=True)
compile_stage2_cuda('model.s1', 'model.hefra', hw_query=target_file,
                    kernel_bindings={ckks.rotate.key: choose}, allow_research=True,
                    evk_content_ids=provision, param_store_dir=store)
```

The default v1 `program.rns.mlirbc` remains readable and cannot recover
FHE operations. Opt-in v2 `program.mlirbc` rechecks the frozen FHE graph,
raw digests and Gate 1A in a fresh context. `verify_stage1_artifact` reads
both. In v2, Route A and nonlinear recipes are not supported; the optional
`prelower_neg=True` mixed handoff proves and inlines one private componentwise
negation body, **not** arbitrary RNS functions. The v2 handoff rejects native
bootstrap, `keyswitch_passes` and compact EVKs. Use v1 RNS for those features.
A v2 logical EVK inventory is not a preselected native plan: after selection
the compiler freezes the remaining fixed switches (including explicit contract
keys) and checks their actual RNS sources and projections before simplification.

A matching selector runs once, in planned SSA order, after target selection
and before RNS decomposition. The selector gets detached RNS port projections.
Unbound builtins and explicit `NATIVE` retain normal decomposition; missing
custom implementations, `None`, exceptions and bad layouts are errors.
`ckks` exposes `add`, `sub`, `neg`, `mul`, `square`, `add_plain`, `sub_plain`,
`mul_plain`, `mod_drop`, `rescale_next`, `relin`, `rotate`, `conjugate`.
The compiler freezes selected signatures into temporary Route B boundaries,
checks Gate 1B and lowers v3 imports to `flow.buffer_call`. No physical binding
is written to `.s1`. Group operations are explicit custom calls, not automatic
fusion. Selection does not certify a third-party implementation.

`evk_content_ids` still accepts a mapping. Alternatively `provision(request)`
receives a detached, JSON-serializable request once per compilation, including
on Stage 1 cache hits, and returns the same mapping. `request['evks']` is the
live native list after simplification. To generate immutable source files use
`request.get('evk_sources', request['evks'])`: with compact keys the additional
list includes **all** frozen references for each still-live key, including dead
uses that determined the file layout. Do not size a file from a device view.
`request['external_calls']` gives ordered
logical sites, selected entry/image digest (null for registration), host symbol,
ABI and v3 `params_hex`. Use this to provision separately, without reselecting.
Author-managed assets must be pinned by their own trusted digest and actual
key identity, not by a keyset name or common seed. The native `required_evks`
operand mechanism is **not** a v3 buffer port. Do not ship a secret key to a
service. Kernel-image caches do not cache selector side effects or bundle plans.

For optional CUDA library adapters, see the [Poseidon example](../apis/poseidon/README.md).
Its source-only `apis/poseidon` layer is selected explicitly with `--extra-ext`;
it is not a backend mode, a prerequisite for benchmark-local bindings or a
runtime dependency of the wheel.

## Single-device `CpuKernel` / `CudaKernel` dispatch contract

- One ciphertext input and one result of **identical** RNS type, in two
  distinct buffers: input RO, output RW, no aliases. Each is contiguous
  `[component][ordered limb][coefficient]`, in the selected canonical u32/u64
  format. No implicit conversion, EVKs, provider workspace or local CPU scratch.
- CPU: native baseline Linux x86-64/aarch64 DSO, fixed block `(1,1,1)`, no
  scalar slots. Optional `grid=(gx,gy,gz)` is a count of workgroups; each
  workgroup is responsible for its own partition. Export the standard
  `hefra_cpu_executable_query_v1` and an entry in its `HefraCpuExportTable`.
  `ordinal` is the zero-based index **in this DSO**, not in the Plan. The
  build machine needs GNU `readelf` to audit the ELF without loading it. DSO
  dependencies are limited to the baseline C/C++ runtime, libc, libm, libdl,
  libpthread and librt; private DSOs and RPATH/RUNPATH are not supported.
  The real table is checked when the
  trusted bundle is opened (including the entry name at the declared ordinal).
  See [the ABI](../include/hefra/DispatchABI.h) and [CPU test image](../tests/fixtures/external_cpu_affine.c).
- CUDA: one execution device per call, exact supported SM, precompiled CUBIN, fixed block
  and binding contract in a [schema-v1 sidecar](../extensions/hefra_cuda_pointwise/PolyScaleAdd.meta.json).
  Supply the grid, up to four u64 constants and any dynamic shared-memory size
  for each call. The link step audits the CUBIN and sidecar against the target;
  it does not invoke nvcc on the provider. Other built-in kernels in the same
  Plan still use their usual offline compilation path. Device-only single-GPU
  external Plans use the single-queue path unless `async_queues=True` or
  `pack_slabs=True` is passed.

## Multi-GPU Plans: check placement, do not change it

The selector receives the whole Plan target. `CudaKernel(..., device='gpu1')`
requires that logical device; omit `device` to require `target.devices[0]`.
This is a precondition, **not a request to transfer data**. The ranked planner
checks that the ordered input basis is already local and that the declared
output can be written on that device alone. It emits one launch per call, not
one per rank. A mismatch is a compile error naming the site, port, device and
actual layout; it does not insert a gather or fall back to a host function.

For example, with cyclic limb sharding and domain order `['gpu1', 'gpu0']`, a
one-limb ciphertext resides entirely on `gpu1` (logical rank 0). Either the
default or `device='gpu1'` works; `device='gpu0'` does not. A ciphertext
striped across both GPUs does not satisfy either device. Placement is checked
**at the call**, not at model input: `x + x` may compute on both GPUs and an
explicit `fhe.mod_drop(..., 0)` can leave just one limb before a local call
(if that is what the algorithm requires). A level drop changes the value's
basis; it is not a substitute for collecting limbs. Empty-rank I/O padding
is not a copy of the logical value. This does not add arbitrary value
placements or new port types. For an external-only multi-rank bundle with no
modulus initializer, pass the compiled `poly_degree` to `run_multigpu_bundle`
when passing flat ciphertext vectors.

## Explicit synchronous host implementation

The same `kernel_bindings` map can select a synchronous `HefraHostFn` **inside**
`fhe_func`. This is neither a CPU workgroup entry nor the top-level `host.ext_call`
(f64 host pipeline). For example, to replace just the black box in a CUDA Plan:

```python
from hefra.stage2 import SyncHostFunction, compile_stage2_cuda

def on_host(call, target):
    port, = call.inputs
    basis = tuple(port['basis'])
    # This example DSO was built for this exact basis and canonical u64, not
    # for every logically compatible semantic ID. Check implementation limits.
    if basis != author_basis or target.width != 8:
        return None
    return SyncHostFunction(symbol='ext_double_rns', image=images/'double_host.so',
                            entry='run', residue_format='canonical_u64_le', basis=basis,
                            shape=(port['ncomp'], len(basis), call.ring_degree))

key = contract.semantic_id, contract.sha256
# Same .s1, backend and FHE function; only this call-site choice differs.
compile_stage2_cuda('model.s1', 'model.host.hefra', hw_query='targets/1x_a800_pcie.toml',
                    kernel_bindings={key: on_host}, allow_research=True)
```

### Unary borrowed buffers (ABI v2)

Read the [black-box author contract](black-box-author.md) and the
[standalone C example](../tests/fixtures/sync_host_buffers.c). The Python
selector above is unchanged. The ELF must expose exactly one host query;
`hefra_host_executable_query_v2` selects borrowed buffers without executing
any author code at compile time. No `abi` or placement flag is required.

- One callback per site, with **two immutable lists of borrowed buffers**:
  read-only source and preallocated destination, in Plan rank order. CPU and
  single-GPU lists have one element. The author uses `get_shard` for native
  addresses, contexts, limb indices, byte strides and empty ranks. The input
  and output can have different physical strides even at the same site.
- Hefra waits for the scheduled dependencies and resumes only on synchronous
  success. The author owns **all transfers inside the operation**, including
  any desired gathering, and must finish all work before returning, even on
  error. No extra framework transfer is inserted at this boundary. CUDA uses
  the physical queue schedule; do not force `async_queues=False`. This does
  not remove the model's public output contract: when needed, Hefra gathers
  valid rows **after** computation to deliver one complete view per result.
- The new alternative to embedding code is `SyncHostFunction.registered(...)`
  with the same `symbol`, `residue_format`, `basis` and `shape`, paired with
  `hefra_register_buffer_fn` in the serving runtime. Registration is not
  authorization. A Plan may not mix legacy view and borrowed buffer sites.

### Legacy host views

- The ELF exposes `hefra_host_executable_query_v1` from [ExtFunc.h](../include/hefra/ExtFunc.h).
  Its `entry_name` resolves **within that image**; `symbol` names the import in
  the deployment allowlist. Use a distinct symbol for a different implementation
  or port contract in the same Plan. Omit both `image` and `entry` to bind an
  already registered callback in the serving runtime instead. A registered-only
  bundle does not contain that callback. See the [test DSO](../tests/fixtures/sync_host_unary.c).
- Both ports are a dense, single-device `[component][ordered basis][coefficient]`
  tensor of canonical unsigned 32- or 64-bit residues (one ciphertext, same
  type on return). The callback gets a borrowed read-only view and returns a fresh
  writable view allocated by the call context. No plaintext, device pointer,
  fence, or stream crosses the ABI. This version rejects ranked/sharded host
  bindings and asynchronous/multi-queue CUDA host calls; it never gathers shards.
- Device work before the boundary finishes before host code reads its input.
  Adjacent host consumers reuse the validated view. Device consumers get an upload;
  a single final host result is flattened on the host. With multiple results,
  host-produced returns are published to their assigned arena spans for the
  common ordered `hal.download_results` import.
  `hal.rns_download.<n>`, `hal.rns_upload.<n>` and `hal.rns_flatten.<n>` are
  typed transfer imports (`n` is the first-use rank-3 shape index, starting at 0).
  Independently authorize the imports actually needed as well as the user symbol.
  A device selector that returns an incompatible kernel still fails compilation.

## What is retained

The Plan contains the actual selected kernel bytes, image-local entry references,
launch geometry and resource bindings. It contains no author path or selector.
Same bytes via two paths occupy one image section; different images can both
export `run`. Two sites using one implementation still produce two calls.
A fresh compile of a black-box `.s1` without a matching selector fails, even if
some other model with the same logical ID has previously been compiled.

A binary digest identifies bytes; it does **not** establish semantic correctness
or trust. Research Plans retain the `Unknown` numerical status. At deployment,
use the usual independently approved bundle digest and import allowlist **and**
explicitly pass `allow_research=True` to the Python runner, or use `hefra run
--allow-research`. Embedded images need no original `.so`, `.cubin`, sidecar,
selector or compiler at execution. Pre-registered code must be provided by the
serving process. Native images run as trusted code.
