# Link an author-built CPU or CUDA kernel into a model

A research `fhe.custom_call` names a logical operation, not a Python callback
or a file. Compile Stage 1 with a `CustomCall(contract, 'B')` registration and
`allow_research=True`. To compile the resulting `.s1` for a device, supply a
trusted Python selector for **that semantic ID and contract digest**. No CMake
extension declaration, global provider manifest or kernel build hook is involved.
The author builds the final images separately.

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

## Dispatch contract in this version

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

### Borrowed buffers (new implementations)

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
