# ResNet20: Poseidon GPU layers in one Hefra Session

This is a research benchmark, not a model server. It uses the pretrained CIFAR-10
weights, inputs, polynomial activation and independent CHW reference from Poseidon's
`bench/resnet20_s2c_first`. No weights, keys, Poseidon binaries or GPU code are
packaged in the Hefra model. The test client and evaluator share a trusted process.

`run.py` constructs an explicit graph (not one whole-network callback).
The original Q49 case is shown here. For `--superopt`, Q31 becomes Q25 and
Q30 becomes Q24; there are still 66 checked calls and nine residual edges:

```
27 encrypted Q31 patches -> stem Conv+BN Q30 -> polynomial ReLU Q8
repeat for b = 0..8:
    skip = x
    x = Conv+BN Q6 -> Boot Q30 -> polynomial ReLU Q8
    x = Conv+BN Q6 -> add(x, shortcut(skip)) Q6 -> Boot Q30 -> polynomial ReLU Q8
Q8 -> global average pool + linear classifier -> one Q3 CT, ten logits
```

The three groups use 16/32/64 channels and 32/16/8 pixel sides. At blocks 3 and 6
(zero based), the residual call includes Option A downsampling. Every one of the
66 calls has its own checked parameters and CT2 ports. Hefra schedules the two
edges at every residual and owns the arena. Poseidon handles each layer's GPU
work, including 18 real Boot evaluations (`GpuEvaluator::bootstrap` in eager
mode, its captured GPU operations on replay), rotations, fused
arithmetic, per-level keys and scratch. This is neither the upstream RuntimePlan
replay nor automatic fusion of native Hefra ops. It uses Poseidon's C++ API and
application helpers, **not** just the five generic `apis/poseidon/ops.py`
selectors. `session.h` reuses the optional adapter's CUDA coordinate conversion.
Converting an edge and draining a stream at each callback costs time; a call is
not a CUDA kernel.

## Superopt Q43/P22: operator-level CUDA Graph experiment

Use `gpu_api/` from `FHE_GPU_Agent` commit `be4bc9f5f5993dd10aa11fa9c48ec7e8455a0f6c`
for this experiment, **not** the Q49 `poseidon/framework` build. The Q43
fixture has SHA-256 `6604fff105e9d6eb9e80e576090138f5efa33267884cd74d3a887f7ee7eaaa91`.
Both use the same Hefra v3 registration interface. The alternate code is
compiled only with `SUPEROPT=1`. Use a fresh build directory for each variant.

```bash
# Compiler host. No Poseidon or GPU required here.
uv run --locked hefra benchmarks/poseidon_resnet20/run.py --superopt --export build/r20-superopt

# A800 host, one allocated device visible. Define absolute paths first.
export POSEIDON_SRC=/path/to/FHE_GPU_Agent/gpu_api CUDA_HOME=/path/to/cuda-12.2
export APP_ROOT=$POSEIDON_SRC
export DEPS=/path/to/fmt-spdlog-prefix JSON_INCLUDE=/path/containing-nlohmann-directory
export POSEIDON_BUILD=$PWD/build/pbuild/poseidon_build RUNTIME_BUILD=$PWD/build/rt80
export BUILD=$PWD/build/runner80 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export POSEIDON_S2C_POOL_MIB=45056 POSEIDON_S2C_CUPTI=0
export FIXTURE=$POSEIDON_SRC/Doc/analysis/resnet20_joint_chain_20260911/relu_precision_fixture_q43.txt
export LD_LIBRARY_PATH=$RUNTIME_BUILD:$POSEIDON_BUILD:$DEPS/lib:$CUDA_HOME/lib64:$CUDA_HOME/extras/CUPTI/lib64:${LD_LIBRARY_PATH:-}
cmake -S "$POSEIDON_SRC/src/poseidon/tests/bootstrapping" -B build/pbuild \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80-real -DCMAKE_PREFIX_PATH="$DEPS" \
  -DPOSEIDON_BUILD_RESNET20_S2C_FIRST=ON -DPOSEIDON_S2C_JSON_INCLUDE_DIR="$JSON_INCLUDE"
cmake --build build/pbuild --target poseidon_resnet20_s2c_first -j8
cmake -S runtime -B "$RUNTIME_BUILD" -DHEFRA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80-real -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$RUNTIME_BUILD" -j6
export CPPFLAGS="-I$JSON_INCLUDE -isystem $DEPS/include" LDFLAGS="-L$DEPS/lib"
make -C benchmarks/poseidon_resnet20 SUPEROPT=1 -j4 all
set -o pipefail
# 1. Unmodified upstream fast reference; whole-graph capture is upstream only.
POSEIDON_S2C_EXTRA_WARMUPS=6 POSEIDON_S2C_ITERATIONS=6 \
  build/pbuild/bin/poseidon_resnet20_s2c_first --unsafe-performance-only "$FIXTURE" 0 | tee baseline.log
# 2. On the same accelerator class, use the approved arguments from export.
"$BUILD/run" --research "$FIXTURE" build/r20-superopt/network.hefra "$PLAN" "$ORDINAL" "$SHA256" 6 | tee trial.log
python3 benchmarks/poseidon_resnet20/summarize.py baseline.log trial.log
```

The GPU build used CMake 3.31, GCC 12.2, system GMP, `nlohmann/json.hpp` and
installed copies of the upstream vendored fmt and spdlog (external fmt, PIC).
On an old glibc 2.17 node the standalone Runtime also needed a compiler
preinclude for the missing Linux memfd/seal declarations and CUDA compilation
flags `-DEM_CUDA=190 -DSHF_COMPRESSED=2048` for the old ELF headers. No source
change to Hefra Runtime, compiler or Superopt is needed. When determining
new exact scales, `run --research "$FIXTURE" --approval-stdin` waits after
printing `PORTS` for the trusted client to supply the five whitespace-separated
arguments `MODEL PLAN ORDINAL SHA256 REPEATS` on stdin. Never obtain the
approval digest from a model supplied by an untrusted party.

`graphs.h` prepares 31 private **operator** executables: one Boot and one ReLU
shared by identically typed sites, plus 1 stem, 18 convolutions, 9 residuals
and 1 head. They use Superopt's `CudaGraphReplay` and its private RMM pools.
The one-stream, serialized test engine owns keys, constants, graph inputs,
outputs and intermediate storage. At each replay `session.h` converts the
current borrowed operands into fixed private storage, launches **one** graph,
converts the result to the current arena destination and drains the stream,
including on failure. Some application operators consume their arguments, so
the graph itself copies its private input before these calls. No graph stores
a borrowed pointer. No capture crosses a callback, let alone a BasicBlock.
Never run multiple callers concurrently on this single graph bank.

The runner deliberately disables the application's automatic whole-graph
switch but keeps its Superopt arithmetic defaults. For each encrypted image,
two warmup pairs precede the timed pairs. Alternate eager/graph order inside
the same Session, with identical inputs and one synchronized direct eager
reference per pair. Check every result before accepting timing. The unmodified
upstream whole-graph job is a separate process with different keys and no
Hefra transfers. It is **not** the paired denominator for operator-graph gains.
These Q43/P22 parameters are research-only too.

### Measured Q43 smoke test (1 × A800 80GB PCIe LC, SM80)

CUDA 12.2, OMP=4, 45,056 MiB Poseidon pool, N=65536, S2C-first real-only
`library_degree22_k12_h32`. The Q25/Q24 scale is `0x1p+40`; the observed
Q8/Q6/Q3 scale is `0x1.000000000370dp+40`. All 167 input/output ports agreed
with the model, SHA-256 `e2a148fe99a9e4bdf3c0b5f67d0fc9fa6ad6ad3b39926dc4c86a7e845be7c6c8`.
The upstream reference and paired job ran on **different** single GPUs of the
same node, with separate keys. The reference used image 0 and six extra warmups.
The other three rows used the **same** single GPU, ciphertexts and keys with
six timed repeats per image (0 and 1). Times are synchronous online wall ms.

| Execution | Samples | Median | Mean | Min–max |
|---|---:|---:|---:|---:|
| Upstream whole CUDA Graph, GPU-resident | 6 | 725.152 | 725.101 | 723.621–726.975 |
| `Network::forward`, eager, GPU-resident | 12 | 761.822 | 761.905 | 760.732–763.381 |
| Hefra Session, 66 eager callbacks | 12 | 808.825 | 808.791 | 807.707–811.206 |
| Hefra Session, 66 callbacks with 66 graph launches | 12 | 772.789 | 773.687 | 770.779–781.633 |

All 12 paired Session times fell with graphs (median paired reduction
36.262 ms, 4.48%). Both Session rows include 337.5 MiB H2D + 1.5 MiB D2H,
NTT permutations and 66 synchronous boundaries; neither GPU-resident row does.
The difference from the upstream reference is **not** an isolated scheduler cost.
Graph-mode callback means per inference: Boot 451.717 ms, ReLU 155.386 ms,
Conv 117.007 ms, residual 4.205 ms, head 3.542 ms and stem 1.271 ms.

All 32 Session invocations including warmups matched the direct reference
bit-for-bit (393,216 u32 words each). On image 0, label / reference / encrypted
top-1 were 3 / 3 / 3; on image 1, 8 / 8 / 8. Maximum real logit errors were
0.008637 and 0.016328, maximum imaginary magnitudes 0.000220 and 0.000181.
This exercises changing the input after capture, not full-dataset accuracy.

Outside online timing: 565.261 s through context/planning/key preparation
(including 521.726 s for Boot profile and keys), 73.159 s first forward and
plaintext capture, 1.204 s graph preparation including private input seeding,
3.53 ms Session open. Input preparation took 0.089 s for the already encrypted
first image and 18.237 s including the second stem capture. The job also
waited for interactive model approval. Hefra arena: 349.5 MiB. The 31 private
pools reported 3,938 MiB in aggregate, **not** total device memory usage.
`max_key_modulus_bits=2060.232` exceeds the security budget; numerical status
is `Unknown`. This is not a deployment or security certification.

## Reproduce the original Q49 experiment

Use this branch's standalone CUDA runtime and Poseidon `framework` (tested with
`b3754929`, u32 GPU build including CKKS runtime, C++20, CUDA 12.2, CUPTI headers
and libraries, V100 32 GiB). The code includes the upstream probe in library mode
because its layer and key-preparation helpers are not installed public headers.
`APP_ROOT` must contain both `bench/` and `Doc/analysis/` including the fixture.
Build from the repository root. Use absolute paths; supply `CPPFLAGS` and
`LDFLAGS` if dependencies such as spdlog and fmt are not in system paths.

```bash
# Offline host: no GPU, Poseidon or weights needed. This alone is NOT inference.
uv run --locked hefra benchmarks/poseidon_resnet20/run.py --export build/r20
# Transfer network.hefra and, independently, the approved plan/ordinal/SHA-256.

# GPU host: one idle V100. Select by UUID. Never reset a shared device.
export CUDA_VISIBLE_DEVICES=GPU-... OMP_NUM_THREADS=6 CUDA_HOME=/usr/local/cuda-12.2
export POSEIDON_SRC=/path/to/poseidon POSEIDON_BUILD=/path/to/poseidon/build
export APP_ROOT=$POSEIDON_SRC BUILD=$PWD/build/poseidon-resnet20 RUNTIME_BUILD=$PWD/build/rt
export LD_LIBRARY_PATH=$RUNTIME_BUILD:$POSEIDON_BUILD:$CUDA_HOME/lib64:$CUDA_HOME/extras/CUPTI/lib64:${LD_LIBRARY_PATH:-}
export POSEIDON_S2C_POOL_MIB=28800 POSEIDON_S2C_CUPTI=0
export FIXTURE=$APP_ROOT/Doc/analysis/resnet20_joint_chain_20260911/relu_precision_fixture.txt
cmake -S runtime -B "$RUNTIME_BUILD" -DHEFRA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70-real -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$RUNTIME_BUILD" -j4
make -C benchmarks/poseidon_resnet20 -j4 all direct
# Independent upstream clean-wall baseline (image 0, one timed replay).
"$BUILD/direct" --unsafe-performance-only "$FIXTURE" 0
# Replace the three variables with the approved test arguments printed at export.
"$BUILD/run" --research "$FIXTURE" build/r20/network.hefra "$PLAN" "$ORDINAL" "$SHA256" 3
```

`make ... capture` also builds a direct-only diagnostic that prints the actual
port scales in hex. The Q49 chain omits prime 8 of the Q50 fixture. Boot resets
the scale to exactly 2^40; ReLU returns `0x1.ffffffffe7d5ap+39`, not exactly
2^40. The v3 bridge checks every scale and ordered modulus against that capture.
The small public `P` catalogue is unused by native key switches. Actual private
parameters include Q49/P25, degree 65536, 32768 slots and the low-degree S2C-first
profile (`library_degree22_k12_h32`). This performance configuration exceeds the
security budget. `--research` is required; numerical certification is `Unknown`.

## What is timed and checked

- `SETUP` separates loading and CPU reference, context creation, key generation
  with upload, graph planning, Boot profile construction, capture and Session open.
  `context_keys_plans_ms` is cumulative, **not** another phase. Capture performs
  a real first forward, encrypts image 0 and builds the resident plaintext caches.
  The other image is independently encrypted via an extra untimed stem capture.
- Q49 has one warmup per image, Superopt two per image and mode, followed by
  the requested number of `SAMPLE` pairs. `direct_ms` is synchronized
  GPU-resident replay of `Network::forward` (reported twice per Superopt pair).
  `hefra_ms` is the whole synchronous `hefra_session_invoke`, including uploads
  (27 × 15.5 MiB or 27 × 12.5 MiB for Superopt), all 66 layer callbacks and
  download (1.5 MiB). Neither timer
  includes key generation, input encryption, client conversions, decryption or
  correctness checks. Per-kind totals are callback wall times, not kernel times.
- For the same encrypted input, require byte equality for **every** residue of
  the direct and Session outputs in canonical Hefra coordinates. Then decrypt
  the identical result once. Check all ten logits against the independent CHW
  polynomial network: finite, maximum real error ≤ 0.1, maximum absolute
  imaginary component ≤ 0.1, same top-1. Report the true label separately. No
  intermediate decrypt/re-encrypt. Two images are a smoke test, not an accuracy
  study. Only accept a successful process with `TOTAL` after all pairs.

## Measured smoke test (1 × V100-SXM2-32GB, SM70)

OMP=6, CUDA 12.2, Poseidon pool reservation 28,800 MiB, Hefra arena 433.5 MiB.
Independent upstream `direct` image 0: 3187.909 ms, top-1 3, max error 0.009770.
The separate paired run below uses one set of keys, one Session, two separately
encrypted images, one warmup per image and three measured repeats per image.
Hefra model SHA-256 `6d4a36cb12572d3b3162e9c2673d00497a370e8e01fe6618f0a5583aaf71b6aa`.

| CIFAR-10 index | Direct ms | Session ms | Label / CHW / encrypted | Max logit error |
|---|---|---|---|---:|
| 0 | 3184.703, 3183.918, 3188.286 | 3249.240, 3380.554, 3248.657 | 3 / 3 / 3 | 0.0100511 |
| 1 | 3317.989, 3493.957, 3696.438 | 3561.641, 3697.463, 4020.223 | 8 / 8 / 8 | 0.0188316 |

All eight pairs, including warmups, matched bit for bit. The Session reported
3,510,632,448 H2D and 12,582,912 D2H bytes total. Mean over six timed pairs: direct
3344.2 ms, Session 3526.3 ms (median 3471.1 ms). Of the Session time, Boot
callbacks averaged 2155.5 ms, polynomial ReLU 741.1 ms and block convolutions
468.4 ms. The second set of timings drifted upward on **both** paths. The
observed difference includes host I/O, conversions and synchronization and is
not an isolated estimate of scheduling overhead or an acceleration claim.

Cold preparation in this run: weights/image/CHW reference 0.362 s, CPU context
0.217 s, pool and initial keys 3.308 s, application planning 2.066 s,
application keys 8.875 s, Boot profile and keys 64.512 s (79.340 s cumulative).
Capture/first forward took another 63.430 s; Session open 3.31 ms. Preparing
image 1 including a fresh stem capture took 10.385 s outside the replay timer.
The complete comparison process took 210.0 s, not 3.5 s.
