# ResNet20: Poseidon GPU layers in one Hefra Session

This is a research benchmark, not a model server. It uses the pretrained CIFAR-10
weights, inputs, polynomial activation and independent CHW reference from Poseidon's
`bench/resnet20_s2c_first`. No weights, keys, Poseidon binaries or GPU code are
packaged in the Hefra model. The test client and evaluator share a trusted process.

`run.py` constructs an explicit graph (not one whole-network callback):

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
work, including 18 real `GpuEvaluator::bootstrap` calls, rotations, fused
arithmetic, per-level keys and scratch. This is neither the upstream RuntimePlan
replay nor automatic fusion of native Hefra ops. It uses Poseidon's C++ API and
application helpers, **not** just the five generic `apis/poseidon/ops.py`
selectors. `session.h` reuses the optional adapter's CUDA coordinate conversion.
Converting an edge and draining a stream at each callback costs time; a call is
not a CUDA kernel.

## Reproduce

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
- Each image has one `WARMUP`, then the requested number of `SAMPLE` pairs.
  `direct_ms` is synchronized GPU-resident replay of `Network::forward`.
  `hefra_ms` is the whole synchronous `hefra_session_invoke`, including uploads
  (27 × 15.5 MiB), all 66 layer callbacks and download (1.5 MiB). Neither timer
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
