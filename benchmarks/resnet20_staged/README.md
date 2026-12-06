# B3 — ResNet-20 with host refresh

B3 is an **interactive system stress test**, not non-interactive FHE inference.
It follows [P02](../../docs/roadmap/v0/patches/P02-b3-staged-refresh.md): callable
leveled segments contain no refresh; only `run.py` refreshes between segments.

```sh
python benchmarks/resnet20_staged/run.py --backend plain
python benchmarks/resnet20_staged/run.py --backend plain --degree 7 --slots 32768 --samples 3
```

The default is one deterministic synthetic CIFAR-10-shaped image, `N=32768`,
`S=16384`, degree budget 3. There are 19 trainable spatial convolutions and one
FC layer in the standard depth count. The two stride-2 shortcuts are **fixed**
rectangular 1×1 projections, not additional trainable layers. Stem and stage
widths are `16×32×32`, `32×16×16`, `64×8×8`; global average pooling and a
`64→10` FC produce logits. All tensors fit into one ciphertext at the default
slot count. Batch normalization is folded before plan construction:
`W' = (gamma/sqrt(var+eps))*W`, `b' = beta+(gamma/sqrt(var+eps))*(b-mean)`.

For `||x||∞ ≤ 1`, the stem post-activation bound is `0.355 + 1/16` and each
block maps bound `A` to `(skip_gain + 0.045)*A + 0.077625` or less. This follows
from fused convolution row L1 gains 0.30/0.15, biases bounded by 0.005, skip gains
1/0.5, and activation error at most `1/16` on `[-1,1]`. The resulting bounds
stay below 0.73, including the pre-activations, so the recipe domain holds
throughout. Global average pooling does not increase the bound and FC has gain
0.8 and bias ≤ 0.0001.

## Packed linear maps and activation depth

Slots are in CHW order, with an inactive tail. For a diagonal with source
`i+t+g+b` at destination `i`, multiply `rotate(x,b)` by weights placed at
`i+t+g`, sum per giant group, then rotate by `g`, sum per tap, and rotate by
`t`. All indices are cyclic; spatial masks remove wrapped neighbors and keep
inactive slots out of the result. Babies are shared across taps; convolution
key count is `O(sqrt(Cin+Cout))` plus spatial tap keys. Stride-2 convolution
uses the sparse input lattice, in output-channel tiles if needed, followed by
separable masked column and row/channel compaction (at most three levels in
all). Global average pooling uses a shared BSGS box sum and masked gather;
FC uses channel BSGS. Each uses one level.

`poly_act.py` contains minimax ReLU (degree budget 3), truncated Chebyshev
ReLU (budget 7), and Chebyshev SiLU (budgets 3/7), with uniform error bounds on
`[-1,1]`. By symmetry the actual degrees are 2/6. The odd/even
Paterson–Stockmeyer tree consumes 2/3 levels including scalar plaintext
multiplies. The graph clears the inactive constant tail with an addition, so
`engine.poly_act` receives the certified coefficients unchanged.

| Leveled segment | Degree budget 3 | Degree budget 7 |
| --- | ---: | ---: |
| Stem + Stage 1 block 0 | 9 | 12 |
| Stage 1 blocks 1–2 | 12 | 16 |
| Stage 2 block 0 (downsample) | 8 | 10 |
| Stage 2 blocks 1–2 | 12 | 16 |
| Stage 3 block 0 (downsample) | 8 | 10 |
| Stage 3 blocks 1–2 | 12 | 16 |
| Pool + FC | 2 | 2 |

## Verification and backend integration

The driver compares the slot trace at every layer, including both shortcuts,
against an independent NumPy forward pass using the same polynomial. It
reports maximum absolute error (must be `<1e-10`) and top-1 agreement with the
unapproximated ReLU network. Agreement on seeded, untrained weights is a
reported metric, not a pass threshold or a CIFAR-10 accuracy claim. Counts
are total rotation calls and plaintext uses (mul/add) across samples; rotation
keys are distinct steps. Timings are means per sample for single-threaded
segment execution with trace checks, excluding setup, reference, and refresh.

- `seeded_resnet20().compile(slots, act)` returns callable segments with input
  and output layouts, depth, and exact `required_rotations()` sets. Steps are
  signed and canonical: `out[i] = in[(i+step) % S]`. Use each segment's set for
  a separate key set, or their union if segments share keys.
- Implement `FheEngine` in `bsgs_ops.py` in an adapter that accepts opaque
  ciphertext/SSA handles: multiply before rescale, relinearize ciphertext
  products, and align skips without chaining below the deeper operand. For
  Stage 1, register the selected certified recipe via `fhe.nonlinear` and
  compile/verify each segment independently to `model.s1/`. The same model
  definitions can feed CPU M0, A800 M1, and 4×V100 M2 executors.
- Implement the **driver-only** `refresh_stage(ct, stage_name)` as decrypt,
  re-encode, encrypt for the next named segment. Never lower it to IR, a
  `custom_call`, or an op inside any artifact. The plain driver models it
  with a copy. This slice provides and tests the adapter contract and NumPy
  implementation; it does not ship a native adapter or validate real CKKS,
  GPU execution, or the M0/M1/M2 release gates.
