# B2 — Leveled ResNet-20 BasicBlocks

Two Stage 1 BasicBlocks of CIFAR-10 ResNet-20 on a seeded `16×32×32` feature map.
Each uses two fused Conv-BN layers, polynomial activations before the second
convolution and after addition, and a cross-depth identity shortcut. The
weights match B3's first two BasicBlocks at the same seed, but this benchmark
is self-contained and never refreshes.

```sh
python benchmarks/resnet20_stage/run.py --backend plain
python benchmarks/resnet20_stage/run.py --backend plain --blocks 1
```

Default: two blocks, `S=16384` (`N=32768`), degree budget 3. With one level
per convolution and two per activation, the depth is 6 per block (12 total).
`--degree 7` increases this to 8 per block; `--slots 32768` selects `N=65536`.

The driver reports rotation calls, distinct rotation keys, plaintext uses
(mul/add), and max absolute error vs the same polynomial network using direct
NumPy convolutions. It exits nonzero at error ≥ `1e-10`, depth > 16 or a rotation
set mismatch. Timing is one single-threaded packed forward pass, excluding
plan construction, input packing and the reference. The plaintext engine
measures numerical equivalence, not CKKS quantization or hardware performance.

Supply an `FheEngine` adapter to `stage(engine, ct)`. Use `stage.layout` to pack
before encryption and unpack after decryption, and
`stage.required_rotations()` to provision signed EVK steps. The adapter's
`align_add` must align levels/scales for the identity branch without consuming
a level below the deeper branch.
