# B1 — Packed convolution block

Runs `x + P(conv3x3(x))` in one ciphertext. The seeded fixture uses stride 1,
zero padding, and channel-major (`C,H,W`) slots. No datasets or files to fetch.

From the repository root with NumPy installed:

```sh
python benchmarks/bsgs_conv_block/run.py --backend plain
python benchmarks/bsgs_conv_block/run.py --backend plain --shape small
```

The default is `16×32×32`, `S=16384` slots (`N=32768`). `--shape small`
selects `4×8×8`, `S=256` (`N=512`); `--slots` can provide extra capacity.
`--degree 7` (default) has 4 modeled multiplication/rescale levels: one for
the convolution and three for the polynomial. `--degree 3` has depth 3.
Adding the input back uses `align_add` and consumes no level below the branch.

One run reports rotation calls, distinct rotation keys, plaintext uses
(mul/add), and both raw convolution and block max absolute error vs direct
NumPy. It exits nonzero at error ≥ `1e-11` or if the rotation sets differ.
Timing is one single-threaded packed forward pass, excluding plan construction,
input packing, and the reference. This is float64 slot simulation, not CKKS
error or hardware performance. The benchmark is self-contained.

For a real backend, call the `ConvBlock` with your local `FheEngine` adapter
and an encrypted `block.conv.layout.pack(x)`. Use `block.required_rotations()`
for the signed EVK steps (`out[i] = in[(i+step) % S]`). Ciphertext and plaintext
products are returned before rescale; ciphertext products are relinearized.
