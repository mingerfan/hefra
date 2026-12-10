# Single-track FHE negation fold

`bench-single-track-neg-opt-fold` is an opt-in L2 module pass. It rewrites
`neg(neg(x))` to `x` and `add(a, neg(b))` to `sub(a, b)` on registered FHE
operations, removing a matched negation only when it has no remaining users.
Select `benchmarks/single_track_neg_opt`, import `hefra.bench.single_track_neg_opt`
and call `register_passes()` before parsing the pass pipeline.

Run the one-function correctness smoke test (one compile, no timing):

```sh
uv run --locked hefra benchmarks/single_track_neg_opt/run.py
```

It verifies the rewritten module and checks the returned SSA values, including a
shared negative operand and a three-component RHS minus-sign contribution.

When passed to `hefra.stage1.compile_stage1(..., extra_passes=...)`, it runs **before** Gate 1A and
`convert-fhe-to-rns`. For `add(neg(neg(a)), neg(b))`, the RNS program drops
from four pointwise operations **per component** to a single `rns.poly_sub` per
component. After Gate 1B, `hefra-flow-fuse-pointwise` outlines each component
expression at the live ciphertext pack. Equal adjacent component functions share
one `flow.executable` with separate SSA bindings at their `flow.dispatch` sites.

Run the M0 end-to-end deployment test from a ready checkout:

```sh
HEFRA_TEST_NATIVE=1 uv run --locked python -m unittest discover -s tests -p test_m0_golden.py
```

The test compiles with the public Stage 1 and Stage 2 modules and checks that
folding changes the persisted RNS bytecode without changing the result. The
isolated deployment process uses `hefra.stage2.run_cpu_bundle` with a trusted
bundle digest, an explicit import allowlist, and any required parameter mounts.
The hybrid case also registers `extensions/hefra_host_summary` before invoking
the bundle. Native ELF is **not sandboxed**.
