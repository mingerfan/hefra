# Single-track FHE negation fold (S0)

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

In the S0 compiler pipeline the pass runs **before** Gate 1A and
`convert-fhe-to-rns`. For `add(neg(neg(a)), neg(b))`, the RNS program drops
from four pointwise operations **per component** to a single `rns.poly_sub` per
component. After Gate 1B, `hefra-flow-fuse-pointwise` outlines each component
expression at the live ciphertext pack. Equal adjacent component functions share
one `flow.executable` with separate SSA bindings at their `flow.dispatch` sites.

Run the end-to-end deployment proof from a ready checkout (or an installed test
wheel containing this L2 extension plus `extensions/hefra_host_summary`):

```sh
HEFRA_TEST_NATIVE=1 python -m unittest discover -s tests -p test_single_track_demo.py
```

`hefra.single_track.build_fhe_demo_module(ctx_spec)` traces on the last level of
a CKKS context dictionary. `compile_stage1(module, directory, extra_passes=...)`
modifies the module in place. `compile_stage2_cpu(directory, path, residue_format=...)`
is an offline Linux compilation step; only the resulting `.hefra` is deployed.
The exported function takes two flat ciphertext host views in component, ordered
basis, coefficient order. Both `canonical_u32_le` and `canonical_u64_le` are
supported. By default it also takes a three-element `f64` vector and returns
the L1 host summary alongside the ciphertext. The client must register that
extension and supply its own trusted digest and import allowlist; no kernel
or binding metadata is passed to the loader. Native ELF is **not sandboxed**.
