# B4: non-interactive CKKS bootstrap (v0.5 prototype)

`fhe.bootstrap` buys **working levels**, not the original precision back. It removes encrypted multiples of the bottom modulus without learning them. The client provisions Galois and relinearization keys before inference. This is **not** the B3 host `refresh_stage` boundary in [P02](../v0/patches/P02-b3-staged-refresh.md).

| Milestone | Exit criterion |
|---|---|
| **B4-toy (this branch)** | One fixed single-prime working catalog, ternary key, two components. Centered lift, BSGS transforms, polynomial EvalMod; one circuit for the big-integer oracle, direct native evaluation and Python Stage 1. Demonstrate `level 0 → level 2 → square/rescale at level 1` at `N=16` and `1024`. Reload and execute the RNS artifact; keep default bootstrap rejection. |
| **B4-real (not a claim of this prototype)** | Select a secure `N,Q,P` for the *whole* bootstrap plus inference; certify range, packing, failure probability and output error. Factor large DFTs, reduce polynomial depth, bound EVK traffic, qualify native AOT and multi-GPU transports. Replace B3 boundaries in a full non-interactive ResNet-20 and measure precision after repeated bootstraps, throughput and VRAM. |

[Mathematics and IR admission](01-bootstrap-math-and-ir.md) · [Lowering, execution and distribution](02-lowering-and-multigpu.md) · [v0 roadmap](../v0/README.md)

### Using the prototype

At key provisioning time (client), `profile = BootstrapProfile(slots=4, input_scale=2.**45)` and `keys = runtime_boot_keys(engine, profile)` (`hefra.boot.runtime`). Keep the engine's runtime open for the lifetime of its buffers. On the server, **`y = bootstrap(ct_at_level_0, keys)`** (`hefra.boot`); no SK, client callback or encryption seed is passed. `y` has the same keyset. As in v0, compact inputs have zeros after the live slots; choose `packing='periodic'` only for an explicitly repeated power-of-two block. Use `slots=N//2` if no sparsity is known. Dense diagonal construction is quadratic, so the prototype caps `N` at 4096.

In the DSL use `fhe.bootstrap(x, target_level=k)` and explicitly supply `bootstrap_profile=profile` to `compile_stage1`. The v0 numeric profile's steady scale must fit the drop primes (e.g. `Profile(bottom_scale=2.**45)`). Built-in recipe verification is structural; the current numerical conclusion is **Unknown**, not a security or accuracy certificate. Toy parameter sets and seeded key generators are not secure deployments.

```
uv run --offline --locked --with pytest python -m pytest tests/test_bootstrap.py -v
```

Native cases need `libhefra_runtime.so` (set `HEFRA_RUNTIME_LIB`, or `HEFRA_CUDA_RUNTIME_LIB` for CUDA). Missing hardware is a skip, not a simulated run. No change to B1/B2/B3 is required.
