# `frontends/arranger` — Arranger Frontend & Hefra Bridge (`dsl` branch)

Self-contained integration of `arranger` (PT-DSL frontend, layouts, kernels, polynomial approximation, calibration, and incremental cost engine) and `hefra_arranger_bridge` inside the `hefra` repository, with zero modifications to upstream `hefra` compiler or runtime files.

## Layout

- `arranger/`: Core `arranger` package (`backends/`, `dsl/`, `kernels/`, `planners/`, `intake/`, `models/`, `export/`, `tests/`, plus `arranger.hefra_bridge` re-export).
- `hefra_arranger_bridge/`: Slot-level lowering backend (`HefraBackend`), standalone `@fhe_func` + `weights/*.f64` + `layout_manifest.json` exporter with native multi-output and optional single-output slicing, Tier-0 pure-Python `sim_hefra`, and Linux CPU/CUDA `runner.py`.
- `scripts/generate_demo_bundles.py`: Regenerates all 4 Tier-1 demo bundles (including `128-bit-ternary` `N=16384` and `N=32768`) deterministically without storing binary `.f64` weights in git.
- `scripts/export_p1b_bert_base_l0.py`: Deterministically generates the two full-size BERT-base Layer 0 (`T=128, D=768, N=65536, 128-bit-ternary`) bundles with `inputs.npz` and `reference_tensor.npz`.
- `scripts/export_p2a_multi_output_bert_l0.py` generates the five unsplit fixtures listed below.
- `scripts/export_p2b_real_bert_l0.py` exports six configurations of four real BERT Layer 0 blocks.
- [Ling-3.0-tiny routing](docs/hard-architectures/ling/README.md) covers the logit and bit-plane inputs, the three selection steps, zero-bootstrap A800 runs and [measured results](results/ling_router/).
- `tests/` covers the live DSL contract, export parity, the CUDA driver, multi-output bundles, real BERT calibration and cost estimates.
- `docs/`: Integration checklist (`integration-spec.md`) and Tier-1B A800 evaluation spec (`P1B-hefra-a800-single-gpu-eval.md`).
- `results/tier1_dzeshell_cpu/`: Verified Tier-1 real `hefra` Stage 1 + Stage 2 CPU ELF JSON evidence (8/8 functions passing original slot-wise CKKS tolerance).
- `results/tier1b_dzeshell_a800/`: Verified Tier-1B single-GPU A800 CUDA JSON evidence (4 arms, 16/16 `128-bit-ternary` functions passing original slot-wise CKKS tolerance, 56×–91× speedup vs CPU ELF).

## P2A · BERT Layer 0

Generate the 3.2 GiB fixtures outside the checkout with Python 3.12 and NumPy. Use a fresh artifact directory per run.

```bash
export PYTHONPATH=frontends/arranger
python3 -m unittest discover -s frontends/arranger/tests -p 'test_p2a*.py' -v
python3 frontends/arranger/scripts/export_p2a_multi_output_bert_l0.py --output-dir /tmp/p2a-fixtures
```

Each export has one function with ordered ciphertext outputs, 32,768 slots and no bootstrapping. The legacy `hvm1_checks` entries are informational. `hvm1_limits.source_ops` counts source operations. HVM1 checks its own instruction budget when compiling the bundle.

| Arm | Operation | Gap | Inputs → outputs | Source ops | Constants (observed / spec) | Rotations | Depth |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Linear768 | 128 | 6 → 6 | 9,348 | 4,614 / 4,614 | 22 | 1 |
| 2 | Res+LN2 | 128 | 12 → 6 | 122 | 32 / 22 | 7 | 8 |
| 3A | Linear768 | 256 | 3 → 3 | 4,698 | 2,307 / 2,307 | 30 | 1 |
| 3B | Res+LN2 | 256 | 6 → 3 | 102 | 26 / 21 | 8 | 8 |
| 4 | FFN1024 | 256 | 3 → 3 | 12,670 | 6,169 / 6,163 | 30 | 8 |

Both Res+LN2 graphs share 20 constants and use two more per output for the affine transform. FFN1024 uses 6,144 diagonal weights, seven bias vectors and 18 activation constants. Seed 2703 draws the input, first weight matrix, first bias, second weight matrix and second bias in that order. The biases use the P1B standard deviation of 0.01.

The Mac tests passed 5/5 plus the original 10/10. The simulated slots of all five arms matched MockBackend exactly. The largest slot error against the independent NumPy polynomial reference was 2.17e-15. The FFN preactivations ranged from −1.32104 to 1.10997. The specified degree-15 polynomial on [−12, 12] evaluates to 0.1984 at zero. Its FFN output has relative L2 error 1.3471 against exact GELU. CKKS checks use the polynomial reference and report the exact-function error separately.

On Linux, select `--mode cuda --target-toml targets/1x_a800_pcie.toml --runtime-lib <standalone-library>` with `--security-profile 128-bit-ternary --encode-route auto --extra-depth 1`. Run each catalog with `--session-mode persistent --warmup 1 --runs 5`. Arms 1 and 2 also use `--catalog single --session-mode reopen --warmup 1 --runs 3`. The default is `reopen`. Both timings exclude compilation, session setup and client cryptography. `steady_exec_ms_median` ends before the final download. `steady_end_to_end_ms_median` and the P1B-compatible `exec_ms_median` include it. Transfer counts in persistent mode are per invocation.

The [G8 CPU regression](results/p2a_a800/g8_cpu_auto.json) passed with `auto` on the original ResNet fixture. Maximum slot error was 7.66e-9. [Mac measurements](results/p2a_a800/mac_fixtures.json), [build and test records](results/p2a_a800/build_and_tests.json) and [Slurm snapshots](results/p2a_a800/scheduling.json) accompany the run.

### A800 measurements · 2026-12-13

[Job 6902463](results/p2a_a800/job_6902463.json) ran on one A800 80 GB PCIe LC on gpu9 in dzagexclu12 for 01:06:54. The two CUDA smoke tests passed. All [12 configurations](results/p2a_a800/summary.json) completed 68 invocations including warmups. Each configuration decrypted the last result. All 54 ciphertext outputs and 12 reconstructed tensors passed the original per-slot test `abs(error) <= 1e-5 + 1e-4 * abs(reference)`. Every closed session reported zero live allocations, current VRAM and validation reads. Stage 1 reported `Unknown` for numerical capacity across the matrix and G8. The accuracy checks apply to the measured inputs.

The three partitions had zero schedulable GPUs at submission. The fourth priority queued this job on dzagexclu12. Slurm recorded `COMPLETED` and `0:0` at 22:02:50. The post-run P2A queue was empty. The account queue still listed independent job 6902529 (arranger-r29c) as pending. No R29c job was changed.

The table uses median milliseconds, reserved GiB and maximum real slot errors. The last timing column includes the final download for Hefra. The [historical baselines](docs/integration-spec.md) use the sum of six medians and peak reservation for P1B and the reported online time, memory and check counts for Poseidon R27a. Single uses u64, dual uses u32.

| Arm | Catalog and session | Execution ms | Online ms | GiB | Max slot error | Passed | Security |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Linear768 | P1B, six slices | — | 1,356.84 | 0.684 | 4.76e-8 | 6/6 | 128-bit-ternary |
| Linear768 | R27a | — | 199.43 | 21.70 | — | 0/4 | NOT_MET |
| 1 · Linear768 | [single reopen](results/p2a_a800/arm1_single_reopen.json) | 1,317.49 | 1,321.14 | 1.254 | 4.76e-08 | 6/6 | 128-bit-ternary |
| 1 · Linear768 | [single persistent](results/p2a_a800/arm1_single_persistent.json) | 1,273.68 | 1,276.30 | 1.254 | 4.76e-08 | 6/6 | 128-bit-ternary |
| 1 · Linear768 | [dual persistent](results/p2a_a800/arm1_dual_persistent.json) | 1,398.22 | 1,401.33 | 1.477 | 1.06e-10 | 6/6 | 128-bit-ternary |
| Res+LN2 | P1B, six slices | — | 736.17 | 0.899 | 1.78e-8 | 6/6 | 128-bit-ternary |
| Res+LN2 | R27a | — | 253.62 | 15.75 | — | 4/4 | NOT_MET |
| 2 · Res+LN2 | [single reopen](results/p2a_a800/arm2_single_reopen.json) | 157.86 | 160.70 | 0.861 | 1.78e-08 | 6/6 | 128-bit-ternary |
| 2 · Res+LN2 | [single persistent](results/p2a_a800/arm2_single_persistent.json) | 157.39 | 160.18 | 0.861 | 1.78e-08 | 6/6 | 128-bit-ternary |
| 2 · Res+LN2 | [dual persistent](results/p2a_a800/arm2_dual_persistent.json) | 169.62 | 172.97 | 0.900 | 4.87e-11 | 6/6 | 128-bit-ternary |
| 3A · Linear768 | [single persistent](results/p2a_a800/arm3a_single_persistent.json) | 670.29 | 671.95 | 0.768 | 4.24e-08 | 3/3 | 128-bit-ternary |
| 3A · Linear768 | [dual persistent](results/p2a_a800/arm3a_dual_persistent.json) | 753.83 | 755.61 | 0.872 | 9.40e-11 | 3/3 | 128-bit-ternary |
| 3B · Res+LN2 | [single persistent](results/p2a_a800/arm3b_single_persistent.json) | 156.17 | 157.56 | 0.868 | 1.61e-08 | 3/3 | 128-bit-ternary |
| 3B · Res+LN2 | [dual persistent](results/p2a_a800/arm3b_dual_persistent.json) | 167.96 | 169.82 | 0.907 | 4.02e-11 | 3/3 | 128-bit-ternary |
| 4 · FFN1024 | [single persistent](results/p2a_a800/arm4_single_persistent.json) | 2,749.79 | 2,751.78 | 3.065 | 5.66e-08 | 3/3 | 128-bit-ternary |
| 4 · FFN1024 | [dual persistent](results/p2a_a800/arm4_dual_persistent.json) | 2,983.17 | 2,985.09 | 3.196 | 1.18e-10 | 3/3 | 128-bit-ternary |

Arm 2 single persistent measured 157.39 ms before download (4.68× versus P1B) and 160.18 ms including download (4.60×). Arm 1's median including download fell by 5.94%. All five samples were below the sum of the fastest six P1B slices (1,343.28 ms). Changing to gap 256 reduced Linear768 to 671.95 ms, a 2.02× speedup over P1B. Each dual configuration reduced the maximum slot error and took longer than its single counterpart.

## P2B · Real BERT-base SST-2 Layer 0

Run from the checkout root with Python 3.12, NumPy and SciPy. Each fixture set takes about 4.8 GiB. The tests create and remove their own temporary set.

```bash
export PYTHONPATH=frontends/arranger
python3 -B frontends/arranger/scripts/export_p2b_real_bert_l0.py --output-dir /tmp/p2b-fixtures
python3 -B -m unittest discover -s frontends/arranger/tests -p 'test_p2b*.py' -v
```

The exporter checks `~/.cache/pt_agent_models/bert-base-sst2/split_manifest.json` before opening the Layer 0 weights and the two sample archives. It requires zero confirm and report reads. Only embeddings and attention masks from `train[0:256]` and `train[256:512]` are used. The first slice fixes the approximation domains. The second supplies a coverage check and the first example at the nearest-rank 10th percentile of mask lengths (index 12, length 4). Inference uses all 128 token positions. Only the attention keys are masked.

The [Mac tests](results/p2b_a800/mac_tests.json) passed 6/6 P2B checks and 15/15 unchanged regressions. In the [fixture results](results/p2b_a800/mac_fixtures.json), the lazy Q and FFN exports matched their eager counterparts exactly in simulated slots. Every output matched MockBackend, with a maximum difference of 2.84e-14 against NumPy. The Q-to-token conversion adds 17 rotations per ciphertext and two levels. Res+LN2 uses the full 3,072-wide FFN sum with the output bias applied once. Its relative degree-15 Remez fit uses 0.90 times the minimum and 1.15 times the maximum calibrated variance including epsilon. The FFN benchmark uses just the first 1,024 intermediate features and excludes the output bias. Extending both ends of its activation range by 15% of the span gave [−19.37805, 14.73845]. All 33,554,432 held-out values fell inside this domain. The degree-63 Chebyshev GELU gave relative tensor L2 of 1.63e-4 against exact GELU. Res+LN2 gave 1.85e-5 against exact normalization.

Pass `lazy_rescale=True` to `export_callable` or `export_ptdsl_program` to insert a trailing `fhe.rescale_next` for each closed linear reduction with at least two plaintext multiplications at the same depth. Returning an interior value counts as a separate use. The default stays eager. Each manifest reports the eligible products and roots. The runner also counts RNS rescale operations across both ciphertext components, including polynomial evaluation.

For a measured A800 run use the P2A CUDA options above with `--catalog single --session-mode persistent --warmup 1 --runs 5`. The output includes per-ciphertext errors against the simulated program and a separate reconstructed tensor check against the NumPy polynomial and exact references.

### P2B A800 measurements · 2026-12-13

**P2B_A800_COMPLETE** · [Job 6902547](results/p2b_a800/job_6902547.json) ran for 41 min 42 s on one A800 80 GB PCIe LC on gpu9. The [Slurm record](results/p2b_a800/scheduling.json) shows the western exclusive partition was full, all free western shared cards were on draining or down nodes, and the eastern shared cluster lacked the installed toolchain. The fourth priority queued the job on `dzagexclu12`. It reused the existing `11d6647` compiler and standalone Release CUDA library. Slurm reported `COMPLETED`, exit `0:0`, with no P2B jobs left.

All [six runs](results/p2b_a800/summary.json) used `128-bit-ternary`, single u64, auto encoding, one extra level and a persistent session. Each used one warmup and five timed invocations. The last invocation supplied all three decrypted outputs per configuration. All 18 ciphertexts and six reconstructed tensors passed `abs(error) <= 1e-5 + 1e-4 * abs(reference)`. The three post-close counters for allocations, current VRAM and validation reads were zero in every run. Stage 1 numerical capacity was `Unknown` throughout. Precision evidence applies to the measured sample.

| Arm | Whole graph rescales | Stage 1 / 2 s | Execution / incl. download ms | H2D bytes | Reserved GiB | Max slot error | Exact relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1A · Q eager](results/p2b_a800/arm1a_single_persistent.json) | 2,304 | 50.27 / 208.98 | 700.81 / 702.18 | 1,533,542,400 | 0.768 | 3.99e-8 | 8.75e-9 |
| [1B · Q lazy](results/p2b_a800/arm1b_single_persistent.json) | 3 | 39.82 / 187.30 | 401.07 / 402.40 | 1,533,542,400 | 0.635 | 2.79e-9 | 4.79e-10 |
| [2 · Q to token](results/p2b_a800/arm2_single_persistent.json) | 9 | 43.26 / 192.23 | 575.84 / 577.21 | 2,262,302,720 | 1.438 | 4.54e-9 | 7.56e-10 |
| [3 · Res+LN2](results/p2b_a800/arm3_single_persistent.json) | 47 | 0.43 / 3.99 | 165.06 / 166.60 | 759,693,312 | 0.869 | 2.79e-8 | 1.85e-5 |
| [4A · FFN eager](results/p2b_a800/arm4a_single_persistent.json) | 6,572 | 265.80 / 557.32 | 3,170.86 / 3,172.12 | 6,484,918,272 | 4.037 | 7.31e-8 | 1.63147e-4 |
| [4B · FFN lazy](results/p2b_a800/arm4b_single_persistent.json) | 435 | 262.51 / 513.56 | 1,911.10 / 1,912.48 | 6,484,918,272 | 4.046 | 6.71e-8 | 1.63147e-4 |

Q reduced 2,304 rescales to 3 and ran 1.75× faster. The FFN projections reduced 6,144 rescales to 7 and the whole FFN ran 1.66× faster. Both FFN graphs have another 428 rescales from polynomial evaluation and scale alignment. The respective Stage 2 compilation times fell by 10.37% and 7.85% in one compilation per arm. H2D bytes per invocation stayed constant within both pairs.

### A800 cost model

`hefra_arranger_bridge.cost_model.estimate_bundle_cost(manifest, catalog="single")` returns steady milliseconds before the final download, H2D MiB, reserved GiB, estimated peak absolute CKKS error against the approximate program and estimated whole-graph rescale count. The model targets unsplit bundles like the measured N=65,536 workloads. `recommend_hefra_config(manifest, max_abs_err_budget=1e-7)` selects single for these workloads, dual at 1e-9, gap 256 when it fits, and lazy rescaling for rotated linear reductions and FFNs. Treat the error estimate as an empirical guide. The estimate excludes polynomial approximation error.

To reproduce the fit, pass the [manifest features](results/p2b_a800/model_manifests.json) and the 16 decoded `arm*_persistent.json` reports from P2A and P2B to `HefraA800Profile.fit`. The model uses constant and input sizes, key count, digit and basis lengths, and weighted operator counts. A regularized fit estimates time and reservation costs. Ratios from P2A calibrate dual execution. P2B supplies estimates of rotation noise after deferred linear reductions and scale repairs per ciphertext product. The actual rescale counts above come from the Stage 1 RNS operations.

| Mean absolute percentage error | Execution | H2D | Reserved VRAM | Max slot error |
| --- | ---: | ---: | ---: | ---: |
| [P2A-only forecast](results/p2b_a800/predictions_p2a_only.json) on six new P2B cases | 8.25% | 0.06% | 7.14% | 387.76% |
| [Combined fit](results/p2b_a800/cost_model.json) on the same six cases | 2.04% | 0.06% | 5.58% | 16.85% |
| Combined fit on all 16 cases | 2.14% | 0.11% | 6.07% | 10.52% |

The P2A-only model overestimated the small errors after linear reductions, especially for 1B and 2. The combined rows describe in-sample residuals. On P2B the estimated graph rescale counts had 3.87% mean absolute percentage error after fitting. Stage 1 recorded 47, 6,572 and 435 for arms 3, 4A and 4B, compared with estimates of 54, 6,538 and 401. The other three counts matched. Transfer to other graphs remains untested.

## Phase 2B · Heterogeneous kernels and depth budgets

`arranger.hetero_frontend.compile_hetero_to_hefra` produces a single-function
`ExportBundle`. The frontend selects the smallest fitting non-bootstrap
`single` profile by default. Use `catalog="dual"` or pin a `crypto_profile`
to constrain the search. The native budget uses the bit lengths of the
Hefra recipe. `max_mult_depth` already reserves one level for Stage 1.

| Profile | Circuit depth | Total depth with reserve | Representative log2(PQ) / budget |
| --- | ---: | ---: | ---: |
| N14 single | 5 | 6 | 435 / 438 |
| N15 single | 14 | 15 | 840 / 881 |
| N16 single | 34 | 35 | 1740 / 1770 |
| N16 dual | 28 | 29 | 1763 / 1770 |

```python
from arranger.hetero_frontend import compile_hetero_to_hefra

spec = dict(feature_indices=[[0, 1]], thresholds=[[4, 2]], leaf_weights=[[1, 2, 3, 4]], bits=3)
bundle = compile_hetero_to_hefra("tree", spec, [[0, 4], [4, 7]], output_dir="/tmp/tree")
print(bundle.manifest["metadata"])
```

- `tree` accepts a symmetric spec, nested trees, a compiled forest or a fitted numeric XGBoost, LightGBM or RandomForest model. Supply unsigned integer samples in row order and an optional binary `missing_mask` for general forests.
- `ssm` takes `length`, `state_dim` and matrices `a, u` in time-major order. `kda` selects decode at length 1 and WY prefill at 32. Both accept `q, k, alpha, v` shaped `[time, 2, 128]`, `beta[time, 2]` and optional `state_prev[2, 128, 128]`.
- `gnn` takes node features `x` and public `adj_sparse` (COO triple or matrix), or private `adj` with one symmetric graph or a batch of eight. Place the private center at node zero.
- `moe_router` accepts `(num_experts, k, "rank_sum")` and bounded `logits`, or `(128, 8, "ling_3_0_tiny")` with two rows of sigmoid `scores`. Ling selects compact packing for `bias` and server-side addition for `server_bias`. Pass `logits` for the continuous path.

Pass named arrays as keywords or an `inputs` mapping. Omitting all arrays for a
non-tree example uses deterministic samples or the packaged Ling slice.
`layout_manifest.json` records the input source, layout, static counts, full-slot
`sim_hefra` vs MockBackend error, separate application reference error and
`linear_only` propagation audit. The MCP tool `arranger_plan_hetero` accepts only
public planning fields, for example `{"kind":"kda","length":32}`.

Run `PYTHONPATH=. python scripts/run_phase2b_n15_speedup_export.py` from
`frontends/arranger` to repack four Phase 1C cases for N15 offline. The default
destination is `/tmp/hefra-p2b-n15/bundles/`, including `a800_batch_manifest.json`.
Only `--live-api` enables the ledger-backed client. GPU measurements are separate.

## Quick Verification

```bash
# 1. Bridge Tier-0 + live hefra API contract + P1B CUDA/BERT fixture tests (10/10)
PYTHONPATH=frontends/arranger python3 -m unittest discover -s frontends/arranger/tests -p 'test_p1*.py' -v

# 2. Core arranger regression sample inside hefra
cd frontends/arranger && PYTHONPATH=.:arranger/tests python3 -m unittest -v \
  arranger/tests/test_r26b_bert_base_t128.py \
  arranger/tests/test_r27a_bert_base_t128.py

# 3. Regenerate the 4 Tier-1 demo bundles (ignored by git)
PYTHONPATH=frontends/arranger python3 frontends/arranger/scripts/generate_demo_bundles.py
```
