# `frontends/arranger` — Arranger Frontend & Hefra Bridge (`dsl` branch)

Self-contained integration of `arranger` (PT-DSL frontend, layouts, kernels, polynomial approximation, calibration, and incremental cost engine) and `hefra_arranger_bridge` inside the `hefra` repository, with zero modifications to upstream `hefra` compiler or runtime files.

## Layout

- `arranger/`: Core `arranger` package (`backends/`, `dsl/`, `kernels/`, `planners/`, `intake/`, `models/`, `export/`, `tests/`, plus `arranger.hefra_bridge` re-export).
- `hefra_arranger_bridge/`: Slot-level lowering backend (`HefraBackend`), standalone `@fhe_func` + `weights/*.f64` + `layout_manifest.json` exporter with native multi-output and optional single-output slicing, Tier-0 pure-Python `sim_hefra`, and Linux CPU/CUDA `runner.py`.
- `scripts/generate_demo_bundles.py`: Regenerates all 4 Tier-1 demo bundles (including `128-bit-ternary` `N=16384` and `N=32768`) deterministically without storing binary `.f64` weights in git.
- `scripts/export_p1b_bert_base_l0.py`: Deterministically generates the two full-size BERT-base Layer 0 (`T=128, D=768, N=65536, 128-bit-ternary`) bundles with `inputs.npz` and `reference_tensor.npz`.
- `scripts/export_p2a_multi_output_bert_l0.py` generates the five unsplit fixtures listed below.
- `tests/`: Tier-0 parity, live `hefra` AST/API contract, and P1B CUDA driver + full-size BERT fixture tests (`10/10`).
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
