# `frontends/arranger` — Arranger Frontend & Hefra Bridge (`dsl` branch)

Self-contained integration of `arranger` (PT-DSL frontend, layouts, kernels, polynomial approximation, calibration, and incremental cost engine) and `hefra_arranger_bridge` inside the `hefra` repository, with zero modifications to upstream `hefra` compiler or runtime files.

## Layout

- `arranger/`: Core `arranger` package (`backends/`, `dsl/`, `kernels/`, `planners/`, `intake/`, `models/`, `export/`, `tests/`, plus `arranger.hefra_bridge` re-export).
- `hefra_arranger_bridge/`: Slot-level lowering backend (`HefraBackend`), standalone `@fhe_func` + `weights/*.f64` + `layout_manifest.json` exporter with HVM1 single-output slicing, Tier-0 pure-Python `sim_hefra`, and Tier-1/1B Linux `runner.py`.
- `scripts/generate_demo_bundles.py`: Regenerates all 4 Tier-1 demo bundles (including `128-bit-ternary` `N=16384` and `N=32768`) deterministically without storing binary `.f64` weights in git.
- `scripts/export_p1b_bert_base_l0.py`: Deterministically generates the two full-size BERT-base Layer 0 (`T=128, D=768, N=65536, 128-bit-ternary`) bundles with `inputs.npz` and `reference_tensor.npz`.
- `tests/`: Tier-0 parity, live `hefra` AST/API contract, and P1B CUDA driver + full-size BERT fixture tests (`10/10`).
- `docs/`: Integration checklist (`integration-spec.md`) and Tier-1B A800 evaluation spec (`P1B-hefra-a800-single-gpu-eval.md`).
- `results/tier1_dzeshell_cpu/`: Verified Tier-1 real `hefra` Stage 1 + Stage 2 CPU ELF JSON evidence (8/8 functions passing original slot-wise CKKS tolerance).
- `results/tier1b_dzeshell_a800/`: Verified Tier-1B single-GPU A800 CUDA JSON evidence (4 arms, 16/16 `128-bit-ternary` functions passing original slot-wise CKKS tolerance, 56×–91× speedup vs CPU ELF).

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
