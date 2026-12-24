"""Repack the Phase 1C comparison cases for N=32768, with no GPU or API by default."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from arranger.crypto_params import audit_crypto_profile, get_crypto_profile
from hefra_arranger_bridge.audit import single_pass
from hefra_arranger_bridge.runner import _load_inputs
from scripts import run_phase1c_batch_export as baseline


DEPTHS = {
    "c01_swiglu_ffn": 11,
    "c02_geglu_ffn": 11,
    "c06_mobilenet_dw_hardswish": 11,
    baseline.BERT: 12,
}


def run_suite(out_root="/tmp/hefra-p2b-n15", *, live_api=False, ledger=None):
    """Keep the same weights, calibration, confirmation set and approximation as Phase 1C."""
    root = Path(out_root)
    root.mkdir(parents=True, exist_ok=True)
    api = None
    if live_api:
        from arranger.llm import MultiModelLLMClient

        api = MultiModelLLMClient(provider="deepseek", model="deepseek-flash",
                                  budget_path=Path(ledger) if ledger else root / "llm_calls.jsonl")
    with TemporaryDirectory(dir=root, prefix=".n15-") as tmp:
        work = Path(tmp)
        batch, models = [], {}
        for case in baseline.cases():
            if case.name not in DEPTHS:
                continue
            # Reuse the ATen import, Agent, search, repacking and eight-sample
            # PyTorch / FastBatchedMockBackend / full-slot sim_hefra comparison.
            entry, row = baseline._export_case(case, work, api, 2, target=None)
            path = work / "bundles" / case.name
            manifest = json.loads((path / "layout_manifest.json").read_text())
            audit = single_pass((path / manifest["module_file"]).read_text())
            lazy = entry["lazy_rescale"]
            if (entry["crypto_profile"] != "hefra_n15_single_128bit" or entry["ring_degree"] != 32768
                    or entry["max_depth"] != DEPTHS[case.name] or audit["max_depth"] != entry["max_depth"]
                    or audit["broken"] or audit["roots"] != lazy["rescale_roots"]
                    or audit["deferred"] != lazy["deferred_mul_plain_count"]
                    or not (path / "inputs.npz").is_file()):
                raise ValueError(f"{case.name} failed N15 comparison requirements")
            _load_inputs(path, entry["slots"], manifest["total_inputs"], seed=0)
            budget = audit_crypto_profile(get_crypto_profile(entry["crypto_profile"]))
            entry.update(encode_route="auto", broken=audit["broken"],
                         max_log2_pq=budget["max_log2_pq"], budget_bits=budget["budget_bits"])
            manifest["metadata"].update(entry)
            baseline._write_json(path / "layout_manifest.json", manifest)
            batch.append(entry)
            models[case.name] = dict(row | entry, audit=audit, baseline_ring_degree=65536)
        if set(models) != set(DEPTHS):
            raise ValueError("missing Phase 1C fixture")
        summary = dict(count=len(batch), models=models, api_calls=sum(m["agent"]["api_calls"] for m in models.values()),
                       pretrained_cached=models[baseline.BERT]["provenance"]["pretrained_cached"])
        summary_name = "p2b_n15_offline_summary.json"
        baseline._write_json(work / summary_name, summary)
        baseline._write_json(work / "a800_batch_manifest.json", batch)
        for name in models:
            src, dst = work / "bundles" / name, root / "bundles" / name
            (dst / "weights").mkdir(parents=True, exist_ok=True)
            for file in (src / f"{name}.py", src / "layout_manifest.json", src / "inputs.npz",
                         *(src / "weights").glob("*.f64")):
                file.replace(dst / file.relative_to(src))
        (work / summary_name).replace(root / summary_name)
        (work / "a800_batch_manifest.json").replace(root / "bundles" / "a800_batch_manifest.json")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=Path("/tmp/hefra-p2b-n15"))
    parser.add_argument("--live-api", action="store_true", help="opt in to the ledger-backed DeepSeek client")
    parser.add_argument("--ledger", type=Path)
    args = parser.parse_args()
    summary = run_suite(**vars(args))
    for name, row in summary["models"].items():
        print(f"{name} N={row['ring_degree']} depth={row['max_depth']}+{row['extra_depth']} "
              f"sim={row['sim_hefra_max_abs_diff']:.3e} broken={row['broken']}")
    print(f"{summary['count']} bundles in {args.out_root / 'bundles'}, api_calls={summary['api_calls']}")


if __name__ == "__main__":
    main()
