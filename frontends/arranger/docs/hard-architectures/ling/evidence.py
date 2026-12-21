"""Replay packaged GPU fixtures and check the A800 reports against the live exports."""

import argparse
import ast
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
from audit import audit
from export_ling_router import CASES, FIXTURE, export, export_case
from hefra_arranger_bridge.sim_hefra import evaluate_exported_module
from study import settings


def uninterrupted_cc(bundle):
    """Count ordered CC operations, retaining dependencies across refreshes."""
    (fn,) = (
        f
        for f in ast.parse(bundle.module_path.read_text()).body
        if isinstance(f, ast.FunctionDef)
    )
    depths = {a.arg: 0 for a in fn.args.args}
    for op in fn.body:
        if isinstance(op, ast.Return):
            return max(depths[a.id] for a in op.value.elts)
        args = [
            depths[a.id]
            for a in op.value.args
            if isinstance(a, ast.Name) and a.id in depths
        ]
        depths[op.targets[0].id] = max(args, default=0) + int(
            op.value.func.attr in ("mul", "square")
        )
    raise AssertionError("missing outputs")


def check_refresh(name, metrics, tmp):
    with np.load(FIXTURE) as data:
        fn, pack, bound, _, refresh = settings(name, data["bias"].astype(float))
        xs = pack(data["s"][:2], data["logits"][:2])
    bundle = export(name, tmp, fn, xs, bound=bound, refresh=refresh)
    _, tr = evaluate_exported_module(tmp, xs)
    recorded = metrics[name]
    for k, v in audit(bundle, tr[name]).items():
        assert recorded[k] == v, (name, k)
    h = uninterrupted_cc(bundle)
    assert max(recorded["q43"]) <= 14
    return {
        "cc_path": h,
        "min_boot_for_this_cc_path": (h - 1) // 7,
        "placed": recorded["boot"],
    }


def check_gpu(name, reports, metrics, tmp):
    report = json.loads((reports / (name + ".json")).read_text())
    actual = report["functions"][name]
    bundle, trace, _ = export_case(name, tmp)
    stats = audit(bundle, trace)
    case = CASES[name]
    sample = next(
        n
        for n, v in CASES.items()
        if (v.entry, v.bits, v.strategy, v.pair)
        == (case.entry, case.bits, case.strategy, 0)
    )
    for k, v in stats.items():
        if k != "case":
            assert metrics[sample][k] == v, (name, k)
    assert report["backend"] == "cuda" and "A800" in report["gpu"]
    assert report["ring_degree"] == 65536 and report["catalog"] == "single"
    assert (
        report["seed"] == 0
        and report["extra_depth"] == 1
        and not report["allow_research"]
    )
    assert actual["bootstrap_count"] == stats["boot"] == 0
    assert actual["depth"] == stats["depth"] + 1
    assert actual["source_ops"] == stats["source_ops"]
    assert actual["lazy_rescale"] == bundle.manifest["functions"][0]["lazy_rescale"]
    assert len(actual["per_output"]) == 2 and actual["live_allocations"] == 0
    assert actual["original_ckks_tol_pass"] and report["all_original_ckks_tol_pass"]
    assert report["tensor_check"]["tensor_original_ckks_tol_pass_vs_approx"]
    mem = report["process_gpu_memory"]
    assert (
        mem["samples"] > 0 and mem["peak_mib"] > 0 and actual["reserved_vram_bytes"] > 0
    )
    runs = actual["steady_exec_ms_runs"]
    assert len(runs) == report["runs"] == 5 and report["warmup"] == 2
    assert median(runs) == actual["steady_exec_ms_median"] and min(runs) > 0
    with np.load(tmp / "reference_tensor.npz") as data:
        m, y = np.split(data["y_approx"], 2, axis=1)
        target, weight = np.split(data["y_exact"], 2, axis=1)
    noise = [x["max_abs_err"] for x in actual["per_output"]]
    # Bound every decrypted decision using the actual worst decoded slot.
    # This does not require publishing decrypted vectors or secret keys.
    margin = float(np.min(abs(m - 0.5)))
    assert margin > noise[0], (name, margin, noise[0])
    with np.load(FIXTURE) as data:
        rows = data["indices"][2 * case.pair : 2 * case.pair + 2].tolist()
    return {
        "rows": rows,
        "job": report["job"],
        "depth": stats["depth"],
        "mask_clearance": margin,
        "ckks_max_abs": noise,
        "matched_sets": int(((m > 0.5) == target).all(1).sum()),
        "weight_max_abs_upper_bound": float(np.max(abs(y - weight)) + noise[1]),
        "weight_tolerance_certified": bool(
            np.all(abs(y - weight) + noise[1] <= 1e-5 + 1e-4 * abs(weight))
        ),
        "h2d_mib": actual["h2d_bytes"] / 2**20,
        "d2h_mib": actual["d2h_bytes"] / 2**20,
        "exec_ms": [min(runs), median(runs), max(runs)],
        "e2e_ms": actual["steady_end_to_end_ms_median"],
        "reserved_mib": actual["reserved_vram_bytes"] / 2**20,
        "sampled_peak_mib": mem["peak_mib"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    metrics = {
        m["case"]: m
        for m in json.loads((args.results / "metrics.json").read_text())["results"]
    }
    gpu = {}
    cuts = {}
    for name in CASES:
        with TemporaryDirectory(prefix="ling-audit-") as tmp:
            gpu[name] = check_gpu(name, args.results / "a800", metrics, Path(tmp))
    for name, r in metrics.items():
        if r.get("boot"):
            with TemporaryDirectory(prefix="ling-audit-") as tmp:
                cuts[name] = check_refresh(name, metrics, Path(tmp))
    args.output.write_text(
        json.dumps({"a800": gpu, "q43": cuts}, indent=2, allow_nan=False) + "\n"
    )
    print(f"Checked {len(gpu)} A800 exports and {len(cuts)} refresh schedules")


if __name__ == "__main__":
    main()
