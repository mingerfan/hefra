"""Run an exported Ling router with the Hefra CUDA bridge on a single A800."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

from hefra_arranger_bridge.runner import run_exported_stage2_cuda


@contextmanager
def _gpu_memory():
    """Keep samples from this process only. A sampled peak is a lower bound."""
    stats = {"period_ms": 50, "samples": 0, "peak_mib": 0}
    query = [
        "nvidia-smi",
        "--query-compute-apps=pid,used_gpu_memory",
        "--format=csv,noheader,nounits",
        "-lms",
        str(stats["period_ms"]),
    ]
    pid = str(os.getpid())
    with subprocess.Popen(query, stdout=subprocess.PIPE, text=True) as monitor:

        def observe():
            for row in monitor.stdout:
                key, _, value = row.partition(",")
                if key.strip() == pid and value.strip().isdecimal():
                    stats["peak_mib"] = max(stats["peak_mib"], int(value))
                    stats["samples"] += 1

        reader = threading.Thread(target=observe, daemon=True)
        reader.start()
        try:
            yield stats
        finally:
            monitor.terminate()
            monitor.wait(timeout=10)
            reader.join(timeout=5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("artifacts", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    manifest = json.loads((args.bundle / "layout_manifest.json").read_text())
    (rec,) = manifest["functions"]
    if not (args.bundle / "inputs.npz").is_file():
        raise FileNotFoundError("a real input fixture is required")
    lazy = rec["lazy_rescale"]
    if (
        rec.get("bootstrap_count", 0)
        or rec["max_depth"] > 34
        or manifest["ring_degree"] != 65536
        or not lazy["enabled"]
        or lazy["mode"] != "linear_only"
    ):
        raise ValueError(
            "expected a leveled 65536 linear_only export with at most 34 layers"
        )
    args.artifacts.mkdir(exist_ok=False, parents=True)
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).splitlines()[0]
    print(f"Running {rec['name']} on {gpu}", flush=True)
    start = time.perf_counter()
    with _gpu_memory() as memory, warnings.catch_warnings(record=True) as notes:
        report = run_exported_stage2_cuda(
            args.bundle,
            args.artifacts / "run",
            target_toml=args.target,
            runtime_lib=os.environ["HEFRA_RUNTIME_LIB"],
            catalog="single",
            security_profile="128-bit-ternary",
            extra_depth=1,
            encode_route="auto",
            seed=args.seed,
            session_mode="persistent",
            warmup=args.warmup,
            runs=args.runs,
            parameter_residency="resident",
            pack_slabs=True,
            async_queues=True,
            stage1_cache_dir=args.artifacts.parent / "s1-cache",
            stage2_cache_dir=args.artifacts.parent / "s2-cache",
        )
    report.update(
        job=os.environ.get("SLURM_JOB_ID"),
        node=os.uname().nodename,
        gpu=gpu,
        process_gpu_memory=memory,
        graph=os.environ.get("HEFRA_CUDA_GRAPH"),
        wall_s=time.perf_counter() - start,
        warnings=sorted({str(w.message) for w in notes}),
    )
    report["export_dir"] = args.bundle.name
    report["target_toml"] = args.target.name
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, allow_nan=False), flush=True)
    if not report["all_original_ckks_tol_pass"]:
        raise SystemExit(
            "decrypted outputs do not pass the original per-slot tolerance"
        )


if __name__ == "__main__":
    main()
