"""Tier-1 Linux driver compiling and executing exported .py bundles with real hefra Stage 1 / Stage 2."""

from __future__ import annotations

import argparse
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
from statistics import median
from time import perf_counter

import numpy as np


def _load_exported_module(export_dir: Path):
    manifest = json.loads((export_dir / "layout_manifest.json").read_text(encoding="utf-8"))
    module_path = export_dir / manifest["module_file"]
    spec = importlib.util.spec_from_file_location("_hefra_exported_module", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load exported module {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, manifest



def _load_inputs(export_dir, slots, total_inputs, seed):
    path = Path(export_dir) / "inputs.npz"
    if not path.exists():
        rng = np.random.default_rng(seed)
        return [rng.uniform(-0.5, 0.5, size=slots) for _ in range(total_inputs)]

    keys = [f"x{i}" for i in range(total_inputs)]
    with np.load(path, allow_pickle=False) as fixture:
        if len(fixture.files) != total_inputs or set(fixture.files) != set(keys):
            raise ValueError(f"{path}: expected exactly {total_inputs} inputs named x0 through x{total_inputs - 1}")
        inputs = [fixture[key] for key in keys]
    for key, vec in zip(keys, inputs, strict=True):
        if vec.shape != (slots,) or vec.dtype != np.float64 or not np.isfinite(vec).all():
            raise ValueError(f"{path}: {key} must be a finite float64 vector of shape ({slots},)")
    return inputs


def _unpack_tensor(outputs, fixture):
    tensor = np.empty(tuple(fixture["tensor_shape"]), dtype=np.float64)
    for vec, indices, token, feature in zip(
        outputs, fixture["slot_indices"], fixture["token_starts"], fixture["feature_starts"], strict=True,
    ):
        token_count, feature_count = indices.shape
        tensor[token:token + token_count, feature:feature + feature_count] = vec[indices]
    return tensor


def _tensor_check(path, outputs):
    with np.load(path, allow_pickle=False) as fixture:
        tensor = _unpack_tensor(outputs, fixture)
        exact = fixture["y_exact"]
        approx = fixture["y_approx"] if "y_approx" in fixture else exact
    err = np.abs(tensor - approx)
    return {
        "tensor_max_abs_err_vs_approx": float(err.max()),
        "tensor_rel_l2_vs_exact": float(np.linalg.norm(tensor - exact) / max(np.linalg.norm(exact), 1e-12)),
        "tensor_original_ckks_tol_pass_vs_approx": bool(np.all(err <= 1e-5 + 1e-4 * np.abs(approx))),
    }

def compile_exported_stage1(
    export_dir: str | Path,
    artifact_root: str | Path,
    *,
    catalog: str = "single",
    security_profile: str = "128-bit-ternary",
    extra_depth: int = 1,
) -> dict:
    """Compile every @fhe_func in export_dir via real hefra.stage1.native.compile_stage1."""
    if sys.platform != "linux":
        raise RuntimeError(
            "Real hefra Stage 1/2 native binaries target Linux (ELF / libHefraPythonCAPI.so); "
            "run Tier 1 on Linux/A800 or use sim_hefra for Tier 0 verification on macOS."
        )
    from hefra.stage1.native import compile_stage1
    from benchmarks._native_dsl_engine import make_benchmark_context

    root = Path(export_dir)
    out_root = Path(artifact_root)
    mod, manifest = _load_exported_module(root)
    N = manifest["ring_degree"]
    results = {}
    for fn_rec in manifest["functions"]:
        fn_name = fn_rec["name"]
        fn_obj = getattr(mod, fn_name)
        depth = max(1, int(fn_rec["max_depth"]) + int(extra_depth))
        ctx, profile = make_benchmark_context(
            N,
            depth,
            catalog=catalog,
            security_profile=security_profile,
        )
        dest = out_root / fn_name
        t0 = perf_counter()
        artifact = compile_stage1(fn_obj, dest, context=ctx, profile=profile)
        results[fn_name] = {
            "artifact_root": str(artifact.root),
            "depth": depth,
            "catalog": catalog,
            "security_profile": security_profile,
            "stage1_s": perf_counter() - t0,
            "cache_hit": bool(getattr(artifact, "cache_hit", False)),
            "evk_count": len(artifact.manifest.get("evks", [])),
        }
    return {"export_dir": str(root), "ring_degree": N, "functions": results}


def run_exported_stage2_cpu(
    export_dir: str | Path,
    artifact_root: str | Path,
    *,
    catalog: str = "single",
    security_profile: str = "128-bit-ternary",
    extra_depth: int = 1,
    seed: int = 0,
    encode_route: str = "auto",
) -> dict:
    """Compile Stage 1 + Stage 2 CPU ELF and run real CKKS encrypt/execute/decrypt parity vs sim_hefra."""
    if sys.platform != "linux":
        raise RuntimeError("Real hefra Stage 2 CPU ELF requires Linux x86_64/aarch64.")

    from benchmarks._ckks_client import CkksClient, context_spec_dict
    from benchmarks._native_dsl_engine import make_benchmark_context
    from benchmarks._single_track_driver import CPU_BUILTINS, FORMATS
    from hefra.stage1.native import compile_stage1, scale_from_bits
    from hefra.stage2._native_runtime import run_cpu_bundle
    from hefra.stage2.native import compile_stage2
    from .sim_hefra import evaluate_exported_module

    root = Path(export_dir)
    out_root = Path(artifact_root)
    mod, manifest = _load_exported_module(root)
    N = manifest["ring_degree"]
    slots = manifest["slots"]
    fmt = FORMATS[catalog]

    inputs = _load_inputs(root, slots, manifest["total_inputs"], seed + 17)
    ref_outputs, _ = evaluate_exported_module(root, inputs)

    results = {}
    for fn_rec in manifest["functions"]:
        fn_name = fn_rec["name"]
        if len(fn_rec["output_indices"]) != 1:
            results[fn_name] = {"skipped": "Stage 2 HVM1 currently requires single-output functions"}
            continue
        fn_obj = getattr(mod, fn_name)
        depth = max(1, int(fn_rec["max_depth"]) + int(extra_depth))
        ctx, profile = make_benchmark_context(
            N, depth, catalog=catalog, security_profile=security_profile
        )
        fn_root = out_root / fn_name
        s1_dir = fn_root / "s1"
        t0 = perf_counter()
        artifact = compile_stage1(fn_obj, s1_dir, context=ctx, profile=profile)
        s1_s = perf_counter() - t0

        ctx_spec = context_spec_dict(artifact.context)
        client = CkksClient(ctx_spec, fmt, seed=seed)
        evk_map = {e["key_name"]: {k: e[k] for k in ("key_name", "kind", "galois_elt")} for e in artifact.manifest["evks"]}
        evk_ids, mounts = client.provision_evks(list(evk_map.values()), fn_root / "evk")

        bundle_path = fn_root / "model.hefra"
        store_dir = fn_root / "params"
        t1 = perf_counter()
        compile_stage2(
            s1_dir,
            bundle_path,
            backend="cpu",
            hw_query=None,
            residue_format=fmt,
            encode_route=encode_route,
            evk_content_ids=evk_ids,
            param_store_dir=store_dir,
        )
        s2_s = perf_counter() - t1

        in_ports = artifact.manifest["interface"]["inputs"]
        out_port, = artifact.manifest["interface"]["outputs"]
        ct_inputs = []
        for nonce, (idx, port) in enumerate(zip(fn_rec["input_indices"], in_ports, strict=True)):
            ct_inputs.append(
                client.encrypt(
                    inputs[idx],
                    tuple(port["basis"]),
                    scale_from_bits(port["scale_bits"]),
                    nonce=nonce,
                )
            )
        out_words = N * out_port["ncomp"] * len(out_port["basis"])
        pin = sha256(bundle_path.read_bytes()).digest()

        res = run_cpu_bundle(
            bundle_path,
            *ct_inputs,
            bundle_sha256=pin,
            param_store_dir=store_dir,
            mounts=mounts,
            residue_format=fmt,
            allowlist=CPU_BUILTINS,
            output_words=None if out_words == len(ct_inputs[0]) else out_words,
        )
        words, info = res[0], res[-1]
        decoded_complex = np.asarray(
            client.decrypt(
                words,
                tuple(out_port["basis"]),
                scale_from_bits(out_port["scale_bits"]),
                ncomp=out_port["ncomp"],
            ),
            dtype=np.complex128,
        )
        decoded = decoded_complex.real
        max_imag = float(np.max(np.abs(decoded_complex.imag)))
        ref = ref_outputs[fn_rec["output_indices"][0]]
        abs_err = np.abs(decoded - ref)
        tol = 1e-5 + 1e-4 * np.abs(ref)
        results[fn_name] = {
            "depth": depth,
            "stage1_s": s1_s,
            "stage2_s": s2_s,
            "exec_ms": info.invocation_wall_ns / 1e6,
            "max_abs_err": float(np.max(abs_err)),
            "max_imag": max_imag,
            "rel_l2_err": float(np.linalg.norm(decoded - ref) / max(float(np.linalg.norm(ref)), 1e-12)),
            "original_ckks_tol_pass": bool(np.all(abs_err <= tol)),
            "evk_count": len(evk_map),
        }
    return {"export_dir": str(root), "ring_degree": N, "catalog": catalog, "security_profile": security_profile, "functions": results}



def run_exported_stage2_cuda(
    export_dir: str | Path,
    artifact_root: str | Path,
    *,
    target_toml: str | Path,
    runtime_lib: str | Path | None = None,
    catalog: str = "single",
    security_profile: str = "128-bit-ternary",
    extra_depth: int = 1,
    seed: int = 0,
    encode_route: str = "auto",
    warmup: int = 1,
    runs: int = 3,
) -> dict:
    """Compile CUDA plans and compare decrypted single-card outputs with their slot references."""
    if sys.platform != "linux":
        raise RuntimeError("Real hefra Stage 2 CUDA requires Linux.")
    if warmup < 0 or runs < 1:
        raise ValueError("warmup must be nonnegative and runs must be positive")

    from benchmarks._ckks_client import CkksClient, context_spec_dict
    from benchmarks._native_dsl_engine import make_benchmark_context
    from benchmarks._single_track_driver import FORMATS
    from hefra.hw import load_query
    from hefra.stage1.native import compile_stage1, scale_from_bits
    from hefra.stage2._native_runtime import CUDA_ASYNC_BUILTINS, run_cuda_bundle
    from hefra.stage2.native import compile_stage2
    from .sim_hefra import evaluate_exported_module

    query = load_query(Path(target_toml))
    root = Path(export_dir)
    out_root = Path(artifact_root)
    mod, manifest = _load_exported_module(root)
    N = manifest["ring_degree"]
    fmt = FORMATS[catalog]
    inputs = _load_inputs(root, manifest["slots"], manifest["total_inputs"], seed + 17)
    ref_outputs, _ = evaluate_exported_module(root, inputs)

    results = {}
    decoded_outputs = {}
    for fn_rec in manifest["functions"]:
        name = fn_rec["name"]
        if len(fn_rec["output_indices"]) != 1:
            raise ValueError(f"{name}: CUDA HVM1 requires exactly one output")
        output_index, = fn_rec["output_indices"]
        fn_root = out_root / name
        s1_dir = fn_root / "s1"
        bundle_path = fn_root / "model.hefra"
        store_dir = fn_root / "params"
        depth = max(1, int(fn_rec["max_depth"]) + int(extra_depth))
        ctx, profile = make_benchmark_context(N, depth, catalog=catalog, security_profile=security_profile)

        t0 = perf_counter()
        artifact = compile_stage1(getattr(mod, name), s1_dir, context=ctx, profile=profile)
        stage1_s = perf_counter() - t0
        client = CkksClient(context_spec_dict(artifact.context), fmt, seed=seed)
        evks = artifact.manifest["evks"]
        evk_ids, mounts = client.provision_evks(evks, out_root / "evk_cache")
        t0 = perf_counter()
        compile_stage2(
            s1_dir, bundle_path, backend="cuda", hw_query=query, residue_format=fmt,
            encode_route=encode_route, evk_content_ids=evk_ids, param_store_dir=store_dir,
        )
        stage2_s = perf_counter() - t0

        interface = artifact.manifest["interface"]
        in_ports = interface["inputs"]
        out_port, = interface["outputs"]
        ct_inputs = [
            client.encrypt(inputs[idx], tuple(port["basis"]), scale_from_bits(port["scale_bits"]), nonce=nonce)
            for nonce, (idx, port) in enumerate(zip(fn_rec["input_indices"], in_ports, strict=True))
        ]
        out_words = N * out_port["ncomp"] * len(out_port["basis"])
        pin = sha256(bundle_path.read_bytes()).digest()
        timings = []
        reserved_vram = 0
        for i in range(warmup + runs):
            words, info = run_cuda_bundle(
                bundle_path, *ct_inputs, runtime_lib=runtime_lib, bundle_sha256=pin, residue_format=fmt,
                allowlist=CUDA_ASYNC_BUILTINS, mounts=mounts, output_words=out_words,
                param_store_dir=store_dir, ncomp_in=in_ports[0]["ncomp"], ncomp_out=out_port["ncomp"],
                poly_degree=N,
            )
            if info.live_allocations or info.validation_bytes_read:
                raise RuntimeError(
                    f"{name} invocation {i}: live_allocations={info.live_allocations}, "
                    f"validation_bytes_read={info.validation_bytes_read}"
                )
            reserved_vram = max(reserved_vram, info.reserved_vram_bytes)
            if i >= warmup:
                timings.append(info.invocation_wall_ns / 1e6)

        decoded_complex = np.asarray(client.decrypt(
            words, tuple(out_port["basis"]), scale_from_bits(out_port["scale_bits"]), ncomp=out_port["ncomp"],
        ), dtype=np.complex128)
        decoded = decoded_complex.real
        decoded_outputs[output_index] = decoded
        ref = ref_outputs[output_index]
        err = np.abs(decoded - ref)
        results[name] = {
            "depth": depth, "stage1_s": stage1_s, "stage2_s": stage2_s,
            "exec_ms_runs": timings, "exec_ms_median": median(timings),
            "reserved_vram_bytes": reserved_vram, "h2d_bytes": info.h2d_bytes, "d2h_bytes": info.d2h_bytes,
            "max_abs_err": float(err.max()), "max_imag": float(np.abs(decoded_complex.imag).max()),
            "rel_l2_err": float(np.linalg.norm(decoded - ref) / max(np.linalg.norm(ref), 1e-12)),
            "original_ckks_tol_pass": bool(np.all(err <= 1e-5 + 1e-4 * np.abs(ref))),
            "evk_count": len(evk_ids), "live_allocations": info.live_allocations,
            "validation_bytes_read": info.validation_bytes_read,
        }

    summary = {
        "export_dir": str(root), "target_toml": str(target_toml), "ring_degree": N,
        "catalog": catalog, "security_profile": security_profile, "functions": results,
        "warmup": warmup, "runs": runs,
        "total_exec_ms_median": sum(item["exec_ms_median"] for item in results.values()),
        "max_reserved_vram_bytes": max(item["reserved_vram_bytes"] for item in results.values()),
        "all_original_ckks_tol_pass": all(item["original_ckks_tol_pass"] for item in results.values()),
        "formal_security": "128-bit-ternary" if security_profile == "128-bit-ternary" else "NOT_MET (test-only)",
    }
    fixture = root / "reference_tensor.npz"
    if fixture.exists():
        summary["tensor_check"] = _tensor_check(fixture, [decoded_outputs[i] for i in range(manifest["total_outputs"])])
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Compile/run an exported hefra-arranger-bridge bundle with real hefra")
    parser.add_argument("--export-dir", required=True, help="Directory containing <name>.py and layout_manifest.json")
    parser.add_argument("--artifact-root", required=True, help="Destination root for Stage 1/2 artifacts")
    parser.add_argument("--mode", choices=("stage1", "cpu", "cuda"), default="stage1")
    parser.add_argument("--catalog", choices=("single", "dual"), default="single")
    parser.add_argument("--security-profile", choices=("128-bit-ternary", "test-only-ternary"), default="128-bit-ternary")
    parser.add_argument("--extra-depth", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--encode-route", choices=("auto", "pt", "coeff", "raw"), default="auto")
    parser.add_argument("--target-toml", type=Path)
    parser.add_argument("--runtime-lib", default=os.environ.get("HEFRA_RUNTIME_LIB"))
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args(argv)
    if args.mode == "cuda":
        if args.target_toml is None:
            parser.error("--mode cuda requires --target-toml")
        summary = run_exported_stage2_cuda(
            args.export_dir,
            args.artifact_root,
            target_toml=args.target_toml,
            runtime_lib=args.runtime_lib,
            catalog=args.catalog,
            security_profile=args.security_profile,
            extra_depth=args.extra_depth,
            seed=args.seed,
            encode_route=args.encode_route,
            warmup=args.warmup,
            runs=args.runs,
        )
    elif args.mode == "cpu":
        summary = run_exported_stage2_cpu(
            args.export_dir,
            args.artifact_root,
            catalog=args.catalog,
            security_profile=args.security_profile,
            extra_depth=args.extra_depth,
            seed=args.seed,
            encode_route=args.encode_route,
        )
    else:
        summary = compile_exported_stage1(
            args.export_dir,
            args.artifact_root,
            catalog=args.catalog,
            security_profile=args.security_profile,
            extra_depth=args.extra_depth,
        )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
