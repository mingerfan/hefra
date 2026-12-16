"""Tier-1 Linux driver compiling and executing exported .py bundles with real hefra Stage 1 / Stage 2."""

from __future__ import annotations

import argparse
from array import array
import ctypes as ct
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
            "lazy_rescale": fn_rec.get("lazy_rescale"),
            "depth": depth,
            "catalog": catalog,
            "security_profile": security_profile,
            "stage1_s": perf_counter() - t0,
            "cache_hit": bool(getattr(artifact, "cache_hit", False)),
            "evk_count": len(artifact.manifest.get("evks", [])),
        }
    return {"export_dir": str(root), "ring_degree": N, "functions": results}


def _check_outputs(client, indices, ports, words, references, decoded_outputs):
    from hefra.stage1.native import scale_from_bits

    vectors = (words,) if len(ports) == 1 else words
    details = []
    error_sq = reference_sq = 0.0
    for index, port, vector in zip(indices, ports, vectors, strict=True):
        output = np.asarray(client.decrypt(
            vector, tuple(port["basis"]), scale_from_bits(port["scale_bits"]), ncomp=port["ncomp"],
        ), dtype=np.complex128)
        ref = references[index]
        if output.shape != ref.shape or not np.isfinite(output).all():
            raise ValueError(f"invalid decryption for output {index}")
        decoded_outputs[index] = output.real
        err = np.abs(output.real - ref)
        norm_err, norm_ref = float(np.linalg.norm(err)), float(np.linalg.norm(ref))
        error_sq += norm_err ** 2
        reference_sq += norm_ref ** 2
        details.append({
            "output_index": index, "words": len(vector), "max_abs_err": float(err.max()),
            "max_imag": float(np.abs(output.imag).max()), "rel_l2_err": norm_err / max(norm_ref, 1e-12),
            "original_ckks_tol_pass": bool(np.all(err <= 1e-5 + 1e-4 * np.abs(ref))),
        })
    return {
        "per_output": details,
        "max_abs_err": max(row["max_abs_err"] for row in details),
        "max_imag": max(row["max_imag"] for row in details),
        "rel_l2_err": error_sq ** 0.5 / max(reference_sq ** 0.5, 1e-12),
        "original_ckks_tol_pass": all(row["original_ckks_tol_pass"] for row in details),
    }


def _invoke_cuda(rt, lib, session, ordinal, vectors, counts, dtype, code):
    """One synchronous invocation. The standalone DSO owns every HOST_VIEW."""
    inputs = (rt._Handle * len(vectors))()
    outputs = (rt._Handle * len(counts))()
    try:
        for i, values in enumerate(vectors):
            view, shape = rt._View(), rt._I64(len(values))
            inputs[i] = lib.hefra_vm_alloc_host_view(dtype, 1, ct.byref(shape), ct.byref(view))
            if not inputs[i]:
                raise RuntimeError(f"hefra_vm_alloc_host_view failed for argument {i}")
            rt._check_view(view, dtype, len(values), len(values) * values.itemsize)
            if not view.is_writable:
                raise RuntimeError("new host view is not writable")
            ct.memmove(view.data, values.buffer_info()[0], view.byte_length)
        args = rt._Args(ref_args=inputs, num_ref_args=len(inputs), ref_rets=outputs, num_ref_rets=len(outputs))
        rt._check(lib.hefra_session_invoke(session, ordinal, ct.byref(args)), "hefra_session_invoke")
        results = tuple(rt._read_result(lib, outputs[i], dtype, code, n) for i, n in enumerate(counts))
        return results[0] if len(results) == 1 else results
    finally:
        for refs in (outputs, inputs):
            for ref in refs:
                if ref:
                    lib.hefra_vm_ref_release(ref)


def _sample(after, before=None):
    def delta(field):
        return getattr(after, field) - (getattr(before, field) if before is not None else 0)

    return (delta("execution_ns") / 1e6, delta("end_to_end_ns") / 1e6, delta("h2d_bytes"), delta("d2h_bytes"))


def _persistent_cuda(bundle_path, ciphertexts, options, warmup, runs):
    from hefra.stage2 import _native_runtime as rt

    path = options["runtime_lib"] or os.environ.get("HEFRA_RUNTIME_LIB")
    if not path:
        raise ValueError("provide runtime_lib or HEFRA_RUNTIME_LIB for the standalone CUDA runtime")
    lib = rt._library(str(Path(path).expanduser().resolve(strict=True)))
    fmt, pin = options["residue_format"], options["bundle_sha256"]
    opts = rt._options(pin, options["allowlist"])
    opts.enabled_features = rt.wire.features(fmt)
    opts.force_plan_id = rt.wire.PLAN
    bundle = bundle_path.read_bytes()
    ordinal, roots, ranks, transport, nargs, degree, spans = rt._attach_mounts(
        opts, lib, bundle, pin, fmt, options["mounts"], options["param_store_dir"], backend="cuda",
    )
    if ranks != 1 or degree not in (None, options["poly_degree"]):
        raise ValueError("persistent mode requires a matching single-device CUDA plan")
    dtype, code = rt._RESIDUES[fmt]
    width = array(code).itemsize
    words = options["output_words"]
    counts = (words,) if isinstance(words, int) else words
    if spans and tuple(n * width for n in counts) != spans:
        raise ValueError("output sizes differ from the CUDA plan")
    vectors = [array(code, values) for values in ciphertexts]
    if not spans and len(counts) == 1 and nargs == len(vectors) + 1:
        # Legacy download_like may take a separate result shape template.
        vectors.append(array(code, [0]) * counts[0])
    if (not spans and len(counts) != 1) or nargs != len(vectors) or max(nargs, len(counts)) > 64:
        raise ValueError("invalid HOST_VIEW signature")
    if max((*counts, *(len(v) for v in vectors))) * width > 64 << 20:
        raise ValueError("HOST_VIEW exceeds 64 MiB")

    samples = []
    with rt._session(lib, bundle, opts) as session:
        try:
            rt._check_reservations(rt._inspect(lib, session), roots, ranks, transport)
            for i in range(warmup + runs):
                before = rt._inspect(lib, session)
                result = _invoke_cuda(rt, lib, session, ordinal, vectors, counts, dtype, code)
                after = rt._inspect(lib, session)
                rt._check_reservations(after, roots, ranks, transport)
                if i >= warmup:
                    samples.append(_sample(after, before))
        finally:
            rt._check(lib.hefra_session_close(session), "hefra_session_close")
            closed = rt._inspect(lib, session)
            rt._check_reservations(closed, roots, ranks, transport, closed=True)
    return result, closed, samples


def _check_closed(info):
    if info.live_allocations or info.current_vram_bytes or info.validation_bytes_read:
        raise RuntimeError(
            f"live_allocations={info.live_allocations}, current_vram_bytes={info.current_vram_bytes}, "
            f"validation_bytes_read={info.validation_bytes_read}"
        )


def _measure_cuda(path, inputs, options, session_mode, warmup, runs):
    from hefra.stage2._native_runtime import run_cuda_bundle

    if session_mode == "persistent":
        words, info, samples = _persistent_cuda(path, inputs, options, warmup, runs)
        _check_closed(info)
        reserved = info.reserved_vram_bytes
    else:
        samples = []
        reserved = 0
        for i in range(warmup + runs):
            words, info = run_cuda_bundle(path, *inputs, **options)
            _check_closed(info)
            reserved = max(reserved, info.reserved_vram_bytes)
            if i >= warmup:
                samples.append(_sample(info))
    execution, total, h2d, d2h = map(list, zip(*samples, strict=True))
    return words, info, {
        "exec_ms_runs": total, "exec_ms_median": median(total),
        "steady_exec_ms_runs": execution, "steady_exec_ms_median": median(execution),
        "steady_end_to_end_ms_runs": total, "steady_end_to_end_ms_median": median(total),
        "reserved_vram_bytes": reserved, "h2d_bytes": h2d[-1], "d2h_bytes": d2h[-1],
        "h2d_bytes_runs": h2d, "d2h_bytes_runs": d2h,
    }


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

    return _run_stage2(
        export_dir, artifact_root, catalog, security_profile, extra_depth, seed, encode_route,
        backend="cpu",
    )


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
    session_mode: str = "reopen",
) -> dict:
    """Compile CUDA plans and compare decrypted single-card outputs with their slot references."""
    if session_mode not in ("reopen", "persistent"):
        raise ValueError("session_mode must be 'reopen' or 'persistent'")
    if sys.platform != "linux":
        raise RuntimeError("Real hefra Stage 2 CUDA requires Linux.")
    if warmup < 0 or runs < 1:
        raise ValueError("warmup must be nonnegative and runs must be positive")
    return _run_stage2(
        export_dir, artifact_root, catalog, security_profile, extra_depth, seed, encode_route,
        backend="cuda", target_toml=target_toml, runtime_lib=runtime_lib, session_mode=session_mode,
        warmup=warmup, runs=runs,
    )


def _run_stage2(export_dir, artifact_root, catalog, security_profile, extra_depth, seed, encode_route,
                *, backend, target_toml=None, runtime_lib=None, session_mode=None, warmup=0, runs=1):
    from benchmarks._ckks_client import CkksClient, context_spec_dict
    from benchmarks._native_dsl_engine import make_benchmark_context
    from benchmarks._single_track_driver import CPU_BUILTINS, FORMATS
    from hefra.stage1.native import compile_stage1, scale_from_bits
    from hefra.stage2._native_runtime import CUDA_ASYNC_BUILTINS, run_cpu_bundle
    from hefra.stage2.native import compile_stage2
    from .sim_hefra import evaluate_exported_module

    query = None
    if backend == "cuda":
        from hefra.hw import load_query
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
        fn_root = out_root / name
        s1_dir = fn_root / "s1"
        bundle_path = fn_root / "model.hefra"
        store_dir = fn_root / "params"
        depth = max(1, int(fn_rec["max_depth"]) + int(extra_depth))
        ctx, profile = make_benchmark_context(N, depth, catalog=catalog, security_profile=security_profile)

        t0 = perf_counter()
        artifact = compile_stage1(getattr(mod, name), s1_dir, context=ctx, profile=profile)
        stage1_s = perf_counter() - t0
        # Each CKKS rescale lowers to one RNS operation per ciphertext component.
        rescale_components = None
        if getattr(artifact, "module", None) is not None:
            function, = artifact.module.body.operations
            rescale_components = sum(
                op.operation.name in ("rns.rescale_last", "rns.rescale_basis")
                for op in function.regions[0].blocks[0].operations
            )
        client = CkksClient(context_spec_dict(artifact.context), fmt, seed=seed)
        evks = artifact.manifest["evks"]
        evk_dir = out_root / "evk_cache" if backend == "cuda" else fn_root / "evk"
        workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
        evk_ids, mounts = client.provision_evks(evks, evk_dir, workers=workers)
        t0 = perf_counter()
        compile_stage2(
            s1_dir, bundle_path, backend=backend, hw_query=query, residue_format=fmt,
            encode_route=encode_route, evk_content_ids=evk_ids, param_store_dir=store_dir,
        )
        stage2_s = perf_counter() - t0

        interface = artifact.manifest["interface"]
        in_ports, out_ports = interface["inputs"], interface["outputs"]
        ct_inputs = [
            client.encrypt(inputs[idx], tuple(port["basis"]), scale_from_bits(port["scale_bits"]), nonce=nonce)
            for nonce, (idx, port) in enumerate(zip(fn_rec["input_indices"], in_ports, strict=True))
        ]
        counts = [N * p["ncomp"] * len(p["basis"]) for p in out_ports]
        output_words = counts[0] if len(counts) == 1 else tuple(counts)
        options = dict(
            bundle_sha256=sha256(bundle_path.read_bytes()).digest(), residue_format=fmt, mounts=mounts,
            output_words=output_words, param_store_dir=store_dir,
        )
        if backend == "cuda":
            options.update(runtime_lib=runtime_lib, allowlist=CUDA_ASYNC_BUILTINS,
                           ncomp_in=in_ports[0]["ncomp"], ncomp_out=out_ports[0]["ncomp"], poly_degree=N)
            words, info, timing = _measure_cuda(bundle_path, ct_inputs, options, session_mode, warmup, runs)
        else:
            words, _, info = run_cpu_bundle(bundle_path, *ct_inputs, allowlist=CPU_BUILTINS, **options)
            _check_closed(info)
            timing = {"exec_ms": info.end_to_end_ns / 1e6, "execution_ms": info.execution_ns / 1e6}

        results[name] = {
            "depth": depth, "stage1_s": stage1_s, "stage2_s": stage2_s, "evk_count": len(evk_ids),
            "lazy_rescale": fn_rec.get("lazy_rescale"), "rns_rescale_components": rescale_components,
            "source_ops": fn_rec["op_count"], "live_allocations": info.live_allocations,
            "current_vram_bytes": info.current_vram_bytes, "validation_bytes_read": info.validation_bytes_read,
            **timing,
            **_check_outputs(client, fn_rec["output_indices"], out_ports, words, ref_outputs, decoded_outputs),
        }

    summary = {
        "export_dir": str(root), "ring_degree": N, "backend": backend, "residue_format": fmt,
        "catalog": catalog, "security_profile": security_profile, "functions": results,
        "encode_route": encode_route, "extra_depth": extra_depth, "seed": seed,
        "all_original_ckks_tol_pass": all(item["original_ckks_tol_pass"] for item in results.values()),
        "formal_security": "128-bit-ternary" if security_profile == "128-bit-ternary" else "NOT_MET (test-only)",
    }
    if backend == "cuda":
        summary.update(
            target_toml=str(target_toml), session_mode=session_mode, warmup=warmup, runs=runs,
            total_exec_ms_median=sum(item["exec_ms_median"] for item in results.values()),
            max_reserved_vram_bytes=max(item["reserved_vram_bytes"] for item in results.values()),
        )
    fixture = root / "reference_tensor.npz"
    if fixture.exists():
        summary["tensor_check"] = _tensor_check(fixture, [decoded_outputs[i] for i in range(manifest["total_outputs"])])
        summary["tensor_rel_l2_vs_exact"] = summary["tensor_check"]["tensor_rel_l2_vs_exact"]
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
    parser.add_argument("--session-mode", choices=("reopen", "persistent"), default=None)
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
            **({"session_mode": args.session_mode} if args.session_mode is not None else {}),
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
