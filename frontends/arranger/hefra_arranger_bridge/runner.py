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

from .input_contract import actual_interval, endpoints, input_contracts, validate_slots


DEFAULT_CUDA_AUTO_DRIVER_RESERVE_BYTES = 12 << 30


def effective_parameter_budget_bytes(backend, parameter_residency, parameter_budget_bytes, target_toml):
    """Reserve context space only for implicit CUDA auto placement."""
    if backend != "cuda" or parameter_residency != "auto" or parameter_budget_bytes is not None:
        return parameter_budget_bytes
    if target_toml is None:
        return None
    import tomllib

    try:
        with Path(target_toml).open("rb") as stream:
            target = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError):
        # The normal target loader owns validation of missing or malformed targets.
        return None
    devices = target.get("devices", [target])
    sizes = [d.get("limits", {}).get("memory_bytes", d.get("memory_bytes"))
             for d in devices if isinstance(d, dict) and d.get("backend", "cuda") == "cuda"]
    sizes = [n for n in sizes if type(n) is int and n > 0]
    if not sizes:
        return None
    available = min(sizes) - DEFAULT_CUDA_AUTO_DRIVER_RESERVE_BYTES
    if available <= 0:
        raise ValueError("CUDA target has no parameter space after the driver reserve")
    return available


def _require_bool_allow_research(allow_research) -> bool:
    if type(allow_research) is not bool:
        raise TypeError(
            f"allow_research must be a bool (True or False), got {type(allow_research).__name__}: {allow_research!r}"
        )
    return allow_research


def _load_exported_module(export_dir: Path):
    from .sim_hefra import load_source_module

    manifest = json.loads((export_dir / "layout_manifest.json").read_text(encoding="utf-8"))
    module_path = export_dir / manifest["module_file"]
    mod = load_source_module("_hefra_exported_module", module_path)
    return mod, manifest


def _validate_input_bound(inputs: list[np.ndarray], indices, declared_bounds) -> list[float]:
    return [validate_slots(f"x{idx}", inputs[idx], bound)
            for idx, bound in zip(indices, declared_bounds, strict=True)]


def _checked_input_report(inputs, indices, manifest, interface):
    """Intersect the export contract with Stage 1's position-indexed bound records."""
    ports = interface["inputs"]
    # Native artifacts keep input_bounds alongside inputs. Older ports may
    # expose max_abs_bound directly on the input record.
    records = interface.get("input_bounds", [{} for _ in ports])
    bounds = manifest.get("input_bounds") or {}
    effective = []
    for idx, port, record in zip(indices, ports, records, strict=True):
        declared = bounds.get(f"x{idx}", manifest.get("input_bound"))
        limits = [v for v in (declared, port.get("max_abs_bound"), port.get("real_interval"),
                              record.get("max_abs_bound"), record.get("real_interval")) if v is not None]
        if any(isinstance(v, (tuple, list)) for v in limits):
            ranges = [endpoints(v) for v in limits]
            lo, hi = max(a for a, _ in ranges), min(b for _, b in ranges)
            if lo > hi:
                raise ValueError(f"Input x{idx} has disjoint export and Stage 1 intervals")
            effective.append([lo, hi])
        else:
            effective.append(min(limits, default=None))
    return {
        "input_max_abs": _validate_input_bound(inputs, indices, effective),
        "input_actual_intervals": [actual_interval(inputs[i]) for i in indices],
        "declared_input_bounds": effective,
        "input_bounds_pass": True,
    }


def _load_inputs(export_dir, slots, total_inputs, seed, *, input_bound: float | None = None,
                 input_intervals=None, input_bounds=None):
    contracts = input_contracts(total_inputs, input_bound, input_intervals=input_intervals, input_bounds=input_bounds)
    path = Path(export_dir) / "inputs.npz"
    if not path.exists():
        rng = np.random.default_rng(seed)
        inputs = []
        for bound in contracts.values():
            if isinstance(bound, list):
                lo, hi = bound
            else:
                limit = 0.5 if bound is None else min(0.5, bound)
                lo, hi = -limit, limit
            inputs.append(rng.uniform(lo, hi, size=slots))
        return inputs

    keys = [f"x{i}" for i in range(total_inputs)]
    with np.load(path, allow_pickle=False) as fixture:
        if len(fixture.files) != total_inputs or set(fixture.files) != set(keys):
            raise ValueError(f"{path}: expected exactly {total_inputs} inputs named x0 through x{total_inputs - 1}")
        inputs = [fixture[key] for key in keys]
    for key, vec in zip(keys, inputs, strict=True):
        if vec.shape != (slots,) or vec.dtype != np.float64 or not np.isfinite(vec).all():
            raise ValueError(f"{path}: {key} must be a finite float64 vector of shape ({slots},)")
        validate_slots(f"{path}: {key}", vec, contracts[key], label="input_bound")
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


def _named_tensor_checks(path, outputs, references):
    """Recover differently shaped tensors from the flat list of ciphertext pages."""
    decoded, simulated = np.concatenate(outputs), np.concatenate(references)
    checks = {}
    with np.load(path, allow_pickle=False) as data:
        for name in data.files:
            if name.endswith("_indices"):
                continue
            idx, exact = data[name + "_indices"], data[name]
            if (idx.shape != exact.shape or idx.dtype.kind not in "iu" or not idx.size
                    or idx.min() < 0 or idx.max() >= decoded.size or not np.isfinite(exact).all()):
                raise ValueError(f"invalid {name} reference or slot indices")
            y, approx = decoded[idx], simulated[idx]
            err = np.abs(y - approx)
            checks[name] = dict(shape=list(y.shape), max_abs_err_vs_approx=float(err.max()),
                                original_ckks_tol_pass=bool(np.all(err <= 1e-5 + 1e-4 * np.abs(approx))),
                                max_abs_err_vs_model=float(np.max(np.abs(y - exact))),
                                rel_l2_vs_model=float(np.linalg.norm(y - exact) / max(np.linalg.norm(exact), 1e-12)))
    return checks


def _reported_bootstrap_template(artifact, fallback: str | None) -> str | None:
    """Extract the concrete Stage 1 bootstrap template from the manifest when present."""
    manifest = getattr(artifact, "manifest", None) or {}
    for entry in manifest.get("passes", ()):
        if isinstance(entry, dict) and entry.get("name") == "bootstrap-search-v1":
            opts = entry.get("options") or {}
            for key in ("plans", "candidates"):
                items = opts.get(key) or ()
                if items and isinstance(items[0], dict):
                    tpl = items[0].get("template")
                    if tpl is None and isinstance(items[0].get("proposal"), dict):
                        tpl = items[0]["proposal"].get("template")
                    if tpl:
                        return str(tpl)
    return fallback


def _resolve_stage1_context_and_options(
    *,
    N: int,
    fn_rec: dict,
    catalog: str,
    security_profile: str,
    extra_depth: int,
    bootstrap_mode: str | None = None,
    bootstrap_passes=None,
    evk_storage: str | None = None,
    region_candidates=None,
    allow_research: bool = False,
    stage1_cache_dir: str | Path | None = None,
) -> tuple[object, object, dict, bool, str | None, str | None]:
    """Build Stage 1 CryptoContext, Profile, and compile_stage1 keyword options."""
    from benchmarks._native_dsl_engine import make_benchmark_context

    allow_research = _require_bool_allow_research(allow_research)
    has_boot = bool(fn_rec.get("bootstrap_count", 0) > 0)
    eff_boot_mode = bootstrap_mode
    if eff_boot_mode is None and has_boot:
        eff_boot_mode = "q43_real_k17"
    if eff_boot_mode is not None and allow_research is not True:
        raise ValueError(
            f"Bootstrap mode {eff_boot_mode!r} uses research Q43 parameters and requires explicit "
            "allow_research=True (or --allow-research on the CLI)."
        )
    eff_research = allow_research is True
    s1_opts: dict = {}
    if stage1_cache_dir is not None:
        s1_opts["cache_dir"] = Path(stage1_cache_dir)

    if eff_boot_mode is not None:
        if N != 65536:
            raise ValueError(f"hefra Q43 native bootstrap requires ring_degree=65536, got {N}")
        from hefra.stage1.native import Profile
        selected_template: str | None = None
        if eff_boot_mode == "q43_real_k12":
            if bootstrap_passes is None:
                raise ValueError(
                    "bootstrap_mode='q43_real_k12' cannot use the built-in TripleDouble path because "
                    "Stage 1 selects 's2c_q43_real_k17' when bootstrap_passes is omitted. "
                    "Pass explicit bootstrap_passes=['bench-ckks-bootstrap-s2c-real{k=12}'] "
                    "(requires the hefra.bench.ckks_bootstrap extension) or use bootstrap_mode='q43_real_k17'."
                )
            passes_list = list(bootstrap_passes)
            if not any("k=12" in str(p) for p in passes_list):
                raise ValueError(
                    f"bootstrap_mode='q43_real_k12' requires a k=12 bootstrap pass, got {passes_list!r}"
                )
            from benchmarks.ckks_bootstrap import wide
            from hefra.bench import ckks_bootstrap
            ckks_bootstrap.register_passes()
            ctx = wide.context("q43p11")
            s1_opts["bootstrap_passes"] = passes_list
            if region_candidates is not None:
                s1_opts["region_candidates"] = list(region_candidates)
            selected_template = "s2c_q43_real_k12"
        elif eff_boot_mode == "q43_real_k17":
            from benchmarks.ckks_bootstrap import wide
            ctx = wide.context("q43p11")
            if bootstrap_passes is not None:
                from hefra.bench import ckks_bootstrap
                ckks_bootstrap.register_passes()
                s1_opts["bootstrap_passes"] = list(bootstrap_passes)
                if region_candidates is not None:
                    s1_opts["region_candidates"] = list(region_candidates)
            else:
                # Built-in s2c_q43_real_k17 with 3-layer C2S Double Hoisting requires no external bench extension.
                if region_candidates is not None:
                    s1_opts["region_candidates"] = list(region_candidates)
                else:
                    from benchmarks.ckks_bootstrap.c2s_layer0_double_region import TripleDouble
                    s1_opts["region_candidates"] = [TripleDouble()]
            selected_template = "s2c_q43_real_k17"
        elif eff_boot_mode == "resnet20_q43_real_k17":
            from benchmarks.resnet20_native import segments
            segments.register()
            ctx = segments.context()
            s1_opts["bootstrap_passes"] = list(bootstrap_passes) if bootstrap_passes is not None else [segments.PASS]
            if region_candidates is not None:
                s1_opts["region_candidates"] = list(region_candidates)
            selected_template = "s2c_q43_real_k17"
        else:
            raise ValueError(f"Unsupported bootstrap_mode={eff_boot_mode!r}")
        if fn_rec.get("q43_bootstrap_aligned"):
            q_info = fn_rec.get("q43_alignment") or {}
            from .q43_align import Q43_SCALE_MODES
            mode = q_info.get("q43_scale_mode", "ladder32")
            if mode not in Q43_SCALE_MODES:
                raise ValueError(f"unknown q43_scale_mode={mode!r}")
            drift = Q43_SCALE_MODES[mode]
            if float(q_info.get("drift_band", drift)) != drift:
                raise ValueError(f"{mode} requires drift_band={drift}")
            profile = Profile(bottom_scale=float(2**40), drift_band=drift, E_max=1e-8)
        else:
            profile = Profile(E_max=1e-8)
        s1_opts["evk_storage"] = "compact" if evk_storage is None else evk_storage
        s1_opts["allow_research"] = True
        return ctx, profile, s1_opts, True, eff_boot_mode, selected_template

    depth = max(1, int(fn_rec["max_depth"]) + int(extra_depth))
    ctx, profile = make_benchmark_context(
        N, depth, catalog=catalog, security_profile=security_profile,
    )
    if evk_storage is not None:
        s1_opts["evk_storage"] = evk_storage
    if region_candidates is not None:
        s1_opts["region_candidates"] = list(region_candidates)
    if eff_research:
        s1_opts["allow_research"] = True
    return ctx, profile, s1_opts, eff_research, None, None


def _formal_security(security_profile, research):
    if research:
        return "NOT_MET (research bootstrap)"
    return "128-bit-ternary" if security_profile == "128-bit-ternary" else "NOT_MET (test-only)"


def compile_exported_stage1(
    export_dir: str | Path,
    artifact_root: str | Path,
    *,
    catalog: str = "single",
    security_profile: str = "128-bit-ternary",
    extra_depth: int = 1,
    bootstrap_mode: str | None = None,
    bootstrap_passes=None,
    evk_storage: str | None = None,
    region_candidates=None,
    allow_research: bool = False,
    stage1_cache_dir: str | Path | None = None,
) -> dict:
    """Compile every @fhe_func in export_dir via real hefra.stage1.native.compile_stage1."""
    _require_bool_allow_research(allow_research)
    if sys.platform != "linux":
        raise RuntimeError(
            "Real hefra Stage 1/2 native binaries target Linux (ELF / libHefraPythonCAPI.so); "
            "run Tier 1 on Linux/A800 or use sim_hefra for Tier 0 verification on macOS."
        )
    from hefra.stage1.native import compile_stage1

    root = Path(export_dir)
    out_root = Path(artifact_root)
    mod, manifest = _load_exported_module(root)
    N = manifest["ring_degree"]
    results = {}
    for fn_rec in manifest["functions"]:
        fn_name = fn_rec["name"]
        fn_obj = getattr(mod, fn_name)
        depth = max(1, int(fn_rec["max_depth"]) + int(extra_depth))
        ctx, profile, s1_opts, eff_research, eff_boot_mode, selected_template = _resolve_stage1_context_and_options(
            N=N, fn_rec=fn_rec, catalog=catalog, security_profile=security_profile,
            extra_depth=extra_depth, bootstrap_mode=bootstrap_mode,
            bootstrap_passes=bootstrap_passes, evk_storage=evk_storage,
            region_candidates=region_candidates, allow_research=allow_research,
            stage1_cache_dir=stage1_cache_dir,
        )
        dest = out_root / fn_name
        t0 = perf_counter()
        artifact = compile_stage1(fn_obj, dest, context=ctx, profile=profile, **s1_opts)
        results[fn_name] = {
            "artifact_root": str(artifact.root),
            "lazy_rescale": fn_rec.get("lazy_rescale"),
            "depth": depth,
            "catalog": catalog,
            "security_profile": security_profile,
            "formal_security": _formal_security(security_profile, eff_research),
            "bootstrap_mode": eff_boot_mode,
            "q43_scale_mode": (fn_rec.get("q43_alignment") or {}).get("q43_scale_mode"),
            "q43_drift_band": (fn_rec.get("q43_alignment") or {}).get("drift_band"),
            "bootstrap_template": _reported_bootstrap_template(artifact, selected_template),
            "allow_research": eff_research,
            "evk_storage": s1_opts.get("evk_storage"),
            "stage1_s": perf_counter() - t0,
            "cache_hit": bool(getattr(artifact, "cache_hit", False)),
            "evk_count": len(artifact.manifest.get("evks", [])),
            "numerical_status": artifact.manifest.get("numerical_status"),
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
    opts.enabled_features = rt.wire.features(fmt, research=bool(options.get("allow_research", False)))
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
    measured_outputs = []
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
                    measured_outputs.append(result)
        finally:
            rt._check(lib.hefra_session_close(session), "hefra_session_close")
            closed = rt._inspect(lib, session)
            rt._check_reservations(closed, roots, ranks, transport, closed=True)
    return measured_outputs, closed, samples


def _check_closed(info):
    if info.live_allocations or info.current_vram_bytes or info.validation_bytes_read:
        raise RuntimeError(
            f"live_allocations={info.live_allocations}, current_vram_bytes={info.current_vram_bytes}, "
            f"validation_bytes_read={info.validation_bytes_read}"
        )


def _measure_cuda(path, inputs, options, session_mode, warmup, runs):
    from hefra.stage2._native_runtime import run_cuda_bundle

    if session_mode == "persistent":
        measured_outputs, info, samples = _persistent_cuda(path, inputs, options, warmup, runs)
        _check_closed(info)
        reserved = info.reserved_vram_bytes
    else:
        samples = []
        measured_outputs = []
        reserved = 0
        for i in range(warmup + runs):
            words, info = run_cuda_bundle(path, *inputs, **options)
            _check_closed(info)
            reserved = max(reserved, info.reserved_vram_bytes)
            if i >= warmup:
                samples.append(_sample(info))
                measured_outputs.append(words)
    execution, total, h2d, d2h = map(list, zip(*samples, strict=True))
    return measured_outputs, info, {
        "exec_ms_runs": total, "exec_ms_median": median(total),
        "steady_exec_ms_runs": execution, "steady_exec_ms_median": median(execution),
        "steady_end_to_end_ms_runs": total, "steady_end_to_end_ms_median": median(total),
        "reserved_vram_bytes": reserved, "h2d_bytes": h2d[-1], "d2h_bytes": d2h[-1],
        "h2d_bytes_runs": h2d, "d2h_bytes_runs": d2h,
    }


def _check_measured_runs(client, indices, ports, runs_words, references, decoded_runs):
    """Verify every measured invocation outside the timing window and aggregate worst-case metrics."""
    if not runs_words:
        raise ValueError("expected at least one measured output run")
    run_details = []
    for run_idx, words in enumerate(runs_words):
        check = _check_outputs(client, indices, ports, words, references, decoded_runs[run_idx])
        run_details.append(check)
    per_output = []
    for pos in range(len(run_details[0]["per_output"])):
        rows = [check["per_output"][pos] for check in run_details]
        per_output.append({
            "output_index": rows[0]["output_index"],
            "words": rows[0]["words"],
            "max_abs_err": max(r["max_abs_err"] for r in rows),
            "max_imag": max(r["max_imag"] for r in rows),
            "rel_l2_err": max(r["rel_l2_err"] for r in rows),
            "original_ckks_tol_pass": all(r["original_ckks_tol_pass"] for r in rows),
        })
    all_runs_pass = all(c["original_ckks_tol_pass"] for c in run_details)
    return {
        "verification_scope": "all_measured_runs",
        "runs_verified": len(run_details),
        "all_runs_original_ckks_tol_pass": all_runs_pass,
        "per_run_checks": [
            {
                "run_index": idx,
                "max_abs_err": c["max_abs_err"],
                "max_imag": c["max_imag"],
                "rel_l2_err": c["rel_l2_err"],
                "original_ckks_tol_pass": c["original_ckks_tol_pass"],
            }
            for idx, c in enumerate(run_details)
        ],
        "per_output": per_output,
        "max_abs_err": max(c["max_abs_err"] for c in run_details),
        "max_imag": max(c["max_imag"] for c in run_details),
        "rel_l2_err": max(c["rel_l2_err"] for c in run_details),
        "original_ckks_tol_pass": all_runs_pass,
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
    bootstrap_mode: str | None = None,
    bootstrap_passes=None,
    evk_storage: str | None = None,
    region_candidates=None,
    allow_research: bool = False,
    stage1_cache_dir: str | Path | None = None,
) -> dict:
    """Compile Stage 1 + Stage 2 CPU ELF and run real CKKS encrypt/execute/decrypt parity vs sim_hefra."""
    _require_bool_allow_research(allow_research)
    if sys.platform != "linux":
        raise RuntimeError("Real hefra Stage 2 CPU ELF requires Linux x86_64/aarch64.")

    return _run_stage2(
        export_dir, artifact_root, catalog, security_profile, extra_depth, seed, encode_route,
        backend="cpu", bootstrap_mode=bootstrap_mode, bootstrap_passes=bootstrap_passes,
        evk_storage=evk_storage, region_candidates=region_candidates,
        allow_research=allow_research, stage1_cache_dir=stage1_cache_dir,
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
    bootstrap_mode: str | None = None,
    bootstrap_passes=None,
    evk_storage: str | None = None,
    region_candidates=None,
    allow_research: bool = False,
    parameter_residency: str = "streaming",
    parameter_budget_bytes: int | None = None,
    pack_slabs: bool | None = None,
    async_queues: bool | None = None,
    stage2_fusions: dict | None = None,
    stage1_cache_dir: str | Path | None = None,
    stage2_cache_dir: str | Path | None = None,
) -> dict:
    """Compile CUDA plans and compare decrypted single-card outputs with their slot references."""
    _require_bool_allow_research(allow_research)
    if session_mode not in ("reopen", "persistent"):
        raise ValueError("session_mode must be 'reopen' or 'persistent'")
    if parameter_residency not in ("streaming", "resident", "auto"):
        raise ValueError("parameter_residency must be 'streaming', 'resident', or 'auto'")
    if sys.platform != "linux":
        raise RuntimeError("Real hefra Stage 2 CUDA requires Linux.")
    if warmup < 0 or runs < 1:
        raise ValueError("warmup must be nonnegative and runs must be positive")
    return _run_stage2(
        export_dir, artifact_root, catalog, security_profile, extra_depth, seed, encode_route,
        backend="cuda", target_toml=target_toml, runtime_lib=runtime_lib, session_mode=session_mode,
        warmup=warmup, runs=runs, bootstrap_mode=bootstrap_mode, bootstrap_passes=bootstrap_passes,
        evk_storage=evk_storage, region_candidates=region_candidates, allow_research=allow_research,
        parameter_residency=parameter_residency, parameter_budget_bytes=parameter_budget_bytes,
        pack_slabs=pack_slabs, async_queues=async_queues, stage2_fusions=stage2_fusions,
        stage1_cache_dir=stage1_cache_dir, stage2_cache_dir=stage2_cache_dir,
    )


def _run_stage2(export_dir, artifact_root, catalog, security_profile, extra_depth, seed, encode_route,
                *, backend, target_toml=None, runtime_lib=None, session_mode=None, warmup=0, runs=1,
                bootstrap_mode=None, bootstrap_passes=None, evk_storage=None, region_candidates=None,
                allow_research=False, parameter_residency="streaming", parameter_budget_bytes=None,
                pack_slabs=None, async_queues=None, stage2_fusions=None,
                stage1_cache_dir=None, stage2_cache_dir=None):
    from benchmarks._ckks_client import CkksClient, context_spec_dict
    from benchmarks._single_track_driver import CPU_BUILTINS, FORMATS
    from hefra.stage1.native import compile_stage1, scale_from_bits
    from hefra.stage2._native_runtime import CUDA_ASYNC_BUILTINS, run_cpu_bundle
    from hefra.stage2.native import compile_stage2
    from .sim_hefra import evaluate_exported_module

    allow_research = _require_bool_allow_research(allow_research)
    query = None
    parameter_budget_bytes = effective_parameter_budget_bytes(
        backend, parameter_residency, parameter_budget_bytes, target_toml)
    if backend == "cuda":
        from hefra.hw import load_query
        query = load_query(Path(target_toml))
    root = Path(export_dir)
    out_root = Path(artifact_root)
    mod, manifest = _load_exported_module(root)
    N = manifest["ring_degree"]
    fmt = FORMATS[catalog]
    manifest_bound = manifest.get("input_bound")
    bounds = manifest.get("input_bounds")
    inputs = _load_inputs(root, manifest["slots"], manifest["total_inputs"], seed + 17,
                          input_bound=manifest_bound, input_bounds=bounds)
    if len(manifest["functions"]) == 1 and manifest["functions"][0]["op_count"] >= 8192:
        from .audit import load_liveness_simulator
        from .exporter import ExportBundle
        bundle = ExportBundle(root, root / manifest["module_file"], root / "weights",
                              root / "layout_manifest.json", manifest)
        ref_outputs, _ = load_liveness_simulator(bundle).evaluate(inputs)
    else:
        ref_outputs, _ = evaluate_exported_module(root, inputs)

    results = {}
    measured_count = runs if backend == "cuda" else 1
    decoded_runs = [{} for _ in range(measured_count)]
    any_research = bool(allow_research)
    for fn_rec in manifest["functions"]:
        name = fn_rec["name"]
        fn_root = out_root / name
        s1_dir = fn_root / "s1"
        bundle_path = fn_root / "model.hefra"
        store_dir = fn_root / "params"
        depth = max(1, int(fn_rec["max_depth"]) + int(extra_depth))
        ctx, profile, s1_opts, eff_research, eff_boot_mode, selected_template = _resolve_stage1_context_and_options(
            N=N, fn_rec=fn_rec, catalog=catalog, security_profile=security_profile,
            extra_depth=extra_depth, bootstrap_mode=bootstrap_mode,
            bootstrap_passes=bootstrap_passes, evk_storage=evk_storage,
            region_candidates=region_candidates, allow_research=allow_research,
            stage1_cache_dir=stage1_cache_dir,
        )
        any_research = any_research or eff_research

        t0 = perf_counter()
        artifact = compile_stage1(getattr(mod, name), s1_dir, context=ctx, profile=profile, **s1_opts)
        stage1_s = perf_counter() - t0
        interface = artifact.manifest["interface"]
        input_report = _checked_input_report(inputs, fn_rec["input_indices"], manifest, interface)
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
        s2_opts = dict(
            backend=backend, hw_query=query, residue_format=fmt,
            encode_route=encode_route, evk_content_ids=evk_ids, param_store_dir=store_dir,
        )
        if eff_research:
            s2_opts["allow_research"] = True
        if backend == "cuda":
            if parameter_residency != "streaming":
                s2_opts["parameter_residency"] = parameter_residency
            if parameter_budget_bytes is not None:
                s2_opts["parameter_budget_bytes"] = int(parameter_budget_bytes)
            if pack_slabs is not None:
                s2_opts["pack_slabs"] = bool(pack_slabs)
            if async_queues is not None:
                s2_opts["async_queues"] = bool(async_queues)
            if stage2_fusions is not None:
                s2_opts["stage2_fusions"] = dict(stage2_fusions)
            if stage2_cache_dir is not None:
                s2_opts["cache_dir"] = Path(stage2_cache_dir)
        t0 = perf_counter()
        compile_stage2(s1_dir, bundle_path, **s2_opts)
        stage2_s = perf_counter() - t0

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
        if eff_research:
            options["allow_research"] = True
        if backend == "cuda":
            options.update(runtime_lib=runtime_lib, allowlist=CUDA_ASYNC_BUILTINS,
                           ncomp_in=in_ports[0]["ncomp"], ncomp_out=out_ports[0]["ncomp"], poly_degree=N)
            runs_words, info, timing = _measure_cuda(bundle_path, ct_inputs, options, session_mode, warmup, runs)
        else:
            words, _, info = run_cpu_bundle(bundle_path, *ct_inputs, allowlist=CPU_BUILTINS, **options)
            _check_closed(info)
            runs_words = [words]
            timing = {"exec_ms": info.end_to_end_ns / 1e6, "execution_ms": info.execution_ns / 1e6}

        results[name] = {
            "depth": depth, "stage1_s": stage1_s, "stage2_s": stage2_s, "evk_count": len(evk_ids),
            "lazy_rescale": fn_rec.get("lazy_rescale"), "rns_rescale_components": rescale_components,
            "bootstrap_count": fn_rec.get("bootstrap_count", 0),
            "bootstrap_mode": eff_boot_mode,
            "q43_scale_mode": (fn_rec.get("q43_alignment") or {}).get("q43_scale_mode"),
            "q43_drift_band": (fn_rec.get("q43_alignment") or {}).get("drift_band"),
            "bootstrap_template": _reported_bootstrap_template(artifact, selected_template),
            "allow_research": eff_research,
            "evk_storage": s1_opts.get("evk_storage"),
            "parameter_residency": parameter_residency if backend == "cuda" else "streaming",
            "effective_parameter_budget_bytes": parameter_budget_bytes,
            "numerical_status": artifact.manifest.get("numerical_status"),
            "pack_slabs": pack_slabs if backend == "cuda" else None,
            "async_queues": async_queues if backend == "cuda" else None,
            "source_ops": fn_rec["op_count"], "live_allocations": info.live_allocations,
            "current_vram_bytes": info.current_vram_bytes, "validation_bytes_read": info.validation_bytes_read,
            **input_report,
            **timing,
            **_check_measured_runs(client, fn_rec["output_indices"], out_ports, runs_words, ref_outputs, decoded_runs),
        }

    zero_leaks_pass = all(
        item["live_allocations"] == 0 and item["current_vram_bytes"] == 0 and item["validation_bytes_read"] == 0
        for item in results.values()
    )
    summary = {
        "export_dir": str(root), "ring_degree": N, "backend": backend, "residue_format": fmt,
        "catalog": catalog, "security_profile": security_profile, "functions": results,
        "encode_route": encode_route, "extra_depth": extra_depth, "seed": seed,
        "bootstrap_mode": bootstrap_mode, "allow_research": any_research,
        "input_actual_intervals": {f"x{i}": actual_interval(v) for i, v in enumerate(inputs)},
        "verification_scope": "all_measured_runs",
        "runs_verified": measured_count,
        "all_original_ckks_tol_pass": all(item["original_ckks_tol_pass"] for item in results.values()),
        "zero_leaks_pass": zero_leaks_pass,
        "formal_security": _formal_security(security_profile, any_research),
    }
    if backend == "cuda":
        summary.update(
            target_toml=str(target_toml), session_mode=session_mode, warmup=warmup, runs=runs,
            parameter_residency=parameter_residency, pack_slabs=pack_slabs, async_queues=async_queues,
            effective_parameter_budget_bytes=parameter_budget_bytes,
            total_exec_ms_median=sum(item["exec_ms_median"] for item in results.values()),
            max_reserved_vram_bytes=max(item["reserved_vram_bytes"] for item in results.values()),
        )
    fixture = root / "reference_tensor.npz"
    tensor_check_pass = None
    if fixture.exists():
        t_checks = [
            _tensor_check(fixture, [run_map[i] for i in range(manifest["total_outputs"])])
            for run_map in decoded_runs
        ]
        summary["tensor_check"] = {
            "tensor_max_abs_err_vs_approx": max(c["tensor_max_abs_err_vs_approx"] for c in t_checks),
            "tensor_rel_l2_vs_exact": max(c["tensor_rel_l2_vs_exact"] for c in t_checks),
            "tensor_original_ckks_tol_pass_vs_approx": all(
                c["tensor_original_ckks_tol_pass_vs_approx"] for c in t_checks
            ),
            "runs_verified": len(t_checks),
        }
        summary["tensor_rel_l2_vs_exact"] = summary["tensor_check"]["tensor_rel_l2_vs_exact"]
        tensor_check_pass = summary["tensor_check"]["tensor_original_ckks_tol_pass_vs_approx"]
    named = root / "model_references.npz"
    model_checks_pass = None
    if named.is_file():
        m_runs = [
            _named_tensor_checks(named, [run_map[i] for i in range(manifest["total_outputs"])], ref_outputs)
            for run_map in decoded_runs
        ]
        merged = {}
        for key in m_runs[0]:
            entries = [m[key] for m in m_runs]
            merged[key] = {
                "shape": entries[0]["shape"],
                "max_abs_err_vs_approx": max(e["max_abs_err_vs_approx"] for e in entries),
                "original_ckks_tol_pass": all(e["original_ckks_tol_pass"] for e in entries),
                "max_abs_err_vs_model": max(e["max_abs_err_vs_model"] for e in entries),
                "rel_l2_vs_model": max(e["rel_l2_vs_model"] for e in entries),
                "runs_verified": len(entries),
            }
        summary["model_checks"] = merged
        model_checks_pass = all(v["original_ckks_tol_pass"] for v in merged.values())
    summary["tensor_check_pass"] = tensor_check_pass
    summary["model_checks_pass"] = model_checks_pass
    summary["input_bounds_pass"] = all(item.get("input_bounds_pass", False) for item in results.values())
    summary["overall_acceptance_pass"] = bool(
        summary["all_original_ckks_tol_pass"]
        and summary["zero_leaks_pass"]
        and summary["input_bounds_pass"]
        and (tensor_check_pass is not False)
        and (model_checks_pass is not False)
    )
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
    parser.add_argument("--bootstrap-mode", choices=("q43_real_k17", "q43_real_k12", "resnet20_q43_real_k17"), default=None)
    parser.add_argument("--evk-storage", choices=("compact", "full"), default=None)
    parser.add_argument("--allow-research", action="store_true")
    parser.add_argument("--parameter-residency", choices=("streaming", "resident", "auto"), default="streaming")
    parser.add_argument("--parameter-budget-bytes", type=int, default=None)
    parser.add_argument("--pack-slabs", action="store_true", default=None)
    parser.add_argument("--async-queues", action="store_true", default=None)
    args = parser.parse_args(argv)
    extra_common = {}
    if args.bootstrap_mode is not None:
        extra_common["bootstrap_mode"] = args.bootstrap_mode
    if args.evk_storage is not None:
        extra_common["evk_storage"] = args.evk_storage
    if args.allow_research:
        extra_common["allow_research"] = True

    if args.mode == "cuda":
        if args.target_toml is None:
            parser.error("--mode cuda requires --target-toml")
        extra_cuda = dict(extra_common)
        if args.session_mode is not None:
            extra_cuda["session_mode"] = args.session_mode
        if args.parameter_residency != "streaming":
            extra_cuda["parameter_residency"] = args.parameter_residency
        if args.parameter_budget_bytes is not None:
            extra_cuda["parameter_budget_bytes"] = args.parameter_budget_bytes
        if args.pack_slabs is not None:
            extra_cuda["pack_slabs"] = args.pack_slabs
        if args.async_queues is not None:
            extra_cuda["async_queues"] = args.async_queues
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
            **extra_cuda,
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
            **extra_common,
        )
    else:
        summary = compile_exported_stage1(
            args.export_dir,
            args.artifact_root,
            catalog=args.catalog,
            security_profile=args.security_profile,
            extra_depth=args.extra_depth,
            **extra_common,
        )
    print(json.dumps(summary, indent=2))
    if args.mode in ("cpu", "cuda") and summary.get("overall_acceptance_pass") is False:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
