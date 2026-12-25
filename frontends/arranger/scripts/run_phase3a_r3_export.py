"""Export the linked MLA and parallel MoE comparison from local arrays, without network access."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np

from arranger.hetero_frontend import compile_hetero_to_hefra
from arranger.kernels.mla_hybrid import (
    DECODE_GAIN, ORIGINAL_DEN, PREFILL_GAIN, TIGHT_DEN, MLAShape, mla_hybrid_reference, reciprocal_factors,
    rotation_report, synthetic_mla, unpack_mla_outputs,
)
from arranger.kernels.moe_parallel import MoEShape, moe_parallel_reference, synthetic_moe, unpack_moe_outputs


def _find_work():
    candidates = [p for p in Path(__file__).resolve().parents[1].glob("**/round3/.work")
                  if (p / "mla_inputs.npz").is_file() and (p / "teacher.npz").is_file()]
    if len(candidates) != 1:
        raise ValueError("supply --work-dir pointing at one local Round 3 cache or use --synthetic")
    return candidates[0]


def _read_weights(work, layer):
    """Read only the required local safetensors ranges, with no model code."""
    weights = {}
    prefix = f"model.layers.{layer}." + ("attention." if layer == 3 else "mlp.")
    for i in range(8):
        base = work / "base"
        header = json.loads((base / f"{i}.json").read_text())
        if layer == 3:
            entries = [m for k, m in header.items()
                       if (k.startswith("model.layers.2.") and m["dtype"] == "BF16")
                       or k.startswith(("model.layers.3.attention.", "model.layers.3.input_layernorm."))]
            offset = min(m["data_offsets"][0] for m in entries)
            path = work / f"layer2_{i}.data"
        else:
            offset, path = 0, base / f"{i}.data"
        for name, meta in header.items():
            if not name.startswith(prefix):
                continue
            fmt = {"BF16": "<u2", "F32": "<f4"}[meta["dtype"]]
            data = np.memmap(path, mode="r", dtype=fmt, shape=tuple(meta["shape"]),
                             offset=meta["data_offsets"][0] - offset)
            if layer == 3:
                if data.dtype == np.uint16:
                    data = (data.astype(np.uint32) << 16).view(np.float32)
                data = data.astype(float)
            weights[name[len(prefix):].removesuffix(".weight")] = data
    return weights


def real_mla(work):
    with np.load(work / "mla_inputs.npz", allow_pickle=False) as data:
        if data["counts"].tolist() != [32, 16, 16]:
            raise ValueError("expected the Round 3 public-corpus 32/16/16 split")
        x = data["x"][:, :33].astype(float)
    if x.shape != (64, 33, 1536):
        raise ValueError("unexpected MLA cache shape")
    return _read_weights(work, 3), x


class _NoisyOps:
    """Local sim_hefra delegate. Every multiplication and explicit rescale gets fresh slot noise."""

    def __init__(self, ops):
        self.ops = ops
        self.cache = {}
        self.rng = None

    def const_raw(self, name, **kwargs):
        if name not in self.cache:
            self.cache[name] = self.ops.const_raw(name, **kwargs)
        return self.cache[name]

    def __getattr__(self, key):
        fn = getattr(self.ops, key)
        if key not in ("mul", "square", "mul_plain", "rescale_next"):
            return fn

        def noisy(*args, **kwargs):
            out = fn(*args, **kwargs)
            if self.rng is not None:
                out.slots = out.slots + self.rng.normal(0, self.sigma, out.slots.shape)
            return out
        return noisy


def measure_noise(bundle, *, trials=16, seed=4801):
    """Replay serialized arithmetic. A Gaussian stress test, without a cryptographic noise claim."""
    from hefra_arranger_bridge.audit import load_liveness_simulator
    from hefra_arranger_bridge.runner import _load_inputs

    module = load_liveness_simulator(bundle)
    ops = _NoisyOps(module.module.fhe)
    module.module.fhe = ops
    m = bundle.manifest
    xs = _load_inputs(bundle.root, m["slots"], m["total_inputs"], seed=0)
    ref, traces = module.evaluate(xs)
    events = traces[m["functions"][0]["name"]]["ops"]
    sigma = 2.0 ** -42
    ops.sigma = sigma
    peaks, near, passed = [], [], []
    try:
        for i in range(trials):
            ops.rng = np.random.default_rng(seed + i)
            ys, _ = module.evaluate(xs)
            errors = [np.abs(a - b) for a, b in zip(ys, ref, strict=True)]
            if any(not np.isfinite(e).all() for e in errors):
                raise ArithmeticError("nonfinite Gaussian replay")
            peaks.append([float(e.max()) for e in errors])
            near.append(max(float(e[np.abs(y) <= 1e-5].max(initial=0)) for e, y in zip(errors, ref, strict=True)))
            passed.append(all(bool(np.all(e <= 1e-5 + 1e-4 * np.abs(y))) for e, y in zip(errors, ref, strict=True)))
    finally:
        ops.cache.clear()
    peak = float(np.max(peaks))
    return dict(trials=trials, seed=seed, scale_bits=45, sigma=sigma, injection="independent_gaussian_per_slot",
                events={k: events.get(k, 0) for k in ("mul", "square", "mul_plain", "rescale_next")},
                max_abs_err=peak, max_abs_near_zero=max(near), max_error_over_sigma=peak / sigma,
                per_trial_output_max_abs=peaks, original_tolerance_passes=sum(passed))


def real_moe(work):
    raw = _read_weights(work, 1)
    # The first two Round 3 public-corpus tokens after 4*(12288+1024).
    start = 4 * (12288 + 1024)
    pair = slice(start, start + 2)
    with np.load(work / "teacher.npz", allow_pickle=False) as data:
        inputs = data["x"]
        train = inputs[:4 * 12288]
        bound = float(max(-train.min(), train.max()))
        x = inputs[pair].astype(float)
        reference = data["target"][pair].astype(float) + data["shared"][pair].astype(float)
        w = dict(gate=raw["gate"], bias=data["bias"].astype(float), scales=data["scales"].astype(float))
    for k in ("gate_proj", "up_proj", "down_proj"):
        w[k] = np.stack([raw[f"experts.{e}.{k}"] for e in range(128)] + [raw["shared_experts." + k]])
    return w, x, reference, bound


def _relative(y, ref):
    diff = np.linalg.norm((y - ref).ravel())
    return float(diff / max(np.linalg.norm(ref.ravel()), np.finfo(float).tiny))


def _window_metrics(approx, exact, sl, bounds):
    y, target = approx["y"][sl], exact["y"][sl]
    d = approx["denominator"][sl]
    outside = (d < bounds[0]) | (d > bounds[1]) | ~np.isfinite(d)
    bad = outside.reshape(len(y), -1).any(axis=1)
    return dict(windows=len(y), denominator_min=float(d.min()), denominator_max=float(d.max()),
                violations=int(outside.sum()), windows_outside=int(bad.sum()),
                prefill_l2=_relative(y[:, :-1], target[:, :-1]), decode_l2=_relative(y[:, -1], target[:, -1]),
                cache_l2=_relative(approx["cache"][sl], exact["cache"][sl]),
                max_window_prefill_l2=max(_relative(u[:-1], v[:-1]) for u, v in zip(y, target, strict=True)),
                max_window_decode_l2=max(_relative(u[-1], v[-1]) for u, v in zip(y, target, strict=True)))


def _comparison(w, windows, shape, index, synthetic):
    exact = mla_hybrid_reference(windows, w, shape=shape, exact=True)
    slices = {"all": slice(None), "exported": slice(index, index + 1)}
    if not synthetic:
        slices.update(calibration=slice(32), tuning=slice(32, 48), held_out=slice(48, 64))
    metrics = {}
    for label, bounds in (("original", ORIGINAL_DEN), ("optimized", TIGHT_DEN)):
        opt = label == "optimized"
        approx = mla_hybrid_reference(windows, w, shape=shape, den_bounds=bounds, balanced=opt)
        initial, _, residual = reciprocal_factors(bounds)
        # A perturbation in the normalized denominator is scaled by
        # 1/(initial*d) in the relative error of the reciprocal at d.
        metrics[label] = dict(
            den_bounds=bounds, shift=0.5, rounds=10, interval_ratio=bounds[1] / bounds[0],
            numerator_gain=dict(prefill=PREFILL_GAIN if opt else 1, decode=DECODE_GAIN if opt else 1),
            initial_scale=float(initial), max_reciprocal_relative_residual=float(residual),
            normalized_denominator_sensitivity=float(1 / (initial * approx["denominator"].min())),
            ranges={k: [float(approx[k].min()), float(approx[k].max())] for k in ("q", "kv", "gate", "centered")},
            **{k: _window_metrics(approx, exact, sl, bounds) for k, sl in slices.items()},
        )
        if metrics[label]["all"]["violations"]:
            raise ValueError(f"{label} MLA denominator out of range")
    for field in ("prefill_l2", "decode_l2"):
        for subset in ("all", "held_out", "exported"):
            if synthetic:
                continue
            old, new = (metrics[k][subset][field] for k in ("original", "optimized"))
            if new > min(old, 1e-5):
                raise ValueError(f"{field} regression on {subset}: {new} vs {old}")
    if not synthetic:
        # Rejected candidates are logged separately. Neither is used for export.
        shifted = mla_hybrid_reference(windows, w, shape=shape, shift=0.6)
        shorter = mla_hybrid_reference(windows[:32], w, shape=shape, rounds=9)
        metrics["alternatives"] = {
            "shift_0.6": _window_metrics(shifted, exact, slices["all"], TIGHT_DEN),
            "rounds_9": _window_metrics(shorter, exact, slices["calibration"], TIGHT_DEN),
        }
    return metrics, dict(prefill=exact["y"][index, :-1], decode=exact["y"][index, -1:],
                         latent_cache=exact["cache"][index])


def _save_references(bundle, shape, references):
    # Index the actual unpacker, including MLA's split cache tail. The runner
    # can then check every tensor using just the bundle and NumPy.
    slots, pages = bundle.manifest["slots"], bundle.manifest["total_outputs"]
    indices = list(np.arange(slots * pages).reshape(pages, slots))
    if isinstance(shape, MLAShape):
        maps = dict(zip(("prefill", "decode", "latent_cache"),
                        unpack_mla_outputs(indices, shape=shape), strict=True))
    else:
        maps = dict(moe=unpack_moe_outputs(indices, shape=shape))
    if maps.keys() != references.keys() or any(idx.shape != references[k].shape for k, idx in maps.items()):
        raise ValueError("model reference layout mismatch")
    np.savez(bundle.root / "model_references.npz", **references,
             **{name + "_indices": v for name, v in maps.items()})


def _record(bundle):
    m = bundle.manifest
    meta, fn = m["metadata"], m["functions"][0]
    fields = ("name", "kind", "crypto_profile", "catalog", "ring_degree", "slots", "security_profile",
              "encode_route", "max_depth", "extra_depth", "max_mult_depth", "max_total_depth", "bootstrap_count",
              "cc", "cp", "rotations", "unique_rot_keys", "evk_count", "estimated_evk_gib",
              "estimated_slab_gib", "estimated_parameter_gib", "parameter_residency", "broken",
              "reference_max_abs", "per_output_reference_max_abs", "sim_hefra_max_abs_diff")
    return dict({k: meta[k] for k in fields}, op_count=fn["op_count"], const_count=fn["const_count"],
                input_bound=m["input_bound"], input_max_abs=m["input_max_abs"], output_max_abs=m["output_max_abs"],
                tensor_output_max_abs=m["tensor_output_max_abs"],
                session_mode="persistent", warmup=1, runs=5, pack_slabs=True, async_queues=True)


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(out_dir, *, synthetic=False, work_dir=None):
    """Write only the optimized MLA and parallel MoE under the transfer directory."""
    root = Path(out_dir)
    batches = root / "bundles"
    batches.mkdir(parents=True, exist_ok=True)
    if synthetic:
        shape, index = MLAShape(4, 64, 2), 0
        w, x = synthetic_mla(shape)
        windows = x[None]
    else:
        work = Path(work_dir) if work_dir is not None else _find_work()
        shape, index = MLAShape(), 48
        w, windows = real_mla(work)
    comparison, refs = _comparison(w, windows, shape, index, synthetic)
    summary = dict(synthetic=synthetic, window=index, numerical_reference="FP64", native_ckks_run=False,
                   input_bound_source=("synthetic fixture" if synthetic else
                                       "Round 3 public corpus, 32 MLA calibration windows and 49152 MoE train rows"),
                   memory_estimate="0.46 GiB per d=35 key including relinearization, plus pre-dedup slab estimate",
                   mla=comparison)
    batch = []
    for opt, label in ((False, "original"), (True, "optimized")):
        name = ("synthetic_mla" if synthetic else "linked_hybrid_32_model") + ("_opt" if opt else "")
        target = (batches if opt else root / "baseline") / name
        row = comparison[label]
        bundle = compile_hetero_to_hefra(
            "mla_hybrid", w, windows[index], **vars(shape), output_dir=target, name=name,
            balanced=opt, compact_rotations=opt, den_bounds=row["den_bounds"],
            input_bound=float(np.max(np.abs(windows[:32]))),
        )
        entry = _record(bundle)
        _save_references(bundle, shape, refs)
        report = rotation_report(shape, compact_rotations=opt, balanced=opt)
        row.update(export=entry, rotation_report=report)
        if opt:
            original = comparison["original"]["export"]
            saved = round(original["estimated_evk_gib"] - entry["estimated_evk_gib"], 5)
            if (entry["max_depth"] > 34 or entry["unique_rot_keys"] >= original["unique_rot_keys"]
                    or entry["unique_rot_keys"] > 120 or entry["estimated_parameter_gib"] >= 68
                    or (not synthetic and saved < 20)):
                raise ValueError("optimized graph failed the depth, rotation or parameter budget")
            row["estimated_evk_saving_gib"] = saved
            batch.append(entry)
        print(f"{name} K={entry['unique_rot_keys']} R={entry['rotations']} D={entry['max_depth']} "
              f"broken={entry['broken']} FP64={entry['reference_max_abs']:.3e} "
              f"prefill={row['all']['prefill_l2']:.3e} decode={row['all']['decode_l2']:.3e} "
              f"outside={row['all']['violations']}", flush=True)
        noise = row["noise"] = measure_noise(bundle, trials=1 if synthetic else 16)
        print(f"  Gaussian trials={noise['trials']} peak={noise['max_abs_err']:.6e} "
              f"near_zero={noise['max_abs_near_zero']:.6e} peak/sigma={noise['max_error_over_sigma']:.2f} "
              f"passes={noise['original_tolerance_passes']}", flush=True)
        gc.collect()
    comparison["noise_reduction_factor"] = (
        comparison["original"]["noise"]["max_abs_err"] / comparison["optimized"]["noise"]["max_abs_err"])
    print(f"MLA noise reduction={comparison['noise_reduction_factor']:.3f}x "
          f"estimated EVK saving={comparison['optimized']['estimated_evk_saving_gib']:.2f} GiB", flush=True)
    del w, windows
    if synthetic:
        moe = MoEShape(16, 32, 16)
        weights, x = synthetic_moe(moe)
        target, bound = None, float(np.max(np.abs(x)))
        name = "synthetic_moe"
    else:
        moe = MoEShape()
        weights, x, target, bound = real_moe(work)
        name = "moe_balanced_original_lanes_split"
    bundle = compile_hetero_to_hefra("moe_parallel", weights, x, **vars(moe), output_dir=batches / name,
                                      name=name, split_down=True, input_bound=bound)
    entry = _record(bundle)
    batch.append(entry)
    summary["moe"] = dict(export=entry)
    if target is not None:
        _save_references(bundle, moe, {"moe": target})
        summary["moe"]["sample_l2_vs_model"] = _relative(moe_parallel_reference(x, weights), target)
    print(f"{name} ops={entry['op_count']} K={entry['unique_rot_keys']} D={entry['max_depth']} "
          f"broken={entry['broken']} FP64={entry['reference_max_abs']:.3e}", flush=True)
    _write(root / "comparison.json", summary)
    _write(batches / "a800_batch_manifest.json", batch)
    print(f"Comparison {root / 'comparison.json'}\nA800 transfer directory {batches}", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/hefra-p3a/mla_opt_pkg"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--work-dir", type=Path)
    args = parser.parse_args()
    run(args.out_dir, synthetic=args.synthetic, work_dir=args.work_dir)
