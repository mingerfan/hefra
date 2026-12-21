"""Run the exported Ling circuits and measure their effect with all original experts.

PYTHONPATH should include frontends/arranger, its scripts directory and ../round2.
The teacher directory is produced by ../round2/ling_data.py. All reported circuit
costs refer to two-output graphs. A second export records internal selections.
"""

import argparse
import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from arranger.kernels.ling_logits import _plan, pack_logits
from arranger.kernels.ling_router import _SHAPE, unpack_scores
from audit import audit
from export_ling_router import CASES, export, unpack_pair
from hefra_arranger_bridge.sim_hefra import evaluate_exported_module
from precision import batch, cubic_baseline, pack_batch, precise, unpack_batch

PRECISE = {
    "fused12": ((15, 7) * 3 + (15,), 4e-6),
    "fused11": ((15, 7) * 3 + (15,), 4e-6),
    "fused11sq": ((15, 7) * 3 + (15,), 4e-6),
    "h67": ((15,) * 4, 5e-4),
    "h77": ((15, 7) * 3, 6e-5),
    "h83": ((15,) * 6, 5e-6),
    "h85": ((15, 7) * 3 + (15,), 4e-6),
    "b77": ((15, 7) * 3, 6e-5),
    "b85": ((15, 7) * 3 + (15,), 4e-6),
    "batch89": ((15,) * 6, 5e-6),
    "batch91": ((15, 7) * 3 + (15,), 4e-6),
}
NAMES = (
    [name for name, case in CASES.items() if not case.pair] + list(PRECISE) + ["h135"]
)


def settings(name, bias):
    if name == "h135":
        return (
            partial(cubic_baseline, bias=bias),
            lambda s, z: pack_batch(z),
            12.0,
            256,
            False,
        )
    if name in PRECISE:
        wide = name.startswith("batch")
        fused = name.startswith("fused")
        refresh = fused or name in ("b77", "b85")
        degrees, gap = PRECISE[name]
        fn = (
            batch
            if wide
            else partial(
                precise,
                refresh=refresh,
                fused=fused,
                short=name.startswith("fused11"),
                square=name == "fused11sq",
            )
        )
        return (
            partial(fn, bias=bias, degrees=degrees, gap=gap),
            lambda s, z: (pack_batch if wide else pack_logits)(z),
            11.5,
            256 if wide else 2,
            refresh,
        )
    case = CASES[name]
    return (
        case.circuit(bias),
        lambda s, z: case.pack(s, z, bias),
        11.5 if case.entry in ("raw", "diagonal") else 1.0,
        2,
        False,
    )


def replay(root, name, data, tmp):
    from ling_data import choose, route

    scores, bias, logits, teacher = data
    model, pack, bound, width, refresh = settings(name, bias)
    case = CASES.get(name)
    continuous = case is not None and case.logits
    work = Path(tmp)
    probe = pack(scores[:width], logits[:width])

    def build(label, fn):
        bundle = export(label, work / label, fn, probe, bound=bound, refresh=refresh)
        got, traces = evaluate_exported_module(work / label, probe)
        return got, audit(bundle, traces[label])

    ordinary, stats = build(name, model)
    assert stats["outputs"] == 2
    if refresh:
        assert max(stats["q43"]) <= 14
    label = name + "_details"
    example, extra = build(label, partial(model, diagnostics=True))
    assert extra["boot"] == stats["boot"]
    for x, y in zip(ordinary, example[:2], strict=True):
        np.testing.assert_allclose(x, y, atol=1e-12, rtol=1e-12)
    rows = []
    bootmax = np.zeros(stats["boot"])
    for i in range(0, len(scores), width):
        inputs = pack(scores[i : i + width], logits[i : i + width])
        values = (
            example if i == 0 else evaluate_exported_module(work / label, inputs)[0]
        )
        if not all(np.isfinite(x).all() for x in values):
            raise ArithmeticError((name, i))
        if width == 256:
            m, y, first, valid = map(unpack_batch, values)
            if name == "h135":
                y = 2.5 * y
            rows.append((m, y, first, valid[:, ::16]))
        else:
            m, y = unpack_pair(values)
            if continuous:
                # The integral has no explicit first-stage winner mask.
                aux = [x.reshape(_SHAPE)[0, :, 0, 0, :].T for x in values[2:]]
                rows.append((m, y, *aux))
            else:
                first, valid = map(unpack_scores, values[2:4])
                rows.append((m, y, first, valid[:, ::16]))
                bootmax = np.maximum(bootmax, [np.abs(x).max() for x in values[4:]])
    m, y, first, valid, *aux = map(np.vstack, zip(*rows, strict=True))
    ref, gs, eligible = route(scores, bias.astype(np.float32))
    np.testing.assert_allclose(ref, teacher, atol=0, rtol=0)
    wanted = teacher > 0
    exact = ((m > 0.5) == wanted).all(1)
    err = np.abs(y / 2.5 - teacher).sum(1)
    label_exact = (
        np.abs(y - 2.5 * teacher) <= 1e-5 + 1e-4 * np.abs(2.5 * teacher)
    ).all(1)
    group_ok = ((valid > 0.5) == choose(gs, 4)).all(1)
    result = {
        **stats,
        "tokens": len(scores),
        "width": width,
        "batches": len(rows),
        "group_exact": int(group_ok.sum()),
        "exact": int(exact.sum()),
        "count8": int(((m > 0.5).sum(1) == 8).sum()),
        "weight_tolerance": int(label_exact.sum()),
        "l1_mean": float(err.mean()),
        "l1_p99": float(np.quantile(err, 0.99)),
        "l1_max": float(err.max()),
        "max_weight_error": float(np.max(abs(y - 2.5 * teacher))),
        "max_mass_error": float(np.max(abs(y.sum(1) / 2.5 - 1))),
        "wrong_rows": np.flatnonzero(~exact).tolist(),
    }
    if continuous:
        cross = case.entry in ("cross", "diagonal", "fine")
        cg = _plan(
            (15, 15, 15 if cross else 7),
            0.003 if cross else 0.004,
            center=case.entry in ("diagonal", "fine"),
        )[0]
        if case.entry in ("diagonal", "fine"):
            aux[0] /= 2.5**0.25
        est = (first / cg + 1) * (2 * (1 + np.ptp(bias) + 1e-4)) + 2 * bias.min()
        result.update(
            group_score_mae=float(abs(est - gs).mean()),
            group_score_max=float(abs(est - gs).max()),
            preconditioned_mass=[float(aux[0].min()), float(aux[0].max())],
        )
    else:
        stage = choose((scores + bias.astype(np.float32)).reshape(-1, 8, 16), 2)
        first_ok = ((first > 0.5) == stage.reshape(-1, 128)).all(1)
        result.update(
            first_exact=int(first_ok.sum()),
            all_stages=int((first_ok & group_ok & exact).sum()),
        )
    if refresh:
        assert len(bootmax) == stats["boot"] and bootmax.max() < 1
        result["boot_peak"] = bootmax.tolist()
    levels = np.sort(eligible, axis=1)
    groups = np.sort(gs, axis=1)
    for stage, gap in [
        ("group", groups[:, -4] - groups[:, -5]),
        ("final", levels[:, -8] - levels[:, -9]),
    ]:
        near = gap < 0.001
        result[stage + "_gap_lt_0p001"] = {
            "n": int(near.sum()),
            "exact": int(exact[near].sum()),
            "mean_l1": float(err[near].mean()),
        }
    np.savez(root / (name + ".npz"), y=y, m=m)
    (root / (name + ".json")).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        name, "D", stats["depth"], "sets", result["exact"], "L1", err.mean(), flush=True
    )


def experts(root, results, names, output):
    """Offline isolation of router error. All 128 original MLPs are evaluated."""
    from ling_data import TEST, choose, f32, mlp, route, weights

    with np.load(root / "teacher.npz") as d:
        x, target, shared, g = [d[k][-TEST:] for k in ("x", "target", "shared", "g")]
        s = d["s"][-TEST:]
        search = d["s"]
        bias = d["bias"]
        mass = (s * (g > 0)).sum(1)
        raw = (search * (d["g"] > 0)).sum(1)
        u = (s + bias).reshape(-1, 8, 16)
        _, gs, active = route(s, bias)
        top = choose(s + bias, 8)
        sweep = []
        for bits in range(14, 23):
            a = (2**bits - 1) / 1.08
            for server in (False, True):
                values = search.astype(float)
                shift = bias.astype(float) + 0.06
                q = (
                    (np.rint(values * a) + np.rint(shift * a))
                    if server
                    else np.rint((values + shift) * a)
                )
                st = choose(q.reshape(-1, 8, 16), 2)
                w, gr, _ = route(q, 0.0)
                ref, truth, _ = route(search, bias)
                first = choose((search + bias).reshape(-1, 8, 16), 2)
                errors = np.c_[
                    np.any(st != first, axis=(1, 2)),
                    np.any(choose(gr, 4) != choose(truth, 4), axis=1),
                    np.any((w > 0) != (ref > 0), axis=1),
                ]
                sweep.append(
                    {
                        "bits": bits,
                        "server": server,
                        "all_misses": errors.sum(0).tolist(),
                        "test_misses": errors[-TEST:].sum(0).tolist(),
                    }
                )
        details = {
            "tokens": TEST,
            "selected_experts": int((g > 0).any(0).sum()),
            "mass": [float(mass.min()), float(mass.max())],
            "all_mass": [float(raw.min()), float(raw.max())],
            "all_upper": float(np.partition(search, -8, axis=1)[:, -8:].sum(1).max()),
            "all_logits": [float(d["logits"].min()), float(d["logits"].max())],
            "global_top8_exact": int((top == (g > 0)).all(1).sum()),
            "quantization": sweep,
        }
    for key, arr, k in [("first", u, 2), ("group", gs, 4), ("final", active, 8)]:
        v = np.sort(arr, axis=-1)
        gaps = (v[..., -k] - v[..., -k - 1]).reshape(TEST, -1)
        details[key] = {
            "min_gap": float(gaps.min()),
            "token": int(gaps.min(1).argmin()),
            "median": float(np.median(gaps)),
        }
    raw = dict(weights(root))
    records = [json.loads((results / (name + ".json")).read_text()) for name in names]
    predictions = [np.load(results / (name + ".npz"))["y"] / 2.5 for name in names]
    predictions += [g, top * s / (top * s).sum(1, keepdims=True)]
    records += [{"case": "teacher_replay"}, {"case": "global_top8"}]
    # Combine gates with the original expert outputs in FP32, including the
    # same expert order and final multiplier used to build the teacher.
    out = [np.zeros_like(target) for _ in predictions]
    for e in range(128):
        prefix = f"1.mlp.experts.{e}."
        ew = {
            k: (f32(v) if v.dtype == np.uint16 else np.asarray(v))
            for k, v in raw.items()
            if k.startswith(prefix)
        }
        assert len(ew) == 3
        branch = mlp(x, ew, prefix)[0]
        for pred, gate in zip(out, predictions, strict=True):
            pred += gate[:, e, None].astype(np.float32) * branch

    def relative(err, ref):
        return float(
            np.linalg.norm(err.astype(float)) / np.linalg.norm(ref.astype(float))
        )

    for rec, pred in zip(records, out, strict=True):
        pred *= 2.5
        rec.update(
            routed_nrmse=relative(pred - target, target),
            moe_nrmse=relative((pred + shared) - (target + shared), target + shared),
        )
        print(rec["case"], rec["moe_nrmse"], flush=True)
    output.write_text(
        json.dumps({"slice": details, "results": records}, indent=2, allow_nan=False)
        + "\n"
    )


def main():
    from ling_data import TEST

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--cases", nargs="+", choices=NAMES, default=NAMES)
    parser.add_argument(
        "--combine", type=Path, help="run original experts on previously replayed gates"
    )
    args = parser.parse_args()
    args.results.mkdir(exist_ok=True, parents=True)
    if args.combine:
        experts(args.teacher, args.results, args.cases, args.combine)
        return
    with np.load(args.teacher / "teacher.npz") as data:
        arrays = (
            data["s"][-TEST:],
            data["bias"].astype(float),
            data["logits"][-TEST:],
            data["g"][-TEST:],
        )
    for name in args.cases:
        with TemporaryDirectory(prefix="ling-replay-") as tmp:
            replay(args.results, name, arrays, tmp)


if __name__ == "__main__":
    main()
