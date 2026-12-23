"""Offline replay of a fixed candidate set on ten ATen graphs.

Only --live-api constructs an external client. Timings cover proposal replay,
template binding, lowering and validation, excluding model import, calibration
and one-time preparation of the previous layer and reference tensors.
"""

import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from arranger.analyzer import calibrate
from arranger.backends.mock import MockBackend
from arranger.dsl.parser import parse
from arranger.dsl.printer import print_program
from arranger.dsl.typecheck import consumed_weights
from arranger.fast_pipeline import (
    TemplateWarmStartCache, evaluate_program_batched, structural_cache_key, validation_batches,
)
from arranger.intake import import_module
from arranger.lower import decode_outputs, lower, pack_inputs
from arranger.planners.agent import _rebind_template
from scripts import run_phase1c_batch_export as p1c


STAGES = ("A0_scalar_baseline", "A1_fast_mock", "A2_two_stage", "A3_warm_start")
LIVE = "A4_live_api"


def _cases(smoke):
    extras = [
        ("logreg", lambda: nn.Sequential(nn.Linear(32, 4))),
        ("mlp_relu", lambda: nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 4))),
        ("dw_sep_cnn", lambda: nn.Sequential(nn.Conv2d(4, 4, 3, padding=1, groups=4), nn.ReLU(),
                                             nn.Conv2d(4, 8, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten())),
    ]
    for seed, (name, build) in enumerate(extras[:1] if smoke else extras, 309):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = build().double().eval()
        dims = (4, 8, 8) if name == "dw_sep_cnn" else (32,)
        yield p1c.Case(name, model, *p1c._synthetic(seed, dims), {"source": "synthetic", "seed": seed})
    for case in p1c.cases():
        if case.name in (p1c.L1, "c05_wide_and_deep_poly"):
            continue
        yield case
        if smoke:
            break


def _compile(case):
    graph = import_module(case.model, (torch.from_numpy(case.calibration[:1]),), case.name, frontend="aten")
    stats = calibrate(graph, {graph.inputs[0]: case.calibration})
    source = p1c._rule_source(case, graph, stats)
    if case.name in ("mlp_relu", "dw_sep_cnn"):
        # Use the same degree as the ReLU blocks in the Phase 1C ResNet.
        program = parse(source)
        for op in program.ops:
            if op.kind == "act":
                op.attrs["deg"] = 255
        source = print_program(program)
    return graph, source


def _proposals(source):
    # Test equivalence to the frozen rule polynomial. Two cheaper degrees
    # are proposed for nonlinear models. LogReg has no activation, so try
    # temperature changes as explicit negative controls for logits parity.
    candidates = {}
    for degree, factor in ((1, 0.5), (3, 2.0)):
        p = parse(source)
        acts = [op for op in p.ops if op.kind == "act"]
        if acts:
            for op in acts:
                op.attrs["deg"] = degree
            candidates[f"degree_{degree}"] = print_program(p)
        else:
            candidates[f"logit_scale_{factor:g}"] = (source.rsplit("    return", 1)[0]
                + f"    scaled = mul({p.outputs[0]}, scalar={factor})\n    return scaled\n")
    candidates["calibrated"] = source
    return candidates


def _identity(graph):
    key = structural_cache_key([node.op for node in graph.nodes],
                               [graph.tensors[k].shape for k in graph.inputs], p1c.TARGET.slots, p1c.TARGET.name)
    positions = {node.id: i for i, node in enumerate(graph.nodes)}
    meta = dict(weight_shapes={k: list(v.shape) for k, v in graph.weights.items()},
                roles={f"{positions[node.id]}.{role}": k
                       for k, uses in consumed_weights(graph).items() for node, role in uses})
    return key, meta


def _exact(model, samples):
    with torch.no_grad():
        return model(torch.from_numpy(samples)).numpy()


def _previous_layer(case, path):
    # Recalibrate an isomorphic predecessor with a different output projection.
    # Intermediate activation domains are independent of this last projection.
    previous = deepcopy(case.model)
    projection = [m for m in previous.modules() if isinstance(m, (nn.Linear, nn.Conv2d))][-1]
    with torch.no_grad():
        projection.weight.mul_(0.875)
    graph, source = _compile(replace(case, model=previous))
    target, _ = evaluate_program_batched(parse(source), graph.weights, case.heldout, chunk_size=4)
    expected, _ = evaluate_program_batched(parse(source), graph.weights, case.confirm, chunk_size=4)
    for src in _proposals(source).values():
        out, *_ = _validate(parse(src), graph.weights, case.heldout, target, fast=True, screen=True, chunk=3)
        if out is None:
            continue
        y, _ = evaluate_program_batched(parse(src), graph.weights, case.confirm, chunk_size=4)
        if _matches(y, expected):
            key, meta = _identity(graph)
            TemplateWarmStartCache(path).put(key, dict(meta, ptdsl=src))
            return y
    raise ValueError("previous layer has no confirmed equivalent template")


def _rebind(path, graph):
    key, meta = _identity(graph)
    ctx = SimpleNamespace(graph=graph, weights=graph.weights, slots=p1c.TARGET.slots, crypto_profile=p1c.TARGET.name)
    source = _rebind_template(TemplateWarmStartCache(path).get(key), ctx, meta)
    if source is None:
        raise ValueError("isomorphic layer cache miss")
    return source


def _scalar(program, weights, inputs):
    rows = []
    for x in inputs:
        packed = pack_inputs(program, [x[None]])
        backend = MockBackend(program.header.slots)
        backend.bind([p[0] for p in packed])
        _, layouts = lower(program, weights, backend)
        rows.append(decode_outputs(backend.outputs, layouts)[0])
    return np.stack(rows)


def _matches(y, ref):
    return bool(y.shape == ref.shape and np.isfinite(y).all()
                and np.all(np.abs(y - ref) <= 1e-12 + 1e-12 * np.abs(ref)))


def _validate(program, weights, samples, ref, *, fast, screen, chunk):
    out = np.empty_like(ref)
    visited, lowerings = 0, 0
    for early, indices in validation_batches(samples, chunk, screen_k=chunk if screen else None):
        batch = samples[indices]
        if fast:
            y, _ = evaluate_program_batched(program, weights, batch, chunk_size=chunk)
        else:
            y = _scalar(program, weights, batch)
        visited += len(batch)
        lowerings += 1 if fast else len(batch)
        if y.shape != ref[indices].shape:
            raise ValueError("decoded output shape mismatch")
        out[indices] = y
        if early and not _matches(y, ref[indices]):
            return None, visited, lowerings, True
    return out if _matches(out, ref) else None, visited, lowerings, False


class _LocalClient:
    """Replay deterministic proposal IDs with the same JSON contract as the live client."""

    def __init__(self, ids):
        self.ids = iter(ids)

    def chat(self, messages, *, purpose):
        return {"content": json.dumps({"candidate_id": next(self.ids)}), "usage": {}, "seconds": 0.0}


def _replay(i, graph, case, proposals, cache, reference, chunk):
    t0 = perf_counter()
    client = _LocalClient(proposals)
    fast, screen, warm = i >= 1, i >= 2, i == 3
    visited, calls, lowerings, rejected = 0, 0, 0, 0
    for _ in range(1 if warm else len(proposals)):
        if warm:
            src = _rebind(cache, graph)
            cid = "warm_template"
        else:
            reply = client.chat([], purpose=case.name)
            calls += 1
            cid = json.loads(reply["content"])["candidate_id"]
            src = proposals[cid]
        program = parse(src)
        out, rows, runs, early = _validate(program, graph.weights, case.heldout, reference,
                                          fast=fast, screen=screen, chunk=chunk)
        visited += rows
        lowerings += runs
        rejected += int(early)
        if out is not None:
            break
    if out is None:
        raise ValueError(f"{case.name} found no equivalent candidate")
    if fast:
        confirm, _ = evaluate_program_batched(program, graph.weights, case.confirm, chunk_size=chunk)
    else:
        confirm = _scalar(program, graph.weights, case.confirm)
    elapsed = perf_counter() - t0
    lowerings += (len(case.confirm) + chunk - 1) // chunk if fast else len(case.confirm)
    return np.concatenate([out, confirm]), dict(
        seconds=elapsed, fast_mock=fast, two_stage=screen, warm_start_hit=warm, candidate=cid,
        mock_calls=calls, api_calls=0, candidates_evaluated=1 if warm else calls,
        holdout_rows_evaluated=visited, confirmation_rows=len(case.confirm),
        early_rejections=rejected, lowerings=lowerings,
    )


def _thinking(case, proposals, graph, ref, ledger, live, chunk):
    # Only PT-DSL, public shapes and calibrated polynomial parameters leave
    # the process on opt-in. Neither model arrays nor sample tensors are sent.
    messages = [
        dict(role="system", content="Select a PT-DSL candidate. Return JSON with a single candidate_id."),
        dict(role="user", content=json.dumps(dict(
            task="Choose the program preserving the calibrated polynomial logits exactly. "
                 "Changing the degree or temperature is invalid.", candidates=proposals))),
    ]
    rows = {}
    for flag, effort in (("off", "none"), ("on", "low")):
        if live:
            from arranger.llm import MultiModelLLMClient
            client = MultiModelLLMClient(budget_path=ledger, provider="deepseek", model="deepseek-flash",
                                         reasoning_effort=effort)
        else:
            client = _LocalClient(["calibrated"])
        t0 = perf_counter()
        reply = client.chat(messages, purpose=f"phase3a:{case.name}:thinking_{flag}")
        seconds = perf_counter() - t0
        usage = reply["usage"]
        try:
            cid = json.loads(reply["content"])["candidate_id"]
        except (KeyError, TypeError, json.JSONDecodeError):
            cid = None
        valid = isinstance(cid, str) and cid in proposals
        y = None
        if valid:
            y, _ = evaluate_program_batched(parse(proposals[cid]), graph.weights, case.heldout, chunk_size=chunk)
        rows[flag] = dict(client="deepseek-flash" if live else "stub", thinking=flag, api_calls=int(live),
                          seconds=seconds, provider_seconds=reply["seconds"], candidate=cid if valid else None,
                          verified=valid and _matches(y, ref), prompt_tokens=usage.get("prompt_tokens", 0),
                          completion_tokens=usage.get("completion_tokens", 0), usage=usage)
    return rows


def _run_case(case, work, ledger, smoke, live):
    chunk = 2 if smoke else 3
    if smoke:
        case = replace(case, heldout=case.heldout[:6], confirm=case.confirm[:2])
    graph, source = _compile(case)
    proposals = _proposals(source)
    cache = work / f"{case.name}.json"
    previous = _previous_layer(case, cache)
    reference, _ = evaluate_program_batched(parse(source), graph.weights, case.heldout, chunk_size=chunk)
    confirmed, _ = evaluate_program_batched(parse(source), graph.weights, case.confirm, chunk_size=chunk)
    exact = _exact(case.model, np.concatenate([case.heldout, case.confirm]))
    rows = {}
    for i, stage in enumerate(STAGES):
        timings = []
        # Take the median for short vectorized runs. Keep every raw observation.
        for _ in range(1 if i == 0 else 3):
            y, record = _replay(i, graph, case, proposals, cache, reference, chunk)
            timings.append(record["seconds"])
            if i == 0:
                first = y
                if np.array_equal(previous, y[len(reference):]):
                    raise ValueError("predecessor and target have identical outputs")
            diff = float(np.max(np.abs(y - first)))
            if diff != 0 or not np.isfinite(y).all():
                raise ValueError(f"{case.name} {stage} diverged from scalar output by {diff}")
            if not _matches(y[len(reference):], confirmed):
                raise ValueError(f"{case.name} {stage} failed the frozen confirmation check")
        rows[stage] = dict(record, seconds=median(timings), timings=timings, max_abs_diff=diff)
        rows[stage]["speedup"] = rows[STAGES[0]]["seconds"] / rows[stage]["seconds"]
    rows[LIVE] = _thinking(case, proposals, graph, reference, ledger, live, chunk)
    rows.update(provenance=case.provenance, slots=p1c.TARGET.slots, chunk_size=chunk,
                candidate_ids=list(proposals), samples=len(first), max_abs_diff=diff,
                confirm_max_abs_diff=float(np.max(np.abs(first[len(reference):] - confirmed))),
                rel_l2_vs_torch=float(np.linalg.norm(first-exact) / np.linalg.norm(exact)),
                agreement_vs_torch=float(np.mean(first.argmax(-1) == exact.argmax(-1))),
                predecessor_output_delta=float(np.max(np.abs(previous - first[len(reference):]))))
    return rows


def run(out_dir, *, smoke=False, live_api=False, ledger=None):
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    ledger = Path(ledger) if ledger else root / "llm_calls.jsonl"
    models = {}
    with TemporaryDirectory(dir=root, prefix=".phase3a-") as tmp:
        for case in _cases(smoke):
            row = _run_case(case, Path(tmp), ledger, smoke, live_api)
            models[case.name] = row
            print(f"{case.name} " + " ".join(f"{s[:2]}={row[s]['seconds']:.5f}s" for s in STAGES)
                  + f" speedup={row[STAGES[-1]]['speedup']:.2f}x diff={row['max_abs_diff']:.1e}", flush=True)
    seconds = {s: sum(row[s]["seconds"] for row in models.values()) for s in STAGES}
    speedups = {s: seconds[STAGES[0]] / t for s, t in seconds.items()}
    calls = [r for row in models.values() for r in row[LIVE].values()]
    summary = dict(mode="live-api" if live_api else "offline", smoke=smoke, count=len(models), models=models,
                   timing_scope="serial candidate replay, cache binding, lowering, held-out and confirmation; "
                                "excludes import, calibration, predecessor and frozen reference preparation",
                   candidate_policy="degree 1, degree 3, calibrated polynomial; LogReg uses two temperature controls",
                   reference="frozen calibrated polynomial logits; independent PyTorch agreement reported separately",
                   warm_start="isomorphic predecessor with final projection scaled by 0.875, recompute target outputs",
                   seconds=seconds, speedup=speedups, max_abs_diff=max(row["max_abs_diff"] for row in models.values()),
                   monotonic=all(seconds[a] > seconds[b] for a, b in zip(STAGES, STAGES[1:])),
                   api_calls=sum(r["api_calls"] for r in calls),
                   prompt_tokens=sum(r["prompt_tokens"] for r in calls),
                   completion_tokens=sum(r["completion_tokens"] for r in calls),
                   ledger=str(ledger) if live_api else None)
    filename = "ablation_live_summary.json" if live_api else "ablation_offline_summary.json"
    (root / filename).write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Total {seconds}, monotonic={summary['monotonic']} api_calls={summary['api_calls']} "
          f"max_abs_diff={summary['max_abs_diff']}\n{root / filename}", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/hefra-p3a"))
    parser.add_argument("--smoke", action="store_true", help="Two small models, six held-out and two confirmation rows")
    parser.add_argument("--live-api", action="store_true", help="Request deepseek-flash thinking off and on per model")
    parser.add_argument("--ledger", type=Path, help="Content-free live client budget ledger")
    args = parser.parse_args()
    run(args.out_dir, smoke=args.smoke, live_api=args.live_api, ledger=args.ledger)
