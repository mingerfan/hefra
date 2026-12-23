"""Native phase handoffs and verified, path-independent configuration reuse."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from .native import workload_binding
from .native_policy import MACHINE, config, parse_candidate
from .native_search import Experiment, NativeState, NativeTrial, Refusal, require, save
from .search import RulePolicy, run_search

SCHEMA = "arthas-selection/1"
SEEDS = (17, 23)


def read(path):
    return json.loads(Path(path).read_bytes())


def run_full(client, out, launch, search, say):
    """Keep the same live server. Narrow visibility only for P1's children."""
    phases = {}
    baseline = run_search(client, benchmark="resnet20_native", variant={}, machine="1x_a800_pcie",
                          out=out / "p1", policy=RulePolicy(), launch=launch, say=say)
    phases["p1"] = baseline
    if baseline.best() is None:
        return phases, "p1", ""
    record = read(out / "p1/baseline.json")
    env = record["preflight"]["environment"]
    binding = dict(primary=env["uuid"], hefra=env["hefra"], runtime_sha256=env["runtime_sha256"],
                   host=env["host"], job=env.get("job"),
                   workloads={str(r["seed"]): workload_binding(r["workload"]) for r in record["runs"]})
    if "allocation_uuids" in env:
        binding["uuids"] = env["allocation_uuids"]
    p2 = phases["p2"] = search("p2", out / "p2", dict(launch, binding=binding))
    if p2.best() is None:
        return phases, "p2", ""
    if not p2.confirm_rounds:
        return phases, "p2", "P2 仅初筛，没有已验证的 P3 对照。"
    if not p2.best().effective["async_queues"]:
        return phases, "p2", "P2 选定同步执行，跳过 P3。"
    binding = dict(binding, uuids=[d["uuid"] for d in p2.preflight["devices"]],
                   target_sha256=p2.preflight["target_sha256"])
    p3 = phases["p3"] = search("p3", out / "p3", dict(launch, binding=binding), p2.recommendation["candidate"])
    # A failed phase cannot publish a previous selection as a successful full run.
    return phases, "p2" if p3.incumbent == 0 else "p3", ""


def artifact(compiled, measured):
    return dict(model=compiled.get("model"), params=compiled.get("params"),
                model_sha256=compiled["model_sha256"], params_sha256=compiled["params_sha256"],
                decision_digest=compiled["decision_digest"], directory=measured.get("directory"),
                outputs=[s["output_sha256"] for s in measured["sessions"]])


def export_selection(state, directory, out):
    """Export only a confirmed winner or a verified full-coverage control."""
    t = state.best()
    require(t and t.passed and state.confirm_rounds and state.recommendation, "missing verification")
    if t.index:
        pairs = state.confirmation[str(t.index)]
        require(len(pairs) == state.confirm_rounds and all(
            p["candidate_ms"] <= p["baseline_ms"] * (1-state.min_gain) for p in pairs), "unconfirmed candidate")
    env = state.preflight
    runs = read(directory / "trials" / f"{t.index:03d}.json")["runs"]
    seeds = {}
    for seed in SEEDS:
        rows = [r for r in runs if r["seed"] == seed and r["role"] != "single_reference"]
        c = next((r["compile"] for r in rows if "compile" in r), None)
        require(c, f"missing compile for seed {seed}")
        completed = [r for r in rows if r.get("measure", {}).get("passed") and not r["measure"]["screen"]
                     and not r["measure"]["diagnostic"]]
        require(completed, f"no full measurements for seed {seed}")
        last = completed[-1]
        item = artifact(c, last["measure"])
        require(len(item["outputs"]) == 3 and all(r["uuids"] == t.uuids and r["digest"] == item["decision_digest"]
                and artifact(c, r["measure"])["outputs"] == item["outputs"] for r in completed),
                f"inconsistent outputs for seed {seed}")
        seeds[str(seed)] = dict(binding=workload_binding(state.workload[str(seed)]), decision=last["decision"],
                                artifact=item)
    data = dict(schema=SCHEMA, benchmark=state.benchmark, phase=state.phase, machine=state.machine,
                status="confirmed" if t.index else "retained", candidate=state.recommendation["candidate"],
                hefra=env["hefra"], target_sha256=env["target_sha256"], runtime_sha256=env["runtime_sha256"],
                uuids=t.uuids, seeds=seeds, min_gain=state.min_gain, confirm_rounds=state.confirm_rounds)
    for seed, row in seeds.items():
        save(out / "selected" / seed / "decision.json", row["decision"])
    save(out / "selection.json", data)
    return data


def validate_selection(data):
    if (not isinstance(data, dict) or data.get("schema") != SCHEMA or data.get("benchmark") != "resnet20_native"
            or data.get("machine") != MACHINE or data.get("phase") not in ("p2", "p3", "compare")
            or data.get("status") not in ("confirmed", "retained") or not isinstance(data.get("seeds"), dict)
            or set(data["seeds"]) != {"17", "23"} or not isinstance(data.get("candidate"), dict)
            or not isinstance(data["candidate"].get("options"), dict)):
        raise ValueError("expected a verified native arthas-selection/1 file")
    row = data["candidate"]
    base = dict(row, options=dict(row["options"]))
    schedule = base["options"].pop("schedule_policy", None)
    available = [f"gpu{i}" for i in range(8)]
    fixed = parse_candidate(base, available, stage="baseline")
    if schedule is not None and data["phase"] != "p3":
        raise ValueError("schedule_policy requires P3")
    selected = parse_candidate(row, available, stage="apply", fixed=fixed if schedule is not None else None)
    if config(selected) != row:
        raise ValueError("incomplete selected configuration")
    return base, selected


def verify_selection(client, data, out, launch, say):
    """Recreate references on this service. Never send a stored decision or path to it."""
    base, selected = validate_selection(data)
    state = NativeState("resnet20_native", {}, MACHINE, phase=data["phase"], policy="apply", launch=launch,
                        stop_reason="running", confirm_rounds=0)
    exp = Experiment(client, state, out, say)
    results = {}
    try:
        control = exp.start(base)
        env = state.preflight
        for key in ("hefra", "target_sha256", "runtime_sha256"):
            require(env[key] == data[key], f"{key} changed", "environment")
        uuids = [env["devices"][state.available.index(g)]["uuid"] for g in selected.gpus]
        require(uuids == data["uuids"], "ordered GPU UUIDs changed", "environment")
        for seed in SEEDS:
            w = exp.workload(seed)
            require(workload_binding(w) == data["seeds"][str(seed)]["binding"],
                    f"stage 1, keys or inputs changed for seed {seed}", "artifact")
        # A dual-rank control automatically acquires a single-rank reference in Experiment.evaluate.
        configs = [control, selected] if control.key != selected.key else [selected]
        for i, cand in enumerate(configs):
            trial = NativeTrial(i, dict(asdict(cand), key=cand.key), cand.label, cand.stage, uuids=uuids)
            state.trials.append(trial)
            exp.files[i] = dict(runs=[])
            for seed in SEEDS:
                say(f"apply {cand.stage} seed {seed}")
                old = data["seeds"][str(seed)]["artifact"] if cand is selected else None
                times = exp.evaluate(trial, seed, cand.stage, primary=False, expected=old)
                if cand is selected:
                    run = exp.files[i]["runs"][-1]
                    current = artifact(exp.compiled[cand.key, seed], run["measure"])
                    require(current["outputs"] == old["outputs"], f"outputs changed for seed {seed}", "verify")
                    results[str(seed)] = dict(current, samples_ms=times, decision=run["decision"])
            trial.status, trial.passed = "done", True
            exp.persist(trial)
        state.baseline, state.incumbent, state.stop_reason = 0, len(configs)-1, "verified"
    except (Refusal, KeyError, ValueError, TypeError, IndexError) as error:
        exc = error if isinstance(error, Refusal) else Refusal("artifact", str(error))
        state.stop_reason = exc.failure
        state.errors.append(exc.record())
        if state.trials:
            trial = state.trials[-1]
            trial.status, trial.passed, trial.detail = "failed", False, exc.detail
            exp.persist(trial)
        say(exc.detail)
    state.save(out)
    save(out / "verification.json", dict(status=state.stop_reason, errors=state.errors, model_calls=0, seeds=results))
    return state, results
