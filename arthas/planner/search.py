"""A staged search over hefra Stage 2 decisions, judged by measurements on the GPU host.

Every candidate becomes one decision file (``arthas-hefra-decision/0``); hefra
compiles it and the plan_server measures it. Nothing here decides legality:
a refusal comes back from hefra with the stage that refused, and is recorded
with the matching Arthas failure class.

Policies:
- ``RulePolicy`` walks fixed stages from the current incumbent: card count,
  physical placement, transport, queue/slab options, plaintext encode route.
- ``ExternalPolicy`` writes the state and the decision space to a request file
  and reads one JSON reply per step from a stream (a person, Claude, or an LLM
  wrapper).
A candidate replaces the incumbent only if it passes the numerical check and
its median is at least ``min_gain`` faster. The search ends with an
alternating confirmation of the incumbent against the baseline.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import math
from statistics import median
import sys
import time
from typing import Optional

from .client import FAILURE_OF_STAGE

SCHEMA = "arthas-hefra-decision/0"
OPTION_KEYS = ("residue_format", "encode_route", "num_slots", "slot_bytes", "async_queues", "pack_slabs",
               "fuse_pointwise_nvptx", "parameter_residency", "parameter_budget_bytes", "param_copy_queue",
               "schedule_policy")


@dataclass(frozen=True)
class Candidate:
    """One Stage 2 decision: GPUs in rank order (physical ids of the machine file), transport, options."""
    gpus: tuple
    transport: Optional[str] = None
    options: tuple = ()             # sorted (key, value) pairs; only non-default options
    stage: str = ""
    hypothesis: str = ""

    @classmethod
    def make(cls, gpus, transport=None, options=None, *, stage="", hypothesis=""):
        gpus = tuple(gpus)
        if len(gpus) == 1:
            transport = None
        opts = tuple(sorted((options or {}).items()))
        for key, _ in opts:
            if key not in OPTION_KEYS:
                raise ValueError(f"unknown option {key!r}; allowed: {OPTION_KEYS}")
        return cls(gpus, transport, opts, stage, hypothesis)

    @property
    def key(self) -> str:
        return json.dumps([list(self.gpus), self.transport, [list(o) for o in self.options]], sort_keys=True)

    @property
    def label(self) -> str:
        parts = [f"{len(self.gpus)}gpu", "+".join(g.replace("gpu", "") for g in self.gpus)]
        if self.transport:
            parts.append(self.transport)
        parts += [f"{k}={v}" for k, v in self.options]
        return "-".join(str(p) for p in parts)

    def with_(self, *, gpus=None, transport="keep", options=None, stage="", hypothesis=""):
        merged = dict(self.options)
        merged.update(options or {})
        return Candidate.make(self.gpus if gpus is None else gpus,
                              self.transport if transport == "keep" else transport,
                              {k: v for k, v in merged.items() if v is not None}, stage=stage, hypothesis=hypothesis)

    def decision(self, machine: str, workload: dict, *, schedule=False) -> dict:
        target = {"base": f"hefra:arthas/plan_server/machines/{machine}.toml", "gpus": list(self.gpus)}
        if len(self.gpus) > 1:
            target["transport"] = self.transport or "p2p"
        decision = {"schema": SCHEMA, "s1": {"path": workload["s1"], "sha256": workload["s1_sha256"]},
                    "target": target, "evk_content_ids": workload["evk_content_ids"],
                    "options": dict(self.options),
                    "provenance": {"proposer": "arthas.planner", "stage": self.stage, "hypothesis": self.hypothesis}}
        if schedule or "schedule_policy" in decision["options"]:
            decision["schema"] = "arthas-hefra-decision/3"
        elif {"parameter_residency", "parameter_budget_bytes", "param_copy_queue"} & decision["options"].keys():
            decision["schema"] = "arthas-hefra-decision/2"
        if workload.get("benchmark") == "resnet20_native":
            if machine == "1x_a800_pcie" and self.gpus == ("gpu0",):
                decision["target"] = "hefra:targets/1x_a800_pcie.toml"
            elif machine != "scnet_gpu9_8x_a800_pcie" or decision["schema"] == SCHEMA:
                raise ValueError("expected a fixed native P1 target or a versioned GPU9 decision")
            decision.update(workload=workload["id"], hefra_commit=workload["hefra"]["commit"])
        return decision


@dataclass
class Trial:
    index: int
    candidate: dict
    label: str
    stage: str
    status: str = "planned"          # planned | done | refused | failed | duplicate
    failure: str = ""
    detail: str = ""
    digest: str = ""
    model_sha256: str = ""
    median_ms: Optional[float] = None
    spread: Optional[float] = None
    samples_ms: list = field(default_factory=list)
    max_abs_error: Optional[float] = None
    passed: Optional[bool] = None
    reserved_vram_bytes: Optional[int] = None
    traffic_bytes: dict = field(default_factory=dict)
    seconds: float = 0.0


@dataclass
class SearchState:
    benchmark: str
    variant: dict
    machine: str
    workload: dict = field(default_factory=dict)
    trials: list = field(default_factory=list)
    incumbent: Optional[int] = None
    baseline: Optional[int] = None
    confirmation: dict = field(default_factory=dict)
    stop_reason: str = ""

    def tried(self) -> set:
        return {t.candidate["key"] for t in self.trials}

    def best(self) -> Optional[Trial]:
        return None if self.incumbent is None else self.trials[self.incumbent]

    def save(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "state.json").write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n",
                                        encoding="utf-8")


def candidate_of(trial: Trial) -> Candidate:
    c = trial.candidate
    return Candidate.make(c["gpus"], c["transport"], dict(c["options"]), stage=c.get("stage", ""),
                          hypothesis=c.get("hypothesis", ""))


# --------------------------------------------------------------------------- policies

class RulePolicy:
    """Fixed stages, each expanded from the incumbent at the time the stage starts."""

    STAGES = ("baseline", "cards", "placement", "transport", "queues", "encode")

    def __init__(self, gpus=("gpu0", "gpu1", "gpu2", "gpu3", "gpu4", "gpu5", "gpu6", "gpu7"),
                 switch_groups=(("gpu0", "gpu1", "gpu2", "gpu3"), ("gpu4", "gpu5", "gpu6", "gpu7")),
                 card_counts=(2, 4, 8)):
        self.gpus, self.groups, self.card_counts = tuple(gpus), switch_groups, card_counts
        self._stage, self._queue = 0, []

    def _expand(self, stage: str, best: Optional[Candidate]) -> list:
        if stage == "baseline":
            return [Candidate.make(self.gpus[:1], stage=stage, hypothesis="one GPU with hefra's defaults")]
        if best is None:
            return []
        k = len(best.gpus)
        if stage == "cards":
            return [best.with_(gpus=self.gpus[:n], transport="p2p", stage=stage,
                               hypothesis=f"{n} GPUs split the limbs; fewer limbs per card may beat the collectives")
                    for n in self.card_counts if n <= len(self.gpus)]
        if stage == "placement" and 1 < k < len(self.gpus):
            # Same count, half from each PCIe switch: the bundle is identical, only the run's devices move.
            a, b = [[g for g in group if g in self.gpus] for group in self.groups]
            half = k // 2
            spread = tuple(a[:k - half]) + tuple(b[:half])
            if len(spread) != k:
                return []
            return [best.with_(gpus=spread, stage=stage,
                               hypothesis="spreading over both switches changes peer bandwidth, not the bundle")]
        if stage == "transport" and k > 1:
            other = "host_staged" if best.transport == "p2p" else "p2p"
            return [best.with_(transport=other, stage=stage, hypothesis=f"{other} collectives instead of {best.transport}")]
        if stage == "queues":
            return [best.with_(options={"async_queues": v}, stage=stage, hypothesis=f"async_queues={v}")
                    for v in (True, False)] + \
                   [best.with_(options={"pack_slabs": v}, stage=stage, hypothesis=f"pack_slabs={v}")
                    for v in (True, False)]
        if stage == "encode":
            return [best.with_(options={"encode_route": r}, stage=stage,
                               hypothesis=f"plaintexts encoded via {r}")
                    for r in ("offline_rns", "coeff_gpu", "online_gpu")]
        return []

    def next(self, state: SearchState) -> Optional[Candidate]:
        tried = state.tried()
        while True:
            while self._queue:
                cand = self._queue.pop(0)
                if cand.key not in tried:
                    return cand
            if self._stage >= len(self.STAGES):
                return None
            best = state.best()
            self._queue = self._expand(self.STAGES[self._stage], None if best is None else candidate_of(best))
            self._stage += 1


class ExternalPolicy:
    """One request file per step; one JSON line per reply on ``stream``.

    Reply: ``{"candidate": {"gpus": [...], "transport": ..., "options": {...}}, "hypothesis": "..."}``
    or ``{"stop": "reason"}``.
    """

    def __init__(self, directory: Path, stream=None, say=print):
        self.directory, self.stream, self.say = Path(directory), stream or sys.stdin, say
        self.directory.mkdir(parents=True, exist_ok=True)

    def next(self, state: SearchState) -> Optional[Candidate]:
        n = len(list(self.directory.glob("*-request.json"))) + 1
        request = {
            "task": "Propose the next hefra Stage 2 decision to measure, or stop.",
            "decision_space": {"gpus": "physical ids of the machine file, in rank order", "transport": ["p2p", "host_staged"],
                               "options": {"encode_route": ["auto", "offline_rns", "coeff_gpu", "online_gpu"],
                                           "async_queues": [True, False, None], "pack_slabs": [True, False, None],
                                           "num_slots": "positive int or null", "slot_bytes": "positive int or null"}},
            "workload": state.workload, "incumbent": state.incumbent, "baseline": state.baseline,
            "trials": [{k: getattr(t, k) for k in ("index", "label", "stage", "status", "failure", "detail",
                                                    "median_ms", "spread", "passed")} for t in state.trials],
        }
        path = self.directory / f"{n:04d}-request.json"
        path.write_text(json.dumps(request, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self.say(f"external request: {path}")
        line = self.stream.readline()
        if not line:
            raise EOFError("external policy needs one JSON reply on stdin")
        (self.directory / f"{n:04d}-reply.json").write_text(line.rstrip() + "\n", encoding="utf-8")
        reply = json.loads(line)
        if "stop" in reply:
            return None
        c = reply["candidate"]
        return Candidate.make(c["gpus"], c.get("transport"), c.get("options"), stage="external",
                              hypothesis=reply.get("hypothesis", ""))


# --------------------------------------------------------------------------- the loop

def _first_error(envelope: dict) -> tuple[str, str]:
    err = (envelope.get("errors") or [{}])[0]
    stage = err.get("stage", "internal")
    field_ = f" [{err['field']}]" if err.get("field") else ""
    return FAILURE_OF_STAGE.get(stage, "not_capable"), f"{stage}{field_}: {err.get('message', '')}"[:2000]


def run_search(client, *, benchmark: str, variant: dict, machine: str, out: Path, policy,
               repeats: int = 5, warmup: int = 1, max_trials: int = 16, min_gain: float = 0.03,
               confirm_rounds: int = 3, say=print, primary_only=False, launch=None, phase="p1",
               base_config=None, trace=False, available=None) -> SearchState:
    out = Path(out)
    state = SearchState(benchmark=benchmark, variant=dict(variant), machine=machine)
    if benchmark == "resnet20_native":
        if phase in ("p2", "p3", "compare"):
            from .native_search import run_native_search
            return run_native_search(client, out, policy, phase=phase, machine=machine, variant=variant,
                                     max_trials=max_trials, min_gain=min_gain, confirm_rounds=confirm_rounds,
                                     launch=launch or {}, base_config=base_config, trace=trace, say=say)
        if phase != "p1":
            raise ValueError("expected native phase p1, p2 or p3")
        from .native import run_baseline
        if isinstance(policy, ExternalPolicy):
            raise ValueError("resnet20_native P1 uses a fixed decision without external proposals")
        return run_baseline(client, state, out, primary_only=primary_only, launch=launch or {}, say=say)
    started = time.monotonic()
    prepared = client.call("prepare_workload", {"benchmark": benchmark, "variant": variant})
    if not prepared["ok"]:
        failure, detail = _first_error(prepared)
        state.stop_reason = (failure if failure == "transport_unknown" else "no_valid_candidate") + ": " + detail
        state.save(out)
        (out / "SEARCH.md").write_text(render(state), encoding="utf-8")
        return state
    state.workload = prepared["result"]
    say(f"workload {state.workload['id']}: N={state.workload['ring_degree']} depth={state.workload['depth']} "
        f"rotation keys={len(state.workload['stats'].get('rotation_steps', []))} "
        f"(stage1 {state.workload['seconds'].get('stage1')} s, keys {state.workload['seconds'].get('keys')} s)")
    state.save(out)

    while len(state.trials) < max_trials:
        try:
            cand = policy.next(state)
            if cand and available is not None and (not cand.gpus or not set(cand.gpus) <= set(available)):
                raise ValueError("candidate uses a GPU outside the allocation")
        except (EOFError, KeyError, TypeError, ValueError, AttributeError) as exc:
            state.stop_reason = f"invalid policy reply: {exc}"
            state.incumbent = None
            break
        if cand is None:
            state.stop_reason = "exhausted" if state.incumbent is not None else "no_valid_candidate"
            break
        trial = Trial(index=len(state.trials), candidate=dict(asdict(cand), key=cand.key, gpus=list(cand.gpus),
                                                              options=[list(o) for o in cand.options]),
                      label=cand.label, stage=cand.stage)
        state.trials.append(trial)
        decision = {"json": cand.decision(machine, state.workload), "files": {}}
        t0 = time.monotonic()
        measured = None
        compiled = client.call("compile", {"decision": decision})
        if not compiled["ok"]:
            trial.status = "refused"
            trial.failure, trial.detail = _first_error(compiled)
        else:
            trial.digest, trial.model_sha256 = compiled["result"]["decision_digest"], compiled["result"]["model_sha256"]
            twin = next((t for t in state.trials[:-1] if t.status == "done" and t.model_sha256 == trial.model_sha256
                         and list(t.candidate["gpus"]) == list(cand.gpus)), None)
            if twin is not None:
                # hefra compiled the same bundle (e.g. the option is what `auto` already picks) and it would run
                # on the same cards: measuring it again only samples noise.
                trial.status, trial.detail = "duplicate", f"same bundle and GPUs as #{twin.index}"
            else:
                measured = client.call("measure", {"decision": decision, "workload": state.workload["id"],
                                                   "repeats": repeats, "warmup": warmup})
        if measured is not None:
            if not measured["ok"]:
                trial.status = "failed"
                trial.failure, trial.detail = _first_error(measured)
            else:
                m = measured["result"]
                trial.status = "done"
                for key in ("median_ms", "spread", "samples_ms", "max_abs_error", "passed", "reserved_vram_bytes",
                            "traffic_bytes"):
                    setattr(trial, key, m[key])
                if not m["passed"]:
                    trial.failure = "numerical_fail"
        trial.seconds = round(time.monotonic() - t0, 2)
        _record(out, trial, decision, compiled, measured)
        _judge(state, trial, min_gain)
        best = state.best()
        say(f"[{trial.index:02d}] {trial.stage:9s} {trial.label:42s} {trial.status:7s} "
            + (f"median {trial.median_ms:.3f} ms spread {trial.spread:.1%} err {trial.max_abs_error or float('nan'):.1e}"
               + (" FAIL" if not trial.passed else "")
               if trial.status == "done" else f"{trial.failure or trial.status}: {trial.detail[:120]}")
            + (f"  | incumbent #{best.index} {best.median_ms:.3f} ms" if best else ""))
        state.save(out)
        if trial.failure == "transport_unknown":
            state.incumbent = None
            state.stop_reason = "transport_unknown: " + trial.detail
            break
    else:
        state.stop_reason = f"reached the {max_trials}-trial ceiling"

    if state.incumbent is not None and state.baseline is not None and state.incumbent != state.baseline \
            and confirm_rounds > 0:
        state.confirmation = _confirm(client, state, machine, repeats, warmup, confirm_rounds, min_gain, say)
    state.confirmation["search_seconds"] = round(time.monotonic() - started, 1)
    state.save(out)
    (out / "SEARCH.md").write_text(render(state), encoding="utf-8")
    return state


def _judge(state: SearchState, trial: Trial, min_gain: float) -> None:
    if trial.status != "done" or not trial.passed:
        return
    if state.baseline is None:
        state.baseline = trial.index
    best = state.best()
    if best is None or trial.median_ms <= best.median_ms * (1 - min_gain):
        state.incumbent = trial.index


def _confirm(client, state, machine, repeats, warmup, rounds, min_gain, say) -> dict:
    """Recheck both plans, reversing their order each round."""
    result = {"rounds": rounds, "baseline_medians_ms": [], "incumbent_medians_ms": [], "measurements": []}
    for n in range(rounds):
        roles = [("baseline", state.baseline), ("incumbent", state.incumbent)]
        for role, index in roles[::(-1 if n % 2 else 1)]:
            trial = state.trials[index]
            decision = {"json": candidate_of(trial).decision(machine, state.workload), "files": {}}
            m = client.call("measure", {"decision": decision, "workload": state.workload["id"],
                                        "repeats": repeats, "warmup": warmup})
            result["measurements"].append(dict(round=n+1, role=role, response=m))
            row = m.get("result", {})
            samples = row.get("samples_ms", [])
            if not (m["ok"] and row.get("passed") and len(samples) == repeats
                    and row.get("model_sha256") == trial.model_sha256
                    and all(math.isfinite(x) and x > 0 for x in samples)
                    and row.get("median_ms", 0) > 0 and math.isfinite(row["median_ms"])):
                failure = _first_error(m)[0] if not m["ok"] else "incomplete_confirmation"
                state.incumbent, state.stop_reason = None, failure
                return result
            result[role+"_medians_ms"].append(row["median_ms"])
    base, winner = result["baseline_medians_ms"], result["incumbent_medians_ms"]
    b, i = median(base), median(winner)
    accepted = all(y <= x * (1-min_gain) for x, y in zip(base, winner))
    result.update(baseline_ms=b, incumbent_ms=i, speedup=round(b/i, 3), accepted=accepted)
    if not accepted:
        state.incumbent, state.stop_reason = state.baseline, "retained_control"
    say(f"confirmation ({rounds} alternating rounds): baseline {b:.3f} ms, candidate {i:.3f} ms, "
        f"speedup {b / i:.2f}x, accepted={accepted}")
    return result


def _record(out: Path, trial: Trial, decision: dict, compiled: dict, measured: Optional[dict]) -> None:
    folder = out / "trials"
    folder.mkdir(parents=True, exist_ok=True)
    body = {"trial": asdict(trial), "decision": decision["json"], "compile": compiled, "measure": measured}
    (folder / f"{trial.index:03d}.json").write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n",
                                                                   encoding="utf-8")


def render(state: SearchState) -> str:
    base = None if state.baseline is None else state.trials[state.baseline].median_ms
    lines = [f"# hefra Stage 2 search: {state.benchmark} {json.dumps(state.variant)} on {state.machine}", ""]
    w = state.workload
    if w:
        lines += [f"- workload `{w['id']}`: N={w['ring_degree']}, depth {w['depth']}, "
                  f"{len(w['stats'].get('rotation_steps', []))} rotation keys, .s1 `{w['s1_sha256'][:12]}`", ""]
    lines += ["| # | stage | candidate | status | median ms | spread | vs baseline | max abs error | hypothesis |",
              "|---|---|---|---|---|---|---|---|---|"]
    for t in state.trials:
        mark = " **(incumbent)**" if t.index == state.incumbent else (" (baseline)" if t.index == state.baseline else "")
        if t.status == "done":
            ratio = f"{base / t.median_ms:.2f}x" if base else ""
            err = "nan" if t.max_abs_error is None else f"{t.max_abs_error:.1e}"
            row = [f"{t.median_ms:.3f}", f"{t.spread:.1%}", ratio, err]
        else:
            row = ["", "", "", ""]
        status = t.status + (f" ({t.failure})" if t.failure else "") + (f": {t.detail}" if t.status == "duplicate" else "")
        lines.append(f"| {t.index} | {t.stage} | `{t.label}`{mark} | {status} | " + " | ".join(row)
                     + f" | {t.candidate.get('hypothesis', '')} |")
    refused = [t for t in state.trials if t.status in ("refused", "failed")]
    if refused:
        lines += ["", "Refusals and failures:", ""]
        lines += [f"- #{t.index} `{t.label}`: {t.failure} — {t.detail[:300]}" for t in refused]
    c = state.confirmation
    if c.get("speedup"):
        lines += ["", f"Confirmation, {c['rounds']} alternating rounds: baseline {c['baseline_ms']:.3f} ms, "
                      f"incumbent {c['incumbent_ms']:.3f} ms, **{c['speedup']:.2f}x**."]
    lines += ["", f"Stop: {state.stop_reason}. Search time {c.get('search_seconds', '?')} s."]
    return "\n".join(lines) + "\n"
