"""Arthas -> hefra code slots, end to end (design doc P3/P4).

One scenario per slot: open a workspace on the GPU host's plan_server, write the
sources (by default the slot's own template: P3 tests the pipeline, not kernel
design), build, verify, measure against the built-in plan, and package a
proposal. Every step is a plan_server tool call; every refusal comes back with
the stage that refused and is recorded with the matching Arthas failure class.

Scenarios:
- ``external``: external_kernel.custom_call on the custom_double workload
  (kernel unit test + network), then queueing (async_queues) compared bit for bit;
- ``override``: kernel_override.rns (hefra_poly_add_u64) on bsgs_conv_block,
  compared bit for bit with the built-in plan;
- ``pass``: mlir_pass.stage2_flow (a C++ pass built with --extra-ext) and an
  upstream pipeline, compared bit for bit;
- ``batch``: placement.batch, one bundle replicated on N GPUs, against one GPU.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Callable, Optional

from .client import FAILURE_OF_STAGE

SCHEMA = "arthas-hefra-decision/1"
SCENARIOS = ("external", "override", "pass", "batch")


class StepFailed(RuntimeError):
    def __init__(self, step: str, envelope: dict):
        error = (envelope.get("errors") or [{}])[0]
        self.step, self.stage = step, error.get("stage", "internal")
        self.failure = FAILURE_OF_STAGE.get(self.stage, "not_capable")
        super().__init__(f"{step}: [{self.stage} -> {self.failure}] {error.get('message', '')[:2000]}")


class Flow:
    """Calls plan_server tools, records each envelope, stops at the first refusal."""

    def __init__(self, client, out: Path, say: Callable[[str], None] = print):
        self.client, self.out, self.say = client, Path(out), say
        self.out.mkdir(parents=True, exist_ok=True)
        self.steps = []

    def call(self, step: str, tool: str, arguments: dict) -> dict:
        started = time.monotonic()
        envelope = self.client.call(tool, arguments)
        seconds = round(time.monotonic() - started, 1)
        self.steps.append({"step": step, "tool": tool, "ok": envelope.get("ok"), "seconds": seconds})
        (self.out / f"{len(self.steps):02d}-{tool}.json").write_text(
            json.dumps({"tool": tool, "arguments": arguments, "envelope": envelope}, indent=2, ensure_ascii=False,
                       default=str) + "\n", encoding="utf-8")
        if not envelope.get("ok"):
            raise StepFailed(step, envelope)
        result = envelope["result"]
        if (tool in ("measure", "compare", "verify") and not result.get("passed")
                or tool == "compare" and not result.get("words_identical")
                or tool == "propose" and not result.get("ready")):
            raise StepFailed(step, {"errors": [{"stage": "verify", "message": "verification or proposal failed"}]})
        self.say(f"  {step}: ok ({seconds} s)")
        return result

    def probe(self, name, arguments):
        response = self.client.call(name, arguments)
        if not response["ok"] and response["errors"][0]["stage"] == "transport":
            raise StepFailed(name, response)
        return response


def target_for(machine: str, gpus: list, transport: Optional[str] = None) -> dict:
    target = {"base": f"hefra:arthas/plan_server/machines/{machine}.toml", "gpus": list(gpus)}
    if len(gpus) > 1:
        target["transport"] = transport or "p2p"
    return target


def decision(workload: dict, target: dict, *, options=None, files=None, **slots) -> dict:
    body = {"schema": SCHEMA, "s1": {"path": workload["s1"], "sha256": workload["s1_sha256"]}, "target": target,
            "evk_content_ids": workload["evk_content_ids"], "options": dict(options or {}),
            **{k: v for k, v in slots.items() if v is not None},
            "provenance": {"proposer": "arthas.planner.slotflow"}}
    return {"json": body, "files": dict(files or {})}


def _keep(result: dict, keys) -> dict:
    return {k: result.get(k) for k in keys}


MEASURED = ("median_ms", "min_ms", "max_ms", "spread", "passed", "max_abs_error", "model_sha256", "research",
            "throughput_per_s", "replicas", "per_replica_median_ms", "overlap", "last_round_spans_ms", "ranks")


def _write_sources(flow: Flow, name: str, sources: Optional[Path]) -> list:
    """Write every file of ``sources`` (a directory) into the workspace; None keeps the template."""
    written = []
    if sources is None:
        return written
    for path in sorted(p for p in Path(sources).rglob("*") if p.is_file()):
        rel = path.relative_to(sources).as_posix()
        flow.call(f"write {rel}", "write_source", {"name": name, "path": rel, "content": path.read_text("utf-8")})
        written.append(rel)
    return written


def scenario_external(flow, machine, gpu, sources=None, repeats=3) -> dict:
    workload = flow.call("prepare custom_double", "prepare_workload", {"benchmark": "custom_double"})
    target = target_for(machine, [gpu])
    name = "ext_double"
    flow.call("open", "open_workspace", {"name": name, "slot": "external_kernel.custom_call", "reset": True})
    written = _write_sources(flow, name, sources)
    build = flow.call("build", "build", {"name": name, "sm": 80, "workload": workload["id"]})
    verify = flow.call("verify", "verify", {"name": name, "workload": workload["id"], "target": target})
    binding = [{"workspace": name}]
    sync = flow.call("measure sync", "measure", {"decision": decision(workload, target, kernel_bindings=binding),
                                                 "workload": workload["id"], "repeats": repeats})
    async_decision = decision(workload, target, kernel_bindings=binding, options={"async_queues": True})
    queued = flow.call("measure async_queues", "measure", {"decision": async_decision,
                                                           "workload": workload["id"], "repeats": repeats})
    exact = flow.call("compare sync vs async", "compare", {
        "base": decision(workload, target, kernel_bindings=binding), "candidate": async_decision,
        "workload": workload["id"]})
    missing = flow.probe("compile", {"decision": decision(workload, target)})
    proposal = flow.call("propose", "propose", {"name": name})
    return {"workload": _keep(workload, ("id", "benchmark", "ring_degree", "depth", "imports")),
            "written": written, "build": _keep(build, ("sm", "entries", "cubin_sha256", "context_id", "seconds",
                                                       "cached")),
            "verify": verify["results"], "measure_sync": _keep(sync, MEASURED),
            "measure_async": _keep(queued, MEASURED),
            "async_vs_sync": _keep(exact, ("passed", "words_identical", "mismatched_words", "words", "same_bundle")),
            "without_binding": (missing.get("errors") or [{}])[0] if not missing.get("ok") else "compiled (unexpected)",
            "proposal": _keep(proposal, ("path", "ready", "files"))}


def scenario_override(flow, machine, gpu, sources=None, repeats=3, benchmark="bsgs_conv_block") -> dict:
    workload = flow.call(f"prepare {benchmark}", "prepare_workload", {"benchmark": benchmark})
    target = target_for(machine, [gpu])
    name = "ovr_poly_add"
    opened = flow.call("open", "open_workspace", {"name": name, "slot": "kernel_override.rns", "reset": True})
    written = _write_sources(flow, name, sources)
    build = flow.call("build", "build", {"name": name, "sm": 80})
    verify = flow.call("verify", "verify", {"name": name, "workload": workload["id"], "target": target})
    base = flow.call("measure built-in", "measure", {"decision": decision(workload, target),
                                                     "workload": workload["id"], "repeats": repeats})
    mine = flow.call("measure override", "measure", {
        "decision": decision(workload, target, kernel_overrides=[{"workspace": name}]),
        "workload": workload["id"], "repeats": repeats})
    proposal = flow.call("propose", "propose", {"name": name})
    return {"workload": _keep(workload, ("id", "benchmark", "ring_degree", "depth")), "slot": opened["slot"],
            "written": written, "build": _keep(build, ("sm", "entries", "cubin_sha256", "seconds", "cached")),
            "verify": verify["results"], "measure_builtin": _keep(base, MEASURED),
            "measure_override": dict(_keep(mine, MEASURED), stage2_report=mine.get("stage2_report")),
            "proposal": _keep(proposal, ("path", "ready", "files"))}


def scenario_pass(flow, machine, gpu, sources=None, repeats=3, benchmark="bsgs_conv_block") -> dict:
    workload = flow.call(f"prepare {benchmark}", "prepare_workload", {"benchmark": benchmark})
    target = target_for(machine, [gpu])
    name = "flow_mark"
    flow.call("open", "open_workspace", {"name": name, "slot": "mlir_pass.stage2_flow", "reset": True})
    written = _write_sources(flow, name, sources)
    build = flow.call("build (hefra --extra-ext)", "build", {"name": name})
    verify = flow.call("verify", "verify", {"name": name, "workload": workload["id"], "target": target})
    upstream = flow.call("compare upstream cse,canonicalize", "compare", {
        "base": decision(workload, target),
        "candidate": decision(workload, target, stage2_passes=[{"pipeline": "cse"}, {"pipeline": "canonicalize"}]),
        "workload": workload["id"]})
    mine = flow.call("measure slot pass", "measure", {
        "decision": decision(workload, target, stage2_passes=[{"workspace": name}]),
        "workload": workload["id"], "repeats": repeats})
    proposal = flow.call("propose", "propose", {"name": name})
    return {"workload": _keep(workload, ("id", "benchmark")), "written": written,
            "build": _keep(build, ("passes", "seconds", "log")), "verify": verify["results"],
            "upstream_passes": _keep(upstream, ("passed", "words_identical", "same_bundle", "mismatched_words")),
            "measure_slot_pass": dict(_keep(mine, MEASURED), stage2_report=mine.get("stage2_report")),
            "proposal": _keep(proposal, ("path", "ready", "files"))}


def _placement(count: int) -> str:
    rank_map = ", ".join(f"[{i}]" for i in range(count))
    return ("schema_version = 1\n[placements.x]\ndomain = \"gpu_mesh\"\nkind = \"shard\"\naxis = \"batch\"\n"
            f"rank_map = [{rank_map}]\n")


def scenario_batch(flow, machine, gpus, repeats=3, benchmark="bsgs_conv_block") -> dict:
    workload = flow.call(f"prepare {benchmark}", "prepare_workload", {"benchmark": benchmark})
    one = flow.call("measure 1 GPU", "measure", {"decision": decision(workload, target_for(machine, gpus[:1])),
                                                 "workload": workload["id"], "repeats": repeats})
    counts = sorted({c for c in (2, 4, len(gpus)) if 2 <= c <= len(gpus)})
    rows = {}
    for count in counts:
        batch = decision(workload, target_for(machine, gpus[:count]), files={"placement.toml": _placement(count)})
        batch["json"]["placement"] = "placement.toml"
        many = flow.call(f"measure batch x{count}", "measure", {"decision": batch, "workload": workload["id"],
                                                                "repeats": repeats})
        rows[count] = dict(_keep(many, MEASURED), stage2_report=many.get("stage2_report"),
                           speedup=(round(many["throughput_per_s"] / one["throughput_per_s"], 3)
                                    if many.get("throughput_per_s") and one.get("throughput_per_s") else None))
    bad = decision(workload, target_for(machine, gpus[:2]),
                   files={"placement.toml": "schema_version = 1\n[placements.v3]\ndevice = \"gpu1\"\n"})
    bad["json"]["placement"] = "placement.toml"
    refused = flow.probe("validate", {"decision": bad})
    unknown = decision(workload, target_for(machine, gpus[:2]),
                       files={"placement.toml": "schema_version = 1\n[placements.nope]\ndevice = \"gpu1\"\n"})
    unknown["json"]["placement"] = "placement.toml"
    unresolved = flow.probe("validate", {"decision": unknown})
    first = lambda env: (env.get("errors") or [{}])[0] if not env.get("ok") else "accepted"
    return {"workload": _keep(workload, ("id", "benchmark")), "one_gpu": _keep(one, MEASURED),
            "batch": rows, "value_placement_on_mesh": first(refused), "unknown_value_name": first(unresolved)}


def run(client, scenarios, *, machine: str, out: Path, gpus: list, sources: dict, repeats: int = 3,
        say=print) -> dict:
    report = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "machine": machine, "scenarios": {}}
    if not scenarios or set(scenarios) - set(SCENARIOS) or not gpus or ("batch" in scenarios and len(gpus) < 2):
        raise ValueError("expected valid scenarios and allocated GPUs (at least two for batch)")
    slots = client.call("list_slots", {})
    if not slots["ok"]:
        raise StepFailed("list_slots", slots)
    report["slot_list"] = ({k: slots["result"].get(k) for k in ("schema", "source", "hefra_commit", "missing_hooks")}
                           if slots.get("ok") else slots)
    for name in scenarios:
        say(f"[{name}]")
        flow = Flow(client, out / name, say)
        started = time.monotonic()
        try:
            if name == "external":
                result = scenario_external(flow, machine, gpus[0], sources.get(name), repeats)
            elif name == "override":
                result = scenario_override(flow, machine, gpus[0], sources.get(name), repeats)
            elif name == "pass":
                result = scenario_pass(flow, machine, gpus[0], sources.get(name), repeats)
            elif name == "batch":
                result = scenario_batch(flow, machine, gpus, repeats)
            else:
                raise ValueError(f"unknown scenario {name!r}")
            status = "passed"
        except StepFailed as exc:
            result, status = {"failed_step": exc.step, "stage": exc.stage, "failure": exc.failure,
                              "message": str(exc)}, "failed"
        except RuntimeError as exc:
            result, status = {"message": str(exc)}, "failed"
        report["scenarios"][name] = {"status": status, "seconds": round(time.monotonic() - started, 1),
                                     "steps": flow.steps, **result}
        say(f"  -> {status}")
        (out / "slots.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n",
                                        encoding="utf-8")
        if result.get("stage") == "transport":
            break
    return report
