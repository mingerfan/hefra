"""Bounded native R-20 proposals. Only caller-independent observations go to arthas.planner.llm."""
from __future__ import annotations

import json
import re
from time import monotonic

from .native import OPTIONS
from .search import Candidate, ExternalPolicy, OPTION_KEYS

MACHINE = "scnet_gpu9_8x_a800_pcie"
BASE = dict(OPTIONS, parameter_residency="resident", parameter_budget_bytes=12 << 30)
SCHEDULE = {"version": 1, "scope": "inference"}
LIMITS = {"batch_limit": [1, 262144], "prefetch_distance": [0, 64],
          "collective_lookahead": [0, 64], "collective_index": [0, 16383]}
ROUTES = ["coeff", "pt", "raw", "auto", "offline_rns", "coeff_gpu", "online_gpu"]


def config(candidate):
    return dict(gpus=list(candidate.gpus), transport=candidate.transport, options=dict(candidate.options))


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def parse_candidate(data, available, *, stage, hypothesis="", fixed=None):
    """Whitelist model data before it can enter any decision, filename or subsequent prompt."""
    _require(isinstance(data, dict) and not data.keys() - {"gpus", "transport", "options"}, "unknown candidate field")
    gpus, transport, options = data.get("gpus"), data.get("transport"), data.get("options", {})
    _require(isinstance(gpus, list) and 1 <= len(gpus) <= 2 and all(g in available for g in gpus)
             and len(set(gpus)) == len(gpus), "select one or two distinct allocated GPUs")
    _require(transport is None if len(gpus) == 1 else transport in ("host_staged", "p2p"),
             "transport must be omitted on one rank or p2p/host_staged on two")
    _require(isinstance(options, dict) and not options.keys() - set(OPTION_KEYS), "unknown option")
    opts = {**BASE, **options}
    _require(opts["residue_format"] == BASE["residue_format"] and opts["encode_route"] in ROUTES,
             "invalid native residue_format or encode_route")
    _require(opts["parameter_residency"] in ("resident", "auto", "streaming"), "invalid parameter_residency")
    for key, high in (("parameter_budget_bytes", 80 << 30), ("num_slots", 4096), ("slot_bytes", 80 << 30)):
        value = opts.get(key)
        if value is not None or key == "parameter_budget_bytes":
            _require(type(value) is int and 1 <= value <= high, f"invalid {key} or above the device limit")
    for key in ("async_queues", "pack_slabs", "fuse_pointwise_nvptx"):
        value = opts.get(key, True)
        _require(type(value) is bool or (value is None and key != "fuse_pointwise_nvptx"), f"invalid {key}")
    q = opts.get("param_copy_queue")
    if q is not None:
        _require(type(q) is int and 0 <= q < 3 and len(gpus) == 1 and opts["async_queues"] is not False,
                 "param_copy_queue needs one async rank and a queue in 0..2")
        _require(opts["parameter_residency"] != "resident", "resident plans have no steady parameter loads")
    if fixed is None:
        _require("schedule_policy" not in opts, "schedule_policy requires P3")
    else:
        policy = opts.pop("schedule_policy", None)
        _require(config(Candidate.make(gpus, transport, opts)) == config(fixed), "P3 must keep the base configuration")
        _require(isinstance(policy, dict) and type(policy.get("version")) is int and policy.get("version") == 1
                 and policy.get("scope") == "inference", "invalid schedule_policy version or scope")
        controls = policy.keys() - SCHEDULE.keys()
        _require(controls and not controls - LIMITS.keys() - {"pair_gathers"}, "unknown or missing schedule control")
        for key in controls & LIMITS.keys():
            low, high = LIMITS[key]
            _require(type(policy[key]) is int and low <= policy[key] <= high, f"invalid schedule_policy.{key}")
        _require("collective_index" not in controls or "collective_lookahead" in controls, "missing collective_lookahead")
        _require("pair_gathers" not in controls or type(policy["pair_gathers"]) is bool, "invalid pair_gathers")
        opts["schedule_policy"] = policy
    return Candidate.make(gpus, transport, opts, stage=stage, hypothesis=hypothesis)


def rule_candidates(state, base):
    """One-factor controls first. Use measured traffic to decide whether to vary the copy queue."""
    if state.phase == "compare":
        yield base.with_(gpus=state.available[:2], transport="p2p", stage="cards",
                         hypothesis="保持首卡和编译选项一致，比较单卡与双卡 P2P")
        return
    if state.phase == "p3":
        physical = state.trials[0].effective
        controls = [{"batch_limit": 256}]
        if sum(physical["steady_parameter_bytes"]):
            controls.append({"prefetch_distance": 0})
        if len(base.gpus) == 2:
            controls.append({"collective_lookahead": 0})
            controls.append({"pair_gathers": base.transport != "p2p"})
        if len(controls) == 1:
            controls.append({"prefetch_distance": 0})  # negative control for resident plans
        for change in [*controls, {k: v for c in controls for k, v in c.items()}]:
            yield base.with_(options=dict(schedule_policy={**SCHEDULE, **change}), stage="schedule",
                             hypothesis=f"固定 P2 配置，检查 {list(change)} 对任务分组和等待的影响")
        return

    auto = base.with_(options=dict(parameter_residency="auto"), stage="residency", hypothesis="检查是否仍全驻留")
    streaming = base.with_(options=dict(parameter_residency="streaming"), stage="residency", hypothesis="按需加载以降低显存")
    yield auto
    yield streaming
    yield auto.with_(options=dict(parameter_budget_bytes=8 << 30), stage="budget", hypothesis="限制参数槽至 8 GiB，观察热参数复用")
    for peer in state.peers_to_test:
        for transport in ("p2p", "host_staged"):
            yield base.with_(gpus=[base.gpus[0], peer], transport=transport, stage="cards",
                             hypothesis=f"固定输入，比较两卡循环分片与 {transport} 的通信开销")
    for row in state.trials:
        if row.passed and len(row.candidate["gpus"]) == 1 and sum(row.effective["steady_parameter_bytes"]):
            source = Candidate.make(row.candidate["gpus"], options=dict(row.candidate["options"]))
            for q in (0, 2):
                yield source.with_(options=dict(param_copy_queue=q), stage="copy", hypothesis="比较参数拷贝与计算的重叠")
            break
    for key, values in (("async_queues", [False]), ("pack_slabs", [False]), ("fuse_pointwise_nvptx", [False]),
                        ("encode_route", ["auto", "pt", "raw"]), ("num_slots", [256]), ("slot_bytes", [64 << 20])):
        for value in values:
            source = auto if key == "num_slots" else base
            yield source.with_(options={key: value}, stage="options", hypothesis=f"单项对照 {key}={value}")


def observation(state, base):
    gpu = state.preflight["devices"]
    # No prompts contain paths, IDs, logs, raw provider errors or arbitrary proposal text.
    devices = [{k: d[k] for k in ("physical_device", "memory_mib", "sm")} for d in gpu]
    history = []
    for t in state.trials:
        row = dict(index=t.index, status=t.status, passed=t.passed, failure=t.failure, stage=t.failure_stage,
                   reason=t.reason, score_ms=t.score_ms, samples_ms=t.samples_ms, spread=t.spread,
                   reserved_vram_bytes=t.reserved_vram_bytes, traffic=t.traffic_bytes, timing=t.timing,
                   effective={k: t.effective[k] for k in ("async_queues", "pack_slabs", "param_copy_queues",
                       "parameter_residency", "initialization_parameter_bytes", "steady_parameter_bytes", "slots",
                       "slot_bytes", "largest_slot_bytes", "parameter_scopes", "reserved_vram_per_rank", "transport",
                       "launches_per_rank", "fused_pointwise_launches") if k in t.effective},
                   schedule=t.effects, compile_seconds=t.compile_seconds,
                   promotion={k: v for k, v in t.promotion.items() if k != "error"})
        if t.status != "invalid":
            row["requested"] = dict(gpus=t.candidate["gpus"], transport=t.candidate["transport"],
                                    options=dict(t.candidate["options"]))
        history.append(row)
    space = dict(gpus="one or two allocated GPUs in rank order", transport=[None, "p2p", "host_staged"],
                 options=dict(parameter_residency=["resident", "auto", "streaming"], parameter_budget_bytes=[1, 80 << 30],
                              async_queues="boolean", pack_slabs="boolean", fuse_pointwise_nvptx="boolean",
                              encode_route=ROUTES, residue_format="canonical_u32_le", num_slots=[1, 4096],
                              slot_bytes="positive integer", param_copy_queue="0..2, single async GPU with steady loads only"))
    if state.phase == "p3":
        space = dict(fixed=config(base), add_to_options=dict(schedule_policy={**SCHEDULE, **LIMITS, "pair_gathers": "boolean"}))
    return dict(task="Minimize steady whole-network E2E. Supply a complete candidate, hypothesis, change and expected_metric "
                     "or just a stop reason. Avoid identical plans and failures. Integer bounds are inclusive.",
                format={"candidate": config(base), "hypothesis": "...", "change": "...", "expected_metric": "..."},
                model=dict(benchmark="resnet20_native", boots=18, spatial_convolutions=19, images_per_invoke=1,
                           ring_degree=65536, ckks_slots=32768, logits=10), devices=devices,
                peer_access=state.preflight["peers"], links=state.links, decision_space=space,
                incumbent=state.incumbent, remaining=state.budget-len(history), trials=history)


class ModelPolicy(ExternalPolicy):
    def __init__(self, directory, client, *, say=print):
        super().__init__(directory, say=say)
        self.client = client
        self.usage = dict(calls=0)

    def ask(self, payload, path):
        from .llm.base import LLMError, Request
        request = Request(instructions="Return only one JSON object matching the requested proposal or {\"stop\":\"reason\"}.",
                          input=payload, max_output_tokens=900)
        info = dict(request_digest=request.digest, model=self.client.model, provider=self.client.name)
        self.usage["calls"] += 1
        start = monotonic()
        try:
            reply = self.client.complete(request)
            info.update(model=reply.model, usage=reply.usage.to_dict(), reply_digest=reply.digest,
                        truncated=reply.truncated)
            for key, count in info["usage"].items():
                self.usage[key] = self.usage.get(key, 0) + count
        except LLMError as exc:
            info["failure"] = type(exc).__name__
            raise RuntimeError("model request failed: " + type(exc).__name__) from None
        finally:
            info["seconds"] = monotonic()-start
            path.write_text(json.dumps(info, indent=2)+"\n")
        if reply.truncated:
            path.with_name(path.name.replace("-usage.json", "-reply.json")).write_text(reply.text+"\n", encoding="utf-8")
            raise ValueError("truncated model reply")
        return reply.text


def propose(policy, state, base):
    """Save JSON for both live arthas.planner.llm calls and the one-line external replay protocol."""
    prefix = policy.directory / f"{len(state.trials):04d}"
    payload = json.dumps(observation(state, base), ensure_ascii=False, allow_nan=False, indent=2)
    path = prefix.with_name(prefix.name+"-request.json")
    path.write_text(payload+"\n", encoding="utf-8")
    policy.say(f"external request {path}")
    if isinstance(policy, ModelPolicy):
        line = policy.ask(payload, prefix.with_name(prefix.name+"-usage.json"))
    else:
        line = policy.stream.readline()
        if not line:
            raise EOFError("external reply missing")
    prefix.with_name(prefix.name+"-reply.json").write_text(line.strip()+"\n", encoding="utf-8")
    try:
        reply = json.loads(line)
    except json.JSONDecodeError:
        raise ValueError("invalid JSON reply") from None
    _require(isinstance(reply, dict), "expected one JSON object")
    if set(reply) == {"stop"}:
        _require(isinstance(reply["stop"], str) and reply["stop"].strip(), "missing stop reason")
        return None, reply["stop"]
    _require(not reply.keys() - {"candidate", "hypothesis", "change", "expected_metric"}, "unknown proposal field")
    for k in ("hypothesis", "change", "expected_metric"):
        _require(isinstance(reply.get(k, ""), str), "expected text rationale")
    c = parse_candidate(reply.get("candidate"), state.available, stage=state.policy,
                        hypothesis=reply.get("hypothesis", ""), fixed=base if state.phase == "p3" else None)
    if state.phase == "p2" and dict(c.options).get("param_copy_queue") is not None:
        for t in state.trials:
            if t.effective and t.candidate["key"] == c.with_(options={"param_copy_queue": None}).key:
                _require(sum(t.effective["steady_parameter_bytes"]), "measured plan has no steady parameter loads")
    return c, ""


def topology(env):
    """Extract only pairwise link classes from the SMI topology matrix."""
    links = {}
    for line in (env.get("topology") or "").splitlines():
        fields = line.split()
        if fields and re.fullmatch(r"GPU[0-7]", fields[0]):
            for i, link in enumerate(fields[1:9]):
                if re.fullmatch(r"PIX|PXB|PHB|NODE|SYS|NV[0-9]+", link):
                    links[f"{fields[0].lower()}->gpu{i}"] = link
    return links
