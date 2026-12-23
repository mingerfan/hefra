"""Evidence-driven B4.7.3 search. Diagnostic timings never enter the latency ranking."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
from statistics import median
from time import monotonic

from .client import FAILURE_OF_STAGE, PlanServerError
from .native import ROOT, _check_workload, _head, workload_binding
from .native_policy import BASE, MACHINE, ModelPolicy, config, parse_candidate, propose, rule_candidates, topology
from .search import Candidate, ExternalPolicy, SearchState, Trial, candidate_of

TARGET = f"hefra:arthas/plan_server/machines/{MACHINE}.toml"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


@dataclass
class NativeTrial(Trial):
    failure_stage: str = ""
    reason: str = ""
    score_ms: float | None = None
    effective: dict = field(default_factory=dict)
    effects: dict = field(default_factory=dict)
    timing: dict = field(default_factory=dict)
    promotion: dict = field(default_factory=dict)
    diagnostic: dict = field(default_factory=dict)
    compile_seconds: float | None = None
    uuids: list = field(default_factory=list)


@dataclass
class NativeState(SearchState):
    phase: str = ""
    policy: str = ""
    budget: int = 0
    min_gain: float = .03
    confirm_rounds: int = 3
    model_usage: dict = field(default_factory=dict)
    launch: dict = field(default_factory=dict)
    preflight: dict = field(default_factory=dict)
    available: list = field(default_factory=list)
    links: dict = field(default_factory=dict)
    peers_to_test: list = field(default_factory=list)
    recommendation: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)
    pending: dict = field(default_factory=dict)

    def save(self, out):
        save(out / "state.json", asdict(self))


class Refusal(Exception):
    def __init__(self, stage, message, field=""):
        super().__init__(message)
        self.stage, self.detail, self.field = stage, message, field
        self.failure = FAILURE_OF_STAGE.get(stage, "not_capable")

    def reason(self):
        # Feedback has a small vocabulary. Compiler diagnostics can contain host paths.
        for pattern, category in (("C2S", "C2S requires a single GPU"), ("parameter budget", "parameter budget exceeded"),
                                  ("slot budget", "slot count exceeded"), ("slot byte", "slot capacity exceeded"),
                                  ("peer access", "unavailable P2P link"), ("mismatch", "identity or numerical mismatch"),
                                  ("memory capacity", "device memory exceeded"), ("HVM1", "VM capacity or layout"),
                                  ("HCG", "communication plan rejected"), ("prefix working", "incompatible limb layout"),
                                  ("queue", "invalid queue choice"), ("unknown", "unknown decision field")):
            if pattern in self.detail:
                return category
        return self.failure

    def record(self):
        return dict(stage=self.stage, field=self.field, message=self.detail)


def require(condition, reason, stage="verify"):
    if not condition:
        raise Refusal(stage, reason)


def screening(samples):
    require(len(samples) in (2, 3) and all(math.isfinite(v) and v > 0 for v in samples), "invalid screening samples")
    lo, hi = sorted(samples[:2])
    stable = hi-lo <= lo*.1 or math.isclose(hi-lo, lo*.1, rel_tol=1e-12)
    require(stable == (len(samples) == 2), "wrong number of adaptive samples")
    return (lo if stable else median(samples)), (hi-lo)/lo


def check_compile(w, c, candidate):
    ident, report = c["identity"], c["stage2_report"]
    plan, vm = report["cuda_plan"], report["vm"]
    opts = ident["options"]
    require(c["hefra"] == w["hefra"] and c["workload"] == ident["workload"] == w["id"]
            and ident["s1"] == w["s1_sha256"] and ident["stage1_root_digest"] == w["stage1_root_digest"]
            and ident["files"]["evk_content_ids"] == w["evk_sha256"] and ident["files"]["target"]
            and c["params_sha256"] and c["research"] and ident["allow_research"]
            and opts["backend"] == "cuda" and all(opts.get(k) == v for k, v in candidate.options)
            and opts.get("schedule_policy") == dict(candidate.options).get("schedule_policy"),
            "compile identity or requested options changed", "artifact")
    exports = [f for f in vm["functions"] if f["export"]]
    ranks = len(candidate.gpus)
    require(report["devices"] == list(candidate.gpus) and not report["replicas"]
            and report["numerical_status"] == "Unknown" and vm["bundle_sha256"] == c["model_sha256"]
            and plan["transport"] == candidate.transport and vm["slot_bytes"] == plan["slot_bytes"]
            and vm["slot_bytes"] <= opts["parameter_budget_bytes"] and len(plan["launches_per_rank"]) == ranks
            and len(exports) == 1 and exports[0]["results"] == 1, "unexpected native plan", "stage2")
    calls = exports[0]["calls"]
    require(calls.get("hal.upload_rank" if plan["async_queues"] else "hal.upload") == ranks
            and sum(calls.get(k, 0) for k in ("hal.download_like_rank", "hal.download_results", "hal.download_like")) == 1,
            "expected one full-network Invoke", "stage2")
    if opts.get("schedule_policy"):
        require(report["schedule"]["policy"] == opts["schedule_policy"], "missing schedule policy", "stage2")


def check_measure(w, c, m, env, uuids, primary, reference, trace):
    require(m["workload"] == w["id"] and m["digest"] == c["decision_digest"] and m["compile_cached"]
            and m["model_sha256"] == c["model_sha256"] and m["params_sha256"] == c["params_sha256"]
            and m["numerical_status"] == "Unknown" and m["environment"]["hefra"] == env["hefra"]
            and m["environment"]["runtime_sha256"] == env["runtime_sha256"] and m["uuids"] == uuids
            and m["reference_digest"] == reference and m["diagnostic"] == trace and m["screen"] == (primary and not trace)
            and len(m["sessions"]) == (1 if primary else 3), "measurement identity or coverage mismatch")
    plan = c["stage2_report"]["cuda_plan"]
    samples = []
    for i, s in enumerate(m["sessions"]):
        times = s["steady_end_to_end_samples_ms"]
        require(s["image_seed"] == i and s["input_sha256"] == w["samples"][i]["input_sha256"]
                and s["nonce"] == w["samples"][i]["nonce"] and s["output_sha256"] and s["repeats_bit_exact"]
                and (not reference or s["reference_matched_words"] == 262144)
                and 0 <= s["max_complex"] < 1e-3 and 0 <= s["tail"] < 1e-3
                and len(s["logits_real"]) == len(s["logits_imag"]) == 10
                and s["steady_parameter_bytes"] == sum(plan["steady_parameter_bytes"])
                and s["initialization_parameter_bytes"] == sum(plan["initialization_parameter_bytes"])
                and s["invocations_completed"] == len(times)+1 and len(s["steady_samples_ms"]) == len(times)
                and (primary and not trace or len(times) == 3)
                and all(0 < a < b and math.isfinite(b) for a, b in zip(s["steady_samples_ms"], times)),
                f"invalid native result for seed {w['seed']} image {i}")
        samples.extend(times)
    return samples


def confirmed(pairs, rounds, gain):
    return len(pairs) == rounds and all(
        "speedup" in p and p["candidate_ms"] <= p["baseline_ms"]*(1-gain) for p in pairs)


class Experiment:
    def __init__(self, client, state, out, say):
        self.client, self.state, self.out, self.say = client, state, out, say
        self.compiled, self.seen, self.workloads, self.references = {}, {}, {}, {}
        self.files, self.outputs = {}, {}

    def call(self, tool, **args):
        self.state.pending = {"tool": tool, "workload": args.get("workload"), "seed": args.get("seed")}
        self.state.save(self.out)
        try:
            envelope = self.client.call(tool, args)
        except (PlanServerError, OSError) as exc:
            raise Refusal("transport", str(exc)) from exc
        if not envelope["ok"]:
            err = envelope["errors"][0]
            raise Refusal(err["stage"], err["message"], err.get("field", ""))
        self.state.pending = {}
        return envelope["result"]

    def start(self, base_config):
        state = self.state
        check = self.call("describe_target", target=TARGET, benchmark=state.benchmark)
        env = state.preflight = check["environment"]
        expected = _head(ROOT) or os.getenv("HEFRA_COMMIT")
        state.available = [d["physical_device"] for d in env["devices"]]
        require(env["cpu_golden"] is False and env["target_sha256"] == check["sha256"]
                and (not expected or expected == env["hefra"]["commit"])
                and len(set(state.available)) == len(state.available) == len({d["uuid"] for d in env["devices"]})
                and state.available and all(d["sm"] == 80 and "A800" in d["name"] for d in env["devices"])
                and (not state.launch.get("gpu_count") or state.launch["gpu_count"] == len(state.available)),
                "wrong revision or GPU allocation", "environment")
        binding = state.launch.get("binding")
        if binding:
            require(all(env.get(key) == binding[key] for key in ("hefra", "runtime_sha256", "host", "job"))
                    and binding["primary"] == env["devices"][0]["uuid"]
                    and ("uuids" not in binding or binding["uuids"] == [d["uuid"] for d in env["devices"]])
                    and ("target_sha256" not in binding or binding["target_sha256"] == env["target_sha256"]),
                    "allocation, revision or runtime changed between phases", "environment")
        state.links = topology(env)
        pairs = {}
        for g in state.available[1:]:
            link = state.links.get(state.available[0]+"->"+g, "unknown")
            pairs.setdefault(link, g)
        state.peers_to_test = list(pairs.values())
        if base_config is None:
            return Candidate.make(state.available[:1], options=BASE, stage="baseline", hypothesis="P1 单卡全驻留")
        try:
            return parse_candidate(base_config, state.available, stage="baseline", hypothesis="P2 对照配置")
        except ValueError as exc:
            raise Refusal("decision", str(exc), "base_config") from exc

    def workload(self, seed):
        if seed not in self.workloads:
            w = self.call("prepare_workload", benchmark=self.state.benchmark, variant={}, seed=seed)
            try:
                _check_workload(w, self.state.preflight, seed, self.workloads.get(17))
            except ValueError as exc:
                raise Refusal("artifact", str(exc)) from exc
            if binding := self.state.launch.get("binding"):
                require(workload_binding(w) == binding["workloads"][str(seed)],
                        "stage 1, keys or inputs changed between phases", "artifact")
            self.workloads[seed] = w
            self.state.workload[str(seed)] = w
        return self.workloads[seed]

    def persist(self, trial):
        record = self.files[trial.index]
        save(self.out / "trials" / f"{trial.index:03d}.json", dict(record, trial=asdict(trial)))
        self.state.save(self.out)

    def evaluate(self, trial, seed, role, *, primary=True, trace=False, single=False, expected=None):
        state, env = self.state, self.state.preflight
        candidate = candidate_of(trial)
        if single:
            candidate = Candidate.make(candidate.gpus[:1], options=BASE, stage="reference")
        baseline = trial.index == 0 and not single
        if baseline and len(candidate.gpus) > 1 and (seed, primary, "single") not in self.references:
            self.evaluate(trial, seed, "single_reference", primary=primary, single=True)
        w = self.workload(seed)
        decision = {"json": candidate.decision(state.machine, w, schedule=state.phase == "p3"), "files": {}}
        item = dict(seed=seed, role=role, decision=decision["json"])
        self.files[trial.index]["runs"].append(item)
        self.persist(trial)
        key = (candidate.key, seed)
        if key not in self.compiled:
            c = self.call("compile", decision=decision)
            item["compile"] = c
            check_compile(w, c, candidate)
            self.compiled[key] = c
        c = self.compiled[key]
        if expected is not None:
            for field in ("decision_digest", "model_sha256", "params_sha256"):
                require(c[field] == expected[field], f"{field} changed for seed {seed}", "artifact")
        report = c["stage2_report"]
        uuids = [env["devices"][state.available.index(g)]["uuid"] for g in candidate.gpus]
        item.update(digest=c["decision_digest"], uuids=uuids)
        if role == "screen":
            trial.digest, trial.model_sha256 = c["decision_digest"], c["model_sha256"]
            trial.compile_seconds, trial.uuids = c["compile_seconds"], uuids
            trial.effective = dict(report["cuda_plan"])
            if "logical_parameter_scopes" in report:
                trial.effective["logical_parameter_scopes"] = report["logical_parameter_scopes"]
            schedule = report.get("schedule", {})
            trial.effects = {k: schedule[k] for k in ("tasks", "waits", "inactive", "moved_loads", "changed_forks",
                                                     "split_batches", "paired_sources", "regrouped_sources",
                                                     "ungrouped_sources") if k in schedule}
            if state.phase == "p3":
                save(self.out / "schedule" / f"{trial.index:03d}.json", report)
            signature = (w["id"], c["model_sha256"], c["params_sha256"], tuple(uuids), env["runtime_sha256"])
            if signature in self.seen:
                trial.status = "duplicate"
                trial.detail = trial.reason = f"same bundle, parameters and physical devices as #{self.seen[signature]}"
                return None
            self.seen[signature] = trial.index
        reference = None
        if not single and (not baseline or len(uuids) > 1 or trace):
            kind = "single" if baseline and len(uuids) > 1 else "default"
            reference = self.references[seed, primary, kind]
        args = dict(decision=decision, workload=w["id"], primary_only=primary, screen=primary and not trace,
                    trace=trace, repeats=3, warmup=1, tolerance=1e-3)
        if reference:
            args["reference_digest"] = reference
        self.persist(trial)
        m = item["measure"] = self.call("measure", **args)
        if not m["passed"]:
            err = (m.get("errors") or [dict(stage="verify", message="measurement failed")])[0]
            raise Refusal(err["stage"], err["message"], err.get("field", ""))
        samples = check_measure(w, c, m, env, uuids, primary, reference, trace)
        outputs = [s["output_sha256"] for s in m["sessions"]]
        if reference:
            require(outputs == self.outputs[seed, primary, reference], "reference output mismatch")
        if not trace:
            item["spread"] = (max(samples) - min(samples)) / min(samples)
            item["high_variation"] = item["spread"] > .1
        if single or baseline and not trace:
            self.references[seed, primary, "single" if single else "default"] = c["decision_digest"]
            self.outputs[seed, primary, c["decision_digest"]] = outputs
        if trace:
            save(self.out / "trace" / f"{trial.index:03d}.json", m["trace"])
            trial.diagnostic = {k: m["trace"][k] for k in ("status", "kernel_ns", "copy_kernel_overlap_ns",
                                "host_wait_ns", "unassigned_kernel_ns", "no_gpu_activity_ns") if k in m["trace"]}
        if role == "screen":
            s = m["sessions"][0]
            trial.score_ms, trial.spread = screening(samples)
            trial.status, trial.passed = "done", True
            trial.samples_ms, trial.median_ms = samples, median(samples)
            trial.traffic_bytes, trial.reserved_vram_bytes = s["steady_bytes"], s["reserved_vram_bytes"]
            trial.max_abs_error = s["max_complex"]
            trial.timing = dict(initialization_ms=s["initialization_ms"], first_e2e_ms=s["first_end_to_end_ms"],
                                steady_exec_ms=median(s["steady_samples_ms"]), tail=s["tail"])
        self.persist(trial)
        return samples

    def assess(self, trial, gain):
        best = self.state.best()
        self.evaluate(trial, 17, "screen")
        if trial.status != "done":
            return
        if best is None:
            self.state.baseline = self.state.incumbent = trial.index
        elif trial.score_ms <= best.score_ms*(1-gain):
            trial.promotion = dict(against=best.index, threshold=gain, accepted=False)
            try:
                samples = self.evaluate(best, 17, f"recheck_for_{trial.index}")
                score, _ = screening(samples)
            except Refusal as exc:
                self.persist(best)
                trial.promotion["error"] = exc.record()
                raise Refusal(exc.stage, "incumbent recheck failed: "+exc.detail, "incumbent") from exc
            trial.promotion.update(score_ms=score, samples_ms=samples, accepted=trial.score_ms <= score*(1-gain))
            if trial.promotion["accepted"]:
                self.state.incumbent = trial.index

    def confirm(self, rounds, gain):
        state = self.state
        control = state.trials[0]
        candidates = [t for t in state.trials[1:] if t.passed]
        if not rounds or not candidates:
            return
        selected = sorted(candidates, key=lambda t: t.score_ms) if state.phase == "p3" else [
            state.best() if state.incumbent else min(candidates, key=lambda t: t.score_ms)]
        for t in selected:
            pairs = []
            state.confirmation[str(t.index)] = pairs
            for n in range(rounds):
                pair = dict(round=n+1, order=[0, t.index] if n % 2 == 0 else [t.index, 0])
                pairs.append(pair)
                # Establish the default full output for both keys before any competing full run.
                for idx in pair["order"]:
                    trial = state.trials[idx]
                    times = []
                    try:
                        for seed in (17, 23):
                            times.extend(self.evaluate(trial, seed, f"pair_{t.index}_{n+1}", primary=False))
                        require(len(times) == 18, "incomplete confirmation")
                    except Refusal as exc:
                        pair["error"] = exc.record()
                        self.persist(trial)
                        if idx == 0 or exc.stage == "transport":
                            raise
                        failed(t, exc)
                        self.persist(t)
                        break
                    group = "baseline" if idx == 0 else "candidate"
                    pair[group+"_ms"] = median(times)
                    pair[group+"_spread"] = (max(times) - min(times)) / min(times)
                if "error" in pair:
                    break
                pair["speedup"] = pair["baseline_ms"] / pair["candidate_ms"]
                self.state.save(self.out)
        # Screening chose whom to measure. Only the complete formal rounds choose whom to recommend.
        eligible = [t for t in selected if t.passed and confirmed(state.confirmation[str(t.index)], rounds, gain)]
        # Candidates ran at different times, so rank them by the speedup over their own paired control.
        winner = max(eligible, default=control, key=lambda t: (
            median(p["speedup"] for p in state.confirmation[str(t.index)]), -t.index))
        state.incumbent = winner.index

    def complete_control(self):
        """A screen by itself is insufficient evidence to export a fallback."""
        for seed in (17, 23):
            if (seed, False, "default") not in self.references:
                self.evaluate(self.state.trials[0], seed, "control", primary=False)

    def diagnose(self):
        for t in self.state.trials:
            if t.passed:
                try:
                    self.evaluate(t, 17, "trace", trace=True)
                except Refusal as exc:
                    t.diagnostic = dict(status="failed", error=exc.record())
                    save(self.out / "trace" / f"{t.index:03d}.json", t.diagnostic)
                    if exc.stage == "verify":
                        failed(t, exc)
                        if self.state.incumbent == t.index:
                            self.state.incumbent = 0
                    self.persist(t)
                    if exc.stage == "transport" or exc.stage == "verify" and t.index == 0:
                        raise
                    self.state.pending = {}
                    self.state.errors.append(exc.record())


def failed(t, exc):
    t.status = "refused" if exc.stage in ("decision", "stage2", "target") else "failed"
    t.passed = False
    t.failure, t.failure_stage, t.detail, t.reason = exc.failure, exc.stage, exc.detail, exc.reason()


def run_native_search(client, out, policy, *, phase, machine, variant, max_trials, min_gain,
                      confirm_rounds, launch, base_config, trace, say):
    if (machine != MACHINE or variant or not 0.03 <= min_gain < 1 or max_trials < 1 or confirm_rounds < 0
            or (phase == "p3") != (base_config is not None) or trace and phase != "p3"):
        raise ValueError("invalid native search settings or missing P3 base configuration")
    kind = "llm" if isinstance(policy, ModelPolicy) else "external" if isinstance(policy, ExternalPolicy) else "rule"
    if phase == "compare":
        if kind != "rule" or not confirm_rounds or max_trials < 2:
            raise ValueError("compare requires the rule policy, two trials and formal confirmation")
        max_trials = 2
    state = NativeState("resnet20_native", {}, machine, phase=phase, policy=kind, budget=max_trials,
                        launch=launch, min_gain=min_gain, confirm_rounds=confirm_rounds, stop_reason="running")
    exp = Experiment(client, state, out, say)
    try:
        base = exp.start(base_config)
        if phase == "compare":
            require(len(state.available) >= 2, "compare requires two allocated A800 GPUs", "environment")
        rules = rule_candidates(state, base)
        for index in range(max_trials):
            invalid = ""
            try:
                if index == 0:
                    candidate = base
                elif kind == "rule":
                    candidate = next(rules, None)
                    if candidate is None:
                        state.stop_reason = "exhausted"
                        break
                else:
                    try:
                        candidate, reason = propose(policy, state, base)
                    finally:
                        if kind == "llm":
                            state.model_usage = policy.usage
                    if candidate is None:
                        state.stop_reason = f"policy_stop {reason}"
                        break
            except (EOFError, RuntimeError) as exc:
                raise Refusal("environment", str(exc), "policy") from exc
            except ValueError as exc:
                invalid = str(exc)
                candidate = Candidate.make([], stage=kind)
            trial = NativeTrial(index, dict(asdict(candidate), key=candidate.key), candidate.label, candidate.stage)
            state.trials.append(trial)
            exp.files[index] = dict(runs=[])
            started = monotonic()
            try:
                if invalid:
                    trial.status, trial.failure, trial.reason = "invalid", "invalid_args", invalid
                    trial.detail = invalid
                elif any(t.candidate["key"] == candidate.key for t in state.trials[:-1]):
                    trial.status, trial.reason = "duplicate", "same requested configuration"
                else:
                    exp.assess(trial, min_gain)
            except Refusal as exc:
                failed(trial, exc)
                if index == 0 or exc.stage == "transport" or exc.field == "incumbent":
                    raise
                state.pending = {}
            finally:
                trial.seconds = monotonic() - started
                exp.persist(trial)
                say(f"[{index}] {trial.label} {trial.status} {trial.score_ms or trial.reason}")
        else:
            state.stop_reason = "trial_budget"
        exp.confirm(confirm_rounds, min_gain)
        if confirm_rounds:
            exp.complete_control()
        if phase == "compare":
            pairs = state.confirmation.get("1", [])
            if len(pairs) != confirm_rounds or any("speedup" not in pair for pair in pairs):
                raise Refusal("verify", "incomplete two-GPU comparison: " + state.trials[1].detail)
            state.stop_reason = "compared"
        if trace:
            exp.diagnose()
        if not confirm_rounds:
            state.incumbent = 0
        state.recommendation = dict(candidate=config(candidate_of(state.best())), index=state.incumbent,
                                    reason="confirmed" if state.incumbent else "no confirmed stable improvement")
    except (Refusal, KeyError, TypeError, ValueError, IndexError) as error:
        exc = error if isinstance(error, Refusal) else Refusal("internal", str(error))
        state.errors.append(exc.record())
        state.stop_reason = exc.failure
        state.incumbent = None
        say(f"{exc.stage} {exc.detail}")
    state.save(out)
    if state.recommendation:
        save(out / "recommendation.json", state.recommendation)
    (out / ("comparison.md" if phase == "p3" else "SEARCH.md")).write_text(render(state), encoding="utf-8")
    return state


def render(state):
    lines = [f"# {state.phase.upper()} 原生 ResNet-20 · {state.policy}", "",
             "按主样本筛选值排序。排除首调，两次稳态差幅不超过 10% 时取较小值，否则补测取中位数。"
             "正式复测每组取 6 个会话、18 次稳态 E2E 的中位数。编译器数值状态保持 Unknown。", "",
             "| 序号 | 状态 | 筛选 ms | 编译 s | 预留显存 B | 参数加载 B/次 | 跨卡 P2P / 中转 H2D / D2H B | 最大复误差 | 配置 |",
             "|---|---|---:|---:|---:|---:|---|---:|---|"]
    ranked = sorted(state.trials, key=lambda t: t.score_ms if t.passed else math.inf)
    for t in ranked:
        traffic = " / ".join(str(t.traffic_bytes.get("collective_"+k+"_bytes", "—")) for k in ("p2p", "h2d", "d2h"))
        loads = sum(t.effective["steady_parameter_bytes"]) if t.effective else "—"
        score = f"{t.score_ms:.3f}" if t.passed else "—"
        lines.append(f"| [{t.index}](trials/{t.index:03d}.json) | {t.status} | {score} | {t.compile_seconds or '—'} | "
                     f"{t.reserved_vram_bytes or '—'} | {loads} | {traffic} | {t.max_abs_error} | `{t.label}` |")
    lines += ["", "## 正式复测与异常", ""]
    if state.model_usage:
        lines.append(f"- 模型调用消耗（服务方返回的 token 数） `{json.dumps(state.model_usage)}`。")
    for key, pairs in state.confirmation.items():
        for p in pairs:
            if "speedup" in p:
                lines.append(f"- #{key} 第 {p['round']} 轮，基线 {p['baseline_ms']:.3f} ms，"
                             f"候选 {p['candidate_ms']:.3f} ms，配对加速比 {p['speedup']:.4f}×。"
                             f"两组极差相对最小值分别为 {p['baseline_spread']:.1%} 和 {p['candidate_spread']:.1%}。")
    for t in state.trials:
        if t.failure or t.reason:
            lines.append(f"- #{t.index} {t.failure_stage} {t.reason}。{t.detail[-300:]}")
        if state.phase == "p3" and t.effective:
            lines.append(f"- [#{t.index} 的任务与等待](schedule/{t.index:03d}.json) `{json.dumps(t.effects)}`")
        if t.diagnostic:
            lines.append(f"- [#{t.index} 的独立诊断](trace/{t.index:03d}.json) `{json.dumps(t.diagnostic, ensure_ascii=False)}`")
    if not any(len(t.candidate["gpus"]) == 2 for t in state.trials):
        lines.append("- 本轮没有双卡结果，无法判定双卡兼容性。")
    if state.phase == "p3":
        lines.append("- 诊断跟踪独立于排名。删除 options.schedule_policy 可恢复对照调度。")
    for e in state.errors:
        lines.append(f"- {e['stage']} {e['field']} {e['message'][-400:]}")
    if state.stop_reason == "transport_unknown":
        lines.append("连接状态未知。先核对远端作业与落盘文件，避免重复提交。")
    if state.recommendation:
        lines.append(f"- 入选要求为每轮相对基线至少降低 {state.min_gain:.1%}，计划复测 {state.confirm_rounds} 轮。")
        label = "正式复测稳定通过" if state.incumbent else "没有确认稳定收益，保留对照"
        lines.append(f"\n{label}，推荐 [#{state.incumbent}](recommendation.json)。")
    return "\n".join(lines+[f"\n停止原因 `{state.stop_reason}`。", ""])
