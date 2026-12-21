"""Shared Python and command line interface to the source-tree planner."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import io
import json
from pathlib import Path

from .backend import Connection, connect
from .client import PlanServerError
from .native_policy import MACHINE, ModelPolicy, config, parse_candidate
from .native_search import Refusal, save
from .pipeline import export_selection, read, run_full, validate_selection, verify_selection
from .search import ExternalPolicy, RulePolicy, candidate_of, run_search

NATIVE = "resnet20_native"
BENCHMARKS = (NATIVE, "bsgs_conv_block", "resnet20_stage")
PHASES = ("p1", "p2", "p3", "full", "compare")
REPORTS = dict(p1="REPORT.md", p2="SEARCH.md", p3="comparison.md", compare="SEARCH.md", generic="SEARCH.md")


@dataclass(frozen=True)
class PlanRequest:
    out: Path
    benchmark: str = NATIVE
    variant: dict = field(default_factory=dict)
    phase: str = "p1"
    machine: str | None = None
    policy: str = "rule"
    max_trials: int = 16
    min_gain: float = .03
    confirm_rounds: int = 3
    repeats: int | None = None
    warmup: int = 1
    primary_only: bool = False
    trace: bool = False
    base_config: Path | dict | None = None
    replay: Path | None = None
    provider: str = "openai"
    model: str = ""
    connection: Connection = field(default_factory=Connection)

    @property
    def mode(self):
        return self.phase if self.benchmark == NATIVE else "generic"

    def validate(self):
        if self.benchmark not in BENCHMARKS or self.phase not in PHASES or not isinstance(self.variant, dict):
            raise ValueError("invalid benchmark, phase or variant")
        if self.policy not in ("rule", "external", "llm"):
            raise ValueError("expected rule, external or llm")
        if (self.max_trials < 1 or self.confirm_rounds < 0 or not 0 <= self.min_gain < 1
                or self.repeats is not None and self.repeats < 1 or self.warmup < 0):
            raise ValueError("invalid search budget, gain or sample counts")
        if self.mode == "generic":
            if self.phase != "p1" or self.policy == "llm":
                raise ValueError("native phases and llm require resnet20_native")
        elif (self.variant or self.min_gain < .03 or self.repeats not in (None, 3) or self.warmup != 1):
            raise ValueError("native requires fixed inputs, one warmup, 3 steady calls and min_gain >= .03")
        if self.machine not in (None, "1x_a800_pcie" if self.mode == "p1" else MACHINE):
            raise ValueError("machine does not match benchmark or phase")
        if self.mode in ("p1", "compare") and self.policy != "rule":
            raise ValueError("P1 and compare are fixed rule runs")
        if self.mode == "compare" and (self.max_trials < 2 or not self.confirm_rounds):
            raise ValueError("compare requires two trials and formal confirmation")
        if self.primary_only and self.mode != "p1" or self.trace and self.mode not in ("p3", "full"):
            raise ValueError("--primary-only requires P1 and --trace requires P3 or full")
        if self.replay is not None and self.policy != "external":
            raise ValueError("replay requires external policy")
        self.connection.validate(self.mode)
        if (self.mode == "p3") != (self.base_config is not None):
            raise ValueError("provide --base-config for P3 only")
        if self.base_config is not None:
            data = self.base_config if isinstance(self.base_config, dict) else read(self.base_config)
            if not isinstance(data, dict):
                raise ValueError("expected a P2 candidate object")
            base = data.get("candidate", data)
            parse_candidate(base, [f"gpu{i}" for i in range(8)], stage="baseline")
            return base


@dataclass
class PlanResult:
    status: str
    stop_reason: str
    report: Path
    baseline: dict | None = None
    candidate: dict | None = None
    confirmation: dict = field(default_factory=dict)
    selection: Path | None = None
    artifacts: dict = field(default_factory=dict)
    phase: str = ""

    @property
    def ok(self):
        return self.status not in ("failed", "transport_unknown")

    def write(self, out):
        data = asdict(self)
        data["report"] = str(self.report)
        data["selection"] = str(self.selection) if self.selection else None
        save(out / "result.json", data)
        return self


def fresh(out):
    path = Path(out).resolve()
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"choose a new or empty output directory: {path}")
    return path


def allocation(server, count=None):
    response = server.call("describe_target", dict(target=f"hefra:arthas/plan_server/machines/{MACHINE}.toml",
                                                    allocation=True))
    if not response["ok"]:
        error = response["errors"][0]
        raise Refusal(error["stage"], error["message"])
    devices = list(response["result"].get("visible_gpus", {}))
    if not devices or count is not None and len(devices) != count:
        raise Refusal("environment", "server did not confirm the requested GPU allocation")
    return devices


def replay_stream(path):
    if path is None:
        return None
    path = Path(path)
    if path.is_dir():
        replies = sorted(path.glob("*-reply.json"))
        if not replies:
            raise ValueError(f"no recorded replies in {path}")
        return io.StringIO("".join(json.dumps(read(p)) + "\n" for p in replies))
    return io.StringIO(path.read_text(encoding="utf-8"))


def _failure(out, exc):
    lost = isinstance(exc, PlanServerError) or isinstance(exc, Refusal) and exc.stage == "transport"
    status = "transport_unknown" if lost else "failed"
    name = out / "error.json"
    save(name, dict(status=status, error=str(exc)))
    return PlanResult(status, str(exc), name).write(out)


def _result(state, phase, directory, request, out):
    status = "transport_unknown" if state.stop_reason.startswith("transport_unknown") else "failed"
    baseline = config(candidate_of(state.trials[state.baseline])) if state.baseline is not None else None
    result = PlanResult(status, state.stop_reason, directory / REPORTS[phase], baseline=baseline,
                        confirmation=state.confirmation, phase=phase)
    if state.best() is None or status == "transport_unknown":
        return result
    result.candidate = config(candidate_of(state.best()))
    if phase == "p1":
        result.status = "screened" if request.primary_only else "verified"
        result.artifacts = {str(r["seed"]): {k: r["compile"].get(k) for k in ("model", "model_sha256", "params",
                             "params_sha256", "decision_digest")} for r in read(directory / "baseline.json")["runs"]}
    elif not request.confirm_rounds:
        result.status = "screened"
    elif phase == "generic":
        result.status = "confirmed" if state.incumbent != state.baseline else "retained"
    else:
        if phase == "compare":
            from .comparison import summarize
            summary = summarize(state, directory)
            single, dual = summary["single"], summary["dual"]
            with result.report.open("a", encoding="utf-8") as report:
                report.write(f"\n## 单卡与双卡 A800 对照\n\n"
                             f"各 {single['steady_count']} 次稳态调用，E2E 中位数分别为 "
                             f"{single['e2e_ms']:.3f} ms 和 {dual['e2e_ms']:.3f} ms。"
                             f"双卡相对单卡延迟变化 {summary['relative_latency_change']:+.2%}，"
                             f"加速比 {summary['speedup']:.4f}×。6 个输入的密文逐字一致。"
                             f"每个会话的初始化加首调中位数为 {single['initialization_plus_first_ms']:.3f} ms"
                             f" 和 {dual['initialization_plus_first_ms']:.3f} ms。"
                             " [原始稳态样本](samples.csv) · [统计](comparison.json)\n")
        data = export_selection(state, directory, out)
        result.status, result.selection = data["status"], out / "selection.json"
        result.artifacts = {k: row["artifact"] for k, row in data["seeds"].items()}
    return result


def _logger(out, callback):
    def say(line):
        with (out / "search.log").open("a", encoding="utf-8") as log:
            print(line, file=log)
        if callback:
            callback(line)
    return say


def plan(request: PlanRequest, *, backend=None, llm=None, progress=None) -> PlanResult:
    """Run a fresh experiment. Injected clients remain owned by their caller."""
    base = request.validate()
    mode = request.mode
    if request.policy == "llm" and llm is None:
        from .llm.openai_compat import OpenAICompatClient
        llm = OpenAICompatClient(provider=request.provider, model=request.model, max_retries=0)
        ok, why = llm.available()
        if not ok:
            raise ValueError(why)
    out = fresh(request.out)
    say = _logger(out, progress)
    conn = request.connection
    launch = dict(phase=mode, remote=conn.remote, gpu_count=conn.count(mode), time_limit=conn.time_limit)

    def search(phase, directory, launch, base_config=None):
        gpus = allocation(server, launch["gpu_count"]) if phase == "generic" else None
        if request.policy == "llm":
            policy = ModelPolicy(directory / "external", llm, say=say)
        elif request.policy == "external":
            path = request.replay
            if path is not None and mode == "full":
                path = Path(path) / phase / "external"
            policy = ExternalPolicy(directory / "external", stream=replay_stream(path), say=say)
        else:
            policy = RulePolicy(gpus=gpus) if gpus else RulePolicy()
        return run_search(server, benchmark=request.benchmark, variant=request.variant, out=directory,
                          machine="1x_a800_pcie" if phase == "p1" else MACHINE, policy=policy, phase=phase,
                          base_config=base_config, primary_only=request.primary_only, trace=request.trace and phase == "p3",
                          launch=launch, repeats=request.repeats or 5, warmup=request.warmup, max_trials=request.max_trials,
                          min_gain=request.min_gain, confirm_rounds=request.confirm_rounds, say=say, available=gpus)

    try:
        with connect(conn, out, mode, backend) as server:
            if mode == "full":
                phases, source, note = run_full(server, out, launch, search, say)
                result = _result(phases[source], source, out / source, request, out)
                result.report = out / "REPORT.md"
                lines = ["# Arthas · 原生 ResNet-20", "", f"结果 `{result.status}`，来源 `{source}`。", ""]
                for phase, state in phases.items():
                    lines.append(f"- [{phase.upper()}]({phase}/{REPORTS[phase]})  `{state.stop_reason}`")
                if result.selection:
                    lines.append("- [选定配置和两套密钥的执行记录](selection.json)")
                result.report.write_text("\n".join(lines + ["", note, ""]), encoding="utf-8")
            else:
                result = _result(search(mode, out, launch, base), mode, out, request, out)
        return result.write(out)
    except (Refusal, PlanServerError, EOFError, OSError, ValueError) as exc:
        return _failure(out, exc)


def apply(selection, *, out, backend=None, connection=Connection(), progress=None) -> PlanResult:
    """Rebind and run a selected native plan, without a policy or model."""
    data = read(selection)
    validate_selection(data)
    connection.validate("apply")
    out = fresh(out)
    launch = dict(remote=connection.remote, gpu_count=connection.count("apply"))
    try:
        with connect(connection, out, "apply", backend) as server:
            state, artifacts = verify_selection(server, data, out, launch, _logger(out, progress))
    except (Refusal, PlanServerError, OSError) as exc:
        return _failure(out, exc)
    status = state.stop_reason if state.stop_reason in ("verified", "transport_unknown") else "failed"
    return PlanResult(status, state.stop_reason, out / "verification.json", phase="apply",
                      candidate=data["candidate"] if state.best() else None, artifacts=artifacts).write(out)
