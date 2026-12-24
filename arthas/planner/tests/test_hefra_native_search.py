"""Controller regression from the archived B4.7.3 fixture. All timings here are synthetic."""
from __future__ import annotations

from hashlib import sha256
import io
import json
from pathlib import Path

import pytest

from arthas.planner import backend as cli, native
from arthas.planner.native_policy import BASE, MACHINE, SCHEDULE, ModelPolicy, parse_candidate
from arthas.planner.native_search import screening, Refusal
from arthas.planner.search import Candidate, ExternalPolicy, RulePolicy, run_search
from test_hefra_native import Replay


def digest(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class SearchReplay(Replay):
    def __init__(self, *, fail=None, unstable=False):
        super().__init__()
        self.fail = fail
        self.unstable = unstable
        self.env.update(devices=[dict(physical_device=f"gpu{n}", uuid=f"id{n}", name="A800", sm=80, memory_mib=81920)
                                 for n in (2, 3, 6)], peers={"gpu2->gpu3": True},
                        topology="GPU2 X X X PIX SYS SYS SYS SYS", runtime_lib="/private/lib")
        self.prepared, self.plans, self.measures = {}, {}, []

    def call(self, tool, args):
        if tool == "prepare_workload":
            response = super().call(tool, args)
            self.prepared[self.w["id"]] = self.w, self.gpu
            return response
        self.calls.append(tool)
        if tool == "describe_target":
            return {"ok": True, "result": dict(environment=self.env, sha256="target")}
        decision = args["decision"]["json"]
        target, opts = decision["target"], decision["options"]
        w, fixture = self.prepared[decision["workload"]]
        ranks = len(target["gpus"])
        schedule = opts.get("schedule_policy", {})
        if self.fail == "dual" and ranks == 2:
            return dict(ok=False, errors=[dict(stage="stage2", message="C2S QP plaintexts /secret/path")])
        if self.fail == "lost" and self.measures:
            return dict(ok=False, errors=[dict(stage="transport", message="disconnected")])
        if tool == "compile":
            assert decision["schema"] in ("arthas-hefra-decision/2", "arthas-hefra-decision/3")
            mode = opts["parameter_residency"]
            if mode == "auto":
                mode = "resident" if opts["parameter_budget_bytes"] >= 10 << 30 else "partial"
            effective = dict(parameter_residency=mode, transport=target.get("transport"),
                             async_queues=True, slot_bytes=64, launches_per_rank=[2]*ranks,
                             steady_parameter_bytes=[0 if mode == "resident" else 4]*ranks,
                             initialization_parameter_bytes=[0 if mode == "streaming" else 64]*ranks)
            identity = dict(s1="s1", stage1_root_digest="root", workload=w["id"], allow_research=True,
                            options=dict(opts, backend="cuda"), files=dict(evk_content_ids=w["evk_sha256"], target="t"))
            h = digest([target, effective, schedule])
            vm = dict(slot_bytes=64, bundle_sha256=h, functions=[dict(export=True, results=1,
                      calls={"hal.upload_rank": ranks, "hal.download_like_rank": 1})])
            r = dict(identity=identity, compile_seconds=5., model_sha256=h, decision_digest=digest(identity),
                     params_sha256="parameters", workload=w["id"], hefra=self.env["hefra"], research=True,
                     stage2_report=dict(cuda_plan=effective, devices=target["gpus"], replicas=[], numerical_status="Unknown",
                                        vm=vm, schedule=dict(policy=schedule, waits=4, tasks={"dispatch": 2})))
            self.plans[digest(decision)] = r
            return dict(ok=True, result=r)
        assert tool == "measure"
        self.measures.append(args)
        c = self.plans[digest(decision)]
        plan = c["stage2_report"]["cuda_plan"]
        is_candidate = plan["parameter_residency"] == "partial" or schedule
        ms = 90 if is_candidate else 100
        if self.unstable and not args["primary_only"] and is_candidate:
            ms = 102
        samples = [ms+1, ms] if args["screen"] else [ms-1, ms, ms+1]
        sessions = []
        for i, ref in enumerate(w["samples"][:1 if args["primary_only"] else 3]):
            s = dict(fixture["sessions"][i], **ref)
            s.update(image_seed=i, input_sha256=ref["input_sha256"], output_sha256="words", repeats_bit_exact=True,
                     steady_samples_ms=[t-2 for t in samples], steady_end_to_end_samples_ms=samples,
                     invocations_completed=1+len(samples), steady_parameter_bytes=sum(plan["steady_parameter_bytes"]),
                     initialization_parameter_bytes=sum(plan["initialization_parameter_bytes"]),
                     reference_matched_words=262144)
            if self.fail == "bad" and args.get("reference_digest"):
                s["reference_matched_words"] -= 1
            sessions.append(s)
        result = dict(workload=w["id"], digest=c["decision_digest"], model_sha256=c["model_sha256"],
                      params_sha256=c["params_sha256"], compile_cached=True, numerical_status="Unknown", environment=self.env,
                      reference_digest=args.get("reference_digest"), diagnostic=args["trace"], screen=args["screen"],
                      uuids=["id"+g[-1] for g in target["gpus"]], passed=True, sessions=sessions, trace={"status": "complete"})
        return dict(ok=True, result=result)


def run(tmp_path, client, policy=None, phase="p2", n=6, rounds=1, **kw):
    return run_search(client, benchmark="resnet20_native", variant={}, out=tmp_path, machine=MACHINE,
                      policy=policy or RulePolicy(), phase=phase, max_trials=n, confirm_rounds=rounds,
                      say=lambda _: None, **kw)


def test_screening_is_not_a_median_of_two():
    assert screening([110, 100]) == (100, .1)
    assert screening([130, 100, 105]) == (105, .3)
    with pytest.raises(Refusal):
        screening([130, 100])
    with pytest.raises(Refusal):
        screening([100, float("nan")])


def test_rule_rechecks_and_confirms_even_if_mesh_fails(tmp_path):
    server = SearchReplay(fail="dual")
    s = run(tmp_path, server, rounds=3)
    assert s.stop_reason == "trial_budget" and s.incumbent == 3
    assert [t.status for t in s.trials] == ["done", "duplicate", "done", "done", "refused", "refused"]
    assert s.trials[3].score_ms == 90 and s.trials[3].promotion["accepted"]
    assert s.trials[4].failure_stage == "stage2" and s.trials[4].reason.startswith("C2S")
    assert s.peers_to_test == ["gpu3", "gpu6"]
    assert len(server.measures) == 4+3*2*2
    assert [p["order"] for p in s.confirmation["3"]] == [[0, 3], [3, 0], [0, 3]]
    assert all(p["speedup"] == pytest.approx(100/90) for p in s.confirmation["3"])
    assert json.loads((tmp_path/"recommendation.json").read_text())["index"] == 3
    assert "配对加速比" in (tmp_path/"SEARCH.md").read_text()


def test_unstable_and_no_confirmation_keep_control(tmp_path):
    state = run(tmp_path, SearchReplay(unstable=True), n=4)
    assert state.incumbent == 0 and state.confirmation["3"][0]["speedup"] < 1
    assert run(tmp_path/"screen", SearchReplay(), n=4, rounds=0).incumbent == 0


def test_mismatch_never_ranks_and_transport_stops(tmp_path):
    state = run(tmp_path, SearchReplay(fail="bad"), n=4)
    assert state.incumbent == 0 and state.trials[3].failure == "numerical_fail"
    server = SearchReplay(fail="lost")
    state = run(tmp_path/"lost", server)
    assert state.stop_reason == "transport_unknown" and len(server.measures) == 1
    assert state.pending["tool"] == "compile" and not state.recommendation


def test_p3_fixed_configuration_and_trace_isolation(tmp_path):
    server = SearchReplay()
    s = run(tmp_path, server, phase="p3", base_config=dict(gpus=["gpu2"], options=dict(BASE, parameter_residency="streaming")),
            trace=True)
    assert s.stop_reason == "exhausted" and len(s.trials) == 4
    assert len(s.confirmation) == 3
    assert sum(m["trace"] for m in server.measures) == 4
    assert (tmp_path/"comparison.md").is_file()
    for t in s.trials:
        assert (tmp_path/f"schedule/{t.index:03d}.json").is_file()
        assert (tmp_path/f"trace/{t.index:03d}.json").is_file()
        assert t.samples_ms in ([101, 100], [91, 90])
    assert all("reference_digest" in m for m in server.measures if "schedule_policy" in m["decision"]["json"]["options"])


def test_model_feedback_is_replayable_and_sanitized(tmp_path):
    from arthas.planner.llm.base import Reply, Usage

    class Model:
        model, name = "offline", "fixture"
        calls = []

        def complete(self, request):
            self.calls.append(request)
            assert "/private" not in request.input and "/secret" not in request.input
            assert "evk" not in request.input and "sha256" not in request.input
            if len(self.calls) == 1:
                reply = dict(candidate=dict(gpus=["gpu2", "gpu3"], transport="p2p"))
            elif len(self.calls) == 2:
                assert json.loads(request.input)["trials"][1]["reason"].startswith("C2S")
                reply = dict(candidate=dict(gpus=["gpu2"], options={"parameter_residency": "streaming"}))
            else:
                last = json.loads(request.input)["trials"][-1]
                assert last["effective"]["steady_parameter_bytes"] == [4] and last["score_ms"] == 100
                reply = dict(stop="complete")
            return Reply(text=json.dumps(reply), model="fixture-v2", usage=Usage(input_tokens=12))

    policy = ModelPolicy(tmp_path/"external", Model(), say=lambda _: None)
    s = run(tmp_path, SearchReplay(fail="dual"), policy, rounds=0)
    assert s.stop_reason == "policy_stop complete"
    assert s.model_usage["calls"] == 3 and s.model_usage["input_tokens"] == 36
    assert json.loads((tmp_path/"external/0003-usage.json").read_text())["usage"]["input_tokens"] == 12
    replies = "".join(f.read_text() for f in sorted((tmp_path/"external").glob("*reply.json")))
    replay = ExternalPolicy(tmp_path/"replay", io.StringIO(replies), say=lambda _: None)
    other = run(tmp_path/"replay", SearchReplay(fail="dual"), replay, rounds=0)
    assert [t.status for t in s.trials] == [t.status for t in other.trials]


def test_invalid_replies_use_budget_and_no_execution(tmp_path):
    lines = ['{"candidate":{"gpus":["gpu2"],"options":{"device":"cpu"}}}',
             '{"candidate":{"gpus":["gpu2"],"options":{"parameter_budget_bytes":0}}}',
             '{"candidate":{"gpus":["gpu2"]}}']
    stream = ExternalPolicy(tmp_path/"external", io.StringIO("\n".join(lines)), say=lambda _: None)
    server = SearchReplay()
    s = run(tmp_path, server, policy=stream, n=4)
    assert [t.status for t in s.trials] == ["done", "invalid", "invalid", "duplicate"]
    # Only the control runs, first screened, then verified on both seeds.
    assert [r["screen"] for r in server.measures] == [True, False, False]
    assert all(r["decision"]["json"]["options"] == BASE for r in server.measures)


def test_p3_changes_only_policy_and_launch_uses_requested_count(tmp_path):
    base = Candidate.make(["gpu3"], options=BASE)
    with pytest.raises(ValueError, match="keep"):
        parse_candidate(dict(gpus=["gpu3"], options=dict(BASE, parameter_residency="streaming",
                        schedule_policy=dict(SCHEDULE, batch_limit=10))), ["gpu3"], fixed=base, stage="llm")
    client = cli.client_for("scnet-gpu9", tmp_path/"log", native=True, gpu_count=2, phase="p3", server_script="serve.sh")
    assert "--gres=gpu:2 " in client.command[-1] and "hefra-p3-" in client.command[-1]


def test_skip_zero_load_copy_queues_and_preserve_rationale(tmp_path):
    rows = [
        dict(candidate=dict(gpus=["gpu2"], options={"param_copy_queue": 0})),
        dict(candidate=dict(gpus=["gpu2"], options={"parameter_residency": "auto"})),
        dict(candidate=dict(gpus=["gpu2"], options={"parameter_residency": "auto", "param_copy_queue": 2})),
        dict(candidate=dict(gpus=["gpu2"], options={"parameter_residency": "streaming", "param_copy_queue": 2}),
             hypothesis="observe transfer overlap"),
    ]
    policy = ExternalPolicy(tmp_path/"external", stream=io.StringIO("\n".join(map(json.dumps, rows))), say=lambda _: None)
    server = SearchReplay()
    state = run(tmp_path, server, policy, n=5, rounds=0)
    assert [t.status for t in state.trials] == ["done", "invalid", "duplicate", "invalid", "done"]
    assert server.measures[-1]["decision"]["json"]["provenance"]["hypothesis"] == "observe transfer overlap"


def test_p3_two_rank_control_compares_single_then_fixed_default(tmp_path):
    server = SearchReplay()
    base = dict(gpus=["gpu3", "gpu2"], transport="p2p", options=BASE)
    state = run(tmp_path, server, phase="p3", base_config=base, n=2)
    single, control, changed = server.measures[:3]
    assert single["decision"]["json"]["target"]["gpus"] == ["gpu3"]
    assert control["decision"]["json"]["target"]["gpus"] == base["gpus"]
    assert control["reference_digest"] == server.plans[digest(single["decision"]["json"])]["decision_digest"]
    assert changed["reference_digest"] == state.trials[0].digest
    assert state.trials[1].uuids == ["id3", "id2"] and state.incumbent == 1


def test_full_confirmation_or_trace_mismatch_quarantines_candidate(tmp_path):
    class LateMismatch(SearchReplay):
        def __init__(self, mode):
            super().__init__()
            self.mode = mode

        def call(self, tool, args):
            response = super().call(tool, args)
            if (tool == "measure" and "schedule_policy" in args["decision"]["json"]["options"] and
                    (args["trace"] if self.mode == "trace" else not args["primary_only"])):
                response["result"]["sessions"][0]["reference_matched_words"] = 0
            return response

    for mode in ("confirm", "trace"):
        state = run(tmp_path/mode, LateMismatch(mode), phase="p3", base_config=dict(gpus=["gpu2"], options=BASE),
                    n=2, trace=True)
        assert state.trials[1].failure == "numerical_fail" and state.incumbent == 0
        assert state.recommendation["index"] == 0


class Timed(SearchReplay):
    """Screening and formal times chosen per plan: ``times[label] = (screen ms, [formal ms per round])``."""

    def __init__(self, label, times):
        super().__init__()
        self.label, self.times, self.formal = label, times, {}

    def call(self, tool, args):
        response = super().call(tool, args)
        if tool != "measure":
            return response
        name = self.label(args["decision"]["json"])
        screen, formal = self.times[name]
        ms = screen
        if not args["primary_only"]:
            done = self.formal[name] = self.formal.get(name, 0) + 1
            ms = formal[min((done - 1) // 2, len(formal) - 1)]  # two key seeds per round
        for s in response["result"]["sessions"]:
            samples = [ms + 1, ms] if args["screen"] else [ms - 1, ms, ms + 1]
            s.update(steady_samples_ms=[t - 2 for t in samples], steady_end_to_end_samples_ms=samples)
        return response


def _ranks(decision):
    return len(decision["target"]["gpus"])


@pytest.mark.parametrize("phase", ["compare", "p2"])
def test_formal_rounds_overrule_the_screening_order(tmp_path, phase):
    from arthas.planner.pipeline import export_selection
    server = Timed(_ranks, {1: (100, [100]), 2: (101, [90])})
    if phase == "compare":
        policy, n = None, 2
    else:
        policy = ExternalPolicy(tmp_path/"external", io.StringIO(json.dumps(
            dict(candidate=dict(gpus=["gpu2", "gpu3"], transport="p2p"))) + "\n"), say=lambda _: None)
        n = 2
    state = run(tmp_path, server, policy, phase=phase, n=n, rounds=3)
    assert [t.score_ms for t in state.trials] == [100, 101]
    assert [p["speedup"] for p in state.confirmation["1"]] == [pytest.approx(100/90)]*3
    assert state.incumbent == 1 and state.recommendation["reason"] == "confirmed"
    data = export_selection(state, tmp_path, tmp_path)
    assert data["status"] == "confirmed" and data["candidate"]["gpus"] == ["gpu2", "gpu3"]
    assert json.loads((tmp_path/"selection.json").read_text())["uuids"] == ["id2", "id3"]


@pytest.mark.parametrize("formal", [[90, 90, 98], [100]])
def test_one_round_below_the_threshold_keeps_the_control(tmp_path, formal):
    state = run(tmp_path, Timed(_ranks, {1: (100, [100]), 2: (90, formal)}), phase="compare", n=2, rounds=3)
    assert len(state.confirmation["1"]) == 3 and state.incumbent == 0
    assert state.recommendation["reason"] != "confirmed"


def _schedule(decision):
    policy = decision["options"].get("schedule_policy")
    return "control" if policy is None else "batch" if set(policy) == {"version", "scope", "batch_limit"} else "other"


@pytest.mark.parametrize("batch,other,winner", [
    ((80, [95]), (90, [85]), "other"),       # the screening favourite is not the formal one
    ((80, [90, 90, 99]), (90, [96]), "other"),  # the favourite misses one round, the other passes all
    ((80, [90]), (90, [90]), "batch"),       # tie: the earlier trial
])
def test_p3_picks_the_best_fully_confirmed_schedule(tmp_path, batch, other, winner):
    server = Timed(_schedule, {"control": (100, [100]), "batch": batch, "other": other})
    state = run(tmp_path, server, phase="p3", base_config=dict(gpus=["gpu2"], options=BASE), n=3, rounds=3)
    names = [_schedule({"options": dict(t.candidate["options"])}) for t in state.trials]
    assert names == ["control", "batch", "other"] and set(state.confirmation) == {"1", "2"}
    assert names[state.incumbent] == winner == names[state.recommendation["index"]]
