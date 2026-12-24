"""End-to-end controller tests. The HEFRA timings below are fixtures."""
from dataclasses import replace
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from arthas.planner import Connection, PlanRequest, apply, plan
from arthas.planner.native import ROOT
from test_hefra_native import Replay
from test_hefra_native_search import SearchReplay
from test_hefra_search import FakeServer


class Combined:
    def __init__(self, change=False):
        self.p1, self.search = Replay(), SearchReplay()
        if not change:
            self.p1.env["uuid"] = self.search.env["devices"][0]["uuid"]
        self.pins = []

    def call(self, tool, args):
        if tool == "describe_target":
            self.current = self.p1 if args.get("first_visible") else self.search
        if tool in ("describe_target", "measure"):
            self.pins.append(args.get("first_visible"))
        return self.current.call(tool, args)


def test_full_single_connection_with_p3_fallback(tmp_path):
    backend = Combined()
    r = plan(PlanRequest(tmp_path, phase="full", max_trials=4, confirm_rounds=1), backend=backend)
    assert r.status == "confirmed" and r.phase == "p2" and r.report.is_file()
    assert backend.pins[:3] == [True] * 3 and not any(backend.pins[3:])
    assert json.loads((tmp_path / "p3/recommendation.json").read_text())["index"] == 0
    assert json.loads(r.selection.read_text())["candidate"] == r.candidate
    assert set(r.artifacts) == {"17", "23"}


def test_full_stops_on_changed_allocation(tmp_path):
    backend = Combined(change=True)
    r = plan(PlanRequest(tmp_path, phase="full", max_trials=2), backend=backend)
    assert r.status == "failed" and r.selection is None
    assert backend.search.calls == ["describe_target"]
    assert not (tmp_path / "p3").exists()


def test_compare_complete_pairs_even_without_speedup(tmp_path):
    r = plan(PlanRequest(tmp_path, phase="compare"), backend=SearchReplay())
    assert r.status == "retained" and r.candidate["gpus"] == ["gpu2"]
    assert [p["order"] for p in r.confirmation["1"]] == [[0, 1], [1, 0], [0, 1]]
    assert r.selection.is_file()
    assert len((tmp_path / "samples.csv").read_text().splitlines()) == 109
    assert json.loads((tmp_path / "comparison.json").read_bytes())["verified_input_count"] == 6
    assert json.loads((tmp_path / "selected/23/decision.json").read_bytes())["workload"] == "w23"
    with pytest.raises(ValueError, match="empty"):
        plan(PlanRequest(tmp_path, phase="compare"), backend=SearchReplay())


@pytest.mark.parametrize("fail", ["bad", "lost", "dual"])
def test_incomplete_comparison_never_releases_selection(tmp_path, fail):
    r = plan(PlanRequest(tmp_path, phase="compare"), backend=SearchReplay(fail=fail))
    assert r.status == ("transport_unknown" if fail == "lost" else "failed")
    assert r.selection is None and not (tmp_path / "selection.json").exists()
    if fail == "lost":
        assert json.loads((tmp_path / "state.json").read_text())["pending"]["tool"] == "compile"


def test_apply_two_rank_schedule_recreates_all_references(tmp_path):
    r = plan(PlanRequest(tmp_path / "plan", phase="p3", max_trials=2, confirm_rounds=1,
                         base_config=dict(gpus=["gpu2", "gpu3"], transport="p2p")), backend=SearchReplay())
    assert r.status == "confirmed" and "schedule_policy" in r.candidate["options"]
    data = json.loads(r.selection.read_bytes())
    for seed in data["seeds"].values():
        seed["decision"]["s1"]["path"] = "/stale/file"
        seed["artifact"]["directory"] = "/stale/workspace"
    r.selection.write_text(json.dumps(data))
    server = SearchReplay()
    check = apply(r.selection, out=tmp_path / "verify", backend=server)
    assert check.status == "verified" and len(server.measures) == 6
    assert all(len(row["samples_ms"]) == 9 for row in check.artifacts.values())
    assert all(not row["screen"] and not row["primary_only"] for row in server.measures)
    for i, row in enumerate(server.measures):
        d = row["decision"]["json"]
        assert "stale" not in d["s1"]["path"]
        assert ("reference_digest" in row) == (len(d["target"]["gpus"]) == 2)
        assert ("schedule_policy" in d["options"]) == (i >= 4)
    assert json.loads(check.report.read_bytes())["model_calls"] == 0


@pytest.mark.parametrize("field", ["runtime_sha256", "target_sha256", "uuids", "inputs", "outputs"])
def test_apply_detects_changes(tmp_path, field):
    r = plan(PlanRequest(tmp_path / "search", phase="p2", max_trials=1), backend=SearchReplay())
    data = json.loads(r.selection.read_bytes())
    if field == "inputs":
        data["seeds"]["17"]["binding"]["inputs"] = []
    elif field == "outputs":
        data["seeds"]["17"]["artifact"]["outputs"][0] = "changed"
    else:
        data[field] = "changed"
    r.selection.write_text(json.dumps(data))
    server = SearchReplay()
    check = apply(r.selection, out=tmp_path / "verify", backend=server)
    assert check.status == "failed" and check.candidate is None
    if field != "outputs":
        assert "compile" not in server.calls


def test_external_replay_only_screens_and_remeasures(tmp_path):
    replies = tmp_path / "proposals.jsonl"
    replies.write_text('{"candidate":{"gpus":["gpu2","gpu3"],"transport":"p2p"}}\n{"stop":"done"}\n')
    request = PlanRequest(tmp_path / "search", phase="p2", policy="external", replay=replies, confirm_rounds=0)
    r = plan(request, backend=SearchReplay())
    assert r.status == "screened" and r.selection is None
    server = SearchReplay()
    other = plan(replace(request, out=tmp_path / "other", replay=request.out / "external"), backend=server)
    assert other.status == "screened" and len(server.measures) == 2


class Generic(FakeServer):
    def call(self, name, args):
        if name == "describe_target":
            return dict(ok=True, result=dict(visible_gpus={"gpu3": "a", "gpu5": "b", "gpu6": "c"}))
        return super().call(name, args)


def test_generic_uses_visible_gpus(tmp_path):
    server = Generic()
    r = plan(PlanRequest(tmp_path, benchmark="bsgs_conv_block"), backend=server)
    assert r.status == "confirmed"
    for tool, args in server.calls:
        if tool == "compile":
            assert set(args["decision"]["json"]["target"]["gpus"]) <= {"gpu3", "gpu5", "gpu6"}


@pytest.mark.parametrize("error", ["transport", "short", "slow"])
def test_generic_confirmation_fails_closed(tmp_path, error):
    class Server(Generic):
        calls_to_measure = 0

        def call(self, name, args):
            response = super().call(name, args)
            if name == "measure":
                self.calls_to_measure += 1
                if self.calls_to_measure == 4:
                    if error == "transport":
                        return dict(ok=False, errors=[dict(stage=error, message="lost")])
                    if error == "short":
                        response["result"]["samples_ms"].pop()
                    else:
                        response["result"]["median_ms"] = 125
            return response

    server = Server()
    r = plan(PlanRequest(tmp_path, benchmark="resnet20_stage", max_trials=2), backend=server)
    assert r.status == dict(transport="transport_unknown", short="failed", slow="retained")[error]
    if error != "slow":
        assert server.calls_to_measure == 4 and r.candidate is None


def test_external_cli_roundtrip_via_stdio(tmp_path):
    """A separate MCP process owns all tools, including the synthetic GPU fixture."""
    script = tmp_path / "server.sh"
    tests = Path(__file__).parent.resolve()
    cmd = f'''import sys, os
assert 'OPENAI_API_KEY' not in os.environ
sys.path.insert(0, {str(tests)!r})
from test_hefra_native_search import SearchReplay
from arthas.plan_server.mcp import serve
server = SearchReplay()
server.tools = dict.fromkeys(['describe_target','prepare_workload','compile','measure'])
serve(server)
'''
    # Reuse the test dependencies, including pytest if running from an isolated venv.
    script.write_text("exec " + shlex.join([sys.executable, "-BP", "-c", cmd]) + "\n")
    base = [sys.executable, "-BP", "-m", "hefra", "arthas"]
    env = dict(os.environ, OPENAI_API_KEY="dummy-secret")
    # The CLI strips parent PYTHONPATH to avoid name collisions. Add test-only paths in the fake launcher.
    script.write_text("export PYTHONPATH=" + shlex.quote(os.pathsep.join([str(ROOT), *sys.path])) + "\n"
                      + script.read_text())
    for action, flags in (("search", ["--phase", "compare", "--confirm-rounds", "1"]),
                          ("apply", ["--selection", str(tmp_path / "search/selection.json")])):
        out = tmp_path / action
        result = subprocess.run([*base, action, "--remote", "mcp", "--server-script", str(script),
                                 "--out", str(out), *flags], capture_output=True, text=True, env=env, timeout=60)
        assert result.returncode == 0, result.stderr + result.stdout
        assert json.loads((out / "result.json").read_text())["status"] in ("retained", "verified")
        assert all("dummy-secret" not in p.read_text() for p in out.rglob("*.json"))


@pytest.mark.parametrize("settings", [
    {"phase": "compare", "confirm_rounds": 0},
    {"phase": "p1", "policy": "llm"},
    {"phase": "p2", "trace": True},
    {"phase": "p3"},
    {"phase": "full", "primary_only": True},
    {"phase": "compare", "connection": Connection(gpu_count=1)},
    {"phase": "compare", "connection": Connection(remote="scnet-gpu9")},
    {"benchmark": "resnet20_stage", "policy": "llm"},
])
def test_invalid_request_does_not_open_connection(tmp_path, settings):
    with pytest.raises(ValueError):
        plan(PlanRequest(tmp_path, **settings), backend=object(), llm=object())
    assert not list(tmp_path.iterdir())


def test_model_contract_and_failed_response(tmp_path, monkeypatch):
    from arthas.planner.llm.base import LLMError, Request
    from arthas.planner.llm.openai_compat import OpenAICompatClient

    client = OpenAICompatClient(api_key="do-not-log")
    assert client.model == "gpt-6.2-sol"
    request = Request("proposal", "inputs", max_output_tokens=900)
    body = client._payload(request, client.model)
    assert body["max_completion_tokens"] == 900 and "max_tokens" not in body and "temperature" not in body
    assert OpenAICompatClient(model="override").model == "override"

    def fail(request):
        raise LLMError("do-not-log")

    monkeypatch.setattr(client, "complete", fail)
    result = plan(PlanRequest(tmp_path, phase="p2", policy="llm"), backend=SearchReplay(), llm=client)
    assert result.status == "failed" and result.selection is None
    assert json.loads((tmp_path / "external/0001-usage.json").read_bytes())["failure"] == "LLMError"
    assert all("do-not-log" not in p.read_text() for p in tmp_path.rglob("*") if p.is_file())


def test_compare_checks_evidence_before_export(tmp_path):
    class Changed(SearchReplay):
        def call(self, tool, args):
            response = super().call(tool, args)
            if tool == "measure" and not args["screen"] and args.get("reference_digest"):
                response["result"]["sessions"][0]["output_sha256"] = "different"
            return response

    result = plan(PlanRequest(tmp_path, phase="compare", confirm_rounds=1), backend=Changed())
    assert result.status == "failed" and not (tmp_path / "selection.json").exists()


def test_cli_unavailable_in_packaged_mode(monkeypatch, capsys):
    from hefra import __main__ as launcher

    monkeypatch.setattr(launcher, "is_packaged_install", lambda: True)
    assert launcher.main(["arthas", "--help"]) == 1
    assert "source checkout" in capsys.readouterr().err
