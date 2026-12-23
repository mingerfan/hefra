"""Arthas -> hefra search: policy, judging, records (fake server), and the real MCP client (local plan_server)."""
import io
import json
from pathlib import Path

import pytest

from arthas.planner.client import local_client
from arthas.planner.search import Candidate, ExternalPolicy, RulePolicy, run_search

ROOT = Path(__file__).resolve().parents[3]
HEFRA = ROOT


class FakeServer:
    """Canned plan_server: time falls with GPUs up to 4; host_staged is refused; online_gpu fails numerically."""

    def __init__(self):
        self.calls = []

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "prepare_workload":
            return {"ok": True, "result": {"id": "w1", "s1": "/srv/model.s1", "s1_sha256": "ab" * 32,
                                           "evk_content_ids": "/srv/evk.json", "ring_degree": 32768, "depth": 4,
                                           "stats": {"rotation_steps": [1, 2]}, "seconds": {"stage1": 1, "keys": 2}}}
        decision = arguments["decision"]["json"]
        gpus, opts = decision["target"]["gpus"], decision["options"]
        transport = decision["target"].get("transport")
        if name == "compile":
            if transport == "host_staged":
                return {"ok": False, "errors": [{"stage": "stage2", "type": "ValueError", "message": "no route"}]}
            bundle = json.dumps([gpus, transport, sorted(opts.items())])
            return {"ok": True, "result": {"decision_digest": "d" * 64, "model_sha256": bundle}}
        median = {1: 100.0, 2: 60.0, 4: 50.0, 8: 55.0}[len(gpus)]
        if opts.get("async_queues") is True:
            median *= 0.9
        if gpus == ["gpu0", "gpu4"] or gpus == ["gpu0", "gpu1", "gpu4", "gpu5"]:
            median *= 1.2
        passed = opts.get("encode_route") != "online_gpu"
        return {"ok": True, "result": {"median_ms": median, "spread": 0.01,
                                       "samples_ms": [median] * arguments["repeats"],
                                       "model_sha256": json.dumps([gpus, transport, sorted(opts.items())]),
                                       "max_abs_error": 1e-9 if passed else 1e-3, "passed": passed,
                                       "reserved_vram_bytes": 1, "traffic_bytes": {}}}


def test_candidate_decision_shape():
    c = Candidate.make(["gpu0", "gpu1"], "p2p", {"num_slots": 4})
    d = c.decision("m", {"s1": "/x.s1", "s1_sha256": "s", "evk_content_ids": "/e.json"})
    assert d["target"] == {"base": "hefra:arthas/plan_server/machines/m.toml", "gpus": ["gpu0", "gpu1"],
                           "transport": "p2p"}
    assert d["options"] == {"num_slots": 4} and d["evk_content_ids"] == "/e.json"
    assert Candidate.make(["gpu3"], "p2p").transport is None
    with pytest.raises(ValueError):
        Candidate.make(["gpu0"], options={"colour": 1})


def test_rule_search_keeps_the_measured_best(tmp_path):
    server = FakeServer()
    state = run_search(server, benchmark="bsgs_conv_block", variant={}, machine="m", out=tmp_path,
                       policy=RulePolicy(), repeats=3, max_trials=30, confirm_rounds=2, say=lambda _: None)
    labels = [t.label for t in state.trials]
    assert labels[0] == "1gpu-0" and state.baseline == 0
    best = state.trials[state.incumbent]
    assert best.candidate["gpus"] == ["gpu0", "gpu1", "gpu2", "gpu3"] and ("async_queues", True) in \
        [tuple(o) for o in best.candidate["options"]]
    refused = [t for t in state.trials if t.status == "refused"]
    assert refused and all(t.failure == "compile_error" and "stage2" in t.detail for t in refused)
    failed = [t for t in state.trials if t.failure == "numerical_fail"]
    assert failed and all(t.index != state.incumbent for t in failed)
    assert state.confirmation["speedup"] == pytest.approx(100 / 45, rel=1e-3)
    assert (tmp_path / "SEARCH.md").read_text().count("| ") > 10
    assert len(list((tmp_path / "trials").glob("*.json"))) == len(state.trials)
    saved = json.loads((tmp_path / "state.json").read_text())
    assert saved["incumbent"] == state.incumbent


def test_external_policy_round_trip(tmp_path):
    replies = io.StringIO('{"candidate": {"gpus": ["gpu0", "gpu1"], "transport": "p2p"}, "hypothesis": "two"}\n'
                          '{"stop": "enough"}\n')
    state = run_search(FakeServer(), benchmark="bsgs_conv_block", variant={}, machine="m", out=tmp_path,
                       policy=ExternalPolicy(tmp_path / "ext", stream=replies, say=lambda _: None),
                       confirm_rounds=0, say=lambda _: None)
    assert [t.label for t in state.trials] == ["2gpu-0+1-p2p"] and state.stop_reason == "exhausted"
    request = json.loads((tmp_path / "ext" / "0002-request.json").read_text())
    assert request["trials"][0]["median_ms"] == 60.0


def test_identical_bundle_on_identical_gpus_is_not_measured_again(tmp_path):
    class Auto(FakeServer):
        """async_queues=True is what auto picks: the same bundle as the baseline."""
        def call(self, name, arguments):
            env = super().call(name, arguments)
            if name == "compile" and env["ok"]:
                d = arguments["decision"]["json"]
                same = d["options"] in ({}, {"async_queues": True})
                env["result"]["model_sha256"] = ("base" if same else repr(sorted(d["options"].items()))) + \
                    "-".join(d["target"]["gpus"])
            return env
    server = Auto()
    state = run_search(server, benchmark="bsgs_conv_block", variant={}, machine="m", out=tmp_path,
                       policy=RulePolicy(card_counts=()), confirm_rounds=0, say=lambda _: None)
    dup = [t for t in state.trials if t.status == "duplicate"]
    assert [t.label for t in dup] == ["1gpu-0-async_queues=True"] and dup[0].detail == "same bundle and GPUs as #0"
    measured = [a["decision"]["json"]["options"] for n, a in server.calls if n == "measure"]
    assert {"async_queues": True} not in measured and state.incumbent == 0


def test_transport_loss_stops_the_search(tmp_path):
    class Dead(FakeServer):
        def call(self, name, arguments):
            if name == "compile":
                return {"ok": False, "errors": [{"stage": "transport", "message": "closed"}]}
            return super().call(name, arguments)
    state = run_search(Dead(), benchmark="bsgs_conv_block", variant={}, machine="m", out=tmp_path,
                       policy=RulePolicy(), say=lambda _: None)
    assert len(state.trials) == 1 and state.stop_reason.startswith("transport_unknown")


def test_real_client_against_local_plan_server(tmp_path, monkeypatch):
    # The child finds its sources by itself and never picks up a package from the caller's path.
    (tmp_path / "shadow/arthas").mkdir(parents=True)
    (tmp_path / "shadow/arthas/__init__.py").write_text("raise ImportError('wrong arthas')")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "shadow"))
    monkeypatch.chdir(tmp_path)
    with local_client(HEFRA, tmp_path / "plan", log=tmp_path / "server.log", timeout=120) as client:
        assert client.server_info["serverInfo"]["name"] == "hefra-arthas-plan"
        names = [t["name"] for t in client.list_tools()]
        assert "measure" in names and "prepare_workload" in names
        env = client.call("describe_target", {"target": {"base": "hefra:arthas/plan_server/machines/"
                                                                  "scnet_gpu9_8x_a800_pcie.toml",
                                                         "gpus": ["gpu0", "gpu4"], "transport": "p2p"}})
        assert env["ok"] and [d["id"] for d in env["result"]["target"]["devices"]] == ["cpu", "gpu0", "gpu4"]
        bad = client.call("validate", {"decision": str(tmp_path / "missing")})
        assert not bad["ok"] and bad["errors"][0]["stage"] == "decision"
