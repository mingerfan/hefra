"""Isolated source-layout experiment. No GPU, training data or online model calls."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from arthas.plan_server import workspace
from arthas.plan_server.tools import PlanServer
from arthas.planner.client import PlanClient, local_command
from arthas.planner.native_policy import MACHINE
from arthas.planner.search import RulePolicy, run_search
from test_hefra_native_search import SearchReplay


def test_rule_search_through_server(tmp_path):
    """Keep real argument checks and dispatch. Replace tool results with synthetic fixtures."""
    server = PlanServer(tmp_path / "plan")
    for phase in ("p2", "p3"):
        replay = SearchReplay()
        for name in ("describe_target", "prepare_workload", "compile", "measure"):
            def answer(server, args, tool=name):
                return replay.call(tool, args)["result"]
            server.tools[name] = replace(server.tools[name], handler=answer)
        base = None
        if phase == "p3":
            base = json.loads((tmp_path / "p2/recommendation.json").read_text())["candidate"]
        state = run_search(server, benchmark="resnet20_native", variant={}, machine=MACHINE,
                           phase=phase, base_config=base, out=tmp_path / phase, policy=RulePolicy(),
                           max_trials=4, confirm_rounds=1, say=lambda text: None)
        assert state.incumbent is not None and not state.errors, state.errors
        assert {"compile", "measure", "describe_target", "prepare_workload"} <= set(replay.calls)
        result = json.loads((tmp_path / phase / "recommendation.json").read_text())
        assert result == state.recommendation
        if phase == "p2":
            assert result["index"] == 3
        else:
            # This fixture makes all schedules tie once P2 picked partial residency.
            assert len(state.trials) == 4
            for trial in state.trials[1:]:
                assert trial.status == "done"
                options = dict(trial.candidate["options"])
                assert options.pop("schedule_policy")["scope"] == "inference"
                assert options == base["options"]
            assert result["candidate"] == base and result["index"] == 0


@pytest.mark.parametrize("reserved", ["planner", "plan_server"])
def test_reservations_survive_staging(tmp_path, monkeypatch, reserved):
    monkeypatch.setattr(workspace, "HEFRA_ROOT", tmp_path)
    dest = tmp_path / "arthas" / reserved
    dest.mkdir(parents=True)
    sentinel = dest / "test.txt"
    sentinel.write_text("protected")
    server = PlanServer(tmp_path / "plan")
    assert not server.call("open_workspace", dict(name=reserved, slot="mlir_pass.stage2_flow"))["ok"]
    assert not server.call("open_workspace", dict(name=reserved, slot="mlir_pass.stage2_flow", reset=True))["ok"]
    with pytest.raises(workspace.SlotError):
        workspace.load(server.workspace, reserved)
    with pytest.raises(workspace.SlotError):
        with workspace.staged_in_hefra(SimpleNamespace(root=tmp_path / "plan", name=reserved)):
            pytest.fail("reserved directory")
    assert sentinel.read_text() == "protected"


def test_transport_target_equivalence(tmp_path):
    server = PlanServer(tmp_path)
    cmd, cwd = local_command(Path(__file__).resolve().parents[3])
    with PlanClient(cmd[:-1] + ["--workspace", str(tmp_path), "serve"], cwd=cwd, timeout=15) as client:
        assert client.list_tools() == server.list_tools()
        base = "hefra:arthas/plan_server/machines/" + MACHINE + ".toml"
        choices = ["hefra:targets/1x_a800_pcie.toml"]
        choices.extend(dict(base=base, gpus=["gpu2", "gpu1"], transport=t) for t in ("p2p", "host_staged"))
        for target in choices:
            args = dict(target=target)
            result = server.call("describe_target", args)
            assert result["ok"] and client.call("describe_target", args) == result


def test_b3_registration_and_cleanup(tmp_path, monkeypatch):
    from arthas.plan_server.b3 import register
    from arthas.plan_server import tools

    monkeypatch.setattr(tools, "visible_gpus", lambda: {"gpu4": "a", "gpu6": "b", "gpu7": "c"})
    server = PlanServer(tmp_path)
    with register(server) as stack:
        assert len(PlanServer(tmp_path).list_tools()) == 16
        assert len(server.list_tools()) == 19
        assert server.call("b3_info", {})["result"]["gpus"] == ["gpu4", "gpu6"]
        assert not server.call("b3_invoke", {})["ok"]
        closed = []
        stack.callback(closed.append, True)
    assert closed == [True]


def test_mcp_opt_in_b3_and_bad_args(tmp_path):
    from arthas.planner.backend import Connection, connect

    with connect(Connection(remote="mcp"), tmp_path, "b3") as client:
        assert {t["name"] for t in client.list_tools()} >= {"b3_info", "b3_prepare", "b3_invoke"}
        rejected = client.call("b3_prepare", {})
        assert rejected["errors"][0]["stage"] == "arguments"
    assert client._proc is None


def test_preflight_pins_only_child(tmp_path, monkeypatch):
    from arthas.plan_server import resnet20_native as r20
    import os

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    monkeypatch.setattr(r20, "revision", lambda: {"commit": "test"})
    calls = []

    def step(root, step, worker, command, directory, *args, **kw):
        calls.append([args, kw])
        root.mkdir(exist_ok=True)
        r20.save(root / "environment.json", {"uuid": "A", "devices": [{"uuid": "A"}, {"uuid": "B"}]})
        return 0.1

    monkeypatch.setattr(r20, "run_step", step)
    info = r20.preflight(tmp_path, first_visible=True)
    assert info["visible_uuid"] == "A"
    assert calls[0][0] == ("search",) and "visible_uuid" not in calls[0][1] and calls[1][1]["visible_uuid"] == "A"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3,5"
