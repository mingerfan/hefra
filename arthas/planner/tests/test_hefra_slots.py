"""Arthas -> hefra code slots: the scenario driver against a canned plan_server, and the real catalogue."""
import json
from pathlib import Path

from arthas.planner import slotflow
from arthas.planner.client import FAILURE_OF_STAGE, PlanClient, local_command

ROOT = Path(__file__).resolve().parents[3]
HEFRA = ROOT
WORKLOAD = {"id": "w", "benchmark": "custom_double", "s1": "/srv/m.s1", "s1_sha256": "ab" * 32,
            "evk_content_ids": "/srv/evk.json", "ring_degree": 32768, "depth": 2, "imports": [{"semantic_id": "x"}]}


class FakeServer:
    """Every tool succeeds, except the ones named in ``refuse`` (tool -> stage)."""

    def __init__(self, refuse=None):
        self.calls, self.refuse = [], dict(refuse or {})

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        if name in self.refuse:
            return {"ok": False, "tool": name, "errors": [{"stage": self.refuse[name], "message": "no"}]}
        if name == "compile" and "kernel_bindings" not in arguments["decision"]["json"]:
            return {"ok": False, "errors": [{"stage": "stage2", "message": "missing CUDA kernel binding"}]}
        results = {
            "list_slots": {"schema": "hefra-slots/1", "source": "hefra.slots", "missing_hooks": []},
            "prepare_workload": WORKLOAD,
            "open_workspace": {"slot": "external_kernel.custom_call", "files": {}},
            "build": {"sm": 80, "entries": ["e"], "cubin_sha256": "c", "seconds": 1.0},
            "verify": {"passed": True, "results": {"kernel": {"passed": True}}},
            "measure": {"median_ms": 2.0, "passed": True, "model_sha256": "m", "throughput_per_s": 500.0},
            "compare": {"passed": True, "words_identical": True, "mismatched_words": 0, "same_bundle": False},
            "propose": {"path": "/p", "ready": True, "files": []},
            "write_source": {"path": "kernel.cu"},
            "validate": {"digest": "d"},
        }
        return {"ok": True, "tool": name, "result": results[name]}


def test_external_scenario_runs_every_step(tmp_path):
    server = FakeServer()
    sources = tmp_path / "src"
    sources.mkdir()
    (sources / "kernel.cu").write_text("// mine\n")
    report = slotflow.run(server, ["external"], machine="m", out=tmp_path / "out", gpus=["gpu0", "gpu1"],
                          sources={"external": sources}, say=lambda _: None)
    result = report["scenarios"]["external"]
    assert result["status"] == "passed" and result["written"] == ["kernel.cu"]
    tools = [name for name, _ in server.calls]
    assert tools[:6] == ["list_slots", "prepare_workload", "open_workspace", "write_source", "build", "verify"]
    assert result["without_binding"]["stage"] == "stage2"
    measured = [a["decision"]["json"] for n, a in server.calls if n == "measure"]
    assert measured[0]["kernel_bindings"] == [{"workspace": "ext_double"}]
    assert measured[1]["options"] == {"async_queues": True}
    assert measured[0]["schema"] == "arthas-hefra-decision/1"
    saved = json.loads((tmp_path / "out" / "slots.json").read_text())
    assert saved["scenarios"]["external"]["status"] == "passed"


def test_refusal_is_recorded_with_its_failure_class(tmp_path):
    report = slotflow.run(FakeServer(refuse={"build": "build"}), ["override"], machine="m", out=tmp_path,
                          gpus=["gpu0"], sources={}, say=lambda _: None)
    result = report["scenarios"]["override"]
    assert result["status"] == "failed" and result["stage"] == "build"
    assert result["failure"] == FAILURE_OF_STAGE["build"] == "compile_error"
    assert result["failed_step"] == "build"


def test_batch_scenario_places_the_input_on_every_gpu(tmp_path):
    server = FakeServer()
    report = slotflow.run(server, ["batch"], machine="m", out=tmp_path, gpus=["gpu0", "gpu1", "gpu2"], sources={},
                          say=lambda _: None)
    assert report["scenarios"]["batch"]["status"] == "passed"
    measured = [a["decision"] for n, a in server.calls if n == "measure"]
    assert [len(d["json"]["target"]["gpus"]) for d in measured] == [1, 2, 3]
    batch = measured[-1]
    assert batch["json"]["placement"] == "placement.toml"
    assert 'rank_map = [[0], [1], [2]]' in batch["files"]["placement.toml"]
    assert set(report["scenarios"]["batch"]["batch"]) == {2, 3}


def test_real_plan_server_lists_slots_and_opens_a_workspace(tmp_path):
    """The real MCP server (local, no native build): hefra's published slot list and a template workspace."""
    command, cwd = local_command(HEFRA)
    command = command[:-1] + ["--workspace", str(tmp_path), command[-1]]
    with PlanClient(command, cwd=cwd, log=tmp_path / "server.log") as client:
        slots = client.call("list_slots", {})
        assert slots["ok"] and slots["result"]["source"] == "hefra.slots"
        ids = {s["id"] for s in slots["result"]["slots"]}
        assert {"kernel_override.rns", "external_kernel.custom_call", "mlir_pass.stage2_flow"} <= ids
        opened = client.call("open_workspace", {"name": "t1", "slot": "kernel_override.rns"})
        assert opened["ok"] and "kernel.cu" in opened["result"]["sources"]
        refused = client.call("write_source", {"name": "t1", "path": "../../escape.cu", "content": ""})
        assert not refused["ok"] and FAILURE_OF_STAGE[refused["errors"][0]["stage"]] == "invalid_args"


def test_slots_stop_on_lost_connection_and_reject_bad_samples(tmp_path):
    server = FakeServer(refuse={"build": "transport"})
    result = slotflow.run(server, ["override", "pass"], machine="m", out=tmp_path, gpus=["gpu4"],
                          sources={}, say=lambda line: None)
    assert list(result["scenarios"]) == ["override"]
    assert result["scenarios"]["override"]["failure"] == "transport_unknown"

    class BadMeasurement(FakeServer):
        def call(self, tool, args):
            result = super().call(tool, args)
            if tool == "measure":
                result["result"]["passed"] = False
            return result

    server = BadMeasurement()
    result = slotflow.run(server, ["pass"], machine="m", out=tmp_path / "bad", gpus=["gpu1"], sources={})
    assert result["scenarios"]["pass"]["failure"] == "numerical_fail"
    assert "propose" not in [name for name, args in server.calls]
