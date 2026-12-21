"""Replay upstream measurements offline to test the P1 controller. No GPU time is measured here."""
import csv
import json
from pathlib import Path

import pytest

from arthas.planner import backend as cli, native
from arthas.planner.search import ExternalPolicy, run_search

ARCHIVE = native.ROOT / "benchmarks/resnet20_native/b473-full-results.json"


class Replay:
    def __init__(self, change=None):
        if not ARCHIVE.is_file():
            pytest.skip("needs the HEFRA B4.7.3 archive")
        self.data = json.loads(ARCHIVE.read_bytes())
        self.change = change
        self.calls = []
        self.env = dict(hefra={"commit": native._head(native.ROOT) or native.os.getenv("HEFRA_COMMIT")},
                        name="NVIDIA A800 80GB PCIe",
                        host="test", runtime_sha256="runtime", target_sha256="target", sm=80, cpu_golden=False,
                        uuid=self.data["runs"][0]["gpu"][0]["uuid"])

    def call(self, tool, args):
        self.calls.append(tool)
        if tool == "describe_target":
            assert args["benchmark"] == "resnet20_native" and args["target"] == native.TARGET
            result = dict(environment=self.env, sha256="target")
        elif tool == "prepare_workload":
            self.seed = args["seed"]
            self.gpu = next(r["gpu"][0] for r in self.data["runs"] if r["seed"] == self.seed)
            self.w = result = dict(benchmark="resnet20_native", id=f"w{self.seed}", seed=self.seed,
                                   hefra=self.env["hefra"], numerical_status="Unknown", boots=18, logits=10,
                                   weight_seed=20, ring_degree=65536, slots=32768, q=43, p=11, input_q=25, output_q=2,
                                   audit=self.data["audit"], cpu_golden=False,
                                   s1="/model.s1", s1_sha256="s1", stage1_root_digest="root",
                                   evk_content_ids=f"/ids{self.seed}.json", evk_sha256=f"evk{self.seed}",
                                   samples=[r for r in self.data["accuracy"] if r["seed"] == self.seed])
        elif tool == "compile":
            self.decision = decision = args["decision"]["json"]
            assert decision["target"] == native.TARGET and decision["workload"] == self.w["id"]
            assert decision["options"] == native.OPTIONS and decision["s1"]["sha256"] == "s1"
            self.c = result = dict(decision_digest=f"d{self.seed}", hefra=self.env["hefra"],
                                   workload=self.w["id"], params_sha256="params", research=True,
                                   model_sha256=self.gpu["plan"]["bundle_sha256"],
                                   stage2_report=dict(devices=["gpu0"], replicas=[], vm=self.gpu["plan"],
                                                      numerical_status="Unknown"),
                                   identity=dict(s1="s1", stage1_root_digest="root", workload=self.w["id"],
                                                 allow_research=True, options=native.FIXED,
                                                 files=dict(evk_content_ids=self.w["evk_sha256"], target="target")))
        else:
            assert tool == "measure" and args["decision"]["json"] == self.decision
            assert args["compare_direct"] and args["tolerance"] == 1e-3 and (args["warmup"], args["repeats"]) == (1, 3)
            sessions = []
            for row in self.gpu["sessions"][:1 if args["primary_only"] else 3]:
                ref = self.w["samples"][row["image_seed"]]
                session = {**row, **ref}
                session.pop("cpu_matched_words", None)
                sessions.append(session)
            common = dict(passed=True, options=native.FIXED, target="1x_a800_pcie", uuid=self.env["uuid"],
                          model_sha256=self.c["model_sha256"], params_sha256=self.c["params_sha256"])
            direct = dict(**common, sessions=[dict(s, arthas_matched_words=262144) for s in sessions])
            result = dict(**common, direct=direct, sessions=sessions, workload=self.w["id"], compile_cached=True,
                          numerical_status="Unknown", environment=self.env, digest=self.c["decision_digest"])
        if self.change:
            self.change(tool, result)
        return {"ok": True, "result": result}


def run(server, folder, **kw):
    return run_search(server, benchmark="resnet20_native", machine="1x_a800_pcie", variant={}, out=folder,
                      policy=None, say=lambda _: None, **kw)


def test_replay_uses_all_18_nonfirst_calls(tmp_path):
    server = Replay()
    state = run(server, tmp_path)
    assert server.calls == ["describe_target"] + ["prepare_workload", "compile", "measure"]*2
    assert state.stop_reason == "passed"
    saved = json.loads((tmp_path / "baseline.json").read_text())
    summary = saved["summary"]
    assert summary["e2e_ms"] == state.best().median_ms == pytest.approx(5323.041, abs=.001)
    assert summary["exec_ms"] == pytest.approx(5253.181, abs=.001)
    assert summary["steady_count"] == 18 and summary["sessions"] == 6
    assert saved["model_requests"] == 0 and len(saved["runs"]) == 2
    with (tmp_path / "samples.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 24 and len([r for r in rows if r["phase"] == "first"]) == 6
    assert all((r["top1"], r["poly_top1"], r["relu_top1"]) == ("4", "4", "2") for r in rows)
    assert "Unknown" in (tmp_path / "REPORT.md").read_text()
    assert saved["cpu_golden"] is False and "未运行 CPU Golden" in (tmp_path / "REPORT.md").read_text()


def test_old_server_stops_before_cpu_preparation(tmp_path):
    server = Replay()
    del server.env["cpu_golden"]
    assert run(server, tmp_path).stop_reason == "not_capable"
    assert server.calls == ["describe_target"]


def test_excludes_first_and_reports_real_delta(tmp_path):
    def change(tool, result):
        if tool == "measure":
            s = result["sessions"][0]
            s["first_end_to_end_ms"] = 100000
            s["steady_end_to_end_samples_ms"] = [6000, 5900, 6200]
    state = run(Replay(change), tmp_path, primary_only=True)
    assert state.stop_reason == "primary_passed" and state.best().median_ms == 6000
    assert state.confirmation["delta_e2e_ms"] == pytest.approx(6000-5321.438, abs=.001)
    assert state.confirmation["steady_count"] == 3 and state.confirmation["sessions"] == 1


@pytest.mark.parametrize("field,bad", [("invocations_completed", 3), ("max_complex", 1e-3), ("tail", 1e-3),
                                        ("repeats_bit_exact", False), ("steady_parameter_bytes", 4),
                                        ("steady_samples_ms", [1, 2]), ("output_sha256", "different")])
def test_bad_results_stop_before_second_key(tmp_path, field, bad):
    def change(tool, result):
        if tool == "measure":
            result["sessions"][0][field] = bad
    server = Replay(change)
    state = run(server, tmp_path)
    assert state.best() is None and server.calls.count("measure") == 1
    record = json.loads((tmp_path / "baseline.json").read_text())
    assert "summary" not in record and record["status"] == "numerical_fail"
    assert record["runs"][0]["measure"]["sessions"][0][field] == bad


def test_rejects_changed_bundle_and_mixed_gpus(tmp_path):
    def change(tool, result):
        if tool == "measure":
            result["direct"]["model_sha256"] = "different"
    assert run(Replay(change), tmp_path).best() is None
    saved = json.loads((tmp_path / "baseline.json").read_text())
    assert saved["runs"][0]["differences"] == ["model_sha256"]

    def mixed(tool, result):
        if tool == "measure":
            result["direct"]["uuid"] = "different"
    assert run(Replay(mixed), tmp_path / "mixed").best() is None


def test_transport_loss_saves_partial_run_without_resubmission(tmp_path):
    class Disconnected(Replay):
        def call(self, tool, args):
            if tool == "compile":
                self.calls.append(tool)
                return dict(ok=False, errors=[dict(stage="transport", message="disconnected")])
            return super().call(tool, args)
    server = Disconnected()
    state = run(server, tmp_path)
    assert state.stop_reason == "transport_unknown" and state.incumbent is None
    assert server.calls == ["describe_target", "prepare_workload", "compile"]
    saved = json.loads((tmp_path / "baseline.json").read_text())
    assert saved["runs"][0]["decision"]["json"]["workload"] == "w17"
    assert "重复提交" in (tmp_path / "REPORT.md").read_text()


def test_no_external_policy_or_gpu_count_override(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="external"):
        run_search(None, benchmark="resnet20_native", variant={}, machine="1x_a800_pcie", out=tmp_path,
                   policy=ExternalPolicy(tmp_path / "policy"))
    assert not list((tmp_path / "policy").iterdir())
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    with pytest.raises(ValueError):
        cli.client_for("scnet-gpu9", tmp_path / "log", native=True, gpu_count=2)
    client = cli.client_for("scnet-gpu9", tmp_path / "log", native=True, server_script="/a b/serve.sh",
                            time_limit="01:02:03", ssh_config=Path("cfg"))
    assert client.command[1:3] == ["-F", "cfg"]
    cmd = client.command[-1]
    assert "--gres=gpu:1 " in cmd and "--exclusive" not in cmd and "-t 01:02:03" in cmd and "'/a b/serve.sh'" in cmd
    assert "--gres=gpu:8" in cli.client_for("scnet-gpu9", tmp_path / "log", server_script="serve.sh").command[-1]
    launcher = tmp_path / "gpu server.sh"
    batch = cli.client_for("local", tmp_path / "log", native=True, server_script=str(launcher))
    assert batch.command == ["bash", str(launcher)] and batch.timeout == 14400
    with pytest.raises(ValueError):
        cli.client_for("scnet-gpu9", tmp_path / "log", time_limit="invalid")
