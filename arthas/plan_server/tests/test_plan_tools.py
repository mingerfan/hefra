"""Tool envelopes, the MCP stdio loop and the CLI. No native build needed."""
import io
import json
import os
import subprocess
import sys

import pytest

from arthas.plan_server.mcp import serve
from conftest import HEFRA, write_decision

NATIVE = os.environ.get("HEFRA_TEST_NATIVE") == "1"


def test_catalogue_has_mcp_shape(server):
    tools = server.list_tools()
    assert [t["name"] for t in tools] == ["describe_artifact", "describe_target", "validate", "compile", "estimate",
                                          "prepare_workload", "measure", "list_slots", "describe_slot",
                                          "open_workspace", "read_workspace", "write_source", "build", "verify",
                                          "compare", "propose"]
    for tool in tools:
        assert set(tool) == {"name", "description", "inputSchema"}
        assert tool["inputSchema"]["type"] == "object"
        assert tool["inputSchema"].get("required") or tool["name"] == "list_slots"


def test_argument_errors(server):
    assert server.call("nope", {})["errors"][0]["stage"] == "arguments"
    env = server.call("describe_target", {"targett": "cpu"})
    assert not env["ok"] and env["errors"][0]["stage"] == "arguments"
    assert "missing ['target']" in env["errors"][0]["message"]


def test_describe_target_derivation_with_estimates(server):
    env = server.call("describe_target", {
        "target": {"base": "hefra:targets/4x_v100_pcie.toml", "gpus": ["gpu0", "gpu1"], "transport": "p2p"},
        "profile": "hefra:targets/default_profile.toml"})
    assert env["ok"], env
    result = env["result"]
    assert [d["id"] for d in result["target"]["devices"]] == ["cpu", "gpu0", "gpu1"]
    assert set(result["estimates_us_per_MiB"]["moves"]) == {"gpu0->gpu1", "gpu1->gpu0"}
    assert result["estimates_us_per_MiB"]["collectives"]["gpu_mesh"]["all_gather"] > 0
    json.dumps(env, allow_nan=False)  # no inf/nan leaks into the envelope


def test_describe_target_refusal_is_target_stage(server, tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text("schema_version = 1\nname = 'x'\n")
    env = server.call("describe_target", {"target": str(bad)})
    assert not env["ok"] and env["errors"][0]["stage"] == "target"


def test_decision_errors_come_back_per_field(server, tmp_path, fake_s1):
    root = write_decision(tmp_path / "d", s1={"path": str(fake_s1)}, target="cpu", options={"num_slots": -1})
    env = server.call("validate", {"decision": str(root)})
    assert env["errors"] == [{"stage": "decision", "type": "DecisionError", "message": env["errors"][0]["message"],
                              "field": "options.num_slots"}]


def test_gpu_only_route_needs_a_gpu(server, tmp_path, fake_s1):
    root = write_decision(tmp_path / "d", s1={"path": str(fake_s1)}, target="cpu",
                          options={"encode_route": "coeff_gpu"})
    env = server.call("validate", {"decision": str(root)})
    assert env["errors"][0]["stage"] == "stage2" and env["errors"][0]["field"] == "options.encode_route"


@pytest.mark.skipif(NATIVE, reason="checks the behaviour without a native build")
def test_without_native_build_stage2_is_an_environment_error(server, tmp_path, fake_s1):
    root = write_decision(tmp_path / "d", s1={"path": str(fake_s1)}, target="hefra:targets/1x_a800_pcie.toml")
    env = server.call("validate", {"decision": str(root)})
    assert not env["ok"] and env["errors"][0]["stage"] == "environment", env


@pytest.mark.skipif(NATIVE, reason="checks the behaviour without a native build")
def test_describe_artifact_controls_without_ir(server, fake_s1):
    env = server.call("describe_artifact", {"s1": str(fake_s1)})
    assert env["ok"], env
    r = env["result"]
    assert (r["ring_degree"], r["log_n"], r["levels"], r["limbs_per_level"]) == (8192, 13, 3, [1, 2, 3])
    assert r["raw_blobs"] == {"count": 1, "bytes": 32} and r["evks"] == [{"key_name": "rot1", "kind": "rot",
                                                                           "galois_elt": 5}]
    assert r["verified"] is False and r["ir"]["available"] is False


def test_limb_count_parses_printed_types():
    from arthas.plan_server.artifact import _limbs
    assert _limbs("!rns.poly<ctx = @ctx0, basis = #rns.basis<ids = [97, 193, 257]>, domain = ntt>") == 3
    assert _limbs("!rns.poly<ctx=@ctx, basis=#rns.basis<ids=[97,17]>, domain=ntt>") == 2
    assert _limbs("tensor<4xf64>") is None


def test_hefra_revision_reads_git():
    from arthas.plan_server.tools import hefra_revision
    rev = hefra_revision()
    assert rev["commit"] and len(rev["commit"]) == 40


def test_workload_arguments_are_checked(server):
    env = server.call("prepare_workload", {"benchmark": "lenet"})
    assert env["errors"][0]["stage"] == "arguments" and "unknown benchmark" in env["errors"][0]["message"]
    env = server.call("prepare_workload", {"benchmark": "bsgs_conv_block", "variant": {"degree": 5}})
    assert env["errors"][0]["stage"] == "arguments"
    env = server.call("measure", {"decision": "x", "workload": "nope"})
    assert env["errors"][0]["stage"] == "arguments" and "prepare_workload" in env["errors"][0]["message"]


def test_mcp_stdio_loop(server):
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "describe_target", "arguments": {"target": "hefra:targets/2x_v100_pcie.toml"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "nope", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 5, "method": "resources/list"},
    ]
    stdin = io.StringIO("\n".join(json.dumps(m) for m in lines) + "\nnot json\n")
    out = io.StringIO()
    serve(server, stdin=stdin, stdout=out)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [r.get("id") for r in replies] == [1, 2, 3, 4, 5, None]
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18"
    assert len(replies[1]["result"]["tools"]) == 16
    call = replies[2]["result"]
    assert call["isError"] is False and call["structuredContent"]["ok"]
    assert json.loads(call["content"][0]["text"]) == call["structuredContent"]
    assert replies[3]["error"]["code"] == -32602 and replies[4]["error"]["code"] == -32601
    assert replies[5]["error"]["code"] == -32700


def test_cli_prints_only_json_on_stdout(tmp_path):
    env = dict(os.environ, ARTHAS_PLAN_WORKSPACE=str(tmp_path / "ws"))
    args = json.dumps({"target": {"base": "hefra:targets/2x_v100_pcie.toml", "gpus": ["gpu1"]}})
    run = subprocess.run([sys.executable, "-m", "arthas.plan_server", "call", "describe_target", "--args", args],
                         cwd=HEFRA, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    envelope = json.loads(run.stdout)
    assert envelope["ok"] and envelope["result"]["target"]["devices"][-1]["id"] == "gpu1"
    bad = subprocess.run([sys.executable, "-m", "arthas.plan_server", "call", "describe_target", "--args", "{}"],
                         cwd=HEFRA, env=env, capture_output=True, text=True)
    assert bad.returncode == 1 and json.loads(bad.stdout)["errors"][0]["stage"] == "arguments"
