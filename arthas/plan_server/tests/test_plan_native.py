"""P1 acceptance on a host with hefra's native build (Linux; CUDA parts also need nvcc).

    HEFRA_TEST_NATIVE=1 uv run --locked --with pytest python -m pytest arthas/plan_server/tests -q
    # add HEFRA_TEST_PLAN_CUDA=1 (and optionally HEFRA_TEST_PLAN_TARGET=targets/<machine>.toml)
    # on a GPU host with nvcc to repeat the determinism check for a two-GPU decision.
"""
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys

import pytest

from conftest import HEFRA, write_decision

pytestmark = pytest.mark.skipif(os.environ.get("HEFRA_TEST_NATIVE") != "1",
                                reason="needs the native build (HEFRA_TEST_NATIVE=1)")
LINUX = sys.platform == "linux" and platform.machine() in ("x86_64", "aarch64")
CUDA = os.environ.get("HEFRA_TEST_PLAN_CUDA") == "1"

MODELS = (
    # Plaintext multiply + rescale: gives NTT/base-conversion work for estimate().
    """from hefra import dsl
from hefra.dsl import fhe

@dsl.fhe_func(logN=13)
def graph(x: fhe.Ciphertext):
    w = fhe.const_raw('w', path='weights.f64', shape=(4,))
    return fhe.rescale_next(fhe.mul_plain(x + x, w))
""",
    # Fallback if this DSL revision plans rescales itself.
    """from hefra import dsl
from hefra.dsl import fhe

@dsl.fhe_func(logN=13)
def graph(x: fhe.Ciphertext):
    return fhe.add_plain(x + x, fhe.const_raw('w', path='weights.f64', shape=(4,)))
""",
)


@pytest.fixture(scope="module")
def s1(tmp_path_factory):
    root = tmp_path_factory.mktemp("model")
    (root / "weights.f64").write_bytes(struct.pack("<4d", .25, -.125, 0., .375))
    out = root / "model.s1"
    errors = []
    for text in MODELS:
        (root / "model.py").write_text(text, encoding="utf-8")
        run = subprocess.run([sys.executable, "-m", "hefra", "compile", str(root / "model.py"), "--stage1-only",
                              "-o", str(out)], cwd=HEFRA, capture_output=True, text=True)
        if run.returncode == 0:
            return out
        errors.append(run.stderr[-2000:])
    pytest.fail("Stage 1 failed for every model:\n" + "\n---\n".join(errors))


def test_describe_artifact_runs_gate_1b(server, s1):
    env = server.call("describe_artifact", {"s1": str(s1)})
    assert env["ok"], env
    assert env["result"]["verified"] is True and env["result"]["operations"]


@pytest.mark.skipif(not LINUX, reason="Stage 2 CPU ELF needs Linux x86_64/aarch64")
def test_cpu_compile_is_deterministic(server, s1, tmp_path):
    root = write_decision(tmp_path / "d", s1={"path": str(s1)}, target="cpu")
    assert server.call("validate", {"decision": str(root)})["ok"]
    a = server.call("compile", {"decision": str(root), "out": str(tmp_path / "a"), "force": True})
    b = server.call("compile", {"decision": str(root), "out": str(tmp_path / "b"), "force": True})
    assert a["ok"] and b["ok"], (a, b)
    assert a["result"]["model_sha256"] == b["result"]["model_sha256"]
    assert Path(a["result"]["model"]).read_bytes() == Path(b["result"]["model"]).read_bytes()
    again = server.call("compile", {"decision": str(root), "out": str(tmp_path / "a")})
    assert again["result"]["cached"] is True
    # The real store: a lost payload is not a cache hit, and force publishes it again.
    payload = next(p for p in sorted((tmp_path / "a/params").glob("*/*.bin")))
    data = payload.read_bytes()
    payload.unlink()
    lost = server.call("compile", {"decision": str(root), "out": str(tmp_path / "a")})
    assert not lost["ok"] and (lost["errors"][0]["stage"], lost["errors"][0]["field"]) == ("artifact", "params")
    assert server.call("compile", {"decision": str(root), "out": str(tmp_path / "a"), "force": True})["ok"]
    assert payload.read_bytes() == data
    assert server.call("compile", {"decision": str(root), "out": str(tmp_path / "a")})["result"]["cached"] is True


def test_illegal_transport_is_a_stage2_refusal(server, s1, tmp_path):
    # The staged machine has no peer access between GPUs, so hefra must refuse p2p.
    root = write_decision(tmp_path / "d", s1={"path": str(s1)},
                          target={"base": "hefra:targets/2x_v100_pcie_staged.toml", "gpus": ["gpu0", "gpu1"],
                                  "transport": "p2p"})
    env = server.call("validate", {"decision": str(root)})
    assert not env["ok"] and env["errors"][0]["stage"] == "stage2", env
    assert "peer_access" in env["errors"][0]["message"]


def test_estimate_lists_coverage(server, s1, tmp_path):
    root = write_decision(tmp_path / "d", s1={"path": str(s1)},
                          target={"base": "hefra:targets/4x_v100_pcie.toml", "gpus": ["gpu0", "gpu1"],
                                  "transport": "p2p"},
                          profile="hefra:targets/default_profile.toml")
    env = server.call("estimate", {"decision": str(root)})
    assert env["ok"], env
    result = env["result"]
    assert result["ranks"] == 2 and result["kernel_us_covered"] > 0
    assert {row["op"] for row in result["rows"]} >= {"rns.ntt", "rns.intt"}


@pytest.mark.skipif(not CUDA, reason="needs nvcc and HEFRA_TEST_PLAN_CUDA=1")
def test_two_gpu_compile_is_deterministic(server, s1, tmp_path):
    base = os.environ.get("HEFRA_TEST_PLAN_TARGET", "targets/2x_v100_pcie.toml")
    root = write_decision(tmp_path / "d", s1={"path": str(s1)},
                          target={"base": f"hefra:{base}", "gpus": ["gpu0", "gpu1"], "transport": "p2p"})
    a = server.call("compile", {"decision": str(root), "out": str(tmp_path / "a"), "force": True})
    b = server.call("compile", {"decision": str(root), "out": str(tmp_path / "b"), "force": True})
    assert a["ok"] and b["ok"], (a, b)
    assert a["result"]["model_sha256"] == b["result"]["model_sha256"]
    assert a["result"]["hefra"]["commit"]
    plan, = a["result"]["inspect"]["plans"].values()
    assert plan["logical_ranks"] == [0, 1] and plan["transport"] == "p2p"


@pytest.mark.skipif(not CUDA, reason="needs nvcc and HEFRA_TEST_PLAN_CUDA=1")
def test_versioned_search_compiles_through_plan_server(server, s1, tmp_path):
    options = dict(parameter_residency="streaming", parameter_budget_bytes=1 << 30,
                   async_queues=True, param_copy_queue=2)
    results = []
    for version in (2, 3):
        if version == 3:
            options["schedule_policy"] = dict(version=1, scope="inference", batch_limit=1)
        root = write_decision(tmp_path / f"d{version}", schema=f"arthas-hefra-decision/{version}",
                              s1={"path": str(s1)}, target="hefra:targets/1x_a800_pcie.toml", options=options)
        response = server.call("compile", {"decision": str(root)})
        assert response["ok"], response
        result = response["result"]
        report = result["stage2_report"]
        assert report["cuda_plan"]["param_copy_queues"] == [2]
        assert report["cuda_plan"]["parameter_residency"] == "streaming"
        assert report["schedule"]["policy"] == options.get("schedule_policy", {})
        results.append(result)
    assert results[0]["decision_digest"] != results[1]["decision_digest"]
    assert results[0]["model_sha256"] != results[1]["model_sha256"]
