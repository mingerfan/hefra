"""Code slots without a native build: catalogue, workspaces, path rules, include checks, identity, proposals."""
import json

import pytest

from arthas.plan_server.decision import DecisionError, load_decision
from arthas.plan_server.workspace import SlotError, _check_cuda_includes, load, primes_header
from conftest import write_decision

SLOTS = ("external_kernel.custom_call", "kernel_override.rns", "mlir_pass.stage2_flow", "cuda_kernel.device_only")


def test_catalogue_comes_from_hefra(server):
    env = server.call("list_slots", {})
    assert env["ok"] and env["result"]["source"] == "hefra.slots"
    assert {s["id"] for s in env["result"]["slots"]} >= set(SLOTS) | {"placement.batch"}


@pytest.mark.parametrize("slot", SLOTS)
def test_every_slot_has_a_template(server, slot):
    env = server.call("open_workspace", {"name": "w1", "slot": slot})
    assert env["ok"], env
    assert env["result"]["slot"] == slot and env["result"]["files"]
    again = server.call("open_workspace", {"name": "w1", "slot": slot})
    assert again["result"]["source_digest"] == env["result"]["source_digest"]


def test_workspace_names_and_paths(server):
    assert server.call("open_workspace", {"name": "Bad-Name", "slot": SLOTS[0]})["errors"][0]["field"] == "name"
    assert server.call("open_workspace", {"name": "plan_server", "slot": SLOTS[0]})["errors"][0]["field"] == "name"
    assert server.call("open_workspace", {"name": "w", "slot": "placement.value"})["errors"][0]["stage"] == "workspace"
    server.call("open_workspace", {"name": "w", "slot": SLOTS[1]})
    for path in ("../x.cu", "/abs.cu", "a/../b.cu", "Pass.cpp", "x.py"):
        env = server.call("write_source", {"name": "w", "path": path, "content": ""})
        assert not env["ok"] and env["errors"][0]["stage"] == "workspace", path
    ok = server.call("write_source", {"name": "w", "path": "util.cuh", "content": "#pragma once\n"})
    assert ok["ok"] and ok["result"]["path"] == "util.cuh"
    other = server.call("open_workspace", {"name": "w", "slot": SLOTS[0]})
    assert not other["ok"]  # a workspace keeps its slot unless reset
    assert server.call("open_workspace", {"name": "w", "slot": SLOTS[0], "reset": True})["ok"]


def test_cuda_includes_stay_in_the_slot(server):
    server.call("open_workspace", {"name": "inc", "slot": SLOTS[1]})
    ws = load(server.workspace, "inc")
    _check_cuda_includes(ws, set())
    for line in ('#include "../../runtime/cuda/rns_dispatch_kernels.cu"', "#include <thrust/sort.h>",
                 '#include "missing.cuh"'):
        (ws.src / "kernel.cu").write_text(line + "\n")
        with pytest.raises(SlotError):
            _check_cuda_includes(ws, set())


def test_external_build_needs_the_prime_catalogue(server):
    server.call("open_workspace", {"name": "dbl", "slot": SLOTS[0]})
    env = server.call("build", {"name": "dbl"})
    assert env["errors"][0]["field"] == "workload"
    header = primes_header([97, 193])
    assert "arthas_primes[2]" in header and "97ULL" in header


def test_slot_references_in_decisions(server, tmp_path, fake_s1):
    server.call("open_workspace", {"name": "ovr", "slot": SLOTS[1]})
    root = write_decision(tmp_path / "d", schema="arthas-hefra-decision/1", s1={"path": str(fake_s1)},
                          target="hefra:targets/1x_a800_pcie.toml", kernel_overrides=[{"workspace": "ovr"}])
    decision, _, first, identity = server.prepared(str(root))
    assert decision.research and identity["slots"]["kernel_overrides"][0]["slot"] == SLOTS[1]
    server.call("write_source", {"name": "ovr", "path": "kernel.cu", "content": "// changed\n"})
    assert server.prepared(str(root))[2] != first  # new code, new decision digest
    old = write_decision(tmp_path / "o", s1={"path": str(fake_s1)}, target="cpu",
                         kernel_overrides=[{"workspace": "ovr"}])
    with pytest.raises(DecisionError) as exc:
        load_decision(str(old), tmp_path / "ws")
    assert {i["field"] for i in exc.value.issues} == {"kernel_overrides"}
    bad = write_decision(tmp_path / "b", schema="arthas-hefra-decision/1", s1={"path": str(fake_s1)}, target="cpu",
                         stage2_passes=[{"pipeline": "cse", "workspace": "ovr"}], kernel_bindings=[{"semantic_id": "x"}])
    with pytest.raises(DecisionError) as exc:
        load_decision(str(bad), tmp_path / "ws")
    assert {i["field"] for i in exc.value.issues} == {"stage2_passes[0]", "kernel_bindings[0]"}
    missing = write_decision(tmp_path / "m", schema="arthas-hefra-decision/1", s1={"path": str(fake_s1)},
                             target="cpu", kernel_overrides=[{"workspace": "nope"}])
    env = server.call("validate", {"decision": str(missing)})
    assert env["errors"][0]["stage"] == "decision"


def test_proposal_runs_the_arthas_merge_gate(server):
    server.call("open_workspace", {"name": "prop", "slot": SLOTS[1]})
    server.call("write_source", {"name": "prop", "path": "NOTES.md", "content": "why\n"})
    env = server.call("propose", {"name": "prop", "evidence": {"note": "template"}})
    assert env["ok"], env
    result = env["result"]
    assert "arthas/prop/kernel.cu" in result["files"] and "slot.json" in result["files"]
    assert "arthas/prop/slot.json" not in result["files"] and "NOTES.md" in result["files"]
    proposal = json.loads((server.workspace / "slots/prop/propose/PROPOSAL.json").read_text())
    assert proposal["evidence"]["merge_gate_violations"] == [] and proposal["evidence"]["note"] == "template"
    assert result["ready"] is False  # nothing verified yet
