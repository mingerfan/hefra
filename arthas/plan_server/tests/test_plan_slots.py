"""Code slots without a native build: catalogue, workspaces, path rules, include checks, identity, proposals."""
import json
from types import SimpleNamespace

import pytest

from arthas.plan_server import workspace
from arthas.plan_server.decision import DecisionError, load_decision
from arthas.plan_server.tools import PlanServer
from arthas.plan_server.workspace import SlotError, _check_cuda_includes, load, primes_header
from conftest import write_decision

PASS = "mlir_pass.stage2_flow"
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


@pytest.mark.parametrize("passes,research", [
    ([{"pipeline": "cse"}, {"pipeline": "builtin.module(canonicalize)"}], False),
    ([{"pipeline": "cse"}, {"pipeline": "arthas-other-mark"}], True),
    ([{"workspace": "mark"}], True),
    ([{"workspace": "mark", "pass": "cse"}], True),
])
def test_author_passes_make_a_research_decision(server, tmp_path, fake_s1, passes, research):
    """The opt-in reaches compile_stage2 (allow_research) and, through the compile record, the runtime."""
    from arthas.plan_server import codetools
    ws = server.call("open_workspace", {"name": "mark", "slot": PASS})
    assert ws["ok"]
    build = server.workspace / "slots/mark/build/cpp"
    build.mkdir(parents=True)
    (build / "build.json").write_text(json.dumps({"ok": True, "source_digest": ws["result"]["source_digest"]}))
    root = write_decision(tmp_path / "d", schema="arthas-hefra-decision/1", s1={"path": str(fake_s1)}, target="cpu",
                          stage2_passes=passes)
    decision = server.prepared(str(root))[0]
    assert decision.research is research
    arguments = codetools.slot_arguments(server, decision, None)
    assert arguments.get("allow_research", False) is research and len(arguments["extra_passes"]) == len(passes)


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


# --------------------------------------------------------------------------- staging into the checkout

@pytest.fixture
def checkout(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    (root / "arthas").mkdir(parents=True)
    monkeypatch.setattr(workspace, "HEFRA_ROOT", root)
    return root


def _pass_workspace(root, name="demo_pass"):
    server = PlanServer(root)
    assert server.call("open_workspace", {"name": name, "slot": PASS})["ok"]
    return load(server.workspace, name)


def _build(monkeypatch, during=lambda cwd: None, code=0):
    def run(argv, cwd, **kw):
        during(cwd)
        return SimpleNamespace(returncode=code, stdout="", stderr="boom" if code else "")
    monkeypatch.setattr(workspace.subprocess, "run", run)


@pytest.mark.parametrize("content", ["unfinished.cpp", None])
def test_staging_never_replaces_a_directory_it_does_not_own(checkout, tmp_path, monkeypatch, content):
    ws = _pass_workspace(tmp_path / "plan")
    dest = checkout / "arthas/demo_pass"
    dest.mkdir()
    if content:
        (dest / content).write_text("// a person's uncommitted work\n")
    _build(monkeypatch, lambda cwd: pytest.fail("must refuse before building"))
    with pytest.raises(SlotError, match="not staged by this workspace") as exc:
        workspace.build_cpp(ws)
    assert exc.value.stage == "build" and exc.value.field == "name"
    assert [p.name for p in dest.iterdir()] == ([content] if content else [])
    if content:
        assert (dest / content).read_text() == "// a person's uncommitted work\n"


def test_same_slot_name_in_two_workspaces(checkout, tmp_path, monkeypatch):
    first, second = _pass_workspace(tmp_path / "one"), _pass_workspace(tmp_path / "two")
    (second.src / "Pass.cpp").write_text("// second\n")
    dest = checkout / "arthas/demo_pass"
    with workspace.staged_in_hefra(first) as staged:
        assert staged == dest and (dest / "Pass.cpp").read_bytes() == (first.src / "Pass.cpp").read_bytes()
        assert not (dest / "slot.json").exists()
        with pytest.raises(SlotError, match=str(first.root)):  # names the owner
            with workspace.staged_in_hefra(second):
                pytest.fail("two owners")
        assert (dest / "Pass.cpp").read_bytes() == (first.src / "Pass.cpp").read_bytes()
    assert not dest.exists()
    seen = []
    _build(monkeypatch, lambda cwd: seen.append((dest / "Pass.cpp").read_text()))
    assert workspace.build_cpp(second)["ok"] and seen == ["// second\n"]
    assert not dest.exists()


def test_staged_copy_is_removed_after_a_failed_build(checkout, tmp_path, monkeypatch):
    ws = _pass_workspace(tmp_path / "plan")
    _build(monkeypatch, code=1)
    with pytest.raises(SlotError, match="boom"):
        workspace.build_cpp(ws)
    assert not (checkout / "arthas/demo_pass").exists()


def test_interrupted_staging_recovers_only_while_untouched(checkout, tmp_path):
    ws = _pass_workspace(tmp_path / "plan")
    dest = checkout / "arthas/demo_pass"
    workspace._stage(ws, dest)  # the process died before cleaning up
    (ws.src / "Pass.cpp").write_text("// newer\n")
    with workspace.staged_in_hefra(ws):
        assert (dest / "Pass.cpp").read_text() == "// newer\n"
    workspace._stage(ws, dest)
    (dest / "Pass.cpp").write_text("// edited in the checkout\n")
    with pytest.raises(SlotError, match="changed since"):
        with workspace.staged_in_hefra(ws):
            pytest.fail("would lose an edit")
    assert (dest / "Pass.cpp").read_text() == "// edited in the checkout\n"


def test_edits_made_while_staged_are_kept(checkout, tmp_path):
    ws = _pass_workspace(tmp_path / "plan")
    with workspace.staged_in_hefra(ws) as dest:
        (dest / "notes.txt").write_text("added by a person\n")
    assert (dest / "notes.txt").read_text() == "added by a person\n"


def test_child_compile_holds_the_sources_only_while_it_runs(checkout, tmp_path, monkeypatch):
    from arthas.plan_server import codetools
    from arthas.plan_server.tools import ToolError

    ws = _pass_workspace(tmp_path / "plan")
    server = PlanServer(tmp_path / "plan")
    dest, out = checkout / "arthas/demo_pass", tmp_path / "out"
    decision = SimpleNamespace(root=tmp_path, stage2_passes=({"workspace": "demo_pass"},))
    monkeypatch.setattr(codetools, "HEFRA_ROOT", checkout)

    def run(argv, cwd, **kw):
        assert (dest / "Pass.cpp").is_file() and argv[3:5] == ["--extra-ext", "arthas/demo_pass"]
        (out / "child.json").write_text('{"ok": true, "report": {}}')
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(codetools.subprocess, "run", run)
    assert codetools.run_child_compile(server, decision, None, out, {}) == out / "model.hefra"
    assert not dest.exists() and ws.files()

    dest.mkdir()
    (dest / "Pass.cpp").write_text("// somebody else's\n")
    with pytest.raises(ToolError, match="not staged by this workspace") as exc:
        codetools.run_child_compile(server, decision, None, out, {})
    assert exc.value.stage == "build" and (dest / "Pass.cpp").read_text() == "// somebody else's\n"
