"""Decision files: schema, options, path resolution, identity. No native build needed."""
import json

import pytest

from arthas.plan_server.decision import DEFAULT_OPTIONS, DecisionError, load_decision, s1_identity
from conftest import TARGETS, write_decision


def fields(exc):
    return {issue["field"] for issue in exc.value.issues}


def test_minimal_decision_merges_defaults(tmp_path, fake_s1):
    root = write_decision(tmp_path / "d", s1={"path": str(fake_s1)}, target="hefra:targets/2x_v100_pcie.toml")
    decision = load_decision(str(root), tmp_path / "ws")
    assert decision.s1 == fake_s1.resolve()
    assert decision.s1_sha256 == s1_identity(fake_s1)
    assert decision.target == (TARGETS / "2x_v100_pcie.toml").resolve()
    assert decision.options == DEFAULT_OPTIONS
    # decision.json itself is accepted as the source too
    assert load_decision(str(root / "decision.json"), tmp_path / "ws").root == root


def test_all_problems_are_reported_with_fields(tmp_path, fake_s1):
    root = write_decision(
        tmp_path / "d", s1={"path": str(fake_s1), "sha256": "0" * 64}, target="nope.toml", extra=1,
        options={"encode_route": "fast", "num_slots": 0, "async_queues": "yes", "colour": "red"},
        kernel_bindings=[{"semantic_id": "x"}])
    with pytest.raises(DecisionError) as exc:
        load_decision(str(root), tmp_path / "ws")
    assert fields(exc) == {"extra", "s1.sha256", "target", "options.encode_route", "options.num_slots",
                           "options.async_queues", "options.colour", "kernel_bindings"}


def test_cpu_target_rejects_topology_inputs(tmp_path, fake_s1):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "profile.toml").write_text("schema_version = 1\nname = 'p'\n")
    root = write_decision(tmp_path / "d", s1={"path": str(fake_s1)}, target="cpu", profile="profile.toml")
    with pytest.raises(DecisionError) as exc:
        load_decision(str(root), tmp_path / "ws")
    assert fields(exc) == {"target"}


@pytest.mark.parametrize(("spec", "bad"), [
    ({"base": "hefra:targets/4x_v100_pcie.toml", "gpus": ["gpu0", "gpu1"]}, {"target.transport"}),
    ({"base": "hefra:targets/4x_v100_pcie.toml", "gpus": ["gpu0"], "transport": "p2p"}, {"target.transport"}),
    ({"base": "hefra:targets/4x_v100_pcie.toml", "gpus": ["gpu0", "gpu0"], "transport": "p2p"}, {"target.gpus"}),
    ({"base": "hefra:targets/4x_v100_pcie.toml", "gpus": [], "colour": 1}, {"target.gpus", "target.colour"}),
])
def test_target_spec_shape(tmp_path, fake_s1, spec, bad):
    root = write_decision(tmp_path / "d", s1={"path": str(fake_s1)}, target=spec)
    with pytest.raises(DecisionError) as exc:
        load_decision(str(root), tmp_path / "ws")
    assert fields(exc) == bad


def test_inline_decision_is_content_addressed(tmp_path, fake_s1):
    inline = {"json": {"schema": "arthas-hefra-decision/0", "s1": {"path": str(fake_s1)},
                       "target": "target.toml"},
              "files": {"target.toml": (TARGETS / "1x_a800_pcie.toml").read_text()}}
    first = load_decision(inline, tmp_path / "ws")
    second = load_decision(json.loads(json.dumps(inline)), tmp_path / "ws")
    assert first.root == second.root and first.root.parent == tmp_path / "ws" / "decisions"
    assert first.target.read_text() == (TARGETS / "1x_a800_pcie.toml").read_text()
    with pytest.raises(DecisionError) as exc:
        load_decision({"json": inline["json"], "files": {"../escape.toml": "x"}}, tmp_path / "ws")
    assert fields(exc) == {"decision.files.../escape.toml"}
