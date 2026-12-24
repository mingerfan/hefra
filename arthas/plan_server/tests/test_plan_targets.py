"""Target derivation (card count + transport), checked by hefra's own hw.load_query."""
from pathlib import Path
import tomllib

import pytest

from hefra.hw import load_query

from arthas.plan_server.targets import TargetError, derive_target, materialize
from conftest import TARGETS

V100 = TARGETS / "4x_v100_pcie.toml"


def query_of(tmp_path, text, name="t.toml"):
    path = tmp_path / name
    path.write_text(text)
    return load_query(path, TARGETS / "default_profile.toml")


def test_two_of_four_in_rank_order(tmp_path):
    text = derive_target(V100, ["gpu2", "gpu0"], "p2p")
    q = query_of(tmp_path, text)
    assert [d.id for d in q.devices()] == ["cpu", "gpu0", "gpu2"]
    assert q.domain_members("gpu_mesh") == ("gpu2", "gpu0")
    data = tomllib.loads(text)
    assert all({l["src"], l["dst"]} <= {"cpu", "gpu0", "gpu2"} for l in data["links"])
    assert q.query_link("gpu2", "gpu0").peer_access


def test_single_gpu_has_no_domain(tmp_path):
    q = query_of(tmp_path, derive_target(V100, ["gpu3"]))
    assert [d.id for d in q.devices()] == ["cpu", "gpu3"]
    assert q.normalized["target"].get("collective_domains", []) == []


def test_host_staged_transport_is_hefras_to_judge(tmp_path):
    q = query_of(tmp_path, derive_target(V100, ["gpu0", "gpu1", "gpu2"], "host_staged"))
    assert q.normalized["target"]["collective_domains"][0]["transport"] == "host_staged"


def test_unknown_or_non_gpu_device(tmp_path):
    with pytest.raises(TargetError, match="no device"):
        derive_target(V100, ["gpu9"])
    with pytest.raises(TargetError, match="not a CUDA device"):
        derive_target(V100, ["cpu"])


def test_derivation_is_deterministic_and_addressed(tmp_path):
    spec = {"base": V100, "gpus": ["gpu0", "gpu1"], "transport": "p2p"}
    p1, t1 = materialize(spec, tmp_path)
    p2, t2 = materialize(dict(spec), tmp_path)
    assert (p1, t1) == (p2, t2) and p1.read_text() == t1


@pytest.mark.parametrize("base", sorted(p.name for p in TARGETS.glob("*.toml") if p.name != "default_profile.toml"))
def test_all_gpus_reproduce_the_machine(tmp_path, base):
    """Picking every GPU with the machine's own domain transport gives back the same target."""
    path = TARGETS / base
    data = tomllib.loads(path.read_text())
    gpus = [d["id"] for d in data["devices"] if d["backend"] == "cuda"]
    domains = data.get("collective_domains", [])
    if not gpus or len(domains) > 1:
        pytest.skip("no GPUs or several domains")
    transport = domains[0]["transport"] if len(gpus) > 1 else None
    order = domains[0]["ordered_members"] if domains else gpus
    domain = domains[0]["id"] if domains else "gpu_mesh"
    derived = query_of(tmp_path, derive_target(path, order, transport, domain)).normalized["target"]
    original = load_query(path, TARGETS / "default_profile.toml").normalized["target"]
    derived.pop("name"), original.pop("name")
    assert derived == original
