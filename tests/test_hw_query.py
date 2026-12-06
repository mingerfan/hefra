"""Exercise the worktree's pure-Python module without loading native bindings."""

from dataclasses import FrozenInstanceError
import math
from pathlib import Path
from runpy import run_path
import tomllib

import pytest


ROOT = Path(__file__).resolve().parents[1]
TARGETS = ROOT / "targets"
V100 = TARGETS / "4x_v100_pcie.toml"
H100 = TARGETS / "2x_h100_nvlink.toml"
PROFILE = TARGETS / "default_profile.toml"
load_query = run_path(str(ROOT / "python-core" / "hw.py"))["load_query"]


@pytest.mark.parametrize(
    ("filename", "count", "sm", "memory", "shared", "link", "domain"),
    [
        (V100.name, 4, 70, 34_359_738_368, 98_304, "pcie", "p2p"),
        ("1x_a800_pcie.toml", 1, 80, 85_899_345_920, 167_936, None, None),
        (H100.name, 2, 90, 85_899_345_920, 232_448, "nvlink", "nvlink"),
    ],
)
def test_hard_legality(filename, count, sm, memory, shared, link, domain):
    query = load_query(TARGETS / filename, PROFILE)
    gpus = tuple(f"gpu{i}" for i in range(count))
    assert tuple(d.id for d in query.devices()) == ("cpu", *gpus)
    assert query.supports_exec_target("cpu", "llvm-cpu")
    assert query.device_limits("cpu").shared_mem_per_block is None
    assert not query.supports_exec_target("not_present", "llvm-cpu")
    with pytest.raises(KeyError):
        query.device_limits("not_present")
    for src in gpus:
        assert query.supports_exec_target(src, f"cuda-sm{sm}")
        assert not query.supports_exec_target(src, f"cuda-sm{sm}a")
        assert not query.supports_exec_target(src, "cuda-sm99")
        assert query.device_limits(src).memory_bytes == memory
        assert query.device_limits(src).shared_mem_per_block == shared
        for dst in gpus:
            if src != dst:
                route = query.query_link(src, dst)
                assert route.transport == link and route.peer_access
    assert query.has_collective_domain("gpu_mesh") == bool(domain)
    assert query.domain_members("gpu_mesh") == (gpus if domain else ())
    if domain:
        assert query.normalized["target"]["collective_domains"][0]["transport"] == domain
    assert query.query_link("gpu0", "cpu").transport == "pcie"
    assert not query.query_link("gpu0", "cpu").peer_access
    assert query.query_link("cpu", "unknown") is None
    if filename == H100.name:
        assert query.query_link("gpu1", "cpu") is None  # No implicit route via GPU 0.


def test_profile_costs_do_not_grant_legality():
    query = load_query(V100, PROFILE)
    bare = load_query(V100)
    assert query.estimate_move_us("gpu0", "gpu1", 12_000) == pytest.approx(6)
    assert query.estimate_move_us("gpu0", "gpu0", 12_000) == 0
    assert query.estimate_collective_us("gpu_mesh", "all_gather", 16_000) == pytest.approx(20)
    assert query.estimate_kernel_us("gpu0", "ntt", 2, 15) == pytest.approx(61)
    assert math.isinf(query.estimate_kernel_us("gpu0", "missing_op", 2, 16))
    assert math.isinf(query.estimate_collective_us("unknown", "all_gather", 1))
    assert math.isinf(query.estimate_move_us("gpu0", "unknown", 1))
    assert math.isinf(bare.estimate_move_us("gpu0", "gpu1", 12_000))
    assert math.isinf(bare.estimate_collective_us("gpu_mesh", "all_gather", 16_000))
    assert math.isinf(bare.estimate_kernel_us("gpu0", "ntt", 2, 15))
    assert query.devices() == bare.devices()
    assert query.query_link("gpu0", "gpu1") == bare.query_link("gpu0", "gpu1")
    assert query.domain_members("gpu_mesh") == bare.domain_members("gpu_mesh")
    assert query.fingerprint != bare.fingerprint


def test_canonical_fingerprint(tmp_path):
    target = tmp_path / "target.toml"
    original = H100.read_text(encoding="utf-8")
    sections = original.split("\n\n")
    reordered = "\n\n".join(
        "\n".join((*lines[:1], *reversed(lines[1:])))
        for section in sections
        if (lines := section.splitlines())
    )
    target.write_text(f"# New comment\n\n{reordered}\n", encoding="utf-8")
    query = load_query(H100, PROFILE)
    same = load_query(target, PROFILE)
    assert query.normalized == same.normalized
    assert query.fingerprint == same.fingerprint
    assert len(bytes.fromhex(query.fingerprint)) == 32

    target.write_text(original.replace('["gpu0", "gpu1"]', '["gpu1", "gpu0"]'), encoding="utf-8")
    flipped = load_query(target, PROFILE)
    assert flipped.domain_members("gpu_mesh") == ("gpu1", "gpu0")
    assert flipped.fingerprint != query.fingerprint

    copy = query.normalized
    copy["target"]["devices"][0]["limits"]["queues"] = 0
    assert query.device_limits("cpu").queues == query.normalized["target"]["devices"][0]["limits"]["queues"] == 2
    with pytest.raises(FrozenInstanceError):
        query.devices()[0].limits.queues = 0


@pytest.mark.parametrize("transport", ["pcie", "nccl", "host_staged"])
def test_additional_domain_transports_and_staged_link(tmp_path, transport):
    target = tmp_path / "target.toml"
    target.write_text(H100.read_text(encoding="utf-8").replace(
        'transport = "nvlink"\n\n[[links]]', f'transport = "{transport}"\n\n[[links]]', 1
    ).replace(
        'transport = "nvlink"\npeer_access = true\nprofile_key = "nvlink4"',
        'transport = "host_staged"\npeer_access = false\nprofile_key = "host_staged"', 1
    ), encoding="utf-8")
    query = load_query(target, PROFILE)
    assert query.domain_members("gpu_mesh") == ("gpu0", "gpu1")
    assert query.query_link("gpu0", "gpu1").transport == "host_staged"
    assert not query.query_link("gpu0", "gpu1").peer_access
    assert query.query_link("gpu1", "gpu0").transport == "nvlink"
    assert query.estimate_move_us("gpu0", "gpu1", 6_000) == pytest.approx(19)


@pytest.mark.parametrize(("old", "new", "message"), [
    ("schema_version = 1", "schema_version = 2", "schema_version"),
    ("schema_version = 1", "schema_version = true", "schema_version"),
    ("schema_version = 1", "schema_version = 1\nextra = false", "unknown fields"),
    ("schema_version = 1", "schema_version = 1\nschema_version = 1", "overwrite"),
    ('id = "gpu1"', 'id = "gpu0"', "duplicate"),
    ('dst = "gpu1"', 'dst = "ghost"', "unknown ID"),
    ('["gpu0", "gpu1"]', '["gpu0", "ghost"]', "unknown ID"),
    ('["gpu0", "gpu1"]', '["gpu0", "gpu0"]', "duplicate"),
    ('["gpu0", "gpu1"]', '[]', "nonempty array"),
    ('transport = "nvlink"\n\n[[links]]', 'transport = "bad"\n\n[[links]]', "transport"),
    ('transport = "pcie"', 'transport = "p2p"', "transport"),
    ('peer_access = true', 'peer_access = 1', "boolean"),
    ("queues = 2", "queues = 0", "limits.queues"),
    ("queues = 2", "queues = -1", "limits.queues"),
    ("queues = 2", "queues = nan", "limits.queues"),
    ("queues = 2", "queues = inf", "limits.queues"),
])
def test_invalid_target(tmp_path, old, new, message):
    target = tmp_path / "target.toml"
    target.write_text(H100.read_text(encoding="utf-8").replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_query(target)


def test_duplicate_domain(tmp_path):
    target = tmp_path / "target.toml"
    target.write_text(H100.read_text(encoding="utf-8") + '''
[[collective_domains]]
id = "gpu_mesh"
ordered_members = ["gpu0"]
transport = "host_staged"
''', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_query(target)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "0", "-1", '"12 GB/s"'])
def test_invalid_profile(tmp_path, value):
    profile = tmp_path / "profile.toml"
    profile.write_text(f'''schema_version = 1
[links.nvlink4]
latency_us = 3
bandwidth_gb_per_s = {value}
''', encoding="utf-8")
    with pytest.raises(ValueError, match="bandwidth_gb_per_s"):
        load_query(H100, profile)


def test_placement(tmp_path):
    placement = tmp_path / "placement.toml"
    source = '''schema_version = 1
[placements.input]
device = "gpu0"
[placements.output]
domain = "gpu_mesh"
kind = "shard"
axis = "limb"
rank_map = [["q0", "q1"], []]
'''
    placement.write_text(source, encoding="utf-8")
    query = load_query(H100, PROFILE, placement)
    assert query.normalized["placement"] == tomllib.loads(source)
    assert query.fingerprint != load_query(H100, PROFILE).fingerprint
    assert query.domain_members("gpu_mesh") == ("gpu0", "gpu1")
    for old, new, message in [
        ('device = "gpu0"', 'device = "ghost"', "unknown ID"),
        ('domain = "gpu_mesh"', 'domain = "ghost"', "unknown ID"),
        ('[["q0", "q1"], []]', '[["q0", "q1"]]', "one array per rank"),
        ('[["q0", "q1"], []]', '[["q0"], ["q0"]]', "duplicate"),
        ('[["q0", "q1"], []]', '[[nan], []]', "expected an integer"),
    ]:
        placement.write_text(source.replace(old, new), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            load_query(H100, PROFILE, placement)
