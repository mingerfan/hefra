"""Fixtures shared by the plan_server tests. Run from the hefra checkout:

    uv run --locked --with pytest python -m pytest arthas/plan_server/tests -q
"""
import json
from pathlib import Path

import pytest

HEFRA = Path(__file__).resolve().parents[3]
TARGETS = HEFRA / "targets"


def fake_manifest():
    """Controls-level stand-in for a Stage 1 manifest: enough fields for describe_controls."""
    return {
        "version": 1, "cache_key": None, "context_id": "ab" * 32,
        "crypto_context": {"ring": {"N": 8192}, "working_prime_universe": [97, 193, 257],
                           "ordered_P": [641], "basis_at_level": [[97], [97, 193], [97, 193, 257]],
                           "digit_partition": [[97, 193], [257]], "catalog": "single",
                           "security_profile": "test-only-ternary"},
        "profile": {}, "interface": {"function": "graph", "inputs": [], "outputs": [], "input_names": ["x"],
                                     "input_bounds": {}},
        "raw_blobs": [{"raw_id": "w", "sha256": "00" * 32, "shape": [4], "dtype": "f64", "byte_len": 32}],
        "pt_blobs": [], "evks": [{"key_name": "rot1", "kind": "rot", "galois_elt": 5, "ctx": "x"}],
        "imports": [], "numerical_status": "Verified", "conditional_status": None, "host_pipeline": [],
    }


@pytest.fixture
def fake_s1(tmp_path):
    root = tmp_path / "model.s1"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps(fake_manifest()), encoding="utf-8")
    (root / "program.rns.mlirbc").write_bytes(b"ML\xefR fake")
    return root


@pytest.fixture
def server(tmp_path):
    from arthas.plan_server.tools import PlanServer
    return PlanServer(tmp_path / "workspace")


def write_decision(directory: Path, **fields) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    body = {"schema": "arthas-hefra-decision/0", **fields}
    (directory / "decision.json").write_text(json.dumps(body, indent=2), encoding="utf-8")
    return directory
