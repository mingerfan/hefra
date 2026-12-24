"""A cached compile is returned only with its complete parameter store. No native build."""
from hashlib import sha256
import json
from pathlib import Path

import pytest

from arthas.plan_server import tools
from conftest import write_decision

PAYLOADS = {"pt": b"first payload", "coeff": b"second payload"}


def _digest(data):
    return sha256(data).hexdigest()


@pytest.fixture
def compiled(server, tmp_path, fake_s1, monkeypatch):
    """compile() with a synthetic hefra that publishes like ParamPlanner: missing blobs, then the manifest."""
    published = []

    def compile_into(decision, target_path, out, report=None, **kw):
        out.mkdir(parents=True, exist_ok=True)
        (out / "model.hefra").write_bytes(b"model")
        rows = [dict(scope="evk", key="ab" * 32, byte_length=1 << 30)]  # a mount requirement, never published
        for scope, data in PAYLOADS.items():
            path = out / "params" / scope / (_digest(data) + ".bin")
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_bytes(data)
                published.append(scope)
            rows.append(dict(scope=scope, key=_digest(data), byte_length=len(data)))
        (out / "params/manifest.json").write_text(json.dumps(dict(version=1, word_bytes=8, parameters=rows)))
        return out / "model.hefra"

    def summarize(path):
        Path(path).with_name("inspect.json").write_text("{}")
        return {"full_report": str(Path(path).with_name("inspect.json"))}

    monkeypatch.setattr(server, "compile_into", compile_into)
    monkeypatch.setattr(tools, "_summarize_bundle", summarize)
    root = str(write_decision(tmp_path / "d", s1={"path": str(fake_s1)}, target="cpu"))
    first = server.call("compile", {"decision": root})
    assert first["ok"] and first["result"]["cached"] is False, first
    published.clear()
    return lambda **kw: server.call("compile", {"decision": root, **kw}), Path(first["result"]["params"]), published


def _payload(params, scope="pt"):
    path, = (params / scope).iterdir()
    return path


def test_complete_store_is_a_hit(compiled):
    call, params, published = compiled
    assert call()["result"]["cached"] is True and not published


def test_missing_payload_is_refused_then_republished(compiled):
    call, params, published = compiled
    path = _payload(params)
    moved = path.rename(params.parent / "moved")
    env = call()
    assert not env["ok"] and (env["errors"][0]["stage"], env["errors"][0]["field"]) == ("artifact", "params")
    assert path.name in env["errors"][0]["message"] and "force=true" in env["errors"][0]["message"]
    again = call(force=True)
    assert again["ok"] and again["result"]["cached"] is False and published == ["pt"]
    assert path.read_bytes() == moved.read_bytes() and call()["result"]["cached"] is True


@pytest.mark.parametrize("damage", [
    lambda params: _payload(params).write_bytes(b"first"),
    lambda params: _payload(params, "coeff").write_bytes(b"SECOND payload"),  # same size
    lambda params: (params / "manifest.json").unlink(),
    lambda params: (params / "manifest.json").write_text("[]"),
    lambda params: (params / "manifest.json").write_text('{"word_bytes": 8, "parameters": []}'),
], ids=["truncated", "altered", "no-manifest", "malformed-manifest", "other-manifest"])
def test_damaged_store_is_refused(compiled, damage):
    call, params, _ = compiled
    damage(params)
    env = call()
    assert not env["ok"] and (env["errors"][0]["stage"], env["errors"][0]["field"]) == ("artifact", "params"), env


def test_lost_inspection_report_is_rewritten(compiled):
    call, params, _ = compiled
    report = params.parent / "inspect.json"
    report.unlink()
    assert call()["result"]["cached"] is True and report.is_file()
