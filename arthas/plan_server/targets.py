"""Materialize card-count and transport decisions as a hefra target TOML.

A full-machine target (e.g. ``targets/4x_v100_pcie.toml``) describes every
device and link. A decision picks some GPUs in rank order and a collective
transport. The derived TOML keeps the host CPU, the chosen GPUs and the links
among them, and declares one collective domain for two or more GPUs. Whether
hefra accepts that combination is checked by ``hefra.hw.load_query`` and
Stage 2, never here.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import tomllib

from .decision import text_sha256

_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")
_TOP_KEYS = ("schema_version", "name", "spmd_multi_node", "devices", "collective_domains", "links")


class TargetError(ValueError):
    pass


def derive_target(base: Path, gpus: list[str], transport: str | None = None, domain: str = "gpu_mesh") -> str:
    """Return the TOML text of ``base`` restricted to the host CPU and ``gpus``."""
    raw = base.read_bytes()
    data = tomllib.loads(raw.decode("utf-8"))
    unknown = [k for k in data if k not in _TOP_KEYS]
    if unknown:
        raise TargetError(f"{base.name}: unsupported top-level keys {unknown}")
    devices = data.get("devices", [])
    by_id = {d.get("id"): d for d in devices}
    for gpu in gpus:
        if gpu not in by_id:
            raise TargetError(f"{base.name}: no device {gpu!r}; devices are {list(by_id)}")
        if by_id[gpu].get("backend") != "cuda":
            raise TargetError(f"{base.name}: device {gpu!r} is not a CUDA device")
    keep = {d["id"] for d in devices if d.get("backend") == "cpu"} | set(gpus)

    suffix = "+".join(gpus) + (f"--{transport}" if len(gpus) > 1 else "")
    top = {"schema_version": data["schema_version"], "name": f"{data.get('name', base.stem)}--{suffix}"}
    if "spmd_multi_node" in data:
        top["spmd_multi_node"] = data["spmd_multi_node"]
    tables = {
        "devices": [d for d in devices if d["id"] in keep],
        "collective_domains": ([{"id": domain, "ordered_members": list(gpus), "transport": transport}]
                               if len(gpus) > 1 else []),
        "links": [link for link in data.get("links", []) if link["src"] in keep and link["dst"] in keep],
    }
    header = (f"# Derived by arthas/plan_server from {base.name} (sha256 {text_sha256(raw.decode('utf-8'))[:16]}).\n"
              f"# GPUs in rank order: {', '.join(gpus)}; collective transport: {transport or 'none (single GPU)'}.\n")
    text = header + dump_target(top, tables)
    expected = dict(top, **{k: v for k, v in tables.items() if v})
    if tomllib.loads(text) != expected:
        raise TargetError("internal error: derived TOML does not round-trip")
    return text


def dump_target(top: dict, tables: dict[str, list[dict]]) -> str:
    lines = [f"{_key(k)} = {_value(v)}" for k, v in top.items()]
    for name, rows in tables.items():
        for row in rows:
            lines.append("")
            lines.append(f"[[{name}]]")
            lines.extend(f"{_key(k)} = {_value(v)}" for k, v in row.items())
    return "\n".join(lines) + "\n"


def _key(key: str) -> str:
    return key if _BARE_KEY.fullmatch(key) else json.dumps(key, ensure_ascii=False)


def _value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise TargetError("non-finite float in target")
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ", ".join(_value(v) for v in value) + "]"
    if isinstance(value, dict):
        if not value:
            return "{}"
        return "{ " + ", ".join(f"{_key(k)} = {_value(v)}" for k, v in value.items()) + " }"
    raise TargetError(f"unsupported TOML value {value!r}")


def materialize(spec, workspace: Path) -> tuple[Path | None, str | None]:
    """Return (path, text) for a decision target; ``("cpu" -> (None, None))``."""
    if spec == "cpu":
        return None, None
    if isinstance(spec, Path):
        return spec, spec.read_text(encoding="utf-8")
    text = derive_target(Path(spec["base"]), spec["gpus"], spec.get("transport"), spec.get("domain", "gpu_mesh"))
    path = workspace / "targets" / f"{text_sha256(text)[:20]}.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")
    return path, text
