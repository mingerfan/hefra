"""Read a Stage 1 artifact (``.s1``) for planning.

Two levels:
- controls: manifest.json only, pure Python, works without the native build.
  Nothing here is verified; Gate 1B runs only at the IR level.
- ir: ``verify_rns_artifact`` (Gate 1B) plus an operation census, which needs
  the native MLIR build of this hefra checkout.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re

from .decision import file_sha256, s1_identity

_BASIS = re.compile(r"#rns\.basis<\s*ids\s*=\s*\[([0-9,\s]*)\]\s*>")  # printed as `ids = [...]`
# Operations the cost profile can price (targets/default_profile.toml [kernels.*]).
COST_KEYS = {"rns.ntt": "ntt", "rns.intt": "ntt", "rns.mod_up": "base_conv", "rns.mod_reduce": "base_conv"}


def describe_controls(root: Path) -> dict:
    m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    ctx = m["crypto_context"]
    levels = ctx["basis_at_level"]
    n = ctx["ring"]["N"]
    raw = m.get("raw_blobs") or []
    pt = m.get("pt_blobs") or []
    evks = m.get("evks") or []
    return {
        "s1_sha256": s1_identity(root),
        "verified": False,
        "manifest_version": m.get("version"),
        "context_id": m.get("context_id"),
        "ring_degree": n,
        "log_n": n.bit_length() - 1,
        "catalog": ctx.get("catalog"),
        "security_profile": ctx.get("security_profile"),
        "working_primes": len(ctx["working_prime_universe"]),
        "special_primes": len(ctx["ordered_P"]),
        "levels": len(levels),
        "limbs_per_level": [len(b) for b in levels],
        "digits": len(ctx.get("digit_partition") or []),
        "interface": m.get("interface"),
        "raw_blobs": {"count": len(raw), "bytes": sum(int(r.get("byte_len", 0)) for r in raw)},
        "pt_blobs": {"count": len(pt)},
        "evks": [{k: e.get(k) for k in ("key_name", "kind", "galois_elt") if k in e} for e in evks],
        "research_imports": [r.get("callee") for r in m.get("imports") or []],
        "numerical_status": m.get("numerical_status"),
        "conditional_status": m.get("conditional_status"),
        "host_pipeline_steps": len(m.get("host_pipeline") or []),
    }


def check_param_store(store: Path, evk_root: Path | None = None) -> str:
    """Rehash every published parameter blob; return the manifest's digest or raise ValueError/OSError.

    The compiler lists EVKs but never publishes them: they are mounted at run
    time. They are checked only when ``evk_root`` says where they are.
    """
    manifest = store / "manifest.json"
    try:
        for entry in json.loads(manifest.read_text(encoding="utf-8"))["parameters"]:
            scope, key, size = entry["scope"], entry["key"], int(entry["byte_length"])
            if not re.fullmatch("[0-9a-f]{64}", key) or not re.fullmatch("[a-z0-9_]+", scope):
                raise ValueError("invalid parameter reference")
            if scope == "evk" and evk_root is None:
                continue
            path = (evk_root if scope == "evk" else store) / scope / (key + ".bin")
            if path.stat().st_size != size or file_sha256(path) != key:
                raise ValueError(f"wrong size or digest for {scope}/{key}")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"malformed parameter manifest: {exc!r}") from exc
    return file_sha256(manifest)


def _limbs(text: str) -> int | None:
    found = _BASIS.search(text)
    if not found:
        return None
    ids = [x for x in found.group(1).replace(" ", "").split(",") if x]
    return len(ids)


def census_ir(root: Path) -> dict:
    """Gate 1B plus per-operation counts. Raises if the native build is unavailable."""
    from hefra.stage1._native_artifact import verify_rns_artifact

    artifact = verify_rns_artifact(root, allow_research=True)
    counts, priced = Counter(), Counter()

    def walk(op):
        for region in op.regions:
            for block in region.blocks:
                for child in block.operations:
                    inner = child.operation
                    counts[inner.name] += 1
                    key = COST_KEYS.get(inner.name)
                    if key:
                        types = [str(r.type) for r in inner.results] or [str(v.type) for v in inner.operands]
                        priced[(inner.name, key, _limbs(types[0]) if types else None)] += 1
                    walk(inner)

    walk(artifact.module.operation)
    try:  # value names for placement keys (hefra P4: stage2/_value_names.py)
        from hefra.stage2._value_names import value_table
        values = value_table(artifact.module, artifact.manifest)
    except ImportError:
        values = None
    return {
        "verified": True,
        "values": values,
        "operations": dict(sorted(counts.items())),
        "priced_operations": [
            {"op": op, "cost_key": key, "limbs": limbs, "count": count}
            for (op, key, limbs), count in sorted(priced.items(), key=lambda kv: (kv[0][0], kv[0][2] or 0))
        ],
    }
