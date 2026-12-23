"""Measured workloads: hefra's own benchmark fixtures, their Stage 1 artifact and deterministic test keys.

A workload pins everything a measurement needs besides the decision: the
packed input, the independent reference output, the Stage 1 artifact (``.s1``)
and the evaluation keys. Keys come from ``benchmarks/_ckks_client.py`` with a
public seed: they are test keys, not production keys. The fixture and the
references are built exactly as ``benchmarks/<name>/run.py`` builds them.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from math import isqrt
from pathlib import Path
import re
from time import perf_counter
from types import SimpleNamespace

from .decision import canonical_json, s1_identity, text_sha256

FORMATS = {"single": "canonical_u64_le", "dual": "canonical_u32_le"}
BENCHMARKS = {
    # name: (allowed variant keys and values, defaults)
    "bsgs_conv_block": ({"shape": ("small", "full"), "degree": (3, 7)}, {"shape": "full", "degree": 7}),
    "resnet20_stage": ({"blocks": (1, 2), "degree": (3, 7), "small": (False, True)},
                       {"blocks": 2, "degree": 3, "small": False}),
    "resnet20_native": ({}, {}),
    # plan_server's own: rescale(x*w1) -> arthas.double@1 (external kernel slot) -> rescale(*w2)
    "custom_double": ({"small": (False, True)}, {"small": False}),
}


class WorkloadError(ValueError):
    pass


@dataclass(frozen=True)
class Workload:
    id: str
    benchmark: str
    variant: dict
    catalog: str
    seed: int
    residue_format: str
    name: str
    slots: int
    depth: int
    s1: str
    s1_sha256: str
    evk_content_ids: str          # path of the JSON {logical key name: sha256} for decisions
    evk_mounts: list              # [[scope, content_id, path], ...] for the runtime
    ctx_spec: dict
    input_basis: list
    input_scale: float
    output_basis: list
    output_scale: float
    ncomp_in: int
    ncomp_out: int
    stats: dict
    fixture: str                  # .npz with "input" and "expected" (packed slots)
    seconds: dict
    context: dict | None = None   # prime catalogue (custom.context_record), for slot builds
    imports: list | None = None   # research imports: [{"semantic_id", "contract_sha256"}]

    def summary(self) -> dict:
        out = {k: v for k, v in asdict(self).items() if k not in ("evk_mounts", "ctx_spec")}
        out["ring_degree"] = self.ctx_spec["N"]
        return out


def _variant(benchmark: str, given: dict | None) -> dict:
    if given is not None and not isinstance(given, dict):
        raise WorkloadError("variant must be an object")
    if benchmark not in BENCHMARKS:
        raise WorkloadError(f"unknown benchmark {benchmark!r}; available: {list(BENCHMARKS)}")
    allowed, defaults = BENCHMARKS[benchmark]
    variant = dict(defaults)
    for key, value in (given or {}).items():
        if key not in allowed:
            raise WorkloadError(f"{benchmark}: unknown variant key {key!r}; allowed: {list(allowed)}")
        if value not in allowed[key]:
            raise WorkloadError(f"{benchmark}: {key} must be one of {allowed[key]}")
        variant[key] = value
    return variant


def _fixture(benchmark: str, variant: dict):
    """(segment name, model, slots, packed input, packed reference) as run.py builds them."""
    import numpy as np  # noqa: F401  (fixtures return numpy arrays)
    if benchmark == "bsgs_conv_block":
        from benchmarks.bsgs_conv_block.model import conv2d, seeded_fixture
        small = variant["shape"] == "small"
        shape, slots = ((4, 8, 8), 256) if small else ((16, 32, 32), 16384)
        block, x, weights, bias = seeded_fixture(shape, slots, degree=variant["degree"])
        layout = block.conv.layout
        expected = conv2d(x, weights, bias, pad=1)
        return "b1", block, slots, layout.pack(x), layout.pack(x + block.act(expected))
    from benchmarks.resnet20_stage.model import seeded_fixture
    slots = 256 if variant["small"] else 16384
    stage, x = seeded_fixture(variant["blocks"], slots, width=min(32, isqrt(slots // 16)), degree=variant["degree"])
    return "b2", stage, slots, stage.layout.pack(x), stage.layout.pack(stage.direct(x))


def prepare(workspace: Path, benchmark: str, variant: dict | None = None, *, catalog: str | None = None,
            seed: int | None = None, workers: int | None = None):
    variant = _variant(benchmark, variant)  # checked before any native import
    if benchmark == "resnet20_native":
        from .resnet20_native import prepare_native
        if catalog not in (None, "rational") or seed not in (None, 17, 23):
            raise WorkloadError("resnet20_native requires the rational Q43/P11 catalog and seed 17 or 23")
        return prepare_native(workspace, 17 if seed is None else seed, workers or 3)
    catalog = "single" if catalog is None else catalog
    seed = 0 if seed is None else seed
    if catalog not in FORMATS:
        raise WorkloadError(f"catalog must be one of {list(FORMATS)}")

    import numpy as np
    from benchmarks._ckks_client import CkksClient, context_spec_dict
    from benchmarks._single_track_driver import _key, _stage1
    from hefra.stage1.native import scale_from_bits
    ident = text_sha256(canonical_json({"benchmark": benchmark, "variant": variant, "catalog": catalog,
                                        "seed": seed}))[:20]
    root = workspace / "workloads" / ident
    record = root / "workload.json"
    if record.is_file():
        data = json.loads(record.read_text(encoding="utf-8"))
        loaded = Workload(**data)
        if s1_identity(Path(loaded.s1)) == loaded.s1_sha256:
            return loaded
    root.mkdir(parents=True, exist_ok=True)
    cache = workspace / "bench-cache"
    timings = {}

    if benchmark == "custom_double":
        from . import custom
        start = perf_counter()
        slots = 256 if variant["small"] else 16384
        x, w1, w2, reference = custom.fixture(slots, seed)
        timings["fixture"] = round(perf_counter() - start, 3)
        start = perf_counter()
        s1 = root / "model.s1"
        if s1.exists():
            import shutil
            shutil.rmtree(s1)
        artifact, ctx = custom.model_stage1(s1, slots, catalog, w1, w2)
        manifest = artifact.manifest
        timings["stage1"] = round(perf_counter() - start, 3)
        name, depth, packed, expected = "custom_double", custom.DEPTH, x, reference
        stats = {"rotation_steps": set(), "imports": len(manifest["imports"])}
    else:
        start = perf_counter()
        name, model, slots, packed, expected = _fixture(benchmark, variant)
        timings["fixture"] = round(perf_counter() - start, 3)

        start = perf_counter()
        args = SimpleNamespace(catalog=catalog, **{k: variant.get(k) for k in ("small", "shape", "degree", "blocks")})
        s1, _digest, ctx, manifest, stats = _stage1(args, cache, name, model, slots, model.depth, 2.0, None)
        timings["stage1"] = round(perf_counter() - start, 3)
        if stats["rotation_steps"] != model.required_rotations():
            raise WorkloadError(f"{benchmark}: traced rotations differ from the fixture's contract")
        depth = model.depth
    in_port, = manifest["interface"]["inputs"]
    out_port, = manifest["interface"]["outputs"]

    start = perf_counter()
    fmt = FORMATS[catalog]
    evks = list({e["key_name"]: {k: e[k] for k in ("key_name", "kind", "galois_elt")}
                 for e in manifest["evks"]}.values())
    ctx_spec = context_spec_dict(ctx)
    ids, mounts = {}, {}
    if evks:
        client = CkksClient(ctx_spec, fmt, seed=seed)
        try:
            ids, mounts = client.provision_evks(evks, cache / "evk" / _key(ctx_spec, fmt, seed), workers=workers)
        finally:
            client.close()
    timings["keys"] = round(perf_counter() - start, 3)

    ids_path = root / "evk_content_ids.json"
    ids_path.write_text(json.dumps(ids, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    fixture = root / "fixture.npz"
    np.savez(fixture, input=np.asarray(packed), expected=np.asarray(expected))
    workload = Workload(
        id=ident, benchmark=benchmark, variant=variant, catalog=catalog, seed=seed, residue_format=fmt,
        name=name, slots=slots, depth=depth, s1=str(s1), s1_sha256=s1_identity(Path(s1)),
        evk_content_ids=str(ids_path), evk_mounts=[[scope, key, path] for (scope, key), path in mounts.items()],
        ctx_spec=ctx_spec, input_basis=list(in_port["basis"]), input_scale=scale_from_bits(in_port["scale_bits"]),
        output_basis=list(out_port["basis"]), output_scale=scale_from_bits(out_port["scale_bits"]),
        ncomp_in=in_port["ncomp"], ncomp_out=out_port["ncomp"],
        stats=dict(stats, rotation_steps=sorted(stats["rotation_steps"])), fixture=str(fixture), seconds=timings,
        context=_context(ctx), imports=[{"semantic_id": r["callee"], "contract_sha256": r.get("contract_sha256")}
                                        for r in manifest.get("imports") or []])
    record.write_text(json.dumps(asdict(workload), indent=2) + "\n", encoding="utf-8")
    return workload


def _context(ctx) -> dict:
    from .custom import context_record
    return context_record(ctx)


def load(workspace: Path, ident: str):
    if not isinstance(ident, str) or not re.fullmatch("[0-9a-f]{20}", ident):
        raise WorkloadError(f"unknown workload {ident!r}; call prepare_workload first")
    record = workspace / "workloads" / ident / "workload.json"
    if not record.is_file():
        raise WorkloadError(f"unknown workload {ident!r}; call prepare_workload first")
    data = json.loads(record.read_text(encoding="utf-8"))
    if data.get("benchmark") == "resnet20_native":
        from .resnet20_native import NativeWorkload
        return NativeWorkload.load(workspace, ident, data)
    return Workload(**data)
