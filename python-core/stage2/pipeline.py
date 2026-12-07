"""Offline bridge for verified Stage 1 artifacts and HFR0 planning bundles.

The Python runner is a reference executor, not a HAL/VM runtime. Raw payloads
stay in the Stage 1 artifact; only cold materialization and execution read them.
For session-ready HAL use bundle_emit.emit_native_runtime_bundle and invoke
its export with libhefra_runtime; do not reinterpret a native plan as Stage 1.
"""
from collections.abc import Mapping
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import math
import os
import re
import struct
import tempfile

from .. import hw
from ..cache import ContentStore, canonical_json, plan_key
from ..stage1 import ir as s1
from ..stage1.evaluator import Ciphertext, EvaluationKey, Evaluator, Plaintext, Poly, _psi, encode_coeff
from ..stage1.passes import scale_bits, scale_from_bits, verify_rns_artifact
from . import RnsOp, RnsProgram, Tensor, compile_plan
from .bundle_emit import Kind, Section, _json, _read_metadata, emit_bundle, encode_bundle, read_bundle
from .encode_plan import ROUTES
from .ir import CompileError, require
from .sharding import Evk, select_residue_format


_BUILD = "python-aot-bridge-v1"
_SLOTS = 2
_FORMATS = {"f16": "e", "f32": "f", "f64": "d", "complex<f64>": "dd", "i32": "i", "i64": "q", "ui32": "I", "ui64": "Q"}


def _digest(value):
    return sha256(canonical_json(value)).hexdigest()


def _name(value):
    return f"v{value.id}"


def _tensor(value):
    t = value.type
    if isinstance(t, s1.Tensor):
        return Tensor(_name(value), raw_bytes=math.prod(t.shape) * struct.calcsize("<" + _FORMATS[t.dtype]))
    return Tensor(_name(value), t.basis, getattr(t, "domain", "ntt"), getattr(t, "ncomp", 1),
                  scale_bits(t.scale) if hasattr(t, "scale") else None)


def _payload(artifact, directory, attrs):
    data = ContentStore(artifact.root / directory).validate(attrs["sha256"], attrs["byte_len"]).read_bytes()
    require(len(data) == attrs["byte_len"] and sha256(data).hexdigest() == attrs["sha256"],
            f"{directory} payload length or SHA-256 mismatch: {attrs['sha256']}")
    return data


def _adapt(artifact, elem_bytes):
    p, ctx, interface = artifact.program, artifact.context, artifact.interface
    basis = ctx.working_prime_universe + ctx.ordered_P
    require(not interface["host_pipeline"], "Stage 2 bridge does not support host orchestration yet")
    raw_bounds = dict(zip(p.args, interface["input_bounds"], strict=True))
    ops, pt_blobs = [], {}
    for op in p.ops:
        name = op.name.removeprefix("rns.")
        attrs = dict(op.attrs)
        if name == "evk_ref":
            # One key name may occur at several levels. Spans always address
            # the same full-universe, original-digit-order EVK representation.
            t = op.results[0].type
            attrs = {"evk": Evk(attrs["key_name"], tuple(range(len(ctx.digit_partition))), basis,
                                (t.src, t.dst), t.keyset, t.kind, t.galois_elt)}
        elif name == "mod_up":
            attrs["source_basis"] = ctx.active_digits(op.operands[0].type.basis)[attrs["digit_idx"]]
        elif name == "key_switch_inner":
            t = op.operands[-1].type
            attrs["direction"] = (t.src, t.dst)
        elif name == "encode_ckks":
            bound = raw_bounds.get(op.operands[0], {})
            attrs.update(slot_map=interface["crypto_context"]["slot_map"],
                         E_enc_allow=interface["profile"]["E_enc_allow"],
                         max_abs_bound=bound.get("max_abs_bound", max(map(abs, bound.get("real_interval", [0])))))
        elif name == "pt_ref":
            t = op.results[0].type
            count = ctx.N * len(t.basis)
            if attrs["byte_len"] != count * elem_bytes:
                data = _payload(artifact, "pt_blobs", attrs)
                residues = struct.unpack(f"<{count}{'I' if len(data) == 4 * count else 'Q'}", data)
                require(all(x < m for i, m in enumerate(t.basis) for x in residues[i*ctx.N:(i+1)*ctx.N]),
                        "noncanonical Stage 1 plaintext residues")
                data = struct.pack(f"<{count}{'I' if elem_bytes == 4 else 'Q'}", *residues)
                key = sha256(data).hexdigest()
                pt_blobs["pt", key] = data
            else:
                key = attrs["sha256"]
            attrs = {"key": key}
        elif name == "mod_reduce":
            raise CompileError("Stage 2 bridge does not support external raw accumulators yet")
        ops.append(RnsOp(op.name, tuple(map(_name, op.operands)), tuple(map(_tensor, op.results)), attrs))
    return RnsProgram(ctx.N.bit_length() - 1, {m: m for m in basis}, ctx.working_prime_universe, ctx.ordered_P,
                      tuple(map(_tensor, p.args)), tuple(ops), tuple(map(_name, p.returns)), ctx.context_id,
                      interface["numerical"]["conclusion"], {m: _psi(m, ctx.N) for m in basis},
                      interface["crypto_context"]["encoder_convention"]), pt_blobs


def _reference_encoder(artifact):
    coefficients = {}

    def encode(attrs, program):
        shape, dtype = tuple(attrs["shape"]), attrs["dtype"]
        bits = attrs["scale_bits"]
        key = attrs["sha256"], shape, dtype, bits
        if key not in coefficients:
            data = _payload(artifact, "raw_blobs", attrs)
            entries = struct.iter_unpack("<" + _FORMATS[dtype], data)
            slots = tuple(complex(*z) if len(z) == 2 else z[0] for z in entries)
            scale = scale_from_bits(bits)
            if (not isinstance(slots[0], complex) and len(slots) == artifact.context.N // 2 and
                    slots.count(slots[0]) == len(slots) and math.isfinite(slots[0])):
                # Full real broadcasts have only a DC coefficient.
                coefficients[key] = (round(Fraction(slots[0]) * Fraction(scale)),) + (0,) * (artifact.context.N - 1)
            else:
                coefficients[key] = tuple(encode_coeff(slots, scale, N=artifact.context.N))
        return coefficients[key]

    return encode


def _index(sections):
    index = next(s.data for s in sections.values() if s.kind == Kind.PLAN_INDEX)
    require(index.startswith(b'{"plans":'), "native HVM1 plans require hefra_session_invoke, not Stage 1 replay")
    return _read_metadata(index)["plans"]


def _record(sections, plan, kind):
    return _read_metadata(sections[plan[kind]].data)


def _check_reference(meta, scopes, artifact):
    p, ctx = artifact.program, artifact.context
    require(meta.get("stage1_root_sha256") == artifact.root_digest, "Stage 1 root digest mismatch")
    require(meta.get("context_id") == ctx.context_id, "bundle context_id mismatch")
    for field, ports in (("input_ports", p.args), ("output_ports", p.returns)):
        expected = {_name(v): _tensor(v).signature() for v in ports}
        require(_json(meta.get(field)) == _json(expected), f"bundle {field} mismatch (including scale_bits)")
    pt_scales = {scale_bits(v.type.scale) for op in p.ops for v in op.results if isinstance(v.type, s1.RnsPT)}
    for scope in ("coeff", "pt", "evk"):
        for entry in scopes[scope].values():
            for desc in entry["descriptors"]:
                require(desc.get("context_id") == ctx.context_id, f"{scope} parameter context_id mismatch")
                if scope != "evk":
                    require(desc.get("scale_bits") in pt_scales, f"{scope} parameter scale_bits mismatch")


def _identity(sections, name, artifact, query, residue_format, policy, research, store):
    plans = _index(sections)
    require(len(plans) == 1 and plans[0]["name"] == name, "invalid Plan Cache entry")
    plan = plans[0]
    meta = _record(sections, plan, "plan_meta")
    scopes = _record(sections, plan, "param_index")["scopes"]
    _check_reference(meta, scopes, artifact)
    require(meta.get("hardware_fingerprint") == query.fingerprint and meta["residue_format"] == residue_format and
            meta.get("plain_encode_policy") == policy, "cached Plan configuration mismatch")
    cfg = query.normalized
    target = cfg["target"]
    execs = _record(sections, plan, "exec_meta")
    imports = _record(sections, plan, "imports")
    # The bridge does not resolve native or opaque providers; reject a cache
    # entry that claims linking this compiler could not have performed.
    require(not meta["opaque_calls"] and all("toc_id" not in e for e in execs["executables"]),
            "unexpected provider in bridge Plan Cache")
    derived = []
    raw_refs = {r["sha256"] for r in artifact.interface["raw_refs"]}
    pt_refs = {r["sha256"] for r in artifact.interface["pt_refs"]}
    for scope in ("raw", "coeff", "pt"):
        for key, entry in scopes[scope].items():
            external = key in (raw_refs if scope == "raw" else pt_refs if scope == "pt" else ())
            for desc in entry["descriptors"]:
                directory = artifact.root / f"{scope}_blobs" if external else store / scope
                ContentStore(directory).validate(key, int(desc["byte_length"]))
            if scope != "raw":
                derived.append(key)
    return plan_key(stage1_root_sha256=artifact.root_digest, target=target, topology=target["links"],
                    domain_rank_order={d["id"]: d["ordered_members"] for d in target["collective_domains"]},
                    placement=cfg["placement"], profile=cfg["profile"], residue_format=residue_format,
                    reduction_width_policy={"version": "proved-width-v1", "selected": meta["reductions"]},
                    plain_encode=policy, planner_version="v1", providers=[],
                    budgets=dict(memory_bytes={d.id: d.limits.memory_bytes for d in query.devices()},
                                 workspace_bytes=0, inflight_slots=_SLOTS),
                    communication=dict(mode="A", transport=meta["transport"], research=research),
                    scheduler_version="v1", packer_version="v1", vm_version="v1",
                    kernel_refs=[_digest(execs)], derived_blob_refs=sorted(set(derived)),
                    import_signatures={f"{frame}:{i['symbol']}": _digest(i)
                                       for frame in ("imports", "initializer_imports") for i in imports[frame]},
                    hefra_build_id=_BUILD)


def _atomic_write(path, data, *, validate=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
        try:
            file.write(data)
            file.close()
            if validate is not None:
                validate(tmp)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _fat_bundle(plans):
    # Single-plan cache entries carry TOC IDs local to their own file. The
    # current bridge emits no native binaries, so only PLAN_INDEX refers to IDs.
    index, result = [], []
    for sections in plans:
        ids = {}
        for s in sections.values():
            if s.kind == Kind.PLAN_INDEX:
                continue
            require(s.kind not in (Kind.CPU_ELF, Kind.CUDA_CUBIN), "unexpected native code in planning bundle")
            ids[s.id] = len(result) + 2
            result.append(replace(s, id=ids[s.id]))
        plan, = _index(sections)
        index.append({k: v if k == "name" else ids[v] for k, v in plan.items()})
    return encode_bundle([Section(Kind.PLAN_INDEX, 1, _json(dict(schema_version=1, plans=index))), *result])


def compile_stage1_to_bundle(s1_dir, plan_targets, *, profile_path=None, placement_path=None,
                             plain_encode="auto", out_path=None, cache_dir=None, research_opaque=False) -> Path:
    """Compile one verified artifact for one or more target TOMLs, in order.

    Derived data goes in ``cache_dir/params/<scope>`` (or ``params/<scope>``
    beside the output without a cache). Cache hits revalidate all handoff and
    parameter metadata without reading raw or derived parameter payloads.
    """
    s1_dir = Path(s1_dir)
    require(type(research_opaque) is bool, "research_opaque must be boolean")
    require(plain_encode in (*ROUTES, "auto"), "unknown plaintext encoding policy")
    artifact = verify_rns_artifact(s1_dir, allow_research=research_opaque)
    require(not artifact.interface["imports"], "opaque Stage 1 imports require a resolved Stage 2 provider")
    if isinstance(plan_targets, (str, os.PathLike)):
        plan_targets = (plan_targets,)
    queries = {}
    for target in plan_targets:
        query = hw.load_query(target, profile_path, placement_path)
        name = query.normalized["target"]["name"]
        require(name not in queries, f"duplicate Plan name: {name!r}")
        queries[name] = query
    require(queries, "at least one target Plan is required")
    path = Path(out_path) if out_path is not None else s1_dir.with_suffix(".hefra")
    require(not path.resolve().is_relative_to(s1_dir.resolve()), "bundle output must be outside the Stage 1 artifact")
    cache = Path(cache_dir) if cache_dir is not None else None
    store = (path.parent if cache is None else cache) / "params"
    require(not store.resolve().is_relative_to(s1_dir.resolve()) and
            (cache is None or not cache.resolve().is_relative_to(s1_dir.resolve())),
            "cache must be outside the Stage 1 artifact")

    reference = _reference_encoder(artifact)
    validate = lambda file: read_bundle(file, allow_research=research_opaque)
    all_sections = []
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".hefra-plan-", dir=path.parent) as tmp:
        for name, query in queries.items():
            ctx = artifact.context
            devices = query.devices()
            gpus = [d for d in devices if d.backend == "cuda"]
            domains = query.normalized["target"]["collective_domains"]
            if len(domains) == 1:
                members = set(domains[0]["ordered_members"])
                gpus = [d for d in gpus if d.id in members]
            u32 = bool(gpus) and all(any(t.startswith("cuda-sm") for t in d.exec_targets) for d in gpus)
            fmt, elem = select_residue_format({m: m for m in ctx.working_prime_universe + ctx.ordered_P},
                                             ctx.working_prime_universe, ctx.ordered_P, u32)
            lookup = None if cache is None else cache / "stage2" / "index" / _digest(
                [_BUILD, artifact.root_digest, query.fingerprint, fmt, plain_encode, research_opaque])
            cached_key = None
            if lookup is not None and lookup.exists():
                cached_key = lookup.read_text(encoding="ascii")
                require(re.fullmatch("[0-9a-f]{64}", cached_key) is not None, "invalid Plan Cache lookup")
                sections = validate(cache / "stage2" / f"{cached_key}.hefra")
            else:
                program, pt_blobs = _adapt(artifact, elem)
                stream = compile_plan(program, query, sharding={"allow_research": research_opaque},
                                      encoding={"policy": plain_encode, "reference_encoder": reference},
                                      scheduling={"slots": _SLOTS})
                stream = replace(stream, metadata=stream.metadata | {
                    "stage1_root_sha256": artifact.root_digest, "plain_encode_policy": plain_encode})
                for (scope, key), data in (stream.param_blobs | pt_blobs).items():
                    ContentStore(store / scope).put(BytesIO(data), expected_sha256=key, expected_size=len(data))
                single = emit_bundle(Path(tmp) / "plan.hefra", {name: stream}, require_native=False)
                sections = validate(single)
            actual = _identity(sections, name, artifact, query, fmt, plain_encode, research_opaque, store)
            if cached_key is not None:
                require(actual == cached_key, "Plan Cache identity mismatch")
            elif lookup is not None:
                _atomic_write(cache / "stage2" / f"{actual}.hefra", encode_bundle(sections.values()))
                _atomic_write(lookup, actual.encode("ascii"))
            all_sections.append(sections)
    _atomic_write(path, _fat_bundle(all_sections), validate=validate)
    return path


def _unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate params.json key")
    return result


def _params(path):
    if path is None:
        return {}
    with Path(path).open(encoding="utf-8") as f:
        data = json.load(f, object_pairs_hook=_unique)
    require(type(data) is dict and data.keys() <= {"version", "stage1", "context_id", "inputs", "evks"}
            and type(data.get("version")) is int and data["version"] == 1 and type(data.get("context_id")) is str,
            "invalid reference params.json schema (expected version 1 and context_id)")
    canonical_json(data)  # rejects nonfinite numbers
    return data


def _ordered(values, artifact):
    if isinstance(values, Mapping):
        names = artifact.interface["input_names"]
        if set(values) != set(names):
            names = [v.id for v in artifact.program.args]
        require(set(values) == set(names), "input names or SSA IDs do not match Stage 1")
        return tuple(values[n] for n in names)
    require(not isinstance(values, (str, bytes)), "inputs must be a sequence or mapping")
    try:
        values = tuple(values)
    except TypeError as exc:
        raise CompileError("inputs must be a sequence or mapping") from exc
    require(len(values) == len(artifact.program.args), "input count does not match Stage 1")
    return values


def _input(record, t, ctx):
    if not isinstance(t, (s1.RnsCT, s1.RnsPT, s1.RnsPoly)):
        return record
    fields = {"basis", "domain"} | (set() if isinstance(t, s1.RnsPoly) else {"scale_bits"})
    fields |= {"components", "keyset"} if isinstance(t, s1.RnsCT) else {"limbs"}
    require(type(record) is dict and fields == record.keys() and
            record["basis"] == list(t.basis) and record["domain"] == t.domain, "invalid RNS input basis/domain or fields")
    poly = lambda limbs: Poly(t.basis, limbs, t.domain, ctx)
    if isinstance(t, s1.RnsPoly):
        return poly(record["limbs"])
    require(record["scale_bits"] == scale_bits(t.scale), "input scale_bits must match bit-for-bit")
    if isinstance(t, s1.RnsCT):
        return Ciphertext(tuple(map(poly, record["components"])), t.scale, record["keyset"])
    return Plaintext(poly(record["limbs"]), t.scale)


def _evks(records, artifact):
    expected = {r["key_name"]: r for r in artifact.interface["required_evks"]}
    require(type(records) is dict and records.keys() == expected.keys(), "missing or unexpected evaluation keys")
    result = {}
    ctx = artifact.context
    basis = ctx.working_prime_universe + ctx.ordered_P
    for name, record in records.items():
        spec = expected[name]
        require(type(record) is dict and record.keys() == {"keyset", "kind", "galois_elt", "direction", "basis", "rows"}
                and record["kind"] == spec["kind"] and record["galois_elt"] == spec.get("galois_elt")
                and record["direction"] == spec["dir"] and record["basis"] == list(basis),
                f"{name}: evaluation key descriptor mismatch")
        rows = record["rows"]
        require(type(rows) is list and len(rows) == len(ctx.digit_partition), f"{name}: evaluation key digit count mismatch")
        parts = tuple(tuple(Poly(basis, limbs, "ntt", ctx) for limbs in row) for row in rows)
        result[name] = EvaluationKey(ctx, record["keyset"], spec["kind"], spec.get("galois_elt"), *spec["dir"],
                                     basis, tuple(range(len(rows))), parts)
    return result


def run_bundle(bundle_path, *, plan_name=None, params_path=None, inputs=None, sk=None):
    """Evaluate a validated Plan's bound Stage 1 artifact, on the CPU only.

    Defaults to the first Plan and the sibling ``<model>.s1`` directory. A
    v1 params.json has ``version``, ``context_id``, optional ``stage1`` (path
    relative to params.json), ``inputs`` (ordered or by port name), and ``evks``
    (keyed by logical key name). RNS JSON ports specify basis, domain, exact
    scale_bits for CT/PT, and limb-major arrays (``components`` + ``keyset``
    for CT, ``limbs`` for PT/poly). EVKs specify keyset, kind, galois_elt,
    direction, full ordered basis, and rows[digit][component][limb][coeff].
    Python ``inputs`` may override the JSON inputs with evaluator values. An
    optional ``sk`` is checked for context/keyset only; no decryption occurs.
    Returns evaluator values in Stage 1 return order.
    """
    bundle_path = Path(bundle_path)
    sections = read_bundle(bundle_path)
    plans = _index(sections)
    plan = plans[0] if plan_name is None else next((p for p in plans if p["name"] == plan_name), None)
    require(plan is not None, f"unknown Plan {plan_name!r}")
    meta = _record(sections, plan, "plan_meta")
    scopes = _record(sections, plan, "param_index")["scopes"]
    data = _params(params_path)
    root = bundle_path.with_suffix(".s1")
    if "stage1" in data:
        require(type(data["stage1"]) is str and bool(data["stage1"]), "invalid stage1 path in params.json")
        root = Path(params_path).parent / data["stage1"]
    artifact = verify_rns_artifact(root)
    require(not artifact.interface["host_pipeline"], "reference execution does not support host orchestration")
    _check_reference(meta, scopes, artifact)
    ctx = artifact.context
    if params_path is not None:
        require(data["context_id"] == ctx.context_id, "params.json context_id mismatch")
    evks = _evks(data.get("evks", {}), artifact)
    if inputs is None:
        inputs = tuple(_input(record, v.type, ctx) for record, v in
                       zip(_ordered(data.get("inputs", ()), artifact), artifact.program.args, strict=True))
    else:
        inputs = _ordered(inputs, artifact)
    for value, arg in zip(inputs, artifact.program.args, strict=True):
        if isinstance(arg.type, (s1.RnsCT, s1.RnsPT, s1.RnsPoly)):
            require(getattr(getattr(value, "ctx", None), "context_id", None) == ctx.context_id,
                    "runtime input context_id mismatch")
    if sk is not None:
        require(getattr(getattr(sk, "ctx", None), "context_id", None) == ctx.context_id,
                "secret key context_id mismatch")
        require(all(v.keyset == sk.keyset for v in (*evks.values(), *(x for x in inputs if hasattr(x, "keyset")))),
                "secret key keyset mismatch")
    return Evaluator(artifact, evks=evks).evaluate(inputs)
