"""P3 code tools: list_slots, describe_slot, open_workspace, read_workspace, write_source, build, verify, propose.

Plus the glue that turns a decision's slot references into ``compile_stage2``
arguments: external-kernel selectors (``kernel_bindings``), static-export
replacements (``kernel_overrides``) and Stage 2 passes (``extra_passes``). C++
passes live in another native profile, so a decision that uses one compiles in
a child process started with ``hefra --extra-ext arthas/<name>``.
"""
from __future__ import annotations

from contextlib import ExitStack
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .decision import HEFRA_ROOT, SCHEMA, file_sha256
from .slots import CPP_KINDS, CUDA_KINDS, catalogue, find, template
from .workspace import (SlotError, build_cpp, build_cuda, latest_build, load, open_workspace, propose,
                        staged_in_hefra, write_source)


def _tool_error(exc: SlotError):
    from .tools import ToolError
    return ToolError(exc.stage, str(exc), "SlotError", exc.field)


def _ws(server, name):
    try:
        return load(server.workspace, name)
    except SlotError as exc:
        raise _tool_error(exc) from exc


# --------------------------------------------------------------------------- compile glue

def cpp_pass_workspaces(decision) -> list:
    return sorted({ref["workspace"] for ref in decision.stage2_passes if "workspace" in ref})


def _target_sm(query) -> int | None:
    if query is None:
        return None
    for device in query.devices():
        if device.backend == "cuda":
            for target in device.exec_targets:
                if target.startswith("cuda-sm"):
                    return int(target[len("cuda-sm"):])
    return None


def _image(build: dict, entry: str) -> dict:
    for image in build["images"]:
        if entry in image["entries"]:
            return image
    raise SlotError("build", f"no built image exports {entry!r}; rebuild after changing slot.json")


def _cuda_selector(server, ws, config: dict):
    """A trusted selector for hefra: picks this workspace's audited image for each call site."""
    entry = config.get("entry")
    launch = config.get("launch") or {}
    block = int(launch.get("block", 256))
    names = list(launch.get("constants", []))
    if not entry or any(n not in ("n", "rows", "ncomp", "words") for n in names) or len(names) > 4:
        raise SlotError("decision", f"{ws.name}: slot.json needs entry and launch.constants from n/rows/ncomp/words")

    def select(call, target):
        from hefra.stage2.native import CudaKernel
        if target.backend != "cuda":
            raise ValueError(f"slot {ws.name} is CUDA-only; this plan targets {target.backend}")
        build = latest_build(ws, target.sm, call.context_id)
        image = _image(build, entry)
        port = call.inputs[0]
        basis = [int(b) for b in port["basis"]]
        context = build.get("context")
        if context and basis != [int(q) for q in context["working_primes"][:len(basis)]]:
            raise ValueError(f"slot {ws.name}: call basis is not a prefix of the prime catalogue the image was "
                             f"built for (context {context.get('context_id')})")
        value = {"n": call.ring_degree, "rows": len(basis), "ncomp": port["ncomp"]}
        value["words"] = value["n"] * value["rows"] * value["ncomp"]
        return CudaKernel(image=Path(image["cubin"]), entry=entry, sidecar=Path(image["sidecar"]),
                          grid=((value["words"] + block - 1) // block, 1, 1),
                          constants=tuple(value[n] for n in names))
    return select


def slot_arguments(server, decision, query) -> dict:
    """compile_stage2 keyword arguments for the decision's code slots."""
    from .tools import ToolError, _s1_imports
    imports = _s1_imports(decision.s1)
    kwargs = {}
    if imports or decision.research:
        kwargs["allow_research"] = True
    try:
        if decision.kernel_bindings:
            contracts = {r["callee"]: r["contract_sha256"] for r in imports}
            bindings = {}
            for ref in decision.kernel_bindings:
                ws = load(server.workspace, ref["workspace"])
                if ws.kind not in ("external_kernel", "cuda_kernel"):
                    raise SlotError("decision", f"{ws.name} is a {ws.slot['id']} workspace, not a kernel",
                                    "kernel_bindings")
                config = ws.config()
                semantic = ref.get("semantic_id") or config.get("semantic_id")
                if semantic not in contracts:
                    raise SlotError("decision", f"the .s1 imports {sorted(contracts)}, not {semantic!r}",
                                    "kernel_bindings")
                contract = ref.get("contract_sha256") or contracts[semantic]
                bindings[(semantic, contract)] = _cuda_selector(server, ws, config)
            kwargs["kernel_bindings"] = bindings
        if decision.kernel_overrides:
            from hefra.stage2.native import KernelOverride
            sm = _target_sm(query)
            if sm is None:
                raise SlotError("decision", "kernel overrides need a CUDA target", "kernel_overrides")
            overrides = {}
            for ref in decision.kernel_overrides:
                ws = load(server.workspace, ref["workspace"])
                if ws.kind != "kernel_override":
                    raise SlotError("decision", f"{ws.name} is a {ws.slot['id']} workspace", "kernel_overrides")
                config = ws.config()
                replaces = ref.get("replaces") or config.get("replaces")
                image = _image(latest_build(ws, sm), config["entry"])
                overrides[replaces] = KernelOverride(Path(image["cubin"]), config["entry"], Path(image["sidecar"]))
            kwargs["kernel_overrides"] = overrides
        passes = []
        for ref in decision.stage2_passes:
            if "pipeline" in ref:
                passes.append(ref["pipeline"])
                continue
            ws = load(server.workspace, ref["workspace"])
            if ws.slot["id"] != "mlir_pass.stage2_flow":
                raise SlotError("decision", f"{ws.name} is a {ws.slot['id']} workspace", "stage2_passes")
            latest_build(ws)
            passes.extend([ref["pass"]] if ref.get("pass") else ws.config().get("passes", []))
        if passes:
            kwargs["extra_passes"] = tuple(passes)
    except SlotError as exc:
        raise ToolError(exc.stage, str(exc), "SlotError", exc.field) from exc
    return kwargs


_DRIVER = """import json, sys
from arthas.plan_server.codetools import child_main
sys.exit(child_main(json.loads(sys.argv[1])))
"""


def run_child_compile(server, decision, target_path, out: Path, report: dict | None) -> Path:
    from .tools import ToolError
    names = cpp_pass_workspaces(decision)
    driver = server.workspace / "child_compile.py"
    driver.write_text(_DRIVER, encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "child.json"
    result_path.unlink(missing_ok=True)
    args = {"workspace": str(server.workspace), "decision": str(decision.root),
            "target": None if target_path is None else str(target_path), "out": str(out)}
    argv = [sys.executable, "-m", "hefra"]
    for name in names:
        argv += ["--extra-ext", f"arthas/{name}"]
    argv += [str(driver), json.dumps(args)]
    env = dict(os.environ, ARTHAS_PLAN_CHILD="1", ARTHAS_PLAN_REGISTER=",".join(names))
    try:
        with ExitStack() as stack:
            for name in names:  # the child rebuilds the profile if needed, so it must see the sources
                stack.enter_context(staged_in_hefra(_ws(server, name)))
            done = subprocess.run(argv, cwd=HEFRA_ROOT, capture_output=True, text=True, env=env)
    except SlotError as exc:
        raise _tool_error(exc) from exc
    sys.stderr.write(done.stderr[-4000:])
    if not result_path.is_file():
        raise ToolError("environment", f"child compile with {names} produced no result (exit {done.returncode}):\n"
                        + "\n".join((done.stdout + done.stderr).strip().splitlines()[-30:]))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if not result.get("ok"):
        raise ToolError(result.get("stage", "stage2"), result.get("message", ""), result.get("type"))
    if report is not None:
        report.update(result.get("report") or {}, child_profile=[f"arthas/{n}" for n in names])
    return out / "model.hefra"


def child_main(args: dict) -> int:
    """Runs inside ``hefra --extra-ext arthas/<name> ...``: register slot passes, compile, write child.json."""
    from .tools import PlanServer, ToolError
    out = Path(args["out"])
    result = {"ok": False}
    try:
        for name in filter(None, os.environ.get("ARTHAS_PLAN_REGISTER", "").split(",")):
            importlib.import_module(f"hefra.arthas.{name}").register_passes()
        server = PlanServer(args["workspace"])
        decision = server.decision(args["decision"])
        report = {}
        server.compile_into(decision, None if args["target"] is None else Path(args["target"]), out, report)
        result = {"ok": True, "report": report}
    except ToolError as exc:
        result = dict(exc.as_dict(), ok=False)
    except Exception as exc:  # noqa: BLE001 - reported to the parent verbatim
        result = {"ok": False, "stage": "stage2", "type": type(exc).__name__, "message": str(exc)}
    (out / "child.json").write_text(json.dumps(result, default=str) + "\n", encoding="utf-8")
    return 0 if result["ok"] else 1


# --------------------------------------------------------------------------- tool handlers

def _list_slots(server, args):
    from .tools import hefra_revision
    revision = hefra_revision()
    out = catalogue(revision.get("commit"))
    root = server.workspace / "slots"
    out["workspaces"] = sorted(p.parent.name for p in root.glob("*/workspace.json")) if root.is_dir() else []
    return out


def _builtin_exports() -> list:
    meta = json.loads((HEFRA_ROOT / "runtime/cuda/rns_dispatch_kernels.meta.json").read_text(encoding="utf-8"))
    return meta["kernels"]


def _describe_slot(server, args):
    from .tools import ToolError, hefra_revision
    slot = find(args["slot"], hefra_revision().get("commit"))
    if slot is None:
        raise ToolError("arguments", f"unknown slot {args['slot']!r}; call list_slots", field="slot")
    out = {"slot": slot}
    try:
        out["template_files"] = sorted(template(slot, "example"))
    except ValueError:
        out["template_files"] = []
    if slot["kind"] == "kernel_override":
        out["replaceable_exports"] = [k for k in _builtin_exports() if k["entry_name"].endswith("_u64")
                                      or not k["entry_name"].endswith("_u32")]
        out["abi_source"] = "runtime/cuda/rns_dispatch_kernels.cu (WORD_KERNEL signatures; bindings in order, then u64 constants)"
    if slot["kind"] in ("external_kernel", "cuda_kernel"):
        out["abi"] = {
            "sidecar": "schema_version 1: entry_name, binding_count, constant_count, binding_access (RO/RW), "
                       "binding_format, binding_min_align, fixed_block_dim, max_dynamic_shared_bytes, in_place_pairs",
            "external_call": "binding 0 = input ciphertext (RO), binding 1 = output ciphertext (RW), both "
                             "[component][limb][coefficient] canonical words; constants are u64 kernel parameters "
                             "after the pointers",
            "slot.json": {"entry": "kernel entry", "semantic_id": "the logical import it implements",
                          "launch": {"block": "threads per block (= sidecar fixed_block_dim.x)",
                                     "constants": "names from n, rows, ncomp, words (grid = ceil(words/block))"},
                          "primes_header": "optional: generated header with the workload's primes"},
            "workload": "custom_double (prepare_workload) imports arthas.double@1: y = 2x mod q per limb",
        }
    return out


def _open_workspace(server, args):
    from .tools import hefra_revision
    try:
        ws = open_workspace(server.workspace, args["name"], args["slot"], hefra_revision(),
                            reset=bool(args.get("reset")))
    except SlotError as exc:
        raise _tool_error(exc) from exc
    return dict(ws.summary(), sources={k: (ws.src / k).read_text(encoding="utf-8") for k in ws.files()})


def _read_workspace(server, args):
    ws = _ws(server, args["name"])
    return dict(ws.summary(), sources={k: (ws.src / k).read_text(encoding="utf-8") for k in ws.files()})


def _write_source(server, args):
    ws = _ws(server, args["name"])
    try:
        return write_source(ws, args["path"], args["content"])
    except SlotError as exc:
        raise _tool_error(exc) from exc


def _slot_workload(server, ident):
    from .tools import ToolError, _load_workload
    workload = _load_workload(server, ident)
    if workload.benchmark == "resnet20_native":
        raise ToolError("arguments", "native P1 uses fixed compile and measure without code slots", field="workload")
    return workload


def _build(server, args):
    from .tools import ToolError, _int_arg
    ws = _ws(server, args["name"])
    try:
        if ws.kind in CUDA_KINDS:
            sm = _int_arg(args, "sm", 80, 50, 120)
            context = None
            if args.get("workload"):
                context = _slot_workload(server, args["workload"]).context
            elif ws.config().get("primes_header"):
                raise SlotError("build", "this kernel needs a workload for its prime catalogue", "workload")
            return build_cuda(ws, sm, context)
        if ws.kind in CPP_KINDS:
            return build_cpp(ws)
    except SlotError as exc:
        raise _tool_error(exc) from exc
    raise ToolError("build", f"no build for slot kind {ws.kind!r}")


def _decision(workload, target, **slots) -> dict:
    return {"json": {"schema": SCHEMA, "s1": {"path": workload.s1, "sha256": workload.s1_sha256}, "target": target,
                     "evk_content_ids": workload.evk_content_ids, "options": {},
                     **{k: v for k, v in slots.items() if v},
                     "provenance": {"proposer": "plan_server.verify"}}}


def _words(values):
    import numpy as np
    return np.asarray(values, dtype=np.uint64)


def _compare(server, workload, target, candidate: dict, devices, tolerance) -> dict:
    """Same input ciphertext through the built-in plan and the candidate plan; compare words, then decrypt."""
    return compare_decisions(server, workload, _decision(workload, target),
                             _decision(workload, target, **candidate), devices, tolerance)


def compare_decisions(server, workload, base, candidate, devices, tolerance) -> dict:
    import numpy as np
    from benchmarks._ckks_client import CkksClient
    from .tools import Runner, compile_for_run
    base_c = compile_for_run(server, base)
    cand_c = compile_for_run(server, candidate)
    base_r = Runner(server, base_c, workload, devices)
    cand_r = Runner(server, cand_c, workload, devices)
    fixture = np.load(workload.fixture)
    client = CkksClient(workload.ctx_spec, workload.residue_format, seed=workload.seed)
    try:
        ct = client.encrypt(fixture["input"], tuple(workload.input_basis), workload.input_scale, nonce=0)
        (base_w,), (base_i,), _ = base_r.round(ct)
        (cand_w,), (cand_i,), _ = cand_r.round(ct)
        errors = [float(np.max(np.abs(np.asarray(client.decrypt(w, tuple(workload.output_basis),
                                                                  workload.output_scale, ncomp=workload.ncomp_out))
                                       - fixture["expected"]))) for w in (base_w, cand_w)]
    finally:
        client.close()
    a, b = _words(base_w), _words(cand_w)
    mismatched = int(np.count_nonzero(a != b)) if a.shape == b.shape else None
    identical = mismatched == 0
    return {"passed": bool(identical and errors[1] < tolerance), "words_identical": identical,
            "mismatched_words": mismatched, "words": int(a.size),
            "base": {"model_sha256": base_c["model_sha256"], "ms": round(base_i.invocation_wall_ns / 1e6, 4),
                     "max_abs_error": errors[0]},
            "candidate": {"model_sha256": cand_c["model_sha256"], "ms": round(cand_i.invocation_wall_ns / 1e6, 4),
                          "max_abs_error": errors[1], "stage2_report": cand_c.get("stage2_report")},
            "same_bundle": base_c["model_sha256"] == cand_c["model_sha256"], "tolerance": tolerance}


def _verify_unit(server, ws, workload, target, devices) -> dict:
    """The kernel alone on random canonical residues, against y = 2x mod q per limb (exact)."""
    import numpy as np
    from . import custom
    from .decision import s1_identity
    from .tools import _gpu_uuids, compile_for_run
    unit = Path(workload.s1).parent / "unit.s1"
    if not (unit / "manifest.json").is_file():
        custom.unit_stage1(unit, workload.slots, workload.catalog)
    manifest = json.loads((unit / "manifest.json").read_text(encoding="utf-8"))
    port, = manifest["interface"]["inputs"]
    primes = [int(q) for q in port["basis"]]
    n = workload.ctx_spec["N"]
    source = {"json": {"schema": SCHEMA, "s1": {"path": str(unit), "sha256": s1_identity(unit)}, "target": target,
                       "options": {}, "kernel_bindings": [{"workspace": ws.name}],
                       "provenance": {"proposer": "plan_server.verify", "hypothesis": "kernel unit test"}}}
    compiled = compile_for_run(server, source)
    device = (devices or compiled.get("identity_target_gpus") or ["gpu0"])[0]
    uuid = _gpu_uuids()[device]
    rng = np.random.default_rng(20261211)
    rows = [rng.integers(0, q, size=n, dtype=np.uint64) for q in primes]
    x = np.concatenate([np.concatenate(rows), np.concatenate([rng.integers(0, q, size=n, dtype=np.uint64)
                                                              for q in primes])])
    qs = np.concatenate([np.full(n, q, dtype=np.uint64) for q in primes] * 2)
    expected = (x + x) % qs  # q < 2^60: no overflow
    from hefra.stage2._native_runtime import run_cuda_bundle
    from .tools import single_gpu_builtins
    started = time.monotonic()
    out, info = run_cuda_bundle(Path(compiled["model"]), [int(v) for v in x], cuda_uuids=(uuid,),
                                bundle_sha256=bytes.fromhex(compiled["model_sha256"]),
                                residue_format=workload.residue_format, allowlist=single_gpu_builtins(),
                                runtime_lib=os.environ.get("HEFRA_RUNTIME_LIB"), poly_degree=n,
                                output_words=int(x.size), allow_research=True)
    got = _words(out)
    mismatched = int(np.count_nonzero(got != expected))
    return {"passed": mismatched == 0, "words": int(x.size), "mismatched_words": mismatched, "rows": len(primes),
            "device": device, "kernel_ms": round(info.invocation_wall_ns / 1e6, 4),
            "seconds": round(time.monotonic() - started, 3), "reference": "y = 2x mod q_r, exact"}


def _verify(server, args):
    from .tools import ToolError, _measure
    ws = _ws(server, args["name"])
    workload = _slot_workload(server, args["workload"])
    target = args["target"]
    devices = args.get("devices")
    tolerance = args.get("tolerance", 1e-7)
    results = {}
    if ws.kind in ("external_kernel", "cuda_kernel"):
        if not workload.imports:
            raise ToolError("arguments", "external kernels are verified on a workload that imports them: "
                            "prepare_workload custom_double", field="workload")
        results["kernel"] = _verify_unit(server, ws, workload, target, devices)
        network = _measure(server, {"decision": _decision(workload, target, kernel_bindings=[{"workspace": ws.name}]),
                                    "workload": workload.id, "repeats": 1, "warmup": 0, "tolerance": tolerance,
                                    **({"devices": devices} if devices else {})})
        results["network"] = {k: network[k] for k in ("passed", "failed_rounds", "max_abs_error", "median_ms", "model_sha256",
                                                      "research", "tolerance")}
    elif ws.kind == "kernel_override":
        results["bitwise"] = _compare(server, workload, target, {"kernel_overrides": [{"workspace": ws.name}]},
                                      devices, tolerance)
        counts = (results["bitwise"]["candidate"]["stage2_report"] or {}).get("kernel_overrides") or {}
        results["bitwise"]["override_launches"] = counts
        results["bitwise"]["passed"] = results["bitwise"]["passed"] and sum(counts.values()) > 0
    elif ws.slot["id"] == "mlir_pass.stage2_flow":
        results["bitwise"] = _compare(server, workload, target, {"stage2_passes": [{"workspace": ws.name}]},
                                      devices, tolerance)
    else:
        raise ToolError("verify", f"verify is not wired for {ws.slot['id']} yet (build and propose work)")
    record = {"workspace": ws.name, "slot": ws.slot["id"], "source_digest": ws.source_digest(),
              "workload": workload.id, "target": target, "results": results,
              "passed": all(r.get("passed") for r in results.values()),
              "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    out = ws.root / "verify"
    out.mkdir(exist_ok=True)
    (out / f"{record['at'].replace(':', '')}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    (out / "latest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def _compare_tool(server, args):
    from .tools import _check_workload
    workload = _slot_workload(server, args["workload"])
    for key in ("base", "candidate"):
        _check_workload(server.prepared(args[key])[0], workload)
    return compare_decisions(server, workload, args["base"], args["candidate"], args.get("devices"),
                             args.get("tolerance", 1e-7))


def _merge_gate_paths(ws) -> list:
    """hefra's own path check for the arthas role, on the files this proposal would add."""
    import importlib.util
    script = HEFRA_ROOT / "scripts" / "check_merge_gate.py"
    spec = importlib.util.spec_from_file_location("hefra_check_merge_gate", script)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    paths = [f"arthas/{ws.name}/{rel}" for rel in ws.files() if rel != "slot.json" and not rel.endswith(".md")]
    try:
        return gate.validate_paths_for_role(paths, role="arthas", target=ws.name)
    except ValueError as exc:  # gate without the arthas role (hefra f588497)
        return [f"merge gate unavailable: {exc}"]


def _propose(server, args):
    ws = _ws(server, args["name"])
    latest = ws.root / "verify" / "latest.json"
    evidence = {}
    if latest.is_file():
        verify = json.loads(latest.read_text(encoding="utf-8"))
        evidence["verify"] = verify
        evidence["verify_matches_sources"] = verify.get("source_digest") == ws.source_digest()
    evidence["merge_gate_violations"] = _merge_gate_paths(ws)
    evidence.update({k: v for k, v in (args.get("evidence") or {}).items()})
    out = propose(ws, evidence)
    out["ready"] = bool(evidence.get("verify", {}).get("passed") and evidence.get("verify_matches_sources")
                        and not evidence["merge_gate_violations"])
    return out


_TARGET_DOC = ('Decision target form (usually {"base": machine TOML, "gpus": ["gpu0"]}); verify compiles and runs '
               'on it.')

CODE_TOOLS = (
    ("list_slots", "List the code slots of this hefra build (hefra.slots if published, else the hand-written v0) "
     "and the existing workspaces.",
     {"type": "object", "properties": {}, "additionalProperties": False}, _list_slots),
    ("describe_slot", "One slot: hook, writable files, gates, limits, ABI notes, template files; for kernel "
     "overrides, every replaceable static export with its ABI.",
     {"type": "object", "properties": {"slot": {"type": "string"}}, "required": ["slot"],
      "additionalProperties": False}, _describe_slot),
    ("open_workspace", "Create (or reopen) the workspace arthas/<name>/ for a slot, filled from the slot template. "
     "reset=true discards existing sources.",
     {"type": "object", "properties": {"name": {"type": "string"}, "slot": {"type": "string"},
                                       "reset": {"type": "boolean"}},
      "required": ["name", "slot"], "additionalProperties": False}, _open_workspace),
    ("read_workspace", "The workspace's files (with contents), source digest and builds.",
     {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"],
      "additionalProperties": False}, _read_workspace),
    ("write_source", "Write one file of the workspace (only arthas/<name>/; suffixes allowed by the slot).",
     {"type": "object", "properties": {"name": {"type": "string"}, "path": {"type": "string"},
                                       "content": {"type": "string"}},
      "required": ["name", "path", "content"], "additionalProperties": False}, _write_source),
    ("build", "Build the workspace: CUDA slots with nvcc for one SM plus hefra's sidecar and CUBIN audit (a "
     "workload supplies the prime catalogue if the kernel needs it); C++ slots with hefra --extra-ext. Build "
     "errors and audit findings come back verbatim (stage build).",
     {"type": "object", "properties": {"name": {"type": "string"}, "sm": {"type": "integer"},
                                       "workload": {"type": "string"}},
      "required": ["name"], "additionalProperties": False}, _build),
    ("verify", "Check the workspace on the GPU. External kernels: exact kernel unit test, then the custom_double "
     "network. Kernel overrides and Stage 2 passes: the same ciphertext through the built-in plan and the "
     "candidate, output words compared bit for bit, then decrypted.",
     {"type": "object", "properties": {"name": {"type": "string"}, "workload": {"type": "string"},
                                       "target": {"description": _TARGET_DOC},
                                       "devices": {"type": ["array", "null"], "items": {"type": "string"}},
                                       "tolerance": {"type": "number"}},
      "required": ["name", "workload", "target"], "additionalProperties": False}, _verify),
    ("compare", "Run the same encrypted input through two decisions of one workload (one invocation each) and "
     "compare the output words bit for bit, then decrypt both. RNS arithmetic is exact, so a semantics-preserving "
     "change (kernel override, pass, queueing) must give identical words.",
     {"type": "object", "properties": {"base": {"description": "decision (path or inline)"},
                                       "candidate": {"description": "decision (path or inline)"},
                                       "workload": {"type": "string"},
                                       "devices": {"type": ["array", "null"], "items": {"type": "string"}},
                                       "tolerance": {"type": "number"}},
      "required": ["base", "candidate", "workload"], "additionalProperties": False}, _compare_tool),
    ("propose", "Package the workspace for review: files, diff against the template, builds, latest verify "
     "and hefra's merge-gate path check for the arthas role. Nothing is merged.",
     {"type": "object", "properties": {"name": {"type": "string"}, "evidence": {"type": "object"}},
      "required": ["name"], "additionalProperties": False}, _propose),
)
