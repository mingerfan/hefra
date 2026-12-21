"""Fixed B4.7.3 workload. Keep MLIR profiles and multi-GiB build steps out of the MCP process."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

from .decision import (DEFAULT_OPTIONS, HEFRA_ROOT, SEARCH_SCHEMA, SCHEDULE_SCHEMA,
                       canonical_json, file_sha256, s1_identity, text_sha256)
from .tools import ToolError, classify, hefra_revision

NAME = "resnet20_native"
TARGET = HEFRA_ROOT / "targets/1x_a800_pcie.toml"
MACHINE = HEFRA_ROOT / "arthas/plan_server/machines/scnet_gpu9_8x_a800_pcie.toml"
OPTIONS = dict(DEFAULT_OPTIONS, backend="cuda", residue_format="canonical_u32_le", encode_route="coeff",
               async_queues=True, pack_slabs=True, parameter_residency="resident", parameter_budget_bytes=12 << 30)
PARAMETERS = dict(ring_degree=65536, slots=32768, catalog="rational", q=43, p=11, input_q=25, output_q=2,
                  residue_format=OPTIONS["residue_format"], weight_seed=20, boots=18, logits=10,
                  numerical_status="Unknown", allow_research=True, cpu_golden=False)
FULL = "benchmarks.resnet20_native.run_full"
WORKER = "arthas.plan_server.native_worker"


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def revision():
    """Also distinguish local edits and source archives deployed without .git."""
    import hefra
    commit = hefra_revision()["commit"]
    if not commit or not re.fullmatch("[a-f0-9]{40}", commit):
        raise ToolError("environment", "no HEFRA checkout revision; set HEFRA_COMMIT for a source archive")
    files = [TARGET, HEFRA_ROOT / "tests/test_m2_multigpu_golden.py", HEFRA_ROOT / "benchmarks/_ckks_client.py",
             HEFRA_ROOT / "benchmarks/_single_track_driver.py"]
    for directory in ("arthas/plan_server", "benchmarks/resnet20_native", "python-core", "src", "include", "runtime"):
        files.extend(p for p in (HEFRA_ROOT / directory).rglob("*")
                     if p.suffix in (".py", ".h", ".cpp", ".cu", ".cuh", ".td") and p.is_file())
    sources = {str(p.relative_to(HEFRA_ROOT)): file_sha256(p) for p in files}
    return dict(commit=commit, version=hefra.__version__, source_sha256=text_sha256(canonical_json(sources)))


def run_step(work, step, module, *args, stage="artifact", evaluator=False, visible_uuid=None):
    """Each step has its own process, log and temporary files. No child writes to MCP stdout."""
    tmp = work / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TMPDIR=str(tmp), OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    env = {k: v for k, v in env.items() if not k.endswith("_API_KEY")}
    if visible_uuid is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible_uuid
    if evaluator:
        keep = {"PATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER",
                "SLURM_JOB_ID", "TMPDIR", "CUDA_HOME", "CUDA_CACHE_PATH", "LANG", "LC_ALL"}
        env = {k: v for k, v in env.items() if k in keep}
        command = [sys.executable, "-ISu", str(module)]
    else:
        command = [sys.executable, "-Bu", "-m", module]
    start = perf_counter()
    log = work / (step + ".log")
    with log.open("wb") as stream:
        proc = subprocess.run([*command, *map(str, args)], cwd=module.parent if evaluator else HEFRA_ROOT,
                              stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, env=env)
    if proc.returncode:
        with log.open("rb") as stream:
            stream.seek(max(log.stat().st_size - 2000, 0))
            tail = stream.read().decode(errors="replace").strip()
        if classify(RuntimeError(tail)) == "environment":
            stage = "environment"
        if evaluator and "logical ciphertext mismatch" in tail:
            stage = "verify"
        raise ToolError(stage, f"{step} failed (exit {proc.returncode}, {log})\n{tail}", field=step)
    return perf_counter() - start


def preflight(workspace, *, search=False, first_visible=False):
    root = workspace / NAME
    # Only a server-discovered UUID may narrow the allocation. Never change the
    # parent environment: the next P2/P3 call needs all of the original ranks.
    pin = {}
    if first_visible:
        allocation = preflight(workspace, search=True)["devices"]
        pin["visible_uuid"] = allocation[0]["uuid"]
    seconds = run_step(root, "preflight", WORKER, "preflight", root, *("search",) if search else (),
                       stage="environment", **pin)
    info = read(root / "environment.json")
    if pin and info["uuid"] != pin["visible_uuid"]:
        raise ToolError("environment", "P1 worker did not select the first allocated GPU")
    if pin:
        info["allocation_uuids"] = [device["uuid"] for device in allocation]
    return dict(info, **pin, hefra=revision(), seconds=seconds, workspace=str(workspace),
                cpu_golden=PARAMETERS["cpu_golden"])


def _root_digest(s1):
    # Same projection as verify_rns_artifact. Gate 1B itself runs in stage1, audit, prepare and compile.
    from hefra.cache import stage1_root_digest
    controls = {k: (s1 / k).read_bytes() for k in ("manifest.json", "stat-index.json", "program.rns.mlirbc")}
    manifest = json.loads(controls["manifest.json"])
    refs = [dict(sha256=r["sha256"], shape=r["shape"], dtype=r["dtype"], size=r["byte_len"])
            for r in manifest["raw_blobs"]]
    return stage1_root_digest(control_artifacts=controls, blob_refs=refs)


@dataclass(frozen=True)
class NativeWorkload:
    id: str
    seed: int
    s1: str
    s1_sha256: str
    stage1_root_digest: str
    evk_content_ids: str
    evk_sha256: str
    samples: list
    hefra: dict
    audit: dict
    seconds: dict
    benchmark: str = NAME

    @property
    def work(self):
        return Path(self.s1).parent

    @property
    def root(self):
        return self.work / f"seed{self.seed}"

    def summary(self):
        return dict(asdict(self), **PARAMETERS, variant={}, target="hefra:targets/1x_a800_pcie.toml",
                    options=OPTIONS)

    def identity(self):
        return dict(benchmark=self.benchmark, hefra=self.hefra, seed=self.seed, s1=self.s1_sha256,
                    root_digest=self.stage1_root_digest, evk=self.evk_sha256, parameters=PARAMETERS,
                    inputs=[s["input_sha256"] for s in self.samples])

    def check(self):
        s1 = Path(self.s1)
        if s1_identity(s1) != self.s1_sha256 or _root_digest(s1) != self.stage1_root_digest:
            raise ToolError("artifact", "Stage 1 identity or root digest changed", field="s1")
        if (read(self.work / "stage1.json")["stage1_sha256"] != self.stage1_root_digest
                or read(self.work / "audit.json") != self.audit):
            raise ToolError("artifact", "Stage 1 report or audit changed", field="audit")
        info = read(self.root / "prepare.json")
        if (info["seed"] != self.seed or info["stage1_sha256"] != self.stage1_root_digest
                or info["samples"] != self.samples or file_sha256(Path(self.evk_content_ids)) != self.evk_sha256
                or read(Path(self.evk_content_ids)) != info["ids"]):
            raise ToolError("artifact", "prepared inputs or evaluation key IDs changed", field="evk_content_ids")
        for i, sample in enumerate(self.samples):
            if file_sha256(self.root / f"x{i}.bin") != sample["input_sha256"]:
                raise ToolError("artifact", f"image {i} input digest mismatch", field="samples")

    @classmethod
    def load(cls, workspace, ident, data):
        w = cls(**data)
        if (w.id != ident or ident != text_sha256(canonical_json(w.identity()))[:20]
                or w.work != workspace / NAME / text_sha256(canonical_json(w.hefra))[:20]
                or Path(w.evk_content_ids) != w.root / "evk_content_ids.json"):
            raise ToolError("artifact", "inconsistent native workload record", field="workload")
        if w.hefra != revision():
            raise ToolError("environment", "HEFRA source revision changed; prepare a new workload", field="workload")
        w.check()
        return w


def prepare_native(workspace, seed, workers):
    rev = revision()
    work = workspace / NAME / text_sha256(canonical_json(rev))[:20]
    root = work / f"seed{seed}"
    s1 = work / "model.s1"
    seconds = {}
    for step in ("stage1", "audit"):
        if not (work / f"{step}.json").is_file():
            seconds[step] = run_step(work, step, FULL, step, work)
    stage1, audit = read(work / "stage1.json"), read(work / "audit.json")
    manifest = read(s1 / "manifest.json")
    if (stage1["stage1_sha256"] != _root_digest(s1) or len(manifest["bootstrap"]["plans"]) != 18
            or audit["numerical_status"] != "Unknown" or audit["conditional_status"] != "Unknown"
            or (audit["input_q"], audit["output_q"]) != (25, 2) or manifest["imports"] or manifest["host_pipeline"]):
        raise ToolError("artifact", "expected audited native Q25 -> Q2 with 18 Boots and Unknown status", field="audit")
    if (root / "workload-id").is_file():
        from .workload import load
        cached = load(workspace, (root / "workload-id").read_text().strip())
        if cached.benchmark != NAME or cached.seed != seed:
            raise ToolError("artifact", "native workload index mismatch", field="workload")
        return cached
    if not (root / "prepare.json").is_file():
        seconds["prepare"] = run_step(work, f"prepare-{seed}", FULL, "prepare", work, "--seed", seed,
                                      "--samples", 3, "--workers", workers)
    info = read(root / "prepare.json")
    if ([(s["image_seed"], s["nonce"]) for s in info["samples"]] != [(0, 43), (1, 44), (2, 45)]
            or info["seed"] != seed or info["stage1_sha256"] != stage1["stage1_sha256"] or not info["ids"]):
        raise ToolError("artifact", "wrong seed, images or Stage 1 in prepare.json", field="prepare")
    seconds.update(keys=info["provision_s"], encrypt=sum(s["encrypt_s"] for s in info["samples"]))
    ids = root / "evk_content_ids.json"
    save(ids, info["ids"])
    w = NativeWorkload("", seed, str(s1), s1_identity(s1), stage1["stage1_sha256"], str(ids), file_sha256(ids),
                       info["samples"], rev, audit, seconds)
    w.check()
    w = replace(w, id=text_sha256(canonical_json(w.identity()))[:20])
    save(workspace / "workloads" / w.id / "workload.json", asdict(w))
    (root / "workload-id").write_text(w.id + "\n")
    return w


def bind(decision, workload):
    """Only the versioned search schemas may change the native deployment."""
    search = decision.raw["schema"] in (SEARCH_SCHEMA, SCHEDULE_SCHEMA)
    def refuse(field):
        raise ToolError("decision", f"invalid resnet20_native {field} for {decision.raw['schema']}", field=field)

    if not isinstance(workload, NativeWorkload) or decision.raw.get("workload") != workload.id:
        refuse("workload")
    if decision.s1 != Path(workload.s1) or decision.raw["s1"].get("sha256") != workload.s1_sha256:
        refuse("s1")
    if decision.evk_content_ids != Path(workload.evk_content_ids):
        refuse("evk_content_ids")
    if search and isinstance(decision.target, dict):
        target = decision.target
        if (target["base"] != MACHINE or len(target["gpus"]) > 2 or "domain" in target or
                target.get("transport") not in (None, "p2p", "host_staged")):
            refuse("target")
    elif decision.target != TARGET:
        refuse("target")
    if decision.raw.get("hefra_commit", workload.hefra["commit"]) != workload.hefra["commit"]:
        refuse("hefra_commit")
    for key in ("profile", "placement", "collective_domain", "kernel_bindings", "kernel_overrides", "stage2_passes"):
        if getattr(decision, key):
            refuse(key)
    options = dict(OPTIONS)
    for key, value in (decision.raw.get("options") or {}).items():
        if (not search or key in ("residue_format", "backend", "device")) and value != OPTIONS.get(key):
            refuse(f"options.{key}")
        options[key] = value
    if options["parameter_budget_bytes"] is None or options["parameter_budget_bytes"] > 80 << 30:
        refuse("options.parameter_budget_bytes")
    return replace(decision, native_workload=workload.id, options=options)


def compile_native(server, decision, out, report):
    # Re-read the decision inside the extension profile, then reuse the ordinary Stage 2 entry.
    seconds = run_step(out, "compile", WORKER, "compile", out, server.workspace, decision.root, stage="stage2")
    if report is not None:
        report.update(read(out / "native-plan.json"), process_seconds=seconds)
    return out / "model.hefra"


def parameter_digest(store, seed_root):
    """Rehash every mounted blob, including EVKs outside the published plaintext store."""
    manifest = store / "manifest.json"
    try:
        params = read(manifest)
        if params["word_bytes"] != 4 or not params["parameters"]:
            raise ValueError("expected a nonempty u32 store")
        for entry in params["parameters"]:
            scope, key = entry["scope"], entry["key"]
            if not re.fullmatch("[0-9a-f]{64}", key) or not re.fullmatch("[a-z0-9_]+", scope):
                raise ValueError("invalid parameter reference")
            path = (seed_root if scope == "evk" else store) / scope / (key + ".bin")
            if path.stat().st_size != int(entry["byte_length"]) or file_sha256(path) != key:
                raise ValueError(f"wrong size or digest for {scope}/{key}")
        return file_sha256(manifest)
    except (OSError, KeyError, ValueError) as exc:
        raise ToolError("artifact", f"invalid native parameter store: {exc}", field="params") from exc


def _verify_sessions(w, checked, plan, env, count, *, screen=False):
    sessions = checked["sessions"]
    uuids = env.get("ordered_uuids", [env["uuid"]])
    if (checked["sm"] != 80 or checked["uuid"] != uuids[0] or checked.get("uuids", [checked["uuid"]]) != uuids
            or not checked["allow_research"] or checked["bundle_sha256"] != plan["bundle_sha256"]
            or len(sessions) != count):
        raise ToolError("verify", "GPU, bundle, research policy or session count mismatch", field="gpu.json")
    ranks = len(uuids)
    physical = plan.get("cuda_plan", {})
    initial = sum(physical.get("initialization_parameter_bytes", [plan["slot_bytes"]]))
    steady = sum(physical.get("steady_parameter_bytes", [0]))
    transport = physical.get("transport")
    for i, session in enumerate(sessions):
        sample = w.samples[i]
        session["image_seed"] = i
        traffic = session["steady_bytes"]
        times = session["steady_end_to_end_samples_ms"]
        n = len(times)
        if screen:
            ns = session.get("steady_end_to_end_samples_ns", [])
            if (len(ns) != n or n not in (2, 3) or [v/1e6 for v in ns] != times or
                    (10*abs(ns[0]-ns[1]) <= min(ns[:2])) != (n == 2)):
                raise ToolError("verify", "incorrect adaptive sample count or timing", field="sessions")
        # The 25 input limbs are padded to an equal shard size. Output is gathered once.
        input_bytes = ranks * ((25+ranks-1)//ranks) * 2 * 65536 * 4
        if (session["input_sha256"] != sample["input_sha256"] or session["nonce"] != sample["nonce"]
                or not session["repeats_bit_exact"] or (not screen and n != 3)
                or session["invocations_completed"] != n+1 or len(session["steady_samples_ms"]) != n
                or session["steady_parameter_bytes"] != steady or session["initialization_parameter_bytes"] != initial
                or physical.get("parameter_residency", "resident") == "resident" and steady
                or traffic["h2d_bytes"] != input_bytes + steady + traffic["collective_h2d_bytes"]
                or traffic["d2h_bytes"] != 1048576 + traffic["collective_d2h_bytes"]
                or min(traffic.values()) < 0
                or transport != "p2p" and traffic["collective_p2p_bytes"]
                or transport != "host_staged" and (traffic["collective_h2d_bytes"] or traffic["collective_d2h_bytes"])
                or physical and (session["rank_count"] != ranks or
                    session["transport"] != {None: 0, "host_staged": 1, "p2p": 2}[transport] or
                    session["reserved_vram_bytes_per_rank"] != [physical["reserved_vram_per_rank"]]*ranks or
                    session["reserved_vram_bytes"] != ranks*physical["reserved_vram_per_rank"])
                or not 0 <= session["max_complex"] < 1e-3 or not 0 <= session["tail"] < 1e-3
                or len(session["logits_real"]) != 10 or len(session["logits_imag"]) != 10):
            raise ToolError("verify", f"invalid native session for image {i}", field="sessions")


def _compare_reference(w, directory, result, reference):
    for i, s in enumerate(result["sessions"]):
        old = reference["samples"][i]
        base = Path(reference["directory"]) / f"out{i}.bin"
        current = directory / f"out{i}.bin"
        if (s["input_sha256"] != old["input_sha256"] or old["input_sha256"] != w.samples[i]["input_sha256"]
                or file_sha256(base) != old["output_sha256"] or file_sha256(current) != s["output_sha256"]):
            raise ToolError("verify", f"reference identity changed for image {i}", field="reference_digest")
        a, b = base.read_bytes(), current.read_bytes()
        if len(a) != len(b) or len(a) != 262144*4:
            raise ToolError("verify", f"wrong ciphertext length for image {i}", field="output")
        if a != b:
            first = next(j for j, (x, y) in enumerate(zip(a, b)) if x != y) // 4
            result["mismatch"] = dict(image=i, first_word=first, expected=old["output_sha256"],
                                      actual=s["output_sha256"], input=s["input_sha256"])
            raise ToolError("verify", f"image {i} first u32 mismatch at word {first}", field="output")
        s["reference_matched_words"] = len(a)//4


def _reference(w, digest, count, compiled):
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ToolError("decision", "expected a verified native digest", field="reference_digest")
    path = w.root / "references" / (digest + ".json")
    if not path.is_file():
        raise ToolError("decision", "no verified reference for this workload", field="reference_digest")
    ref = read(path)
    if ref["workload"] != w.id or ref["digest"] != digest or len(ref["samples"]) < count:
        raise ToolError("decision", "reference coverage or workload mismatch", field="reference_digest")
    opts = dict(compiled["identity"]["options"])
    if opts.pop("schedule_policy", None):
        if (ref["options"] != opts or ref["target"] != compiled["identity"]["files"]["target"] or
                ref["params_sha256"] != compiled["params_sha256"]):
            raise ToolError("decision", "scheduling requires the same unscheduled configuration and parameters",
                            field="reference_digest")
    elif len(ref["uuids"]) != 1:
        raise ToolError("decision", "use a single-rank reference", field="reference_digest")
    return ref


def _evaluate(w, directory, env, count, result, compiled=None, *, screen=False, reference=None, trace=False):
    """The isolated evaluator sees just the wire pack. Only a client process opens prepare.json."""
    seconds = result["seconds"] = {}
    if compiled is None:
        seconds["compile"] = run_step(directory, "cuda", FULL, "cuda", w.work, "--seed", w.seed, "--sm", 80,
                                      "--parameter-budget-bytes", OPTIONS["parameter_budget_bytes"], stage="stage2")
        plan = read(w.root / "sm80.json")
        store, bundle = w.root / "cuda-params", w.root / "sm80.hefra"
        direct_options = dict(plan["options"])
        if direct_options.pop("allow_research") is not True:
            raise ToolError("stage2", "direct compilation did not authorize research")
        result.update(params_sha256=parameter_digest(store, w.root), compile_seconds=plan["compile_s"],
                      target=plan["target"], options=dict(DEFAULT_OPTIONS, backend="cuda", **direct_options))
    else:
        plan = compiled["stage2_report"]["vm"]
        store, bundle = Path(compiled["params"]), Path(compiled["model"])
        result.update(params_sha256=compiled["params_sha256"], compile_seconds=compiled["compile_seconds"],
                      target=compiled["stage2_report"]["target"], options=compiled["identity"]["options"])
    result.update(plan=plan, model_sha256=plan["bundle_sha256"])
    if file_sha256(bundle) != plan["bundle_sha256"] or plan["slot_bytes"] > result["options"]["parameter_budget_bytes"]:
        raise ToolError("artifact", "wrong native bundle identity or slot budget", field="model")
    save(directory / "request.json", dict(model=str(bundle), params=str(store), plan=plan, count=count))
    seconds["export"] = run_step(directory, "export", WORKER, "export", directory, w.root)
    gpu_result = directory / "result"
    flags = ["--adaptive"] if screen else []
    if "ordered_uuids" in env:
        flags.extend(["--uuids", *env["ordered_uuids"]])
    if trace:
        flags.extend(["--trace", directory / "invoke.pftrace"])
    seconds["evaluator"] = run_step(directory, "verify_gpu", directory / "pack/verify_gpu.py",
                                    "--sm", 80, "--repeat", 3, "--runtime-lib", env["runtime_lib"],
                                    "--allow-research", "--result", gpu_result, *flags, evaluator=True, stage="runtime",
                                    **({"visible_uuid": env["visible_uuid"]} if "visible_uuid" in env else {}))
    # Preserve timings and input/output identities even if decryption or comparison fails.
    result.update(read(gpu_result / "gpu.json"))
    if reference:
        _compare_reference(w, gpu_result, result, reference)
    seconds["check"] = run_step(directory, "check", WORKER, "check", directory, w.root, stage="verify")
    checked = read(gpu_result / "checked.json")
    result.update(checked)
    _verify_sessions(w, checked, plan, env, count, screen=screen)
    if reference:
        for session in result["sessions"]:
            session["reference_matched_words"] = 262144
    if trace:
        from .native_trace import analyze
        result["trace"] = analyze(directory / "invoke.pftrace", bundle, plan)
    seconds["decrypt"] = sum(s["decrypt_s"] for s in result["sessions"])
    result["passed"] = True


def measure_native(server, workload, args):
    from statistics import median
    import tempfile
    from .tools import _compile, _int_arg

    prepared = server.prepared(args["decision"])
    if args["workload"] != workload.id or prepared[0].native_workload != workload.id:
        raise ToolError("decision", "measure must use the decision's prepared workload", field="workload")
    for key, value in (("repeats", 3), ("warmup", 1)):
        _int_arg(args, key, value, value, value)
    for key in ("primary_only", "compare_direct", "screen", "trace", "first_visible"):
        if type(args.get(key, False)) is not bool:
            raise ToolError("arguments", f"{key} must be boolean", field=key)
    if args.get("tolerance", 1e-3) != 1e-3:
        raise ToolError("arguments", "native P1 uses strict 1e-3 for both logits and tail", field="tolerance")
    primary = args.get("primary_only", False)
    if primary and workload.seed != 17:
        raise ToolError("arguments", "the primary sample is seed 17, image 0", field="primary_only")
    decision = prepared[0]
    search = decision.raw["schema"] in (SEARCH_SCHEMA, SCHEDULE_SCHEMA)
    screen, trace = args.get("screen", False), args.get("trace", False)
    if ((screen or trace) and not (search and primary) or screen and trace or
            search and (args.get("compare_direct") or args.get("first_visible"))
            or not search and "reference_digest" in args):
        raise ToolError("arguments", "invalid P1 / screening / trace measurement combination")
    target = decision.target
    if search and isinstance(target, dict):
        env = preflight(server.workspace, search=True)
        devices = {d["physical_device"]: d for d in env["devices"]}
        ordered = target["gpus"]
        if any(g not in devices for g in ordered):
            raise ToolError("target", "GPU outside the visible allocation", field="target.gpus")
        if target.get("transport") == "p2p" and not all(env["peers"].get(a+"->"+b)
                for a in ordered for b in ordered if a != b):
            raise ToolError("target", "missing directed CUDA peer access", field="target.transport")
        env["ordered_uuids"] = [devices[g]["uuid"] for g in ordered]
    else:
        env = preflight(server.workspace, first_visible=True) if args.get("first_visible") else preflight(server.workspace)
        ordered = [env["physical_device"]]
    if args.get("devices") not in (None, ordered):
        raise ToolError("target", "requested devices differ from the bound A800 ranks", field="devices")
    if args.get("runtime_lib", env["runtime_lib"]) != env["runtime_lib"]:
        raise ToolError("environment", "use the preflight HEFRA_RUNTIME_LIB", field="runtime_lib")
    compiled = _compile(server, {"decision": args["decision"]}, prepared=prepared)
    count = 1 if primary else 3
    reference = None
    if "reference_digest" in args or len(ordered) > 1 or decision.options.get("schedule_policy"):
        reference = _reference(workload, args.get("reference_digest"), count, compiled)
        if not set(reference["uuids"]) <= {d["uuid"] for d in env["devices"]}:
            raise ToolError("target", "reference GPUs are no longer visible", field="reference_digest")
        if decision.options.get("schedule_policy") and reference["uuids"] != env.get("ordered_uuids", [env["uuid"]]):
            raise ToolError("target", "ordered GPU UUIDs changed from the default schedule")
    folder = Path(tempfile.mkdtemp(dir=workload.root, prefix="measurement-"))
    result = dict(workload=workload.id, digest=compiled["decision_digest"], compile_cached=compiled["cached"],
                  environment=env, research=True, numerical_status="Unknown", tolerance=1e-3,
                  directory=str(folder), passed=False)
    try:
        result.update(screen=screen, diagnostic=trace, reference_digest=args.get("reference_digest"))
        _evaluate(workload, folder / "arthas", env, count, result, compiled,
                  screen=screen, reference=reference, trace=trace)
        if args.get("compare_direct", False):
            direct = result["direct"] = {"passed": False}
            _evaluate(workload, folder / "direct", env, count, direct)
            for i in range(count):
                name = f"result/out{i}.bin"
                a, b = [(folder / path / name).read_bytes() for path in ("arthas", "direct")]
                if len(a) != 4 * 262144 or len(b) != len(a):
                    raise ToolError("verify", f"wrong ciphertext length for image {i}", field="output")
                if a != b:
                    word = next(j for j, (x, y) in enumerate(zip(a, b)) if x != y) // 4
                    raise ToolError("verify", f"direct vs MCP image {i} first u32 mismatch at word {word}",
                                    field="output")
                direct["sessions"][i]["arthas_matched_words"] = len(a) // 4
    except ToolError as exc:
        result.update(passed=False, errors=[exc.as_dict()])
    if result["passed"]:
        sessions = result["sessions"]
        samples = [t for s in sessions for t in s["steady_end_to_end_samples_ms"]]
        result.update(samples_ms=samples, median_ms=median(samples), max_abs_error=max(s["max_complex"] for s in sessions),
                      reserved_vram_bytes=max(s["reserved_vram_bytes"] for s in sessions),
                      traffic_bytes=sessions[0]["steady_bytes"], spread=(max(samples)-min(samples))/median(samples))
        if search and not trace and not decision.options.get("schedule_policy"):
            ref_file = workload.root / "references" / (result["digest"] + ".json")
            previous = read(ref_file) if ref_file.exists() else None
            uuids = env.get("ordered_uuids", [env["uuid"]])
            # A new allocation can reuse the same ordinal names and compile digest.
            if not previous or previous["uuids"] != uuids or len(previous["samples"]) <= count:
                save(ref_file, dict(workload=workload.id, digest=result["digest"], options=decision.options,
                     uuids=uuids, target=compiled["identity"]["files"]["target"],
                     directory=str(folder / "arthas/result"), params_sha256=compiled["params_sha256"],
                     samples=[{k: s[k] for k in ("input_sha256", "output_sha256")} for s in sessions]))
    save(folder / "measurement.json", result)
    return result
