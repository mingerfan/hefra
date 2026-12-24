"""The planning tools Arthas calls: describe_artifact, describe_target, validate, compile, estimate.

Every call returns an envelope ``{"ok", "tool", "result" | "errors"}``. Errors
carry the stage that refused (arguments, decision, target, artifact,
environment, stage2, internal) and hefra's own message, so an agent can tell
"this decision is illegal" (stage2) from "this machine cannot compile"
(environment).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import traceback
from typing import Callable

from . import __version__
from .artifact import census_ir, check_param_store, describe_controls
from .decision import (DecisionError, GPU_ONLY_ROUTES, HEFRA_ROOT, ROUTE_ALIASES, SCHEDULE_SCHEMA, canonical_json, file_sha256,
                       load_decision, resolve_path, target_spec_problems, text_sha256)
from .codetools import CODE_TOOLS
from .targets import TargetError, materialize


class ToolError(Exception):
    def __init__(self, stage: str, message: str, kind: str | None = None, field: str | None = None):
        super().__init__(message)
        self.stage, self.kind, self.field = stage, kind, field

    def as_dict(self):
        out = {"stage": self.stage, "type": self.kind or "ToolError", "message": str(self)}
        if self.field:
            out["field"] = self.field
        return out


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict
    handler: Callable[["PlanServer", dict], dict]

    def describe(self):
        return {"name": self.name, "description": self.description, "inputSchema": self.input_schema}


# --------------------------------------------------------------------------- environment

_ENV_TYPES = ("DependencyError", "ImportError", "ModuleNotFoundError", "FileNotFoundError", "OSError")
_ENV_MESSAGES = ("requires a baseline Linux", "requires nvcc", "HEFRA_NVCC", "HEFRA_CUDA_KERNEL_DIR",
                 "static runtime/cuda SDK", "ready.lock", "scripts/init", "HEFRA_RUNTIME_LIB",
                 "cannot open shared object", "CUDA driver")


def classify(exc: BaseException) -> str:
    text = str(exc)
    if any(m in text for m in _ENV_MESSAGES):
        return "environment"
    if {c.__name__ for c in type(exc).__mro__} & set(_ENV_TYPES):
        return "environment"
    return "stage2"


def hefra_revision() -> dict:
    if not (HEFRA_ROOT / ".git").exists() and os.environ.get("HEFRA_COMMIT"):
        return {"commit": os.environ["HEFRA_COMMIT"], "dirty_files": None}
    def git(*args):  # cwd= rather than `git -C`: CentOS 7 ships git 1.8.3
        return subprocess.run(["git", *args], cwd=HEFRA_ROOT, capture_output=True, text=True, check=True).stdout
    try:
        head = git("rev-parse", "HEAD").strip()
        dirty = [line[3:] for line in git("status", "--porcelain").splitlines()
                 if not line[3:].startswith("arthas/")]
        return {"commit": head, "dirty_files": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty_files": None}


def _finite(value: float):
    return None if math.isinf(value) or math.isnan(value) else round(value, 3)


# --------------------------------------------------------------------------- server

class PlanServer:
    def __init__(self, workspace: Path | str | None = None):
        default = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "hefra-arthas-plan"
        self.workspace = Path(workspace or os.environ.get("ARTHAS_PLAN_WORKSPACE") or default).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.tools = {t.name: t for t in TOOLS}

    def list_tools(self) -> list[dict]:
        return [t.describe() for t in self.tools.values()]

    def call(self, name: str, arguments: dict | None) -> dict:
        tool = self.tools.get(name)
        if tool is None:
            return _envelope(name, errors=[ToolError("arguments", f"unknown tool {name!r}; tools: {list(self.tools)}")])
        args = arguments or {}
        if not isinstance(args, dict):
            return _envelope(name, errors=[ToolError("arguments", "arguments must be an object")])
        unknown = set(args) - set(tool.input_schema.get("properties", {}))
        missing = [k for k in tool.input_schema.get("required", []) if k not in args]
        if unknown or missing:
            msg = "; ".join(filter(None, [f"unknown {sorted(unknown)}" if unknown else "",
                                          f"missing {missing}" if missing else ""]))
            return _envelope(name, errors=[ToolError("arguments", msg)])
        try:
            started = time.monotonic()
            result = tool.handler(self, args)
            envelope = _envelope(name, result=result)
            if (args.get("benchmark") == "resnet20_native" or "stage1_root_digest" in result.get("identity", {})
                    or "environment" in result and "compile_cached" in result):
                envelope["server_seconds"] = time.monotonic() - started
            return envelope
        except DecisionError as exc:
            return _envelope(name, errors=[ToolError("decision", i["message"], "DecisionError", i["field"])
                                           for i in exc.issues])
        except ToolError as exc:
            return _envelope(name, errors=[exc])
        except Exception as exc:  # a bug in this server, not a verdict on the decision
            return _envelope(name, errors=[ToolError("internal", f"{exc}\n{traceback.format_exc(limit=8)}",
                                                     type(exc).__name__)])

    # ----------------------------------------------------------------------- shared steps

    def decision(self, source):
        return load_decision(source, self.workspace)

    def query(self, decision, target_path):
        """hefra's HwQuery for the decision, or None for the default CPU plan."""
        if target_path is None:
            return None
        from hefra.hw import load_query
        try:
            return load_query(target_path, profile_path=decision.profile, placement_path=decision.placement)
        except (ValueError, KeyError, TypeError) as exc:
            raise ToolError("target", str(exc), type(exc).__name__) from exc

    def prepared(self, source):
        """Decision, materialized target and the compile identity."""
        decision = self.decision(source)
        native = None
        if "workload" in decision.raw:
            from .resnet20_native import bind
            native = _load_workload(self, decision.raw["workload"])
            decision = bind(decision, native)
        elif decision.s1.is_relative_to(self.workspace / "resnet20_native"):
            raise ToolError("decision", "resnet20_native requires its prepared workload id", field="workload")
        try:
            target_path, target_text = materialize(decision.target, self.workspace)
        except TargetError as exc:
            raise ToolError("target", str(exc), "TargetError") from exc
        files = {"target": None if target_text is None else text_sha256(target_text)}
        for role in ("placement", "profile", "evk_content_ids"):
            path = getattr(decision, role)
            files[role] = None if path is None else file_sha256(path)
        identity = {"s1": decision.s1_sha256, "files": files, "collective_domain": decision.collective_domain,
                    "options": decision.options}
        if native:
            identity.update(workload=native.id, stage1_root_digest=native.stage1_root_digest,
                            allow_research=True, hefra=native.hefra)
            if decision.raw["schema"] == SCHEDULE_SCHEMA:
                identity["schedule_schema"] = SCHEDULE_SCHEMA
        slots = self.slot_identity(decision)
        if slots:
            identity["slots"] = slots
        digest = text_sha256(canonical_json(identity))
        return decision, target_path, digest, identity

    def slot_identity(self, decision) -> dict:
        """Source digests of every referenced workspace: a code change is a new decision."""
        from .workspace import SlotError, load
        out = {}
        for role in ("kernel_bindings", "kernel_overrides", "stage2_passes"):
            refs = []
            for ref in getattr(decision, role):
                item = dict(ref)
                if "workspace" in ref:
                    try:
                        ws = load(self.workspace, ref["workspace"])
                    except SlotError as exc:
                        raise ToolError("decision", str(exc), "SlotError", role) from exc
                    item["source_digest"] = ws.source_digest()
                    item["slot"] = ws.slot["id"]
                refs.append(item)
            if refs:
                out[role] = refs
        return out

    def compile_into(self, decision, target_path, out: Path, report: dict | None = None, *, native_child=False) -> Path:
        from .codetools import cpp_pass_workspaces, run_child_compile, slot_arguments
        if decision.native_workload and not native_child:
            from .resnet20_native import compile_native
            return compile_native(self, decision, out, report)
        if cpp_pass_workspaces(decision) and os.environ.get("ARTHAS_PLAN_CHILD") != "1":
            # C++ slot passes live in another native profile: compile in a child built with --extra-ext.
            return run_child_compile(self, decision, target_path, out, report)
        query = self.query(decision, target_path)
        opts = dict(decision.options)
        route = opts.pop("encode_route")
        if route in GPU_ONLY_ROUTES and (query is None or not any(d.backend == "cuda" for d in query.devices())):
            raise ToolError("stage2", f"{route} requires a GPU backend", "ValueError", "options.encode_route")
        ids = None
        if decision.evk_content_ids is not None:
            ids = json.loads(decision.evk_content_ids.read_text(encoding="utf-8"))
            if not isinstance(ids, dict):
                raise ToolError("decision", "expected a JSON object", "DecisionError", "evk_content_ids")
        try:
            from hefra.stage2 import compile_stage2
        except Exception as exc:
            raise ToolError("environment", f"hefra Stage 2 is unavailable here: {exc}", type(exc).__name__) from exc
        extra = slot_arguments(self, decision, query)
        if decision.native_workload:
            extra["cache_dir"] = decision.s1.parent / "cubins"
            if decision.raw["schema"] == SCHEDULE_SCHEMA:
                extra["ir_dump_dir"] = out / "schedule"
        if report is None:
            report = {}
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out, prefix=".stage2-") as tmp:
            try:
                bundle = compile_stage2(decision.s1, Path(tmp) / "model.hefra", hw_query=query,
                                        encode_route=ROUTE_ALIASES.get(route, route),
                                        param_store_dir=out / "params", evk_content_ids=ids,
                                        collective_domain=decision.collective_domain, report=report,
                                        **extra, **opts)
            except ToolError:
                raise
            except Exception as exc:
                raise ToolError(classify(exc), str(exc), type(exc).__name__) from exc
            final = out / "model.hefra"
            Path(bundle).replace(final)
        return final


def _s1_imports(s1: Path) -> list:
    manifest = json.loads((Path(s1) / "manifest.json").read_text(encoding="utf-8"))
    return manifest.get("imports") or []


def _envelope(tool, result=None, errors=None):
    if errors:
        return {"ok": False, "tool": tool, "errors": [e.as_dict() for e in errors]}
    return {"ok": True, "tool": tool, "result": result}


def _summarize_bundle(path: Path) -> dict:
    """Small per-plan summary; the full ``hefra inspect`` report is written next to the bundle."""
    from hefra.stage2._inspect import inspect_bundle
    report = inspect_bundle(path)
    path.with_name("inspect.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                              encoding="utf-8")
    plans = {}
    for ident, plan in report["plans"].items():
        params = plan.get("param_index") or {}
        plans[ident] = {
            "logical_ranks": plan.get("logical_ranks"),
            "transport": plan.get("transport"),
            "dispatch_format": plan.get("dispatch_format"),
            "dispatch_version": plan.get("dispatch_version"),
            "dispatch_sites": plan.get("dispatch_sites"),
            "collective_groups": plan.get("collective_groups"),
            "executables": len(plan.get("executables") or {}),
            "parameters": len(params.get("parameters", params)) if isinstance(params, (dict, list)) else None,
            "metadata_scalars": {k: v for k, v in (plan.get("metadata") or {}).items()
                                 if isinstance(v, (int, float, str, bool)) or v is None},
        }
    return {"file_bytes": report["file_bytes"], "toc_count": report["toc_count"], "plans": plans,
            "full_report": str(path.with_name("inspect.json"))}


# --------------------------------------------------------------------------- tool handlers

def _describe_artifact(server: PlanServer, args: dict) -> dict:
    root = resolve_path(args["s1"], HEFRA_ROOT)
    if not (root / "manifest.json").is_file():
        raise ToolError("artifact", f"not a Stage 1 artifact: {root}", field="s1")
    try:
        out = describe_controls(root)
    except (KeyError, TypeError, ValueError) as exc:
        raise ToolError("artifact", f"unreadable manifest: {exc}", type(exc).__name__, "s1") from exc
    out["path"] = str(root)
    if args.get("ir", True):
        try:
            out.update(census_ir(root))
        except Exception as exc:
            stage = classify(exc)
            if stage != "environment":
                raise ToolError("artifact", str(exc), type(exc).__name__, "s1") from exc
            out["ir"] = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
    return out


def _describe_target(server: PlanServer, args: dict) -> dict:
    spec = args["target"]
    if "first_visible" in args and ("benchmark" not in args or type(args["first_visible"]) is not bool):
        raise ToolError("arguments", "first_visible requires a native P1 target and a boolean")
    if "allocation" in args and ("benchmark" in args or type(args["allocation"]) is not bool):
        raise ToolError("arguments", "allocation is a boolean for non-native targets")
    if "benchmark" in args:
        from .resnet20_native import NAME, TARGET, MACHINE
        if args["benchmark"] != NAME or not isinstance(spec, str) or resolve_path(spec, HEFRA_ROOT) not in (TARGET, MACHINE):
            raise ToolError("target", "native preflight requires the P1 target or the SCNet GPU9 machine")
    if spec == "cpu":
        return {"target": "cpu", "note": "hefra's default single-CPU query; profile and placement do not apply"}
    if isinstance(spec, dict):
        problems = target_spec_problems(spec)
        if problems:
            raise ToolError("target", "; ".join(f"{f or 'target'}: {m}" for f, m in problems))
        spec = dict(spec, base=resolve_path(str(spec["base"]), HEFRA_ROOT))
    elif isinstance(spec, str):
        spec = resolve_path(spec, HEFRA_ROOT)
        if not spec.is_file():
            raise ToolError("target", f"file not found: {spec}", field="target")
    else:
        raise ToolError("arguments", 'target must be "cpu", a path, or a derivation object')
    try:
        path, text = materialize(spec, server.workspace)
    except TargetError as exc:
        raise ToolError("target", str(exc), "TargetError") from exc
    profile = None if args.get("profile") is None else resolve_path(args["profile"], HEFRA_ROOT)
    from hefra.hw import load_query
    try:
        query = load_query(path, profile_path=profile)
    except (ValueError, KeyError, TypeError) as exc:
        raise ToolError("target", str(exc), type(exc).__name__) from exc
    normalized = query.normalized
    out = {"path": str(path), "sha256": text_sha256(text), "fingerprint": query.fingerprint,
           "target": normalized["target"]}
    if "benchmark" in args:
        from .resnet20_native import preflight
        if args.get("first_visible"):
            if spec != TARGET:
                raise ToolError("arguments", "first_visible is only available on the P1 target")
            out["environment"] = preflight(server.workspace, first_visible=True)
        else:
            out["environment"] = preflight(server.workspace, search=True) if spec == MACHINE else preflight(server.workspace)
    elif args.get("allocation"):
        out["visible_gpus"] = visible_gpus()
    if profile is not None:
        mib = 1 << 20
        gpus = [d.id for d in query.devices() if d.backend == "cuda"]
        out["profile"] = str(profile)
        out["estimates_us_per_MiB"] = {
            "moves": {f"{a}->{b}": _finite(query.estimate_move_us(a, b, mib)) for a in gpus for b in gpus if a != b},
            "collectives": {d["id"]: {op: _finite(query.estimate_collective_us(d["id"], op, mib))
                                      for op in ("broadcast", "all_gather", "all_reduce_mod")}
                            for d in normalized["target"].get("collective_domains", [])},
        }
    return out


def _validate(server: PlanServer, args: dict) -> dict:
    decision, target_path, digest, identity = server.prepared(args["decision"])
    tmp = Path(tempfile.mkdtemp(dir=server.workspace, prefix="validate-"))
    started = time.monotonic()
    try:
        server.compile_into(decision, target_path, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"digest": digest, "seconds": round(time.monotonic() - started, 3), "hefra": hefra_revision()}


def _compile(server: PlanServer, args: dict, *, prepared=None) -> dict:
    decision, target_path, digest, identity = prepared or server.prepared(args["decision"])
    revision = identity.get("hefra") or hefra_revision()
    if decision.native_workload:
        from .resnet20_native import parameter_digest
        seed_root = decision.evk_content_ids.parent
    key = text_sha256(canonical_json({"decision": digest, "hefra": revision}))[:20]
    out = resolve_path(args["out"], Path.cwd()) if args.get("out") else server.workspace / "bundles" / key
    record_path = out / "compile.json"
    if not args.get("force") and record_path.is_file() and (out / "model.hefra").is_file():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if (record.get("model_sha256") == file_sha256(out / "model.hefra") and record.get("decision_digest") == digest
                and record.get("hefra") == revision and record.get("identity") == identity
                and record.get("model") == str(out / "model.hefra") and record.get("params") == str(out / "params")):
            if decision.native_workload:
                params_sha256 = parameter_digest(out / "params", seed_root)
            else:
                try:
                    params_sha256 = check_param_store(out / "params")
                except (OSError, ValueError) as exc:
                    raise ToolError("artifact", f"the cached compile in {out} is incomplete: {exc}. force=true publishes "
                                    "missing files again; remove a damaged file first, or choose a new out",
                                    type(exc).__name__, "params") from exc
            if record.get("params_sha256") != params_sha256:
                raise ToolError("artifact", "cached parameter manifest changed", field="params")
            if not (out / "inspect.json").is_file():
                _summarize_bundle(out / "model.hefra")
            return dict(record, cached=True)
    started = time.monotonic()
    stage2_report = {}
    bundle = server.compile_into(decision, target_path, out, stage2_report)
    seconds = round(time.monotonic() - started, 3)
    record = {
        "server_version": __version__,
        "decision_digest": digest,
        "identity": identity,
        "decision_root": str(decision.root),
        "target_path": None if target_path is None else str(target_path),
        "hefra": revision,
        "model": str(bundle),
        "model_sha256": file_sha256(bundle),
        "params": str(out / "params"),
        "params_sha256": (parameter_digest(out / "params", seed_root) if decision.native_workload
                          else check_param_store(out / "params")),
        "inspect": _summarize_bundle(bundle),
        "compile_seconds": seconds,
        "research": decision.research or bool(_s1_imports(decision.s1)),
        "stage2_report": stage2_report,
    }
    if decision.native_workload:
        record["workload"] = decision.native_workload
    record_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return dict(record, cached=False)


def _estimate(server: PlanServer, args: dict) -> dict:
    decision, target_path, digest, _ = server.prepared(args["decision"])
    if target_path is None:
        raise ToolError("target", "estimates need a target TOML with a cost profile", field="target")
    if decision.profile is None:
        raise ToolError("decision", "estimates need a cost profile", "DecisionError", "profile")
    query = server.query(decision, target_path)
    try:
        census = census_ir(decision.s1)
    except Exception as exc:
        raise ToolError(classify(exc) if classify(exc) == "environment" else "artifact", str(exc),
                        type(exc).__name__) from exc
    log_n = describe_controls(decision.s1)["log_n"]
    gpus = [d.id for d in query.devices() if d.backend == "cuda"]
    if decision.options.get("backend") == "cpu" or not gpus:
        ranks, device = 1, next(d.id for d in query.devices() if d.backend == "cpu")
    else:
        ranks, device = len(gpus), gpus[0]
    rows, covered, uncovered = [], 0.0, {}
    for item in census["priced_operations"]:
        if item["limbs"] is None:
            uncovered[item["op"]] = uncovered.get(item["op"], 0) + item["count"]
            continue
        per_rank = math.ceil(item["limbs"] / ranks)
        unit = query.estimate_kernel_us(device, item["cost_key"], per_rank, log_n)
        if math.isinf(unit):
            uncovered[item["op"]] = uncovered.get(item["op"], 0) + item["count"]
            continue
        rows.append(dict(item, limbs_per_rank=per_rank, us_each=_finite(unit), us_total=_finite(unit * item["count"])))
        covered += unit * item["count"]
    priced = {i["op"] for i in census["priced_operations"]}
    for op, count in census["operations"].items():
        if op.startswith("rns.") and op not in priced:
            uncovered[op] = uncovered.get(op, 0) + count
    return {
        "digest": digest,
        "device": device,
        "ranks": ranks,
        "assumption": "kernels split evenly by limb across ranks; no collectives, copies or host time",
        "kernel_us_covered": _finite(covered),
        "rows": rows,
        "uncovered_operations": dict(sorted(uncovered.items())),
    }


# --------------------------------------------------------------------------- measurement

def _gpu_uuids() -> dict:
    """Physical GPU name (``gpu<nvidia-smi index>``, as in machines/*.toml) -> UUID on this host."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ToolError("environment", f"cannot list GPUs with nvidia-smi: {exc}", type(exc).__name__) from exc
    table = {}
    for line in out.splitlines():
        index, _, uuid = line.partition(",")
        if uuid.strip():
            table[f"gpu{int(index)}"] = uuid.strip()
    return table


def visible_gpus() -> dict[str, str]:
    """Match driver-visible SM80 UUIDs to the physical GPU IDs in the GPU9 preset."""
    import ctypes as ct
    from uuid import UUID
    from hefra.stage2._native_runtime import _discover_cuda_uuids

    try:
        driver = ct.CDLL("libcuda.so.1")
        count = ct.c_int()
        if driver.cuInit(0) or driver.cuDeviceGetCount(ct.byref(count)) or not 1 <= count.value <= 8:
            raise RuntimeError("expected 1..8 allocated GPUs")
        by_uuid = {UUID(v.removeprefix("GPU-")).bytes: (k, v) for k, v in _gpu_uuids().items()}
        return dict(by_uuid[u] for u in _discover_cuda_uuids(80, count.value))
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        raise ToolError("environment", f"cannot resolve the CUDA allocation: {exc}") from exc


def _int_arg(args, key, default, low, high):
    value = args.get(key, default)
    if type(value) is not int or not low <= value <= high:
        raise ToolError("arguments", f"{key} must be an integer in [{low}, {high}]", field=key)
    return value


def _prepare_workload(server: PlanServer, args: dict) -> dict:
    from .workload import WorkloadError, prepare
    seed = _int_arg(args, "seed", 17 if args["benchmark"] == "resnet20_native" else 0, 0, 2**31)
    try:
        workload = prepare(server.workspace, args["benchmark"], args.get("variant"),
                           catalog=args.get("catalog"), seed=seed)
    except WorkloadError as exc:
        raise ToolError("arguments", str(exc), "WorkloadError") from exc
    except ToolError:
        raise
    except Exception as exc:
        stage = classify(exc)
        raise ToolError(stage if stage == "environment" else "artifact", str(exc), type(exc).__name__) from exc
    return workload.summary()


def single_gpu_builtins() -> tuple:
    """A single-GPU plan is either async (HDS1 v3) or the single-queue v2 path (e.g. with external kernels)."""
    from hefra.stage2._native_runtime import CUDA_ASYNC_BUILTINS
    v2 = ("hal.upload", "hal.download_like", "hal.copy", "hal.fill", "param.load", "param.load_slot",
          "hal.dispatch", "hal.dispatch_c1", "hal.dispatch_c2", "hal.dispatch_c3", "hal.dispatch_c4",
          "hal.dispatch_range", "hal.fence_await")
    return tuple(dict.fromkeys((*CUDA_ASYNC_BUILTINS, *v2)))


class Runner:
    """Run one compiled bundle on chosen GPUs: encrypt once, invoke, decrypt and compare.

    Every invocation is a separate runtime session (open, one call, close);
    ``invocation_wall_ns`` excludes session open, encryption and decryption.
    With batch replicas, each replica runs the same single-device bundle in its
    own thread on its own GPU; ctypes releases the GIL, so the calls overlap.
    """

    def __init__(self, server: PlanServer, compiled: dict, workload, devices=None, runtime_lib=None):
        report = json.loads(Path(compiled["inspect"]["full_report"]).read_text(encoding="utf-8"))
        self.plan = next(iter(report["plans"].values()))
        resources = self.plan["metadata"].get("resources", {})
        if resources.get("device_kind") != "cuda":
            raise ToolError("environment", "measure runs CUDA plans only (the CPU runtime needs memfd_create)",
                            field="target")
        self.compiled, self.workload = compiled, workload
        self.ranks = len(self.plan.get("logical_ranks") or [0])
        replicas = (compiled.get("stage2_report") or {}).get("replicas") or []
        self.replicas = list(replicas)
        if devices is None:
            devices = self.replicas or (list(compiled["identity_target_gpus"]) if compiled.get("identity_target_gpus")
                                        else [f"gpu{i}" for i in range(self.ranks)])
        table = _gpu_uuids()
        width = len(self.replicas) if self.replicas else self.ranks
        if len(devices) != width or len(set(devices)) != width or any(d not in table for d in devices):
            raise ToolError("arguments", f"devices must be {width} distinct ids among {sorted(table)}",
                            field="devices")
        self.devices = list(devices)
        self.uuids = [table[d] for d in devices]
        from hefra.stage2._native_runtime import MULTIGPU_BUILTINS
        n = workload.ctx_spec["N"]
        self.options = dict(
            bundle_sha256=bytes.fromhex(compiled["model_sha256"]), param_store_dir=Path(compiled["params"]),
            mounts={(scope, key): path for scope, key, path in workload.evk_mounts},
            residue_format=workload.residue_format,
            allowlist=MULTIGPU_BUILTINS if self.ranks > 1 else single_gpu_builtins(),
            runtime_lib=runtime_lib or os.environ.get("HEFRA_RUNTIME_LIB"),
            output_words=n * workload.ncomp_out * len(workload.output_basis),
            ncomp_in=workload.ncomp_in, ncomp_out=workload.ncomp_out, poly_degree=n,
            allow_research=bool(compiled.get("research")))

    def invoke(self, ct, uuids):
        from hefra.stage2._native_runtime import run_cuda_bundle, run_multigpu_bundle
        run = run_multigpu_bundle if self.ranks > 1 else run_cuda_bundle
        try:
            words, info = run(Path(self.compiled["model"]), ct, cuda_uuids=tuple(uuids), **self.options)
        except Exception as exc:
            stage = classify(exc)
            raise ToolError(stage if stage == "environment" else "runtime", str(exc), type(exc).__name__) from exc
        if info.live_allocations or info.validation_bytes_read:
            raise ToolError("runtime", "runtime leaked allocations or read parameter bytes during validation")
        return words, info

    def round(self, ct):
        """One invocation, or one batch round: ([words per replica], [info], round ms).

        Batch: every replica opens its session in its own thread; all invocations
        then start together at a barrier, and the round lasts from that start to
        the last replica's end, so session opens are not timed (as for one GPU).
        The hook sits on the runtime helper's pre/post-invoke reservation check.
        """
        if not self.replicas:
            words, info = self.invoke(ct, self.uuids)
            return [words], [info], info.invocation_wall_ns / 1e6
        import threading
        from hefra.stage2 import _native_runtime as rt
        n = len(self.uuids)
        results, errors, marks = [None] * n, [], [dict() for _ in range(n)]
        barrier, local = threading.Barrier(n, timeout=900), threading.local()
        original = rt._check_reservations

        def hooked(info, roots, ranks, transport, *, closed=False):
            original(info, roots, ranks, transport, closed=closed)
            if closed or not hasattr(local, "i"):
                return
            local.calls += 1
            if local.calls == 1:      # session open and checked: about to invoke
                barrier.wait()
                marks[local.i]["start"] = time.perf_counter_ns()
            elif local.calls == 2:    # invocation returned, results read
                marks[local.i]["end"] = time.perf_counter_ns()

        def work(i, uuid):
            local.i, local.calls = i, 0
            try:
                results[i] = self.invoke(ct, [uuid])
            except BaseException as exc:  # reported after join
                errors.append(exc)
                barrier.abort()

        rt._check_reservations = hooked
        try:
            threads = [threading.Thread(target=work, args=(i, u)) for i, u in enumerate(self.uuids)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        finally:
            rt._check_reservations = original
        if errors:
            raise errors[0]
        start = min(m["start"] for m in marks)
        wall = (max(m["end"] for m in marks) - start) / 1e6
        self.last_spans = [((m["start"] - start) / 1e6, (m["end"] - start) / 1e6) for m in marks]
        return [r[0] for r in results], [r[1] for r in results], wall


def _median(values):
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def _load_workload(server, ident):
    from .workload import WorkloadError, load
    try:
        return load(server.workspace, ident)
    except WorkloadError as exc:
        raise ToolError("arguments", str(exc), "WorkloadError", "workload") from exc
    except (OSError, KeyError, ValueError) as exc:
        raise ToolError("artifact", f"unreadable workload: {exc}", field="workload") from exc


def _check_workload(decision, workload):
    if decision.s1_sha256 != workload.s1_sha256:
        raise ToolError("decision", f"the decision's .s1 ({decision.s1_sha256[:12]}) is not the workload's "
                        f"({workload.s1_sha256[:12]}): use {workload.s1}", "DecisionError", "s1")
    want = json.loads(Path(workload.evk_content_ids).read_text(encoding="utf-8"))
    have = None if decision.evk_content_ids is None else json.loads(decision.evk_content_ids.read_text(encoding="utf-8"))
    if want and have != want:
        raise ToolError("decision", f"use the workload's key ids: {workload.evk_content_ids}", "DecisionError",
                        "evk_content_ids")


def compile_for_run(server, source) -> dict:
    """Compile (cached) and remember which GPUs the decision named, for the default devices."""
    decision, *_ = server.prepared(source)
    compiled = _compile(server, {"decision": source})
    if isinstance(decision.target, dict):
        compiled = dict(compiled, identity_target_gpus=list(decision.target["gpus"]))
    return compiled


def _measure(server: PlanServer, args: dict) -> dict:
    """Compile (cached), encrypt the fixture, run on the chosen GPUs, decrypt and compare."""
    import numpy as np
    workload = _load_workload(server, args["workload"])
    if workload.benchmark == "resnet20_native":
        from .resnet20_native import measure_native
        return measure_native(server, workload, args)
    if {"primary_only", "compare_direct", "screen", "reference_digest", "trace", "first_visible"} & args.keys():
        raise ToolError("arguments", "native measurement controls require resnet20_native")
    repeats = _int_arg(args, "repeats", 5, 1, 100)
    warmup = _int_arg(args, "warmup", 1, 0, 10)
    tolerance = args.get("tolerance", 1e-7)
    if not isinstance(tolerance, (int, float)) or not 0 < tolerance < 1:
        raise ToolError("arguments", "tolerance must be in (0, 1)", field="tolerance")
    decision, target_path, digest, _ = server.prepared(args["decision"])
    _check_workload(decision, workload)
    compiled = compile_for_run(server, args["decision"])
    runner = Runner(server, compiled, workload, args.get("devices"), args.get("runtime_lib"))

    from benchmarks._ckks_client import CkksClient
    fixture = np.load(workload.fixture)
    client = CkksClient(workload.ctx_spec, workload.residue_format, seed=workload.seed)
    expected = fixture["expected"]
    samples, per_replica, infos, errors, failed_rounds = [], [], None, None, []
    try:
        ct = client.encrypt(fixture["input"], tuple(workload.input_basis), workload.input_scale, nonce=0)
        for i in range(warmup + repeats):
            outs, infos, wall = runner.round(ct)
            if i >= warmup:
                times = [info.invocation_wall_ns / 1e6 for info in infos]
                # One GPU: the invocation. Batch: all replicas start together; the round ends with the last.
                samples.append(wall)
                per_replica.append(times)
            # Check every output here, between the timed intervals: a later correct round excuses nothing.
            found = [float(np.max(np.abs(np.asarray(client.decrypt(
                w, tuple(workload.output_basis), workload.output_scale, ncomp=workload.ncomp_out)) - expected)))
                for w in outs]
            phase, number = ("warmup", i + 1) if i < warmup else ("timed", i - warmup + 1)
            failed_rounds.extend(
                dict(phase=phase, round=number, device=device, max_abs_error=e if np.isfinite(e) else None)
                for device, e in zip(runner.replicas or [runner.devices[0]], found, strict=True) if not e < tolerance)
            errors = found if errors is None else [float(np.maximum(a, b)) for a, b in zip(errors, found, strict=True)]
    finally:
        client.close()
    error = float(np.max(errors))  # NaN propagates
    ordered = sorted(samples)
    median = _median(samples)
    info = infos[0]
    traffic = ("h2d_bytes", "d2h_bytes", "collective_p2p_bytes", "collective_d2h_bytes", "collective_h2d_bytes")
    out = {
        "digest": digest, "workload": workload.id, "model_sha256": compiled["model_sha256"],
        "compile_cached": compiled["cached"], "ranks": runner.ranks, "transport": runner.plan.get("transport"),
        "devices": runner.devices, "cuda_uuids": runner.uuids, "research": bool(compiled.get("research")),
        "samples_ms": [round(s, 4) for s in samples], "median_ms": round(median, 4),
        "min_ms": round(ordered[0], 4), "max_ms": round(ordered[-1], 4),
        "spread": round((ordered[-1] - ordered[0]) / median, 4) if median else None,
        "max_abs_error": error if np.isfinite(error) else None, "tolerance": tolerance,
        "passed": not failed_rounds, "failed_rounds": failed_rounds,
        "reserved_vram_bytes": info.reserved_vram_bytes,
        "traffic_bytes": {k: getattr(info, k) for k in traffic},
        "stage2_report": compiled.get("stage2_report"),
        "note": "each sample is one invocation in a fresh runtime session; session open is not timed",
    }
    if runner.replicas:
        busy = [sum(r) for r in per_replica]
        out.update(replicas=runner.replicas, per_replica_errors=[e if np.isfinite(e) else None for e in errors],
                   per_replica_median_ms=[round(_median([r[i] for r in per_replica]), 4)
                                          for i in range(len(runner.replicas))],
                   overlap=round(_median(busy) / median, 3) if median else None,
                   last_round_spans_ms=[[round(a, 3), round(b, 3)] for a, b in runner.last_spans],
                   throughput_per_s=round(len(runner.replicas) * 1000.0 / median, 3) if median else None,
                   note="batch: each replica opens its own session in its own thread; the invocations start "
                        "together at a barrier; a sample is the round from that start to the last replica's end "
                        "(session opens not timed); overlap = summed invocation time / round (n = fully parallel)")
    else:
        out["throughput_per_s"] = round(1000.0 / median, 3) if median else None
    return out


# --------------------------------------------------------------------------- catalogue

_DECISION = {
    "description": ("A decision directory (or its decision.json), or the inline form "
                    '{"json": {...decision.json...}, "files": {"target.toml": "...", ...}}.'),
    "oneOf": [{"type": "string"},
              {"type": "object", "properties": {"json": {"type": "object"}, "files": {"type": "object"}},
               "required": ["json"]}],
}
_TARGET = {
    "description": ('"cpu"; a target TOML path (prefix "hefra:" for the hefra checkout); or '
                    '{"base": full-machine TOML, "gpus": [ids in rank order], "transport": "p2p"|"host_staged", '
                    '"domain": "gpu_mesh"}.'),
    "oneOf": [{"type": "string"},
              {"type": "object",
               "properties": {"base": {"type": "string"}, "gpus": {"type": "array", "items": {"type": "string"}},
                              "transport": {"type": ["string", "null"]}, "domain": {"type": "string"}},
               "required": ["base", "gpus"]}],
}

TOOLS = (
    Tool("describe_artifact",
         "Summarize a Stage 1 artifact (.s1): ring degree, levels and limbs, interface, EVKs, raw weights. "
         "With ir=true (default) also run Gate 1B and count operations, if this host has the native build.",
         {"type": "object", "properties": {"s1": {"type": "string"}, "ir": {"type": "boolean"}},
          "required": ["s1"], "additionalProperties": False},
         _describe_artifact),
    Tool("describe_target",
         "Validate a target with hefra and return its devices, links and collective domains. A derivation "
         "object picks GPUs and a transport from a full-machine target (card count + communication). With a "
         "profile, also return move and collective estimates per MiB.",
         {"type": "object", "properties": {"target": _TARGET, "profile": {"type": ["string", "null"]},
                                          "allocation": {"type": "boolean", "description": "Report visible SM80 GPUs in rank order"},
                                          "first_visible": {"type": "boolean", "description": "Pin P1 workers to the first visible GPU"},
                                          "benchmark": {"enum": ["resnet20_native"],
                                                        "description": "Check B4.7.3 native build and CUDA allocation"}},
          "required": ["target"], "additionalProperties": False},
         _describe_target),
    Tool("validate",
         "Run hefra's own checks on a decision by compiling it to a scratch directory. Returns the decision "
         "digest, or errors with the stage that refused (decision, target, stage2, environment).",
         {"type": "object", "properties": {"decision": _DECISION}, "required": ["decision"],
          "additionalProperties": False},
         _validate),
    Tool("compile",
         "Compile a decision to a .hefra bundle with its parameter store and an inspection summary. Results are "
         "cached by decision digest and hefra revision unless force=true; a hit rehashes the parameter files and "
         "is refused (stage artifact) if one is missing or damaged.",
         {"type": "object", "properties": {"decision": _DECISION, "out": {"type": "string"},
                                           "force": {"type": "boolean"}},
          "required": ["decision"], "additionalProperties": False},
         _compile),
    Tool("estimate",
         "Price the decision's NTT and base-conversion kernels with hefra's cost profile (hw.py estimates). "
         "Coarse by construction: lists every operation the profile cannot price. Needs the native build.",
         {"type": "object", "properties": {"decision": _DECISION}, "required": ["decision"],
          "additionalProperties": False},
         _estimate),
    Tool("prepare_workload",
         "Build one of hefra's benchmark fixtures (bsgs_conv_block, resnet20_stage, resnet20_native), or plan_server's "
         "custom_double (which imports the external kernel arthas.double@1), with its Stage 1 artifact and "
         "deterministic test keys. Returns the workload id, the .s1 path and the evk_content_ids path that a "
         "decision for it must reference. Cached by benchmark, variant, catalog and seed.",
         {"type": "object",
          "properties": {"benchmark": {"type": "string",
                                       "enum": ["bsgs_conv_block", "resnet20_stage", "resnet20_native", "custom_double"]},
                         "variant": {"type": "object", "description": "bsgs_conv_block: shape small|full, degree 3|7; "
                                     "resnet20_stage: blocks 1|2, degree 3|7, small true|false; "
                                     "resnet20_native: fixed {}, rational catalog, seed 17 or 23; custom_double: small true|false"},
                         "catalog": {"type": "string", "enum": ["single", "dual", "rational"]},
                         "seed": {"type": "integer"}},
          "required": ["benchmark"], "additionalProperties": False},
         _prepare_workload),
    Tool("measure",
         "Compile the decision (cached), encrypt the workload's input, run it on the given physical GPUs "
         "(default: the decision's gpus) with the standalone CUDA runtime, decrypt and compare with the "
         "reference. Every output is checked, warmup included. Returns per-invocation times, max_abs_error over "
         "all rounds, passed, failed_rounds, VRAM and traffic.",
         {"type": "object",
          "properties": {"decision": _DECISION, "workload": {"type": "string"},
                         "devices": {"type": ["array", "null"], "items": {"type": "string"}},
                         "repeats": {"type": "integer"}, "warmup": {"type": "integer"},
                         "primary_only": {"type": "boolean", "description": "Native diagnostic: seed 17, image 0"},
                         "first_visible": {"type": "boolean", "description": "Pin P1 workers to the first visible GPU"},
                         "compare_direct": {"type": "boolean", "description": "Also run the independent native CUDA entry"},
                         "screen": {"type": "boolean", "description": "Adaptive 2 or 3 steady calls on the primary input"},
                         "reference_digest": {"type": "string", "description": "Compare all words to a verified native decision"},
                         "trace": {"type": "boolean", "description": "Separate diagnostic Invoke with CUPTI tracing"},
                         "tolerance": {"type": "number"}, "runtime_lib": {"type": "string"}},
          "required": ["decision", "workload"], "additionalProperties": False},
         _measure),
) + tuple(Tool(*spec) for spec in CODE_TOOLS)
