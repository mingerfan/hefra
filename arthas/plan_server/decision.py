"""Arthas -> hefra decision files: schema, path resolution and content digests.

A decision is everything Stage 2 needs besides the Stage 1 artifact: which
devices and collective transport (the target), optional placement and cost
profile, and compile options. It is data only. Legality is hefra's to decide;
this module checks shape and types so that a malformed file fails early and
names the offending field.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

SCHEMA = "arthas-hefra-decision/1"
SEARCH_SCHEMA = "arthas-hefra-decision/2"
SCHEDULE_SCHEMA = "arthas-hefra-decision/3"
SCHEMAS = ("arthas-hefra-decision/0", SCHEMA, SEARCH_SCHEMA, SCHEDULE_SCHEMA)
RESIDENCY_KEYS = ("parameter_residency", "parameter_budget_bytes", "param_copy_queue")
HEFRA_ROOT = Path(__file__).resolve().parents[2]

# Same names and aliases as `hefra compile --encode-route` (python-core/cli.py).
ENCODE_ROUTES = ("auto", "pt", "coeff", "raw", "offline_rns", "coeff_gpu", "online_gpu")
ROUTE_ALIASES = {"offline_rns": "pt", "coeff_gpu": "coeff", "online_gpu": "raw"}
GPU_ONLY_ROUTES = ("coeff_gpu", "online_gpu")
RESIDUE_FORMATS = ("canonical_u64_le", "canonical_u32_le")

DEFAULT_OPTIONS = {
    "residue_format": "canonical_u64_le",
    "encode_route": "auto",
    "num_slots": None,
    "slot_bytes": None,
    "async_queues": None,
    "pack_slabs": None,
    "fuse_pointwise_nvptx": True,
    "backend": None,
    "device": None,
}
TOP_KEYS = ("schema", "hefra_commit", "workload", "s1", "target", "collective_domain", "placement", "profile",
            "evk_content_ids", "options", "kernel_bindings", "kernel_overrides", "stage2_passes", "provenance")
_SLOT_NAME = re.compile(r"[a-z][a-z0-9_]{0,40}")
_SEMANTIC = re.compile(r"[A-Za-z0-9_.@:-]+")
TARGET_SPEC_KEYS = ("base", "gpus", "transport", "domain")
_INLINE_NAME = re.compile(r"[A-Za-z0-9_.-]+")


class DecisionError(ValueError):
    """All problems found in one decision, each tied to a field."""

    def __init__(self, issues):
        self.issues = list(issues)
        super().__init__("; ".join(f"{i['field']}: {i['message']}" for i in self.issues))


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def text_sha256(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(text: str, base: Path) -> Path:
    """``hefra:`` paths are relative to the hefra checkout; others to ``base``."""
    if text.startswith("hefra:"):
        return (HEFRA_ROOT / text[len("hefra:"):]).resolve()
    path = Path(text).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def s1_identity(root: Path) -> str:
    """Digest of the two files that pin a Stage 1 artifact; the manifest binds its raw blobs."""
    files = {name: file_sha256(root / name) for name in ("manifest.json", "program.rns.mlirbc")}
    return text_sha256(canonical_json(files))


@dataclass(frozen=True)
class Decision:
    root: Path                    # directory that holds decision.json
    raw: dict                     # decision.json as loaded
    s1: Path
    s1_sha256: str
    target: str | Path | dict     # "cpu", a TOML path, or a derivation spec (see targets.py)
    collective_domain: str | None
    placement: Path | None
    profile: Path | None
    evk_content_ids: Path | None
    options: dict                 # merged with DEFAULT_OPTIONS
    kernel_bindings: tuple = ()   # ({"workspace", "semantic_id"?, "contract_sha256"?}, ...)
    kernel_overrides: tuple = ()  # ({"workspace", "replaces"?}, ...)
    stage2_passes: tuple = ()     # ({"pipeline"} | {"workspace", "pass"?}, ...)
    native_workload: str | None = None  # set only after server-side binding

    @property
    def research(self) -> bool:
        """Naming an author kernel or pass is the opt-in; only trusted upstream passes keep hefra's verdict."""
        if self.native_workload or self.kernel_bindings or self.kernel_overrides:
            return True
        from hefra.stage2._pass_policy import research_passes
        return bool(any("workspace" in ref for ref in self.stage2_passes)
                    or research_passes(ref["pipeline"] for ref in self.stage2_passes))


def materialize_inline(spec: dict, workspace: Path) -> Path:
    """Write ``{"json": {...}, "files": {name: text}}`` to a content-addressed directory."""
    issues = []
    if set(spec) - {"json", "files"} or not isinstance(spec.get("json"), dict):
        raise DecisionError([dict(field="decision", message='inline form is {"json": {...}, "files": {name: text}}')])
    files = spec.get("files") or {}
    if not isinstance(files, dict):
        raise DecisionError([dict(field="decision.files", message="expected an object of name -> text")])
    for name, text in files.items():
        if not isinstance(name, str) or not _INLINE_NAME.fullmatch(name) or name in (".", "..", "decision.json"):
            issues.append(dict(field=f"decision.files.{name}", message="expected a plain file name"))
        elif not isinstance(text, str):
            issues.append(dict(field=f"decision.files.{name}", message="expected text"))
    if issues:
        raise DecisionError(issues)
    body = canonical_json({"json": spec["json"], "files": files})
    root = workspace / "decisions" / text_sha256(body)[:20]
    root.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (root / name).write_text(text, encoding="utf-8")
    (root / "decision.json").write_text(json.dumps(spec["json"], indent=2, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
    return root


def load_decision(source, workspace: Path) -> Decision:
    """Load a decision from a directory, a decision.json path, or the inline form."""
    if isinstance(source, dict):
        root = materialize_inline(source, workspace)
    elif isinstance(source, str) and source:
        path = resolve_path(source, Path.cwd())
        root = path if path.is_dir() else path.parent
        if not path.is_dir() and path.name != "decision.json":
            raise DecisionError([dict(field="decision", message=f"expected a directory or decision.json: {path}")])
    else:
        raise DecisionError([dict(field="decision", message="expected a path or an inline decision")])
    file = root / "decision.json"
    try:
        raw = json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise DecisionError([dict(field="decision", message=f"missing {file}")]) from None
    except json.JSONDecodeError as exc:
        raise DecisionError([dict(field="decision", message=f"invalid JSON: {exc}")]) from None
    if not isinstance(raw, dict):
        raise DecisionError([dict(field="decision", message="expected a JSON object")])
    return _check(root, raw)


def _check(root: Path, raw: dict) -> Decision:
    issues = []

    def bad(field, message):
        issues.append(dict(field=field, message=message))

    for key in raw:
        if key not in TOP_KEYS:
            bad(key, f"unknown key; allowed: {', '.join(TOP_KEYS)}")
    if raw.get("schema") not in SCHEMAS:
        bad("schema", f"expected one of {SCHEMAS}")
    if raw.get("hefra_commit") is not None and not isinstance(raw["hefra_commit"], str):
        bad("hefra_commit", "expected a commit id string")
    if "workload" in raw and (not isinstance(raw["workload"], str) or not re.fullmatch("[0-9a-f]{20}", raw["workload"])):
        bad("workload", "expected a native workload id from prepare_workload")

    def existing(field, value, *, directory=False):
        if value is None:
            return None
        if not isinstance(value, str) or not value:
            bad(field, "expected a path string")
            return None
        path = resolve_path(value, root)
        if not (path.is_dir() if directory else path.is_file()):
            bad(field, f"{'directory' if directory else 'file'} not found: {path}")
            return None
        return path

    s1_spec = raw.get("s1")
    s1 = s1_sha = None
    if not isinstance(s1_spec, dict) or set(s1_spec) - {"path", "sha256"}:
        bad("s1", 'expected {"path": ..., "sha256": optional}')
    else:
        s1 = existing("s1.path", s1_spec.get("path"), directory=True)
        if s1_spec.get("path") is None:
            bad("s1.path", "expected a path string")
        if s1 is not None:
            missing = [n for n in ("manifest.json", "program.rns.mlirbc") if not (s1 / n).is_file()]
            if missing:
                bad("s1.path", f"not a Stage 1 artifact (missing {', '.join(missing)})")
                s1 = None
            else:
                s1_sha = s1_identity(s1)
                pinned = s1_spec.get("sha256")
                if pinned is not None and pinned != s1_sha:
                    bad("s1.sha256", f"artifact identity is {s1_sha}, decision pins {pinned}")

    target = _check_target(raw.get("target"), root, bad)
    domain = raw.get("collective_domain")
    if domain is not None and (not isinstance(domain, str) or not domain):
        bad("collective_domain", "expected a domain id or null")
    placement = existing("placement", raw.get("placement"))
    profile = existing("profile", raw.get("profile"))
    evk = existing("evk_content_ids", raw.get("evk_content_ids"))
    if target == "cpu" and (placement or profile or domain is not None):
        bad("target", "placement, profile and collective_domain require a target TOML (as for `hefra compile`)")

    options = dict(DEFAULT_OPTIONS)
    allowed = set(DEFAULT_OPTIONS)
    if raw.get("schema") in (SEARCH_SCHEMA, SCHEDULE_SCHEMA):
        allowed.update(RESIDENCY_KEYS)
    if raw.get("schema") == SCHEDULE_SCHEMA:
        allowed.add("schedule_policy")
    given = raw.get("options", {})
    if given is None and raw.get("schema") in SCHEMAS[:2]:
        given = {}
    if not isinstance(given, dict):
        bad("options", "expected an object")
        given = {}
    for key, value in given.items():
        if key not in allowed:
            bad(f"options.{key}", f"unknown option for this schema; allowed: {', '.join(sorted(allowed))}")
            continue
        message = _option_problem(key, value)
        if message:
            bad(f"options.{key}", message)
        else:
            options[key] = value

    if options.get("param_copy_queue") is not None and (
            target == "cpu" or options["async_queues"] is False or
            isinstance(target, dict) and len(target["gpus"]) != 1):
        bad("options.param_copy_queue", "requires a single async CUDA device")

    bindings, overrides, passes = [], [], []
    if raw.get("schema") == SCHEMAS[0]:
        for key in ("kernel_bindings", "kernel_overrides", "stage2_passes"):
            if raw.get(key) not in (None, []):
                bad(key, f"code slots need schema {SCHEMA!r}")
    else:
        bindings = _slot_refs(raw, "kernel_bindings", {"workspace", "semantic_id", "contract_sha256"}, bad,
                              required="workspace")
        overrides = _slot_refs(raw, "kernel_overrides", {"workspace", "replaces"}, bad, required="workspace")
        passes = _slot_refs(raw, "stage2_passes", {"workspace", "pass", "pipeline"}, bad)
    for i, item in enumerate(passes):
        if ("pipeline" in item) == ("workspace" in item):
            bad(f"stage2_passes[{i}]", 'give either {"pipeline": "<registered pass>"} or {"workspace": "<slot>"}')
    for i, item in enumerate(bindings):
        if item.get("semantic_id") is not None and not _SEMANTIC.fullmatch(str(item["semantic_id"])):
            bad(f"kernel_bindings[{i}].semantic_id", "invalid semantic_id")
    if raw.get("provenance") is not None and not isinstance(raw["provenance"], dict):
        bad("provenance", "expected an object")

    if issues:
        raise DecisionError(issues)
    return Decision(root=root, raw=raw, s1=s1, s1_sha256=s1_sha, target=target, collective_domain=domain,
                    placement=placement, profile=profile, evk_content_ids=evk, options=options,
                    kernel_bindings=tuple(bindings), kernel_overrides=tuple(overrides), stage2_passes=tuple(passes))


def _slot_refs(raw: dict, key: str, allowed: set, bad, required: str | None = None) -> list:
    """A list of small objects naming slot workspaces (or, for passes, registered pipelines)."""
    value = raw.get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        bad(key, "expected a list")
        return []
    out = []
    for i, item in enumerate(value):
        field = f"{key}[{i}]"
        if not isinstance(item, dict) or not item or set(item) - allowed or (required and required not in item):
            need = f" (needs {required!r})" if required else ""
            bad(field, f"expected an object with keys from {sorted(allowed)}{need}")
            continue
        if "workspace" in item and (not isinstance(item["workspace"], str) or not _SLOT_NAME.fullmatch(item["workspace"])):
            bad(f"{field}.workspace", "expected a slot workspace name")
            continue
        if "pipeline" in item and (not isinstance(item["pipeline"], str) or not item["pipeline"].strip()):
            bad(f"{field}.pipeline", "expected an MLIR pass pipeline string")
            continue
        out.append(dict(item))
    return out


def _check_target(spec, root: Path, bad):
    if spec == "cpu":
        return "cpu"
    if isinstance(spec, str) and spec:
        path = resolve_path(spec, root)
        if not path.is_file():
            bad("target", f"file not found: {path}")
            return None
        return path
    if isinstance(spec, dict):
        problems = target_spec_problems(spec)
        for field, message in problems:
            bad(f"target.{field}" if field else "target", message)
        if problems:
            return None
        base = resolve_path(spec["base"], root)
        if not base.is_file():
            bad("target.base", f"file not found: {base}")
            return None
        return dict(spec, base=base)
    bad("target", '"cpu", a target TOML path, or {"base", "gpus", "transport", "domain"}')
    return None


def target_spec_problems(spec: dict) -> list[tuple[str, str]]:
    """Shape checks for a target derivation spec; the TOML itself is checked by hefra."""
    problems = []
    for key in spec:
        if key not in TARGET_SPEC_KEYS:
            problems.append((key, f"unknown key; allowed: {', '.join(TARGET_SPEC_KEYS)}"))
    if not isinstance(spec.get("base"), (str, Path)) or not str(spec.get("base")):
        problems.append(("base", "expected the path of a full-machine target TOML"))
    gpus = spec.get("gpus")
    if (not isinstance(gpus, list) or not gpus or not all(isinstance(g, str) and g for g in gpus)
            or len(set(gpus)) != len(gpus)):
        problems.append(("gpus", "expected a non-empty list of distinct device ids, in rank order"))
    transport = spec.get("transport")
    if isinstance(gpus, list) and len(gpus) > 1:
        if not isinstance(transport, str) or not transport:
            problems.append(("transport", "required for two or more GPUs, e.g. \"p2p\" or \"host_staged\""))
    elif transport is not None:
        problems.append(("transport", "only applies to two or more GPUs"))
    domain = spec.get("domain", "gpu_mesh")
    if not isinstance(domain, str) or not domain:
        problems.append(("domain", "expected a domain id"))
    return problems


def _option_problem(key, value):
    if key == "residue_format":
        return None if value in RESIDUE_FORMATS else f"expected one of {RESIDUE_FORMATS}"
    if key == "encode_route":
        return None if value in ENCODE_ROUTES else f"expected one of {ENCODE_ROUTES}"
    if key == "schedule_policy":
        from hefra.stage2._schedule_policy import validate_policy
        if value is None:
            return "omit schedule_policy to use the default scheduler"
        try:
            validate_policy(value)
        except ValueError as exc:
            return str(exc)
        return None
    if key == "parameter_residency":
        return None if value in ("resident", "auto", "streaming") else "expected resident, auto or streaming"
    if key == "param_copy_queue":
        return None if value is None or type(value) is int and 0 <= value < 3 else "expected queue 0..2 or null"
    if key in ("num_slots", "slot_bytes", "parameter_budget_bytes"):
        ok = value is None or (type(value) is int and value >= 1)
        return None if ok else "expected a positive integer or null"
    if key in ("async_queues", "pack_slabs"):
        return None if value is None or type(value) is bool else "expected true, false or null"
    if key == "fuse_pointwise_nvptx":
        return None if type(value) is bool else "expected true or false"
    if key == "backend":
        return None if value in (None, "cpu", "cuda") else 'expected "cpu", "cuda" or null'
    if key == "device":
        return None if value is None or (isinstance(value, str) and value) else "expected a device id or null"
    return "unknown option"
