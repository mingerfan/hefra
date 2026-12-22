"""Slot workspaces: the only place Arthas writes code (design doc section 6.4).

A workspace ``<plan workspace>/slots/<name>/`` holds

- ``workspace.json``: the slot id, the hefra revision it was opened on;
- ``src/``: the files Arthas writes; they map one to one onto ``arthas/<name>/``
  in the hefra checkout (the opt-in layer), and nothing else may be written;
- ``build/<key>/``: audited outputs and ``build.json``;
- ``verify/`` and ``propose/``: evidence.

CUDA slots (device-only, external, override) build offline with nvcc exactly as
hefra builds its own static library (``HEFRA_NVCC``/``HEFRA_PTXAS``) and pass
hefra's own sidecar and CUBIN audit. C++ slots (passes, host functions) are
staged into ``arthas/<name>/`` while hefra's launcher builds them with
``--extra-ext arthas/<name>``, which runs hefra's source hygiene and nm audit.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import time

from .decision import HEFRA_ROOT, canonical_json, file_sha256, text_sha256
from .slots import CPP_KINDS, CUDA_KINDS, NAME, find, template

MAX_FILE = 1 << 20
STAGE_MARKER = ".arthas-stage.json"  # who staged arthas/<name>/ and what was copied
_SUFFIXES = {
    "cuda_kernel": (".cu", ".cuh", ".meta.json", "slot.json", ".md"),
    "external_kernel": (".cu", ".cuh", ".meta.json", "slot.json", ".md"),
    "kernel_override": (".cu", ".cuh", ".meta.json", "slot.json", ".md"),
    "mlir_pass": (".cpp", ".h", "hefra_ext.py", "slot.json", ".md"),
    "host_function": (".cpp", ".h", "hefra_ext.py", "slot.json", ".md"),
}
_INCLUDE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', re.M)
# System headers a CUDA slot may include; everything else must be a local file.
_CUDA_SYSTEM = {"stdint.h", "stddef.h", "cstdint", "cstddef", "cuda_runtime.h", "cuda.h", "cuda_fp16.h"}


class SlotError(ValueError):
    """A refusal with the stage it belongs to: workspace, build or verify."""

    def __init__(self, stage: str, message: str, field: str | None = None):
        super().__init__(message)
        self.stage, self.field = stage, field


@dataclass
class Workspace:
    root: Path
    name: str
    slot: dict
    record: dict

    @property
    def src(self) -> Path:
        return self.root / "src"

    @property
    def kind(self) -> str:
        return self.slot["kind"]

    def files(self) -> dict:
        out = {}
        for path in sorted(self.src.rglob("*")):
            if path.is_file():
                out[path.relative_to(self.src).as_posix()] = {"bytes": path.stat().st_size,
                                                             "sha256": file_sha256(path)}
        return out

    def config(self) -> dict:
        path = self.src / "slot.json"
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SlotError("workspace", f"slot.json is not JSON: {exc}", "slot.json") from None
        if not isinstance(data, dict):
            raise SlotError("workspace", "slot.json must be an object", "slot.json")
        return data

    def source_digest(self) -> str:
        return text_sha256(canonical_json({k: v["sha256"] for k, v in self.files().items()}))

    def summary(self) -> dict:
        builds = {}
        for record in sorted((self.root / "build").glob("*/build.json")):
            data = json.loads(record.read_text(encoding="utf-8"))
            builds[record.parent.name] = {k: data.get(k) for k in ("ok", "sm", "context_id", "source_digest",
                                                                   "cubin_sha256", "entries", "seconds")}
        return {"name": self.name, "slot": self.slot["id"], "kind": self.kind, "path": str(self.root),
                "hefra_path": f"arthas/{self.name}/", "opened": self.record.get("opened"),
                "hefra_commit": self.record.get("hefra_commit"), "files": self.files(),
                "source_digest": self.source_digest(), "builds": builds}


def _check_name(name: str) -> None:
    if not isinstance(name, str) or not NAME.fullmatch(name) or name in {"plan_server", "planner"}:
        raise SlotError("arguments", f"expected a non-reserved slot name matching {NAME.pattern}", "name")


def _root(workspace: Path, name: str) -> Path:
    _check_name(name)
    return workspace / "slots" / name


def open_workspace(workspace: Path, name: str, slot_id: str, revision: dict, *, reset: bool = False) -> Workspace:
    root = _root(workspace, name)
    slot = find(slot_id, revision.get("commit"))
    if slot is None:
        raise SlotError("arguments", f"unknown slot {slot_id!r}; call list_slots", "slot")
    if slot.get("status") == "proposed":
        raise SlotError("workspace", f"slot {slot_id} is only proposed in this hefra build", "slot")
    record_path = root / "workspace.json"
    if record_path.is_file() and not reset:
        existing = load(workspace, name)
        if existing.slot["id"] != slot_id:
            raise SlotError("workspace", f"workspace {name} already holds slot {existing.slot['id']}; pass reset", "name")
        return existing
    if root.exists():
        shutil.rmtree(root)
    (root / "src").mkdir(parents=True)
    for rel, text in template(slot, name).items():
        (root / "src" / rel).write_text(text, encoding="utf-8")
    record = {"name": name, "slot": slot_id, "kind": slot["kind"], "opened": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "hefra_commit": revision.get("commit"), "template_digest": None}
    ws = Workspace(root, name, slot, record)
    record["template_digest"] = ws.source_digest()
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return ws


def load(workspace: Path, name: str) -> Workspace:
    root = _root(workspace, name)
    record_path = root / "workspace.json"
    if not record_path.is_file():
        raise SlotError("arguments", f"no workspace {name!r}; call open_workspace", "name")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    slot = find(record["slot"]) or {"id": record["slot"], "kind": record["kind"]}
    return Workspace(root, name, slot, record)


def write_source(ws: Workspace, path: str, content: str) -> dict:
    """Write one file under ``src/``; the same rules as ``ExtensionSpec`` paths, per slot kind."""
    if not isinstance(path, str) or not path or "\\" in path or "\n" in path:
        raise SlotError("workspace", f"invalid path {path!r}", "path")
    pure = PurePosixPath(path)
    if pure.is_absolute() or any(p in ("", ".", "..") for p in path.split("/")) or len(pure.parts) > 3:
        raise SlotError("workspace", f"path must stay inside arthas/{ws.name}/: {path!r}", "path")
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", p) for p in pure.parts):
        raise SlotError("workspace", f"invalid characters in {path!r}", "path")
    allowed = _SUFFIXES[ws.kind]
    if not any(path == s or path.endswith(s) for s in allowed):
        raise SlotError("workspace", f"{ws.slot['id']} accepts {list(allowed)}, not {path!r}", "path")
    if not isinstance(content, str) or len(content.encode("utf-8")) > MAX_FILE:
        raise SlotError("workspace", f"content must be text up to {MAX_FILE} bytes", "content")
    target = ws.src / pure
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return {"path": path, "bytes": target.stat().st_size, "sha256": file_sha256(target),
            "source_digest": ws.source_digest()}


# --------------------------------------------------------------------------- build

def _tail(text: str, lines: int = 40) -> str:
    return "\n".join(text.strip().splitlines()[-lines:])


def _check_cuda_includes(ws: Workspace, generated: set) -> None:
    for path in sorted(ws.src.rglob("*")):
        if path.suffix not in (".cu", ".cuh"):
            continue
        for bracket, name in _INCLUDE.findall(path.read_text(encoding="utf-8")):
            if bracket == "<":
                if name not in _CUDA_SYSTEM:
                    raise SlotError("build", f"{path.name}: system header <{name}> is not allowed; "
                                    f"allowed: {sorted(_CUDA_SYSTEM)}")
                continue
            parts = name.split("/")
            if name.startswith("/") or ".." in parts:
                raise SlotError("build", f"{path.name}: include {name!r} leaves the slot directory")
            if name not in generated and not (path.parent / name).is_file():
                raise SlotError("build", f"{path.name}: include {name!r} not found in the slot")


def _toolchain(sm: int):
    """nvcc (+ optional HEFRA_PTXAS) argv builders, as in hefra.stage2.native._static_cuda."""
    nvcc = shutil.which(os.environ.get("HEFRA_NVCC", "nvcc"))
    if nvcc is None:
        raise SlotError("environment", "CUDA slot builds need nvcc (or HEFRA_NVCC)")
    ptxas = os.environ.get("HEFRA_PTXAS")
    if ptxas:
        ptxas = shutil.which(ptxas)
        if not ptxas:
            raise SlotError("environment", "HEFRA_PTXAS assembler not found")
    tools = [nvcc] + ([ptxas] if ptxas else [])
    versions = [(str(Path(t).resolve()), subprocess.run([t, "--version"], capture_output=True, text=True).stdout)
                for t in tools]
    return nvcc, ptxas, versions


def primes_header(primes: list[int]) -> str:
    rows = ",\n  ".join(f"{q}ULL" for q in primes)
    return ("// Generated by plan_server build: the workload's working prime universe, in basis order.\n"
            "#pragma once\n#include <stdint.h>\n"
            f"#define ARTHAS_PRIME_COUNT {len(primes)}\n"
            f"__constant__ uint64_t arthas_primes[{len(primes)}] = {{\n  {rows}\n}};\n")


def build_cuda(ws: Workspace, sm: int, context: dict | None) -> dict:
    """Compile every .cu with a sidecar, audit it with hefra; return the build record."""
    from hefra._native.cuda_image import audit_cuda_cubin, validate_cuda_sidecar
    config = ws.config()
    header = config.get("primes_header")
    generated = {}
    if header:
        if context is None:
            raise SlotError("build", f"{ws.slot['id']}: this kernel includes {header}; pass a workload so the build "
                            "can write its prime catalogue", "workload")
        generated[header] = primes_header(context["working_primes"])
    _check_cuda_includes(ws, set(generated))
    sources = sorted(p for p in ws.src.rglob("*.cu"))
    if not sources:
        raise SlotError("build", "no .cu file in the workspace")
    nvcc, ptxas, versions = _toolchain(sm)
    key = text_sha256(canonical_json({"sm": sm, "src": ws.source_digest(), "gen": generated,
                                      "tools": versions}))[:16]
    out = ws.root / "build" / f"sm{sm}-{key}"
    record_path = out / "build.json"
    if record_path.is_file():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record.get("ok") and all(Path(i["cubin"]).is_file() for i in record["images"]):
            return dict(record, cached=True)
    if out.exists():
        shutil.rmtree(out)
    gen = out / "gen"
    gen.mkdir(parents=True)
    for name, text in generated.items():
        (gen / name).write_text(text, encoding="utf-8")
    started = time.monotonic()
    images, log = [], []
    for source in sources:
        rel = source.relative_to(ws.src).as_posix()
        sidecar = source.with_name(source.name[:-3] + ".meta.json")
        if not sidecar.is_file():
            raise SlotError("build", f"{rel}: missing sidecar {sidecar.name} (schema v1)")
        try:
            declared = validate_cuda_sidecar(sidecar, expected_source=source.name)["kernels"]
        except ValueError as exc:
            raise SlotError("build", f"{sidecar.name}: {exc}") from None
        cubin = out / (source.name + ".cubin")
        includes = ["-I", str(source.parent), "-I", str(gen), "-I", str(HEFRA_ROOT / "include")]
        if ptxas:
            ptx = out / (source.name + ".ptx")
            steps = [[nvcc, "--ptx", f"-arch=compute_{sm}", "-O3", *includes, str(source), "-o", str(ptx)],
                     [ptxas, f"-arch=sm_{sm}", "-O3", str(ptx), "-o", str(cubin)]]
        else:
            steps = [[nvcc, "--cubin", f"-arch=sm_{sm}", "-O3", *includes, str(source), "-o", str(cubin)]]
        for argv in steps:
            done = subprocess.run(argv, capture_output=True, text=True)
            log.append({"argv": argv, "returncode": done.returncode, "stderr": _tail(done.stderr, 20)})
            if done.returncode:
                raise SlotError("build", f"{rel}: {Path(argv[0]).name} failed:\n{_tail(done.stderr)}")
        shutil.copyfile(sidecar, out / sidecar.name)
        errors = audit_cuda_cubin(cubin, sm, out / sidecar.name, expected_source=source.name)
        if errors:
            raise SlotError("build", f"{rel}: hefra CUBIN audit failed: {'; '.join(errors)}")
        images.append({"source": rel, "cubin": str(cubin), "sidecar": str(out / sidecar.name),
                       "cubin_sha256": file_sha256(cubin), "entries": [k["entry_name"] for k in declared]})
    record = {"ok": True, "slot": ws.slot["id"], "sm": sm, "source_digest": ws.source_digest(),
              "context_id": None if not header else context.get("context_id"),
              "context": context if header else None, "generated": sorted(generated),
              "images": images, "entries": [e for i in images for e in i["entries"]],
              "cubin_sha256": images[0]["cubin_sha256"] if len(images) == 1 else None,
              "toolchain": [v[0] for v in versions], "log": log, "seconds": round(time.monotonic() - started, 3)}
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return dict(record, cached=False)


def _staged_files(dest: Path) -> dict:
    return {p.relative_to(dest).as_posix(): file_sha256(p) for p in sorted(dest.rglob("*"))
            if not p.is_dir() and p.name != STAGE_MARKER and "__pycache__" not in p.parts}


def _check_staged(ws: Workspace, dest: Path) -> None:
    """Refuse unless ``dest`` holds nothing but what this workspace staged there itself."""
    try:
        marker = json.loads((dest / STAGE_MARKER).read_text(encoding="utf-8"))
        owner, files = marker["workspace"], marker["files"]
    except (OSError, ValueError, KeyError, TypeError):
        owner, files = None, {}
    if owner != str(ws.root):
        raise SlotError("build", f"{dest} already exists and was not staged by this workspace "
                        f"(staged by: {owner or 'nobody, it may be hand-written'}); move it away, wait for that "
                        "build, or use another slot name", "name")
    changed = sorted(rel for rel, digest in _staged_files(dest).items() if files.get(rel) != digest)
    if changed:
        raise SlotError("build", f"{dest} changed since this workspace staged it ({', '.join(changed)}); "
                        "save those files elsewhere and remove the directory", "name")


def _stage(ws: Workspace, dest: Path) -> None:
    """Create ``dest`` (never reuse one) and copy ``src/`` into it; slot.json and notes stay behind."""
    try:
        dest.mkdir()  # atomic: of two concurrent builds only one creates the directory
    except FileExistsError:
        _check_staged(ws, dest)  # raises unless it appeared from this same workspace
        raise SlotError("build", f"{dest} is in use by another build of this workspace", "name") from None
    sources = {p.relative_to(ws.src).as_posix(): p for p in sorted(ws.src.rglob("*"))
               if p.is_file() and p.name != "slot.json" and not p.name.endswith(".md")}
    marker = {"workspace": str(ws.root), "files": {rel: file_sha256(p) for rel, p in sources.items()}}
    (dest / STAGE_MARKER).write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
    for rel, path in sources.items():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)


@contextmanager
def staged_in_hefra(ws: Workspace):
    """Hold ``src/`` at ``arthas/<name>/`` in the hefra checkout (the opt-in layer) for one build.

    hefra only builds extensions found in its own checkout, so the copy cannot
    live elsewhere. The directory is created for this build and removed after it.
    One that already exists is replaced only if it is this workspace's own copy,
    left by an interrupted build and unchanged since; anything else is refused.
    """
    _check_name(ws.name)  # Also protect against stale workspaces created before a name was reserved.
    dest = HEFRA_ROOT / "arthas" / ws.name
    if dest.is_symlink():
        raise SlotError("build", f"{dest} must not be a symlink")
    if dest.exists():
        _check_staged(ws, dest)
        shutil.rmtree(dest)
    _stage(ws, dest)
    try:
        yield dest
    finally:
        try:
            _check_staged(ws, dest)
        except SlotError as exc:  # somebody edited it meanwhile: keep their files, the next build says why it stops
            print(f"kept {dest}: {exc}", file=sys.stderr)
        else:
            shutil.rmtree(dest)


def build_cpp(ws: Workspace, timeout: float = 3600.0) -> dict:
    """``hefra --extra-ext arthas/<name> --build-only``: hefra's own hygiene, nm audit and pass prefix."""
    argv = [sys.executable, "-m", "hefra", "--extra-ext", f"arthas/{ws.name}", "--build-only"]
    digest = ws.source_digest()
    started = time.monotonic()
    with staged_in_hefra(ws):
        done = subprocess.run(argv, cwd=HEFRA_ROOT, capture_output=True, text=True, timeout=timeout)
    out = ws.root / "build" / "cpp"
    out.mkdir(parents=True, exist_ok=True)
    (out / "build.log").write_text(done.stdout + "\n--- stderr ---\n" + done.stderr, encoding="utf-8")
    if done.returncode:
        raise SlotError("build", f"hefra build of arthas/{ws.name} failed:\n{_tail(done.stdout + done.stderr)}")
    config = ws.config()
    record = {"ok": True, "slot": ws.slot["id"], "sm": None, "source_digest": digest,
              "argv": argv, "passes": config.get("passes", []), "host_functions": config.get("host_functions", []),
              "seconds": round(time.monotonic() - started, 3), "log": str(out / "build.log")}
    (out / "build.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return dict(record, cached=False)


def latest_build(ws: Workspace, sm: int | None = None, context_id: str | None = None) -> dict:
    """The newest successful build of the current sources (for this SM and prime catalogue)."""
    digest = ws.source_digest()
    best = None
    for record_path in (ws.root / "build").glob("*/build.json"):
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if not record.get("ok") or record.get("source_digest") != digest:
            continue
        if sm is not None and record.get("sm") not in (None, sm):
            continue
        if context_id is not None and record.get("context_id") not in (None, context_id):
            continue
        if best is None or record_path.stat().st_mtime > best[0]:
            best = (record_path.stat().st_mtime, record)
    if best is None:
        where = f" for sm{sm}" if sm else ""
        raise SlotError("build", f"workspace {ws.name} has no successful build of its current sources{where}; "
                        "call build first", "workspace")
    return best[1]


def propose(ws: Workspace, evidence: dict) -> dict:
    """A reviewable bundle: the files as a diff against the template, the builds and the evidence."""
    out = ws.root / "propose"
    if out.exists():
        shutil.rmtree(out)
    (out / "arthas" / ws.name).mkdir(parents=True)
    template_files = template(ws.slot, ws.name)
    diffs = []
    import difflib
    for rel in sorted(set(template_files) | set(ws.files())):
        new = (ws.src / rel).read_text(encoding="utf-8") if (ws.src / rel).is_file() else ""
        old = template_files.get(rel, "")
        if (ws.src / rel).is_file():
            # slot.json and notes are Arthas-side metadata, not hefra sources (as in staged_in_hefra).
            meta = rel == "slot.json" or rel.endswith(".md")
            target = out / rel if meta else out / "arthas" / ws.name / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(new, encoding="utf-8")
        if new != old:
            diffs.extend(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                              f"template/arthas/{ws.name}/{rel}", f"b/arthas/{ws.name}/{rel}"))
    (out / "changes-vs-template.diff").write_text("".join(diffs), encoding="utf-8")
    record = {"workspace": ws.summary(), "evidence": evidence,
              "merge_gate": f"python scripts/check_merge_gate.py --role arthas --target {ws.name} "
                            f"--changed-file arthas/{ws.name}/<file> ...",
              "review": "level 1 (Arthas automatic) -> level 2 needs a person to hoist into extensions/"}
    (out / "PROPOSAL.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"path": str(out), "files": sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()),
            "diff_lines": len(diffs), "evidence_keys": sorted(evidence)}
