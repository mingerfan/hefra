"""Build A800 measurement tables from local round summaries and runner JSON."""

import argparse
from collections import Counter
import json
from pathlib import Path


DEFAULT_DIRS = [Path("/tmp") / name / "a800_evidence" for name in
                ("hefra-p1c", "hefra-p2a", "hefra-p2b-n15", "hefra-r3")]
DEFAULT_DIRS.append(Path(__file__).resolve().parents[1] / "results" / "ling_router" / "a800")

# These three batch drivers explicitly assign ok = all_original_ckks_tol_pass
# and exec_ms_median = steady_exec_ms_median. Never infer pass from a generic ok.
BATCH = {"p1c_a800_summary.json", "p2a_a800_summary.json", "p2b_n15_a800_summary.json"}
HEADERS = ("Model", "Family", "Mode", "N", "Depth", "Security", "Online ms", "VRAM GiB",
           "Max abs err", "CKKS pass", "Zero leaks", "Job", "Status")
BASE_HEADERS = ("Baseline", "Model / shape", "Batch", "N / depth", "Security", "Hardware",
                "Online ms", "VRAM GiB", "Accuracy rule", "Source")
BASELINES = ("Orion", "DaCapo", "Hefra manual", "COPSE", "SilentWood", "Mazzone'25", "CryptoGCN", "FESC")
NA = "--"


def _family(name):
    name = name.lower()
    for token, family in (("linked_hybrid", "MLA"), ("mla", "MLA"), ("original_lanes", "MoE layer"),
                          ("ling", "MoE router"), ("moe_rank", "MoE router"), ("moe", "MoE"),
                          ("forest", "Tree"), ("gbdt", "Tree"), ("gnn", "GNN"), ("ssm", "SSM"),
                          ("kda", "KDA"), ("bert", "BERT"), ("resnet", "ResNet"),
                          ("mobilenet", "MobileNet"), ("wide_and_deep", "Wide and deep"),
                          ("swiglu", "SwiGLU"), ("geglu", "GEGLU"), ("mlp", "MLP")):
        if token in name:
            return family
    return NA


def _first(data, *keys):
    return next((data[k] for k in keys if data.get(k) is not None), None)


def _number(x, fmt):
    return format(x, fmt) if type(x) in (int, float) else NA


def _row(case, source, *, runner=False):
    name = str(_first(case, "model", "name", "export_dir") or source.stem)
    name = Path(name).name
    mode = _first(case, "mode_label", "parameter_residency") or NA
    online = case.get("steady_exec_ms_median")
    if online is None and not runner:
        online = case.get("exec_ms_median")
    vram = case.get("reserved_vram_gib")
    vbytes = _first(case, "reserved_vram_bytes", "max_reserved_vram_bytes")
    if vram is None and vbytes is not None:
        vram = vbytes / 2**30
    leak = [case.get(k) for k in ("live_allocations", "current_vram_bytes", "validation_bytes_read")]
    clean = NA if None in leak else ("yes" if all(v == 0 for v in leak) else "no")
    passed = _first(case, "original_ckks_tol_pass", "all_original_ckks_tol_pass")
    error = str(case.get("error") or "")
    if passed is None and source.name in BATCH and not error and online is not None:
        passed = case.get("ok")
    if error:
        passed = None
        message = error.lower()
        if "out_of_memory" in message or "out of memory" in message:
            status = "OOM"
        elif "budget" in message:
            status = "budget"
        else:
            status = "error"
    elif passed is False:
        status = "tolerance"
    else:
        status = "measured" if online is not None else "partial"
    security = case.get("formal_security") or NA
    cells = (name, case.get("family") or _family(name), mode, case.get("ring_degree", NA),
             _first(case, "depth", "max_depth"), security, _number(online, ".3f"), _number(vram, ".3f"),
             _number(case.get("max_abs_err"), ".3e"),
             "1/1" if passed is True else "0/1" if passed is False else NA, clean,
             _first(case, "job", "job_id"), status)
    return tuple(str(v) if v is not None else NA for v in cells)


def _rows(path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, list):
        obj = dict(cases=obj)
    if not isinstance(obj, dict) or obj.get("backend") not in (None, "cuda"):
        return
    if obj.get("gpu") and "a800" not in str(obj["gpu"]).lower():
        return
    if isinstance(obj.get("cases"), list):
        for case in obj["cases"]:
            if isinstance(case, dict) and {"model", "name"} & case.keys():
                if case.get("backend") not in (None, "cuda"):
                    continue
                if {"exec_ms_median", "steady_exec_ms_median", "original_ckks_tol_pass", "error"} & case.keys():
                    yield _row(dict(obj, **case), path)
    elif isinstance(obj.get("functions"), dict) and obj.get("backend") == "cuda":
        for name, fn in obj["functions"].items():
            if isinstance(fn, dict):
                row = dict(obj, **fn)
                row["model"] = name
                yield _row(row, path, runner=True)
    elif ("model" in obj or "name" in obj) and (
            "original_ckks_tol_pass" in obj or "all_original_ckks_tol_pass" in obj):
        yield _row(obj, path)


def _markdown(headers, rows):
    def line(row):
        return "| " + " | ".join(s.replace("|", "\\|").replace("\n", " ") for s in row) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)])


def _escape(text):
    symbols = {c: "\\" + c for c in "_&%$#{}"}
    symbols.update({"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"})
    return "".join(symbols.get(c, c) for c in text)


def _latex(headers, rows):
    def line(row):
        return " & ".join(_escape(cell) for cell in row) + r" \\"
    return "\n".join([r"\begin{longtable}{" + "l" * len(headers) + "}", r"\toprule", line(headers),
                      r"\midrule\endhead", *map(line, rows), r"\bottomrule", r"\end{longtable}"])


def build(out, evidence_dirs=None):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, sources = [], []
    seen = set()
    for d in DEFAULT_DIRS if evidence_dirs is None else map(Path, evidence_dirs):
        paths = [d] if d.is_file() else sorted(d.rglob("*.json"))
        for path in paths:
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            found = list(_rows(path))
            if found:
                rows.extend(found)
                sources.append((path.name, str(len(found)), ", ".join(sorted({r[-2] for r in found}))))
    counts = Counter(r[9] for r in rows)
    done = counts["1/1"] + counts["0/1"]
    rate = f"{counts['1/1']}/{done} ({counts['1/1']/done:.1%})" if done else NA
    summary = (f"Original CKKS pass rate across configurations with reported checks is {rate}. "
               f"{len(rows)-done} of {len(rows)} configurations lack a completed check. "
               f"{sum(r[10] == 'yes' for r in rows)} report all three counters at zero.")
    note = ("Online time is the steady execution median per invocation. VRAM is the reserved amount. "
            "Depth and formal security are reported by the driver. Numerical interval analysis is separate. "
            "CKKS uses the original per-slot tolerance 1e-5 + 1e-4 |ref|. Zero leaks requires zero live "
            "allocations, current VRAM bytes and validation bytes read after close. "
            "Missing measurements are marked --. Budget and OOM rows are excluded from the pass denominator.")
    baseline_note = ("Match the model, batch size, security profile, hardware, timing scope and accuracy rule "
                     "before comparing. Literature measurements and sources are pending.")
    baselines = [(name, *([NA] * (len(BASE_HEADERS)-1))) for name in BASELINES]
    src_headers = ("Evidence file", "Rows", "Jobs")
    md = "\n\n".join(["# A800 measurements", summary, note, _markdown(HEADERS, rows),
                      "## Matched baseline framework", baseline_note, _markdown(BASE_HEADERS, baselines),
                      "## Evidence index", _markdown(src_headers, sources)])
    tex = "\n\n".join([r"% Requires booktabs, longtable and pdflscape", r"\begin{landscape}",
                       r"\section*{A800 measurements}", _escape(summary), _escape(note),
                       r"\begingroup\scriptsize\setlength{\tabcolsep}{2.5pt}", _latex(HEADERS, rows),
                       r"\section*{Matched baseline framework}", _escape(baseline_note),
                       _latex(BASE_HEADERS, baselines), r"\section*{Evidence index}", _latex(src_headers, sources),
                       r"\endgroup", r"\end{landscape}"])
    out.write_text(md + "\n", encoding="utf-8")
    out.with_suffix(".tex").write_text(tex + "\n", encoding="utf-8")
    print(f"{summary}\n{out}\n{out.with_suffix('.tex')}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/tmp/hefra-p3a/paper_tables.md"))
    parser.add_argument("--evidence-dirs", nargs="*", type=Path)
    args = parser.parse_args()
    build(args.out, args.evidence_dirs)
