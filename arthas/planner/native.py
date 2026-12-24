"""Fixed single-A800 B4.7.3 replication. No policy loop, model requests or staged fallback."""
from __future__ import annotations

import csv
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
from time import monotonic

from .client import FAILURE_OF_STAGE, PlanServerError
from .search import Candidate, Trial

ROOT = Path(__file__).resolve().parents[2]
TARGET = "hefra:targets/1x_a800_pcie.toml"
OPTIONS = dict(residue_format="canonical_u32_le", encode_route="coeff", async_queues=True, pack_slabs=True)
FIXED = dict(OPTIONS, backend="cuda", parameter_residency="resident", parameter_budget_bytes=12 << 30)
COLUMNS = ("seed", "image", "phase", "invoke", "workload", "decision_digest", "model_sha256", "params_sha256",
           "uuid", "input_sha256", "output_sha256", "initialization_ms", "exec_ms", "e2e_ms",
           "direct_initialization_ms", "direct_exec_ms", "direct_e2e_ms", "delta_e2e_ms",
           "reserved_vram_bytes", "h2d_bytes", "d2h_bytes", "max_complex", "tail", "top1", "poly_top1", "relu_top1")


def _head(path):
    if not (path / ".git").exists():
        return None
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def workload_binding(w):
    return dict(s1_sha256=w["s1_sha256"], stage1_root_digest=w["stage1_root_digest"], evk_sha256=w["evk_sha256"],
                inputs=[[s["input_sha256"], s["nonce"]] for s in w["samples"]])


def _check_workload(w, env, seed, previous):
    _check(w["seed"] == seed and w["benchmark"] == "resnet20_native" and w["hefra"] == env["hefra"],
           "wrong workload, seed or HEFRA revision")
    _check(w.get("cpu_golden") is False, "expected a GPU-only native workload")
    _check(w["numerical_status"] == "Unknown" and w["boots"] == 18 and w["logits"] == 10
           and w["audit"]["gate1a"]["counts"]["func.call"] == 18 and w["weight_seed"] == 20
           and (w["ring_degree"], w["slots"], w["q"], w["p"], w["input_q"], w["output_q"])
           == (65536, 32768, 43, 11, 25, 2), "unexpected B4.7.3 model or audit")
    _check([s["image_seed"] for s in w["samples"]] == [0, 1, 2], "expected images 0/1/2")
    if previous:
        _check(all(w[k] == previous[k] for k in ("s1", "s1_sha256", "stage1_root_digest"))
               and w["evk_sha256"] != previous["evk_sha256"] and w["id"] != previous["id"],
               "seeds must share the same audited Stage 1 and use distinct key sets")


def _check_compile(w, c, preflight):
    identity = c["identity"]
    _check(c["hefra"] == w["hefra"] and c["workload"] == w["id"] == identity["workload"]
           and identity["s1"] == w["s1_sha256"] and identity["stage1_root_digest"] == w["stage1_root_digest"]
           and identity["files"]["evk_content_ids"] == w["evk_sha256"]
           and identity["files"]["target"] == preflight["sha256"], "compile input identity changed")
    _check(c["research"] and identity["allow_research"] and all(identity["options"][k] == v for k, v in FIXED.items()),
           "unexpected native compile options")
    report = c["stage2_report"]
    vm = report["vm"]
    exports = [f for f in vm["functions"] if f["export"]]
    _check(report["devices"] == ["gpu0"] and not report["replicas"] and report["numerical_status"] == "Unknown"
           and vm["bundle_sha256"] == c["model_sha256"] and len(exports) == 1 and exports[0]["results"] == 1
           and exports[0]["calls"]["hal.upload_rank"] == 1 and exports[0]["calls"]["hal.download_like_rank"] == 1,
           "expected one whole-network CUDA export with one upload and one download")


def _rows(run, env, count):
    w, c, m = run["workload"], run["compile"], run["measure"]
    direct = m["direct"]
    _check(m["passed"] and direct["passed"] and m["compile_cached"] and m["numerical_status"] == "Unknown"
           and m["workload"] == w["id"] and m["digest"] == c["decision_digest"]
           and m["model_sha256"] == c["model_sha256"] and m["params_sha256"] == c["params_sha256"],
           "measurement is not bound to the validated compile")
    _check(m["environment"]["hefra"] == env["hefra"] and m["environment"]["runtime_sha256"] == env["runtime_sha256"]
           and m["uuid"] == direct["uuid"] == env["uuid"]
           and len(m["sessions"]) == len(direct["sessions"]) == count, "GPU, runtime or sample coverage changed")
    differences = [k for k in ("target", "options", "model_sha256", "params_sha256") if m[k] != direct[k]]
    run["differences"] = differences
    for i, (s, d) in enumerate(zip(m["sessions"], direct["sessions"])):
        sample = w["samples"][i]
        for x in (s, d):
            _check(x["image_seed"] == i and x["input_sha256"] == sample["input_sha256"] and x["nonce"] == sample["nonce"]
                   and x["repeats_bit_exact"] and x["invocations_completed"] == 4 and x["steady_parameter_bytes"] == 0
                   and len(x["steady_samples_ms"]) == len(x["steady_end_to_end_samples_ms"]) == 3
                   and 0 <= x["max_complex"] < 1e-3 and 0 <= x["tail"] < 1e-3
                   and len(x["logits_real"]) == len(x["logits_imag"]) == 10, f"invalid session for image {i}")
        _check(d["arthas_matched_words"] == 262144 and s["output_sha256"] == d["output_sha256"],
               f"direct and planner ciphertext mismatch for image {i}")
        for key in ("logits_real", "logits_imag", "poly", "relu", "max_complex", "tail", "top1_actual_poly_relu"):
            if d[key] != s[key]:
                differences.append(f"image {i} {key}")
        def times(x):
            yield x["first_exec_ms"], x["first_end_to_end_ms"]
            yield from zip(x["steady_samples_ms"], x["steady_end_to_end_samples_ms"])

        for j, ((exec_ms, e2e), (direct_exec, direct_e2e)) in enumerate(zip(times(s), times(d))):
            _check(0 < exec_ms < e2e and 0 < direct_exec < direct_e2e and math.isfinite(e2e + direct_e2e),
                   "invalid Invoke time")
            top, poly, relu = s["top1_actual_poly_relu"]
            yield dict(seed=w["seed"], image=i, phase="steady" if j else "first", invoke=j+1, workload=w["id"],
                       decision_digest=c["decision_digest"], model_sha256=c["model_sha256"], params_sha256=c["params_sha256"],
                       uuid=m["uuid"], input_sha256=s["input_sha256"], output_sha256=s["output_sha256"],
                       initialization_ms=s["initialization_ms"], exec_ms=exec_ms, e2e_ms=e2e,
                       direct_initialization_ms=d["initialization_ms"], direct_exec_ms=direct_exec,
                       direct_e2e_ms=direct_e2e, delta_e2e_ms=e2e-direct_e2e, reserved_vram_bytes=s["reserved_vram_bytes"],
                       h2d_bytes=s["steady_bytes"]["h2d_bytes"], d2h_bytes=s["steady_bytes"]["d2h_bytes"],
                       max_complex=s["max_complex"], tail=s["tail"], top1=top, poly_top1=poly, relu_top1=relu)


def _report(record, rows):
    mode = "主样本诊断" if record["primary_only"] else "单卡基线"
    lines = [f"# 原生 ResNet-20 · {mode}", "", f"状态 `{record['status']}`。编译器数值结论保留 `Unknown`，样本校验单列。",
             "", "每张图在同一 Session 内首调一次，再稳态调用三次。E2E 包括上传、执行、同步和末端下载。"
             "执行时间扣除末端下载。初始化、编译、加解密和连接时间均不进入稳态中位数。"
             "本轮仅对照两条 GPU 路径，未运行 CPU Golden，未调用 LLM。", ""]
    if "preflight" in record:
        e = record["preflight"]["environment"]
        lines += [f"HEFRA `{e['hefra']['commit']}`，主机 `{e['host']}`，{e['name']} `{e['uuid']}`。", ""]
    if "summary" in record:
        a = record["summary"]
        lines += [f"两条路径各 {a['sessions']} 个 Session、{a['steady_count']} 次稳态 Invoke。"
                  "同一输入的重复输出逐字一致，两条 GPU 路径每张图的 262,144 个 u32 全部一致。", "",
                  "| 路径 | 稳态执行中位数 (ms) | 稳态 E2E 中位数 (ms) |", "|---|---:|---:|",
                  f"| Arthas 规划器 | {a['exec_ms']:.3f} | {a['e2e_ms']:.3f} |",
                  f"| HEFRA 同机直接运行 | {a['direct_exec_ms']:.3f} | {a['direct_e2e_ms']:.3f} |", "",
                  f"规划器 相对直接运行的 E2E 差值为 {a['delta_e2e_ms']:+.3f} ms。"
                  f"最大复误差 {a['max_complex']:.4g}，尾槽最大模 {a['tail']:.4g}。", ""]
    for r in record["runs"]:
        if "differences" in r:
            diff = "差异涉及 " + ", ".join(r["differences"]) if r["differences"] else "均一致"
            lines.append(f"- 种子 {r['seed']} 的配置、包、参数和数值{diff}。")
    if rows:
        lines += ["", "| 种子 / 图 | 初始化 ms | 首调 E2E ms | 稳态 E2E ms | 同机直接 ms | 最大复误差 | 尾槽 | Top-1 解密 / 多项式 / ReLU |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        for j in range(0, len(rows), 4):
            x, steady = rows[j], rows[j+1:j+4]
            lines.append(f"| {x['seed']} / {x['image']} | {x['initialization_ms']:.2f} | {x['e2e_ms']:.2f} | "
                         f"{median(s['e2e_ms'] for s in steady):.2f} | {median(s['direct_e2e_ms'] for s in steady):.2f} | "
                         f"{x['max_complex']:.3g} | {x['tail']:.3g} | {x['top1']} / {x['poly_top1']} / {x['relu_top1']} |")
    if record.get("errors"):
        lines += ["", "## 未完成的步骤", ""]
        for err in record["errors"]:
            lines.append(f"- `{err['stage']}` `{err.get('field', '')}` {err['message'].splitlines()[-1]}")
        if record["status"] == "transport_unknown":
            lines.append("连接中断。请先核对远端作业和已落盘结果，避免重复提交。")
    return "\n".join(lines) + "\n"


def _save(out, record, rows):
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "baseline.json.tmp"
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(out / "baseline.json")
    with (out / "samples.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (out / "REPORT.md").write_text(_report(record, rows), encoding="utf-8")


def startup_failure(out, launch, exc, primary_only):
    _save(out, dict(status="transport_unknown", launch=launch, runs=[], primary_only=primary_only,
                    errors=[dict(stage="transport", field="initialize", message=str(exc))]), [])


def run_baseline(client, state, out, *, primary_only, launch, say):
    candidate = Candidate.make(["gpu0"], options=OPTIONS, stage="baseline")
    rows = []
    record = dict(benchmark=state.benchmark, primary_only=primary_only, status="running", launch=launch,
                  server=getattr(client, "server_info", {}), planner_commit=_head(ROOT) or os.getenv("HEFRA_COMMIT"),
                  expected_hefra_commit=_head(ROOT) or os.getenv("HEFRA_COMMIT"), cpu_golden=False,
                  model_requests=0, model_seconds=0, runs=[], calls=[])
    started = monotonic()

    def call(name, **args):
        record["step"] = name
        record["pending"] = dict(tool=name, seed=args.get("seed"), workload=args.get("workload"))
        _save(out, record, rows)
        say(f"{name} {args.get('seed', args.get('workload', ''))}".strip())
        start = monotonic()
        envelope = client.call(name, args)
        wall, server = monotonic()-start, envelope.get("server_seconds")
        record["calls"].append(dict(tool=name, wall_seconds=wall, server_seconds=server,
                                    transport_and_serialization_seconds=wall-server if server is not None else None))
        if not envelope["ok"]:
            record["errors"] = envelope["errors"]
            raise ValueError("planner request failed")
        record["pending"] = {}
        return envelope["result"]

    try:
        _check(not state.variant and state.machine == "1x_a800_pcie", "P1 requires the fixed 1x_a800_pcie preset")
        pin = {"first_visible": True} if launch.get("phase") == "full" else {}
        preflight = record["preflight"] = call("describe_target", target=TARGET, benchmark=state.benchmark, **pin)
        env = preflight["environment"]
        _check(env.get("cpu_golden") is False, "server does not confirm GPU-only execution, update plan_server")
        _check(env["sm"] == 80 and "A800" in env["name"] and env["target_sha256"] == preflight["sha256"],
               "target does not match the visible GPU")
        if pin and launch.get("gpu_count"):
            _check(len(env["allocation_uuids"]) == launch["gpu_count"], "unexpected GPU allocation")
        _check(not record["expected_hefra_commit"] or env["hefra"]["commit"] == record["expected_hefra_commit"],
               "local and remote HEFRA commits differ")
        previous = None
        for seed in ((17,) if primary_only else (17, 23)):
            run = {"seed": seed}
            record["runs"].append(run)
            w = run["workload"] = call("prepare_workload", benchmark=state.benchmark, variant={}, seed=seed)
            _check_workload(w, env, seed, previous)
            previous = w
            decision = run["decision"] = {"json": candidate.decision(state.machine, w), "files": {}}
            c = run["compile"] = call("compile", decision=decision)
            _check_compile(w, c, preflight)
            m = run["measure"] = call("measure", decision=decision, workload=w["id"], repeats=3, warmup=1,
                                      tolerance=1e-3, primary_only=primary_only, compare_direct=True, **pin)
            if not m["passed"]:
                record["errors"] = m.get("errors") or [dict(stage="verify", message="native verification failed")]
                raise ValueError("measurement failed")
            rows.extend(list(_rows(run, env, 1 if primary_only else 3)))
            _check(not run["differences"], f"direct comparison differs: {run['differences']}")
        steady = [r for r in rows if r["phase"] == "steady"]
        _check(len(steady) == (3 if primary_only else 18), "incomplete steady sample set")
        for key in ("input_sha256", "output_sha256"):
            _check(len({s[key] for s in steady}) == len(steady)//3, f"reused {key}")
        summary = record["summary"] = {k: median(x[k] for x in steady)
                                       for k in ("exec_ms", "e2e_ms", "direct_exec_ms", "direct_e2e_ms")}
        summary.update(sessions=len(rows)//4, steady_count=len(steady), max_complex=max(x["max_complex"] for x in steady),
                       tail=max(x["tail"] for x in steady), delta_e2e_ms=summary["e2e_ms"]-summary["direct_e2e_ms"])
        record["status"] = "primary_passed" if primary_only else "passed"
        state.workload = {"ids": [r["workload"]["id"] for r in record["runs"]], "s1_sha256": previous["s1_sha256"]}
        state.trials.append(Trial(0, dict(asdict(candidate), key=candidate.key), candidate.label, "baseline",
                                  status="done", passed=True,
                                  median_ms=summary["e2e_ms"], samples_ms=[x["e2e_ms"] for x in steady],
                                  max_abs_error=summary["max_complex"]))
        state.incumbent = state.baseline = 0
        state.confirmation = summary
    except (PlanServerError, KeyError, TypeError, ValueError) as exc:
        stage = {"describe_target": "environment", "prepare_workload": "artifact",
                 "compile": "stage2", "measure": "verify"}.get(record.get("step"), "arguments")
        if isinstance(exc, PlanServerError):
            stage = "transport"
        errors = record.setdefault("errors", [dict(stage=stage, field=record.get("step", "arguments"), message=str(exc))])
        record["status"] = FAILURE_OF_STAGE.get(errors[0]["stage"], "failed")
        say(errors[0]["message"].splitlines()[-1])
    state.stop_reason = record["status"]
    record["wall_seconds"] = monotonic()-started
    _save(out, record, rows)
    return state
