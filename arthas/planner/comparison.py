"""Summarize paired A800 runs. Keep trial screening and initialization out of steady statistics."""
import csv
from statistics import median

from .native_search import require, save
from .pipeline import read


def summarize(state, out):
    pairs = state.confirmation["1"]
    require(state.stop_reason == "compared" and len(pairs) == state.confirm_rounds, "incomplete paired comparison")
    rows, identities, summary = [], {}, {}
    for index, label in enumerate(("single", "dual")):
        trial = state.trials[index]
        runs = read(out / "trials" / f"{index:03d}.json")["runs"]
        for pair in pairs:
            n = pair["round"]
            group = [r for r in runs if r["role"] == f"pair_1_{n}"]
            require([r["seed"] for r in group] == [17, 23], "incomplete seed coverage")
            samples = []
            for run in group:
                m = run["measure"]
                require(m["passed"] and not m["screen"] and not m["diagnostic"] and len(m["sessions"]) == 3
                        and m["uuids"] == trial.uuids, "unverified session group")
                for s in m["sessions"]:
                    key = run["seed"], s["image_seed"]
                    binding = (s["input_sha256"], s["nonce"], s["output_sha256"])
                    require(identities.setdefault(key, binding) == binding and s["repeats_bit_exact"]
                            and (not index or s["reference_matched_words"] == 262144), "mismatched input or result")
                    times = s["steady_end_to_end_samples_ms"]
                    samples.extend(times)
                    for j, (exec_ms, e2e) in enumerate(zip(s["steady_samples_ms"], times, strict=True), 1):
                        rows.append(dict(gpus=index+1, round=n, position=pair["order"].index(index)+1,
                                         seed=key[0], image=key[1], steady=j, exec_ms=exec_ms, e2e_ms=e2e,
                                         initialization_ms=s["initialization_ms"], first_e2e_ms=s["first_end_to_end_ms"],
                                         reserved_vram_bytes=s["reserved_vram_bytes"], max_complex=s["max_complex"],
                                         tail=s["tail"], input_sha256=binding[0], output_sha256=binding[2],
                                         decision_digest=m["digest"], **s["steady_bytes"]))
            metric = "candidate_ms" if index else "baseline_ms"
            require(len(samples) == 18 and median(samples) == pair[metric], "paired median mismatch")
        group = [r for r in rows if r["gpus"] == index + 1]
        require(len(identities) == 6 and group, "incomplete validation inputs")
        summary[label] = dict(gpus=trial.candidate["gpus"], uuids=trial.uuids, steady_count=len(group),
                              screening_ms=trial.score_ms, screening_samples_ms=trial.samples_ms,
                              steady_bytes=trial.traffic_bytes,
                              initialization_plus_first_ms=median(r["initialization_ms"] + r["first_e2e_ms"]
                                                                  for r in group if r["steady"] == 1),
                              **{k: median(r[k] for r in group) for k in ("e2e_ms", "exec_ms", "first_e2e_ms",
                                                                         "initialization_ms")},
                              **{k: max(r[k] for r in group) for k in ("reserved_vram_bytes", "max_complex", "tail")})
    one, two = summary["single"]["e2e_ms"], summary["dual"]["e2e_ms"]
    summary.update(rounds=pairs, speedup=one/two, relative_latency_change=two/one-1,
                   verified_input_count=len(identities), matched_words_per_input=262144, model_calls=0)
    with (out / "samples.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(out / "comparison.json", summary)
    return summary
