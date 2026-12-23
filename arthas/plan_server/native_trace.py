"""Independent CUPTI diagnostics. Never use a traced Invoke as a timing sample."""
from collections import defaultdict
import json
import struct

from .decision import file_sha256


def _duration(intervals):
    return sum(b-a for a, b in intervals)


def summarize_trace(data, plan, labels=None):
    from hefra._native.profile_report import intersection, merge, summarize

    def events(prefix):
        return (e for lane in data["lanes"] if lane["name"].startswith(prefix) for e in lane["events"])

    def intervals(rows):
        return merge((e["t"], e["t"]+e["d"]) for e in rows)

    invoke, = (e for e in events("00 Session") if e["name"] == "Invoke")
    attrs = invoke["args"]
    if (attrs.get("invocation") != "2" or attrs.get("cupti") != "1" or attrs.get("gpu_error")
            or attrs.get("status") != "0" or data["incomplete"]
            or any(attrs.get(k) != "0" for k in ("runtime_dropped", "gpu_dropped", "gpu_unattributed"))):
        raise ValueError("incomplete Invoke, CUPTI coverage or runtime error")
    summarize(data)
    ranks = plan["cuda_plan"]["launches_per_rank"]
    if not data["counts"]["kernel"] or data["unknown"]:
        raise ValueError("missing kernel activities or unknown device events")
    duration = invoke["d"]
    window = [(invoke["t"], invoke["t"]+duration)]
    active = intersection(window, merge([*data["copy"], *data["kernel"]]))
    stages, per_rank, sites = defaultdict(list), defaultdict(list), set()
    unassigned = []
    for event in events("30 GPU "):
        if event["args"].get("kind") != "kernel":
            continue
        args = event["args"]
        if args.get("purpose") == "Dispatch" and "site" in args and "rank" in args:
            site, rank = int(args["site"]), int(args["rank"])
            if not 0 <= rank < len(ranks) or site in sites:
                raise ValueError(f"unexpected dispatch rank or repeated site {rank}/{site}")
            per_rank[rank].append(event)
            sites.add(site)
            if labels and site in labels:
                stages[labels[site]].append(event)
                continue
        unassigned.append(event)
    if [len(per_rank[r]) for r in range(len(ranks))] != ranks:
        raise ValueError("trace rank coverage differs from the actual dispatch plan")
    if labels and sites != set(labels):
        raise ValueError("unmatched HDS inference sites")
    loads = intervals(e for e in events("30 GPU ") if e["args"].get("kind") == "copy"
                      and "parameter" in e["args"])
    return dict(status="complete" if labels else "unclassified", invocation_ns=duration,
                kernel_ns=_duration(data["kernel"]), copy_ns=_duration(data["copy"]),
                copy_kernel_overlap_ns=_duration(data["overlap"]), parameter_read_ns=data["readNs"],
                parameter_copy_ns=_duration(loads), parameter_copy_kernel_overlap_ns=_duration(intersection(loads, data["kernel"])),
                host_wait_ns=_duration(intervals(events("02 Host waits"))),
                stream_wait_api_ns=_duration(intervals(events("24 Stream waits"))),
                communication_submit_ns=_duration(intervals(events("40 Transfers Comm"))),
                no_gpu_activity_ns=duration-_duration(active), unassigned_kernels=len(unassigned),
                unassigned_kernel_ns=_duration(intervals(unassigned)),
                ranks=[dict(rank=i, dispatches=len(per_rank[i]), kernel_ns=_duration(intervals(per_rank[i])),
                            last_dispatch_end_ns=max((e["t"]+e["d"]-invoke["t"] for e in per_rank[i]), default=None))
                       for i in range(len(ranks))],
                stages=[dict(phase=k[0], number=k[1], rank=0, kernels=len(v), kernel_ns=_duration(intervals(v)))
                        for k, v in stages.items()])


def analyze(trace, bundle, plan):
    """Keep the raw trace on its host. Unsupported attribution never becomes an estimated phase."""
    from hefra._native.profile_trace import read_trace
    from benchmarks.resnet20_native import full_trace

    info = dict(file=str(trace), bundle_sha256=plan["bundle_sha256"])
    if not trace.is_file():
        return dict(info, status="unavailable", reason="runtime produced no trace")
    info["sha256"] = file_sha256(trace)
    labels = None
    errors = (AssertionError, IndexError, KeyError, OSError, ValueError, TypeError, struct.error)
    try:
        if len(plan["cuda_plan"]["launches_per_rank"]) == 1:
            physical = full_trace._plan(bundle, dynamic=True)
            if physical.digest != plan["bundle_sha256"]:
                raise ValueError("trace bundle changed")
            labels = full_trace.classify(physical, numbered=True)
            del physical
        else:
            info["attribution"] = "multi-rank dispatches have no verified single-rank phase map"
    except errors as exc:
        info["attribution"] = str(exc)
    try:
        info.update(summarize_trace(read_trace(trace), plan, labels))
        tasks = bundle.parent / "schedule/tasks.jsonl"
        if labels and tasks.is_file():
            path = trace.with_suffix(".tasks.jsonl")
            with tasks.open() as src, path.open("w") as dst:
                for line in src:
                    task = json.loads(line)
                    if task["kind"] == "dispatch":
                        task["stages"] = list(dict.fromkeys(labels[j] for j in
                                              range(task["first"], task["first"]+task["count"])))
                    dst.write(json.dumps(task)+"\n")
            info["annotated_tasks"] = str(path)
    except errors as exc:
        info.update(status="incomplete", reason=str(exc))
    return info
