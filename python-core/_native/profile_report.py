#!/usr/bin/env python3
r"""Render a Hefra .pftrace as a self-contained, offline HTML timeline.

python3 scripts/profile_report.py run.pftrace --processor /path/to/trace_processor_shell \
    -o run.html --title 'Hefra · 2× V100'

The legacy script uses Trace Processor; `hefra profile view` also has an offline
reader. Treat the self-contained report as sensitive as its source trace.
"""

import argparse
import csv
import io
import json
from pathlib import Path
import re
import subprocess
import tempfile


# The shell's CSV output does not reliably escape embedded quotes. Hex-encode
# free text, including the JSON object of debug annotations. Keep IDs as text
# in the annotations (queue epochs, for instance, can exceed JS precision).
SQL = """
WITH incoming AS (
  SELECT slice_in, json_group_array(slice_out) AS sources FROM flow GROUP BY slice_in
), waterlines AS (
  SELECT t.name AS track, min(c.value) AS low, max(c.value) AS high
  FROM counter c JOIN counter_track t ON c.track_id = t.id
  WHERE t.name GLOB '5[012] *' GROUP BY t.name ORDER BY t.name
)
SELECT s.id, s.ts, s.dur, s.track_id, s.depth, hex(t.name), hex(s.name),
       hex(json_group_object(substr(a.key, 7), a.display_value)
           FILTER (WHERE substr(a.key, 1, 6) = 'debug.')),
       coalesce(i.sources, '[]'),
       CASE WHEN t.name = '00 Session' THEN
         (SELECT hex(json_group_array(json_array(track, low, high))) FROM waterlines)
       ELSE '' END
FROM slice AS s JOIN track AS t ON t.id = s.track_id
LEFT JOIN args AS a ON a.arg_set_id = s.arg_set_id
LEFT JOIN incoming AS i ON i.slice_in = s.id
WHERE substr(t.name, 1, 3) IN (
  '00 ', '01 ', '02 ', '03 ', '04 ', '05 ', '06 ', '10 ', '11 ', '12 ',
  '20 ', '21 ', '22 ', '23 ', '24 ', '25 ', '26 ', '30 ', '40 '
)
GROUP BY s.id ORDER BY s.ts, s.id
"""
GPU = re.compile(r"30 GPU (\d+) / S(\d+)")
COPY_DIRECTION = re.compile(r'(H2D|D2H|P2P|D2D|H2H)\b')
DIRECTIONS = {'H2D': 'CPU → GPU', 'D2H': 'GPU → CPU', 'P2P': '跨卡 GPU → GPU',
              'D2D': 'GPU 卡内', 'H2H': 'CPU → CPU', 'Other': '其他拷贝'}


def read_trace(trace: Path, processor: str) -> dict:
    # Resolve a local file, not a URL (the shell also accepts remote traces).
    if not trace.is_file():
        raise ValueError(f"not a local trace file: {trace}")
    result = subprocess.run(
        [processor, "query", "--format", "csv", str(trace.resolve()), SQL],
        capture_output=True, encoding="utf-8", errors="replace",
    )
    if result.returncode:
        raise ValueError(f"trace_processor failed: {result.stderr.strip() or result.stdout.strip()}")
    csv.field_size_limit(64 * 1024 * 1024)
    rows = csv.reader(io.StringIO(result.stdout))
    next(rows, None)  # CSV header
    lanes = {}
    origin = None
    end = incomplete = 0
    waterlines = []
    for sid, ts, dur, track_id, depth, track_hex, name_hex, args_hex, sources, levels in rows:
        if levels:
            waterlines = json.loads(bytes.fromhex(levels))
        ts, dur = int(ts), int(dur)
        if dur < 0:  # Open slices have no measured end time.
            incomplete += 1
            continue
        if origin is None:
            origin = ts
        start = ts - origin  # Subtract in Python before converting to JS numbers.
        end = max(end, start + dur)
        key = int(track_id), int(depth)
        if key not in lanes:
            name = bytes.fromhex(track_hex).decode(errors="replace")
            lanes[key] = {"name": name, "depth": int(depth), "events": []}
        lanes[key]["events"].append({
            "id": int(sid), "t": start, "d": dur,
            "name": bytes.fromhex(name_hex).decode(errors="replace"),
            "args": json.loads(bytes.fromhex(args_hex).decode(errors="replace")),
            "sources": json.loads(sources),
        })
    if not lanes:
        raise ValueError("no complete Hefra slices found; check the input trace")
    if end >= 2**53:
        raise ValueError("trace exceeds the browser's exact nanosecond range")

    def lane_order(key):
        parts = re.split(r"(\d+)", lanes[key]["name"])
        return [int(p) if p.isdecimal() else p for p in parts], key

    return {"file": trace.name, "span": end, "incomplete": incomplete, "waterlines": waterlines,
            "lanes": [lanes[k] for k in sorted(lanes, key=lane_order)]}


def merge(intervals):
    """Union of half-open intervals, sorted and disjoint."""
    merged = []
    for start, end in sorted(intervals):
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def intersection(left, right):
    """Intersect two *unions*, never sum pairwise overlaps across GPUs."""
    out = []
    i = j = 0
    while i < len(left) and j < len(right):
        lo, hi = max(left[i][0], right[j][0]), min(left[i][1], right[j][1])
        if lo < hi:
            out.append([lo, hi])
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return out


def subtract(intervals, covered):
    """Difference of two sorted disjoint interval lists, in linear time."""
    out = []
    i = 0
    for start, end in intervals:
        while i < len(covered) and covered[i][1] <= start:
            i += 1
        while i < len(covered) and covered[i][0] < end:
            a, b = covered[i]
            if start < a:
                out.append([start, a])
            start = max(start, b)
            if start >= end:
                break
            i += 1
        if start < end:
            out.append([start, end])
    return out


def _phases(data, invoke):
    """Return time masks, not a partition by import name or direction of DMA."""
    if not invoke or not invoke['d']:
        return {}
    args = invoke['args']
    begin, end = invoke['t'], invoke['t'] + invoke['d']
    full = [[begin, end]]
    result = {}

    def put(name, ranges, source):
        result[name] = dict(ranges=ranges, ns=sum(b - a for a, b in ranges), source=source)

    put('invoke', full, 'runtime')
    uploads, downloads = [], []
    input_calls, input_source = 0, 'copy'
    for lane in data['lanes']:
        if lane['name'] != '05 Phases':
            continue
        for e in lane['events']:
            a, b = e['t'], e['t'] + e['d']
            if e['name'] == 'Input upload':
                uploads.append([a, b])
                if e['args'].get('source') not in ('copy', 'completion') or not e['args'].get('calls', '').isdecimal():
                    raise ValueError('invalid Runtime input phase')
                input_calls += int(e['args']['calls'])
                if e['args']['source'] == 'completion':
                    input_source = 'completion'
            elif e['name'] == 'Download':
                downloads.append([a, b])
            elif e['name'] in ('Session open', 'VM initialization') and b <= begin:
                put('initialization' if e['name'] == 'Session open' else 'vm_initialization', [[a, b]], 'runtime')
    if _incomplete(data, args):
        return result

    if args.get('phase_version') == '1':
        # Use the same boundaries as hefra_session_inspect_timing, including
        # post-download cleanup and any gaps between separate result calls.
        source = 'runtime'
        download = intersection(full, merge(downloads))
        if str(sum(b - a for a, b in download)) != args.get('download_ns'):
            raise ValueError('inconsistent Runtime download phase intervals')
        inputs_known = str(input_calls) == args.get('input_calls')
        upload = intersection(full, merge(uploads)) if inputs_known else []
    elif 'phase_version' not in args:
        source = input_source = 'legacy_copy'
        upload, download = _observed_io(data, full)
        inputs_known = bool(upload)
    else:
        return result
    if upload:
        put('upload', upload, input_source)
        result['upload']['kernel_overlap_ns'] = sum(b - a for a, b in intersection(data['kernel'], upload))
    if download or source == 'runtime':
        put('download', download, source)
        if source == 'runtime':
            result['download']['result_ready_ns'] = sorted(a for a, _ in downloads)
        execution = subtract(full, download)
        put('execution', execution, source)
        if inputs_known:
            put('compute', subtract(execution, upload), input_source if upload else source)
    return result


def _observed_io(data, full):
    """Legacy: exclude only measured copies, never the waiting VM import."""
    calls = {e['args'].get('call'): e['name'] for lane in data['lanes'] if lane['name'] == '01 VM'
             for e in lane['events'] if 'call' in e['args']}
    inputs, outputs = [], []
    for lane in data['lanes']:
        code = lane['name'][:2]
        if code not in ('30', '40'):
            continue
        for e in lane['events']:
            a = e['args']
            if code == '30' and a.get('kind') != 'copy':
                continue
            if code == '40' and a.get('transport') != 'CPU copy':
                continue
            name = calls.get(a.get('call'), '')
            interval = [e['t'], e['t'] + e['d']]
            if a.get('purpose') == 'Input' and re.fullmatch(r'hal\.upload(?:_rank|\.rank\.\d+)?', name):
                inputs.append(interval)
            if a.get('purpose') == 'Output' and re.fullmatch(r'hal\.download_(?:results|like(?:_rank|\.rank\.\d+)?)', name):
                outputs.append(interval)
    return intersection(full, merge(inputs)), intersection(full, merge(outputs))


def _incomplete(data, args):
    return (data.get('incomplete') or data['unknown'] or args.get('gpu_error')
            or any(args.get(k, '0') != '0' for k in ('status', 'runtime_dropped', 'gpu_dropped', 'gpu_unattributed')))


def _parallelism(data, devices, kernels, ready, invoke):
    """Count distinct devices, raw kernels and ready FIFO heads in half-open intervals."""
    data['parallelism'], data['levels'] = None, []
    args = invoke['args'] if invoke else {}
    if not devices or _incomplete(data, args):
        return  # Missing activities would manufacture bubbles and misleading bottlenecks.
    start = invoke['t'] if invoke else 0
    end = start + invoke['d'] if invoke else data.get('span', 0)
    if end <= start:
        return
    # Include completely quiet ranks only if the device numbering agrees.
    ordinals = {int(v) for k, v in args.items() if re.fullmatch(r'rank_\d+_ordinal', k) and v.isdecimal()}
    ids = ordinals if ordinals.issuperset(devices) else set(devices)
    changes = []

    def add(column, ranges):
        for a, b in ranges:
            changes.append((a, column, 1))
            changes.append((b, column, -1))

    def clip(ranges):
        return [[max(start, a), min(end, b)] for a, b in ranges if max(start, a) < min(end, b)]

    per_gpu = {}
    for gpu in sorted(ids):
        device = devices.get(gpu, {'kernel': [], 'copy': []})
        compute = merge(clip(device['kernel']))
        busy = merge(compute + clip(device['copy']))
        add(0, compute)
        add(2, busy)
        gaps = [right[0] - left[1] for left, right in zip(busy, busy[1:])]
        per_gpu[gpu] = dict(kernel_ns=sum(b-a for a, b in compute),
                            idle_ns=end-start-sum(b-a for a, b in busy),
                            bubbles=len(gaps), longest_bubble_ns=max(gaps, default=0))
    add(1, clip(kernels))
    add(3, clip(ready))
    changes.append((end, 0, 0))
    # Do not sample at boundaries: simultaneous starts/ends cannot create a peak.
    levels, current, last = data['levels'], [0, 0, 0, 0], start
    for t, column, change in sorted(changes):
        if last < t:
            if levels and levels[-1][2:] == current:
                levels[-1][1] = t
            else:
                levels.append([last, t, *current])
            last = t
        current[column] += change
    work = [g['kernel_ns'] for g in per_gpu.values()]
    data['parallelism'] = dict(
        start_ns=start, end_ns=end, per_gpu=per_gpu, average_compute_gpus=sum(work)/(end-start),
        compute_balance=sum(work)/(len(work)*max(work)) if max(work) else None,
        peak_compute_gpus=max(r[2] for r in levels), peak_kernels=max(r[3] for r in levels),
        concurrent_kernel_ns=sum(b-a for a, b, _, n, _, _ in levels if n >= 2),
        all_idle_ns=sum(b-a for a, b, _, _, n, _ in levels if not n),
        peak_ready_heads=max(r[5] for r in levels) if ready else None)


def bandwidth_by_size(samples):
    """Pool samples or segments by exact size. Bytes/ns = decimal GB/s.

    Sum individual device durations even for concurrent copies. A union
    would measure aggregate throughput instead of per-copy bandwidth.
    """
    groups = {}
    for direction, size, count, duration in samples:
        group = groups.setdefault((direction, size), [0, 0])
        group[0] += count
        group[1] += duration
    order = {key: i for i, key in enumerate(DIRECTIONS)}
    rows = []
    for direction, size in sorted(groups, key=lambda key: (order[key[0]], key[1])):
        count, duration = groups[direction, size]
        rows.append(dict(direction=direction, size_bytes=size, count=count, total_bytes=size * count,
                         duration_ns=duration, avg_gb_s=size * count / duration))
    return rows


def summarize(data: dict) -> None:
    intervals = {"kernel": [], "copy": []}
    devices, reads, ready, samples = {}, [], [], []
    invoke = next((e for lane in data['lanes'] if lane['name'] == '00 Session'
                   for e in lane['events'] if e['name'] == 'Invoke'), None)
    byte_count = missing_bytes = unknown = 0
    p2p_submitted = peer_operands = 0
    for lane in data["lanes"]:
        if lane['name'].startswith('21 Take '):
            ready.extend((e['t'] - int(e['args']['ready_to_take_ns']), e['t']) for e in lane['events']
                         if e['name'] == 'Take' and 'ready_to_take_ns' in e['args'])
        # Match the Runtime communication budget at submission. API and GPU
        # records repeat the origin's annotations; never add those copies here.
        if lane["name"].startswith("25 Launch "):
            peer_operands += sum(int(e["args"].get("remote_bytes", 0)) for e in lane["events"])
        if lane["name"].startswith("40 Transfers "):
            p2p_submitted += sum(int(e["args"]["bytes"]) for e in lane["events"]
                                 if e["args"].get("transport") == "P2P" and "bytes" in e["args"])
        if lane["name"] == "03 Parameter reads":
            reads.extend((e["t"], e["t"] + e["d"]) for e in lane["events"] if e["name"] == "pread")
        match = GPU.match(lane["name"])
        if not match:
            continue  # Excludes host submissions, including 40 Transfers.
        lane["gpu"], lane["stream"] = map(int, match.groups())
        device = devices.setdefault(lane["gpu"], {"kernel": [], "copy": []})
        for e in lane["events"]:
            kind = e["args"].get("kind")
            if kind not in intervals:
                unknown += 1
                continue
            interval = (e["t"], e["t"] + e["d"])
            intervals[kind].append(interval)
            device[kind].append(interval)
            if kind == "copy":
                # Trust CUPTI's physical direction, not the logical request:
                # host staging has two distinct legs, neither of which is P2P.
                route = COPY_DIRECTION.match(e.get('name', ''))
                e['direction'] = route[1] if route else 'Other'
                value = e['args'].get('bytes', '')
                size = int(value) if value and value.isascii() and value.isdecimal() else None
                if size is None:
                    missing_bytes += 1
                else:
                    byte_count += size
                e['bandwidth_gb_s'] = size / e['d'] if size and e['d'] > 0 else None
                if e['bandwidth_gb_s'] is not None and (not invoke or (
                        invoke['t'] <= interval[0] and interval[1] <= invoke['t'] + invoke['d'])):
                    samples.append((e['direction'], size, 1, e['d']))
    data['directions'] = DIRECTIONS
    data['bandwidth_by_size'] = bandwidth_by_size(samples)
    data["counts"] = {key: len(rows) for key, rows in intervals.items()}
    data["bytes"] = str(byte_count)
    data["p2pSubmitted"] = str(p2p_submitted)
    data["peerOperands"] = str(peer_operands)
    data["missingBytes"] = missing_bytes
    data["unknown"] = unknown
    data["kernel"] = merge(intervals["kernel"])
    data["copy"] = merge(intervals["copy"])
    data["overlap"] = intersection(data["kernel"], data["copy"])
    # A moment shared by two devices belongs to the same-device category
    # if *any* device does both. Summing per-GPU durations would double count.
    data["perGpu"] = {}
    data['copyByGpu'] = {}
    for gpu, device in devices.items():
        kernels, copies = merge(device["kernel"]), merge(device["copy"])
        data['copyByGpu'][gpu] = copies
        data["perGpu"][gpu] = {
            "overlap": intersection(kernels, copies),
            "kernelNs": sum(b - a for a, b in kernels),
            "copyNs": sum(b - a for a, b in copies),
        }
    same = merge(r for gpu in data["perGpu"].values() for r in gpu["overlap"])
    data["sameDevice"] = same
    data["crossOnly"] = subtract(data["overlap"], same)
    reads = merge(reads)
    data['reads'] = reads
    data["readNs"] = sum(b - a for a, b in reads)
    data["readCompute"] = intersection(reads, data["kernel"])
    data['phases'] = _phases(data, invoke)
    if not devices:
        # Host-only captures have no device statistics. Merge nested waits
        # and concurrent CPU lanes before clipping them to a selected phase.
        data['host'] = {label: merge((e['t'], e['t'] + e['d']) for lane in data['lanes']
                                    if lane['name'].startswith(code) for e in lane['events'])
                        for code, label in [('01 ', 'VM'), ('02 ', 'Host waits'), ('12 ', 'CPU')]}
    _parallelism(data, devices, intervals['kernel'], ready, invoke)


HTML = r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'">
<title>Hefra · Timeline</title>
<style>
:root{--ink:#17243c;--muted:#61718a;--line:#dce4ef;--accent:#3854c8;--pink:#bd336f;
  --font:Inter,"Segoe UI",Arial,"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif}
*{box-sizing:border-box}
body{margin:0;background:#f0f4f9;color:var(--ink);font:14px/1.5 var(--font);font-variant-numeric:tabular-nums}
main{max-width:2200px;min-width:810px;margin:auto;padding:18px 26px 14px}
header,.bar,.tools,.key,.badge,#selection,footer{display:flex;align-items:center;gap:12px}
header{margin-bottom:16px}
svg{display:block;flex-shrink:0}
h1{margin:0;letter-spacing:-.6px;font-size:25px;line-height:1.28}
small,#source,footer{font-size:12px;color:var(--muted)}
#source,h1,#selection span{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.grow{flex:1;min-width:0}
.badge{gap:7px;padding:5px 11px;border-radius:6px;font-size:12px;font-weight:600;color:#41526d;background:#e2eaf4}
.card{background:white;border:1px solid var(--line);border-radius:12px;overflow:hidden;box-shadow:0 2px 4px #1c375308}
#accounting{margin-bottom:12px}
#phases,#bounds{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
#phases{padding:10px 16px 6px;color:#364963;font-size:13px}
#phases strong{margin-right:6px}#phases button{padding:0 9px}
#bounds{padding:3px 16px;font-size:12px}#bounds input{width:144px;border:1px solid #c9d4e4;padding:4px;border-radius:4px}
#phaseNote,#phaseLoad{display:block;padding:0 16px 8px;font-size:12px;color:#526682}
#phaseNote[data-observed]{color:#925309}#phaseLoad{color:#205e5a;padding:7px 16px;background:#f2f9f8}
#stats{display:grid;grid-template-columns:repeat(5,1fr);border-top:1px solid var(--line)}
#diagnosis{margin-bottom:12px;font-size:13px}
#bandwidth{margin-top:12px;font-size:13px}
#bandwidth .bar{min-height:44px}#bwScope{color:#526682;font-size:12px}
#bwSummary{display:flex;gap:8px;flex-wrap:wrap;padding:0 16px 10px}
#bwSummary span{border-radius:6px;background:#eff4ff;padding:5px 10px;color:#364963}
#bwSummary b,#bwRows b{color:#2154a4}#bwNote{margin:9px 17px;color:#526682;font-size:12px}
#bwScroll{max-height:440px;overflow:auto}#bandwidth table{width:100%;border-collapse:collapse;white-space:nowrap}
#bandwidth th,#bandwidth td{padding:7px 12px;text-align:right;border-top:1px solid #e5ebf3}
#bandwidth th{position:sticky;top:0;background:#f4f7fc;color:#526682}
#bandwidth :is(th,td):first-child{text-align:left;padding-left:17px}
#bandwidth tbody tr:hover{background:#f6f9ff}#bandwidth td button,#bwJump{height:24px;color:#3558b2;padding:0 7px}
#bwRows button[aria-expanded=false]::after{content:' ▾'}#bwRows button[aria-expanded=true]::after{content:' ▴'}
#bwRows .sample{display:grid;grid-template-columns:1.1fr 1.2fr 1fr 1fr .9fr 1fr;gap:10px;align-items:center;
  background:#f3f6fb;padding:4px 10px;font-size:12px;color:#41526d}#bwRows .sample span{overflow:hidden;text-overflow:ellipsis}
summary{padding:11px 18px;color:#3655b1;font-weight:600;cursor:pointer}
#signals{margin-left:22px;color:#3c506c;font-weight:500}
.panels{display:grid;grid-template-columns:1.24fr 1fr 1fr;gap:28px;padding:15px 18px;border-top:1px solid var(--line)}
.panels strong,.panels small{display:block;margin-bottom:6px}
.gauge{position:relative;display:flex;justify-content:space-between;gap:8px;align-items:center;padding:5px 0;border-bottom:1px solid #edf1f7}
.gauge span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.gauge b{white-space:nowrap;font-weight:600}
.gauge i{position:absolute;bottom:0;height:2px;left:0}
.gauge[data-focus]{cursor:pointer}
.gauge[data-focus]:hover{background:#eef3fc;color:#3454bf}
.stat{padding:13px 20px;border-left:1px solid #e5ebf3}
.stat:first-child{border:0}
.stat b{display:block;font-size:25px;letter-spacing:-.6px;line-height:1.36}
.stat em{font:600 15px var(--font);letter-spacing:0}
.stat:last-child{background:#fff5f9;color:#a22760}
.stat:last-child small{color:#8e4166}
#scope{height:22px;max-width:100%;padding:0 3px;color:inherit;background:transparent;border:1px solid #eabdd1}
#breakdown{background:#f6f9ff;color:#384d73;padding:6px 17px;font-size:12px;border-bottom:1px solid #dce5fb;line-height:1.75}
#breakdown strong{color:#9d5700}
#parallel,#why{font-size:12px;border-bottom:1px solid var(--line);padding:7px 17px;line-height:1.7}
#parallel,.whyLine,#parts,#evidence{display:flex;align-items:center;gap:6px 12px;flex-wrap:wrap}
#parallel{background:#f6fafb;color:#254d53}
#parallel strong{font-size:14px}#windowStats{flex:1;min-width:310px}
#parallel button,#parallel select,#why button{height:25px;padding:0 8px}
#why{background:#fafbfe;color:#384d73}
#why button{max-width:100%;overflow:hidden;text-overflow:ellipsis}
#why button[data-cause],#bubble{color:#995106;border-color:#f1ca97;background:#fffbf4}
#whyTitle{font-size:13px;color:#213975}#whyTitle span{color:#9d5700}
#bar{height:6px;background:#edf0f8;display:flex;border-radius:6px;overflow:hidden;margin:5px 0}
#parts span{white-space:nowrap}#parts i{margin-right:5px;width:8px;height:8px}
#evidence:not(:empty){margin:5px 0 1px;max-height:64px;overflow:auto}
#ancestors{max-height:154px;overflow:auto;margin-top:5px;border-top:1px solid var(--line)}
#ancestors div{display:flex;align-items:center;gap:8px;padding:3px 0}
#ancestors button{flex-shrink:0}#ancestors div+div{border-top:1px solid #edf1f7}
#loadStats{padding:0 18px 12px;color:#455672}#loadStats div{display:flex;flex-wrap:wrap;gap:6px 16px;align-items:center;margin-top:5px}
#loadStats b{min-width:65px}#loadStats span{min-width:132px}
#loadStats button{height:25px}#loadStats meter{width:140px;accent-color:#02877c}
.deviceView #accounting,.deviceView #diagnosis{display:none}
.deviceView header{margin-bottom:8px}.deviceView .bar{min-height:44px;padding-block:6px}
#range{float:right;color:#40547c;font-weight:600}
#tracks:focus-visible{outline:2px solid #7894d2;outline-offset:-2px}
#jump{display:flex;position:relative;gap:4px}
#target{width:155px;padding:4px 9px;font:13px var(--font);border:1px solid #c9d4e4;border-radius:6px;color:var(--ink)}
#notice{position:absolute;top:35px;right:0;white-space:nowrap;background:#fff0d9;color:#894919;padding:5px 10px;border-radius:5px;font-size:12px;z-index:1}
.key{gap:7px;font-size:13px;font-weight:600}
i{display:inline-block;width:10px;height:10px;border-radius:3px;flex-shrink:0}
.bar{min-height:56px;padding:10px 17px;border-bottom:1px solid var(--line);flex-wrap:wrap}
.bar strong{font-size:16px;padding-right:5px}
#keys{display:flex;gap:16px;flex-wrap:wrap;color:#4b5c74}
#keys .key{font-size:12px;font-weight:500}
.tools{gap:6px}
button,select{height:30px;border:1px solid #d7dfec;cursor:pointer;border-radius:6px;color:#334762;
  background:white;padding:0 11px;font:600 12px var(--font);white-space:nowrap}
button:enabled:hover,select:hover,button[aria-pressed=true]{border-color:#9aaeed;color:var(--accent);background:#f0f4ff}
button:disabled{opacity:.45;cursor:default}
#peak{color:var(--pink);background:#fff5f9;border-color:#f0cadd}
#plus,#minus{font-size:17px;width:31px;padding:0}
#zoom{min-width:49px;text-align:center;color:var(--muted);font-size:12px;font-weight:600}
#selection{padding:7px 17px;background:#eff4ff;border-bottom:1px solid #dce5fb;font-size:13px}
#selection span{font-weight:600}
#links{max-width:46%}
#warning{margin:-3px 0 12px;padding:8px 14px;border-radius:8px;color:#894919;background:#fff0d9;font-size:13px;overflow-wrap:anywhere}
[hidden]{display:none!important}
canvas{display:block;width:100%;touch-action:none;cursor:crosshair}
#axis{height:82px}
#ticket i{border-radius:1px;transform:rotate(45deg);width:8px;height:8px}
#scroller{overflow-y:auto;position:relative;scrollbar-width:thin;overscroll-behavior:contain}
#tracks{position:sticky;top:0}
#hint{padding:9px 17px;font-size:12px;color:var(--muted);background:#fcfdff;border-top:1px solid var(--line)}
footer{justify-content:space-between;align-items:flex-start;padding:11px 2px 0;gap:20px}
#tip{position:fixed;pointer-events:none;background:#15233cf5;color:white;z-index:1;max-width:min(490px,70vw);
  border:1px solid #ffffff20;box-shadow:0 6px 23px #16253d36;border-radius:9px;padding:12px 15px;
  font-size:13px;white-space:pre-wrap;overflow-wrap:anywhere;max-height:90vh;overflow:hidden}
#tip b{font-size:14px;display:block;margin-bottom:4px}
#tip div{color:#c9d6e9;line-height:1.65}
@media(max-width:1150px){main{padding:12px}.stat{padding:10px}.stat b{font-size:21px}.badge{display:none}#keys{gap:10px}}
</style>
<main>
<header>
  <svg width="46" height="46" viewBox="0 0 46 46" aria-hidden="true">
    <rect width="46" height="46" rx="12" fill="#202f50"/>
    <path d="M10 14h12m-7 9h20M10 32h8" stroke="#85abff" stroke-width="5" stroke-linecap="round"/>
    <path d="M30 14h5M25 32h10" stroke="#5ee6c2" stroke-width="5" stroke-linecap="round"/>
  </svg>
  <div class="grow"><h1 id="title"></h1><div id="source"></div></div>
  <span class="badge" id="devices"></span><span class="badge">Perfetto · 本地离线</span>
  <form id="jump" role="search" autocomplete="off">
    <input id="target" placeholder="Job / Call 编号　 /" aria-label="按 Job 或 Call 编号定位" title="按 / 搜索。输入 Job 123 或 Call 123，纯数字优先查 Job。">
    <button>定位</button><span id="notice" role="status" hidden></span>
  </form>
</header>
<section class="card" id="accounting">
  <div id="phases"><strong>统计范围</strong></div>
  <form id="bounds" hidden>相对首条记录（ns）
    <input id="fromNs" type="number" min="0" required aria-label="起点（ns）"> →
    <input id="toNs" type="number" min="1" required aria-label="终点（ns）">
    <button>应用区间</button><span id="boundsError" role="alert"></span>
  </form>
  <small id="phaseNote"></small><div id="stats"></div><div id="phaseLoad" hidden></div>
</section>
<div id="warning" hidden></div>
<details id="diagnosis" class="card">
  <summary>传输与调度分析 · 全程<span id="signals"></span></summary>
  <div class="panels">
    <div><strong id="routeTitle"></strong><small>同方向按用途汇总，点击定位最长的一次。</small><div id="routes"></div></div>
    <div><strong>宿主调用 · 累计时长</strong><small>仅取最外层；可能与设备工作重叠。</small><div id="waits"></div><br>
      <strong>P2P 拷贝 · 按逻辑 Rank</strong><small>方向由提交请求给出，不代表链路计数器。</small><div id="peers"></div>
      <div id="remotePanel" hidden><br><strong>ReduceScatterMod · 远端读取</strong>
        <small>按 Kernel 请求的操作数字节统计，不是 Memcpy 或链路实测值。</small><div id="remoteReads"></div></div></div>
    <div><strong>队列与事件池 · 采样范围</strong><small>FIFO 不含已取任务；Pending 为已发布未完成。</small><div id="levels"></div></div>
  </div>
  <div class="panels" id="vmPanel" hidden>
    <div><strong>VM 调用 · 按累计时长排序</strong><small>占所有 VM import 调用时长的比例，包含调用内的读取与等待。</small><div id="vmCosts"></div></div>
    <div><strong>参数加载 · 宿主侧拆分</strong><small>分块准备在 VM 线程进行；不把 GPU 传输时间加进来。</small><div id="loadCosts"></div></div>
    <div><strong>如何阅读依赖</strong><p>Issue 入队 → Take 出队 → Submit 提交 → Publish 发布票据。下游此时可以提交，不必等 GPU 完成。</p><p>选中任务查看排队分解。橙色标出决定队首就绪时间的发布，灰色虚线是更早满足的依赖。等待不等于 GPU 空闲或端到端损失。</p></div>
  </div>
  <div id="loadStats" hidden></div>
</details>
<section class="card">
  <div class="bar">
    <strong>执行时间线</strong><div id="keys" class="grow"></div>
    <div class="tools">
      <button id="devicesOnly" hidden aria-pressed="false" title="收起概览卡片和主机轨道，便于比较多卡">设备视图</button>
      <button id="details" aria-pressed="false" title="显示或隐藏队列、发布、CUDA API 和传输提交轨道">调度细节</button>
      <button id="longWait" hidden title="定位等前驱发布最久的队首 Job">最长等发布</button>
      <button id="peak" title="按右上角所选口径放大最长连续重叠区间">定位最长重叠</button>
      <button id="minus" aria-label="缩小">−</button><span id="zoom"></span>
      <button id="plus" aria-label="放大">+</button><button id="reset">全览</button>
    </div>
  </div>
  <div id="parallel" hidden>
    <strong>窗口并行度</strong><select id="measure" aria-label="并行度轨道"><option value="2">计算卡数</option><option value="3">并发 Kernel</option><option value="4">活跃卡数</option></select>
    <span id="windowStats"></span><button id="busyPeak">定位峰值</button>
    <select id="gapScope" aria-label="选择气泡设备"><option value="all">全部 GPU</option></select>
    <button id="bubble" title="按时长定位卡上两次活动之间没有 Kernel 或 Transfer 的区间">最长气泡</button><button id="nextBubble" title="下一处较短的气泡">下一处</button>
  </div>
  <div id="selection" hidden><span class="grow" id="selected"></span><select id="links" aria-label="关联事件"></select>
    <button id="historyBack">返回上一步</button><button id="focus">聚焦</button><button id="jobFocus">完整 Job</button><button id="clear">取消选择 ×</button></div>
  <div id="breakdown" hidden></div>
  <div id="why" hidden>
    <div class="whyLine"><strong class="grow" id="whyTitle"></strong><button id="chain" aria-expanded="false">上游依赖</button></div>
    <div id="bar"></div><div id="parts"></div><div id="evidence"></div><div id="ancestors" hidden></div>
  </div>
  <canvas id="axis" aria-label="全程活动概览与时间刻度"></canvas>
  <div id="scroller"><canvas id="tracks" tabindex="0" aria-describedby="hint" aria-label="主机、调度与 GPU 流时间线"></canvas><div id="spacer"></div></div>
  <div id="hint"><span id="range"></span>框选或 Ctrl / ⌘ + 滚轮缩放 · 放大后 Shift + 滚轮、触控板横滑或 ← → 平移 · 双击全览 · Esc 取消选择</div>
</section>
<section class="card" id="bandwidth">
  <div class="bar"><strong>传输带宽</strong><span class="grow" id="bwScope"></span>
    <select id="bwPath" aria-label="按传输路径筛选"><option value="">全部路径</option></select>
    <button id="backToRange">返回统计范围 ↑</button>
  </div>
  <p id="bwNote"></p><div id="bwSummary"></div>
  <div id="bwScroll"><table><thead><tr><th>方向</th><th>单次传输量</th><th>次数 / 明细</th><th>累计传输量</th>
    <th>累计耗时</th><th>平均耗时</th><th>平均带宽</th><th>定位最慢一次</th></tr></thead><tbody id="bwRows"></tbody></table></div>
</section>
<footer><span id="definition"></span>
  <span>时间相对首条记录 · 窄事件最小显示 1 px</span></footer>
</main>
<aside id="tip" hidden><b></b><div></div></aside>
<script type="application/json" id="data">__TRACE__</script>
<script>
'use strict';
const $ = id => document.getElementById(id);
const data = JSON.parse($('data').textContent);
const color = {vm:'#4774cc', wait:'#c77a13', submit:'#7a61c9', kernel:'#02877c', copy:'#dd603c',
               overlap:'#c83577', other:'#758299', ticket:'#5372a4', error:'#ad213f', phase:'#ac562c'};
const count = n => n.toLocaleString('en-US');
const total = intervals => intervals.reduce((sum,[a,b]) => sum + b-a, 0);
const unit = t => t >= 1e9 ? [1e9,'s'] : t >= 1e6 ? [1e6,'ms'] : t >= 1e3 ? [1e3,'µs'] : [1,'ns'];
function time(t) {
  const [div,label] = unit(t);
  return `${+(t/div).toFixed(3)} ${label}`;
}
function bytes(n) {
  let value = Number(n), u = 0;
  while (value >= 1024 && u < 5) {value /= 1024; u++}
  return `${+value.toFixed(2)} ${['B','KiB','MiB','GiB','TiB','PiB'][u]}`;
}
function rate(n) {
  if (n==null) return '—';
  return (n<.01?n.toPrecision(3):n.toFixed(2))+' GB/s';
}
function copyPath(e) {
  const device=`GPU ${e.lane.gpu}`;
  switch (e.direction) {
    case 'H2D':return `CPU → ${device}`;
    case 'D2H':return `${device} → CPU`;
    case 'D2D':return `${device} 卡内`;
    case 'P2P': {
      const pair=/^P2P (\d+)->(\d+)$/.exec(e.name);
      if (pair) return `GPU ${pair[1]} → GPU ${pair[2]}`;
      if (e.args.src && e.args.dst) return `P2P ${e.args.src} → ${e.args.dst}`;
    }
  }
  return data.directions[e.direction];
}
function el(parent,tag,text,cls) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  node.textContent = text;
  parent.append(node);
  return node;
}
function key(parent,kind,text) {
  const label = el(parent,'div','','key');
  if (kind) el(label,'i','').style.background = color[kind];
  label.append(text);
  return label;
}
function metric(kind,title) {
  const node=el($('stats'),'div','','stat');
  key(node,kind,title);el(node,'b','');el(node,'small','');
  return node;
}
const phases = new Map([
  ['Issue','入队：VM 分配逻辑票据，不代表已提交给 CUDA'],
  ['Take','出队：Worker 取走已满足发布依赖的队首任务'],
  ['Publish','发布：下游现在可以提交，不代表 GPU 已完成'],
  ['Complete','观察到完成：不是 GPU 的精确结束时刻'],
  ['Release','释放命令：仍被引用的事件不能立即复用'],
  ['WaitPublish','等待发布：队首等待前驱发布，不表示 Worker 或 GPU 空闲'],
]);
const jobs = new Map(), calls = new Map(), loads = new Map();
const events = new Map(), devices = new Set(), streams = new Set(), primary = new Set(['01','02','03','04','05','10','11','12','30']);
const session = [], warnings = [], gpuCounts = new Map(), copyPaths=new Set();
for (const lane of data.lanes) {
  lane.code = lane.name.slice(0,2);
  lane.label = lane.name.slice(3).replace(/^Transfers /,'Transfer Submit ');
  if (lane.code==='02' && lane.depth) lane.label = 'Nested waits';
  if (lane.code==='05') lane.label = lane.depth?'子阶段':'阶段边界';
  lane.device = lane.gpu !== undefined;
  lane.group = lane.device ? `GPU ${lane.gpu}` : ['20','21','22','23'].includes(lane.code) ? 'QUEUE' : 'HOST';
  if (lane.device) {
    devices.add(lane.gpu);
    streams.add(lane.gpu+'/'+lane.stream);
    lane.label = 'S'+lane.stream;
    if (!gpuCounts.has(lane.group)) gpuCounts.set(lane.group,new Map());
  }
  for (const e of lane.events) {
    e.lane = lane;
    e.to = [];
    events.set(e.id,e);
    const {job,call}=e.args;
    if (job && job!=='0') {
      if (!jobs.has(job)) jobs.set(job,[]);
      jobs.get(job).push(e);
    }
    if (lane.code==='01' && call) {
      calls.set(call,e);
      if (e.name.startsWith('param.load_slot'))
        loads.set(call,{event:e,reads:[],staging:0,issues:0,transfers:[]});
    }
    if (lane.code==='00' && e.name==='Invoke') session.push(e);
    e.kind = lane.device ? (['kernel','copy'].includes(e.args.kind) ? e.args.kind : 'other') :
             lane.code==='04' ? 'error' : ['02','22','23'].includes(lane.code) ? 'wait' :
             ['10','11','24','25','26','40'].includes(lane.code) ? 'submit' :
             ['20','21'].includes(lane.code) ? 'ticket' : 'vm';
    e.label = phases.has(e.name) ? `${e.name} · ${phases.get(e.name).split('：')[0]}` : e.name;
    if (lane.device) {
      const route=e.direction==='Other'?'其他传输':e.direction;
      const tag=e.kind==='kernel' ? 'Kernel' : e.kind==='copy' ? route : '未分类';
      const counts=gpuCounts.get(lane.group);
      counts.set(tag,(counts.get(tag)||0)+1);
    }
    if (lane.code==='05') {
      e.label=({'Session open':'Session 初始化','VM initialization':'VM 初始化','Input upload':'输入上传',
                'Download':'结果就绪 → 下载结束'})[e.name] || e.name;
      if (e.name==='Input upload' || e.name==='Download') e.kind='phase';
    }
    if (e.kind==='copy') {
      e.path=copyPath(e);copyPaths.add(e.path);
      e.label=[e.name,e.args.bytes && bytes(e.args.bytes),rate(e.bandwidth_gb_s),e.args.purpose,e.args.evk].filter(Boolean).join(' · ');
    }
    if (e.kind==='kernel') e.label = e.name.replace(/^hefra_/, '');
    if (e.kind==='kernel' && e.args.remote_bytes) e.label = `ReduceScatterMod · ${e.args.dst} · 远端读取 ${bytes(e.args.remote_bytes)}`;
    if (lane.code==='03') e.label = `${e.args.purpose || 'Read'} · ${bytes(e.args.bytes)}`;
  }
  if (lane.device) {
    const kinds = new Set(lane.events.map(e=>e.kind));
    lane.label += '    '+[kinds.has('kernel')?'Kernel':'',kinds.has('copy')?'Transfer':'',kinds.has('other')?'其他':''].filter(Boolean).join(' / ');
  }
}
for (const e of events.values()) {
  const load=loads.get(e.args.call);
  if (load) {
    if (e.lane.code==='03' && e.name==='pread') load.reads.push(e);
    if (e.lane.code==='02' && e.name==='Staging reuse') load.staging+=e.d;
    if (e.lane.code==='20' && e.name==='Issue') load.issues++;
    if (e.kind==='copy' || e.lane.code==='40') load.transfers.push(e);
  }
  e.from = e.sources.map(id=>events.get(id)).filter(Boolean);
  for (const other of e.from) other.to.push(e);
}
const gpu = devices.size>0, span = Math.max(1,data.span);
$('title').textContent = document.title = data.title;
$('source').textContent = `${data.file}   ·   ${count(events.size)} 条记录   ·   ${time(data.span)} 时间范围`;
$('devices').textContent = gpu ? `${devices.size} GPU  /  ${streams.size} Streams` : 'Host';
const full = data.phases.invoke?.ranges || [[0,span]];
let mask=full, currentPhase='invoke', hasDeviceTime=gpu;
// Half-open, sorted disjoint ranges. Keep holes between downloads and do
// not bridge them when ranking continuous overlaps or measuring peaks.
function clip(items, portions=mask) {
  const result=[];
  let i=0;
  for (const [a,b] of portions) {
    while (i<items.length && items[i][1]<=a) i++;
    while (i<items.length && items[i][0]<b) {
      const r=items[i];
      result.push([Math.max(a,r[0]),Math.min(b,r[1]),...r.slice(2)]);
      if (r[1]>b) break;
      i++;
    }
  }
  return result;
}
const durationCard=metric(null,''), kernelCard=metric('kernel','Kernel · 各卡并集');
const copyCard=metric('copy','Transfer · 各卡并集'), byteCard=metric(null,'Transfer · 拷贝量');
const bwJump=el(byteCard.firstElementChild,'button','带宽表 ↓');bwJump.id='bwJump';bwJump.hidden=!gpu;
bwJump.onclick=()=>$('bandwidth').scrollIntoView({block:'start'});
$('backToRange').onclick=()=>{if (deviceView) {devicesOnly(false);layout()}$('accounting').scrollIntoView()};
function setCard(card,value,detail,title='') {
  const node=card.querySelector('b'), [n,suffix]=value.split(' ');
  node.textContent=n;if (suffix) el(node,'em',' '+suffix);
  card.querySelector('small').textContent=detail;card.title=title;
}
const overlapCard=metric('overlap','');
const scope=el(overlapCard.firstElementChild,'select','');
scope.id='scope';scope.setAttribute('aria-label','选择重叠统计口径');scope.disabled=!gpu;
const modes=[];
function mode(label,ranges,definition,base=data.copy,unit='全卡传输') {
  el(scope,'option',label).value=modes.length;
  modes.push({label,ranges,definition,base,unit});
}
mode('全局重叠',data.overlap,'任意卡上有 Kernel，同时任意卡上有 Transfer，允许跨卡。');
mode('同卡重叠',data.sameDevice,'至少一张卡同时有 Kernel 和 Transfer。多卡同时满足只计一次。');
if (devices.size>1) mode('仅跨卡重叠',data.crossOnly,'计算和传输同时发生，但没有任何单卡同时执行两者。');
for (const [id,d] of Object.entries(data.perGpu))
  mode(`GPU ${id} 重叠`,d.overlap,`只看 GPU ${id} 上 Kernel 和 Transfer 同时活跃的时间。`,data.copyByGpu[id],`GPU ${id} 传输`);
if (data.readNs && gpu) mode('读取 ∩ 计算',data.readCompute,'VM 执行 pread 期间，至少一张卡上有 Kernel 在执行。',data.reads,'参数读取');
let activeMode, ranges, longest;
function updateOverlap() {
  activeMode=modes[scope.selectedIndex];ranges=clip(activeMode.ranges);
  const base=total(clip(activeMode.base));
  const ns=total(ranges);
  longest=ranges.reduce((best,r)=>!best || r[1]-r[0]>best[1]-best[0]?r:best,null);
  $('peak').disabled=!longest;
  $('definition').textContent=hasDeviceTime?'统计范围内 · '+activeMode.definition+' 重叠不代表节省的时间。':'本范围仅有宿主记录，无法推断 GPU 执行时间。';
  scope.disabled=!hasDeviceTime;
  if (!hasDeviceTime) return setCard(overlapCard,'—','未采集设备活动');
  setCard(overlapCard,time(ns),base?`占${activeMode.unit}时间的 ${(ns*100/base).toFixed(2)}%`:'分母为零',activeMode.definition+` 共 ${count(ns)} ns`);
}
for (const [k,name] of [['vm','VM / CPU'],['wait','等待'],['submit','主机提交'],['kernel','Kernel'],['copy','Transfer'],['overlap','重叠']]) key($('keys'),k,name);
const ticketKey=key($('keys'),'ticket','队列事件');ticketKey.id='ticket';
if (data.lanes.some(l=>l.code==='04')) key($('keys'),'error','失败');
if (data.unknown) {key($('keys'),'other','未分类');warnings.push(`${data.unknown} 条 GPU 记录未分类，不计入统计`)}
if (!gpu) warnings.push('未采集到 GPU 活动；下图仅显示主机记录');
if (data.incomplete) warnings.push(`${data.incomplete} 条未结束的记录已略过`);
for (const e of session) {
  const a = e.args;
  for (const [k,name] of [['status','Invoke 状态'],['runtime_dropped','运行时丢失'],['gpu_dropped','GPU 丢失'],['gpu_unattributed','GPU 未归因'],['gpu_error','GPU 采集错误']]) {
    if (a[k] && a[k]!=='0') warnings.push(`${name}：${a[k]}`);
  }
}
$('warning').hidden = !warnings.length;
$('warning').textContent = warnings.join('　·　');
scope.onchange=()=>{updateOverlap();drawAxis();};

// Choose one accounting layer for the entire report. Never fill holes in a
// partial hardware capture with host submissions or add the same bytes twice.
function diagnosis() {
  const transfers = new Map(), waits = new Map(), peers = new Map(), vm = new Map(), signals = [];
  const remoteReads = new Map();
  let evk=0, p2p=0;
  function add(map,label,value,e) {
    if (!map.has(label)) map.set(label,{label,n:0,value:0,peak:e});
    const row=map.get(label);
    row.n++; row.value+=value;
    if (e.d>row.peak.d) row.peak=e;
    if (e.kind==='copy' && e.bandwidth_gb_s!=null) {
      row.timedBytes=(row.timedBytes||0)+value;row.ns=(row.ns||0)+e.d;
    }
  }
  for (const e of events.values()) {
    if (e.lane.code==='01') add(vm,e.name,e.d,e);
    if ((e.lane.code==='02' || e.lane.code==='03') && !e.lane.depth) add(waits,e.name,e.d,e);
    if (e.lane.code==='25' && e.args.remote_sources) {
      const sources=e.args.remote_sources.split(',');
      for (const src of sources) add(remoteReads,`${src} → ${e.args.dst}`,Number(e.args.remote_bytes)/sources.length,e);
    }
    if (gpu ? e.kind!=='copy' : e.lane.code!=='40') continue;
    const a=e.args, n=Number(a.bytes);
    if (!Number.isFinite(n)) continue;
    const route=gpu?e.direction:a.transport || e.name, purpose=a.purpose || '其他';
    add(transfers,[route,purpose,a.evk].filter(Boolean).join(' · '),n,e);
    if (purpose==='EVK' && route==='H2D') evk+=n;
    if (route==='P2P') {p2p+=n;if (a.src && a.dst) add(peers,`${a.src} → ${a.dst}`,n,e)}
  }
  function gauge(parent,label,value,fraction,fill) {
    const row=el($(parent),'div','','gauge');
    el(row,'span',label);el(row,'b',value);
    const bar=el(row,'i','');bar.style.width=(fraction*100)+'%';bar.style.background=fill;
    return row;
  }
  function drawTable(parent,map,format,fill) {
    const rows=[...map.values()].sort((a,b)=>b.value-a.value);
    if (!rows.length) el($(parent),'small','无记录');
    for (const r of rows) {
      const speed=r.ns?`　${rate(r.timedBytes/r.ns)}`:'';
      const node=gauge(parent,r.label,`${count(r.n)} 次　${format(r.value)}${speed}`,r.value/(rows[0].value||1),fill);
      node.dataset.focus=r.peak.id;node.title=`定位 ${describe(r.peak)} · ${time(r.peak.d)}`;
      node.onclick=()=>{ $('diagnosis').open=false;select(r.peak);focus(r.peak.t,r.peak.t+r.peak.d); };
    }
  }
  $('routeTitle').textContent=gpu?'GPU 拷贝 · 实测字节与平均带宽':'主机传输 · 记录字节（非 GPU 实测）';
  drawTable('routes',transfers,bytes,color.copy);drawTable('waits',waits,time,color.wait);drawTable('peers',peers,bytes,color.copy);
  if (remoteReads.size) {
    $('remotePanel').hidden=false;
    drawTable('remoteReads',remoteReads,bytes,color.kernel);
  }
  const vmNs=[...vm.values()].reduce((s,r)=>s+r.value,0);
  if (vmNs) {
    $('vmPanel').hidden=false;
    drawTable('vmCosts',vm,n=>`${time(n)} · ${(100*n/vmNs).toFixed(1)}%`,color.vm);
    let loadNs=0, readNs=0, staging=0;
    for (const l of loads.values()) {
      loadNs+=l.event.d; staging+=l.staging;
      for (const r of l.reads) readNs+=r.d;
    }
    if (!loadNs) el($('loadCosts'),'small','无参数加载记录');
    else if (data.incomplete || session.some(e=>+e.args.runtime_dropped>0))
      el($('loadCosts'),'small','主机记录不完整，未推导时间拆分');
    else {
      gauge('loadCosts','VM 加载合计',time(loadNs),1,color.vm);
      for (const [label,n] of [['pread',readNs],['Staging 复用检查',staging],['其余调用时间',loadNs-readNs-staging]])
        if (n>=0) gauge('loadCosts',label,`${time(n)} · ${(n*100/loadNs).toFixed(1)}%`,n/loadNs,color.wait);
    }
  }
  if (evk) signals.push('EVK 上传 '+bytes(evk));
  if (p2p) signals.push('P2P 拷贝 '+bytes(p2p));
  if (remoteReads.size) signals.push('远端读取请求 '+bytes(data.peerOperands));
  if (!gpu && signals.length) signals.unshift('仅主机提交');
  if (waits.has('pread')) signals.push('参数读取 '+time(waits.get('pread').value));
  if (waits.has('FIFO full')) signals.push('FIFO 满 '+time(waits.get('FIFO full').value));
  const maxima={};
  for (const [name,,hi] of data.waterlines) {
    const k=name.slice(0,2);maxima[k]=Math.max(maxima[k]||1,hi);
  }
  for (const [name,lo,hi] of data.waterlines) {
    const pool=name==='52 Free events';
    if (pool) signals.push(`最少空闲事件 ${lo}`);
    gauge('levels',name.slice(3),`${lo} – ${hi}`,hi/maxima[name.slice(0,2)],pool?color.kernel:color.submit);
  }
  if (!data.waterlines.length) el($('levels'),'small','无记录');
  $('signals').textContent=signals.join('　　 · 　　');
  $('diagnosis').ontoggle=layout;
}

// One scrollable, viewport-sized canvas: thousands of slices do not create
// thousands of DOM nodes. Tracks at different Perfetto depths stay separate.
const axis = $('axis'), tracks = $('tracks'), scroller = $('scroller'), tip=$('tip');
const font = getComputedStyle(document.body).fontFamily;
const overviewImage=document.createElement('canvas');
const parallel = data.parallelism;
const margin=15, rulerY=49, groupH=29, axisH=parallel ? 150 : gpu ? 108 : 82;
const hasPrimary=data.lanes.some(l=>primary.has(l.code));
let left, width, height, rowH, rows=[], ticks=[], start=full[0][0], windowNs=total(full);
let details=false, deviceView=false, selected=null, related=new Set(), edges=[], drag=null, cursor=null;
function devicesOnly(value) {
  deviceView=value;
  document.body.classList.toggle('deviceView',value);
  $('devicesOnly').setAttribute('aria-pressed',value);
  $('devicesOnly').textContent=value?'退出设备视图':'设备视图';
}
$('devicesOnly').hidden=!gpu;
$('devicesOnly').onclick=()=>{devicesOnly(!deviceView);scroller.scrollTop=0;layout()};
const x = t => left+(t-start)*width/windowNs;
const mini = t => left+t*width/span;
const timeAt = px => start+(px-left)*windowNs/width;
const clamp = (n,a,b) => Math.max(a,Math.min(b,n));
function setup(canvas,w,h) {
  const ratio = Math.min(devicePixelRatio || 1, 2);
  canvas.width = Math.round(w*ratio); canvas.height = Math.round(h*ratio);
  canvas.style.width=w+'px'; canvas.style.height=h+'px';
  const ctx=canvas.getContext('2d');
  ctx.scale(ratio,ratio);ctx.textBaseline='middle';
}
function layout() {
  const groups = new Map();
  for (const lane of data.lanes) {
    lane.row=null;
    if (deviceView && !lane.device) continue;
    if (lane.code==='00' && data.lanes.length>1) continue;
    if (hasPrimary && !details && (!primary.has(lane.code) || (lane.code==='02' && lane.depth)) && !lane.events.some(e=>related.has(e))) continue;
    if (!groups.has(lane.group)) groups.set(lane.group,[]);
    groups.get(lane.group).push(lane);
  }
  ticketKey.hidden=!groups.has('QUEUE');
  axis.style.height=axisH+'px';
  const available=Math.max(280,Math.floor(innerHeight-scroller.getBoundingClientRect().top-92));
  const n=[...groups.values()].reduce((a,g)=>a+g.length,0);
  rowH=clamp(Math.floor((available-groups.size*groupH)/(n || 1)),deviceView?19:26,46);
  let top=0; rows=[];
  for (const [group,lanes] of groups) {
    const label = group==='HOST' ? '主机调用与提交' : group==='QUEUE' ? '队列与票据' : '设备实测';
    let caption='';
    if (gpuCounts.has(group)) {
      const counts=gpuCounts.get(group);
      const d=data.perGpu[lanes[0].gpu];
      caption=`全程计算 ${time(d.kernelNs)}   ·   传输 ${time(d.copyNs)}   ·   同卡重叠 ${time(total(d.overlap))}      |      `+
        ['Kernel','H2D','D2H','P2P','D2D','H2H','其他传输','未分类'].filter(k=>counts.has(k))
        .map(k=>`${k}  ${count(counts.get(k))}`).join('     ·     ');
    }
    rows.push({group,label,caption,top,h:groupH}); top+=groupH;
    for (const lane of lanes) {
      lane.row={lane,top,h:rowH}; rows.push(lane.row);top+=rowH;
    }
  }
  height=Math.min(available,top);
  scroller.style.height=height+'px';$('spacer').style.height=(top-height)+'px';
  const w=scroller.clientWidth;
  left=w<1000 ? 175 : 212; width=w-left-margin;
  setup(axis,w,axisH);setup(tracks,w,height);
  // The full-trace overview never changes while panning or zooming.
  setup(overviewImage,w,rulerY);paintOverview(overviewImage.getContext('2d'));
  draw();
}
function text(c,str,px,y,fill,size=12,weight=500,align='left') {
  c.font=`${weight} ${size}px ${font}`; c.fillStyle=fill; c.textAlign=align;c.fillText(str,px,y);
}
function fit(c,str,max) {
  if (c.measureText(str).width<=max) return str;
  let lo=0,hi=str.length;
  while (hi-lo>1) {
    const mid=(lo+hi)>>1;
    if (c.measureText(str.slice(0,mid)+'…').width <= max) lo=mid; else hi=mid;
  }
  return lo > 1 ? str.slice(0,lo)+'…' : '';
}
function rect(c,fill,x,y,w,h) {c.fillStyle=fill;c.fillRect(x,y,w,h)}
function paintOverview(c) {
  text(c,'全程概览',17,16,'#2c405e',13,600);
  text(c,gpu?'Kernel / Transfer':'主机活动',17,34,'#667791',12);
  rect(c,'#eef3fa',left,9,width,31);
  for (const [a,b] of data.phases.initialization?.ranges || []) rect(c,color.vm,mini(a),12,Math.max(1,mini(b)-mini(a)),25);
  const summary=gpu ? [data.kernel,data.copy] : [];
  summary.forEach((ranges,i)=>{
    for (const [a,b] of ranges) rect(c,i?color.copy:color.kernel,mini(a),12+i*14,Math.max(1,mini(b)-mini(a)),11);
  });
  if (!gpu) for (const lane of data.lanes) if (lane.code!=='00') for (const e of lane.events)
    rect(c,color[e.kind],mini(e.t),14,Math.max(1,e.d*width/span),20);
}
// Device gaps are across ALL streams. The preceding stream operation is
// instead keyed by CUDA context + stream, not by Perfetto slice depth.
const measure=$('measure'), gapScope=$('gapScope');
const bubbles=new Map(), allGaps=[], deviceWork=new Map();
let scopedLevels=data.levels;
let peakRun, rankedGaps=[], selectedGap=null;
const endOf=e=>e.t+e.d;
function indexDevices() {
  if (!parallel) return;
  $('parallel').hidden=$('loadStats').hidden=false;
  if (parallel.peak_ready_heads!==null) el(measure,'option','就绪待取队首').value='5';
  const duration=parallel.end_ns-parallel.start_ns;
  const balance=parallel.compute_balance;
  el($('loadStats'),'strong',`全程负载 · 计算均衡度 ${balance===null?'—':(100*balance).toFixed(1)+'%'}（各卡计算时间均值 / 最大值）`);
  el($('loadStats'),'small','　空白只表示未记录到 Kernel / Transfer，含调用首尾；气泡只取两次活动之间。计算覆盖率不是 SM 利用率。');
  const byGpu=new Map();
  for (const lane of data.lanes) if (lane.device) {
    if (!byGpu.has(lane.gpu)) byGpu.set(lane.gpu,[]);
    const entries=byGpu.get(lane.gpu);
    for (const e of lane.events) if (e.d>0 && e.t<parallel.end_ns && endOf(e)>parallel.start_ns) entries.push(e);
  }
  for (const [id,stats] of Object.entries(parallel.per_gpu)) {
    el(gapScope,'option',`GPU ${id}`).value=id;
    const gaps=[], streams=new Map(), compute=[], busy=[];
    deviceWork.set(id,{compute,busy});
    function extend(intervals,e) {
      const tail=intervals.at(-1);
      if (tail && tail[1]>=e.t) tail[1]=Math.max(tail[1],endOf(e));
      else intervals.push([e.t,endOf(e)]);
    }
    let tail;
    for (const e of (byGpu.get(+id)||[]).sort((a,b)=>a.t-b.t || a.id-b.id)) {
      extend(busy,e);if (e.kind==='kernel') extend(compute,e);
      const key=(e.args.context??'')+'/'+e.lane.stream, prev=streams.get(key);
      if (prev && endOf(prev)<=e.t) e.previous=prev;
      if (!prev || endOf(prev)<=endOf(e)) streams.set(key,e);
      if (tail && endOf(tail)<e.t) {
        const gap={id,a:endOf(tail),b:e.t,before:tail,after:e,d:e.t-endOf(tail)};
        gaps.push(gap);allGaps.push(gap);
      }
      if (!tail || endOf(tail)<=endOf(e)) tail=e;
    }
    bubbles.set(+id,gaps);
    const row=el($('loadStats'),'div','');el(row,'b',`GPU ${id}`);
    const bar=el(row,'meter','');bar.value=stats.kernel_ns/duration;
    el(row,'span',`计算覆盖 ${(100*bar.value).toFixed(1)}%`);
    el(row,'span',`空白 ${time(stats.idle_ns)}`);el(row,'span',`${count(stats.bubbles)} 处内部气泡`);
    if (gaps.length) el(row,'button',`最长 ${time(stats.longest_bubble_ns)} →`).onclick=()=>{
      $('diagnosis').open=false;
      if (currentPhase!=='invoke') applyPhase('invoke');
      gapScope.value=id;chooseGaps();openGap(rankedGaps[0]);
    };
  }
  allGaps.sort((a,b)=>b.d-a.d || a.a-b.a);
}
function chooseGaps() {
  // Keep both actual endpoints; never manufacture a gap or a causal
  // successor by clipping to a phase boundary or concatenating two pieces.
  rankedGaps=allGaps.filter(g=>{
    if (gapScope.value!=='all' && g.id!==gapScope.value) return false;
    const r=mask[firstAfter(mask,g.a+1,r=>r[1])];
    return r && r[0]<=g.a && r[1]>=g.b;
  });
  $('bubble').disabled=!rankedGaps.length;$('nextBubble').disabled=rankedGaps.length<2;
  $('bubble').textContent=rankedGaps.length?`最长完整气泡 ${time(rankedGaps[0].d)}`:'范围内无完整气泡';
}
function openGap(g) {
  if (!g) return;
  select(g.after,g);focus(g.a,g.b);
}
gapScope.onchange=chooseGaps;
$('bubble').onclick=()=>openGap(rankedGaps[0]);
$('nextBubble').onclick=()=>openGap(rankedGaps[(rankedGaps.indexOf(selectedGap)+1)%rankedGaps.length]);
measure.onchange=()=>drawAxis();
$('busyPeak').onclick=()=>{if (peakRun) {select(null);focus(...peakRun)}};
// Keep whole device samples only. Clipping a memcpy would require guessing
// how many bytes had already moved at the boundary of the selected window.
const bwPath=$('bwPath');
for (const path of [...copyPaths].sort()) el(bwPath,'option',path).value=path;
bwPath.hidden=!copyPaths.size;bwPath.onchange=drawBandwidth;
let samples=[], partialCopies=0;
function locateCopy(parent,e) {
  const button=el(parent,'button',`${rate(e.bandwidth_gb_s)} ↗`);
  button.title=`${e.path} · ${time(e.d)} · ${describe(e)}`;
  button.onclick=()=>{select(e);focus(e.t,endOf(e));$('selection').scrollIntoView({block:'start'})};
}
// A dense trace can have thousands of identical-size copies in a single row.
// Expand on demand so even sub-pixel events can be selected individually.
function copyDetails(tr,items) {
  const toggle=el(el(tr,'td',''),'button',count(items.length));
  toggle.setAttribute('aria-expanded',false);toggle.title='按耗时从长到短查看每次拷贝';
  let detail;
  toggle.onclick=()=>{
    if (detail) {detail.remove();detail=null;toggle.setAttribute('aria-expanded',false);return}
    toggle.setAttribute('aria-expanded',true);
    detail=document.createElement('tr');tr.after(detail);
    const cell=el(detail,'td','');cell.colSpan=8;
    items.sort((a,b)=>b.d-a.d || a.t-b.t);
    let i=0;
    function more() {
      const limit=Math.min(i+50,items.length);
      for (;i<limit;i++) {
        const e=items[i],line=el(cell,'div','','sample');
        el(line,'span',`开始 ${time(e.t)}`).title=`${count(e.t)} ns`;
        el(line,'span',e.path);el(line,'span',e.args.purpose||e.name);
        el(line,'span',e.args.job?`Job ${e.args.job}`:`Stream ${e.lane.stream}`);
        el(line,'span',time(e.d));locateCopy(line,e);
      }
      if (i<items.length) {
        const next=el(cell,'button',`继续显示 · 剩余 ${count(items.length-i)} 次`);
        next.onclick=()=>{next.remove();more()};
      }
    }
    more();
  };
}
function drawBandwidth() {
  const rows=$('bwRows'), summary=$('bwSummary'), groups=new Map();
  rows.replaceChildren();summary.replaceChildren();
  let valid=0,missing=0;
  function add(row,e) {
    row.ns+=e.d;row.bytes+=BigInt(e.args.bytes);
  }
  for (const e of samples) {
    if (bwPath.value && e.path!==bwPath.value) continue;
    if (e.bandwidth_gb_s==null) {missing++;continue}
    valid++;
    const dir=e.direction,size=BigInt(e.args.bytes);
    if (!groups.has(dir)) groups.set(dir,{ns:0,bytes:0n,sizes:new Map()});
    const group=groups.get(dir);
    if (!group.sizes.has(size)) group.sizes.set(size,{ns:0,bytes:0n,items:[],slowest:e});
    const row=group.sizes.get(size);
    add(group,e);add(row,e);row.items.push(e);
    if (row.slowest.d<e.d) row.slowest=e;
  }
  const observed=data.phases[currentPhase]?.source==='legacy_copy'?'观测 · ':'';
  $('bwScope').textContent=`${observed}${phaseNames[currentPhase]} · ${count(valid)} 次有效拷贝`;
  const notes=[];
  if (!hasDeviceTime) notes.push('未采集该范围的 GPU 拷贝；不能用主机提交耗时推算设备带宽。');
  else {
    if (!valid) notes.push('所选范围和路径没有可计算带宽的完整拷贝。');
    notes.push('平均带宽 = 总字节数 ÷ 各次设备耗时之和（GB/s，十进制）。并发拷贝分别计时，不代表链路总吞吐。');
    if (partialCopies) notes.push(`全部路径排除 ${count(partialCopies)} 次跨界拷贝。`);
    if (missing) notes.push(`所选路径跳过 ${count(missing)} 次字节数或耗时无效的拷贝。`);
    if (warnings.length) notes.push('记录不完整，仅统计可用样本。');
  }
  $('bwNote').textContent=notes.join(' ');$('bwScroll').hidden=summary.hidden=!valid;
  for (const [code,label] of Object.entries(data.directions)) {
    const group=groups.get(code);if (!group) continue;
    const title=`${label} · ${code}`;
    el(el(summary,'span',title+'　'),'b',rate(Number(group.bytes)/group.ns));
    for (const [size,row] of [...group.sizes].sort(([a],[b])=>a<b?-1:a>b?1:0)) {
      const tr=el(rows,'tr','');
      el(tr,'td',title);el(tr,'td',bytes(size)).title=`${count(size)} B`;
      copyDetails(tr,row.items);el(tr,'td',bytes(row.bytes)).title=`${count(row.bytes)} B`;
      el(tr,'td',time(row.ns)).title=`${count(row.ns)} ns`;el(tr,'td',time(row.ns/row.items.length));
      el(el(tr,'td',''),'b',rate(Number(row.bytes)/row.ns));
      locateCopy(el(tr,'td',''),row.slowest);
    }
  }
  $('bwScroll').scrollTop=0;
}
// Snapshot the range explicitly: following links and zooming to a bottleneck
// must not silently change the accounting denominator.
const phaseNames={invoke:'完整 Invoke',initialization:'初始化',vm_initialization:'VM 初始化',
                  upload:'输入上传',execution:'Execution',compute:'去上传 / 下载',download:'结果下载',custom:'自定义'};
const phaseButtons=new Map();
function account(key,selection) {
  currentPhase=key;mask=selection.ranges;
  const ns=total(mask), init=key==='initialization' || key==='vm_initialization';
  hasDeviceTime=gpu && !init;
  for (const [k,button] of phaseButtons) button.setAttribute('aria-pressed',k===key);
  const notes=[];
  const ready=data.phases.download?.result_ready_ns;
  if (!session[0]?.args.phase_version) notes.push('旧 Trace · 仅观测范围：未采集初始化，上传 / 下载只计实测拷贝，不等于 Runtime 阶段');
  else if (init) notes.push('Session 打开只记录主机边界，VM 初始化是其子区间；没有初始化 GPU 活动数据');
  else {
    if (key==='execution') notes.push('Invoke 扣除下载，含输入上传、等待结果就绪与收尾');
    if (key==='compute') notes.push('Execution 再扣除上传区间，并非纯 Kernel 时间');
    if (key==='download') notes.push('从结果就绪开始，含主机分配和拷贝完成等待，不含等待前驱');
    if (ready?.length && ['invoke','execution','download'].includes(key))
      notes.push(ready.length===1?`结果就绪：Invoke + ${time(ready[0]-full[0][0])}`:`${ready.length} 次结果就绪，按次扣除下载`);
    if (data.phases.upload?.source==='completion') notes.push('上传结束取主机观察到完成的时刻（上界）');
    else if (key==='upload') notes.push('按批次统计至最后一次输入拷贝结束，调用开头的上传批次从 Invoke 起点算起');
    if (key==='invoke') notes.push('初始化与预热不计入 Invoke，缩放不改变统计范围');
  }
  if (data.phases.upload?.kernel_overlap_ns) notes.push(`上传区间含 ${time(data.phases.upload.kernel_overlap_ns)} Kernel 活动`);
  if (mask.length>1) notes.push(`合计 ${count(mask.length)} 段，灰色区间不计入`);
  if (key==='custom') notes.push('自定义区间已固定，重新点「按当前窗口统计」可更新');
  $('phaseNote').toggleAttribute('data-observed',!session[0]?.args.phase_version || selection.source==='completion');
  $('phaseNote').textContent=notes.join(' · ') || '初始化与预热不计入 Invoke。缩放只改视图，点「按当前窗口统计」更新统计范围。';
  durationCard.firstElementChild.textContent=phaseNames[key]+' · 时长';
  setCard(durationCard,time(ns),selection.source==='legacy_copy'?'旧 Trace · 观测范围':`${count(mask.length)} 段 · 墙钟时间`,`${count(ns)} ns`);
  let amount=0n, known=0, partial=0;
  samples=[];
  const counts={kernel:0,copy:0};
  if (hasDeviceTime) for (const lane of data.lanes) if (lane.device) {
    let i=0;
    for (const e of lane.events) {
      while (i<mask.length && mask[i][1]<=e.t) i++;
      if (i===mask.length) break;
      if (!e.d) {
        if (e.kind==='copy' && e.t>=mask[i][0]) samples.push(e);
        continue;
      }
      if (endOf(e)<=mask[i][0]) continue;
      counts[e.kind]++;
      if (e.kind!=='copy') continue;
      if (e.t<mask[i][0] || endOf(e)>mask[i][1]) partial++;
      else {
        samples.push(e);
        if (/^\d+$/.test(e.args.bytes)) {amount+=BigInt(e.args.bytes);known++}
      }
    }
  }
  for (const [kind,card] of [['kernel',kernelCard],['copy',copyCard]]) {
    const busy=total(clip(data[kind]));
    setCard(card,hasDeviceTime?time(busy):'—',hasDeviceTime?`${count(counts[kind])} 条相交记录`:'未采集设备活动',`${count(busy)} ns`);
  }
  const byteDetail=partial?`不含 ${count(partial)} 条跨界拷贝`:`${count(known)} 条完整且字节已知`;
  setCard(byteCard,known?bytes(amount):'—',hasDeviceTime?byteDetail:'未采集设备活动',`${count(amount)} B`);
  partialCopies=partial;drawBandwidth();
  updateOverlap();chooseGaps();
  scopedLevels=mask===full?data.levels:clip(data.levels);
  const load=$('phaseLoad');load.hidden=!scopedLevels.length;
  if (!gpu && !init) {
    load.hidden=false;
    load.textContent='主机活动并集（可能重叠）　'+Object.entries({...data.host,pread:data.reads})
      .map(([name,items])=>`${name} ${time(total(clip(items)))}`).join('　·　');
    return;
  }
  if (load.hidden) return;
  let area=0,peak=0,idle=0,concurrent=0;
  for (const [a,b,n,k,busy] of scopedLevels) {
    area+=n*(b-a);peak=Math.max(peak,k);if (!busy) idle+=b-a;if (k>=2) concurrent+=b-a;
  }
  const cards=[];
  let maxWork=0;
  for (const [id,work] of deviceWork) {
    const coverage=total(clip(work.compute)), idle=ns-total(clip(work.busy));
    maxWork=Math.max(maxWork,coverage);
    cards.push(`GPU ${id} ${(100*coverage/ns).toFixed(1)}% / ${time(idle)}`);
  }
  const balance=maxWork?(100*area/deviceWork.size/maxWork).toFixed(1)+'%':'—';
  load.textContent=`平均计算 ${(area/ns).toFixed(2)} 卡 · 均衡度 ${balance} · 峰值 ${peak} Kernel · ≥2 Kernel ${(100*concurrent/ns).toFixed(1)}% · 全卡空白 ${time(idle)}　｜　计算覆盖 / 空白：${cards.join('　')}`;
}
function applyPhase(key,selection=data.phases[key]) {
  $('bounds').hidden=true;
  if (deviceView) devicesOnly(false);
  account(key,selection);
  start=mask[0][0];windowNs=mask.at(-1)[1]-start;
  scroller.scrollTop=0;select(null);
}
function custom(a,b) {
  const [[lo,hi]]=full;
  if (!Number.isSafeInteger(a) || !Number.isSafeInteger(b) || a<lo || b>hi || a>=b) {
    $('bounds').hidden=false;$('boundsError').textContent=`请输入 Invoke 内的非空区间：${lo} ≤ 起点 < 终点 ≤ ${hi}`;
    layout();return;
  }
  $('boundsError').textContent='';applyPhase('custom',{ranges:[[a,b]]});
}
function setupPhases() {
  const bar=$('phases');
  for (const [k,name] of Object.entries(phaseNames)) {
    if (k==='custom') continue;
    const p=data.phases[k];
    if (k==='vm_initialization' && !p) continue;
    const label=p?.source==='legacy_copy'?'观测 · '+name:name;
    const button=el(bar,'button',label+(p?' '+time(p.ns):' —'));
    button.dataset.phase=k;phaseButtons.set(k,button);button.disabled=!p?.ns;
    button.title=p?`${count(p.ns)} ns · ${p.source==='legacy_copy'?'仅观测范围':name}`:'没有可用边界';
    button.onclick=()=>applyPhase(k);
  }
  const snapshot=el(bar,'button','按当前窗口统计');snapshot.id='useWindow';phaseButtons.set('custom',snapshot);
  snapshot.onclick=()=>custom(start,start+windowNs);
  const edit=el(bar,'button','输入区间…');edit.id='editWindow';edit.onclick=()=>{
    $('bounds').hidden=!$('bounds').hidden;$('boundsError').textContent='';
    $('fromNs').value=start;$('toNs').value=start+windowNs;layout();
  };
  $('bounds').onsubmit=ev=>{ev.preventDefault();custom($('fromNs').valueAsNumber,$('toNs').valueAsNumber)};
  account('invoke',data.phases.invoke || {ranges:full});
}
function levelAt(px,py) {
  if (!parallel || py<108 || px<left || px>=left+width) return;
  const t=Math.floor(timeAt(px)),r=scopedLevels[firstAfter(scopedLevels,t+1,r=>r[1])];
  if (r && r[0]<=t) return r;
}
// Window statistics use exact intervals, even at full zoom-out. Only the
// graph uses the maximum value in each screen pixel to preserve short peaks.
function drawConcurrency(c) {
  const col=+measure.value,label=measure.selectedOptions[0].textContent;
  const runs=scopedLevels,from=firstAfter(runs,start+1,r=>r[1]),right=start+windowNs;
  const bins=new Float64Array(Math.ceil(width));
  let area=0,length=0,peak=0,concurrent=0,idle=0,segment;
  peakRun=null;
  for (let i=from;i<runs.length && runs[i][0]<right;i++) {
    const r=runs[i],a=Math.max(start,r[0]),b=Math.min(right,r[1]),n=r[col];
    area+=n*(b-a);length+=b-a;
    if (r[3]>=2) concurrent+=b-a;
    if (!r[4]) idle+=b-a;
    if (n>peak) {peak=n;peakRun=null;segment=null}
    if (!n || n!==peak) segment=null;
    else {
      if (segment && segment[1]===a) segment[1]=b;else segment=[a,b];
      if (!peakRun || segment[1]-segment[0]>peakRun[1]-peakRun[0]) peakRun=segment;
    }
    for (let j=Math.floor(x(a)-left),end=Math.ceil(x(b)-left);j<end;j++) bins[j]=Math.max(n,bins[j]);
  }
  $('busyPeak').disabled=!peakRun;
  $('windowStats').textContent=length ? `${phaseNames[currentPhase]} ∩ 窗口 · 平均 ${(area/length).toFixed(2)} · 峰值 ${peak}　≥2 Kernel ${(100*concurrent/length).toFixed(1)}%　全卡空白 ${time(idle)}` : '窗口内无所选范围的设备采集';
  const max=col===2 || col===4 ? Object.keys(parallel.per_gpu).length : Math.max(1,peak);
  rect(c,'#f1f7f7',0,108,axis.clientWidth,42);text(c,label,17,128,'#245451',13,600);
  text(c,`0–${max}`,left-14,128,'#395f64',12,500,'right');
  for (let i=0;i<bins.length;i++) if (bins[i]) {
    const h=32*bins[i]/max;rect(c,col===5?'#8067c4':'#26847e',left+i,145-h,1,h);
  }
}
function gapAt(px,py) {
  if (!parallel || px<left || px>=left+width) return;
  const lane=rows.find(r=>r.top<=py+scroller.scrollTop && r.top+r.h>py+scroller.scrollTop)?.lane;
  if (!lane?.device) return;
  const gs=bubbles.get(lane.gpu),t=Math.floor(timeAt(px)),g=gs[firstAfter(gs,t+1,g=>g.b)];
  return g && g.a<=t ? g : null;
}
function drawAxis() {
  const c=axis.getContext('2d');
  rect(c,'#fff',0,0,axis.clientWidth,axisH);
  c.drawImage(overviewImage,0,0,axis.clientWidth,rulerY);
  const l=mini(start),r=mini(start+windowNs);
  rect(c,'#edf2f8cc',left,8,l-left,33);rect(c,'#edf2f8cc',r,8,left+width-r,33);
  c.strokeStyle='#4960b4';c.lineWidth=1;c.strokeRect(l+.5,7.5,Math.max(1,r-l-1),34);
  for (const px of [l,r]) {rect(c,'#4960b4',px-3,14,6,21);rect(c,'white',px-.5,20,1,9)}
  rect(c,'#f5f8fc',0,rulerY,axis.clientWidth,33);
  text(c,'轨道',17,65,'#5b6b84',12,600);text(c,'记录数',left-14,65,'#64758d',12,500,'right');
  const raw=windowNs*106/width,base=10**Math.floor(Math.log10(raw));
  const step=Math.max(1,[1,2,5,10].find(v=>v*base>=raw)*base);
  const [div,suffix]=unit(Math.max(step,start+windowNs));
  const precision=Math.max(0,Math.ceil(Math.log10(div/step)));
  ticks=[];
  for (let t=Math.ceil(start/step)*step;t<=start+windowNs;t+=step) {
    const px=Math.round(x(t));ticks.push(px);
    const label=`${+(t/div).toFixed(precision)} ${suffix}`;
    if (px+label.length*7<left+width+margin) text(c,label,px+4,64,'#536580',12);
    rect(c,'#aabad1',px,74,1,8);
  }
  if (gpu) {
    rect(c,'#fff5f9',0,82,axis.clientWidth,26);
    text(c,activeMode.label,17,95,color.overlap,12,600);
    text(c,`${count(ranges.length)} 段`,left-14,95,color.overlap,12,500,'right');
    for (let i=firstAfter(ranges,start,v=>v[1]);i<ranges.length && ranges[i][0]<start+windowNs;i++) {
      const [a,b]=ranges[i],p=Math.max(left,x(a));
      rect(c,color.overlap,p,89,Math.max(1,Math.min(left+width,x(b))-p),12);
    }
  }
  if (parallel) drawConcurrency(c);
  rect(c,'#dbe4f0',0,axisH-1,axis.clientWidth,1);
}
function firstAfter(items,t,end) {
  let lo=0,hi=items.length;
  while (lo<hi) {const i=(lo+hi)>>1;if (end(items[i])<t) lo=i+1;else hi=i}
  return lo;
}
function drawEvent(c,e,cy,h,next) {
  const x0=Math.max(left,x(e.t)),x1=Math.min(left+width,x(e.t+e.d)),w=x1-x0;
  if (e.d && w<=0) return;
  const active=related.has(e);
  c.globalAlpha=selected && !active ? .28 : 1;
  const fill=color[e.kind];
  if (!e.d) {
    const r=active?6:4;
    c.fillStyle=fill;c.beginPath();c.moveTo(x0,cy-r);c.lineTo(x0+r,cy);c.lineTo(x0,cy+r);c.lineTo(x0-r,cy);c.closePath();c.fill();
    const gap=Math.min(left+width,next?x(next.t):Infinity)-x0;
    if (gap>42) {
      c.font=`600 12px ${font}`;
      text(c,fit(c,e.label,gap-16),x0+9,cy,fill,12,600);
    }
  } else {
    const gap=w>=5?1:0;
    if (w>=8) {
      c.fillStyle=fill;c.beginPath();c.roundRect(x0,cy-h/2,w-gap,h,3);c.fill();
    } else rect(c,fill,x0,cy-h/2,Math.max(1,w-gap),h);
    if (w>35 && h>=14) {
      c.font=`600 12px ${font}`;
      const compact=e.kind==='copy' && c.measureText(e.label).width>w-12;
      const label=compact ? `${e.name.split(' ')[0]} · ${rate(e.bandwidth_gb_s)}` : e.label;
      text(c,fit(c,label,w-12),x0+6,cy,'white',12,600);
    }
  }
  if (active) {
    c.strokeStyle=e===selected?'#16233c':'#3259aa';c.lineWidth=e===selected?2.5:1;
    c.strokeRect(x0-1,cy-h/2-2,Math.max(3,w+1),h+4);
  }
  c.globalAlpha=1;
}
function drawRows() {
  const c=tracks.getContext('2d'), top=scroller.scrollTop;
  rect(c,'white',0,0,tracks.clientWidth,height);
  for (const row of rows) {
    const y=row.top-top,cy=y+row.h/2;
    if (y+row.h<=0 || y>=height) continue;
    if (row.group) {
      rect(c,'#eaf0f8',0,y,tracks.clientWidth,row.h);
      text(c,row.group,17,cy,'#293c5d',13,700);
      text(c,row.label,85,cy,'#5b6f8d',12);
      if (row.caption) text(c,row.caption,left+4,cy,'#526682',12,600);
      continue;
    }
    const lane=row.lane;
    if (selectedGap && lane.gpu===+selectedGap.id) {
      const a=Math.max(left,x(selectedGap.a)),b=Math.min(left+width,x(selectedGap.b));
      if (a<b) rect(c,'#ffebc5',a,y,b-a,row.h-1);
    }
    rect(c,'#f8fafd',0,y,left,row.h);rect(c,'#e7edf5',0,y+row.h-1,tracks.clientWidth,1);
    rect(c,'#dce4f0',left-1,y,1,row.h);
    for (const px of ticks) rect(c,'#e1e8f2',px,y,1,row.h-1);
    c.font=`600 12px ${font}`;
    text(c,fit(c,lane.label,left-82),20,cy,'#364963',12,600);
    text(c,count(lane.events.length),left-14,cy,'#75859c',12,500,'right');
    const first=firstAfter(lane.events,start,e=>e.t+e.d);
    for (let i=first;i<lane.events.length && lane.events[i].t<=start+windowNs;i++)
      drawEvent(c,lane.events[i],cy,Math.min(29,row.h-10),lane.events[i+1]);
  }
  c.save();c.beginPath();c.rect(left,0,width,height);c.clip();
  for (const [a,b,role] of edges) {
    if (!a.lane.row || !b.lane.row) continue;
    const x0=x(a.t),x1=x(b.t),y0=a.lane.row.top+rowH/2-top,y1=b.lane.row.top+rowH/2-top;
    const dir=Math.sign(y1-y0);
    c.beginPath();c.moveTo(x0,y0);c.bezierCurveTo(x0,(y0+y1)/2,x1,(y0+y1)/2,x1,y1);
    const ink=role==='last'?'#d16b00':role==='earlier'?'#738196':'#17243c';
    c.save();if (role==='earlier') c.setLineDash([4,4]);
    c.strokeStyle='white';c.lineWidth=4;c.stroke();c.strokeStyle=ink;c.lineWidth=role==='last'?2.6:1.7;c.stroke();
    c.translate(x1,y1);c.rotate(dir*Math.PI/2);
    c.beginPath();c.moveTo(0,0);c.lineTo(-8,-5);c.lineTo(-8,5);c.closePath();c.fillStyle=ink;c.fill();c.restore();
  }
  c.restore();
  if (currentPhase!=='invoke' || start<full[0][0] || start+windowNs>full[0][1]) {
    let last=left;
    for (const [a,b] of mask) {
      const px=clamp(x(a),left,left+width);
      if (px>last) rect(c,'#c6d1e595',last,0,px-last,height);
      last=clamp(x(b),left,left+width);
    }
    if (last<left+width) rect(c,'#c6d1e595',last,0,left+width-last,height);
  }
  if (drag && drag.mode==='select') {
    const a=Math.min(drag.x,drag.last),w=Math.abs(drag.last-drag.x);
    rect(c,'#3b62d329',a,0,w,height);rect(c,'#4262bb',a,0,1,height);rect(c,'#4262bb',a+w,0,1,height);
  } else if (cursor!==null) rect(c,'#17243c70',cursor,0,1,height);
}
function draw() {
  $('zoom').textContent=`${+(span/windowNs).toFixed(1)}×`;
  $('range').textContent=`${time(start)} – ${time(start+windowNs)} · 窗口 ${time(windowNs)}`;
  $('minus').disabled=$('reset').disabled=windowNs===span;
  $('plus').disabled=windowNs<=1;
  $('useWindow').disabled=start<full[0][0] || start+windowNs>full[0][1];
  drawAxis(); drawRows();
}
function view(a,range) {
  windowNs=clamp(Math.round(range),1,span);start=clamp(Math.round(a),0,span-windowNs);
  tip.hidden=true;cursor=null;draw();
}
function zoom(factor,at=.5) {const w=clamp(Math.round(windowNs*factor),1,span);view(start+(windowNs-w)*at,w)}
function panBy(fraction) {
  if (windowNs===span || !fraction) return;
  const shift=Math.sign(fraction)*Math.max(1,Math.round(Math.abs(fraction)*windowNs));
  view(start+shift,windowNs);
}
function focus(a,b) {const w=Math.min(span,Math.max(100,(b-a)*3));view((a+b-w)/2,w)}
function hit(px,py) {
  const row=rows.find(r=>r.top<=py+scroller.scrollTop && r.top+r.h>py+scroller.scrollTop);
  if (!row?.lane || px<left || px>left+width) return null;
  const es=row.lane.events,t=timeAt(px),p=4*windowNs/width;
  let best=null,distance=Infinity;
  for (let i=firstAfter(es,t-p,e=>e.t+e.d);i<es.length && es[i].t<=t+p;i++) {
    const e=es[i],d=Math.max(0,e.t-t,t-e.t-e.d);
    if (d<distance && d <= (e.d?p/2:p)) {best=e;distance=d}
  }
  return best;
}
function overlapAt(px,py) {
  if (py<82 || py>=108 || px<left || px>left+width) return;
  const t=timeAt(px),item=ranges[firstAfter(ranges,t,r=>r[1])];
  if (item && item[0]<=t && t<item[1]) return item;
}
function describe(e) {
  const where=e.lane.code==='40'?e.lane.label:e.lane.name.slice(3);
  const id=e.args.job?`Job ${e.args.job}`:e.args.call?`Call ${e.args.call}`:'';
  return `${where} · ${e.name}`+(id?' / '+id:'');
}
function dependency(a,b) {
  if (a.name!=='Publish' || b.name!=='Take' || b.args.wait_publish_ns===undefined) return '';
  // Only the last publication that moves readiness past the FIFO head counts.
  return +b.args.wait_publish_ns>0 && a.t===b.t-Number(b.args.ready_to_take_ns) ? 'last':'earlier';
}
function loadSummary(l) {
  const parts=[];
  if (l.reads.length) {
    const readNs=l.reads.reduce((n,r)=>n+r.d,0);
    const size=l.reads.reduce((n,r)=>n+Number(r.args.bytes),0);
    parts.push(`pread ${l.reads.length} 块 · ${bytes(size)} · ${time(readNs)}`);
    if (l.reads.length<=8) parts.push(l.reads.map(r=>bytes(r.args.bytes)).join(' + '));
    parts.push(`Staging 检查 ${time(l.staging)}`);
  }
  if (l.issues) parts.push(`${l.issues} 次 Issue 入队`);
  return parts.join('　|　');
}
function tooltip(ev,e) {
  if (!e) {tip.hidden=true;return}
  const lines=[e.lane.code==='40'?e.lane.label:e.lane.name.slice(3),`开始   ${time(e.t)}   ·   ${count(e.t)} ns`,
    e.d ? `时长   ${time(e.d)}   ·   ${count(e.d)} ns` : '瞬时事件'];
  if (e.kind==='copy') lines.push(`${e.path} · 有效带宽 ${rate(e.bandwidth_gb_s)}`);
  if (phases.has(e.name)) lines.push(phases.get(e.name));
  const load=loads.get(e.args.call);
  if (load && load.event===e) lines.push(loadSummary(load));
  const info=[];
  for (const [k,v] of Object.entries(e.args)) {
    if (['device','stream','kind'].includes(k)) continue;
    const value=k==='bytes'?`${bytes(v)} (${count(Number(v))} B)`:k.endsWith('_ns')?time(+v):v;
    info.push(`${k.replace(/_ns$/,'')}  ${value}`);
  }
  for (let j=0;j<info.length;j+=2) lines.push(info.slice(j,j+2).join('    ·    '));
  if (e.from.length || e.to.length) lines.push(`Flow   ${e.from.length} 条入边 / ${e.to.length} 条出边`);
  showTip(ev,e.name,lines);
}
function showTip(ev,name,lines) {
  tip.hidden=false;
  tip.firstElementChild.textContent=name;
  tip.lastElementChild.textContent=lines.join('\n');
  tip.style.left=clamp(ev.clientX+16,6,innerWidth-tip.offsetWidth-8)+'px';
  tip.style.top=(ev.clientY+18+tip.offsetHeight>innerHeight?Math.max(5,ev.clientY-tip.offsetHeight-12):ev.clientY+18)+'px';
}
// Keep scheduling evidence separate from the raw Perfetto flows. In particular
// a FIFO predecessor is not a data producer, and Publish is not GPU completion.
const schedule=new Map(), callJobs=new Map(), hostSpans=[], trail=[];
function indexSchedule() {
  const takes=[];
  let longest;
  for (const [job,items] of jobs) {
    const take=items.find(e=>e.lane.code==='21' && e.name==='Take');
    const submit=items.find(e=>['10','11'].includes(e.lane.code));
    const issue=take?.from.find(e=>e.name==='Issue');
    const gate=take||submit;
    if (!gate) continue;
    const deps=gate.from.filter(e=>e.lane.code==='20' && e.name==='Publish').sort((a,b)=>b.t-a.t);
    const tickets=items.filter(e=>e.lane.code==='20' && e.name==='Publish');
    const waits=items.filter(e=>e.lane.code==='24');
    const activity=items.filter(e=>e.lane.device).sort((a,b)=>a.t-b.t);
    const pool=items.find(e=>e.lane.code==='23' && ['Pool exhausted','Comm priority'].includes(e.name));
    const node={job,gate,take,submit,issue,deps,tickets,waits,activity,pool};
    schedule.set(job,node);
    if (gate.args.call) {
      if (!callJobs.has(gate.args.call)) callJobs.set(gate.args.call,[]);
      callJobs.get(gate.args.call).push(node);
    }
    if (take) {
      takes.push(node);
      if (+take.args.wait_publish_ns>(longest?+longest.take.args.wait_publish_ns:0)) longest=node;
    }
  }
  const previous=new Map();
  for (const node of takes.sort((a,b)=>a.take.t-b.take.t || a.take.id-b.take.id)) {
    const {take,issue}=node, key=take.lane.name, prev=previous.get(key);
    if (prev && issue && +take.args.fifo_ns>0 && prev.t===issue.t+Number(take.args.fifo_ns)) node.fifo=prev;
    previous.set(key,take); // includes the shared Comm FIFO, not just its first queue
  }
  for (const lane of data.lanes) if (['02','03'].includes(lane.code) && !lane.depth)
    for (const e of lane.events) hostSpans.push(e);
  if (longest) {
    $('longWait').hidden=false;
    $('longWait').onclick=()=>{select(longest.activity[0]||longest.gate);fitEvents(jobs.get(longest.job))};
  }
}
function ticket(p) {return `Q${p.args.queue} #${p.args.epoch}`}
function sourcesOf(node) {
  const links=node.deps.map(p=>({event:p,role:dependency(p,node.gate)==='last'?'最后发布':'发布依赖',
    detail:`${ticket(p)} · ${time(p.t)}`,delay:dependency(p,node.gate)==='last'?+node.take.args.wait_publish_ns:0}));
  if (node.fifo) links.push({event:node.fifo,role:'同 FIFO 前项',detail:`出队 ${time(node.fifo.t)}`,delay:+node.take.args.fifo_ns});
  return links.sort((a,b)=>b.delay-a.delay);
}
function navigate(e) {
  trail.push({e:selected,g:selectedGap,start,windowNs,deviceView});
  select(e,null,true);
  if (e.t<start || e.t>start+windowNs) view(e.t-windowNs/2,windowNs);
}
$('historyBack').onclick=()=>{
  const last=trail.pop();devicesOnly(last.deviceView);select(last.e,last.g,true);view(last.start,last.windowNs);
};
function jumpButton(parent,event,label,cause=false) {
  const b=el(parent,'button',label+' ↗');b.title=describe(event)+' · '+time(event.t);
  if (cause) b.dataset.cause='1';
  b.onclick=()=>navigate(event);
}
// Breadth first, without a recursion limit. Expand each upstream Job only once
// but retain every incoming ticket, even at a fork/join or a multi-rank Job.
function* upstreamRows(root) {
  const seen=new Set([root.job]), queue=[{node:root,level:1}];
  for (const {node,level} of queue) for (const edge of sourcesOf(node)) {
    const parent=schedule.get(edge.event.args.job);
    yield {node,level,edge,parent};
    if (parent && !seen.has(parent.job)) {
      seen.add(parent.job);queue.push({node:parent,level:level+1});
    }
  }
}
function showChain(node) {
  const box=$('ancestors');box.replaceChildren();
  const rows=upstreamRows(node);
  function page() {
    for (let i=0;i<50;i++) {
      const {value,done}=rows.next();if (done) {layout();return}
      const {node:to,level,edge,parent}=value, p=edge.event;
      const line=el(box,'div','');
      el(line,'b',`第 ${level} 层 · Job ${to.job} ←`);
      jumpButton(line,p,`${edge.role} · Job ${p.args.job} / ${p.args.purpose||p.name}`,edge.delay>0);
      el(line,'span',edge.detail+(edge.delay?` · 该段 ${time(edge.delay)}`:''));
      if (parent?.activity.length) jumpButton(line,parent.activity[0],`首个设备活动 · ${time(parent.activity[0].t)}`);
    }
    const more=el(box,'button','继续展开上游…');more.onclick=()=>{more.remove();page()};layout();
  }
  page();
}
// An observed activity tail is a lower bound, not the Event timestamp. Never
// borrow another rank's GPU work for a multi-ticket or multi-stream job.
function singleStream(node) {
  if (!node?.tickets || node.tickets.length!==1 || !node.activity.length || Number(node.submit?.args.width)>1) return false;
  const first=node.activity[0];
  return node.activity.every(e=>e.lane.gpu===first.lane.gpu && e.args.context===first.args.context && e.lane.stream===first.lane.stream);
}
function waitEvidence(node,e) {
  if (!singleStream(node)) return [];
  const waits=[];
  for (const wait of node.waits) {
    const a=wait.args;
    if (a.dst_queue!==node.tickets[0].args.queue || wait.t>e.t) continue;
    const p=node.deps.find(p=>p.args.queue===a.src_queue && p.args.epoch===a.src_epoch);
    const src=p && schedule.get(p.args.job);
    if (!singleStream(src)) continue;
    const tail=src.activity.reduce((a,b)=>endOf(a)>endOf(b)?a:b);
    if (endOf(tail)<=e.t) waits.push(tail);
  }
  return waits.sort((a,b)=>endOf(b)-endOf(a));
}
// Partition a *measured* span once. End the API portion at device start if
// the GPU got going before the host returned. Overlapping predecessors are
// constraints on the same interval and must not be charged independently.
function delayParts(node,e,gap,api,waits) {
  const {take,issue,submit}=node, begin=issue||submit||api;
  const parts=[];
  if (!begin || !api || api.t>e.t || begin.t>api.t) return parts;
  let cursor=gap?gap.a:begin.t;
  function until(t,label,ink) {
    const end=Math.min(e.t,t);
    if (cursor<end) {parts.push({label,ink,a:cursor,b:end,d:end-cursor});cursor=end}
  }
  until(begin.t,issue?'尚未入队':submit?'尚未提交':'发射调用前',color.vm);
  if (take && issue && take.args.fifo_ns!==undefined) {
    const head=issue.t+Number(take.args.fifo_ns);
    until(head,'FIFO',color.ticket);
    until(head+Number(take.args.wait_publish_ns),'等前驱发布','#d47b1f');
    until(take.t,'就绪待取','#ac72b9');
  }
  if (node.pool && endOf(node.pool)<=api.t) {
    until(node.pool.t,'预留前',color.submit);
    until(endOf(node.pool),node.pool.name==='Comm priority'?'通信优先':'事件池不足',color.wait);
  }
  until(api.t,node.pool?'预留后至发射':take?'出队至发射':'提交至发射',color.submit);
  until(endOf(api),api.lane.code==='26'?'API 内':'发射调用内','#467dbf');
  const stream=e.previous?endOf(e.previous):0, fence=waits.length?endOf(waits[0]):0;
  until(Math.min(stream,fence),'同流与跨流前驱重叠','#317b7d');
  until(stream,'同流前项未结束',color.kernel);
  until(fence,'跨流前驱活动未结束','#bf602e');
  until(e.t,'未解释间隙',color.other);
  return parts;
}
function why(e) {
  // Host-staged copies can have a real launch but no Scheduler Job.
  const node=schedule.get(e.args.job) || (e.lane.device?{deps:[],waits:[]}:null);
  const children=e.lane.code==='01' && callJobs.get(e.args.call);
  if (!node && !children) return;
  const title=$('whyTitle'),box=$('evidence'),bar=$('bar'),parts=$('parts'),chain=$('chain');
  $('why').hidden=false;
  $('ancestors').hidden=true;chain.setAttribute('aria-expanded','false');chain.hidden=true;
  box.replaceChildren();parts.replaceChildren();bar.replaceChildren();bar.hidden=true;
  if (!node) {
    title.textContent=`本次调用 · ${children.length} 个 Job`;
    for (const child of children) jumpButton(box,child.activity[0]||child.gate,`Job ${child.job}`);
    return;
  }
  const links=sourcesOf(node);
  title.textContent=`调度前驱 · Job ${node.job} · ${node.deps.length} 张发布票据`;
  if (links.length) {
    chain.hidden=false;chain.textContent=`展开上游依赖 (${links.length})`;
    chain.onclick=()=>{
      const open=$('ancestors').hidden;$('ancestors').hidden=!open;
      chain.setAttribute('aria-expanded',open);chain.textContent=open?'收起上游':`展开上游依赖 (${links.length})`;
      if (open) showChain(node);else layout();
    };
  }
  for (const {event,role,delay} of links.slice(0,4)) {
    const q=event.name==='Publish'?` · Q${event.args.queue}`:'';
    jumpButton(box,event,`${role} · Job ${event.args.job}${q}`,delay>0);
  }
  if (links.length>4) el(box,'span',`另 ${links.length-4} 项见上游依赖`);
  if (!e.lane.device) {
    if (node.activity.length) jumpButton(box,node.activity[0],`分析首个设备活动 · ${time(node.activity[0].t)}`);
    return;
  }
  if (!parallel) {el(box,'span','记录不完整，未推导设备间隙');return}
  const api=e.from.find(v=>['26','25','40'].includes(v.lane.code) && v.args.job===e.args.job && v.args.origin===e.args.origin);
  const waits=waitEvidence(node,e),gap=selectedGap;
  const slices=delayParts(node,e,gap,api,waits);
  const identity=node.job?`Job ${node.job}`:'无 Job 的直接发射';
  title.textContent=gap?`GPU ${gap.id} 气泡 ${time(gap.d)} · 至右侧首次活动`:`为什么此时执行？ · ${identity}`;
  if (gap) jumpButton(box,gap.before,'气泡左端');
  if (e.previous) jumpButton(box,e.previous,`同流前项 · Job ${e.previous.args.job||'—'} · 结束 ${time(endOf(e.previous))}`);
  if (waits.length) jumpButton(box,waits[0],`跨流前驱 · Job ${waits[0].args.job} · 观测活动至 ${time(endOf(waits[0]))}`);
  if (node.waits.length>waits.length) el(box,'span',`另 ${node.waits.length-waits.length} 次流等待未唯一匹配设备活动`);
  if (!slices.length) {el(box,'span','缺少可匹配的发射区间或跨度为零，仅展示依赖');return}
  const duration=e.t-slices[0].a;
  if (!gap) title.append(` · ${node.issue?'入队':node.submit?'提交':'发射'}至启动 ${time(duration)}`);
  const biggest=slices.reduce((a,b)=>a.d>=b.d?a:b);
  el(title,'span',`　最大区间：${biggest.label} ${time(biggest.d)}`);
  bar.hidden=false;
  for (const s of slices) {
    const item=el(parts,'span',''),key=el(item,'i','');key.style.background=s.ink;
    item.append(`${s.label} ${time(s.d)}`);
    const part=el(bar,'div','');part.style.background=s.ink;part.style.width=100*s.d/duration+'%';
    part.title=item.title=`${s.label} · ${time(s.a)} → ${time(s.b)} · ${count(s.d)} ns`;
  }
  if (gap && node.issue && gap.a<node.issue.t) {
    const spans=new Map();
    for (const h of hostSpans) {
      const d=Math.min(endOf(h),node.issue.t)-Math.max(h.t,gap.a);
      if (d<=0) continue;
      if (!spans.has(h.name)) spans.set(h.name,{sum:0,peak:0});
      const s=spans.get(h.name);s.sum+=d;
      if (d>s.peak) {s.best=h;s.peak=d}
    }
    for (const s of [...spans.values()].sort((a,b)=>b.sum-a.sum).slice(0,2))
      jumpButton(box,s.best,`入队前重叠 · ${s.best.name} 共 ${time(s.sum)}`);
  }
  el(parts,'small','实测区间，非可消除延迟');
}
function explain(e,jobEvents) {
  const box=$('breakdown');box.replaceChildren();
  const load=loads.get(e.args.call);
  if (load && load.event===e) {
    box.textContent=loadSummary(load);
    // Highlight the same call without inventing a flow from a read to a copy.
    for (const v of load.reads) related.add(v);
    for (const v of load.transfers) if (gpu ? v.kind==='copy' : v.lane.code==='40') related.add(v);
  }
  else if (e.kind==='copy') {
    const size=/^\d+$/.test(e.args.bytes)?bytes(e.args.bytes):'未知字节数';
    box.textContent=`${e.path} · ${size} · 有效带宽 ${rate(e.bandwidth_gb_s)}`;
  }
  else if (phases.has(e.name)) box.textContent=phases.get(e.name);
  const take=jobEvents.find(v=>v.name==='Take' && v.lane.code==='21');
  if (take && take.args.fifo_ns!==undefined) {
    const a=take.args;
    if (box.textContent) box.append('　|　');
    box.append(`FIFO 排队 ${time(+a.fifo_ns)}　等前驱发布 ${time(+a.wait_publish_ns)}　就绪到出队 ${time(+a.ready_to_take_ns)}`);
    const last=take.from.filter(v=>dependency(v,take)==='last');
    if (last.length) el(box,'strong','　最后发布：'+last.map(v=>`Q${v.args.queue} #${v.args.epoch} · Job ${v.args.job}`).join('、'));
    else if (+a.wait_publish_ns===0 && take.from.some(v=>v.name==='Publish')) box.append('　到达队首时前驱已发布');
  }
  box.hidden=!box.textContent;
}
function select(e,gap=null,following=false) {
  if (!following) trail.length=0;
  selectedGap=gap;$('why').hidden=true;$('historyBack').hidden=!trail.length;
  if (e && !e.lane.device && deviceView) devicesOnly(false);
  tip.hidden=true;cursor=null;selected=e;related=new Set();edges=[];
  $('breakdown').hidden=true;
  $('selection').hidden=!e;
  if (e) {
    const job=e.args.job && e.args.job!=='0' ? e.args.job : null;
    related.add(e);
    const jobEvents=jobs.get(job)||[];
    for (const v of jobEvents) related.add(v);
    $('jobFocus').hidden=!jobEvents.length;
    explain(e,jobEvents);
    why(e);
    // Follow actual flows upstream through launch/API and scheduling records,
    // stopping at the job boundary. A shared job alone never creates an edge.
    const links=$('links');links.replaceChildren();
    el(links,'option','转到 Flow 端点…').value='';
    function connect(a,b,target) {
      const role=dependency(a,b);
      related.add(a);related.add(b);edges.push([a,b,role]);
      const tag=role==='last'?'最后发布 · ':role==='earlier'?'较早发布 · ':'';
      el(links,'option',`${tag}${describe(a)} → ${describe(b)}`).value=target.id;
    }
    const upstream=new Set([e]);
    for (const v of related) if (['10','11','21'].includes(v.lane.code)) upstream.add(v);
    for (const v of upstream) {
      for (const a of v.from) {
        connect(a,v,a===e?v:a);
        if (job && a.args.job===job) upstream.add(a);
      }
    }
    for (const b of e.to) if (!upstream.has(b)) connect(e,b,b);
    // Draw the readiness edge last so that short arrows aren't obscured.
    edges.sort((a,b)=>Number(a[2]==='last')-Number(b[2]==='last'));
    links.hidden=edges.length===0;
    $('selected').textContent=describe(e)+'   ·   '+(e.d?time(e.d):'瞬时 @ '+time(e.t));
  }
  layout();
  if (e?.lane.row) {
    const y=e.lane.row.top;
    if (y<scroller.scrollTop || y+rowH>scroller.scrollTop+height) scroller.scrollTop=y-height/2;
    const bottom=scroller.getBoundingClientRect().top+y-scroller.scrollTop+rowH;
    if (bottom>innerHeight) $('parallel').parentElement.scrollIntoView({block:'start'});
  }
}
$('links').onchange=()=>{const id=$('links').value;if (id!=='') navigate(events.get(+id))};
$('details').onclick=()=>{if (deviceView) {devicesOnly(false);details=false}
  details=!details;$('details').setAttribute('aria-pressed',details);layout()};
$('peak').onclick=()=>{select(null);focus(...longest)};
$('minus').onclick=()=>zoom(2);$('plus').onclick=()=>zoom(.5);$('reset').onclick=()=>view(0,span);
$('clear').onclick=()=>select(null);$('focus').onclick=()=>focus(selected.t,selected.t+selected.d);
function fitEvents(items) {
  let begin=span,end=0;
  for (const e of items) {begin=Math.min(begin,e.t);end=Math.max(end,e.t+e.d)}
  const w=Math.min(span,Math.max(100,(end-begin)*1.15));view((begin+end-w)/2,w);
}
$('jobFocus').onclick=()=>fitEvents(jobs.get(selected.args.job));
const target=$('target'),notice=$('notice');
target.oninput=target.onblur=()=>{notice.hidden=true};
target.onkeydown=ev=>{
  if (ev.key==='Escape') {target.value='';tracks.focus({preventScroll:true})}
};
$('jump').onsubmit=ev=>{
  ev.preventDefault();
  const match=/^(?:(job|call)\s*)?#?(\d+)$/i.exec(target.value.trim());
  const kind=match?.[1]?.toLowerCase(),id=match?.[2];
  const items=kind!=='call' && jobs.get(id);
  const e=items ? items.find(v=>v.name==='Take') || items[0] : kind!=='job' && calls.get(id);
  if (!e) {
    notice.textContent=match?'没有对应的 Job 或 Call':'请输入 Job 123 或 Call 123';
    notice.hidden=false;target.focus();target.select();return;
  }
  notice.hidden=true;$('diagnosis').open=false;
  select(e);
  if (items) fitEvents(items);
  else if (loads.has(id)) fitEvents([e,...loads.get(id).transfers]);
  else focus(e.t,e.t+e.d);
  tracks.focus({preventScroll:true});$('selection').scrollIntoView({block:'nearest'});
};
for (const canvas of [tracks,axis]) {
  canvas.onpointerdown=ev=>{
    if (ev.button!==0 || ev.offsetX<left || ev.offsetX>left+width) return;
    tracks.focus({preventScroll:true});
    tip.hidden=true;cursor=null;canvas.setPointerCapture(ev.pointerId);
    const px=ev.offsetX,overview=canvas===axis && ev.offsetY<rulerY;
    const pan=overview && windowNs<span && px>=mini(start) && px<=mini(start+windowNs);
    drag={x:px,last:px,origin:start,mode:pan?'pan':overview?'overview':ev.shiftKey?'move':'select'};
  };
  canvas.onpointermove=ev=>{
    const px=clamp(ev.offsetX,left,left+width);
    if (drag) {
      drag.last=px;
      if (drag.mode==='move') view(drag.origin-(px-drag.x)*windowNs/width,windowNs);
      else if (drag.mode==='pan') view(drag.origin+(px-drag.x)*span/width,windowNs);
      else if (drag.mode==='overview') {
        drawAxis();rect(axis.getContext('2d'),'#3b62d345',Math.min(px,drag.x),7,Math.abs(px-drag.x),35);
      } else drawRows();
      return;
    }
    if (canvas===tracks) {
      cursor=ev.offsetX>=left && ev.offsetX<=left+width ? px : null;
      const g=gapAt(ev.offsetX,ev.offsetY), e=hit(ev.offsetX,ev.offsetY);
      if (!e && g) showTip(ev,`GPU ${g.id} · 气泡 ${time(g.d)}`,[`${time(g.a)} → ${time(g.b)}`,'未记录到 Kernel / Transfer','点击分析右侧首次活动']);
      else tooltip(ev,e);
      drawRows();
    } else {
      const level=levelAt(ev.offsetX,ev.offsetY);
      if (level) {
        showTip(ev,'窗口并行度 · 光标处',[`${time(level[0])} → ${time(level[1])}`,`计算 GPU ${level[2]} · Kernel ${level[3]} · 活跃 GPU ${level[4]}`,
          parallel.peak_ready_heads===null?'无 Worker 就绪数据':`发布就绪待取队首 ${level[5]}（非设备就绪）`,'每像素显示峰值 · 点击放大']);
        return;
      }
      const r=overlapAt(ev.offsetX,ev.offsetY);
      if (!r) tip.hidden=true;
      else showTip(ev,activeMode.label,[activeMode.definition,
        `${time(r[0])} → ${time(r[1])}`,`时长   ${time(r[1]-r[0])}   ·   ${count(r[1]-r[0])} ns`,'点击放大此区间']);
    }
  };
  canvas.onpointerup=ev=>{
    if (!drag) return;
    const {mode,x:a,last:b}=drag;drag=null;
    if (mode==='pan' || mode==='move') return;
    if (Math.abs(a-b)>4) {
      const scale=mode==='overview'?span:windowNs;
      view((mode==='overview'?0:start)+(Math.min(a,b)-left)*scale/width,Math.abs(a-b)*scale/width);
    } else if (mode==='overview') view((a-left)*span/width-windowNs/2,windowNs);
    else if (canvas===tracks) {
      const e=hit(ev.offsetX,ev.offsetY),g=!e && gapAt(ev.offsetX,ev.offsetY);
      if (g) openGap(g);else select(e);
    } else {
      const r=levelAt(ev.offsetX,ev.offsetY)||overlapAt(ev.offsetX,ev.offsetY);
      if (r) focus(...r); else draw();
    }
  };
  canvas.onpointercancel=()=>{drag=null;draw()};
  canvas.onpointerleave=()=>{tip.hidden=true;cursor=null;if(!drag)drawRows()};
  canvas.ondblclick=()=>{select(null);view(0,span)};
  canvas.addEventListener('wheel',ev=>{
    // Shift+wheel is reported as deltaY or remapped to deltaX, depending
    // on browser and OS. Leave predominantly vertical trackpad motion alone.
    if (drag) return;
    const scale=ev.deltaMode===1 ? 16 : ev.deltaMode===2 ? width : 1;
    const dx=ev.deltaX, dy=ev.deltaY;
    if ((ev.ctrlKey || ev.metaKey) && dy) {
      ev.preventDefault();
      zoom(Math.exp(clamp(dy*scale/350,-1,1)),clamp((ev.offsetX-left)/width,0,1));
    } else if (ev.shiftKey || Math.abs(dx)>Math.abs(dy)) {
      ev.preventDefault();
      panBy((Math.abs(dx)>Math.abs(dy) ? dx : dy)*scale/width);
    }
  },{passive:false});
}
scroller.onscroll=()=>{tip.hidden=true;cursor=null;drawRows()};
window.onkeydown=ev=>{
  if (ev.defaultPrevented || ev.isComposing || ev.ctrlKey || ev.metaKey || ev.altKey || drag ||
      ev.target.isContentEditable || ev.target.matches?.('select,input,textarea')) return;
  const step=ev.shiftKey ? .5 : .12;
  switch (ev.key.toLowerCase()) {
    case '/': target.focus();target.select();break;
    case 'escape': select(null);break;
    case 'arrowleft': case 'a': panBy(-step);break;
    case 'arrowright': case 'd': panBy(step);break;
    case 'home': view(0,windowNs);break;
    case 'end': view(span-windowNs,windowNs);break;
    case 'w': zoom(.75);break;
    case 's': zoom(4/3);break;
    default:return;
  }
  ev.preventDefault();
};
window.onresize=layout;
indexDevices();
setupPhases();
indexSchedule();
diagnosis();
if (gpu && location.hash==='#devices') devicesOnly(true);
layout();
if (parallel && location.hash==='#bubble-longest') openGap(rankedGaps[0]);
if (location.hash==='#wait-longest') $('longWait').click();
</script>
</html>
'''


def write_output(output: Path, text: str) -> None:
    # view can regenerate files in a copied directory. Never truncate a raw
    # trace through a link, or leave a half-written report on disk exhaustion.
    if output.is_symlink():
        raise ValueError(f'refusing to overwrite symlink {output}')
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def write_html(data: dict, output: Path, title: str) -> None:
    # All untrusted text is data, not HTML, even if a name contains </script>.
    data["title"] = title
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    write_output(output, HTML.replace("__TRACE__", payload))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", type=Path, help="local Hefra .pftrace")
    parser.add_argument("--processor", default="trace_processor_shell", help="local Perfetto trace_processor_shell")
    parser.add_argument("-o", "--output", type=Path, required=True, help="standalone HTML file")
    parser.add_argument("--title", default="Hefra · Runtime Timeline")
    args = parser.parse_args()
    try:
        if args.output.exists() and args.trace.samefile(args.output):
            raise ValueError("output must not overwrite the trace")
        data = read_trace(args.trace, args.processor)
        summarize(data)
        write_html(data, args.output, args.title)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"{args.output}: {data['counts']['kernel']} kernels, {data['counts']['copy']} GPU copies, "
          f"{sum(b - a for a, b in data['overlap'])} ns global kernel/transfer overlap")


if __name__ == "__main__":
    main()
