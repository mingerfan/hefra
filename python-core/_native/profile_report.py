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

    def natural_order(name):
        return [int(p) if p.isdecimal() else p for p in re.split(r"(\d+)", name)]

    def lane_order(key):
        return natural_order(lanes[key]["name"]), key

    return {"file": trace.name, "span": end, "incomplete": incomplete,
            "waterlines": sorted(waterlines, key=lambda item: natural_order(item[0])),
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


if __package__:
    from . import _profile_m3e
else:
    import importlib.util as _importlib_util

    _m3e_spec = _importlib_util.spec_from_file_location(
        "_profile_m3e", Path(__file__).resolve().with_name("_profile_m3e.py")
    )
    assert _m3e_spec and _m3e_spec.loader
    _profile_m3e = _importlib_util.module_from_spec(_m3e_spec)
    _m3e_spec.loader.exec_module(_profile_m3e)

HTML = _profile_m3e.VIEWER_TEMPLATE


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


def write_html(data: dict, output: Path, title: str, *, segment_nav: dict | None = None) -> None:
    # All untrusted text is data, not HTML, even if a name contains </script>.
    view_data = dict(data, title=title)
    if segment_nav is not None:
        view_data["segment_nav"] = segment_nav
    packed = _profile_m3e.pack_trace_payload(view_data)
    payload = json.dumps(packed, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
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
