"""Turn one capture or a serial benchmark manifest into portable offline reports."""

from html import escape
import json
from pathlib import Path

from . import _profile_m3e, profile_report
from .loader import status


def write_json(path: Path, value) -> None:
    profile_report.write_output(path, json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def _read(path, processor):
    if processor:
        return profile_report.read_trace(path, processor)
    from .profile_trace import read_trace

    return read_trace(path)


def render(
    trace: Path,
    html: Path | None,
    title: str,
    processor=None,
    *,
    gpu: bool = False,
    segment_nav: dict | None = None,
) -> dict:
    """Read one invocation at a time; never keep a whole multi-segment model in memory."""
    data = _read(trace, processor)
    invokes = [e for lane in data['lanes'] if lane['name'] == '00 Session'
               for e in lane['events'] if e['name'] == 'Invoke']
    if len(invokes) != 1:
        raise ValueError(f'expected exactly one Hefra Invoke in {trace}')
    invoke, = invokes
    args = invoke['args']
    profile_report.summarize(data)
    problems = []
    for key in ('status', 'runtime_dropped', 'gpu_dropped', 'gpu_unattributed'):
        if args.get(key) != '0':
            problems.append(f'{key}={args.get(key, "missing")}')
    if args.get('gpu_error'):
        problems.append(args['gpu_error'])
    if gpu and args.get('cupti') != '1':
        problems.append('requested GPU capture unavailable (check CUPTI and the selected Runtime)')
    if args.get('cupti') == '1' and not any(data['counts'].values()):
        if any(lane['name'].startswith('40 Transfers ') for lane in data['lanes']):
            problems.append('no CUPTI device activities for recorded transfers')
    if data['incomplete'] or data['unknown'] or data['missingBytes']:
        problems.append(f"incomplete={data['incomplete']}, unknown_gpu={data['unknown']}, "
                        f"missing_copy_bytes={data['missingBytes']}")
    if html:
        if html.suffix == '.pftrace' or (html.exists() and html.samefile(trace)):
            raise ValueError('HTML output must not overwrite a trace')
        profile_report.write_html(data, html, title, segment_nav=segment_nav)
    summary = dict(trace=trace.name, invocation_ns=invoke['d'], session=args, phases=data['phases'],
                   events=sum(len(lane['events']) for lane in data['lanes']),
                   kernels=data['counts']['kernel'], copies=data['counts']['copy'],
                   copy_bytes=int(data['bytes']), bandwidth_by_size=data['bandwidth_by_size'],
                   p2p_submitted_bytes=int(data['p2pSubmitted']),
                   remote_operand_bytes=int(data['peerOperands']), parallelism=data['parallelism'], problems=problems)
    for key, field in [('kernel', 'kernel'), ('copy', 'copy'), ('overlap', 'overlap'),
                       ('sameDevice', 'same_device'), ('crossOnly', 'cross_only'), ('readCompute', 'read_compute')]:
        summary[field + '_ns'] = sum(b - a for a, b in data[key])
    status(f"{trace.name}: {invoke['d']/1e6:.3f} ms, {summary['events']} events, "
           f"{summary['kernels']} kernels, {summary['copies']} GPU copies")
    for problem in problems:
        status(f'{trace.name}: {problem}')
    if args.get('runtime_dropped', '0') != '0':
        status('Increase --events to capture more Runtime events (maximum 8388608).')
    return summary


def _bandwidth_table(groups):
    if not groups:
        return ''

    def amount(n):
        for shift, unit in ((30, 'GiB'), (20, 'MiB'), (10, 'KiB')):
            if n >= 1 << shift:
                return f'<span title="{n:,} B">{n / (1 << shift):,.4g} {unit}</span>'
        return f'{n:,} B'

    rows = []
    for group in groups:
        code, size = group['direction'], group['size_bytes']
        label = profile_report.DIRECTIONS[code]
        duration = group['duration_ns']
        rows.append(f'<tr><td>{label} · {code}</td><td>{amount(size)}</td><td>{group["count"]:,}</td>'
                    f'<td>{amount(group["total_bytes"])}</td><td>{duration / 1e3:,.3f} µs</td>'
                    f'<td>{duration / group["count"] / 1e3:,.3f} µs</td><td><b>{group["avg_gb_s"]:.4g} GB/s</b></td></tr>')
    return f'''<h2><icon:swap_horiz>传输带宽 · 全部分段</h2>
<p class="segNote">只计完整且字节数、耗时均为正的设备拷贝。平均带宽 = 总字节数 ÷ 各次设备耗时之和，非分段速率的算术平均。</p>
<div class="sheet"><table><tr><th>方向</th><th>单次传输量</th><th>次数</th><th>累计传输量</th><th>累计耗时</th><th>平均耗时</th><th>平均带宽</th></tr>
{''.join(rows)}</table></div>'''


def _index(title, reports, bandwidth):
    rows = []
    total = sum(r['invocation_ns'] for r in reports)
    peak = max(r['invocation_ns'] for r in reports) or 1
    kernels = sum(r['kernels'] for r in reports)
    copies = sum(r['copies'] for r in reports)
    for i, record in enumerate(reports, 1):
        ns = record['invocation_ns']
        label = escape(record['segment'])
        bad = bool(record['problems'])
        state = '记录不完整' if bad else '查看时间线 →'
        cls = ' class="incomplete"' if bad else ''
        p = record['parallelism']
        concurrency = f"{p['average_compute_gpus']:.2f} / {len(p['per_gpu'])}" if p else '—'
        rows.append(f'<tr><td>{record["sample"] + 1}</td><td><b>{label}</b></td><td>#{record["invoke"]}</td>'
                    f'<td>{ns/1e6:,.3f} ms<div class="segBar"><i style="width:{100*ns/peak:.2f}%"></i></div></td>'
                    f'<td>{100*ns/(total or 1):.1f}%</td><td>{record["kernels"]:,}</td><td>{record["copies"]:,}</td>'
                    f'<td>{concurrency}</td><td><a href="trace-{i:04d}.html"{cls}>{state}</a></td></tr>')
    safe_title = escape(title)
    body = f'''<div class="seg">
<div class="segTitle"><h1>{safe_title}</h1><p>点击分段打开独立执行时间线；总览耗时合计不含段间刷新，不等于端到端推理延迟。</p></div>
<section class="segMetrics" aria-label="分段汇总指标">
  <div class="segCard tone3"><span>已采集 Invoke</span><strong>{len(reports):,}</strong></div>
  <div class="segCard tone4"><span>Invoke 耗时合计</span><strong>{total/1e6:,.3f} ms</strong></div>
  <div class="segCard tone1"><span>GPU Kernel</span><strong>{kernels:,}</strong></div>
  <div class="segCard tone2"><span>GPU Transfer</span><strong>{copies:,}</strong></div>
</section>
<div class="sheet"><table><tr><th>样本</th><th>Segment</th><th>Invoke</th><th>调用耗时</th><th>占合计</th><th>Kernel</th><th>Transfer</th><th>平均计算卡数</th><th>报告</th></tr>
{''.join(rows)}</table></div>{_bandwidth_table(bandwidth)}</div>'''
    return _profile_m3e.render_overview_page(f'{safe_title} · Hefra Profiler', body)


def process(directory: Path, title: str, processor=None, *, metadata: dict, trace_only=False) -> bool:
    manifest = directory / 'segments.json'
    segmented = manifest.is_file()
    selected = metadata.get('segment')
    if selected and not segmented:
        raise ValueError('--segment requires a segmented native benchmark driver')
    plan = json.loads(manifest.read_text(encoding='utf-8')) if segmented else [{}]
    if not isinstance(plan, list) or not plan:
        raise ValueError('invalid empty segment plan')
    if segmented:
        for row in plan:
            if (not isinstance(row, dict) or not isinstance(row.get('segment'), str) or not row['segment']
                    or type(row.get('sample')) is not int or row['sample'] < 0
                    or type(row.get('invoke')) is not int or row['invoke'] < 1):
                raise ValueError('invalid segment metadata')
            if selected and row['segment'] != selected:
                raise ValueError(f'expected segment {selected!r}, got {row["segment"]!r}')
    reports = []
    multi = len(plan) > 1
    for i, segment in enumerate(plan, 1):
        name = 'trace' if not multi else f'trace-{i:04d}'
        trace = directory / (name + '.pftrace')
        if not trace.is_file() or not trace.stat().st_size:
            raise ValueError(f'no trace at {trace}. Check the invoke number and that the program invoked a '
                             'profiling-enabled Hefra Runtime. Plain simulation and compiler-only passes do not invoke it.')
        label = title
        if segmented:
            label += f" · {segment['segment']} / sample {segment['sample'] + 1}"
        html = directory / ('index.html' if not multi else name + '.html')
        nav = (
            {
                'index': 'index.html',
                'pos': f'{i} / {len(plan)}',
                'prev': f'trace-{i - 1:04d}.html' if i > 1 else None,
                'next': f'trace-{i + 1:04d}.html' if i < len(plan) else None,
            }
            if multi
            else None
        )
        summary = render(
            trace, None if trace_only else html, label, processor,
            gpu=metadata.get('mode') == 'full', segment_nav=nav,
        )
        expected = metadata.get('invoke')
        if expected is not None and summary['session'].get('invocation') != str(expected):
            raise ValueError(f'{trace}: expected invocation #{expected}')
        if segmented:
            summary.update(segment=segment['segment'], sample=segment['sample'], invoke=segment['invoke'])
        reports.append(summary)
    ok = not any(r['problems'] for r in reports)
    if metadata.get('exit_code', 0) != 0:
        status('The profiled program failed; its trace is diagnostic only.')
        ok = False
    overview = dict(complete=ok, captures=reports)
    if len(reports) > 1:
        overview['bandwidth_by_size'] = profile_report.bandwidth_by_size(
            (row['direction'], row['size_bytes'], row['count'], row['duration_ns'])
            for report in reports for row in report['bandwidth_by_size'])
    write_json(directory / 'summary.json', overview)
    if not trace_only:
        index = directory / 'index.html'
        if len(reports) > 1:
            profile_report.write_output(index, _index(title, reports, overview['bandwidth_by_size']))
        status(f'Report: {index}')
    return ok
