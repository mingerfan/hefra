r"""Join 6f-2 Golden, two standalone timing reports and separate CUPTI results.

    python -m benchmarks.ckks_bootstrap.q43_6f2_summary --host "$TMPDIR/sm70/host.json" \
      --sm70 "$OUT70" --sm80 "$OUT80" --out q43-c2s-6f2-results.json

Both packs have the same host.json. After q43_6f2_trace only host.json and
each OUT's timing.json + cupti.json are needed here. No compiler or GPU.
"""
import argparse
import json
from pathlib import Path
from statistics import median

from .q43_6f2_verify import CASES, LAYERS, check_cpu, check_stats
from .summarize_c2s_layer0_double import compare, metrics


def check_host(host):
    assert set(host) == set(CASES)
    for case, h in host.items():
        assert h['case'] == case and h['cpu_equal'] is True
        assert len(h['definitions']) == LAYERS[case]
        assert {r['target_sm'] for r in h['cuda']} == {70, 80} and len(h['cuda']) == 2
        left, right = h['cpu']
        for bits, r in zip((32, 64), (left, right), strict=True):
            check_cpu(r)
            assert r['residue_format'] == f'canonical_u{bits}_le' and r['case'] == case
            assert r['stage1_digest'] == h['stage1_digest'] and h['parameters_compared'] == r['keys'] + r['plaintexts']
        assert all(left[k] == right[k] for k in ('max_abs_error', 'max_imag', 'rms', 'residual', 'sine_curvature'))
    assert all(len({h['cpu'][i]['input_sha256'] for h in host.values()}) == 1 for i in range(2))
    assert [host['A']['schedule_states']-host[c]['schedule_states'] for c in CASES] == [0, 72, 348]


def check_trace(row, timing, trace):
    cap = trace['capture']
    assert cap['mode'] == 'cupti' and all(cap[k] == timing[k] for k in ('sm', 'uuid', 'runtime_sha256'))
    profiled, = cap['cases']
    check_stats(profiled, row, 1)
    assert trace['bundle_sha256'] == row['bundle_sha256'] and trace['session']['invocation'] == '2'
    assert trace['session']['cupti'] == '1' and trace['copies'] == 2 and trace['unassigned_kernels'] == 0
    assert trace['kernels'] == profiled['infer_dispatches'] == sum(row['hds_launches'].values())
    assert trace['kernel_counts'] == {'hefra_'+k+'_u32': v for k, v in row['hds_launches'].items()}
    phases = trace['phases']
    assert set(phases) == {'s2c', 'sse', 'c2s', 'evalmod', 'final'}
    assert set(phases['sse']['parts']) == {'enter', 'mod_raise', 'exit'}
    assert set(phases['c2s']['parts']) == {'c2s.l0', 'c2s.l1', 'c2s.l2'}
    for name, group in [('all', trace), ('sse', phases['sse']), ('c2s', phases['c2s'])]:
        parts = phases if name == 'all' else group['parts']
        for k in ('kernel_sum_ns', 'kernels'):
            assert group[k] == sum(p[k] for p in parts.values())
        assert 0 < max(p['kernel_ns'] for p in parts.values()) <= group['kernel_ns']
        assert group['kernel_ns'] <= sum(p['kernel_ns'] for p in parts.values()) <= group['kernel_sum_ns']
    return {k: v['kernel_ns']/1e6 for k, v in {'all': trace, **phases, **phases['c2s']['parts']}.items()}


def summarize(host, sm, timing, cupti):
    assert timing['mode'] == 'timing' and timing['sm'] == sm and set(cupti) == set(CASES)
    expected = [(i, c) for i in range(3) for c in CASES[i:]+CASES[:i]]
    assert [(r['trial'], r['case']) for r in timing['cases']] == expected
    table = {}
    for case in CASES:
        h = host[case]
        gpu, = [r for r in h['cuda'] if r['target_sm'] == sm]
        row = h['cpu'][0] | gpu
        runs = [r for r in timing['cases'] if r['case'] == case]
        for r in runs:
            check_stats(r, row, 9)
            assert r['steady_exec_ms'] == median(r['steady_samples_ms'])
            assert r['steady_end_to_end_ms'] == median(r['steady_end_to_end_samples_ms'])
            assert all(0 < e < w for e, w in zip(r['steady_samples_ms'], r['steady_end_to_end_samples_ms'], strict=True))
        calls = sum(r['invocations_completed'] for r in runs)
        exact = sum(r['bit_exact_invocations'] for r in runs)
        assert exact == calls == 30
        table[case] = dict(metrics(runs), steady_samples=27, invocations=calls,
                           bit_exact_invocations=exact, bit_exact_fraction=exact/calls,
                           zero_leaks=not any(r['live_allocations'] or r['current_vram_bytes'] or r['quarantined'] for r in runs),
                           evk_bytes=row['evk_bytes'], pt_bytes=row['pt_bytes'],
                           keys=row['keys'], parameter_bytes=row['evk_bytes']+row['pt_bytes'],
                           rounds=[dict(exec_ms=r['steady_exec_ms'], e2e_ms=r['steady_end_to_end_ms']) for r in runs],
                           cupti_kernel_union_ms=check_trace(row, timing, cupti[case]))
    for case, ref in [('D1', 'A'), ('D3', 'A'), ('D3', 'D1')]:
        d, a = table[case], table[ref]
        gain = compare(d, a)
        gain['paired_exec_saved_ms'] = [x['exec_ms']-y['exec_ms'] for x, y in zip(a['rounds'], d['rounds'], strict=True)]
        gain['cupti_saved_ms'] = {k: t-d['cupti_kernel_union_ms'][k] for k, t in a['cupti_kernel_union_ms'].items()}
        for key in ('reserved_vram_bytes', 'evk_bytes', 'pt_bytes'):
            gain['delta_'+key] = d[key]-a[key]
        table[case+'_vs_'+ref] = gain
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('host', 'sm70', 'sm80', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error('enable assertions')
    host = json.loads(args.host.read_bytes())
    check_host(host)
    result = dict(scheme='Q43/P11 K17/D30 R32 H32 real Q6->Q24', host=host, summary={},
                  parameter_budget_bytes=8 << 30, rounds=3, steady_per_session=9,
                  timing='unprofiled; median of 27 steady calls; unscaled MAD; exec excludes final download',
                  peak='Runtime device root reservations; excludes driver and host memory',
                  cupti_method='independent Invoke 2; interval union per phase, not additive across overlaps')
    for sm, folder in [(70, args.sm70), (80, args.sm80)]:
        timing, cupti = (json.loads((folder/(f+'.json')).read_bytes()) for f in ('timing', 'cupti'))
        result['summary'][f'sm{sm}'] = summarize(host, sm, timing, cupti)
        result[f'sm{sm}'] = dict(timing=timing, cupti=cupti)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result['summary'], indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
