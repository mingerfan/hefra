"""Join 6e Golden + two standalone reports, retaining all individual measurements."""
import argparse
import json
from math import ceil
from pathlib import Path
from statistics import median


def metrics(rows):
    assert len(rows) == 3
    result = {k: median(r[k] for r in rows) for k in ('initialization_ms', 'first_exec_ms', 'first_end_to_end_ms')}
    for k in ('reserved_vram_bytes', 'init_dispatches', 'infer_dispatches', 'initialization_parameter_loads'):
        result[k], = {r[k] for r in rows}
    for key, field in [('exec', 'steady_samples_ms'), ('e2e', 'steady_end_to_end_samples_ms')]:
        samples = [t for r in rows for t in r[field]]
        assert len(samples) == 27
        center = median(samples)
        result[key+'_ms'] = center
        result[key+'_mad_ms'] = median(abs(t-center) for t in samples)
    return result


def compare(d, other):
    result = {}
    for kind in ('exec', 'e2e'):
        new, old = (x[kind+'_ms'] for x in (d, other))
        result[kind] = dict(saved_ms=old-new, speedup=old/new, reduction=1-new/old)
    premium = sum(d[k]-other[k] for k in ('initialization_ms', 'first_end_to_end_ms'))
    saving = result['e2e']['saved_ms']
    result['break_even_calls'] = max(1, 1+ceil(premium/saving)) if saving > 0 else None
    return result


def summarize(host, report):
    sm = report['sm']
    gpu = {r['name'][0]: r for r in host['cuda'] if r['target_sm'] == sm}
    cpu = {r['case']: r for r in host['cpu'] if r['residue_format'] == 'canonical_u32_le'}
    rows = report['cases']
    assert ''.join(r['case'] for r in rows) == 'ACDCDADAC'
    for i, r in enumerate(rows):
        g, c = gpu[r['case']], cpu[r['case']]
        assert r['trial'] == i//3 and r['bundle_sha256'] == g['bundle_sha256'] and r['cpu_sha256'] == c['cpu_sha256']
        assert r['invocations_completed'] == 10 and len(r['steady_samples_ms']) == len(r['steady_end_to_end_samples_ms']) == 9
        assert r['infer_dispatches'] == sum(g['hds_launches'].values())
        assert r['dispatch_submissions'] == r['init_dispatches']+10*r['infer_dispatches']
        assert r['reserved_vram_bytes'] == sum(g['root_bytes'])
        assert r['initialization_parameter_bytes'] == c['evk_bytes']+c['pt_bytes'] == r['file_bytes_read']
        assert not any(r[k] for k in ('steady_parameter_bytes', 'validation_bytes_read', 'current_vram_bytes',
                                      'quarantined', 'live_allocations'))
    table = {c: metrics([r for r in rows if r['case'] == c]) for c in 'ACD'}
    for c in 'AC':
        gain = compare(table['D'], table[c])
        # Initialization samples are noisy. Expose the same-round crossings
        # too, rather than treating a difference of medians as a guarantee.
        gain['paired_break_even_calls'] = []
        for i in range(3):
            trial = {r['case']: dict(r, exec_ms=r['steady_exec_ms'], e2e_ms=r['steady_end_to_end_ms'])
                     for r in rows if r['trial'] == i}
            gain['paired_break_even_calls'].append(compare(trial['D'], trial[c])['break_even_calls'])
        table['D_vs_'+c] = gain
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('host', 'sm80', 'sm70', 'out'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    if not __debug__:
        p.error('enable assertions')
    host, a, v = [json.loads(path.read_bytes()) for path in (args.host, args.sm80, args.sm70)]
    assert (a['sm'], v['sm']) == (80, 70)
    summary = {f"sm{r['sm']}": summarize(host, r) for r in (a, v)}
    report = dict(base='b5fc38b', seed=17, slot_seed=41, nonce=43, parameter_budget_bytes=2 << 30,
                  host=host, summary=summary, sm80=a, sm70=v)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
