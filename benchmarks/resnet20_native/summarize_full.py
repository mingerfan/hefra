"""Cross-check the two-device B4.7.3 run before dropping its large artifacts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from .run_full import FMT, TARGET, load, save
from .scale_plan import N, check

ACCURACY = ('max_complex', 'max_imag', 'max_real', 'max_complex_relu', 'tail', 'top1_actual_poly_relu',
            'input_sha256', 'output_sha256', 'nonce', 'logits_real', 'logits_imag', 'poly', 'relu')
TIMING = ('initialization_ms', 'first_exec_ms', 'first_end_to_end_ms', 'steady_exec_ms', 'steady_end_to_end_ms',
          'steady_samples_ms', 'steady_end_to_end_samples_ms', 'steady_mad_ms', 'invocations_completed',
          'initialization_parameter_bytes', 'initialization_parameter_loads', 'steady_parameter_bytes',
          'steady_bytes', 'h2d_bytes', 'd2h_bytes', 'reserved_vram_bytes', 'validation_bytes_read',
          'current_vram_bytes', 'live_allocations', 'quarantined', 'output_sha256', 'repeats_bit_exact')


def probe(folder, gpu, golden):
    record = load(folder/'gpu.json')
    sample, = record['sessions']
    check(all(record[k] == gpu[k] for k in ('sm', 'bundle_sha256')) and
          sample['invocations_completed'] == 2 and (folder/'out0.bin').read_bytes() == golden and
          sha256(golden).hexdigest() == sample['output_sha256'], 'probe must repeat the same ciphertext')
    return record, sample


def summary(work):
    stage1, cpu = load(work/'stage1.json'), load(work/'seed17/cpu.json')
    cpu.update(seed=17, image_seed=0, nonce=43)
    reports, traces, accuracy = [], [], []
    fixtures = None
    invokes = 0
    for seed in (17, 23):
        d = work/f'seed{seed}'
        info = load(d/'prepare.json')
        check(info['seed'] == seed and info['stage1_sha256'] == stage1['stage1_sha256'], 'different Stage 1')
        row = {k: info[k] for k in ('seed', 'provision_s', 'evk_bytes', 'keys')}
        row['evk_set_sha256'] = sha256(json.dumps(info['ids'], sort_keys=True).encode()).hexdigest()
        plain = [{k: x[k] for k in ('image_seed', 'max_packed_chw', 'ideal_input', 'ideal_entries')}
                 for x in info['samples']]
        check([x['image_seed'] for x in plain] == [0, 1, 2], 'expected images 0, 1, 2')
        if fixtures is None:
            fixtures = plain
        else:
            check(plain == fixtures and reports[0]['evk_set_sha256'] != row['evk_set_sha256'], 'seed coverage')
        row['gpu'] = []
        reports.append(row)
        outputs = {}
        for sm in TARGET:
            root = work/f'result{seed}-{sm}'
            gpu, plan = load(root/'normal/checked.json'), load(d/f'sm{sm}.json')
            check(gpu['sm'] == sm and gpu['bundle_sha256'] == plan['bundle_sha256'], 'unexpected HFR0')
            device = dict(sm=sm, uuid=gpu['uuid'], job=gpu['job'], plan=plan, sessions=[])
            row['gpu'].append(device)
            for i, (s, x) in enumerate(zip(gpu['sessions'], info['samples'], strict=True)):
                check(s['input_sha256'] == x['input_sha256'] and s['nonce'] == x['nonce'], 'different input')
                check(s['live_allocations'] == s['current_vram_bytes'] == s['validation_bytes_read'] ==
                      s['quarantined'] == s['steady_parameter_bytes'] == 0, 'not clean or not resident')
                check(s['repeats_bit_exact'] and s['initialization_parameter_bytes'] == plan['slot_bytes'] and
                      s['reserved_vram_bytes'] == sum(plan[k] for k in ('slot_bytes', 'arena_bytes',
                                                                      'workspace_bytes', 'persistent_bytes')), 'VRAM')
                actual = (root/'normal'/f'out{i}.bin').read_bytes()
                check(len(actual) == 16*N and sha256(actual).hexdigest() == s['output_sha256'], 'GPU ciphertext')
                timing = {k: s[k] for k in TIMING}
                if i == 0 and seed == 17:
                    check(s['cpu_matched_words'] == 4*N and s['output_sha256'] == cpu['cpu_sha256'] and
                          actual == (d/'y0.bin').read_bytes(), 'CPU Golden')
                    timing['cpu_matched_words'] = 4*N
                if i in outputs:
                    check(outputs[i] == actual, 'cross-GPU ciphertext mismatch')
                    timing['cross_gpu_matched_words'] = 4*N
                else:
                    outputs[i] = actual
                    accuracy.append(dict(seed=seed, image_seed=i, **{k: s[k] for k in ACCURACY}))
                device['sessions'].append(dict(image_seed=i, **timing))
                invokes += s['invocations_completed']
            if (root/'phases.json').exists():
                profile, sample = probe(root/'profile', gpu, outputs[0])
                t = load(root/'phases.json')
                check(t['bundle_sha256'] == gpu['bundle_sha256'] and t['kernels'] == t['hds_inference_sites'] and
                      t['invocation_ns'] == round(1.e6*sample['steady_end_to_end_ms']), 'trace pairing')
                t.pop('trace', None)
                traces.append(dict(t, seed=seed, sm=sm, uuid=profile['uuid'], job=profile['job'],
                                   profile_output_sha256=sample['output_sha256']))
            if (root/'memory/samples.txt').exists():
                memory, _ = probe(root/'memory', gpu, outputs[0])
                samples = [line.split() for line in (root/'memory/samples.txt').read_text().splitlines()]
                check(samples and memory['uuid'] == gpu['uuid'] and all(u == gpu['uuid'] for u, _ in samples),
                      'memory probe device')
                device['memory_probe'] = dict(sample_ms=200, samples=len(samples),
                                              max_process_mib=max(int(m) for _, m in samples))
    check(all(len({a[k] for a in accuracy}) == 6 for k in ('input_sha256', 'output_sha256')), 'ciphertext reuse')
    maxima = {k: max(a[k] for a in accuracy) for k in ('max_complex', 'max_imag', 'max_real', 'max_complex_relu', 'tail')}
    tops = [a['top1_actual_poly_relu'] for a in accuracy]
    maxima.update(samples=len(tops), top1_poly=sum(z == p for z, p, _ in tops), top1_relu=sum(z == r for z, _, r in tops))
    pooled = {}
    for sm in TARGET:
        sessions = [s for r in reports for g in r['gpu'] if g['sm'] == sm for s in g['sessions']]
        pooled[sm] = dict(samples=sum(len(s['steady_samples_ms']) for s in sessions),
                          exec_ms=median(t for s in sessions for t in s['steady_samples_ms']),
                          e2e_ms=median(t for s in sessions for t in s['steady_end_to_end_samples_ms']))
    return dict(base='b5fc38b', context='N65536 Q43/P11 H32 K17/D30 R32', residue_format=FMT, weight_seed=20,
                trained=False, stage1=stage1, audit=load(work/'audit.json'), cpu=cpu, plain=fixtures, runs=reports,
                accuracy=accuracy, accuracy_summary=maxima, pooled_steady=pooled, traces=traces,
                gpu_sessions=sum(len(g['sessions']) for r in reports for g in r['gpu']), timed_invokes=invokes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    save(args.output, summary(args.work))
