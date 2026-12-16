"""Check complete Superopt runs and compare only matching samples (standard library)."""
from argparse import ArgumentParser
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean, median


def records(lines, tag):
    return [dict(field.split('=', 1) for field in line.split()[1:] if '=' in field)
            for line in lines if line.startswith(tag + ' ')]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def times(name, values):
    require(values and all(isfinite(t) and t > 0 for t in values), f'invalid {name} times')
    print(f'{name}: n={len(values)} median={median(values):.3f} mean={mean(values):.3f} '
          f'range={min(values):.3f}..{max(values):.3f} ms')


def summarize(baseline, trial):
    for log in (baseline, trial):
        require(any('POSEIDON_OPT_BOOT_REAL_ONLY=1' in line for line in log), 'expected real-only Boot')
        require(any('implementation=library_degree22_k12_h32' in line for line in log), 'wrong Boot')
        require(any('Q=43 P=22' in line for line in log), 'wrong chain')
    ref = records(baseline, 'CONTINUOUS_TIMING_RESULT')
    require(ref and [int(row['iteration']) for row in ref] == list(range(1, int(ref[0]['iterations']) + 1)),
            'partial reference run')
    require(all(r['accuracy'] == 'PASS' and r['cuda_graph'] == 'true' and r['devices'] == '1' and
                r['chain_q'] == '43' and float(r['max_logit_error']) <= .1 for r in ref), 'failed reference')
    times('Upstream, GPU-resident whole graph', [float(r['wall_ms']) for r in ref])

    captures = records(trial, 'GRAPH_CAPTURE')
    graphs = records(trial, 'CUDA_GRAPH_PREPARED')
    require(Counter(r['kind'] for r in captures) == dict(stem=1, head=1, boot=1, relu=1, conv=18, residual=9)
            and len(graphs) == 31 and all(int(r['nodes']) > 0 and r['devices'] == '1' for r in graphs),
            'incomplete operator graph bank')
    totals = records(trial, 'TOTAL')
    require(len(totals) == 1, 'expected one complete Session run')
    total = totals[0]
    invokes = int(total['invocations'])
    require(invokes > 8 and invokes % 4 == 0 and int(total['h2d_bytes']) == invokes*27*2*65536*25*4
            and int(total['d2h_bytes']) == invokes*2*65536*3*4, 'invalid Session counters')
    repeats = invokes//4 - 2
    pairs = {}
    for tag in ('WARMUP', 'SAMPLE'):
        for row in records(trial, tag):
            image, step, launches = (int(row[k]) for k in ('image', 'pass', 'graphs'))
            require(row['calls'] == '66' and row['exact_rns'] == 'true' and (step < 0) == (tag == 'WARMUP'),
                    'wrong call count, phase or ciphertext')
            key = image, step, launches
            require(key not in pairs, 'duplicate measurement')
            pairs[key] = row
    require(set(pairs) == {(i, j, k) for i in (0, 1) for j in range(-2, repeats) for k in (0, 66)},
            'missing or unexpected measurements')
    require(all(row['direct_ms'] == pairs[i, j, 0]['direct_ms'] for (i, j, _), row in pairs.items()),
            'not paired against the same direct reference')
    checks = records(trial, 'CHECK')
    require(Counter(int(r['image']) for r in checks) == {0: repeats+3, 1: repeats+2}, 'missing verification')
    for image in (0, 1):
        rows = [r for r in checks if int(r['image']) == image]
        require(all(r['prediction'] == r['plain_prediction'] and float(r['max_logit_error']) <= .1 and
                    float(r['max_imag']) <= .1 for r in rows), 'failed numerical check')
        print(f"image={image} label={rows[0]['label']} top1={rows[0]['prediction']} "
              f"max_error={max(float(r['max_logit_error']) for r in rows):.7f}")
    samples = [(i, j) for i in (0, 1) for j in range(repeats)]
    eager = [float(pairs[i, j, 0]['hefra_ms']) for i, j in samples]
    graph = [float(pairs[i, j, 66]['hefra_ms']) for i, j in samples]
    times('Direct, GPU-resident eager', [float(pairs[i, j, 0]['direct_ms']) for i, j in samples])
    times('Hefra, eager', eager)
    times('Hefra, operator graphs', graph)
    delta = [b-a for a, b in zip(eager, graph)]
    print(f'Paired median change: {median(delta):+.3f} ms, '
          f'{median((b/a - 1)*100 for a, b in zip(eager, graph)):+.2f}% '
          f'({sum(d < 0 for d in delta)}/{len(delta)} faster)')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('trial', type=Path)
    args = parser.parse_args()
    summarize(args.baseline.read_text().splitlines(), args.trial.read_text().splitlines())
