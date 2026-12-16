"""Fixed inputs, independent CPU verification, and optional CUDA KeySwitch policy comparisons."""
import argparse
from array import array
from contextlib import closing
from hashlib import sha256
from itertools import islice
import json
from math import log2, prod, sqrt
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks._ckks_client import CkksClient
from benchmarks._single_track_driver import CPU_BUILTINS, empty_export_dir
from benchmarks.ckks_bootstrap import run, strategy_demo, wide

POLICIES = ('full', 'compact', 'digits', 'bytes', 'moddown', 'reuse', 'hoist', 'adaptive')
SSE_CASES = ('sse_dense', 'sse_radix2')
CASES = ('low', 'mixed', 'dense', 'chain', 'double', 'radix2', 'refresh', *SSE_CASES)


def radix_context():
    from hefra.stage1 import BootstrapProfile, CryptoContext
    from hefra.stage1._native_data import _is_prime
    n = 1024

    def primes(bits, length):
        return tuple(islice(filter(_is_prime, range(2**bits-2*n+1, 2**(bits-1), -2*n)), length))

    depth = BootstrapProfile(slots=n//2, transform='radix2').depth
    high = primes(59, depth+7)
    q = primes(60, 1) + primes(51, 2) + high[:depth]
    return CryptoContext(n, q, high[depth:], tuple(q[:i+1] for i in range(len(q))),
                         tuple(q[i:i+6] for i in range(0, len(q), 6)), security_profile='test-only-ternary')


def sse_context(radix):
    """Split only the bottom product; real 49 or 51/59 bit tail drops are unchanged."""
    from dataclasses import replace
    from hefra.stage1._native_data import _is_prime
    ctx = radix_context() if radix else strategy_demo.toy_context()
    step = 2*ctx.N
    bits = 30 if radix else 29
    bottom = tuple(islice(filter(_is_prime, range(2**bits-step+1, 1, -step)), 2))
    q = bottom + ctx.working_prime_universe[1:]
    p = ctx.ordered_P if radix else tuple(islice(filter(_is_prime, range(2**59-step+1, 1, -step)), 3))
    width = 6 if radix else 3
    return replace(ctx, working_prime_universe=q, ordered_P=p, basis_at_level=tuple(q[:j] for j in range(2, len(q)+1)),
                   digit_partition=tuple(q[i:i+width] for i in range(0, len(q), width)))


def circuit(case):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Profile
    if case in ('low', 'mixed'):
        ctx = wide.context('q43p11')
        q = 6 if case == 'low' else 24
        level = ctx.basis_at_level.index(ctx.working_prime_universe[:q])
        port = f'!fhe.ct<ctx=@ctx0, keyset=@ks0, level={level}, ncomp=2, scale={wide.SCALE:.17e}:f64>'

        @fhe_func(logN=16, input_types={'x': port}, input_bounds={'x': 1.})
        def graph(x):
            a = fhe.rotate(x, 1)
            if case == 'low':
                return a
            b = fhe.rotate(x, 2)
            low = fhe.mod_drop(x, 3)  # physical Q6, not Q4
            chain = low
            for _ in range(4):
                chain = fhe.rotate(chain, 1)
            return (fhe.mod_drop(a, 0), fhe.mod_drop(b, 0), chain, fhe.conjugate(low), fhe.relin(fhe.square(low)))

        return ctx, graph, dict(profile=Profile(bottom_scale=wide.SCALE)), level

    radix = case in ('radix2', 'sse_radix2')
    if case in SSE_CASES:
        ctx = sse_context(radix)
        boot = 'bench-ckks-bootstrap-chain{sse=true radix2='+str(radix).lower()+'}'
    else:
        ctx = radix_context() if radix else strategy_demo.toy_context()
        boot = 'bench-ckks-bootstrap-chain' if case == 'chain' else 'hefra-bootstrap-' + ('radix2' if radix else 'dense')

    @fhe_func(logN=ctx.N.bit_length()-1, input_bounds={'x': 1.})
    def graph(x: fhe.Ciphertext):
        y = fhe.bootstrap(x, target_level=2)
        if case in ('double', 'radix2', *SSE_CASES):
            z = y**4
            return y, z, fhe.bootstrap(z, target_level=1)
        return y

    return ctx, graph, dict(profile=Profile(bottom_scale=2.**51 if radix else strategy_demo.SCALE),
                            bootstrap_passes=[boot]), 0


def reference(case, values):
    if case in ('low', 'mixed'):
        first = values[1:] + values[:1]
        if case == 'low':
            return [first]
        return [first, values[2:] + values[:2], values[4:] + values[:4],
                [v.conjugate() for v in values], [v*v for v in values]]
    if case in ('double', 'radix2', *SSE_CASES):
        fourth = [z**4 for z in values]
        return [values, fourth, fourth]
    return [values]


def work_counts(a):
    """Count logical work after the same RNS CSE as Stage 2, before placement."""
    from hefra.mlir import inspect_type, ir
    from hefra.stage2._native_params import ParamPlanner
    from hefra.stage2._native_simplify import simplify_rns
    module = a.module  # Stage 2 will always reload the original immutable artifact
    with module.context, ir.Location.unknown():
        assert module.operation.verify()
        simplify_rns(module, ParamPlanner(a, 8, 'auto', None))
        ops = [v.operation for v in module.body.operations[0].regions[0].blocks[0].operations]
        digits = [d for op in ops if op.name == 'rns.key_switch_inner'
                  for d in inspect_type(op.operands[-1].type)['active_digits']]
        return dict(live_mod_up=sum(op.name == 'rns.mod_up' for op in ops), live_digits=len(digits),
                    digit_histogram=[digits.count(d) for d in range(max(digits)+1)])


def describe(a, policy):
    ks = a.manifest['keyswitch']
    counts = work_counts(a)
    sizes = [(s['p_count'], s['digit_width']) for s in ks.get('schemes', [])]
    keys = {}
    ctx = a.context
    for ref in a.manifest['evks']:
        layout = ref.get('storage', {})
        p = layout.get('ordered_P', ctx.ordered_P)
        digits = layout.get('digit_partition', ctx.digit_partition)
        work = set(ref['basis'][:-len(p)])
        maximum = max(prod(work.intersection(row)) for row in digits)
        margin = log2(prod(p))-log2(maximum)
        key = keys.setdefault(ref['key_name'], dict(q=len(layout.get('storage_Q', ctx.working_prime_universe)),
                              p=len(p), digits=layout.get('digit_ids', list(range(len(digits)))),
                              minimum_margin_bits=margin, references=0))
        key['minimum_margin_bits'] = min(key['minimum_margin_bits'], margin)
        key['references'] += 1
    counts.update(policy=policy, fixed=not any(w for _, w in sizes), compared_full=False,
                  schemes=len({s['scheme_id'] for s in ks['sites']}), scheme_sizes=sizes,
                  planned_digits=sum(len(s['active_digit_ids']) for s in ks['sites']), coverage=keys)
    assert counts['live_mod_up'] <= counts['live_digits'] <= counts['planned_digits']
    return counts


def _compare_slice(ctx, refs, mounts, ids, full):
    """Read retained pairs directly from an independently generated full v0 file."""
    primes = ctx.working_prime_universe + ctx.ordered_P
    pair = 16 * ctx.N
    records = {e['key_name']: e['storage'] for e in refs}
    assert ids.keys() == full.keys() == records.keys()
    for key, s in records.items():
        assert tuple(s['ordered_P']) == ctx.ordered_P and tuple(map(tuple, s['digit_partition'])) == ctx.digit_partition
        with full[key].open('rb') as old, Path(mounts['evk', ids[key]]).open('rb') as new:
            for digit in s['digit_ids']:
                for prime in s['storage_Q'] + s['ordered_P']:
                    old.seek(pair * (digit*len(primes) + primes.index(prime)))
                    data = new.read(pair)
                    assert len(data) == pair and data == old.read(pair)
            assert not new.read(1)


def strategy_name(policy, ranks, budget):
    if policy == 'compact':
        return 'hefra-ks-fixed'
    strategy = 'bench-ckks-bootstrap-ks-' + policy
    if policy == 'adaptive':
        strategy += f'{{ranks={ranks} budget-mib={budget}}}'
    return strategy


def execute(folder, cache, case, policy, ranks, budget, baseline):
    from hefra.stage1 import compile_stage1, scale_from_bits
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    ctx, graph, opts, level = circuit(case)
    strategy = strategy_name(policy, ranks, budget)
    if policy not in ('full', 'compact'):
        opts['keyswitch_passes'] = [strategy]
    t = perf_counter()
    a = compile_stage1(graph, folder/'graph.s1', context=ctx, allow_research=True,
                       evk_storage='full' if policy == 'full' else 'compact', **opts)
    s1 = perf_counter()-t
    m = a.manifest
    ks = m['keyswitch']
    assert not (m['imports'] or m['research']) and ks['inner_sites'] == list(range(len(ks['sites'])))
    if 'keyswitch_passes' in opts:
        assert ks['strategy'] == strategy
    if case in SSE_CASES:
        plans = m['bootstrap']['plans']
        assert len(plans) == 2 and plans[0]['input_scale_bits'] != plans[1]['input_scale_bits']
        assert all(p['proposal']['template'] == case for p in plans)
        cross = [k['key_name'] for k in m['evks'] if k['kind'] == 'cross']
        assert len(cross) == 4 and cross[:2] == cross[2:] and len(set(cross)) == 2
    counts = describe(a, policy)
    src, = m['interface']['inputs']
    ports = m['interface']['outputs']
    assert tuple(src['basis']) == ctx.basis_at_level[level]
    values = list(strategy_demo.VALUES)
    if ctx.N > 8:
        rng = Random(41)
        values = [complex(rng.uniform(-.5, .5), rng.uniform(-.5, .5)) for _ in range(ctx.N//2)]
    with closing(CkksClient(ctx, run.FMT, seed=17)) as client:
        t = perf_counter()
        ids, mounts = client.provision_evks(m['evks'], cache/'evk', workers=1)
        provision = perf_counter()-t
        store = folder/'params'
        t = perf_counter()
        bundle = compile_stage2_cpu(a.root, folder/'cpu.hefra', residue_format=run.FMT, evk_content_ids=ids,
                                    param_store_dir=store, allow_research=True)
        cpu_compile = perf_counter()-t
        x = client.encrypt(values, src['basis'], scale_from_bits(src['scale_bits']), nonce=43)
        sizes = [2*ctx.N*len(p['basis']) for p in ports]
        output_words = sizes if len(sizes) > 1 else (sizes[0] if sizes[0] != len(x) else None)
        words, _, stats = run_cpu_bundle(bundle, x, bundle_sha256=sha256(bundle.read_bytes()).digest(),
                                        residue_format=run.FMT, mounts=mounts, allowlist=CPU_BUILTINS,
                                        param_store_dir=store, output_words=output_words)
        assert stats.invocations_completed == 1 and not stats.live_allocations
        ys = tuple(array('Q', y) for y in (words if isinstance(words, tuple) else (words,)))
        errors, rms = [], []
        for p, y, want in zip(ports, ys, reference(case, values), strict=True):
            actual = client.decrypt(y, p['basis'], scale_from_bits(p['scale_bits']))
            err = [abs(z-v) for z, v in zip(actual, want, strict=True)]
            tolerance = 1e-7 if case in ('low', 'mixed') else 1e-5
            if not all(e < tolerance for e in err):
                raise ValueError(f'{case}/{policy}: slot error {max(err)}')
            errors.append(max(err))
            rms.append(sqrt(sum(e*e for e in err)/len(err)))
    signature = m['interface'], sha256(x).digest()
    assert baseline.setdefault('input', signature) == signature
    if policy == 'full':
        baseline.update(cpu=ys, files={name: Path(mounts['evk', digest]) for name, digest in ids.items()})
    if policy != 'full' and counts['fixed'] and 'files' in baseline:
        _compare_slice(ctx, m['evks'], mounts, ids, baseline['files'])
        assert ys == baseline['cpu']
        counts['compared_full'] = True
    report = dict(case=case, profile='keyswitch', N=ctx.N, level=level, keys=len(ids), switches=len(ks['inner_sites']),
                  evk_bytes=sum(Path(p).stat().st_size for p in mounts.values()), context_id=ctx.context_id,
                  security_profile=ctx.security_profile, qp_bits=prod(ctx.working_prime_universe+ctx.ordered_P).bit_length(),
                  input_limbs=[len(src['basis'])], output_limbs=[len(p['basis']) for p in ports],
                  pt_bytes=sum(r['byte_len'] for r in m['pt_blobs']), s1_reload_s=s1, provision_s=provision,
                  cpu_compile_s=cpu_compile, cpu_call_ms=stats.invocation_wall_ns/1e6,
                  numerical_status=m['numerical_status'], output_errors=errors, max_abs_error=max(errors), rms=rms,
                  keyswitch=counts)
    print(json.dumps(report, allow_nan=False), flush=True)
    return a, report, x, ys, ids, mounts


def main():
    from hefra.bench import ckks_bootstrap
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', choices=CASES, nargs='+', default=['dense'])
    parser.add_argument('--policies', choices=POLICIES, nargs='+', default=['full', 'compact', 'adaptive'])
    parser.add_argument('--planning-ranks', type=int, default=1)
    parser.add_argument('--planning-budget-mib', type=int, default=0)
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--export-dir', type=Path)
    parser.add_argument('--targets', nargs='+', type=Path)
    run.placement_args(parser)
    args = parser.parse_args()
    placement = run.placement_options(parser, args)
    if not __debug__ or bool(args.export_dir) != bool(args.targets):
        parser.error('enable assertions and pair --export-dir with --targets')
    if not 1 <= args.planning_ranks <= 64 or args.planning_budget_mib < 0:
        parser.error('invalid rank count or KeySwitch budget')
    for seq in (args.cases, args.policies, [t.stem for t in args.targets or ()]):
        if len(set(seq)) != len(seq):
            parser.error('duplicate case, policy or target')
    if 'full' in args.policies and set(args.cases).intersection(SSE_CASES):
        parser.error('SSE requires compact storage: use --policies compact adaptive')
    if 'refresh' in args.cases and (len(args.policies) != 1 or args.policies[0] not in ('compact', 'adaptive', 'reuse')):
        parser.error('one large refresh policy per pack: compact, adaptive or reuse; use run.py for the full control')
    root = empty_export_dir(args.export_dir) if args.export_dir else None
    ckks_bootstrap.register_passes()
    rows = []
    with TemporaryDirectory() as tmp:
        cache = args.cache_dir.resolve() if args.cache_dir else Path(tmp)
        if root and cache.is_relative_to(root):
            parser.error('keep cache outside the export directory')
        for case in args.cases:
            baseline = {}
            for policy in sorted(args.policies, key=lambda p: p != 'full'):
                with TemporaryDirectory(dir=tmp) as folder:
                    if case == 'refresh':
                        from benchmarks.ckks_bootstrap import encrypted_fft
                        passes = [strategy_name(policy, args.planning_ranks, args.planning_budget_mib)]
                        rows.extend(encrypted_fft.run(Path(folder), cache, case, root, args.targets,
                                                      placement=placement, switches=passes))
                        continue
                    fixture = execute(Path(folder), cache, case, policy, args.planning_ranks,
                                      args.planning_budget_mib, baseline)
                    if root:
                        for target in args.targets:
                            rows.append(run.export(root, cache, f'{case}_{policy}', target, fixture, placement=placement))
                    del fixture
    if root:
        run.publish(root, rows)


if __name__ == '__main__':
    main()
