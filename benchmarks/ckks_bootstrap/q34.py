"""B4.6.4: complete Q34/P9 S2C-first refresh via the native bootstrap strategy."""
import argparse
from array import array
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks._ckks_client import CkksClient
from benchmarks._single_track_driver import CPU_BUILTINS, empty_export_dir
from benchmarks.ckks_bootstrap import run, wide

N = 65536
SCALE = 2.**40


def compile_graph(root, recovery, *, automatic=False):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Profile, compile_stage1, verify_rns_artifact
    from hefra.bench import ckks_bootstrap
    ckks_bootstrap.register_passes()
    ty = f'!fhe.ct<ctx=@ctx0, keyset=@ks0, level=3, ncomp=2, scale={SCALE:.17e}:f64>'

    @fhe_func(logN=16, input_types={'x': ty}, input_bounds={'x': 1.})
    def graph(x):
        return fhe.bootstrap(x, target_level=None if automatic else 11)

    a = compile_stage1(graph, root, context=wide.context('q34p9'), profile=Profile(bottom_scale=2.**50),
                       bootstrap_passes=[f'bench-ckks-bootstrap-s2c{{recovery={recovery}}}'], allow_research=True)
    return verify_rns_artifact(a.root, allow_research=True)


def check_graph(a, recovery, *, real_k=None):
    from hefra.stage1 import scale_bits
    ctx, m = a.context, a.manifest
    ctx.security_check()
    src, = m['interface']['inputs']
    dst, = m['interface']['outputs']
    real = real_k is not None
    target = 21 if real else 11
    assert tuple(src['basis']) == ctx.basis_at_level[3] and tuple(dst['basis']) == ctx.basis_at_level[target]
    assert src['scale_bits'] == scale_bits(SCALE) and dst['scale_bits'] == scale_bits(SCALE if real else 2.**50)
    assert src['keyset'] == dst['keyset'] == 'ks0' and src['ncomp'] == dst['ncomp'] == 2
    assert m['numerical_status'] == m['conditional_status'] == 'Unknown'
    assert not (m['research'] or m['imports'] or m['raw_blobs']) and m['evk_storage'] == 'compact'
    plan, = m['bootstrap']['plans']
    assert plan.get('real_projection', False) is real
    if real:
        assert real_k in (12, 17) and recovery == 32
        assert plan['proposal']['template'] == f's2c_q43_real_k{real_k}'
        counts = dict(cross=2, rot=76, relin=18 if real_k == 12 else 22, conj=2)
    else:
        assert plan['proposal']['template'] == {512: 's2c_q34', 128: 's2c_q34_r128'}[recovery]
        counts = dict(cross=2, rot=76, relin=44, conj=3)
    boundary = plan['pre_steps']
    assert [step[0] for step in plan['schedule'][boundary-1:boundary+1]] == [0, 39 if real else 30]
    sites = m['keyswitch']['sites']
    assert m['keyswitch']['version'] == 2 and len(sites) == sum(counts.values())
    assert all(s['requirement']['scope'] == plan['site_id'] for s in sites)
    assert [s['evk_id'] for s in sites[38:40]] == ['ks0.cross.boot_sparse_h32.p2.w2', 'boot_sparse_h32.cross.ks0']
    assert Counter(k['kind'] for k in m['evks']) == counts
    with a.module.context:
        assert a.module.operation.verify()
        ops = Counter(op.operation.name for op in a.module.body.operations[0].regions[0].blocks[0].operations)
        assert ops['rns.mod_raise'] == 2 and ops['rns.key_switch_inner'] == len(sites)
        assert not {'rns.opaque_call', 'rns.drop_limbs', 'rns.encode_ckks'}.intersection(ops)
    return src, dst


def samples(seed, pattern='mixed'):
    corners = [.5+.5j, -.5+.5j, .5-.5j, -.5-.5j]
    if pattern == 'zeros':
        return np.zeros(N//2, dtype=np.complex128)
    if pattern == 'corners':
        return np.tile(corners, N//8)
    if pattern in ('real', 'imaginary'):
        x = samples(seed)
        return x.real.astype(np.complex128) if pattern == 'real' else 1j*x.imag
    if pattern != 'mixed':
        raise ValueError('unknown full-slot pattern')
    rng = np.random.default_rng(seed)
    x = rng.uniform(-.5, .5, N//2) + 1j*rng.uniform(-.5, .5, N//2)
    x[:4] = corners
    x[4:8] = 0
    return x


def errors(x, y, recovery, *, real_projection=False):
    if real_projection:
        assert recovery == 32
        # Compare the whole complex result to Re(x), including imaginary leakage.
        x = x.real.astype(np.complex128)
    delta = abs(x-y)
    assert x.shape == y.shape == (N//2,) and np.all(np.isfinite(delta))
    # Separate the known sine curvature from all remaining error sources;
    # this is not a measurement of just the EVK or just the DFT error.
    a = 2*np.pi/recovery
    sine = (np.sin(a*x.real)+1j*np.sin(a*x.imag))/a
    corners = delta[(abs(x.real) == .5) & (real_projection | (abs(x.imag) == .5))]
    zeros = delta[x == 0]
    stats = dict(max_abs_error=float(delta.max()), rms=float(np.sqrt(np.mean(delta**2))),
                 max_real=float(abs((x-y).real).max()), max_imag=float(abs((x-y).imag).max()),
                 corners=float(corners.max()) if corners.size else None, zeros=float(zeros.max()) if zeros.size else None,
                 sine_curvature=float(abs(sine-x).max()), residual=float(abs(y-sine).max()))
    tolerance = 1e-3 if real_projection else {128: 1e-4, 512: 1e-5}[recovery]
    if not stats['max_abs_error'] < tolerance:
        raise ValueError(f'full-slot error exceeds sample threshold: {stats}')
    return stats


def execute(work, cache, a, recovery, fmt, seed, slot_seed, nonce, s1_time, pattern='mixed', *, real_k=None):
    from hefra.hw import NativeHwQuery
    from hefra.stage1 import scale_from_bits
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    src, dst = check_graph(a, recovery, real_k=real_k)
    ctx, m = a.context, a.manifest
    real = real_k is not None
    limbs = len(dst['basis'])
    values = samples(slot_seed, pattern)
    with closing(CkksClient(ctx, fmt, seed=seed)) as client:
        x = client.encrypt(values, src['basis'], SCALE, nonce=nonce)
        t = perf_counter()
        ids, mounts = client.provision_evks(m['evks'], cache/'evk', workers=1)
        provision = perf_counter()-t
        assert len(ids) == len(mounts) == 12
        cpu = ['cpu', 'cpu', ['llvm-cpu'], 0, 'unprofiled', [12 << 30, 1, 1, None]]
        target = NativeHwQuery(json.dumps([1, [cpu], [], [], [], [], []]))
        store = work/'params'
        t = perf_counter()
        bundle = compile_stage2_cpu(a.root, work/'cpu.hefra', residue_format=fmt, evk_content_ids=ids,
                                    hw_query=target, param_store_dir=store, allow_research=True)
        cpu_compile = perf_counter()-t
        digest = sha256(bundle.read_bytes()).digest()
        t = perf_counter()
        words, _, counters = run_cpu_bundle(bundle, x, bundle_sha256=digest, residue_format=fmt, mounts=mounts,
                                            allowlist=CPU_BUILTINS, param_store_dir=store, output_words=2*N*limbs)
        cpu_wall = perf_counter()-t
        assert counters.invocations_completed == 1 and counters.live_allocations == counters.validation_bytes_read == 0
        y = array(x.typecode, words)
        decoded = np.asarray(client.decrypt(y, dst['basis'], scale_from_bits(dst['scale_bits'])))
    paths = {k: Path(mounts['evk', h]) for k, h in ids.items()}
    pt = [p for p in json.loads((store/'manifest.json').read_bytes())['parameters'] if p['scope'] == 'pt']
    assert len(pt) == len(m['pt_blobs'])
    for i, p in enumerate(pt):
        paths[i] = store/'pt'/(p['key']+'.bin')
    row = dict(case='s2c_real' if real else 's2c_first', profile=f'q{len(ctx.working_prime_universe)}p{len(ctx.ordered_P)}',
               N=N, weight=32, level=3, level_out=21 if real else 11, recovery=recovery,
               k=real_k if real else (17 if recovery == 512 else 16),
               seed=seed, slot_seed=slot_seed, nonce=nonce, pattern=pattern,
               context_id=ctx.context_id, stage1_digest=a.root_digest, residue_format=fmt,
               security_profile=ctx.security_profile, qp_bits=prod(ctx.working_prime_universe+ctx.ordered_P).bit_length(),
               numerical_status='Unknown', conditional_status='Unknown', input_limbs=[6], output_limbs=[limbs],
               input_scale_bits=src['scale_bits'], output_scale_bits=[dst['scale_bits']], keys=len(ids),
               switches=len(m['evks']), evk_bytes=sum(Path(p).stat().st_size for p in mounts.values()),
               pt_bytes=sum(p['byte_length'] for p in pt), s1_reload_s=s1_time, provision_s=provision,
               cpu_compile_s=cpu_compile, cpu_wall_s=cpu_wall, cpu_call_ms=counters.invocation_wall_ns/1e6,
               input_sha256=sha256(x).hexdigest(), cpu_sha256=sha256(y).hexdigest(),
               **errors(values, decoded, recovery, real_projection=real))
    if real:
        row.update(real_projection=True, degree=22 if real_k == 12 else 30, double_angles=3,
                   input_imag_max=float(abs(values.imag).max()), identity_distance=float(abs(values-decoded).max()))
    print(json.dumps(row, allow_nan=False), flush=True)
    return (a, row, x, (y,), ids, mounts), paths


def paired_execution(work, cache, a, elapsed, recovery, seed, slot_seed, nonce, root, targets, placement, pattern,
                     *, real_k=None):
    (l, narrow), (r, broad) = (execute(work/fmt, cache, a, recovery, fmt, seed, slot_seed, nonce, elapsed, pattern,
                                      real_k=real_k) for fmt in wide.WORDS)
    assert array('Q', l[2]) == r[2] and array('Q', l[3][0]) == r[3][0]
    assert l[1]['max_abs_error'] == r[1]['max_abs_error'] and l[1]['rms'] == r[1]['rms']
    assert narrow.keys() == broad.keys()
    for k in narrow:
        wide._check_files(narrow[k], broad[k])
    exports = []
    for fixture in (l, r):
        word = fixture[1]['residue_format'].split('_')[1]
        for target in targets:
            tag = f"{fixture[1]['profile']}_k{real_k}" if real_k else f'q34_r{recovery}'
            exports.append(run.export(root, cache, f'{tag}_{word}', target, fixture, placement=placement))
    return [l[1], r[1]], exports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recovery', choices=(128, 512), type=int, nargs='+', default=[512])
    parser.add_argument('--automatic', action='store_true')
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--slot-seed', type=int, default=41)
    parser.add_argument('--nonce', type=int, default=43)
    parser.add_argument('--pattern', choices=('mixed', 'zeros', 'corners'), default='mixed')
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--report-json', type=Path)
    parser.add_argument('--export-dir', type=Path)
    parser.add_argument('--targets', nargs='+', type=Path, default=[])
    run.placement_args(parser)
    args = parser.parse_args()
    placement = run.placement_options(parser, args)
    if not __debug__ or bool(args.export_dir) != bool(args.targets):
        parser.error('enable assertions and supply --export-dir together with --targets')
    for seq in (args.recovery, [t.stem for t in args.targets]):
        if len(set(seq)) != len(seq):
            parser.error('duplicate experiment')
    root = empty_export_dir(args.export_dir) if args.export_dir else None
    rows, exports = [], []
    with tempfile.TemporaryDirectory() as tmp:
        cache = args.cache_dir.resolve() if args.cache_dir else Path(tmp)
        if root and cache.is_relative_to(root):
            parser.error('keep compiler cache outside export')
        for recovery in args.recovery:
            with tempfile.TemporaryDirectory(dir=tmp) as work:
                t = perf_counter()
                a = compile_graph(Path(work)/'graph.s1', recovery, automatic=args.automatic)
                pair, bundles = paired_execution(Path(work), cache, a, perf_counter()-t, recovery, args.seed,
                                                 args.slot_seed, args.nonce, root, args.targets, placement, args.pattern)
            rows.extend(pair)
            exports.extend(bundles)
    if args.report_json:
        args.report_json.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
    if root:
        run.publish(root, exports)


if __name__ == '__main__':
    main()
