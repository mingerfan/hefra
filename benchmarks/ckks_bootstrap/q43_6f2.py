r"""6f-2: build a FULL Q6 -> Q24 refresh and both CUDA targets, one case per process.

Large-memory compiler host ONLY (no GPU needed). From the checkout:

    export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
    export HEFRA_NVCC=/usr/local/cuda/bin/nvcc HEFRA_PTXAS=$HOME/hefra-rt-16881f4/ptxas
    export TMPDIR=$(mktemp -d /tmp/6f2.XXXXXXXX)
    script=benchmarks/ckks_bootstrap/q43_6f2.py
    HEFRA_JOBS=24 uv run --locked hefra --build-only "$script"
    pids=()
    for c in A D1 D3; do
      uv run --locked hefra "$script" compile --case "$c" --build-dir "$TMPDIR/build" \
        --cache-dir "$TMPDIR/cache" >"$TMPDIR/$c.log" 2>&1 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || exit 1; done
    for sm in 70 80; do
      uv run --locked python -m benchmarks.ckks_bootstrap.q43_6f2 pack --sm "$sm" \
        --build-dir "$TMPDIR/build" --export-dir "$TMPDIR/sm$sm"
      uv run --locked python -m benchmarks.ckks_bootstrap.q43_6f2_trace --pack "$TMPDIR/sm$sm"
    done

Transfer only the chosen pack, e.g. stream `tar -C "$TMPDIR/sm80" -cf - .`
into `tar -C "$empty_tmpdir" -xf -` on the bare GPU host. Never put a pack in
/work. Keep one host.json and both model sets until the independent captures
are analyzed (q43_6f2_trace); see q43_6f2_verify and q43_6f2_summary for usage.
All files are trusted benchmark fixtures. Keys and samples are deterministic.
"""
import argparse
from array import array
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks._single_track_driver import CPU_BUILTINS, _link_or_copy, empty_export_dir, finish_pack, publish_wire
from benchmarks.ckks_bootstrap.q43_6f2_verify import CASES, LAYERS, N, check_cpu

TARGETS = {70: '1x_v100_pcie', 80: '1x_a800_pcie'}
PLACEMENT = dict(parameter_residency='resident', parameter_budget_bytes=8 << 30)


def _stage1(root, case):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import compile_stage1, verify_rns_artifact
    from benchmarks.ckks_bootstrap import q43, wide
    if case == 'A':
        return q43.compile_graph(root, 'q43p11', 17)
    from benchmarks.ckks_bootstrap import c2s_layer0_double_region as regions
    candidate = regions.DoubleHoist() if case == 'D1' else regions.TripleDouble()
    ty = '!fhe.ct<ctx=@ctx0, keyset=@ks0, level=3, ncomp=2, scale=1.099511627776e12:f64>'

    @fhe_func(logN=16, input_types={'x': ty}, input_bounds={'x': 1.})
    def graph(x):
        return fhe.bootstrap(x, target_level=21, real_projection=True)

    compile_stage1(graph, root, context=wide.context('q43p11'), allow_research=True,
                   region_candidates=[candidate])
    return verify_rns_artifact(root, allow_research=True)


def _check_graph(a, case):
    from hefra.mlir import inspect_type
    from benchmarks.ckks_bootstrap import q34, wide
    m = a.manifest
    p, = m['bootstrap']['plans']
    assert a.context == wide.context('q43p11') and m['version'] == 1 and m['evk_storage'] == 'compact'
    assert p['real_projection'] and p['proposal']['template'] == 's2c_q43_real_k17'
    assert not (m['research'] or m['imports'] or m['raw_blobs']) and 'region' not in p
    assert m['keyswitch']['version'] == 2 and len(m['keyswitch']['sites']) == 102
    assert Counter(e['kind'] for e in m['evks']) == dict(rot=76, cross=2, conj=2, relin=22)
    n = LAYERS[case]
    if not n:
        assert 'regions' not in m and 'region_calls' not in p
        q34.check_graph(a, 32, real_k=17)
    definitions = m.get('regions', {}).get('definitions', [])
    calls = p.get('region_calls', [])
    assert len(definitions) == n and len({d['definition_id'] for d in definitions}) == n
    assert [d['region_id'] for d in definitions] == [f'c2s.l{i}' for i in range(n)]
    assert calls == [dict(site_scope=p['site_id'], region_id=d['region_id'], definition_id=d['definition_id'])
                     for d in definitions]
    with a.module.context:
        assert a.module.operation.verify()
        main, *private = a.module.body.operations
        ops = [v.operation for v in main.regions[0].blocks[0].operations]
        callees = [op.attributes['callee'].value for op in ops if op.name == 'func.call']
        assert len(private) == n and callees == [fn.attributes['sym_name'].value for fn in private]
        assert callees == [d['definition_id'] for d in definitions]
        counts = Counter(op.name for op in ops)
        assert counts['rns.mod_raise'] == 2 and counts['rns.embed_p'] == 0
        bodies = []
        for i, fn in enumerate(private):
            definition = definitions[i]
            assert fn.attributes['sym_visibility'].value == 'private'
            assert fn.attributes['hefra.region_id'].value == definition['region_id']
            body = [v.operation for v in fn.regions[0].blocks[0].operations]
            c = Counter(op.name for op in body)
            q = wide.Q43[:43-i]
            pts = [inspect_type(op.result.type) for op in body if op.name == 'rns.pt_ref']
            assert len(pts) == (32 if i == 0 else 63) and all(tuple(t['basis']) == q+a.context.ordered_P for t in pts)
            assert c['rns.embed_p'] == 2 and c['rns.key_switch_inner'] == (10 if i == 0 else 14)
            assert c['rns.mod_up'] == (16 if i == 0 else 32) and c['rns.mod_down'] == (5 if i == 0 else 9)
            assert not (c['rns.rescale_last'] or c['rns.rescale_basis'] or c['func.call'])
            bodies.append(dict(**calls[i], working_level=definition['working_level'], qp_rows=len(q)+11,
                               input_scale_bits=definition['input_scale_bits'], output_scale_bits=definition['output_scale_bits'],
                               pt_scale_bits=definition['plaintexts']['scale_bits'], ops=c))
        assert counts['rns.key_switch_inner'] + sum(b['ops']['rns.key_switch_inner'] for b in bodies) == 102
    return dict(stage1_digest=a.root_digest, schedule_states=len(p['schedule']), main_ops=counts, definitions=bodies)


def _cpu(work, cache, a, case, fmt, workers):
    import numpy as np
    from hefra.hw import NativeHwQuery
    from hefra.stage1 import scale_from_bits
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    from benchmarks._ckks_client import CkksClient
    from benchmarks.ckks_bootstrap import q34, wide
    ctx, m = a.context, a.manifest
    src, = m['interface']['inputs']
    dst, = m['interface']['outputs']
    assert tuple(src['basis']) == wide.Q43[:6] and tuple(dst['basis']) == wide.Q43[:24]
    assert src['ncomp'] == dst['ncomp'] == 2 and src['keyset'] == dst['keyset'] == 'ks0'
    work.mkdir()
    store = work/'params'
    # u64 D3 alone has > 13 GiB of parameters. This is the target capacity,
    # not a residency request (CUDA residency options are invalid on CPU).
    cpu = ['cpu', 'cpu', ['llvm-cpu'], 0, 'unprofiled', [32 << 30, 1, 1, None]]
    target = NativeHwQuery(json.dumps([1, [cpu], [], [], [], [], []]))
    values = q34.samples(wide.SLOT_SEED, 'real')
    with closing(CkksClient(ctx, fmt, seed=wide.SEED)) as client:
        x = client.encrypt(values, src['basis'], scale_from_bits(src['scale_bits']), nonce=wide.NONCE)
        t = perf_counter()
        ids, mounts = client.provision_evks(m['evks'], cache/'evk', workers=workers)
        provision = perf_counter()-t
        t = perf_counter()
        bundle = compile_stage2_cpu(a.root, work/'model.hefra', hw_query=target, residue_format=fmt,
                                    evk_content_ids=ids, param_store_dir=store, allow_research=True)
        elapsed = perf_counter()-t
        digest = sha256(bundle.read_bytes()).digest()
        words, _, stats = run_cpu_bundle(bundle, x, bundle_sha256=digest, residue_format=fmt,
                                        mounts=mounts, param_store_dir=store, output_words=2*N*24,
                                        allowlist=CPU_BUILTINS, allow_research=True)
        assert stats.invocations_completed == 1 and stats.live_allocations == stats.validation_bytes_read == 0
        assert stats.current_vram_bytes == stats.quarantined == 0
        y = array(x.typecode, words)
        assert len(x) == 2*N*6 and len(y) == 2*N*24
        actual = np.asarray(client.decrypt(y, dst['basis'], scale_from_bits(dst['scale_bits'])))
        errors = q34.errors(values, actual, 32, real_projection=True)
    paths = {name: Path(mounts['evk', key]) for name, key in ids.items()}
    params = json.loads((store/'manifest.json').read_bytes())['parameters']
    pts = [p for p in params if p['scope'] == 'pt']
    assert len(ids) == len(mounts) and len(pts) == len(m['pt_blobs']) == 357
    qp = Counter()
    for i, param in enumerate(pts):
        primes = param['descriptor']['ordered_prime_ids']
        if 43 in primes:
            q = len(primes)-11
            assert primes == [*range(q), *range(43, 54)]
            qp[len(primes)] += 1
        paths[i] = store/'pt'/(param['key']+'.bin')
    row = dict(case=case, N=ctx.N, stage1_digest=a.root_digest, context_id=ctx.context_id, residue_format=fmt,
               input_scale_bits=src['scale_bits'], output_scale_bits=dst['scale_bits'], input_limbs=[6], output_limbs=[24],
               numerical_status=m['numerical_status'], conditional_status=m['conditional_status'], pattern='real',
               seed=wide.SEED, slot_seed=wide.SLOT_SEED, nonce=wide.NONCE, k=17, degree=30, recovery=32, weight=32,
               switches=len(m['evks']), keys=len(ids), evk_bytes=sum(Path(p).stat().st_size for p in mounts.values()),
               plaintexts=len(pts), pt_bytes=sum(p['byte_length'] for p in pts),
               qp_pt_by_rows={str(q): n for q, n in qp.items()},
               provision_s=provision, cpu_compile_s=elapsed, cpu_call_ms=stats.invocation_wall_ns/1e6,
               input_sha256=sha256(x).hexdigest(), cpu_sha256=sha256(y).hexdigest(), **errors)
    check_cpu(row)
    print(json.dumps(row, allow_nan=False), flush=True)
    return row, x, y, ids, mounts, paths


def _export(root, work, cache, a, fixture, sm):
    from hefra.stage2 import compile_stage2_cuda
    from benchmarks.ckks_bootstrap import q34_trace
    row, _, _, ids, mounts, _ = fixture
    work.mkdir()
    store = work/'params'
    target = Path(__file__).resolve().parents[2]/'targets'/(TARGETS[sm]+'.toml')
    t = perf_counter()
    # Pin the static launch family of q43_trace, regardless of whether this
    # compiler build also offers the optional NVPTX pointwise backend.
    bundle = compile_stage2_cuda(a.root, work/'model.hefra', hw_query=target, residue_format=row['residue_format'],
                                 evk_content_ids=ids, param_store_dir=store, cache_dir=cache/'cubins',
                                 async_queues=True, fuse_pointwise_nvptx=False, allow_research=True, **PLACEMENT)
    elapsed = perf_counter()-t
    plan = q34_trace._resident_plan(bundle, 24)
    launches = Counter(s.op for s in plan.sites.values())
    assert launches['embed_p'] == 2*LAYERS[row['case']]
    wire = publish_wire(root, bundle, store, mounts, row['residue_format'], case_dir=root/f'sm{sm}')
    assert wire['target_sm'] == sm and wire['ranks'] == 1 and sum(wire['root_bytes']) <= 32 << 30
    assert sum(wire['root_bytes'][3:]) == row['pt_bytes']+row['evk_bytes']
    print(row['case'], sm, wire['bundle_sha256'], 'launches', len(plan.sites), 'compile_s', elapsed, flush=True)
    return dict(wire, **row, name=row['case'], suite='q43_6f2', target=target.stem, hds_launches=launches,
                placement=PLACEMENT, parameter_residency='resident', cuda_compile_s=elapsed)


def compile_case(args):
    from benchmarks.ckks_bootstrap import wide
    root = empty_export_dir(args.build_dir/args.case)
    with TemporaryDirectory(prefix='q43-'+args.case+'-') as tmp:
        work = Path(tmp)
        cache = args.cache_dir.resolve() if args.cache_dir else work/'cache'
        if cache.is_relative_to(root):
            raise ValueError('cache must be outside the export')
        t = perf_counter()
        a = _stage1(work/'model.s1', args.case)
        stage1_s = perf_counter()-t
        graph = _check_graph(a, args.case)
        print(args.case, 'stage1_s', stage1_s, a.root_digest, flush=True)
        with TemporaryDirectory(dir=work) as cpudir:
            left, right = (_cpu(Path(cpudir)/fmt, cache, a, args.case, fmt, args.workers) for fmt in wide.WORDS)
            assert array('Q', left[1]) == right[1] and array('Q', left[2]) == right[2]
            assert left[5].keys() == right[5].keys()
            for key in left[5]:
                wide._check_files(left[5][key], right[5][key])
            for k in ('max_abs_error', 'rms', 'max_imag', 'residual', 'input_scale_bits', 'output_scale_bits'):
                assert left[0][k] == right[0][k]
            (root/'input.bin').write_bytes(left[1])
            (root/'cpu.bin').write_bytes(left[2])
        exports = []
        for sm in TARGETS:
            with TemporaryDirectory(dir=work) as gpu:
                exports.append(_export(root, Path(gpu)/'cuda', cache, a, left, sm))
        assert exports[0]['hds_launches'] == exports[1]['hds_launches']
        report = dict(case=args.case, **graph, stage1_s=stage1_s, cpu=[left[0], right[0]],
                      cpu_equal=True, parameters_compared=len(left[5]), cuda=exports)
        (root/'host.json').write_text(json.dumps(report, allow_nan=False, indent=2)+'\n')


def pack(args):
    root = empty_export_dir(args.export_dir)
    cases, host = [], {}
    for case in CASES:
        src = args.build_dir.resolve()/case
        entry = host[case] = json.loads((src/'host.json').read_bytes())
        assert entry['case'] == case and entry['cpu_equal']
        row, = [r for r in entry['cuda'] if r['target_sm'] == args.sm]
        assert all(row[k] == v for k, v in entry['cpu'][0].items())
        check_cpu(row)
        for label in ('bundle', 'catalog'):
            path = src/row[label]
            row[label] = f'{case}/{path.name}'
            _link_or_copy(path, root/row[label])
        for label in ('input.bin', 'cpu.bin'):
            _link_or_copy(src/label, root/case/label)
        for rel, _, _ in row['mounts']:
            assert rel.startswith('params/') and '..' not in Path(rel).parts
            _link_or_copy(src/rel, root/rel)
        cases.append(row)
        entry['cuda'] = [{k: r[k] for k in ('target_sm', 'bundle_sha256', 'cuda_compile_s', 'hds_launches', 'root_bytes')}
                         for r in entry['cuda']]
    assert len({r['input_sha256'] for r in cases}) == 1
    assert [host['A']['schedule_states']-host[c]['schedule_states'] for c in CASES] == [0, 72, 348]
    finish_pack(root, dict(version=1, sm=args.sm, cases=cases))
    for filename in ('placement.py', 'q43_6f2_verify.py'):
        shutil.copyfile(Path(__file__).with_name(filename), root/filename)
    (root/'host.json').write_text(json.dumps(host, allow_nan=False, indent=2)+'\n')
    print(root, 'unique parameter bytes:', sum(p.stat().st_size for p in (root/'params').rglob('*.bin')))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='mode', required=True)
    build = sub.add_parser('compile', help='large-memory server only; both CPU widths and SM70/80 for one case')
    build.add_argument('--case', choices=CASES, required=True)
    build.add_argument('--cache-dir', type=Path)
    build.add_argument('--workers', type=int, default=1, help='EVK provisioning processes per case')
    deploy = sub.add_parser('pack', help='deduplicate completed cases into a standalone single-SM deployment')
    deploy.add_argument('--sm', type=int, choices=TARGETS, required=True)
    deploy.add_argument('--export-dir', type=Path, required=True)
    for command in (build, deploy):
        command.add_argument('--build-dir', type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or getattr(args, 'workers', 1) < 1:
        parser.error('enable assertions and use positive worker count')
    (compile_case if args.mode == 'compile' else pack)(args)


if __name__ == '__main__':
    main()
