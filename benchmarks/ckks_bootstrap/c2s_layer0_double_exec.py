"""Step 6e: A/C controls from 6a and the Gate 1B-checked D timing ABI.

The full D handoff is always verified. No chopped .s1, fabricated manifest,
selector, modified pass pipeline or projector in the measured region.
"""
import argparse
from array import array
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from benchmarks._ckks_client import CkksClient
from benchmarks._single_track_driver import CPU_BUILTINS, empty_export_dir, finish_pack, publish_wire
from benchmarks.ckks_bootstrap import c2s_layer0_hoist as base, q34, q34_trace, wide
from benchmarks.ckks_bootstrap.c2s_layer0_double_region import DoubleHoist


def build_region(ctx, root):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import compile_stage1
    ty = '!fhe.ct<ctx=@ctx0, keyset=@ks0, level=3, ncomp=2, scale=1.099511627776e12:f64>'

    @fhe_func(logN=ctx.N.bit_length()-1, input_types={'x': ty}, input_bounds={'x': 1.})
    def graph(x):
        return fhe.bootstrap(x, real_projection=True, target_level=21)

    return compile_stage1(graph, root, context=ctx, allow_research=True, region_candidates=[DoubleHoist()])


def region_ports(a):
    from hefra.mlir import ir
    from hefra.stage1._native_artifact import _port
    with a.module.context, ir.Location.unknown():
        assert a.module.operation.verify()
        main, fn = a.module.body.operations
        definition, = a.manifest['regions']['definitions']
        assert definition['region_id'] == 'c2s.l0' and definition['definition_id'] == fn.attributes['sym_name'].value
        assert sum(v.operation.name == 'func.call' for v in main.regions[0].blocks[0].operations) == 1
        *body, _ = [v.operation for v in fn.regions[0].blocks[0].operations]
        src, dst = (_port(v.type, a.context) for v in (body[0].operands[0], body[-1].result))
        return src, dst, Counter(op.name.removeprefix('rns.') for op in body)


def compile_d(a, bundle, **options):
    from hefra.stage2 import compile_stage2
    dump = bundle.parent/'ir'
    start = perf_counter()
    compile_stage2(a.root, bundle, allow_research=True, c2s0_only=True, ir_dump_dir=dump, **options)
    elapsed = perf_counter()-start
    flow = (dump/'logical.flow.mlir').read_text()
    expected = dict(ct_pack=1, ct_unpack=1, embed_p=2, mod_up=16, mod_down=5, ntt=18, intt=6,
                    key_switch_inner=10, pt_unpack=32, rescale_last=0, rescale_basis=0)
    counts = {op: flow.count('rns.'+op+' ') for op in expected}
    assert counts == expected, counts
    return counts, elapsed


def invoke_cpu(path, cipher, fmt, *, mounts=None, store=None, limbs=43):
    from hefra.stage2 import run_cpu_bundle
    result, _, stats = run_cpu_bundle(path, cipher, bundle_sha256=sha256(path.read_bytes()).digest(),
                                      residue_format=fmt, allowlist=CPU_BUILTINS, mounts=mounts,
                                      param_store_dir=store, output_words=None if limbs == 43 else len(cipher)//43*limbs,
                                      allow_research=True)
    assert stats.invocations_completed == 1 and stats.live_allocations == stats.validation_bytes_read == 0
    return array(cipher.typecode, result), stats.invocation_wall_ns/1e6


def cpu_d(work, cache, a, fmt, x, ideal, tail=None):
    from hefra.stage1 import scale_bits, scale_from_bits
    work.mkdir(parents=True)
    ctx, m = a.context, a.manifest
    src, dst, ops = region_ports(a)
    assert tuple(src['basis']) == tuple(dst['basis']) == wide.Q43
    assert m['numerical_status'] == m['conditional_status'] == 'Unknown'
    store, bundle = work/'params', work/'model.hefra'
    width = array(wide.WORDS[fmt]).itemsize
    with closing(CkksClient(ctx, fmt, seed=wide.SEED)) as client:
        cipher = client.encrypt(x, src['basis'], scale_from_bits(src['scale_bits']), nonce=wide.NONCE)

        def provision(request):
            nonlocal ids, mounts, provision_s
            start = perf_counter()
            ids, mounts = client.provision_evks(request['evks'], cache/'evk', workers=1)
            provision_s = perf_counter()-start
            assert len(request['evks']) == len(ids) == 10
            return ids

        ids, mounts, provision_s = {}, {}, 0.
        counts, elapsed = compile_d(a, bundle, backend='cpu', residue_format=fmt, param_store_dir=store,
                                    evk_content_ids=provision)
        y, call_ms = invoke_cpu(bundle, cipher, fmt, mounts=mounts, store=store)
        error = abs(ideal-client.decrypt(y, dst['basis'], scale_from_bits(dst['scale_bits'])))
        assert error.shape == (ctx.N//2,) and error.max() < base.TOLERANCE, error.max()
        z, extra = None, {}
        if tail:
            path, port, out = tail
            assert port == dst and tuple(out['basis']) == wide.Q43[:-1] and out['scale_bits'] == scale_bits(2.**67)
            z, _ = invoke_cpu(path, y, fmt, limbs=42)
            after = abs(ideal-client.decrypt(z, out['basis'], scale_from_bits(out['scale_bits'])))
            assert after.max() < base.TOLERANCE
            extra = dict(tail_sha256=sha256(z).hexdigest(), tail_scale_bits=out['scale_bits'],
                         tail_max_abs_error=float(after.max()))
    files = {name: Path(mounts['evk', key]) for name, key in ids.items()}
    pt = [p for p in json.loads((store/'manifest.json').read_bytes())['parameters'] if p['scope'] == 'pt']
    assert len(pt) == 32
    scale = m['regions']['definitions'][0]['plaintexts']['scale_bits']
    for i, p in enumerate(pt):
        assert p['descriptor']['scale_bits'] == scale and p['descriptor']['ordered_prime_ids'] == list(range(54))
        files[i] = store/'pt'/(p['key']+'.bin')
    evk_bytes = sum(Path(p).stat().st_size for p in mounts.values())
    pt_bytes = sum(p['byte_length'] for p in pt)
    assert (evk_bytes, pt_bytes) == (10*2*4*54*ctx.N*width, 32*54*ctx.N*width)
    row = dict(case='D', N=ctx.N, context_id=ctx.context_id, residue_format=fmt, stage1_digest=a.root_digest,
               numerical_status=m['numerical_status'], conditional_status=m['conditional_status'],
               input_limbs=[43], output_limbs=[43], input_scale_bits=src['scale_bits'], pt_scale_bits=scale,
               output_scale_bits=dst['scale_bits'], evk_bytes=evk_bytes, pt_bytes=pt_bytes, keys=10, switches=10,
               stage1_ops=ops, flow_ops=counts, provision_s=provision_s, cpu_compile_s=elapsed-provision_s,
               cpu_call_ms=call_ms, input_sha256=sha256(cipher).hexdigest(), cpu_sha256=sha256(y).hexdigest(),
               max_abs_error=float(error.max()), rms=float(np.sqrt(np.mean(error**2))), **extra)
    print(json.dumps(row, allow_nan=False), flush=True)
    return base.Fixture(row, cipher, y, z, ids, mounts, files)


def export_d(root, work, cache, target, a, f):
    name = 'D_'+target.stem
    folder = work/name
    folder.mkdir()
    bundle, store = folder/'model.hefra', folder/'params'
    counts, elapsed = compile_d(a, bundle, backend='cuda', hw_query=target, residue_format=base.U32,
                                evk_content_ids=f.ids, param_store_dir=store, cache_dir=cache/'cubins',
                                async_queues=True, parameter_residency='resident', parameter_budget_bytes=base.BUDGET)
    assert counts == f.row['flow_ops']
    plan = q34_trace._resident_plan(bundle, 43)
    launches = Counter(s.op for s in plan.sites.values())
    assert launches['mod_up'] == 16 and launches['mod_down'] == 5 and launches['garner'] == 21
    assert launches['embed_p'] == 2 and launches['key_switch_inner'] == 40 and launches['automorphism_ntt'] == 20
    assert launches['ntt_rows'] == launches['ntt_cols'] == 18 and launches['intt_rows'] == launches['intt_cols'] == 6
    assert not any(k.startswith('rescale') for k in launches)
    # Track physical digit definitions through reuse of the same arena bytes.
    live, uses = {}, Counter()
    for i, s in plan.sites.items():
        if s.op == 'embed_p':
            assert s.gy == 54 and s.constants == (11,) and [p[2] for p in s.ports] == [q*base.N*4 for q in (43, 54)]
        if s.op == 'key_switch_inner':
            uses[live[s.ports[0]]] += 1
        for r, off, size in s.ports[-(2 if s.op in ('ct_unpack', 'key_switch_inner') else 1):]:
            live = {k: v for k, v in live.items() if k[0] != r or off+size <= k[1] or k[1]+k[2] <= off}
        if s.op == 'ntt_rows' and s.gy == 54:
            live[s.ports[-1]] = i
    assert Counter(uses.values()) == {7: 4, 1: 12}
    wire = publish_wire(root, bundle, store, f.mounts, base.U32, case_dir=root/name)
    for label, data in [('input', f.x), ('cpu', f.y)]:
        (root/name/(label+'.bin')).write_bytes(data)
    return dict(wire, **f.row, name=name, suite='c2s_layer0', target=target.stem, cuda_compile_s=elapsed,
                hds_launches=launches, digit_fanout=Counter(uses.values()), parameter_residency='resident',
                placement=dict(parameter_residency='resident', parameter_budget_bytes=base.BUDGET))


def main():
    from hefra.stage1 import verify_rns_artifact
    from hefra.stage2 import compile_stage2_cpu
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--region-s1', type=Path, help='reuse a complete verified Q43 DoubleHoist handoff')
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--export-dir', type=Path)
    parser.add_argument('--targets', type=Path, nargs='+', default=[])
    parser.add_argument('--report-json', type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or bool(args.export_dir) != bool(args.targets) or len({t.stem for t in args.targets}) != len(args.targets):
        parser.error('enable assertions and supply --export-dir together with unique --targets')
    root = empty_export_dir(args.export_dir) if args.export_dir else None
    ctx = wide.context('q43p11')
    x = q34.samples(wide.SLOT_SEED)
    ideal = base.reference(x)
    old = json.loads(Path(__file__).with_name('c2s-layer0-6a-results.json').read_bytes())['host']['cpu']
    rows, exports, times = [], [], {}
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        cache = args.cache_dir.resolve() if args.cache_dir else work/'cache'
        if root and cache.is_relative_to(root):
            parser.error('keep cache outside export')
        tail = base.artifact(work/'tail.s1', ctx, 'tail')
        assert base._counts(tail.module)['rescale_last'] == 2
        io = tail.manifest['interface']
        tails = {fmt: (compile_stage2_cpu(tail.root, work/fmt, residue_format=fmt, allow_research=True),
                       io['inputs'][0], io['outputs'][0]) for fmt in wide.WORDS}
        previous = {}
        for case in 'ACD':
            with TemporaryDirectory(dir=work) as folder:
                path = Path(folder)
                start = perf_counter()
                if case == 'D':
                    a = (verify_rns_artifact(args.region_s1, allow_research=True) if args.region_s1 else
                         build_region(ctx, path/'D.s1'))
                    assert a.context.context_id == ctx.context_id
                    times['D_reopen' if args.region_s1 else 'D'] = perf_counter()-start
                    pair = [cpu_d(path/fmt, cache, a, fmt, x, ideal, tails[fmt]) for fmt in wide.WORDS]
                else:
                    a = base.artifact(path/(case+'.s1'), ctx, 'chain' if case == 'A' else 'direct')
                    times[case] = perf_counter()-start
                    pair = [base._cpu(path/fmt, cache, case, a, fmt, x, tails[fmt], ideal) for fmt in wide.WORDS]
                left, right = pair
                for field in ('x', 'y', 'rescaled'):
                    assert array('Q', getattr(left, field)) == getattr(right, field)
                assert left.files.keys() == right.files.keys()
                for k, p in left.files.items():
                    wide._check_files(p, right.files[k])
                for k in ('input_scale_bits', 'pt_scale_bits', 'output_scale_bits', 'tail_scale_bits',
                          'max_abs_error', 'rms', 'tail_max_abs_error'):
                    assert left.row[k] == right.row[k] and (not k.endswith('_bits') or left.row[k] == old[0][k])
                for f in pair:
                    ref = next(r for r in old if r['case'] == (case if case != 'D' else 'C') and
                               r['residue_format'] == f.row['residue_format'])
                    assert f.row['input_sha256'] == ref['input_sha256']
                    if case != 'D':
                        assert all(f.row[k] == ref[k] for k in ('cpu_sha256', 'tail_sha256'))
                    rows.append(f.row)
                q_hashes = [sha256(left.files[i].read_bytes()[:43*base.N*4]).hexdigest() for i in range(32)]
                if case == 'A':
                    original = q_hashes
                else:
                    assert original == q_hashes and previous.items() <= left.ids.items()
                previous = left.ids
                for target in args.targets:
                    export = export_d if case == 'D' else base._export
                    exports.append(export(root, path, cache, target, a, left))
                del pair, left, right, f, a
    if root:
        finish_pack(root, dict(version=1, cases=exports))
        for name in ('placement.py', 'verify_c2s_layer0_double.py'):
            shutil.copyfile(Path(__file__).with_name(name), root/name)
    gpu = [{k: e[k] for k in ('name', 'bundle_sha256', 'target_sm', 'cuda_compile_s', 'hds_launches',
                               'digit_fanout', 'root_bytes')} for e in exports]
    args.report_json.write_text(json.dumps(dict(stage1_s=times, cpu=rows, cuda=gpu), indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
