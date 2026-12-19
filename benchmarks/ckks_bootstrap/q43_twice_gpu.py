"""Step 6g: compile q43_twice u32 on the large host; export both SMs with three Goldens."""
import argparse
from array import array
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from benchmarks._ckks_client import CkksClient
from benchmarks._single_track_driver import CPU_BUILTINS, finish_pack, publish_wire
from . import q34, q43_twice
from .q43_6f2 import PLACEMENT, TARGETS
from .q43_6f2_verify import N


FMT = 'canonical_u32_le'


def audit(a):
    m = a.manifest
    defs = m.get('regions', {}).get('definitions', [])
    names = [d['definition_id'] for d in defs]
    assert not defs or ([d['region_id'] for d in defs] == ['c2s.l0', 'c2s.l1', 'c2s.l2'] and len(set(names)) == 3)
    plans = m['bootstrap']['plans']
    for p in plans:
        assert p.get('region_calls', []) == [dict(site_scope=p['site_id'], region_id=d['region_id'],
                                                  definition_id=d['definition_id']) for d in defs]
    with a.module.context:
        main, *bodies = a.module.body.operations
        ops = [v.operation for v in main.regions[0].blocks[0].operations]
        calls = [op.attributes['callee'].value for op in ops if op.name == 'func.call']
        assert calls == names*2 and not any(op.name == 'rns.embed_p' for op in ops)
        main_ks = sum(op.name == 'rns.key_switch_inner' for op in ops)
        layers = []
        for i, (fn, name) in enumerate(zip(bodies, names, strict=True)):
            assert fn.attributes['sym_visibility'].value == 'private' and fn.attributes['sym_name'].value == name
            c = Counter(v.operation.name for v in fn.regions[0].blocks[0].operations)
            assert c['rns.embed_p'] == 2 and not c['func.call']
            assert c['rns.pt_ref'] == (32, 63, 63)[i] and c['rns.key_switch_inner'] == (10, 14, 14)[i]
            layers.append(c)
    qp = [e for e in m['pt_blobs'] if len(e['port']['basis']) > 43]
    assert len(qp) == len({e['sha256'] for e in qp}) == (158 if defs else 0)
    static = sum(c['rns.key_switch_inner'] for c in layers)
    assert main_ks+static == len(m['evks']) == len(m['keyswitch']['sites']) and main_ks+2*static == 204
    return dict(stage1_digest=a.root_digest, numerical_status=m['numerical_status'], definitions=names, calls=calls,
                input_scale_bits=[p['input_scale_bits'] for p in plans], layer_ops=layers, qp_pt=len(qp),
                pt_refs=len(m['pt_blobs']), static_region_ks=static, dynamic_region_ks=2*static, main_ks=main_ks)


def compile_case(work, case, workers):
    from hefra._build.build import build_native
    build_native(extensions='benchmarks/ckks_bootstrap')
    from hefra.hw import NativeHwQuery
    from hefra.stage1 import scale_from_bits
    from hefra.stage2 import compile_stage2_cpu, compile_stage2_cuda, run_cpu_bundle
    dest = work/'pack'
    dest.mkdir(parents=True)
    t = perf_counter()
    a = q43_twice.compile_graph(work, d3=case == 'D3')
    report = dict(case=case, stage1_reload_s=perf_counter()-t, **audit(a))
    print(report, flush=True)
    m = a.manifest
    src, = m['interface']['inputs']
    ports = m['interface']['outputs']
    limbs = [len(p['basis']) for p in ports]
    values = q34.samples(41, 'real')
    device = ['cpu', 'cpu', ['llvm-cpu'], 0, 'unprofiled', [32 << 30, 1, 1, None]]
    hw = NativeHwQuery(json.dumps([1, [device], [], [], [], [], []]))
    with closing(CkksClient(a.context, FMT, seed=17)) as client:
        t = perf_counter()
        ids, mounts = client.provision_evks(m['evks'], work/'evk', workers=workers)
        assert len(ids) == (42 if case == 'D3' else 12)
        report.update(keys=len(ids), provision_s=perf_counter()-t)
        x = client.encrypt(values, src['basis'], q34.SCALE, nonce=43)
        (dest/'input.bin').write_bytes(x)
        store = work/'cpu-params'
        t = perf_counter()
        bundle = compile_stage2_cpu(a.root, work/'cpu.hefra', hw_query=hw, residue_format=FMT, evk_content_ids=ids,
                                    param_store_dir=store, allow_research=True)
        digest = sha256(bundle.read_bytes()).digest()
        report.update(cpu_compile_s=perf_counter()-t, cpu_bundle_sha256=digest.hex())
        outputs, _, stats = run_cpu_bundle(bundle, x, bundle_sha256=digest, residue_format=FMT, mounts=mounts,
                                            allowlist=CPU_BUILTINS, param_store_dir=store, allow_research=True,
                                            output_words=[2*N*q for q in limbs])
        clean = {k: getattr(stats, k) for k in ('live_allocations', 'current_vram_bytes', 'validation_bytes_read', 'quarantined')}
        assert stats.invocations_completed == 1 and not any(clean.values())
        errors = []
        for i, (port, y, ref) in enumerate(zip(ports, outputs, (values, .5*values, .5*values), strict=True)):
            words = array('I', y)
            actual = np.asarray(client.decrypt(words, port['basis'], scale_from_bits(port['scale_bits'])))
            err = float(np.max(abs(actual-ref)))
            assert err < 1.e-3 and len(words) == 2*N*limbs[i]
            (dest/f'y{i}.bin').write_bytes(words)
            errors.append(dict(q=limbs[i], scale_bits=port['scale_bits'], max_complex=err,
                               max_imag=float(np.max(abs(actual.imag))), words=len(words), sha256=sha256(words).hexdigest()))
        report.update(cpu_ms=stats.invocation_wall_ns/1.e6, cpu_close=clean, outputs=errors,
                      seed=17, slot_seed=41, nonce=43, input_sha256=sha256(x).hexdigest(), residue_format=FMT)
    print(report, flush=True)
    rows = []
    for sm, target in TARGETS.items():
        t = perf_counter()
        store = work/f'params{sm}'
        bundle = compile_stage2_cuda(a.root, work/f'sm{sm}.hefra', hw_query=Path(__file__).resolve().parents[2]/'targets'/(target+'.toml'),
                                     residue_format=FMT, evk_content_ids=ids, param_store_dir=store, cache_dir=work/'cubins',
                                     async_queues=True, fuse_pointwise_nvptx=False, allow_research=True, **PLACEMENT)
        elapsed = perf_counter()-t
        wire = publish_wire(dest, bundle, store, mounts, FMT, case_dir=dest/f'sm{sm}')
        rows.append(dict(wire, suite='q43_twice', case=case, N=N, input_limbs=[6], output_limbs=limbs,
                         parameter_residency='resident', residue_format=FMT, cuda_compile_s=elapsed,
                         cpu_sha256=[e['sha256'] for e in errors], input_sha256=report['input_sha256']))
    report.update(cuda=[{k: row[k] for k in ('target_sm', 'bundle_sha256', 'cuda_compile_s')} for row in rows],
                  evk_bytes=sum(Path(path).stat().st_size for path in mounts.values()), slot_bytes=sum(rows[0]['root_bytes'][3:]))
    finish_pack(dest, dict(version=1, cases=rows))
    for name in ('verify_twice.py', 'q43_6f2_verify.py'):
        shutil.copyfile(Path(__file__).with_name(name), dest/name)
    (work/'host.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


def summary(work):
    """Bind each returned timing to its exact compiled image and all three CPU outputs."""
    cases = {}
    for case in ('A', 'D3'):
        root = work/case
        host = cases[case] = json.loads((root/'host.json').read_bytes())
        assert host['case'] == case and host['input_scale_bits'] == ['4270000000000000', '426fffffffffffff']
        assert [r['q'] for r in host['outputs']] == [24, 6, 24] and not any(host['cpu_close'].values())
        assert all(0 <= r['max_imag'] <= r['max_complex'] < 1.e-3 for r in host['outputs'])
        host['gpu'] = []
        for sm in TARGETS:
            result = json.loads((root/f'{sm}.json').read_bytes())
            row, = [r for r in host['cuda'] if r['target_sm'] == sm]
            assert result['sm'] == sm and result['case'] == case and result['bundle_sha256'] == row['bundle_sha256']
            assert result['input_sha256'] == host['input_sha256']
            assert result['output_sha256'] == [r['sha256'] for r in host['outputs']]
            assert result['matched_words_per_invoke'] == sum(r['words'] for r in host['outputs']) == 108*N
            stats = result['stats']
            assert len(stats['steady_samples_ms']) == len(stats['steady_end_to_end_samples_ms']) == stats['invocations_completed']-1
            assert stats['initialization_parameter_bytes'] == host['slot_bytes']
            assert not any(stats[k] for k in ('live_allocations', 'current_vram_bytes', 'validation_bytes_read',
                                              'quarantined', 'steady_parameter_bytes'))
            host['gpu'].append(result)
    assert cases['A']['input_sha256'] == cases['D3']['input_sha256']
    return cases


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('case', choices=('A', 'D3', 'summary'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not __debug__ or args.workers < 1:
        parser.error('enable assertions and use a positive worker count')
    if args.case == 'summary':
        print(json.dumps(summary(args.work), indent=2, allow_nan=False))
    else:
        compile_case(args.work.resolve()/args.case, args.case, args.workers)
