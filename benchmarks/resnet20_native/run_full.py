"""Offline B4.7.3 compiler, u32 CPU Golden and client-side verification.

Run as `python -m benchmarks.resnet20_native.run_full`. Each step runs in a
fresh process so the MLIR/parameter working set of the previous step dies.
"""
import argparse
from array import array
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import shutil
import struct
from time import perf_counter

import numpy as np

from benchmarks._ckks_client import CkksClient
from benchmarks._single_track_driver import CPU_BUILTINS, finish_pack, publish_wire
from . import full, scale_plan as p, segments, simulate as sim

FMT = 'canonical_u32_le'
TARGET = {80: '1x_a800_pcie', 70: '1x_v100_pcie'}


def save(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')


def load(path):
    return json.loads(path.read_bytes())


def vm_report(bundle):
    """Decode both function headers and count real VM instructions, including RELEASE."""
    from hefra.stage2 import inspect_bundle
    inspection = inspect_bundle(bundle)
    plan, = inspection['plans'].values()
    meta = plan['metadata']
    p.check(meta['numerical_status'] == 'Unknown' and not meta.get('host_imports'), 'native HVM1')
    data = bundle.read_bytes()
    sections = {s['kind']: data[s['offset']:s['offset']+s['length']] for s in inspection['toc']}
    code, him = sections['VM_CODE'], sections['IMPORTS']
    p.check(code[:4] == b'HVM1' and him[:4] == b'HIM1', 'bundle ABI')
    pos, imports = 5, []
    for _ in range(him[4]):
        length = him[pos]
        name = him[pos+1:pos+1+length].decode('ascii')
        pos += length+1
        ni, nr, oi, ore = him[pos:pos+4]
        imports.append((name, ni+nr+oi+ore))
        pos += 4+nr+ore
        for _ in range(nr+ore):
            pos += 2+8*him[pos+1]
    p.check(pos == len(him), 'HIM1 trailing data')
    pos, functions = 8+code[7], []
    for _ in range(code[4]):
        public, ints, refs, _, nr, oi, ore = code[pos:pos+7]
        pos += 7+nr+ore+refs
        size, = struct.unpack_from('<I', code, pos)
        pos += 4
        functions.append(dict(export=bool(public), i64_registers=ints, ref_registers=refs, size=size, results=oi+ore))
    for fn in functions:
        end, calls, count = pos+fn['size'], Counter(), 0
        while pos < end:
            op = code[pos]
            count += 1
            if op == 15:
                name, arity = imports[code[pos+1]]
                calls[name] += 1
                pos += 2+arity
            elif op in (1, 9):
                pos += 10 if op == 1 else 2
            else:
                p.check(op == 16, 'unsupported VM opcode')
                pos += 1+fn['results']
                break
        p.check(pos == end and op == 16, 'HVM1 terminator')
        fn.update(instructions=count, calls=dict(calls))
    p.check(pos == len(code) and sum(f['export'] for f in functions) == 1, 'HVM1 export')
    resources, params = meta['resources'], plan['param_index']['entries']
    slots = list(map(int, resources.get('slot_bytes', [e['slot_bytes'] for e in params])))
    result = dict(bundle_sha256=sha256(data).hexdigest(), bundle_bytes=len(data), functions=functions,
                  instructions=sum(f['instructions'] for f in functions), vm_bytes=len(code),
                  parameter_count=len(params), parameter_index_bytes=len(sections['PARAM_INDEX']),
                  slots=len(slots), slot_bytes=sum(slots), arena_bytes=int(resources['arena_bytes']),
                  workspace_bytes=int(resources['workspace_bytes']), persistent_bytes=int(resources.get('persistent_bytes', 0)),
                  evk_bytes=sum(int(e['byte_length']) for e in params if e['scope'] == 'evk'),
                  pt_bytes=sum(int(e['byte_length']) for e in params if e['scope'] != 'evk'))
    result.update({k: v for k, v in plan.items() if k.startswith('dispatch_')})
    return result


def metrics(decoded, poly, relu):
    z = np.asarray(decoded)
    p.check(z.shape == (p.SLOTS,) and np.isfinite(z).all(), 'invalid decoded result')
    logits = z[:10]
    err = sim.norm(logits-poly)
    tail = sim.norm(z[10:])
    p.check(err < 1.e-3 and tail < 1.e-3, f'logits or tail mismatch: max_complex={err}, tail={tail}')
    return dict(max_complex=err, max_imag=sim.norm(logits.imag), max_real=sim.norm(logits.real-poly),
                max_complex_relu=sim.norm(logits-relu), tail=tail,
                top1_actual_poly_relu=[int(np.argmax(v.real)) for v in (logits, poly, relu)],
                logits_real=logits.real.tolist(), logits_imag=logits.imag.tolist(),
                poly=poly.tolist(), relu=relu.tolist())


def prepare(work, root, seed, samples, workers):
    from hefra.stage1 import verify_rns_artifact
    a = verify_rns_artifact(work/'model.s1', allow_research=True)
    p.check(a.root_digest == load(work/'stage1.json')['stage1_sha256'], 'unexpected artifact')
    with closing(CkksClient(a.context, FMT, seed=seed)) as client:
        start = perf_counter()
        ids, mounts = client.provision_evks(a.manifest['evks'], root/'evk', workers=workers)
        elapsed = perf_counter()-start
        vectors = []
        for i in range(samples):
            x, _, _, rec = full.fixture(i)
            start = perf_counter()
            cipher = client.encrypt(x, p.Q[:25], p.D, nonce=43+i)
            encrypt_s = perf_counter()-start
            (root/f'x{i}.bin').write_bytes(cipher)
            vectors.append(dict(**rec, nonce=43+i, input_sha256=sha256(cipher).hexdigest(), encrypt_s=encrypt_s))
    return dict(seed=seed, stage1_sha256=a.root_digest, provision_s=elapsed, keys=len(ids),
                evk_bytes=sum(Path(path).stat().st_size for path in mounts.values()), ids=ids, samples=vectors)


def cpu(work, root, info, mounts):
    from hefra.hw import NativeHwQuery
    from hefra.stage2 import compile_stage2_cpu
    device = ['cpu', 'cpu', ['llvm-cpu'], 0, 'unprofiled', [24 << 30, 1, 1, None]]
    hw = NativeHwQuery(json.dumps([1, [device], [], [], [], [], []]))
    store = root/'cpu-params'
    start = perf_counter()
    bundle = compile_stage2_cpu(work/'model.s1', root/'cpu.hefra', hw_query=hw, residue_format=FMT,
                                evk_content_ids=info['ids'], param_store_dir=store, allow_research=True, encode_route='raw')
    elapsed = perf_counter()-start
    report = dict(compile_s=elapsed, **vm_report(bundle))
    save(root/'cpu-plan.json', report)
    print('CPU compiled', report, flush=True)
    return cpu_golden(root, info, mounts)


def cpu_golden(root, info, mounts):
    """Run an already compiled plan (also usable after raising the host's FD limit)."""
    from hefra.stage2 import run_cpu_bundle
    bundle, store = root/'cpu.hefra', root/'cpu-params'
    report = load(root/'cpu-plan.json')
    x = array('I', (root/'x0.bin').read_bytes())
    p.check(sha256(x).hexdigest() == info['samples'][0]['input_sha256'], 'input digest')
    start = perf_counter()
    out, _, stats = run_cpu_bundle(bundle, x, bundle_sha256=bytes.fromhex(report['bundle_sha256']), residue_format=FMT,
                                   mounts=mounts, allowlist=CPU_BUILTINS, param_store_dir=store, allow_research=True,
                                   output_words=4*p.N)
    wall = perf_counter()-start
    p.check(stats.invocations_completed == 1 and stats.live_allocations == stats.current_vram_bytes ==
            stats.validation_bytes_read == stats.quarantined == 0, 'CPU Session')
    y = array('I', out)
    (root/'y0.bin').write_bytes(y)
    report.update(cpu_sha256=sha256(y).hexdigest(), input_words=len(x), output_words=len(y),
                  wall_s=wall, invocation_ms=stats.invocation_wall_ns/1.e6,
                  stats={k: getattr(stats, k) for k in ('invocations_completed', 'live_allocations', 'current_vram_bytes',
                        'validation_bytes_read', 'quarantined', 'reserved_vram_bytes', 'file_bytes_read')})
    with closing(CkksClient(segments.context(), FMT, seed=info['seed'])) as client:
        report.update(metrics(client.decrypt(y, p.Q[:2], p.D), *full.fixture(0)[1:3]))
    return report


def cuda(work, root, info, sm, budget, *, plan_only=False, stage1_sha256=None, cache_dir=None):
    from hefra.stage2 import compile_stage2_cuda
    target = Path(__file__).resolve().parents[2]/'targets'/(TARGET[sm]+'.toml')
    store = root/'cuda-params'
    start = perf_counter()
    # The two single-rank targets have identical parameter layouts. Use
    # planning-only publication on the second; publish_wire rechecks every
    # extent, content hash and descriptor against its actual HFR0 image.
    publish = not plan_only and not (store/'manifest.json').is_file()
    options = dict(residue_format=FMT, async_queues=True, pack_slabs=True, parameter_residency='resident',
                   parameter_budget_bytes=budget, allow_research=True, encode_route='coeff')
    bundle = compile_stage2_cuda(work/'model.s1', root/f'sm{sm}.hefra', hw_query=target,
                                 evk_content_ids=info['ids'], param_store_dir=store if publish else None,
                                 expected_stage1_sha256=stage1_sha256, cache_dir=cache_dir, **options)
    elapsed = perf_counter()-start
    report = dict(compile_s=elapsed, target=TARGET[sm], budget_bytes=budget, published=publish,
                  options=options, **vm_report(bundle))
    print('CUDA compiled', report, flush=True)
    return report


def export(root, info, mounts, dest, targets, *, compiled=None):
    # In-place mode is useful when the EVK and PT stores reside on
    # different filesystems. Include only the files listed in deploy.txt.
    if dest != root:
        dest.mkdir(parents=True, exist_ok=False)
    rows = []
    for sm in targets:
        bundle, store, plan = (compiled[sm] if compiled is not None else
                               (root/f'sm{sm}.hefra', root/'cuda-params', load(root/f'sm{sm}.json')))
        row = publish_wire(dest, bundle, store, mounts, FMT, case_dir=dest/f'sm{sm}')
        p.check(row['bundle_sha256'] == plan['bundle_sha256'], 'wrong CUDA plan')
        row.update(suite='b473', case='resnet20', N=p.N, residue_format=FMT, input_limbs=[25], output_limbs=[2],
                   parameter_residency='resident', pt_bytes=plan['pt_bytes'], evk_bytes=plan['evk_bytes'],
                   samples=[{k: x[k] for k in ('nonce', 'input_sha256')} for x in info['samples']])
        if physical := plan.get('cuda_plan'):
            p.check(row['ranks'] == len(physical['launches_per_rank']) and
                    row['transport'] == {None: 0, 'host_staged': 1, 'p2p': 2}[physical['transport']],
                    'CUDA deployment differs from scheduled ranks or transport')
            row.update(async_queues=physical['async_queues'], parameter_residency=physical['parameter_residency'],
                       planned_loads=[sum(physical[k]) for k in ('initialization_parameter_bytes', 'steady_parameter_bytes')])
        rows.append(row)
    files = {'manifest.json', 'verify_gpu.py', 'test_m2_multigpu_golden.py'}
    for i in range(len(info['samples'])):
        name = f'x{i}.bin'
        if dest != root:
            (dest/name).hardlink_to(root/name)
        files.add(name)
    for row in rows:
        files.update((row['bundle'], row['catalog']))
        files.update(rel for rel, _, _ in row['mounts'])
    finish_pack(dest, dict(version=1, cases=rows))
    shutil.copyfile(Path(__file__).with_name('verify_gpu.py'), dest/'verify_gpu.py')
    (dest/'deploy.txt').write_text('\n'.join(sorted(files))+'\n')


def check_gpu(root, info, result, *, plan=None, check_cpu=True):
    data = load(result/'gpu.json')
    if plan is None:
        plan = load(root/f"sm{data['sm']}.json")
    p.check(data['bundle_sha256'] == plan['bundle_sha256'], 'unexpected CUDA image')
    with closing(CkksClient(segments.context(), FMT, seed=info['seed'])) as client:
        for i, (session, sample) in enumerate(zip(data['sessions'], info['samples'], strict=True)):
            y = array('I', (result/f'out{i}.bin').read_bytes())
            p.check(len(y) == 4*p.N and sha256(y).hexdigest() == session['output_sha256'] and
                    sample['input_sha256'] == session['input_sha256'], 'ciphertext identity')
            if check_cpu and i == 0 and (root/'cpu.json').exists():
                golden = (root/'y0.bin').read_bytes()
                p.check(sha256(golden).hexdigest() == load(root/'cpu.json')['cpu_sha256'] and
                        len(golden) == len(y)*4, 'invalid CPU Golden')
                if y.tobytes() != golden:
                    first = next(j for j, (a, b) in enumerate(zip(y, array('I', golden))) if a != b)
                    raise ValueError(f'GPU vs CPU u32 mismatch at word {first}')
                session['cpu_matched_words'] = len(y)
            start = perf_counter()
            decoded = client.decrypt(y, p.Q[:2], p.D)
            session['decrypt_s'] = perf_counter()-start
            session.update(metrics(decoded, *full.fixture(sample['image_seed'])[1:3]))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('stage1', 'audit', 'prepare', 'cpu', 'cuda', 'export', 'check'))
    parser.add_argument('work', type=Path)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--samples', type=int, default=3)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--sm', type=int, choices=TARGET)
    parser.add_argument('--d3', action='store_true', help='stage1 only: use all three C2S Double Hoist regions')
    parser.add_argument('--parameter-budget-bytes', type=int, help='defaults to 12 GiB (A) or 16 GiB (D3)')
    parser.add_argument('--plan-only', action='store_true', help='another SM publishes identical slabs for this seed')
    parser.add_argument('--stage1-sha256', help='cuda: pin an approved model.s1 root, verify payloads and skip retracing')
    parser.add_argument('--cache-dir', type=Path, help='cuda: trusted coeff/CUBIN cache (default: XDG CUBIN only)')
    parser.add_argument('--pack', type=Path)
    parser.add_argument('--result', type=Path)
    args = parser.parse_args()
    if not __debug__ or args.samples < 1:
        parser.error('enable assertions and use at least one sample')
    if args.step != 'cuda' and (args.stage1_sha256 is not None or args.cache_dir is not None):
        parser.error('--stage1-sha256 and --cache-dir require cuda')
    if args.d3 and args.step != 'stage1':
        parser.error('--d3 is frozen at stage1; later steps read the artifact')
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    root = work/f'seed{args.seed}'
    from hefra._build.build import build_native
    build_native(extensions='benchmarks/resnet20_native')
    if args.step == 'stage1':
        _, report = full.compile_graph(work/'model.s1', d3=args.d3)
        save(work/'stage1.json', report)
    elif args.step == 'audit':
        from hefra.stage1 import verify_rns_artifact
        a = verify_rns_artifact(work/'model.s1', allow_research=True)
        p.check(a.root_digest == load(work/'stage1.json')['stage1_sha256'], 'unexpected artifact')
        save(work/'audit.json', full.audit(a))
    elif args.step == 'prepare':
        root.mkdir(exist_ok=True)
        save(root/'prepare.json', prepare(work, root, args.seed, args.samples, args.workers))
    else:
        info = load(root/'prepare.json')
        p.check(info['seed'] == args.seed and info['stage1_sha256'] == load(work/'stage1.json')['stage1_sha256'], 'identity')
        mounts = {('evk', h): root/'evk'/(h+'.bin') for h in info['ids'].values()}
        if args.step == 'cpu':
            save(root/'cpu.json', cpu(work, root, info, mounts))
        elif args.step == 'cuda':
            if not args.sm:
                parser.error('cuda needs --sm')
            budget = args.parameter_budget_bytes
            if budget is None:
                budget = (16 if load(work/'stage1.json').get('c2s') == 'D3' else 12) << 30
            save(root/f'sm{args.sm}.json', cuda(work, root, info, args.sm, budget, plan_only=args.plan_only,
                                               stage1_sha256=args.stage1_sha256, cache_dir=args.cache_dir))
        elif args.step == 'export':
            if not args.pack:
                parser.error('export needs --pack')
            export(root, info, mounts, args.pack.resolve(), [args.sm] if args.sm else TARGET)
        else:
            if not args.result:
                parser.error('check needs --result')
            save(args.result/'checked.json', check_gpu(root, info, args.result))


if __name__ == '__main__':
    main()
