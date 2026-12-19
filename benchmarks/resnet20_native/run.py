"""Compile one B4.7.2 segment, run both CPU widths and export u32 single-GPU bundles."""
import argparse
from array import array
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import tempfile
from time import perf_counter

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks._ckks_client import CkksClient
from benchmarks._single_track_driver import CPU_BUILTINS, empty_export_dir, finish_pack, publish_wire
from benchmarks.resnet20_native import scale_plan as p, segments, simulate as sim

FORMATS = ('canonical_u32_le', 'canonical_u64_le')
TARGETS = ('1x_a800_pcie', '1x_v100_pcie')


def compare_files(left, right):
    """Compare every widened PT/EVK word, not just content IDs or samples."""
    p.check(left.keys() == right.keys(), 'different CPU mount sets')
    count = 0
    for key, path in left.items():
        if key[0] == 'raw':
            p.check(path.read_bytes() == right[key].read_bytes(), 'different inline bytes')
            continue
        with path.open('rb') as a, right[key].open('rb') as b:
            while chunk := a.read(4 << 20):
                words = np.frombuffer(chunk, '<u4')
                other = np.frombuffer(b.read(2*len(chunk)), '<u8')
                p.check(np.array_equal(words, other), 'CPU parameter residues differ')
                count += words.size
            p.check(not b.read(1), 'trailing parameter bytes')
    return count


def execute(a, work, case, fmt, seed):
    from hefra.hw import NativeHwQuery
    from hefra.stage1 import scale_from_bits
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    work.mkdir()
    src, = a.manifest['interface']['inputs']
    dst, = a.manifest['interface']['outputs']
    store = work/'params'
    # CPU exercises the runtime's certified raw encoder; CUDA uses the offline
    # i64 encoder and regenerates RNS PT from compact coefficient slabs.
    cpu = ['cpu', 'cpu', ['llvm-cpu'], 0, 'unprofiled', [14 << 30, 1, 1, None]]
    hw = NativeHwQuery(json.dumps([1, [cpu], [], [], [], [], []]))
    samples, vectors = [], []
    with closing(CkksClient(a.context, fmt, seed=seed)) as client:
        start = perf_counter()
        ids, mounts = client.provision_evks(a.manifest['evks'], work/'evk', workers=1)
        provision = perf_counter()-start
        start = perf_counter()
        bundle = compile_stage2_cpu(a.root, work/'cpu.hefra', residue_format=fmt, evk_content_ids=ids,
                                    hw_query=hw, param_store_dir=store, allow_research=True, encode_route='raw')
        compile_s = perf_counter()-start
        digest = sha256(bundle.read_bytes()).digest()
        print(case, fmt, 'CPU compiled', compile_s, flush=True)
        for boundary in ([False, True] if case == 'block' else [False]):
            plain, ref, entries = segments.fixture(case, boundary=boundary)
            nonce = 44 if boundary else 43
            x = client.encrypt(plain, src['basis'], scale_from_bits(src['scale_bits']), nonce=nonce)
            # The single-return ABI needs a shape template only if the
            # output size differs. Q8 -> Q8 has just the ciphertext argument.
            count = 2*p.N*len(dst['basis'])
            start = perf_counter()
            words, _, stats = run_cpu_bundle(bundle, x, bundle_sha256=digest, residue_format=fmt, mounts=mounts,
                                            allowlist=CPU_BUILTINS, param_store_dir=store, allow_research=True,
                                            output_words=None if count == len(x) else count)
            wall_s = perf_counter()-start
            p.check(stats.invocations_completed == 1 and stats.live_allocations == stats.current_vram_bytes ==
                    stats.validation_bytes_read == 0, 'CPU session')
            y = array(x.typecode, words)
            decoded = np.asarray(client.decrypt(y, dst['basis'], scale_from_bits(dst['scale_bits'])))
            delta = decoded - np.pad(ref.ravel(), (0, p.SLOTS-ref.size))
            error = sim.norm(delta)
            p.check(error < (1.e-3 if case == 'block' else 1.e-6), f'{case} sample error: {error}')
            sample = dict(nonce=nonce, boundary=boundary, ideal_input=sim.norm(plain), ideal_entries=entries,
                          ideal_output=sim.norm(ref), active=ref.size, max_complex=error,
                          max_real=sim.norm(delta.real), max_imag=sim.norm(delta.imag), tail=sim.norm(delta[ref.size:]),
                          rms=float(np.sqrt(np.mean(abs(delta)**2))), cpu_call_ms=stats.invocation_wall_ns/1e6,
                          cpu_wall_s=wall_s, live_allocations=stats.live_allocations,
                          current_vram_bytes=stats.current_vram_bytes, input_words=len(x), output_words=len(y),
                          input_sha256=sha256(x).hexdigest(), cpu_sha256=sha256(y).hexdigest())
            samples.append(sample)
            vectors.append((x, y))
            print(case, fmt, sample, flush=True)
    files = {('evk', name): Path(mounts['evk', key]) for name, key in ids.items()}
    sizes = dict(evk=sum(f.stat().st_size for f in files.values()), raw=0, pt=0)
    for i, rec in enumerate(json.loads((store/'manifest.json').read_bytes())['parameters']):
        scope = rec['scope']
        if scope != 'evk':
            files[scope, i] = store/scope/(rec['key']+'.bin')
            sizes[scope] += rec['byte_length']
    report = dict(format=fmt, provision_s=provision, compile_s=compile_s, bundle_sha256=digest.hex(),
                  keys=len(ids), param_bytes=sizes, samples=samples)
    return report, files, vectors, ids, mounts


def export(a, case, work, root, cache, result):
    from hefra.stage2 import compile_stage2_cuda, inspect_bundle
    report, _, vectors, ids, mounts = result
    for i, (x, y) in enumerate(vectors):
        (root/f'x{i}.bin').write_bytes(x)
        (root/f'y{i}.bin').write_bytes(y)
    rows, records = [], []
    for name in TARGETS:
        target = Path(__file__).resolve().parents[2]/'targets'/(name+'.toml')
        with tempfile.TemporaryDirectory(dir=work) as d:
            store = Path(d)/'params'
            start = perf_counter()
            bundle = compile_stage2_cuda(a.root, Path(d)/'model.hefra', hw_query=target,
                                         residue_format=FORMATS[0], evk_content_ids=ids, param_store_dir=store,
                                         async_queues=True, pack_slabs=True, parameter_residency='resident',
                                         parameter_budget_bytes=8 << 30, allow_research=True,
                                         encode_route='coeff', cache_dir=cache)
            elapsed = perf_counter()-start
            plan, = inspect_bundle(bundle)['plans'].values()
            p.check(plan['vm_format'] == 'HVM1' and plan['metadata']['numerical_status'] == 'Unknown', 'CUDA plan')
            row = publish_wire(root, bundle, store, mounts, FORMATS[0], case_dir=root/name)
            pt = sum(int(e['byte_length']) for e in plan['param_index']['entries'] if e['scope'] != 'evk')
            row.update(suite='b472', case=case, N=p.N, residue_format=FORMATS[0], parameter_residency='resident',
                       input_limbs=[len(a.manifest['interface']['inputs'][0]['basis'])],
                       output_limbs=[len(a.manifest['interface']['outputs'][0]['basis'])],
                       pt_bytes=pt, evk_bytes=report['param_bytes']['evk'], samples=report['samples'])
            rows.append(row)
            records.append(dict(target=name, compile_s=elapsed, bundle_sha256=row['bundle_sha256'],
                                root_bytes=row['root_bytes'], pt_bytes=pt, evk_bytes=row['evk_bytes']))
            print(case, name, 'CUDA compiled', elapsed, 's', flush=True)
    finish_pack(root, dict(version=1, cases=rows))
    shutil.copyfile(Path(__file__).with_name('verify_gpu.py'), root/'verify_gpu.py')
    return records


def run(args, work):
    from hefra.stage1 import verify_rns_artifact
    start = perf_counter()
    if args.artifact:
        a = verify_rns_artifact(args.artifact, allow_research=True)
    else:
        a = segments.compile_graph(args.save_stage1 or work/'graph.s1', args.case)
    record = segments.audit(a, args.case)
    record.update(case=args.case, seed=args.seed, reload_only=bool(args.artifact), stage1_s=perf_counter()-start)
    record['gate1a'] = segments.gate_report(args.case, a.manifest)
    print('Stage 1', args.case, record['stage1_sha256'], record['gate1a'], flush=True)
    narrow = execute(a, work/'u32', args.case, FORMATS[0], args.seed)
    wide = execute(a, work/'u64', args.case, FORMATS[1], args.seed)
    for pair, other in zip(narrow[2], wide[2], strict=True):
        for x, y in zip(pair, other, strict=True):
            p.check(array('Q', x) == y, 'CPU ciphertext mismatch')
    record.update(cpu=[narrow[0], wide[0]], matched_param_words=compare_files(narrow[1], wide[1]))
    shutil.rmtree(work/'u64')
    args.report_json.write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')
    if args.export_dir:
        root = empty_export_dir(args.export_dir)
        record['cuda'] = export(a, args.case, work, root, args.cache_dir or work/'cubins', narrow)
        args.report_json.write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', nargs='?', default='relu', choices=segments.CASES)
    parser.add_argument('--seed', type=int, default=17)
    stage1 = parser.add_mutually_exclusive_group()
    stage1.add_argument('--artifact', type=Path, help='reuse a trusted local Stage 1 experiment, still run Gate 1B')
    stage1.add_argument('--save-stage1', type=Path, help='retain the artifact for capacity accounting')
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--report-json', type=Path)
    parser.add_argument('--export-dir', type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error('enable assertions')
    if args.case == 'block':
        from hefra._build.build import build_native
        build_native(extensions='benchmarks/resnet20_native')
    with tempfile.TemporaryDirectory() as tmp:
        args.report_json = args.report_json or Path(tmp)/'host.json'
        run(args, Path(tmp))


if __name__ == '__main__':
    main()
