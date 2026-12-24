"""Standalone trusted-pack verifier for the declared, ordered CUDA ranks."""
import argparse
from array import array
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
from uuid import UUID


def configure_trace(path):
    # The Runtime counts calls only while HEFRA_TRACE_FILE is set. Arm it
    # before the first (warmup) call so that the first steady Invoke is #2.
    os.environ.update(HEFRA_TRACE_FILE=str(path), HEFRA_TRACE_GPU='1', HEFRA_TRACE_SERIES='0',
                      HEFRA_TRACE_INVOKE='2', HEFRA_TRACE_EVENTS='4194304')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-lib', required=True)
    parser.add_argument('--sm', required=True, type=int, choices=(70, 80))
    parser.add_argument('--repeat', default=5, type=int)
    parser.add_argument('--result', type=Path, help='B4.7.3: new directory for final ciphertexts and statistics')
    parser.add_argument('--primary-only', action='store_true', help='profile just the first input in a separate process')
    parser.add_argument('--allow-research', action='store_true', help='authorize a trusted B4.7.3 research plan')
    parser.add_argument('--adaptive', action='store_true')
    parser.add_argument('--uuids', nargs='+', help='ordered visible CUDA UUIDs for B4.7.3')
    parser.add_argument('--trace', type=Path)
    args = parser.parse_args()
    if not __debug__ or args.repeat < 1:
        parser.error('enable assertions and supply at least one repeat')
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    import test_m2_multigpu_golden as api
    manifest = json.loads((root/'manifest.json').read_bytes())
    row, = (r for r in manifest['cases'] if r['target_sm'] == args.sm)
    assert manifest['version'] == 1 and row['suite'] in ('b472', 'b473')
    full = row['suite'] == 'b473'
    assert row['ranks'] == 1 or full and row['ranks'] == 2
    devices = api._gpus(args.sm, 1)
    driver = ct.CDLL('libcuda.so.1')
    visible = ct.c_int()
    assert driver.cuDeviceGetCount(ct.byref(visible)) == 0
    if args.uuids:
        assert full and len(set(args.uuids)) == len(args.uuids) == row['ranks']
        by_uuid = {'GPU-'+str(UUID(bytes=d)): d for d in api._gpus(args.sm, visible.value)}
        devices = [by_uuid[u] for u in args.uuids]
    else:
        assert visible.value == row['ranks'] == 1
    uuids = ['GPU-'+str(UUID(bytes=d)) for d in devices]
    uuid = uuids[0]
    if args.sm == 70:
        assert os.environ['CUDA_VISIBLE_DEVICES'] == uuid
        ctx = ct.c_void_p()
        assert driver.cuCtxCreate_v2(ct.byref(ctx), 0, 0) == 0, 'unhealthy V100'
        assert driver.cuCtxDestroy_v2(ctx) == 0
    lib = api._library(args.runtime_lib)
    assert row['residue_format'] == api.U32 and row['N'] == 65536
    if args.adaptive or args.trace:
        assert full and len(row['samples']) == 1 and not (args.adaptive and args.trace)
    if args.trace:
        configure_trace(args.trace)
    if full:
        assert args.result and row['input_limbs'] == [25] and row['output_limbs'] == [2]
        args.result.mkdir(parents=True, exist_ok=False)
    for rel, _, _ in row['mounts']:
        digest = sha256()
        with api._pack_path(root, rel).open('rb') as f:
            while chunk := f.read(4 << 20):
                digest.update(chunk)
        assert digest.hexdigest() == Path(rel).stem
    results = []
    for i, sample in enumerate(row['samples']):
        if i and args.primary_only:
            break
        x = array('I', (root/f'x{i}.bin').read_bytes())
        assert sha256(x).hexdigest() == sample['input_sha256']
        expected = None
        if not full:
            y = array('I', (root/f'y{i}.bin').read_bytes())
            assert sha256(y).hexdigest() == sample['cpu_sha256']
            expected = [y]
        # Without a bundled Golden the session helper compares every repeat
        # to its first complete ciphertext. The client checks it independently.
        actual, stats = api._run_session(lib, root, row, devices, [x], repeat=args.repeat, expected=expected,
                                         allow_research=full and args.allow_research,
                                         adaptive=args.adaptive)
        assert stats['invocations_completed'] in ((3, 4) if args.adaptive else (args.repeat+1,))
        if 'planned_loads' in row:
            assert [stats['initialization_parameter_bytes'], stats['steady_parameter_bytes']] == row['planned_loads']
        else:
            assert stats['steady_parameter_bytes'] == 0
            assert stats['initialization_parameter_bytes'] == row['pt_bytes']+row['evk_bytes']
        if row.get('parameter_residency', 'resident') == 'resident':
            assert stats['steady_parameter_bytes'] == 0
        stats['reserved_vram_bytes_per_rank'] = [sum(row['root_bytes'])] * row['ranks']
        assert stats['live_allocations'] == stats['current_vram_bytes'] == stats['quarantined'] == 0
        assert stats['validation_bytes_read'] == 0
        stats.update(steady_mad_ms=median(abs(t-stats['steady_exec_ms']) for t in stats['steady_samples_ms']),
                     nonce=sample['nonce'])
        if full:
            assert len(actual) == 4*row['N']
            (args.result/f'out{i}.bin').write_bytes(actual)
            stats.update(input_sha256=sample['input_sha256'], output_sha256=sha256(actual).hexdigest(),
                         repeats_bit_exact=True)
        else:
            stats.update(cpu_sha256=sample['cpu_sha256'], bit_exact=True)
        results.append(stats)
    report = json.dumps(dict(sm=args.sm, uuid=uuid, uuids=uuids, job=os.getenv('SLURM_JOB_ID'), case=row['case'],
                             allow_research=full and args.allow_research,
                             bundle_sha256=row['bundle_sha256'], sessions=results), allow_nan=False)
    if full:
        (args.result/'gpu.json').write_text(report+'\n')
    print(report)


if __name__ == '__main__':
    main()
