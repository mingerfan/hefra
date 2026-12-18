"""Standalone trusted-pack verifier: one visible CUDA GPU; no client or compiler."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-lib', required=True)
    parser.add_argument('--sm', required=True, type=int, choices=(70, 80))
    parser.add_argument('--repeat', default=5, type=int)
    args = parser.parse_args()
    if not __debug__ or args.repeat < 1:
        parser.error('enable assertions and supply at least one repeat')
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    import test_m2_multigpu_golden as api
    devices = api._gpus(args.sm, 1)
    driver = ct.CDLL('libcuda.so.1')
    visible = ct.c_int()
    assert driver.cuDeviceGetCount(ct.byref(visible)) == 0 and visible.value == 1
    uuid = 'GPU-'+str(UUID(bytes=devices[0]))
    if args.sm == 70:
        assert os.environ['CUDA_VISIBLE_DEVICES'] == uuid
        ctx = ct.c_void_p()
        assert driver.cuCtxCreate_v2(ct.byref(ctx), 0, 0) == 0, 'unhealthy V100'
        assert driver.cuCtxDestroy_v2(ctx) == 0
    lib = api._library(args.runtime_lib)
    manifest = json.loads((root/'manifest.json').read_bytes())
    row, = (r for r in manifest['cases'] if r['target_sm'] == args.sm)
    assert manifest['version'] == 1 and row['suite'] == 'b472' and row['ranks'] == 1
    assert row['residue_format'] == api.U32 and row['N'] == 65536
    for rel, _, _ in row['mounts']:
        digest = sha256()
        with api._pack_path(root, rel).open('rb') as f:
            while chunk := f.read(4 << 20):
                digest.update(chunk)
        assert digest.hexdigest() == Path(rel).stem
    results = []
    for i, sample in enumerate(row['samples']):
        x, y = (array('I', (root/f'{name}{i}.bin').read_bytes()) for name in 'xy')
        assert sha256(x).hexdigest() == sample['input_sha256'] and sha256(y).hexdigest() == sample['cpu_sha256']
        _, stats = api._run_session(lib, root, row, devices, [x], repeat=args.repeat, expected=[y])
        assert stats['invocations_completed'] == args.repeat+1
        assert stats['steady_parameter_bytes'] == 0
        assert stats['initialization_parameter_bytes'] == row['pt_bytes']+row['evk_bytes']
        assert stats['live_allocations'] == stats['current_vram_bytes'] == stats['quarantined'] == 0
        assert stats['validation_bytes_read'] == 0
        stats.update(steady_mad_ms=median(abs(t-stats['steady_exec_ms']) for t in stats['steady_samples_ms']),
                     nonce=sample['nonce'], cpu_sha256=sample['cpu_sha256'], bit_exact=True)
        results.append(stats)
    print(json.dumps(dict(sm=args.sm, uuid=uuid, job=os.getenv('SLURM_JOB_ID'), case=row['case'],
                          bundle_sha256=row['bundle_sha256'], sessions=results), allow_nan=False))


if __name__ == '__main__':
    main()
