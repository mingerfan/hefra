"""Standalone two-refresh deployment. Check every call against all three CPU ciphertexts."""
import argparse
from array import array
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from uuid import UUID


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sm', type=int, choices=(70, 80), required=True)
    parser.add_argument('--runtime-lib', required=True)
    parser.add_argument('--repeat', type=int, default=9)
    args = parser.parse_args()
    if not __debug__ or args.repeat < 1 or any(k.startswith('HEFRA_TRACE_') for k in os.environ):
        parser.error('need positive repeat count, assertions and tracing off')
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    import test_m2_multigpu_golden as api
    from q43_6f2_verify import _v100, digest
    row, = (r for r in json.loads((root/'manifest.json').read_bytes())['cases'] if r['target_sm'] == args.sm)
    assert row['suite'] == 'q43_twice' and row['input_limbs'] == [6] and row['output_limbs'] == [24, 6, 24]
    assert row['N'] == 65536 and row['ranks'] == 1 and row['residue_format'] == api.U32
    for rel, _, _ in row['mounts']:
        assert digest(api._pack_path(root, rel)) == Path(rel).stem
    x = array('I', (root/'input.bin').read_bytes())
    ys = [array('I', (root/f'y{i}.bin').read_bytes()) for i in range(3)]
    assert sha256(x).hexdigest() == row['input_sha256'] and [sha256(y).hexdigest() for y in ys] == row['cpu_sha256']
    before = _v100(os.environ['CUDA_VISIBLE_DEVICES'], before=True) if args.sm == 70 else None
    devices = api._gpus(args.sm, 1)
    uuid = 'GPU-'+str(UUID(bytes=devices[0]))
    visible = ct.c_int()
    assert ct.CDLL('libcuda.so.1').cuDeviceGetCount(ct.byref(visible)) == 0 and visible.value == 1
    if before:
        assert uuid == os.environ['CUDA_VISIBLE_DEVICES']
    actual, stats = api._run_session(api._library(args.runtime_lib), root, row, devices, [x], repeat=args.repeat, expected=ys)
    assert stats['invocations_completed'] == args.repeat+1 and stats['reserved_vram_bytes'] == sum(row['root_bytes'])
    assert stats['initialization_parameter_bytes'] == stats['file_bytes_read'] == sum(row['root_bytes'][3:])
    assert not any(stats[k] for k in ('live_allocations', 'current_vram_bytes', 'validation_bytes_read', 'quarantined',
                                      'steady_parameter_bytes'))
    print(json.dumps(dict(sm=args.sm, uuid=uuid, job=os.getenv('SLURM_JOB_ID'), case=row['case'],
                          before=before, after=_v100(uuid, before=False) if before else None,
                          bundle_sha256=row['bundle_sha256'], input_sha256=row['input_sha256'], stats=stats,
                          matched_words_per_invoke=sum(map(len, actual)), output_sha256=[sha256(y).hexdigest() for y in actual]),
                     allow_nan=False))


if __name__ == '__main__':
    main()
