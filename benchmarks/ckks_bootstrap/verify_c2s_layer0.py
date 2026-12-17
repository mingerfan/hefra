"""Standalone verifier for a trusted 6a export. Only stdlib and the Runtime."""
import argparse
from array import array
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys


def check_pack(api, placement, root, row):
    assert row['suite'] == 'c2s_layer0' and row['residue_format'] == api.U32
    assert row['N'] == 65536 and row['input_limbs'] == row['output_limbs'] == [43] and row['ranks'] == 1
    assert row['context_id'] == 'e8c024480cd6101fbfe62ce7a4d4d255a9fd74f81b902fda1b4672fba6a21db7'
    assert row['numerical_status'] == row['conditional_status'] == 'Unknown'
    assert (row['input_scale_bits'], row['pt_scale_bits'], row['output_scale_bits']) == (
        '439f69f18a3f6940', '424f88dfd9b8bd7b', '45fef50000800000')
    assert row['switches'] == 10 and 0 <= row['rms'] <= row['max_abs_error'] < 1e-6
    assert row['keys'] == (2 if row['case'] == 'A' else 8)
    assert row['evk_bytes'] == row['keys'] * (108 << 20) and row['pt_bytes'] == 344 << 20
    image = api._pack_path(root, row['bundle']).read_bytes()
    entries, _, plan = placement.schedule(api, image, row)
    assert plan['effective_residency'] == 'resident'
    keys = [e for e in entries if e['scope'] == 'evk']
    assert len(keys) == row['keys'] and all(e['ordered_prime_ids'] == list(range(54)) and
        e['digit_ids'] == [0, 1, 2, 3] and e['evk_direction'] == 's-to-inv_sigma_s' for e in keys)
    assert sum(int(e['byte_length']) for e in entries if e['scope'] == 'raw') == row['pt_bytes']
    for e, (rel, _, _) in zip(entries, row['mounts'], strict=True):
        h = sha256()
        with api._pack_path(root, rel).open('rb') as stream:
            while block := stream.read(4 << 20):
                h.update(block)
        assert h.hexdigest() == Path(rel).stem == e['content_id']
    vectors = []
    for field in ('input', 'cpu'):
        data = api._pack_path(root, row['name']+'/'+field+'.bin').read_bytes()
        assert sha256(data).hexdigest() == row[field+'_sha256'] and len(data) == 2*43*65536*4
        vectors.append(array('I', data))
    return plan, vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-lib', required=True, type=Path)
    parser.add_argument('--sm', choices=(70, 80), required=True, type=int)
    parser.add_argument('--repeat', default=9, type=int)
    parser.add_argument('--rounds', default=3, type=int)
    parser.add_argument('--report-json', required=True, type=Path)
    args = parser.parse_args()
    if not __debug__ or min(args.repeat, args.rounds) < 1:
        parser.error('use enabled assertions and positive repeats/rounds')
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    import test_m2_multigpu_golden as api
    import placement
    lib = api._library(str(args.runtime_lib.resolve(strict=True)))
    devices = api._gpus(args.sm, 1)
    visible = ct.c_int()
    assert ct.CDLL('libcuda.so.1').cuDeviceGetCount(ct.byref(visible)) == 0 and visible.value == 1
    uuid = devices[0].hex()
    if args.sm == 70:
        import uuid as uuid_module
        assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-'+str(uuid_module.UUID(hex=uuid))
    manifest = json.loads((root/'manifest.json').read_bytes())
    rows = [r for r in manifest['cases'] if r['target_sm'] == args.sm]
    assert manifest['version'] == 1 and [r['case'] for r in rows] == list('ABC')
    assert len({r['input_sha256'] for r in rows}) == 1
    for key in ('stage1_digest', 'cpu_sha256', 'mounts'):
        assert rows[1][key] == rows[2][key]
    checked = {r['name']: check_pack(api, placement, root, r) for r in rows}
    results = []
    for trial in range(args.rounds):
        start = trial % 3
        for row in rows[start:]+rows[:start]:
            plan, (x, y) = checked[row['name']]
            _, stats = api._run_session(lib, root, row, devices, [x], repeat=args.repeat, expected=[y])
            placement.check_counts(plan, stats, False)
            assert stats['invocations_completed'] == args.repeat+1 and not stats['validation_bytes_read']
            assert stats['initialization_parameter_bytes'] == row['evk_bytes']+row['pt_bytes']
            assert stats['steady_parameter_bytes'] == 0 and stats['steady_bytes']['h2d_bytes'] == 2*43*65536*4
            assert stats['steady_bytes']['d2h_bytes'] == 2*43*65536*4
            assert stats['current_vram_bytes'] == stats['quarantined'] == stats['live_allocations'] == 0
            stats.update(trial=trial, case=row['case'], bundle_sha256=row['bundle_sha256'],
                         cpu_sha256=row['cpu_sha256'], pt_bytes=row['pt_bytes'], evk_bytes=row['evk_bytes'],
                         steady_mad_ms=median(abs(t-stats['steady_exec_ms']) for t in stats['steady_samples_ms']))
            results.append(stats)
            print(trial, row['name'], stats['initialization_ms'], stats['steady_exec_ms'],
                  stats['steady_end_to_end_ms'], stats['reserved_vram_bytes'], 'bit-exact', flush=True)
    report = dict(sm=args.sm, uuid=uuid, job=os.getenv('SLURM_JOB_ID'), cases=results)
    args.report_json.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
