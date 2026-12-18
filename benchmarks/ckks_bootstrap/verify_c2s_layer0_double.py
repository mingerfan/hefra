"""Standalone A/C/D verifier for trusted 6e exports (stdlib + Runtime only)."""
import argparse
from array import array
from collections import Counter
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import sys
from uuid import UUID


def check_pack(api, placement, root, row):
    assert row['suite'] == 'c2s_layer0' and row['residue_format'] == api.U32
    assert row['N'] == 65536 and row['input_limbs'] == row['output_limbs'] == [43] and row['ranks'] == 1
    assert row['context_id'] == 'e8c024480cd6101fbfe62ce7a4d4d255a9fd74f81b902fda1b4672fba6a21db7'
    assert row['numerical_status'] == row['conditional_status'] == 'Unknown'
    assert (row['input_scale_bits'], row['pt_scale_bits'], row['output_scale_bits'], row['tail_scale_bits']) == (
        '439f69f18a3f6940', '424f88dfd9b8bd7b', '45fef50000800000', '4420000000000000')
    assert row['switches'] == 10 and 0 <= row['rms'] <= row['max_abs_error'] < 1e-6 and row['tail_max_abs_error'] < 1e-6
    case = row['case']
    assert row['keys'] == dict(A=2, C=8, D=10)[case]
    assert row['evk_bytes'] == row['keys'] * (108 << 20) and row['pt_bytes'] == (432 if case == 'D' else 344) << 20
    image = api._pack_path(root, row['bundle']).read_bytes()
    entries, _, plan = placement.schedule(api, image, row)
    assert plan['effective_residency'] == 'resident' and plan['slot_bytes_per_rank'] <= 2 << 30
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
    # Recount expanded HDS1 sites (not unique descriptors or VM ranges).
    offset, count = struct.unpack_from('<QI', image, 16)
    sections = {ident: image[start:start+size] for _, ident, start, size, *_ in
                struct.iter_unpack('<IIQQII32s', image[offset:offset+64*count])}
    meta = json.loads(sections[2])
    _, descriptors, order = api._async_hds(sections[meta['dispatch_table_id']], 1)
    sites = [descriptors[i] for i in order]
    launches = Counter(s.name.removeprefix('hefra_').removesuffix('_u32') for s in sites if not s.flags & 1)
    assert launches == row['hds_launches']
    assert (launches['mod_up'], launches['mod_down'], launches['embed_p']) == dict(
        A=(40, 20, 0), C=(16, 20, 0), D=(16, 5, 2))[case]
    vectors = []
    for field in ('input', 'cpu'):
        data = api._pack_path(root, row['name']+'/'+field+'.bin').read_bytes()
        assert sha256(data).hexdigest() == row[field+'_sha256'] and len(data) == 2*43*65536*4
        vectors.append(array('I', data))
    return plan, vectors, len(sites)-sum(launches.values()), sum(launches.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-lib', required=True, type=Path)
    parser.add_argument('--sm', choices=(70, 80), required=True, type=int)
    parser.add_argument('--report-json', required=True, type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error('enable assertions')
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    import test_m2_multigpu_golden as api
    import placement
    runtime = args.runtime_lib.resolve(strict=True)
    lib = api._library(str(runtime))
    devices = api._gpus(args.sm, 1)
    visible = ct.c_int()
    assert ct.CDLL('libcuda.so.1').cuDeviceGetCount(ct.byref(visible)) == 0 and visible.value == 1
    uuid = 'GPU-'+str(UUID(bytes=devices[0]))
    if args.sm == 70:
        assert os.environ['CUDA_VISIBLE_DEVICES'] == uuid
    manifest = json.loads((root/'manifest.json').read_bytes())
    rows = [r for r in manifest['cases'] if r['target_sm'] == args.sm]
    assert manifest['version'] == 1 and [r['case'] for r in rows] == list('ACD')
    assert len({r['input_sha256'] for r in rows}) == 1
    checked = {r['case']: check_pack(api, placement, root, r) for r in rows}
    results = []
    for trial in range(3):
        for row in rows[trial:]+rows[:trial]:
            plan, (x, y), initial, infer = checked[row['case']]
            _, stats = api._run_session(lib, root, row, devices, [x], repeat=9, expected=[y])
            placement.check_counts(plan, stats, False)
            assert stats['invocations_completed'] == 10 and not stats['validation_bytes_read']
            assert stats['initialization_parameter_bytes'] == row['evk_bytes']+row['pt_bytes']
            assert stats['dispatch_submissions'] == initial + 10*infer
            assert stats['steady_parameter_bytes'] == 0 and stats['steady_bytes']['h2d_bytes'] == 2*43*65536*4
            assert stats['steady_bytes']['d2h_bytes'] == 2*43*65536*4
            assert stats['current_vram_bytes'] == stats['quarantined'] == stats['live_allocations'] == 0
            stats.update(trial=trial, case=row['case'], bundle_sha256=row['bundle_sha256'], init_dispatches=initial,
                         infer_dispatches=infer, cpu_sha256=row['cpu_sha256'], pt_bytes=row['pt_bytes'], evk_bytes=row['evk_bytes'])
            results.append(stats)
            print(trial, row['name'], stats['initialization_ms'], stats['steady_exec_ms'],
                  stats['steady_end_to_end_ms'], stats['reserved_vram_bytes'], 'bit-exact', flush=True)
    report = dict(sm=args.sm, uuid=uuid, job=os.getenv('SLURM_JOB_ID'), cases=results,
                  runtime_sha256=sha256(runtime.read_bytes()).hexdigest())
    args.report_json.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
