r"""6f-2 standalone verifier. Use Python >= 3.10, a trusted pack and the Runtime only.

    # V100: preselect a nonzero, idle, ECC-clean card; export CUDA_VISIBLE_DEVICES=GPU-... (full UUID).
    # A800: use ONE gpu9 allocation (--gres=gpu:1) for all four commands.
    # module load anaconda3/2023.09 compiler/gcc/12.2.0 nvidia/cuda/12.2
    # export LD_PRELOAD=/public/software/compiler/gcc-12.2.0/lib64/libstdc++.so.6
    # export LD_LIBRARY_PATH="$CUDA_HOME/extras/CUPTI/lib64:$LD_LIBRARY_PATH"  # adjust to installed CUPTI
    python3 -ISu "$PACK/q43_6f2_verify.py" --runtime-lib "$LIB" --out-dir "$OUT"
    for c in A D1 D3; do
      python3 -ISu "$PACK/q43_6f2_verify.py" --runtime-lib "$LIB" --out-dir "$OUT" --trace "$c"
    done

The first command writes timing.json (3 Latin-square rounds; 1+9 calls per
session). Each other command is a NEW PROCESS and a NEW session, captures
only Invoke 2, and produces CASE.json + CASE.pftrace. Return the whole OUT
directory to the compiler host. Do not set HEFRA_TRACE_* externally.
"""
import argparse
from array import array
from collections import Counter
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
from uuid import UUID

CASES = ('A', 'D1', 'D3')
LAYERS = dict(A=0, D1=1, D3=3)
N = 65536
CTX = 'e8c024480cd6101fbfe62ce7a4d4d255a9fd74f81b902fda1b4672fba6a21db7'


def check_cpu(row):
    case = row['case']
    width = {'canonical_u32_le': 4, 'canonical_u64_le': 8}[row['residue_format']]
    assert row['context_id'] == CTX and row['N'] == N and row['input_limbs'] == [6] and row['output_limbs'] == [24]
    assert row['input_scale_bits'] == row['output_scale_bits'] == '4270000000000000'
    assert row['numerical_status'] == row['conditional_status'] == 'Unknown'
    assert (row['seed'], row['slot_seed'], row['nonce'], row['pattern']) == (17, 41, 43, 'real')
    assert (row['weight'], row['k'], row['degree'], row['recovery']) == (32, 17, 30, 32)
    assert 0 <= row['rms'] <= row['max_abs_error'] < 1e-3 and 0 <= row['max_imag'] <= row['max_abs_error']
    assert 0 <= row['residual'] <= row['max_abs_error'] + row['sine_curvature']
    assert row['keys'] == dict(A=12, D1=20, D3=42)[case] and row['switches'] == 102
    assert row['evk_bytes'] == (dict(A=1156, D1=2020, D3=4330)[case] << 20)*width//4
    qp = dict((('54', 32), ('53', 63), ('52', 63))[:LAYERS[case]])
    assert row['plaintexts'] == 357 and row['qp_pt_by_rows'] == qp
    assert row['pt_bytes'] == (8919+11*sum(qp.values()))*N*width


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        while data := f.read(4 << 20):
            h.update(data)
    return h.hexdigest()


def _v100(uuid, *, before):
    # Never select by CUDA ordinal; nvidia-smi reports physical indices.
    assert uuid == 'GPU-'+str(UUID(uuid.removeprefix('GPU-')))
    fields = ('index,uuid,name,ecc.mode.current,ecc.errors.uncorrected.volatile.total,'
              'ecc.errors.uncorrected.aggregate.total')
    command = ['nvidia-smi', '-i', uuid, '--format=csv,noheader,nounits']
    query = subprocess.check_output([*command, '--query-gpu='+fields], text=True)
    index, found, name, mode, volatile, aggregate = [s.strip() for s in query.split(',')]
    assert found == uuid and int(index) > 0 and 'V100' in name and mode == 'Enabled', query
    assert int(volatile) == int(aggregate) == 0, query
    if before:
        apps = subprocess.check_output([*command, '--query-compute-apps=pid'], text=True)
        assert not apps.strip(), f'{uuid} is not idle: {apps}'
    return dict(index=int(index), name=name, ecc=mode, volatile=int(volatile), aggregate=int(aggregate))


def _check_pack(api, placement, root, row, verified):
    check_cpu(row)
    assert row['suite'] == 'q43_6f2' and row['residue_format'] == api.U32 and row['ranks'] == 1
    assert row['name'] == row['case'] and row['parameter_residency'] == 'resident'
    image = api._pack_path(root, row['bundle']).read_bytes()
    entries, _, plan = placement.schedule(api, image, row)
    assert plan['effective_residency'] == 'resident' and plan['slot_bytes_per_rank'] <= 8 << 30
    assert plan['slot_bytes_per_rank'] == row['evk_bytes'] + row['pt_bytes'] == plan['source_bytes']
    keys = [e for e in entries if e['scope'] == 'evk']
    assert len(keys) == row['keys'] and all(e['context_id'] == CTX and e['residue_format'] == api.U32 for e in keys)
    assert Counter(e['evk_direction'] for e in keys) == {'cross': 2, 's2-to-s': 1, 's-to-inv_sigma_s': len(keys)-3}
    assert sum(int(e['byte_length']) for e in entries if e['scope'] == 'raw') == row['pt_bytes']
    for e, (rel, _, _) in zip(entries, row['mounts'], strict=True):
        path = api._pack_path(root, rel)
        assert path.stem == e['content_id'] and path.stat().st_size == int(e['byte_length'])
        if path not in verified:
            assert digest(path) == path.stem, rel
            verified.add(path)
    offset, count = struct.unpack_from('<QI', image, 16)
    sections = {ident: image[start:start+size] for _, ident, start, size, *_ in
                struct.iter_unpack('<IIQQII32s', image[offset:offset+64*count])}
    meta = json.loads(sections[2])
    assert meta['resources']['target_sm'] == row['target_sm']
    _, descriptors, order = api._async_hds(sections[meta['dispatch_table_id']], 1)
    launches = Counter(descriptors[i].name.removeprefix('hefra_').removesuffix('_u32')
                       for i in order if not descriptors[i].flags & 1)
    assert launches == row['hds_launches'] and launches['embed_p'] == 2*LAYERS[row['case']]
    vectors = []
    for label, q in [('input', 6), ('cpu', 24)]:
        data = api._pack_path(root, row['case']+'/'+label+'.bin').read_bytes()
        assert sha256(data).hexdigest() == row[label+'_sha256'] and len(data) == 2*N*q*4
        vectors.append(array('I', data))
    return plan, vectors, len(order)-sum(launches.values()), sum(launches.values())


def check_stats(stats, row, repeat):
    n = repeat+1
    assert stats['invocations_completed'] == stats['bit_exact_invocations'] == n
    assert len(stats['steady_samples_ms']) == len(stats['steady_end_to_end_samples_ms']) == repeat
    assert stats['infer_dispatches'] == sum(row['hds_launches'].values())
    assert stats['dispatch_submissions'] == stats['init_dispatches'] + n*stats['infer_dispatches']
    assert stats['reserved_vram_bytes'] == sum(row['root_bytes']) <= 32 << 30
    assert stats['initialization_parameter_bytes'] == stats['file_bytes_read'] == stats['slot_bytes']
    assert stats['slot_bytes'] == row['evk_bytes'] + row['pt_bytes']
    assert stats['steady_bytes']['h2d_bytes'] == 3 << 20 and stats['steady_bytes']['d2h_bytes'] == 12 << 20
    assert not any(stats[k] for k in ('steady_parameter_bytes', 'validation_bytes_read', 'current_vram_bytes',
                                      'live_allocations', 'quarantined'))
    assert all(stats[k] == row[k] for k in ('case', 'bundle_sha256', 'cpu_sha256', 'input_sha256', 'stage1_digest',
                                            'evk_bytes', 'pt_bytes'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runtime-lib', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--trace', choices=CASES, help='independent two-Invoke CUPTI session for just this case')
    args = parser.parse_args()
    if not __debug__ or any(k.startswith('HEFRA_TRACE_') for k in os.environ):
        parser.error('enable assertions and unset all HEFRA_TRACE_* variables')
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    import test_m2_multigpu_golden as api
    import placement
    manifest = json.loads((root/'manifest.json').read_bytes())
    sm, rows = manifest['sm'], manifest['cases']
    assert manifest['version'] == 1 and sm in (70, 80) and all(r['target_sm'] == sm for r in rows)
    assert tuple(r['case'] for r in rows) == CASES and len({r['input_sha256'] for r in rows}) == 1
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    dest = out/((args.trace or 'timing')+'.json')
    trace = dest.with_suffix('.pftrace') if args.trace else None
    if dest.exists() or (trace and trace.exists()):
        parser.error('use fresh result and trace paths')
    node = os.environ.get('SLURMD_NODENAME') or socket.gethostname().split('.')[0]
    if sm == 80:
        assert os.environ.get('SLURM_JOB_ID') and node == 'gpu9', 'need one GPU in a gpu9 Slurm job'
    if trace:
        rows = [row for row in rows if row['case'] == args.trace]
        # Capture::Capture counts calls only when FILE is set. Set it BEFORE
        # the warmup, not via M2's measured-only trace_path argument.
        os.environ.update(HEFRA_TRACE_GPU='1', HEFRA_TRACE_INVOKE='2', HEFRA_TRACE_EVENTS='1048576',
                          HEFRA_TRACE_FILE=str(trace))
    verified = set()
    checked = {r['case']: _check_pack(api, placement, root, r, verified) for r in rows}
    runtime = args.runtime_lib.resolve(strict=True)
    before = _v100(os.environ['CUDA_VISIBLE_DEVICES'], before=True) if sm == 70 else None
    lib = api._library(str(runtime))
    devices = api._gpus(sm, 1)
    visible = ct.c_int()
    assert ct.CDLL('libcuda.so.1').cuDeviceGetCount(ct.byref(visible)) == 0 and visible.value == 1
    uuid = 'GPU-'+str(UUID(bytes=devices[0]))
    if sm == 70:
        assert os.environ['CUDA_VISIBLE_DEVICES'] == uuid
    results = []
    repeat = 1 if trace else 9
    for trial in range(len(rows)):
        for row in rows[trial:]+rows[:trial]:
            plan, (x, y), initial, infer = checked[row['case']]
            _, stats = api._run_session(lib, root, row, devices, [x], repeat=repeat, expected=[y])
            placement.check_counts(plan, stats, False)
            stats.update({k: row[k] for k in ('case', 'bundle_sha256', 'cpu_sha256', 'input_sha256', 'stage1_digest',
                                              'evk_bytes', 'pt_bytes')})
            # _run_session(expected=[y]) compares every returned word, including warmup, or raises.
            stats.update(trial=trial, init_dispatches=initial, infer_dispatches=infer,
                         bit_exact_invocations=stats['invocations_completed'])
            check_stats(stats, row, repeat)
            results.append(stats)
            print('trace' if trace else trial, row['case'], stats['initialization_ms'], stats['steady_exec_ms'],
                  stats['steady_end_to_end_ms'], stats['reserved_vram_bytes'], 'bit-exact', flush=True)
    report = dict(sm=sm, uuid=uuid, node=node, job=os.environ.get('SLURM_JOB_ID'), cases=results,
                  runtime_sha256=digest(runtime), mode='cupti' if trace else 'timing')
    if before:
        report.update(before=before, after=_v100(uuid, before=False))
    if trace:
        assert trace.stat().st_size > 0
        report.update(trace=trace.name, trace_sha256=digest(trace))
    dest.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
