"""Run a trusted CKKS benchmark pack with only Python and the Runtime."""
import argparse
from array import array
from hashlib import sha256
import json
from pathlib import Path
import sys
from statistics import median


def vector(api, root, ref, code='Q'):
    data = api._pack_path(root, ref['path']).read_bytes()
    if sha256(data).hexdigest() != ref['sha256']:
        raise ValueError(f'corrupt ciphertext: {ref["path"]}')
    return array(code, data)


def _matrix(row):
    case, n, counts = row['case'], row['N'], row['keyswitch']
    assert row['profile'] == 'keyswitch' and counts['policy'] in (
        'full', 'compact', 'digits', 'bytes', 'moddown', 'reuse', 'hoist', 'adaptive')
    assert 0 < counts['live_mod_up'] <= counts['live_digits'] == sum(counts['digit_histogram'])
    assert counts['live_digits'] <= counts['planned_digits'] and 0 < counts['schemes'] <= row['keys']
    tolerance = 1e-5
    if case == 'refresh':
        tolerance = 1e-2
        assert n == 65536 and row['security_profile'] == '128-bit-ternary' and row['qp_bits'] == 1767
        assert row['input_limbs'] == [1] and row['output_limbs'] == [3] and row['switches'] == 177
        assert row['numerical_status'] == 'Unknown' and row['pt_bytes'] == 3604480000
    elif case in ('low', 'mixed'):
        tolerance = 1e-7
        assert n == 65536 and row['security_profile'] == '128-bit-ternary' and row['qp_bits'] == 1709
        assert row['input_limbs'] == ([6] if case == 'low' else [24])
        assert row['output_limbs'] == ([6] if case == 'low' else [2, 2, 6, 6, 6])
        assert row['switches'] == (1 if case == 'low' else 8) and row['pt_bytes'] == 0
    elif case in ('sse_dense', 'sse_radix2'):
        assert n == (8 if case == 'sse_dense' else 1024) and row['security_profile'] == 'test-only-ternary'
        assert row['numerical_status'] == 'Unknown' and row['input_limbs'] == [2] and row['output_limbs'] == [4, 2, 3]
        key = 'boot_sparse_h4' if n == 8 else 'boot_sparse_h32'
        enter = counts['coverage'][f'ks0.cross.{key}.p2.w2']
        leave = counts['coverage'][f'{key}.cross.ks0']
        assert (enter['q'], enter['p'], enter['digits']) == (2, 2, [0])
        assert (leave['q'], leave['p']) == ((22, 3) if n == 8 else (45, 7))
        assert leave['digits'] == list(range(8)) and counts['policy'] != 'full'
        assert sum('.cross.' in name for name in counts['coverage']) == 2
        assert enter['references'] == leave['references'] == 2 and row['pt_bytes'] > 0
        assert row['output_scale_bits'][1] != row['input_scale_bits']
    else:
        assert case in ('dense', 'chain', 'double', 'radix2') and n == (1024 if case == 'radix2' else 8)
        assert row['security_profile'] == 'test-only-ternary' and row['numerical_status'] == 'Unknown'
        assert row['output_limbs'] == ([3] if case in ('dense', 'chain') else [3, 1, 2])
        assert row['input_limbs'] == [1] and row['pt_bytes'] > 0
    assert counts['fixed'] or row['numerical_status'] == 'Unknown'
    if 'coverage' in counts:
        keys = counts['coverage']
        assert len(keys) == row['keys'] and sum(k['references'] for k in keys.values()) == row['switches']
        assert sum((k['q']+k['p'])*len(k['digits'])*16*n for k in keys.values()) == row['evk_bytes']
    assert len(row['output_errors']) == len(row['output_limbs']) == len(row['output_scale_bits'])
    assert 0 <= min(row['output_errors']) <= max(row['output_errors']) == row['max_abs_error'] < tolerance
    return len(row['output_limbs'])


def _real(row, unit):
    p, bits, ctx = {
        'q43p11': (11, 1709, 'e8c024480cd6101fbfe62ce7a4d4d255a9fd74f81b902fda1b4672fba6a21db7'),
        'q43p12': (12, 1741, 'faa2db962c57e36912500df5bcef68767aefc8c33678d6a5ee14cd1a03c4b9ca'),
    }[row['profile']]
    assert row['case'] == 's2c_real' and row['real_projection'] is True and row['context_id'] == ctx
    assert row['qp_bits'] == bits and row['level'] == 3 and row['level_out'] == 21
    assert row['input_limbs'] == [6] and row['output_limbs'] == [24] and row['output_scale_bits'] == ['4270000000000000']
    assert row['double_angles'] == 3 and row['recovery'] == 32
    degree, switches, pt_rows = {12: (22, 98, 8619), 17: (30, 102, 8919)}[row['k']]
    assert row['degree'] == degree and row['switches'] == switches
    assert row['evk_bytes'] == (2312 if p == 11 else 2356)*unit and row['pt_bytes'] == pt_rows*unit//2
    assert 0 <= row['max_imag'] <= row['max_abs_error'] < 1e-3
    return 43, p


def verify(api, root, row, lib, repeats, phase_timing, *, pinned=False):
    wide = row['suite'] in ('b464_refresh', 'b465_real')
    code = {'canonical_u32_le': 'I', 'canonical_u64_le': 'Q'}[row['residue_format']]
    assert wide or row['residue_format'] == api.U64
    if pinned and code != 'Q':
        raise ValueError('the pinned diagnostic requires u64')
    n, level, case = row['N'], row['level'], row['case']
    matrix = row['suite'] == 'b462_ks'
    assert wide or matrix or row['input_limbs'] == [level+1]
    limbs, = row['input_limbs']
    strategy = row['suite'] == 'b46_strategy'
    if not strategy and not matrix:
        assert n in (32768, 65536)
        assert row['security_profile'] == '128-bit-ternary' and row['qp_bits'] <= {32768: 881, 65536: 1770}[n]
    limits = {'c2s': 1e-11, 's2c': 1e-6, 'refresh': 1e-2, 'twice': 1e-2}
    assert wide or matrix or 0 <= row['max_abs_error'] < (1e-5 if strategy else limits.get(case, 1e-7))
    if wide:
        count = 1
        assert n == 65536 and row['keys'] == 12 and row['input_scale_bits'] == '4270000000000000'
        assert row['numerical_status'] == row['conditional_status'] == 'Unknown' and row['weight'] == 32
        assert row['input']['sha256'] == row['input_sha256'] and row['expected'][0]['sha256'] == row['cpu_sha256']
        assert 0 <= row['rms'] <= row['max_abs_error']
        unit = array(code).itemsize * 2*n
        if row['suite'] == 'b465_real':
            q, p = _real(row, unit)
        else:
            q, p = 34, 9
            assert case == 's2c_first' and row['profile'] == 'q34p9' and row['qp_bits'] == 1356
            assert (level, row['level_out'], limbs, row['output_limbs']) == (3, 11, 6, [14])
            assert row['output_scale_bits'] == ['4310000000000000'] and not row.get('real_projection')
            assert row['context_id'] == 'fc6eb33eaaa09595a1542295053a706414084d97546af615af547d805c61ed48'
            assert row['switches'] == 125 and row['evk_bytes'] == 1828*unit and row['pt_bytes'] == 3585*unit
            assert row['k'] == {512: 17, 128: 16}[row['recovery']]
            assert row['max_abs_error'] < (1e-5 if row['k'] == 17 else 1e-4)
    elif matrix:
        count = _matrix(row)
    elif strategy:
        count = 1
        assert n == 8 and row['security_profile'] == 'test-only-ternary' and row['profile'] == 'strategy'
        assert level == 0 and row['level_out'] == 2 and row['output_limbs'] == [3]
        assert row['numerical_status'] == 'Unknown' and row['switches'] == 43 and row['pt_bytes'] > 0
        assert row['keys'] == {'dense': 5, 'chain': 3}[case]
    elif case in limits:
        count = 3 if case == 'twice' else 1
        assert row['suite'] == 'b45_fft' and n == 65536 and row['numerical_status'] == 'Unknown'
        assert row['profile'] == 'candidate' and row['qp_bits'] == 1767 and row['pt_bytes'] > 0
        assert (level, row['level_out']) == {'c2s': (0, 24), 's2c': (5, 2)}.get(case, (0, 2))
        assert row['output_limbs'] == ([3, 1, 3] if case == 'twice' else [row['level_out']+1])
        assert (row['keys'], row['switches']) == {'refresh': (10, 177), 'twice': (10, 356)}.get(case, (8, 38))
        if case == 'twice':
            assert len(row['output_errors']) == 3 and all(0 <= e <= row['max_abs_error'] for e in row['output_errors'])
        assert row['max_abs_error'] == row['max_phase_error' if case == 'c2s' else 'max_slot_error']
    elif case == 'evalmod':
        count = 2
        assert row['suite'] == 'b45_evalmod' and (n, level) == (65536, 24)
        assert row['profile'] == 'candidate' and row['qp_bits'] == 1767 and row['switches'] == 106
        assert row['keys'] == 1 and row['level_out'] == 5 and row['output_limbs'] == [6, 6]
        assert row['numerical_status'] == 'Unknown' and 0 <= row['max_coefficient_error'] < 1e-5
    else:
        assert row['suite'] == 'b45_rotation'
        count = {'rotate': 1, 'reuse': 1, 'conjugate': 1, 'bank': 2*(n.bit_length()-2)-1, 'grouped': 8}[case]
        assert row['switches'] == (8 if case == 'reuse' else count)
        assert row['keys'] == count and row['output_limbs'] == ([1]*count if count > 1 else [level+1])
    x = vector(api, root, row['input'], code)
    expected = [vector(api, root, ref, code) for ref in row['expected']]
    assert len(x) == 2*n*limbs and len(expected) == count
    assert [len(y) for y in expected] == [2*n*k for k in row['output_limbs']]
    if __package__:
        from . import placement
    else:
        import placement
    image = api._pack_path(root, row['bundle']).read_bytes()
    entries, records, plan = placement.schedule(api, image, row)
    if wide:
        if __package__:
            from .verify_sse import _directions
        else:
            from verify_sse import _directions
        keys = [e for e in entries if e['scope'] == 'evk']
        assert len(keys) == row['keys'] and all(e['context_id'] == row['context_id'] and
                                               e['residue_format'] == row['residue_format'] for e in keys)
        _directions([e for e in keys if e['evk_direction'] == 'cross'], row, q, p, x.itemsize)
        assert sum(int(e['byte_length']) for e in entries if e['scope'] == 'raw') == row['pt_bytes']
        for e, (rel, _, _) in zip(entries, row['mounts'], strict=True):
            h = sha256()
            with api._pack_path(root, rel).open('rb') as stream:
                while block := stream.read(4 << 20):
                    h.update(block)
            assert h.hexdigest() == Path(rel).stem == e['content_id']
    devices = api._gpus(row['target_sm'], row['ranks'])
    if pinned:
        if phase_timing:
            raise ValueError('phase probes use file mounts; measure pinned sessions separately')
        stats = placement.pinned_session(api, lib, root, row, devices, x, expected, repeats, image, entries, records)
    else:
        _, stats = api._run_session(lib, root, row, devices, [x], repeat=repeats, expected=expected,
                                    phase_timing=phase_timing)
    placement.check_counts(plan, stats, pinned)
    stats.update(plan, mount_mode='pinned' if pinned else 'file',
                 reserved_vram_bytes_per_rank=stats['reserved_vram_bytes']//row['ranks'],
                 steady_mad_ms=median(abs(v-stats['steady_exec_ms']) for v in stats['steady_samples_ms']))
    for field in ('provision_s', 's1_reload_s', 'cpu_compile_s', 'cpu_call_ms', 'cuda_compile_s', 'stage1_digest',
                  'input_scale_bits', 'output_scale_bits', 'numerical_status', 'output_errors', 'rms'):
        if field in row:
            stats[field] = row[field]
    # Subtract padded inputs and HOST_STAGED copies. Parameter traffic
    # includes any PT/coefficient slabs in addition to EVK.
    b = stats['steady_bytes']
    input_bytes = api._ShardLayout(limbs, n, row['ranks']).shard_words * x.itemsize * row['ranks']
    params = b['h2d_bytes'] - b['collective_h2d_bytes'] - input_bytes
    assert params == stats['steady_parameter_bytes'] >= 0, 'invalid H2D accounting'
    if matrix:
        work = row['keyswitch']
        histogram = work['digit_histogram']
        owners = [sum(histogram[i::row['ranks']]) for i in range(row['ranks'])]
        stats.update(pt_bytes=row['pt_bytes'], keyswitch=work, owner_digits=owners)
    elif wide:
        assert stats['invocations_completed'] == repeats+1 and not stats['validation_bytes_read']
        assert not (stats['quarantined'] or stats['current_vram_bytes'] or stats['live_allocations'])
        stats.update({k: row[k] for k in ('pt_bytes', 'level_out', 'recovery', 'k', 'residue_format')})
        if row['suite'] == 'b465_real':
            stats.update({k: row[k] for k in ('real_projection', 'degree', 'max_imag', 'pattern')})
    elif strategy or case in limits:
        stats.update(pt_bytes=row['pt_bytes'], level_out=row['level_out'])
    elif case == 'evalmod':
        stats['max_coefficient_error'] = row['max_coefficient_error']
    else:
        stats['evk_h2d_bytes'] = params
    api._metrics(row['name'], row, stats)
    return dict(stats, name=row['name'], N=n, case=case, level=level, switches=row['switches'],
                keys=row['keys'], evk_bytes=row['evk_bytes'], input_h2d_bytes=input_bytes, param_h2d_bytes=params,
                collective_groups=row['collective_groups'], max_abs_error=row['max_abs_error'],
                context_id=row['context_id'], profile=row['profile'], qp_bits=row['qp_bits'],
                target=row['target'], device_uuids=[u.hex() for u in devices])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-lib', type=Path, required=True)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--report-json', type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--phase-timing', action='store_true', help='additional file session; BUILD_TESTING only')
    group.add_argument('--pinned', action='store_true', help='mount complete verified portable CUDA host buffers')
    parser.add_argument('--case', help='only run the named exported case')
    args = parser.parse_args()
    if not __debug__ or args.repeat < 1:
        parser.error('use enabled assertions and at least one steady invocation')
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    import test_m2_multigpu_golden as api
    manifest = json.loads((root/'manifest.json').read_bytes())
    rows = [r for r in manifest['cases'] if args.case is None or r['name'] == args.case]
    assert manifest['version'] == 1 and rows and len({r['name'] for r in rows}) == len(rows)
    lib = api._library(str(args.runtime_lib.resolve(strict=True)))
    results = [verify(api, root, row, lib, args.repeat, args.phase_timing, pinned=args.pinned) for row in rows]
    args.report_json.write_text(json.dumps(dict(version=1, cases=results), indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
