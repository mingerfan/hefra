"""Standalone, stdlib-only CPU golden replay of the authorized lift packs."""
import argparse
from array import array
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys


def _directions(entries, row, q, p, width):
    key = f"boot_sparse_h{row['weight']}"
    expected = {}
    for src, dst, primes, digits in (('ks0', key, [0, 1, q, q+1], [0]),
                                     (key, 'ks0', list(range(q+p)), list(range(4)))):
        identity = json.dumps(['hefra:wire-cross:v1', src, dst], separators=(',', ':')).encode('ascii')
        expected[sha256(identity).hexdigest()] = primes, digits
    for e in entries:
        assert e['scope'] == 'evk' and e['evk_direction'] == 'cross' and e['keyset_id'] in expected
        assert e['context_id'] == row['context_id'] and e['residue_format'] == row['residue_format']
        primes, digits = expected.pop(e['keyset_id'])
        assert e['ordered_prime_ids'] == primes and e['digit_ids'] == digits
        assert int(e['byte_length']) == 2*row['N']*width*len(primes)*len(digits)
    assert not expected


def verify(api, placement, root, row, lib, repeat):
    assert row['suite'] == 'b463_sse' and row['N'] == 65536
    assert row['input_scale_bits'] == row['output_scale_bits'] == '42c0000000000000'
    assert row['numerical_status'] == row['conditional_status'] == 'Unknown' and row['qp_bits'] <= 1770
    code = {'canonical_u32_le': 'I', 'canonical_u64_le': 'Q'}[row['residue_format']]
    width, h = array(code).itemsize, row['weight']
    q, p = {'q34p9': (34, 9), 'q43p11': (43, 11), 'q43p12': (43, 12)}[row['scheme']]
    assert row['input_limbs'] == [2] and row['output_limbs'] == q and h in (0, 32, 48, 64)
    assert row['evk_bytes'] == (2*65536*width*(4+4*(q+p)) if h else 0)
    diag = row['diagnosis']
    hist = {int(k): count for k, count in diag['histogram'].items()}
    assert min(hist.values()) > 0 and sum(hist.values()) == 65536
    assert max(map(abs, hist)) == diag['carry']['max_abs']
    assert diag['over'] == {str(k): sum(n for i, n in hist.items() if abs(i) > k) for k in (8, 12, 16)}
    if h:
        assert diag['lift_weight'] == h and diag['carry']['max_abs'] <= h//2
        assert diag['entry']['max_abs'] <= diag['entry_bound'] and diag['exit']['max_abs'] <= diag['exit_bound']
    image = api._pack_path(root, row['bundle']).read_bytes()
    assert sha256(image).hexdigest() == row['bundle_sha256']
    plan = {}
    if h:
        entries, _, plan = placement.schedule(api, image, row)
        assert plan['effective_residency'] == 'resident' and len(entries) == len(row['mounts']) == 2
        _directions(entries, row, q, p, width)
        for e, (rel, _, _) in zip(entries, row['mounts'], strict=True):
            digest = sha256()
            with api._pack_path(root, rel).open('rb') as stream:
                while block := stream.read(4 << 20):
                    digest.update(block)
            assert digest.hexdigest() == Path(rel).stem == e['content_id']
    else:
        assert not row['mounts']

    def vector(key, digest, limbs):
        v = array(code, api._pack_path(root, row[key]['path']).read_bytes())
        assert len(v) == 2*65536*limbs and sha256(v).hexdigest() == row[key]['sha256'] == digest
        return v

    x = vector('input', row['input_sha256'], 2)
    y = vector('expected', row['cpu_sha256'], q)
    devices = api._gpus(row['target_sm'], row['ranks'])
    _, stats = api._run_session(lib, root, row, devices, [x], repeat=repeat, expected=[y])
    if h:
        placement.check_counts(plan, stats, False)
    assert stats['initialization_parameter_bytes'] == row['evk_bytes'] and stats['steady_parameter_bytes'] == 0
    assert stats['invocations_completed'] == repeat+1 and not stats['validation_bytes_read']
    assert not (stats['quarantined'] or stats['current_vram_bytes'] or stats['live_allocations'])
    api._metrics(row['name'], row, stats)
    return dict(stats, **plan, name=row['name'], device_uuids=[u.hex() for u in devices],
                steady_mad_ms=median(abs(v-stats['steady_exec_ms']) for v in stats['steady_samples_ms']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime-lib', type=Path, required=True)
    p.add_argument('--report-json', type=Path, required=True)
    p.add_argument('--repeat', type=int, default=3)
    p.add_argument('--case')
    args = p.parse_args()
    if not __debug__ or args.repeat < 1:
        p.error('enable assertions and request steady calls')
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    import test_m2_multigpu_golden as api
    import placement
    lib = api._library(str(args.runtime_lib.resolve(strict=True)))
    manifest = json.loads((root/'manifest.json').read_bytes())
    rows = [r for r in manifest['cases'] if args.case is None or r['name'] == args.case]
    assert manifest['version'] == 1 and rows and len({r['name'] for r in rows}) == len(rows)
    results = [verify(api, placement, root, row, lib, args.repeat) for row in rows]
    args.report_json.write_text(json.dumps(dict(version=1, cases=results), indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
