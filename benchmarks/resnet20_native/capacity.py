"""Count actual encoded content, not merely logical diagonal or raw tensor IDs."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from threading import local

import numpy as np

from . import packing, scale_plan as p, simulate as sim

ROW = 4*p.N
_LOCAL = local()


def head(fc, bias, direct):
    def pool():
        for i in range(64):
            b = i % 8
            yield 63*(i-b), 63*b, np.array([i]), 1./64

    def dense():
        for d in range(-9, 64):
            rows = np.arange(max(0, -d), min(10, 64-d))
            b = d % 8
            yield d-b, b, rows, fc[rows, rows+d]

    gather = packing.diagonal_map(pool(), p.SLOTS, copies=(1, 2, 4, 8, 16, 32), direct=direct)
    linear = packing.diagonal_map(dense(), p.SLOTS, direct=direct)
    return packing.PackedConv((gather, linear), np.pad(bias, (0, p.SLOTS-10)), 10)


def ps_constants(n):
    plan = p.Plan()
    plan.activate('ps', replace(plan.edges[0], q=24))
    coeffs = [1., 1., 1., sim.C[6], sim.C[4], 1., sim.C[1], sim.C[2], np.full(n, sim.C[0])]
    for e, value in zip((e for e in plan.edges if e.pt is not None), coeffs, strict=True):
        yield e.q, e.pt, np.broadcast_to(value, p.SLOTS) if np.isscalar(value) else value, e.op


def identities(items):
    # For all application q>=6, prod(Qq)>2^64. The ring NTT is invertible,
    # so equality of all u32 RNS PT words at fixed q is equivalent to equality
    # of the certified signed i64 coefficients. Coeff slab identity omits q.
    from hefra.stage2._native_params import _CoeffEncoder
    if not hasattr(_LOCAL, 'enc'):
        _LOCAL.enc = _CoeffEncoder(p.N, p.Q[0], 4)
    for q, scale, mask, op in items:
        assert q >= 6
        coeff = _LOCAL.enc(np.asarray(mask, dtype='<f8').tobytes(), scale)
        yield q, sha256(coeff).digest(), op


def linear_record(args):
    name, layer, x, direct = args
    if name == 'head':
        plan = head(*layer, direct)
        ref = layer[0] @ x.mean(axis=(1, 2)) + layer[1]
    else:
        plan = packing.pack(layer, x.shape[-1], direct=direct)
        ref = layer.chw(x)
    q = 25 if name == 'stem' else 8
    z = plan.apply(np.pad(x.ravel(), (0, p.SLOTS-x.size)), q)
    error, tail = sim.errors(z, ref), sim.norm(z[ref.size:])
    p.check(error < 1.e-12 and tail == 0., name)
    rotations = [(k, q-i) for i, m in enumerate(plan.maps) for k in m.rotations()]

    def items():
        for i, m in enumerate(plan.maps):
            for _, _, mask in m.masks():
                yield q-i, p.divisor(q-i), mask, 'mul_plain'
        if plan.bias is not None:
            yield q-len(plan.maps), p.D, plan.bias, 'add_plain'

    return name, list(identities(items())), rotations, error, tail


def pt_stats(items):
    unique = {(q, h) for q, h, _ in items}
    return dict(uses=len(items), unique=len(unique), u32_bytes=ROW*sum(q for q, _, _ in items),
                unique_u32_bytes=ROW*sum(q for q, _ in unique),
                coeff_bytes=8*p.N*len({h for _, h, _ in items}))


def key_bytes(q):
    return 2*ROW*((q+10)//11)*(q+11)


def keys(rotations):
    levels = {}
    for k, q in rotations:
        levels[k] = max(q, levels.get(k, 0))
    return dict(rotations=len(rotations), rot_keys=len(levels), rot_evk_bytes=sum(map(key_bytes, levels.values())),
                max_q_histogram=dict(sorted(Counter(levels.values()).items())))


def private(m):
    # Extract only the first site's rotation requests. The second must be
    # identical; the main PS relin is covered by the template's Q39 key.
    first, second = m['bootstrap']['plans']
    lookup = {pow(5, k, 2*p.N): k for k in range(-p.SLOTS//2, p.SLOTS//2)}

    def steps(site):
        return [(lookup[r['galois_elt']], len(r['working_basis'])) for e in m['keyswitch']['sites']
                if (r := e['requirement'])['scope'] == site['site_id'] and r['kind'] == 'rot']

    rot = steps(first)
    assert rot == steps(second) and len(rot) == 76
    other = {}
    for e in m['evks']:
        if e['kind'] != 'rot':
            s = e['storage']
            other[e['key_name']] = 2*ROW*len(s['digit_ids'])*(len(s['storage_Q'])+len(s['ordered_P']))
    records = m['pt_blobs']
    pts = {r['sha256']: r['byte_len']//2 for r in records}
    assert len(records) == 2*len(pts) == 714 and len(other) == 4
    assert Counter(r['sha256'] for r in records) == Counter({k: 2 for k in pts})
    return rot, sum(other.values()), sum(pts.values()), len(pts)


def account(m, direct, workers):
    layers, fc, bias = sim.weights()
    rng = np.random.default_rng(472)
    tasks = []
    for name, layer in layers.items():
        cin = layer.w.shape[1]
        h = 32 if name == 'stem' else 512//cin
        tasks.append((name, layer, rng.uniform(-1, 1, (cin, h, h)), direct))
    tasks.append(('head', (fc, bias), rng.uniform(-1, 1, (64, 8, 8)), direct))
    all_pts, rot, layers_report = [], [], {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name, pts, steps, error, tail in pool.map(linear_record, tasks):
            layers_report[name] = dict(**pt_stats(pts), **keys(steps), max_complex=error, tail=tail)
            all_pts.extend(pts)
            rot.extend(steps)
            print('direct' if direct else 'bsgs', name, len(pts), flush=True)
    linear = pt_stats(all_pts)
    for n, times in ((16384, 7), (8192, 6), (4096, 6)):
        all_pts.extend(list(identities(ps_constants(n)))*times)
    products = pt_stats([e for e in all_pts if e[2] == 'mul_plain'])
    app = pt_stats(all_pts)
    if direct:
        assert products['uses'] == 16925 and len(rot) == 16771
    boot_rot, other, boot_pt, count = private(m)
    combined = keys(rot + boot_rot*18)
    evk = combined['rot_evk_bytes'] + other
    full = dict(**combined, evk_bytes=evk, evk_keys=combined['rot_keys']+4,
                pt_uses=app['uses']+18*count, pt_unique=app['unique']+count,
                pt_u32_bytes=app['u32_bytes']+18*boot_pt, pt_unique_u32_bytes=app['unique_u32_bytes']+boot_pt,
                resident_ntt=evk+boot_pt+app['unique_u32_bytes'], resident_coeff=evk+boot_pt+app['coeff_bytes'],
                hot_evk_boot_two_slabs=evk+boot_pt+(128 << 20),
                cold_coeff_stream_once=app['coeff_bytes'],
                stream_pt_no_reuse=18*boot_pt+len(all_pts)*8*p.N)
    return dict(linear=linear, products=products, app=dict(**app, **keys(rot)), layers=layers_report,
                boot=dict(**keys(boot_rot), other_evk_bytes=other, pt_count=count, u32_bytes=boot_pt), full=full)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('block', type=Path, help='native block Stage 1 directory')
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    from hefra.stage1 import verify_rns_artifact
    from .segments import audit
    a = verify_rns_artifact(args.block, allow_research=True)
    audit(a, 'block')
    result = {name: account(a.manifest, name == 'direct', args.workers) for name in ('bsgs', 'direct')}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
