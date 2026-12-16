"""B4.6.3: isolated closed SSE vs direct lift. Neither result is a refresh."""
import argparse
from array import array
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from math import prod, sqrt
from pathlib import Path
from random import Random
import shutil
import sys
import tempfile
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks import _ckks_client as ckks
from benchmarks._single_track_driver import CPU_BUILTINS, empty_export_dir, finish_pack, publish_wire
from benchmarks.ckks_bootstrap import wide
from benchmarks.ckks_bootstrap.sse_analysis import evaluate_samples


N, SCALE = wide.N, wide.SCALE
PLACEMENT = dict(parameter_residency='resident', parameter_budget_bytes=512 << 20)


def _extend(client, x, src, dst):
    # Diagnostic only. Q2 fits the signed i64 COEFF_TO_NTT input after centering.
    b = client._working(src)
    assert len(x) == b.size and prod(src) < 2**64
    signed = array('q', ckks._centered(b.op(ckks.INTT, x), src, client.N))
    return client._basis(dst).op(ckks.COEFF_TO_NTT, signed)


def _entry_witness(client, x, q, p, key):
    """Independent Q2/P2 single-row replay. Never tap or export a temporary CT.

    Shares CPU NTTs with the test client; Python integer CRT replaces native
    ModUp and the two centered ModDowns. No secret is used in this computation.
    """
    n = client.N
    assert len(q) == len(p) == 2 and len(x) == 4*n and prod(p) < 2**64
    ext = client._basis(q+p)
    assert key.typecode == x.typecode and len(key) == 8*n
    digit = _extend(client, x[2*n:], q, q+p)
    result = array(x.typecode)
    for part in range(2):
        row = array(x.typecode)
        for i in range(part*n, len(key), 2*n):
            row.extend(key[i:i+n])
        coeff = ext.op(ckks.INTT, ext.op(ckks.MUL, digit, row))
        rem = list(ckks._centered(coeff[2*n:], p, n))
        down = array(x.typecode)
        for i, modulus in enumerate(q):
            inv = pow(prod(p), -1, modulus)
            down.extend((v-r)*inv % modulus for v, r in zip(coeff[i*n:(i+1)*n], rem, strict=True))
        work = client._working(q)
        v = work.op(6, down)  # HEFRA_RNS_NTT
        result.extend(v if part else work.op(ckks.ADD, v, x[:2*n]))
    return result


def noise_bound(n, digits, p, h):
    """Integer coefficient bound for these |e_j|<=1 fixtures, not general CKKS."""
    modulus = prod(p)
    return (n*sum(prod(row)//2 for row in digits)+(h+1)*(modulus//2))//modulus


def stats(values):
    return dict(max_abs=max(map(abs, values)), rms=sqrt(sum(x*x for x in values)/len(values)))


def witness(client, ctx, weight, x, y, entry_path=None):
    q, top, p = ctx.basis_at_level[0], ctx.basis_at_level[-1], ctx.ordered_P
    n, bottom = ctx.N, prod(q)
    sparse = f'boot_sparse_h{weight}' if weight else 'ks0'
    h = sum(map(abs, client.secret_coefficients(sparse)))
    h_main = sum(map(abs, client.sk))
    assert not weight or weight == h
    low = _entry_witness(client, x, q, p[:2], array(x.typecode, entry_path.read_bytes())) if weight else x
    before = client.phase(x, q)
    after = client.phase(low, q, keyset=sparse)
    lifted = _extend(client, low[:2*n], q, top) + _extend(client, low[2*n:], q, top)
    if not weight:
        assert lifted == y
    raised = client.phase(lifted, top, keyset=sparse)
    final = client.phase(y, top) if weight else raised
    bound_in = noise_bound(n, [q], p[:2], h) if weight else 0
    bound_out = noise_bound(n, ctx.digit_partition, p, h_main) if weight else 0
    assert 2*(max(map(abs, before))+bound_in) < bottom
    assert 2*((h+1)*(bottom//2)+bound_out) < prod(top)
    carries, delta_in, delta_out, fractions = [], [], [], []
    for a, b, c, d in zip(before, after, raised, final, strict=True):
        i, r = divmod(c-b, bottom)
        assert not r and 2*abs(i) <= h+1 and abs(b-a) <= bound_in and abs(d-c) <= bound_out
        assert 2*abs(d-i*bottom) < bottom
        carries.append(i)
        delta_in.append(b-a)
        delta_out.append(d-c)
        fractions.append((d-i*bottom)/bottom)
    total = stats([u+v for u, v in zip(delta_in, delta_out, strict=True)])
    return dict(main_weight=h_main, lift_weight=h, entry_bound=bound_in, exit_bound=bound_out,
                entry=stats(delta_in), exit=stats(delta_out), total=total,
                max_abs_fraction=max(map(abs, fractions)), carry=stats(carries),
                histogram=dict(sorted(Counter(carries).items())),
                over={str(k): sum(abs(i)>k for i in carries) for k in (8, 12, 16)},
                evalmod=evaluate_samples(carries, fractions) if weight else {})


def _vector(root, value):
    key = sha256(value).hexdigest()
    path = root/'vectors'/(key+'.bin')
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        path.write_bytes(value)
    return dict(path=str(path.relative_to(root)), sha256=key)


def _export(root, cache, target, a, row, x, y, ids, mounts):
    from hefra.stage2 import compile_stage2_cuda, _native_runtime as rt
    fmt = row['residue_format']
    name = row['name']+'_'+target.stem
    folder = root/name
    folder.mkdir()
    store = folder/'store'
    t = perf_counter()
    path = compile_stage2_cuda(a.root, folder/'model.hefra', hw_query=target, residue_format=fmt,
                               evk_content_ids=ids, param_store_dir=store, cache_dir=cache/'cubins',
                               async_queues=True, allow_research=True, **PLACEMENT)
    elapsed = perf_counter()-t
    image = path.read_bytes()
    meta, entries, ordinal, _, _ = rt._read_plan(rt._library(), image, fmt, 'cuda', rt.wire.features(fmt))
    res = meta['resources']
    assert meta['numerical_status'] == 'Unknown' and sorted(e['content_id'] for e in entries) == sorted(ids.values())
    if ids:
        wire = publish_wire(root, path, store, mounts, fmt)
        assert len(entries) == 2 and wire['export_ordinal'] == ordinal
    else:
        assert not res.get('slot_bytes')
        ranks = res.get('logical_ranks', [0])
        wire = dict(bundle=str(path.relative_to(root)), bundle_sha256=sha256(image).hexdigest(), mounts=[],
                    export_ordinal=ordinal, ranks=len(ranks), logical_ranks=ranks, target_sm=res['target_sm'],
                    root_bytes=[int(res[k]) for k in ('arena_bytes', 'workspace_bytes', 'persistent_bytes')],
                    output_spans=res.get('output_spans', []),
                    transport={None: 0, 'host_staged': 1, 'p2p': 2}[res.get('transport')])
    return dict(row, **wire, target=target.stem, cuda_compile_s=elapsed, placement=PLACEMENT,
                input=_vector(root, x), expected=_vector(root, y)) | dict(name=name)


def execute(work, cache, a, name, weight, seed, values, fmt, s1_time, root, targets):
    from hefra.stage1 import scale_bits
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    ctx, m = a.context, a.manifest
    src, = m['interface']['inputs']
    dst, = m['interface']['outputs']
    assert src['scale_bits'] == dst['scale_bits'] == scale_bits(SCALE)
    assert src['keyset'] == dst['keyset'] == 'ks0'
    assert tuple(src['basis']) == ctx.basis_at_level[0] and tuple(dst['basis']) == ctx.basis_at_level[-1]
    assert m['numerical_status'] == m['conditional_status'] == 'Unknown' and not (m['recipes'] or m['imports'])
    with a.module.context:
        assert a.module.operation.verify()
        ops = [v.operation.name for v in a.module.body.operations[0].regions[0].blocks[0].operations]
        assert ops.count('rns.mod_raise') == 2 and ops.count('rns.key_switch_inner') == (2 if weight else 0)
        assert not {'rns.drop_limbs', 'rns.automorphism', 'rns.opaque_call'}.intersection(ops)
    store = work/'params'
    with closing(ckks.CkksClient(ctx, fmt, seed=seed)) as client:
        x = client.encrypt(values, src['basis'], SCALE, nonce=wide.NONCE)
        t = perf_counter()
        ids, mounts = client.provision_evks(m['evks'], cache/'evk', workers=1)
        paths = [Path(mounts['evk', ids[k['key_name']]]) for k in m['evks']]
        provision = perf_counter()-t
        assert len(paths) == len(ids) == (2 if weight else 0)
        t = perf_counter()
        path = compile_stage2_cpu(a.root, work/'cpu.hefra', residue_format=fmt, evk_content_ids=ids,
                                  param_store_dir=store, allow_research=True)
        cpu_compile = perf_counter()-t
        key = sha256(path.read_bytes()).digest()
        t = perf_counter()
        words, _, counters = run_cpu_bundle(path, x, bundle_sha256=key, residue_format=fmt, mounts=mounts,
                                            allowlist=CPU_BUILTINS, param_store_dir=store,
                                            output_words=2*N*len(dst['basis']))
        cpu_call = 1000*(perf_counter()-t)
        assert counters.invocations_completed == 1 and counters.live_allocations == counters.validation_bytes_read == 0
        y = array(x.typecode, words)
        del words
        report = witness(client, ctx, weight, x, y, paths[0] if paths else None)
    row = dict(name=f'{name}_h{weight}_s{seed}_{fmt.split("_")[1]}', suite='b463_sse', scheme=name, weight=weight,
               seed=seed, N=N, context_id=ctx.context_id, stage1_digest=a.root_digest, residue_format=fmt,
               qp_bits=prod(ctx.working_prime_universe+ctx.ordered_P).bit_length(), numerical_status='Unknown',
               conditional_status='Unknown', input_limbs=[2], output_limbs=len(dst['basis']), input_scale_bits=src['scale_bits'],
               output_scale_bits=dst['scale_bits'], evk_bytes=sum(f.stat().st_size for f in paths),
               input_sha256=sha256(x).hexdigest(), cpu_sha256=sha256(y).hexdigest(), diagnosis=report,
               s1_reload_s=s1_time, provision_s=provision, cpu_compile_s=cpu_compile, cpu_call_ms=cpu_call)
    exported = [_export(root, cache, target, a, row, x, y, ids, mounts) for target in targets]
    return row, x, y, paths, exported


def run_pair(work, cache, name, weight, seed, values, root=None, targets=()):
    from hefra.stage1 import verify_rns_artifact
    from hefra.stage1._native_sse import compile_sse_lift
    ctx = wide.context(name)
    t = perf_counter()
    if weight:
        a = compile_sse_lift(work/'lift.s1', context=ctx, scale=SCALE, weight=weight, allow_research=True)
    else:
        a = wide.compile_case(work/'lift.s1', ctx, 'mod_raise')
    a = verify_rns_artifact(a.root, allow_research=True)
    s1_time = perf_counter()-t
    (l, x, y, narrow, left), (r, xx, yy, broad, right) = (
        execute(work/fmt, cache, a, name, weight, seed, values, fmt, s1_time, root, targets) for fmt in wide.WORDS)
    for f, g in zip(narrow, broad, strict=True):
        wide._check_files(f, g)
    assert array('Q', x) == xx and array('Q', y) == yy and l['diagnosis'] == r['diagnosis']
    print(json.dumps(dict(name=l['name'], carry=l['diagnosis']['carry'], over=l['diagnosis']['over'],
                          noise=l['diagnosis']['total'], cpu_equal=True), allow_nan=False), flush=True)
    return [l, r], left+right


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--schemes', choices=wide.SCHEMES, nargs='+', default=wide.SCHEMES)
    parser.add_argument('--weights', nargs='+', type=int, choices=(0, 32, 48, 64), default=[0, 32])
    parser.add_argument('--seeds', nargs='+', type=int, default=[wide.SEED])
    parser.add_argument('--export-dir', type=Path)
    parser.add_argument('--targets', type=Path, nargs='+', default=[])
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--report-json', type=Path)
    args = parser.parse_args()
    if not __debug__ or bool(args.export_dir) != bool(args.targets):
        parser.error('enable assertions and supply --export-dir together with --targets')
    for seq in (args.schemes, args.weights, args.seeds, [t.stem for t in args.targets]):
        if len(seq) != len(set(seq)):
            parser.error('duplicate experiment key')
    root = empty_export_dir(args.export_dir) if args.export_dir else None
    rng = Random(wide.SLOT_SEED)
    values = [complex(rng.uniform(-.5, .5), rng.uniform(-.5, .5)) for _ in range(N//2)]
    rows, exported = [], []
    with tempfile.TemporaryDirectory() as tmp:
        cache = args.cache_dir.resolve() if args.cache_dir else Path(tmp)
        if root and cache.is_relative_to(root):
            parser.error('keep compiler cache outside export')
        for name in args.schemes:
            for seed in args.seeds:
                inputs = {}
                for weight in args.weights:
                    with tempfile.TemporaryDirectory(dir=tmp) as folder:
                        pair, packs = run_pair(Path(folder), cache, name, weight, seed, values, root, args.targets)
                        for r in pair:
                            assert inputs.setdefault(r['residue_format'], r['input_sha256']) == r['input_sha256']
                        rows.extend(pair)
                        exported.extend(packs)
    if args.report_json:
        args.report_json.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
    if root:
        finish_pack(root, dict(version=1, cases=exported))
        for src, dst in [('verify_sse.py', 'verify.py'), ('placement.py', 'placement.py')]:
            shutil.copyfile(Path(__file__).with_name(src), root/dst)


if __name__ == '__main__':
    main()
