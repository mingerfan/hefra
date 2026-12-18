"""B4.5: rotations, transforms and an opt-in experimental full-slot refresh.

Run the Stage 1 graph on CPU first, then optionally publish CUDA HVM1 goldens.
"""
import argparse
from array import array
from contextlib import ExitStack
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
import shutil
import sys
import tempfile
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks._ckks_client import CkksClient
from benchmarks._single_track_driver import CPU_BUILTINS, FORMATS, empty_export_dir, finish_pack, publish_wire

from benchmarks.ckks_bootstrap.parameters import DEGREES, context, layout

FMT = FORMATS['single']
ROTATIONS = ('rotate', 'reuse', 'conjugate', 'bank', 'grouped')
TRANSFORMS = ('c2s', 's2c', 'refresh', 'twice')
REUSE = 8


def steps(n, case):
    """Signed pow5 steps. Both signs of the half-turn denote the same key."""
    if case == 'grouped':
        from benchmarks.ckks_bootstrap.fft import chain_keys
        return chain_keys(n)
    if case != 'bank':
        return ()
    half = n // 4
    return tuple(sign * (1 << k) for k in range(half.bit_length()-1) for sign in (1, -1)) + (half,)


def compile_graph(root, ctx, case, level, profile):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Profile, compile_stage1, verify_rns_artifact
    port = f'!fhe.ct<ctx=@ctx0, keyset=@ks0, level={level}, ncomp=2>'
    bank = steps(ctx.N, case)

    @fhe_func(logN=ctx.N.bit_length()-1, input_types={'x': port}, input_bounds={'x': 1.})
    def graph(x):
        if case == 'conjugate':
            return fhe.conjugate(x)
        if bank:
            # Keep the complete input basis through the switch. Only project
            # the *results*, to bound the sum of HOST_VIEW bytes below 64 MiB.
            ys = [fhe.rotate(x, k) for k in bank]
            return [fhe.mod_drop(y, 0) for y in ys] if level else ys
        for _ in range(REUSE if case == 'reuse' else 1):
            x = fhe.rotate(x, 1)
        return x

    bottom_scale = 2.**layout(ctx.N, profile)[3]
    compile_stage1(graph, root, context=ctx, profile=Profile(bottom_scale=bottom_scale))
    a = verify_rns_artifact(root)
    m = a.manifest
    with a.module.context:
        assert a.module.operation.verify()
        ops = a.module.body.operations[0].regions[0].blocks[0].operations
        switches = sum(v.operation.name == 'rns.key_switch_inner' for v in ops)
    expect = bank or (1,)*(REUSE if case == 'reuse' else 1)
    keys = {('rot', pow(5, k, 2*ctx.N)) for k in expect}
    if case == 'conjugate':
        keys = {('conj', 2*ctx.N-1)}
    assert switches == len(expect) and {(k['kind'], k['galois_elt']) for k in m['evks']} == keys
    assert a.context == ctx and not (m['imports'] or m['research'] or m['recipes'] or m['pt_blobs'] or m['raw_blobs'])
    source, = m['interface']['inputs']
    assert tuple(source['basis']) == ctx.basis_at_level[level]
    assert all(tuple(k['basis']) == ctx.basis_at_level[level] + ctx.ordered_P for k in m['evks'])
    out_level = 0 if bank else level
    for out in m['interface']['outputs']:
        assert tuple(out['basis']) == ctx.basis_at_level[out_level]
        assert all(out[k] == source[k] for k in ('scale_bits', 'keyset', 'ncomp', 'domain'))
    return a, switches


def check_outputs(client, case, values, outputs, ports, scale):
    shifts = steps(client.N, case) or (REUSE if case == 'reuse' else 1,)
    errors = []
    for words, port, k in zip(outputs, ports, shifts, strict=True):
        expected = ([z.conjugate() for z in values] if case == 'conjugate' else values[k:] + values[:k])
        actual = client.decrypt(words, port['basis'], scale)
        err = [abs(x-y) for x, y in zip(actual, expected, strict=True)]
        if not all(math.isfinite(e) and e < 1e-7 for e in err):
            raise ValueError(f'{case}, shift {k}: complex slot error exceeds tolerance')
        errors.append(max(err))
    return errors


def cpu_fixture(work, cache, ctx, case, level, client, values, profile):
    from hefra.stage1 import scale_from_bits
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    start = perf_counter()
    a, switches = compile_graph(work/'model.s1', ctx, case, level, profile)
    s1 = perf_counter()-start
    m = a.manifest
    source, = m['interface']['inputs']
    scale = scale_from_bits(source['scale_bits'])
    t = perf_counter()
    ids, mounts = client.provision_evks(m['evks'], cache/'evk', workers=1)
    key_time = perf_counter()-t
    sizes = {Path(p).stat().st_size for p in mounts.values()}
    key_size = 16*ctx.N*len(ctx.digit_partition)*(len(ctx.working_prime_universe)+len(ctx.ordered_P))
    assert sizes == {key_size} and len(ids) == len(mounts)
    t = perf_counter()
    store = work/'cpu-params'
    bundle = compile_stage2_cpu(a.root, work/'cpu.hefra', residue_format=FMT,
                                evk_content_ids=ids, param_store_dir=store)
    s2 = perf_counter()-t
    x = client.encrypt(values, source['basis'], scale, nonce=level)
    result, _, stats = run_cpu_bundle(bundle, x, bundle_sha256=sha256(bundle.read_bytes()).digest(),
                                      residue_format=FMT, mounts=mounts, allowlist=CPU_BUILTINS, param_store_dir=store)
    assert stats.invocations_completed == 1 and stats.live_allocations == stats.validation_bytes_read == 0
    outputs = result if isinstance(result, tuple) else (result,)
    ports = m['interface']['outputs']
    errors = check_outputs(client, case, values, outputs, ports, scale)
    record = dict(case=case, N=ctx.N, level=level, profile=profile, switches=switches,
                  steps=steps(ctx.N, case) or (() if case == 'conjugate' else (1,)*switches),
                  keys=len(ids), evk_bytes=len(ids)*key_size,
                  input_limbs=[len(source['basis'])], output_limbs=[len(p['basis']) for p in ports],
                  max_abs_error=max(errors), scale_bits=source['scale_bits'], context_id=ctx.context_id,
                  qp_bits=math.prod(ctx.working_prime_universe + ctx.ordered_P).bit_length(),
                  security_profile=ctx.security_profile, numerical_status=m['numerical_status'],
                  s1_reload_s=s1, cpu_compile_s=s2, provision_s=key_time, cpu_call_ms=stats.invocation_wall_ns/1e6)
    print(json.dumps(record), flush=True)
    return a, record, x, outputs, ids, mounts


def placement_args(parser):
    parser.add_argument('--parameter-residency', choices=('streaming', 'resident', 'auto'))
    parser.add_argument('--parameter-budget-bytes', type=int, help='per-device slot capacity limit, not file size')
    parser.add_argument('--num-slots', type=int, help='limit reusable and dedicated parameter slots')


def placement_options(parser, args):
    values = dict(parameter_residency=args.parameter_residency,
                  parameter_budget_bytes=args.parameter_budget_bytes, num_slots=args.num_slots)
    if not args.export_dir and any(v is not None for v in values.values()):
        parser.error('CUDA placement options require --export-dir and --targets')
    for key in ('parameter_budget_bytes', 'num_slots'):
        if values[key] is not None and values[key] < 1:
            parser.error(f'{key} must be positive')
    values['parameter_residency'] = values['parameter_residency'] or 'streaming'
    return values


def export(root, cache, name, target, fixture, *, placement=None):
    from hefra.stage2 import compile_stage2_cuda, inspect_bundle
    a, record, x, outputs, ids, mounts = fixture
    case_dir = root/name/target.stem
    case_dir.mkdir(parents=True)
    store = case_dir/'params'
    case = record['case']
    strategy = case in ('dense', 'chain')
    matrix = record['profile'] == 'keyswitch'
    wide = case in ('s2c_first', 's2c_real')
    fmt = record['residue_format'] if wide else FMT
    if wide:
        suite = 'b465_real' if case == 's2c_real' else 'b464_refresh'
    else:
        suite = ('b462_ks' if matrix else 'b46_strategy' if strategy else 'b45_rotation' if case in ROTATIONS else
                 'b45_evalmod' if case == 'evalmod' else 'b45_fft')
    placement = placement or dict(parameter_residency='streaming')
    start = perf_counter()
    bundle = compile_stage2_cuda(a.root, case_dir/'model.hefra', hw_query=target, residue_format=fmt,
                                 evk_content_ids=ids, param_store_dir=store, async_queues=True,
                                 allow_research=strategy or matrix or wide,
                                 encode_route='coeff' if case == 'evalmod' else 'auto', cache_dir=cache/'cubins',
                                 **placement)
    compile_s = perf_counter()-start
    plan, = inspect_bundle(bundle)['plans'].values()
    status = {'Verified': 'Proven Safe', 'Unknown': 'Unknown'}[record['numerical_status']]
    assert plan['vm_format'] == 'HVM1' and plan['metadata']['numerical_status'] == status
    scopes = {p['scope'] for p in plan['param_index']['entries']}
    assert scopes == ({'evk'} if case in ROTATIONS or matrix and not record['pt_bytes'] else {'evk', 'raw'})
    row = publish_wire(root, bundle, store, mounts, fmt)
    row.update(record, suite=suite,
               name=f'{name}_{target.stem}', residue_format=fmt, placement=placement, cuda_compile_s=compile_s,
               stage1_digest=a.root_digest, input_scale_bits=a.manifest['interface']['inputs'][0]['scale_bits'],
               output_scale_bits=[p['scale_bits'] for p in a.manifest['interface']['outputs']],
               collective_groups=plan['collective_groups'], target=target.stem)

    def save(label, words):
        path = root/name/(label+'.bin')
        data = array('I' if fmt == 'canonical_u32_le' else 'Q', words)
        digest = sha256(data).hexdigest()
        if not path.exists():
            path.write_bytes(data)
        return dict(path=str(path.relative_to(root)), sha256=digest)

    row['input'] = save('input', x)
    row['expected'] = [save(f'cpu-{i}', y) for i, y in enumerate(outputs)]
    return row


def publish(root, rows):
    finish_pack(root, dict(version=1, cases=rows))
    for filename in ('verify.py', 'placement.py', 'verify_sse.py'):
        shutil.copyfile(Path(__file__).with_name(filename), root/filename)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, choices=DEGREES, nargs='+', default=[65536])
    parser.add_argument('--cases', nargs='+', choices=ROTATIONS+TRANSFORMS, default=['rotate'])
    parser.add_argument('--profile', choices=('rotation', 'candidate'), default='rotation',
                        help='rotation-only comparison or proposed N=65536 refresh prime ladder')
    parser.add_argument('--level', type=int, help='rotation input level (default: full Q)')
    parser.add_argument('--cache-dir', type=Path, help='trusted EVK and cubin cache')
    parser.add_argument('--export-dir', type=Path, help='empty destination for standalone CUDA verification')
    parser.add_argument('--targets', type=Path, nargs='+', help='one or more hardware TOMLs for export')
    placement_args(parser)
    args = parser.parse_args(argv)
    placement = placement_options(parser, args)
    if not __debug__:
        parser.error('checks require enabled assertions; do not use -O')
    if bool(args.export_dir) != bool(args.targets):
        parser.error('specify both --export-dir and --targets, or neither')
    if args.profile == 'candidate' and 32768 in args.n:
        parser.error('candidate Q||P exceeds the N=32768 security budget')
    if set(TRANSFORMS).intersection(args.cases) and (args.profile != 'candidate' or args.level is not None):
        parser.error('transform and refresh probes require --profile candidate and fixed levels (omit --level)')
    if args.level is not None and not all(0 <= args.level < len(layout(n, args.profile)[0]) for n in args.n):
        parser.error('requested level is outside the selected Q ladder')
    for items in (args.n, args.cases, [t.stem for t in args.targets or ()]):
        if len(items) != len(set(items)):
            parser.error('duplicate degree, case or target name')
    root = empty_export_dir(args.export_dir) if args.export_dir else None
    rows = []
    with ExitStack() as stack:
        work = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        cache = args.cache_dir.resolve() if args.cache_dir else work
        if root and cache.is_relative_to(root):
            parser.error('keep the compiler cache outside the export directory')
        for n in args.n:
            ctx = context(n, args.profile)
            level = len(ctx.basis_at_level)-1 if args.level is None else args.level
            client = CkksClient(ctx, FMT, seed=17)
            stack.callback(client.close)
            rng = Random(41)
            values = [complex(rng.uniform(-.5, .5), rng.uniform(-.5, .5)) for _ in range(n//2)]
            for case in args.cases:
                if case in TRANSFORMS:
                    from benchmarks.ckks_bootstrap.encrypted_fft import run
                    with tempfile.TemporaryDirectory(dir=work) as tmp:
                        rows.extend(run(Path(tmp), cache, case, root, args.targets, placement=placement))
                    continue
                name = f'n{n}_l{level}_{case}'
                fixture = cpu_fixture(work/name, cache, ctx, case, level, client, values, args.profile)
                if root:
                    rows.extend(export(root, cache, name, t, fixture, placement=placement) for t in args.targets)
                del fixture
    if root:
        publish(root, rows)


if __name__ == '__main__':
    main()
