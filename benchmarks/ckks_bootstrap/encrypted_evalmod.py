"""Isolated N=65536 encrypted EvalMod probe, not a full bootstrap.

Encrypt normalized real phases, evaluate cos and sin on separate ciphertexts
and return both results. The input stands in for ONE CoeffToSlot output.
No secret, carries or expected values are supplied to the evaluator.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks._ckks_client import CkksClient
from benchmarks._single_track_driver import CPU_BUILTINS, FORMATS, empty_export_dir
from benchmarks.ckks_bootstrap.evalmod import coefficients
from benchmarks.ckks_bootstrap.parameters import context
from benchmarks.ckks_bootstrap.run import export, placement_args, placement_options, publish

N = 65536
K = (N+1)/2
ROUNDS = 13
ENTRY = 24  # three C2S levels below the top
DEPTH = 6+ROUNDS
SCALE = 2.**59
FMT = FORMATS['single']


def compile_probe(root, ctx):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Profile, compile_stage1, scale_from_bits, verify_rns_artifact
    c = coefficients(2*math.pi*K/(1 << ROUNDS))
    # Choose the real multipliers' PT scales to match the shared T_(2^k)
    # path exactly. Every rescale still executes in the native FHE graph.
    scales = [SCALE]
    for i in range(DEPTH):
        scales.append((scales[-1]*scales[-1])/ctx.divisor(ENTRY-i))
    port = f'!fhe.ct<ctx=@ctx0, keyset=@ks0, level={ENTRY}, ncomp=2, scale={SCALE:.17e} : f64>'

    @fhe_func(logN=16, input_types={'t': port}, input_bounds={'t': (-1., 1.)})
    def graph(t):
        def product(x, y):
            return fhe.relin(fhe.mul(x, y))

        def twice(x):
            return fhe.add(x, x)

        # Store 2*T_m. The recurrence (2*T_m)^2 - 2 avoids doubling
        # relinearization and rescale noise along the shared power tree.
        powers = {1: twice(t)}
        for m in (2, 4, 8, 16, 32):
            x = powers[m//2]
            powers[m] = fhe.sub_plain(fhe.rescale_next(product(x, x)), 2.)

        def tree(a):
            if len(a) == 2:
                y = fhe.mul_plain(t, fhe.encode(float(a[1]), scale=scales[0]))
                return fhe.add_plain(fhe.rescale_next(y), float(a[0]))
            m = len(a)//2
            low, high = a[:m].copy(), a[m:].copy()
            low[1:] -= high[:0:-1]
            high[0] *= .5  # the other high coefficients already multiply 2*T_m
            # Multiply the low branch by an encoded one at the same scale as
            # T_m. Both terms now share a single rescale, not a retag or drop.
            left = fhe.mul_plain(tree(low), fhe.encode(1., scale=scales[m.bit_length()-1]))
            right = product(tree(high), powers[m])
            return fhe.rescale_next(fhe.add(left, right))

        real, imag = tree(c.real), tree(c.imag)
        for _ in range(ROUNDS):
            diff = fhe.sub(product(real, real), product(imag, imag))
            cross = product(real, imag)
            real, imag = fhe.rescale_next(diff), twice(fhe.rescale_next(cross))
        return real, imag

    compile_stage1(graph, root, context=ctx, profile=Profile(bottom_scale=2.**50, drift_band=9.1))
    a = verify_rns_artifact(root)
    m = a.manifest
    with a.module.context:
        assert a.module.operation.verify()
        ops = [op.operation.name for op in a.module.body.operations[0].regions[0].blocks[0].operations]
        assert not {'rns.drop_limbs', 'rns.mod_raise', 'rns.opaque_call'}.intersection(ops)
        assert ops.count('rns.key_switch_inner') == len(m['evks']) == 5 + 2*31 + 3*ROUNDS
    assert not m['imports'] and not m['recipes'] and not m['research']
    assert m['numerical_status'] == m['conditional_status'] == 'Unknown'
    assert {k['kind'] for k in m['evks']} == {'relin'}
    source, = m['interface']['inputs']
    assert tuple(source['basis']) == ctx.basis_at_level[ENTRY] and scale_from_bits(source['scale_bits']) == SCALE
    assert len(m['interface']['outputs']) == 2
    for port in m['interface']['outputs']:
        assert tuple(port['basis']) == ctx.basis_at_level[ENTRY-DEPTH]
        assert scale_from_bits(port['scale_bits']) == scales[-1]
    return a


def run(work, cache, root=None, targets=(), *, placement=None):
    from hefra.stage1 import scale_from_bits
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    ctx = context(N, 'candidate')
    a = compile_probe(work/'evalmod.s1', ctx)
    m = a.manifest
    client = CkksClient(ctx, FMT, seed=17)
    try:
        ids, mounts = client.provision_evks(m['evks'], cache/'evk', workers=1)
        store = work/'params'
        bundle = compile_stage2_cpu(a.root, work/'evalmod.hefra', residue_format=FMT, encode_route='coeff',
                                    evk_content_ids=ids, param_store_dir=store)
        rng = np.random.default_rng(41)
        carries = rng.integers(-N//2, N//2+1, N//2)
        offsets = rng.uniform(-1., 1., N//2)
        carries[:5], offsets[:5] = [-N//2, N//2, 0, 1, -1], [-1., 1., 0., .125, -.125]
        ratio = ctx.working_prime_universe[0]/2.**50
        phase = (carries+offsets/ratio)/K
        x = client.encrypt(phase, ctx.basis_at_level[ENTRY], SCALE, nonce=73)
        results, _, stats = run_cpu_bundle(bundle, x, bundle_sha256=sha256(bundle.read_bytes()).digest(),
                                          residue_format=FMT, mounts=mounts, allowlist=CPU_BUILTINS,
                                          param_store_dir=store)
        assert stats.invocations_completed == 1 and stats.live_allocations == stats.validation_bytes_read == 0
        assert len(ids) == len(mounts) == 1
        real, imag = [np.asarray(client.decrypt(words, p['basis'], scale_from_bits(p['scale_bits'])))
                      for words, p in zip(results, m['interface']['outputs'], strict=True)]
        want = 2*math.pi*offsets/ratio
        trig = float(np.maximum(np.max(np.abs(real-np.cos(want))), np.max(np.abs(imag-np.sin(want)))))
        per_slot = np.abs(imag*(ratio/(2*math.pi))-offsets)
        error = float(np.max(per_slot))
        record = dict(case='evalmod', profile='candidate', N=N, level=ENTRY, level_out=ENTRY-DEPTH,
                      input_limbs=[ENTRY+1], output_limbs=[ENTRY-DEPTH+1]*2, numerical_status=m['numerical_status'],
                      security_profile=ctx.security_profile, context_id=ctx.context_id,
                      qp_bits=math.prod(ctx.working_prime_universe + ctx.ordered_P).bit_length(),
                      keys=len(ids), evk_bytes=sum(Path(p).stat().st_size for p in mounts.values()),
                      switches=len(m['evks']), max_abs_error=trig, max_coefficient_error=error,
                      rms=float(np.sqrt(np.mean(per_slot**2))), cpu_call_ms=stats.invocation_wall_ns/1e6)
        print(json.dumps(record, allow_nan=False), flush=True)
        if not (error < 1e-5 and trig < 1e-7):
            raise ValueError('isolated encrypted EvalMod exceeds the sample tolerance')
        if root:
            fixture = a, record, x, results, ids, mounts
            publish(root, [export(root, cache, 'n65536_evalmod', t, fixture, placement=placement) for t in targets])
    finally:
        client.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--export-dir', type=Path)
    parser.add_argument('--targets', type=Path, nargs='+')
    placement_args(parser)
    args = parser.parse_args()
    placement = placement_options(parser, args)
    if not __debug__:
        parser.error('checks require enabled assertions')
    if bool(args.export_dir) != bool(args.targets):
        parser.error('specify --export-dir and --targets together')
    if args.targets and len({t.stem for t in args.targets}) != len(args.targets):
        parser.error('duplicate target name')
    with tempfile.TemporaryDirectory() as temp:
        root = empty_export_dir(args.export_dir) if args.export_dir else None
        run(Path(temp), args.cache_dir or Path(temp), root, args.targets, placement=placement)
