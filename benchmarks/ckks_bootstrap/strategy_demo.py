"""Compare two full-slot refresh strategies: hefra benchmarks/ckks_bootstrap/strategy_demo.py

CPU first; optionally export checked CUDA fixtures. This tiny ring is not secure.
"""
import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
from itertools import islice
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks._ckks_client import CkksClient
from benchmarks._single_track_driver import CPU_BUILTINS, FORMATS, empty_export_dir
from benchmarks.ckks_bootstrap.run import export, placement_args, placement_options, publish

N = 8
SCALE = 2.**49
FMT = FORMATS['single']
VALUES = (.125+.25j, -.25+.125j, .375-.0625j, -.5-.125j)


def toy_context():
    from hefra.stage1 import CryptoContext
    from hefra.stage1._native_data import _is_prime

    def primes(bits, count):
        candidates = range((1 << bits)-2*N+1, 1 << (bits-1), -2*N)
        return tuple(islice(filter(_is_prime, candidates), count))

    # The N=8 dense circuit consumes 18 levels, leaving two for its caller.
    q = primes(58, 1) + primes(49, 18+2)
    levels = tuple(q[:i+1] for i in range(len(q)))
    digits = tuple(q[i:i+2] for i in range(0, len(q), 2))
    return CryptoContext(N, q, primes(59, 2), levels, digits,
                         catalog='single', security_profile='test-only-ternary')


def run(work, ctx, graph, client, x, strategy, steps):
    from hefra.stage1 import Profile, Stage1Error, compile_stage1, scale_from_bits, verify_rns_artifact
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle

    root = work/'refresh.s1'
    options = dict(context=ctx, profile=Profile(bottom_scale=SCALE), cache_dir=work/'cache')
    compile_stage1(graph, root, bootstrap_passes=[strategy], allow_research=True, **options)
    if strategy.startswith('bench-'):
        try:
            verify_rns_artifact(root)
        except Stage1Error as exc:
            assert 'research opt-in' in str(exc)
        else:
            raise AssertionError('external bootstrap plan loaded without research authorization')
        direct = compile_stage1(graph, work/'direct.s1', bootstrap_passes=[strategy+'{chain=false}'],
                                allow_research=True, **options)
        assert not direct.cache_hit and len({k['key_name'] for k in direct.manifest['evks']}) == 5
        hit = compile_stage1(graph, work/'hit.s1', bootstrap_passes=[strategy], allow_research=True, **options)
        assert hit.cache_hit and hit.root_digest != direct.root_digest
    artifact = verify_rns_artifact(root, allow_research=True)
    m = artifact.manifest
    assert m['numerical_status'] == m['conditional_status'] == 'Unknown' and not m['imports']
    src, = m['interface']['inputs']
    out, = m['interface']['outputs']
    assert tuple(src['basis']) == ctx.basis_at_level[0] and scale_from_bits(src['scale_bits']) == SCALE
    assert tuple(out['basis']) == ctx.basis_at_level[2]

    # Inspect the inlined RNS graph, not the requested pass name or recipe ID.
    rotations = {pow(5, k, 2*N) for k in steps}
    with artifact.module.context:
        assert artifact.module.operation.verify()
        fn, = artifact.module.body.operations
        ops = [v.operation for v in fn.regions[0].blocks[0].operations]
        counts = Counter(op.name for op in ops)
        assert all(name.startswith('rns.') or name == 'func.return' for name in counts)
        assert counts['rns.mod_raise'] == 2
        elements = {int(op.attributes['galois_elt']) for op in ops if op.name == 'rns.automorphism'}
        assert elements == rotations | {2*N-1}  # conjugation
        switches = counts['rns.key_switch_inner']
        assert switches == len(m['evks'])

    # Multiple switch sites and levels may share a single mounted key.
    keys = {(k['kind'], k['galois_elt']) for k in m['evks']}
    assert keys == {('rot', g) for g in rotations} | {('relin', None), ('conj', 2*N-1)}
    ids, mounts = client.provision_evks(m['evks'], work/'evk', workers=1)
    assert len(ids) == len(keys)
    store = work/'params'
    bundle = compile_stage2_cpu(root, work/'refresh.hefra', residue_format=FMT, evk_content_ids=ids,
                                param_store_dir=store, allow_research=True)
    words, _, stats = run_cpu_bundle(bundle, x, bundle_sha256=sha256(bundle.read_bytes()).digest(),
                                     residue_format=FMT, allowlist=CPU_BUILTINS, mounts=mounts,
                                     param_store_dir=store, output_words=2*N*len(out['basis']), allow_research=True)
    assert stats.invocations_completed == 1 and stats.live_allocations == 0
    actual = client.decrypt(words, out['basis'], scale_from_bits(out['scale_bits']))
    errors = [abs(a-b) for a, b in zip(actual, VALUES, strict=True)]
    assert all(e < 1e-5 for e in errors), (strategy, errors)
    print(json.dumps(dict(strategy=strategy, switches=switches, keys=len(ids), rotation_elements=sorted(rotations),
                          max_abs_error=max(errors), numerical_status=m['numerical_status'])))
    record = dict(case='chain' if len(ids) == 3 else 'dense', N=N, level=0, level_out=2, switches=switches,
                  keys=len(ids), evk_bytes=sum(Path(p).stat().st_size for p in mounts.values()),
                  input_limbs=[1], output_limbs=[3], max_abs_error=max(errors), context_id=ctx.context_id,
                  profile='strategy', qp_bits=math.prod(ctx.working_prime_universe+ctx.ordered_P).bit_length(),
                  security_profile=ctx.security_profile, numerical_status=m['numerical_status'],
                  pt_bytes=sum(p['byte_len'] for p in m['pt_blobs']))
    return artifact, record, x, (words,), ids, mounts


def main():
    from hefra.bench import ckks_bootstrap
    from hefra.dsl import fhe, fhe_func

    if not __debug__:
        raise SystemExit('checks require enabled assertions; do not use -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--targets', type=Path, nargs='+')
    parser.add_argument('--export-dir', type=Path)
    placement_args(parser)
    args = parser.parse_args()
    placement = placement_options(parser, args)
    if bool(args.targets) != bool(args.export_dir):
        parser.error('specify both --export-dir and --targets, or neither')
    root = empty_export_dir(args.export_dir) if args.export_dir else None
    ckks_bootstrap.register_passes()
    port = '!fhe.ct<ctx=@ctx0, keyset=@ks0, level=0, ncomp=2>'

    @fhe_func(logN=3, input_types={'x': port}, input_bounds={'x': 1.})
    def refresh(x):
        return fhe.bootstrap(x)

    ctx = toy_context()
    with TemporaryDirectory() as tmp, closing(CkksClient(ctx, FMT, seed=17)) as client:
        x = client.encrypt(VALUES, ctx.basis_at_level[0], SCALE)
        dense = run(Path(tmp)/'dense', ctx, refresh, client, x, 'hefra-bootstrap-dense', (1, 2, 3))
        chain = run(Path(tmp)/'chain', ctx, refresh, client, x, 'bench-ckks-bootstrap-chain', (1,))
        assert dense[1]['switches'] == chain[1]['switches'] == 43
        if root:
            publish(root, [export(root, Path(tmp), fixture[1]['case'], target, fixture, placement=placement)
                           for fixture in (dense, chain) for target in args.targets])


if __name__ == '__main__':
    main()
