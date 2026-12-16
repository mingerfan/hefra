"""Full-slot refresh, continuation and standalone CPU/CUDA HVM1 goldens."""
from hashlib import sha256
import os

import pytest

from oracle import bootstrap, ckks
from test_bootstrap_oracle import SCALE, toy_context
from test_m0_golden import BUILTINS, U64, _evk_blob, _flatten
from test_stage1_native import _evaluate, _exact, _ops, _reload

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
CASES = ((8, 13), (16, 37))


def _context(oracle):
    from hefra.stage1 import CryptoContext
    return CryptoContext(oracle.N, oracle.working_prime_universe, oracle.ordered_P, oracle.basis_at_level,
                         oracle.digit_partition, 'single', 'test-only-ternary')


def _compile(root, oracle):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import BootstrapProfile, Profile, compile_stage1
    n = oracle.N
    ctx = _context(oracle)

    @fhe_func(logN=n.bit_length()-1, input_bounds={'x': 1.})
    def graph(x: fhe.Ciphertext):
        y = fhe.bootstrap(x, target_level=2)
        w = y**4
        if n == 8:
            return y, w, fhe.bootstrap(w, target_level=1)
        return y, w

    with pytest.warns(UserWarning, match='Unknown'):
        compile_stage1(graph, root, context=ctx, profile=Profile(bottom_scale=SCALE),
                       bootstrap_profile=BootstrapProfile(slots=n//2))
    artifact = _reload(root)
    m = artifact.manifest
    assert m['numerical_status'] == 'Unknown' and m['imports'] == [] and not m['research']
    sites = 2 if n == 8 else 1
    assert m['pt_blobs'] and not m['raw_blobs'] and not m['custom_contracts']
    assert len(_ops(artifact.module, 'rns.mod_raise')) == 2*sites
    assert m['recipes'] == [BootstrapProfile(slots=n//2).fingerprint()]*sites
    assert m['conditional_status'] == 'Unknown'
    face = m['interface']
    assert all(v['keyset'] == face['inputs'][0]['keyset'] for v in (*face['outputs'], *m['evks']))
    return artifact


def _check_cpu(root, artifact, x, evks, expected):
    from hefra.stage2 import compile_stage2_cpu, inspect_bundle, run_cpu_bundle
    # Mount one full key per logical name, independent of the switch levels.
    ids, mounts = {}, {}
    for name, key in evks.items():
        data = _evk_blob(key, U64)
        ids[name] = digest = sha256(data).hexdigest()
        path = root/f'{digest}.bin'
        path.write_bytes(data)
        mounts['evk', digest] = path
    store = root/'params'
    bundle = compile_stage2_cpu(artifact.root, root/'refresh.hefra', residue_format=U64,
                                param_store_dir=store, evk_content_ids=ids)
    plan, = inspect_bundle(bundle)['plans'].values()
    assert (plan['vm_format'], plan['metadata']['numerical_status']) == ('HVM1', 'Unknown')
    assert {e['scope'] for e in plan['param_index']['entries']} == {'evk', 'pt'}
    results, _, stats = run_cpu_bundle(bundle, _flatten(x.components), allowlist=BUILTINS, residue_format=U64,
                                       bundle_sha256=sha256(bundle.read_bytes()).digest(),
                                       param_store_dir=store, mounts=mounts)
    assert stats.invocations_completed == 1 and stats.live_allocations == 0
    assert results == tuple(_flatten(ct.components) for ct in expected)
    return results, ids, mounts


def _fixture(tmp_path, n, seed):
    ctx = toy_context(n, remaining=2)
    artifact = _compile(tmp_path/'refresh.s1', ctx)
    sk = ckks.keygen(ctx, seed)
    values = [(-1)**j*(j+1)/n + 1j*(2-j)/n for j in range(n//2)]
    x = ckks.encrypt(values, ctx.basis_at_level[0], SCALE, sk, ctx, seed+1)
    relin = ckks.evk_gen_relin(sk, ctx, seed+2)
    conj = ckks.evk_gen_conj(sk, ctx, seed+3)
    rotations = {k: ckks.evk_gen_rot(k, sk, ctx, seed+3+k) for k in range(1, n//2)}
    y = bootstrap.refresh(x, relin=relin, conj=conj, rotations=rotations)
    z = ckks.rescale_next(ckks.relin(ckks.mul(y, y), relin))
    w = ckks.rescale_next(ckks.relin(ckks.mul(z, z), relin))

    keys = {(k.kind, k.galois_elt): k for k in (relin, conj, *rotations.values())}
    evks = {r['key_name']: keys[r['kind'], r['galois_elt']] for r in artifact.manifest['evks']}
    assert len(evks) == len(keys)
    expected = [y, w]
    if n == 8:
        assert w.scale != SCALE  # The next refresh must not reset the actual scale.
        again = bootstrap.refresh(w, relin=relin, conj=conj, rotations=rotations)
        expected.append(ckks.mod_drop(again, ctx.basis_at_level[1]))
    for i, (got, want) in enumerate(zip(_evaluate(artifact, [x], evks), expected, strict=True)):
        power = 4 if i else 1
        _exact(got, want)
        assert ckks.decrypt(got, sk, ctx) == pytest.approx([v**power for v in values], rel=0, abs=1e-5)
    results, ids, mounts = _check_cpu(tmp_path, artifact, x, evks, expected)
    return artifact, x, expected, results, ids, mounts


@pytest.mark.parametrize('n,seed', CASES, ids=['rns-cpu-n8', 'rns-cpu-n16'])
def test_refresh_and_continue(tmp_path, n, seed):
    _fixture(tmp_path, n, seed)


def _live_switches(artifact):
    """Capture logical digit work after CSE, before any hardware placement."""
    from collections import Counter
    from hefra.mlir import inspect_type, ir
    from hefra.stage2._native_params import ParamPlanner
    from hefra.stage2._native_simplify import simplify_rns

    # Simplify only our in-memory copy. Each target reloads the original .s1.
    module = artifact.module
    with module.context, ir.Location.unknown():
        simplify_rns(module, ParamPlanner(artifact, 8, 'auto', None))
        live = []
        for op in _ops(module, 'rns.key_switch_inner'):
            key = inspect_type(op.operands[-1].type)
            live.append((len(key['basis']), tuple(key['active_digits'])))
    ks = artifact.manifest['keyswitch']
    special = len(artifact.context.ordered_P)
    planned = Counter((len(site['requirement']['working_basis']) + special, tuple(site['active_digit_ids']))
                      for site in (ks['sites'][i] for i in ks['inner_sites']))
    assert live and Counter(live) <= planned
    return live


def _export(args):
    """Send only HVM1, mounted public parameters and ciphertext vectors."""
    from pathlib import Path
    import sys
    import tempfile
    from test_m1_gpu_golden import _words
    from test_m2_multigpu_golden import ROOT, _m2_expected, _m2_variant
    from test_stage2_multigpu import _verify as verify_bundle
    if not __debug__:
        raise RuntimeError('golden export requires enabled assertions; do not use -O')
    sys.path.insert(0, str(ROOT))
    from benchmarks._single_track_driver import empty_export_dir, finish_pack
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    root = empty_export_dir(args.export)
    cases = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for n, seed in ([(n, None) for n in args.radix2] if args.radix2 else CASES):
            src = work/f'n{n}'

            def save(name, words):
                path = root/f'n{n}.{name}.bin'
                path.write_bytes(_words(U64, words))
                return path.name

            if args.radix2:
                from test_bootstrap_fft import _large
                artifact, words, results, ids, mounts = _large(src, n, again=args.twice)
                # These are checked CPU ciphertexts, NOT a second integer oracle.
                row = dict(suite='bootstrap_fft', refreshes=2 if args.twice else 1,
                           cpu_sha256=[sha256(_words(U64, v)).hexdigest() for v in results])
            else:
                artifact, x, expected, results, ids, mounts = _fixture(src, n, seed)
                words = _flatten(x.components)
                row = dict(suite='bootstrap', expected=[save(f'oracle.{i}', _flatten(y.components))
                                                        for i, y in enumerate(expected)])
            face = artifact.manifest['interface']
            row.update(N=n, residue_format=U64, input_limbs=[len(face['inputs'][0]['basis'])],
                       inputs=[save('input', words)], output_limbs=[len(y['basis']) for y in face['outputs']],
                       cpu_expected=[save(f'cpu.{i}', v) for i, v in enumerate(results)])
            fixture = artifact.root, dict(residue_format=U64, evk_content_ids=ids), mounts, row
            switches = _live_switches(artifact)
            for ranks in args.ranks:
                for transport in ((None,) if ranks == 1 else ('p2p', 'host_staged')):
                    name = f'boot_n{n}_{ranks}x_{transport or "local"}'
                    case = _m2_variant(root, work, args, fixture, args.target_sm, ranks, transport, name,
                                       bootstrap_switches=switches)
                    verify_bundle((root/case['bundle']).read_bytes(), U64)
                    _m2_expected(root, case)
                    cases.append(case)
    finish_pack(root, dict(version=1, cases=cases, target_sm=args.target_sm))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=_export.__doc__)
    parser.add_argument('--export', required=True)
    parser.add_argument('--target-sm', required=True, type=int, choices=(70, 80))
    parser.add_argument('--ranks', required=True, nargs='+', type=int, choices=(1, 2, 3, 4, 8))
    parser.add_argument('--radix2', type=int, nargs='+', choices=(1024, 4096),
                        help='export large FFT fixtures instead of the small dense integer goldens')
    parser.add_argument('--twice', action='store_true', help='also refresh the fourth power in each --radix2 graph')
    parser.set_defaults(cache_dir=None, no_fuse=False)
    args = parser.parse_args()
    if args.twice and not args.radix2:
        parser.error('--twice requires --radix2')
    _export(args)
