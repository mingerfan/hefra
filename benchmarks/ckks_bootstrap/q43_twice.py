"""One u32 CPU invocation: real Q43 refresh, half-gain at a drifting scale, refresh again."""
import argparse
from array import array
from contextlib import closing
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
from benchmarks._single_track_driver import CPU_BUILTINS
from benchmarks.ckks_bootstrap import q34, wide


def compile_graph(work, *, d3=False):
    from hefra.bench import ckks_bootstrap
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import compile_stage1, scale_bits, verify_rns_artifact
    ckks_bootstrap.register_passes()
    ctx = wide.context('q43p11')
    ty = f'!fhe.ct<ctx=@ctx0, keyset=@ks0, level=3, ncomp=2, scale={q34.SCALE:.17e}:f64>'
    # Deliberately perturb the *encoded* PT scale. Its actual rounded product
    # and rescale, not an annotation, define the second bootstrap input.
    divisor = ctx.divisor(21)
    pt_scale = math.nextafter(divisor, 0.)

    @fhe_func(logN=16, input_types={'x': ty}, input_bounds={'x': 1.})
    def graph(x):
        y = fhe.bootstrap(x, real_projection=True)
        z = fhe.rescale_next(fhe.mul_plain(y, fhe.encode(.5, scale=pt_scale)))
        z = fhe.mod_drop(z, target_level=3)
        return y, z, fhe.bootstrap(z, target_level=21, real_projection=True)

    options = {}
    if d3:
        from benchmarks.ckks_bootstrap.c2s_layer0_double_region import TripleDouble
        options['region_candidates'] = [TripleDouble()]
    a = compile_stage1(graph, work/'twice.s1', context=ctx, allow_research=True,
                       bootstrap_passes=['bench-ckks-bootstrap-s2c-real'], **options)
    digest = a.root_digest
    a = verify_rns_artifact(a.root, allow_research=True)
    assert a.root_digest == digest and ('regions' in a.manifest) == d3
    with a.module.context:
        assert a.module.operation.verify()
    m = a.manifest
    assert m['numerical_status'] == m['conditional_status'] == 'Unknown' and not m['imports']
    first, second = m['bootstrap']['plans']
    assert first['real_projection'] and second['real_projection'] and first['site_id'] != second['site_id']
    ports = m['interface']['outputs']
    bits = [p['scale_bits'] for p in ports]
    assert [len(p['basis']) for p in ports] == [24, 6, 24]
    assert bits[0] == bits[2] == first['input_scale_bits'] == scale_bits(q34.SCALE)
    assert bits[1] == second['input_scale_bits'] == scale_bits(q34.SCALE*pt_scale/divisor) != bits[0]
    cross = [v['key_name'] for v in m['evks'] if v['kind'] == 'cross']
    assert bits[1] == '426fffffffffffff'
    assert len(m['evks']) == (166 if d3 else 204) and cross == ['ks0.cross.boot_sparse_h32.p2.w2', 'boot_sparse_h32.cross.ks0']*2
    return a


def run(work, cache):
    from hefra.stage1 import scale_from_bits
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    a = compile_graph(work)
    ctx, m = a.context, a.manifest
    src, = m['interface']['inputs']
    ports = m['interface']['outputs']
    bits = [p['scale_bits'] for p in ports]
    fmt = 'canonical_u32_le'
    with closing(CkksClient(ctx, fmt, seed=17)) as client:
        ids, mounts = client.provision_evks(m['evks'], cache/'evk', workers=1)
        assert len(ids) == 12
        store = work/'params'
        bundle = compile_stage2_cpu(a.root, work/'cpu.hefra', residue_format=fmt, evk_content_ids=ids,
                                    param_store_dir=store, allow_research=True)
        v = q34.samples(41, 'real')
        x = client.encrypt(v, src['basis'], q34.SCALE, nonce=43)
        results, _, stats = run_cpu_bundle(bundle, x, bundle_sha256=sha256(bundle.read_bytes()).digest(),
                                            residue_format=fmt, mounts=mounts, allowlist=CPU_BUILTINS,
                                            param_store_dir=store, output_words=[2*ctx.N*len(p['basis']) for p in ports])
        assert stats.invocations_completed == 1 and stats.live_allocations == stats.validation_bytes_read == 0
        errors = []
        for p, y, expected in zip(ports, results, (v, .5*v, .5*v), strict=True):
            actual = client.decrypt(array('I', y), p['basis'], scale_from_bits(p['scale_bits']))
            errors.append(float(np.max(abs(np.asarray(actual)-expected))))
        if not all(e < 1e-3 for e in errors):
            raise ValueError(f'two-site sample errors: {errors}')
    return dict(stage1_digest=a.root_digest, keys=len(ids), switches=len(m['evks']), output_scale_bits=bits,
                max_abs_errors=errors, cpu_call_ms=stats.invocation_wall_ns/1e6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error('enable assertions')
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(run(Path(tmp), args.cache_dir or Path(tmp)), allow_nan=False))


if __name__ == '__main__':
    main()
