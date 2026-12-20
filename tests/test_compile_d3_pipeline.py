"""A mixed D3 handoff: real DSL masks, two sites, QP + ordinary PT and compact coefficients."""
from dataclasses import replace
from hashlib import sha256
import os

import pytest

from hefra.cache import ContentStore
from test_s2c_real import _ctx


@pytest.mark.skipif(os.getenv('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
def test_d3_literal_and_parameter_order(tmp_path, monkeypatch):
    from benchmarks.resnet20_native.c2s import TripleDouble
    from benchmarks.resnet20_native.packing import Map
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import NumericWarning, compile_stage1, verify_rns_artifact
    from hefra.stage2 import compile_stage2_cpu, _native_params as params

    ctx = replace(_ctx(), N=512, security_profile='test-only-ternary')
    # Different logical literals share bytes across the two groups. One
    # diagonal rounds to zero; its physical mount must not shift later IDs.
    groups = {g: {b: [(b, (g+b)/4096)] for b in range(34)} for g in (0, 64)}
    groups[0][0] = [(0, 1.e-20)]
    groups[64][1] = groups[0][1]
    linear = Map(256, (), groups)

    @fhe_func(logN=9, input_bounds={'x': .25}, input_types={
        'x': '!fhe.ct<ctx=@ctx0, keyset=@ks0, level=3, ncomp=2, scale=1.099511627776e12:f64>'})
    def model(x):
        y = fhe.bootstrap(x, real_projection=True, target_level=21)
        z = linear.apply(y, 24, fhe)
        return fhe.bootstrap(fhe.mod_drop(z, target_level=3), real_projection=True, target_level=21)

    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    monkeypatch.setattr(params, '_CUDA_SPOOL_BYTES', 1)
    baseline = None
    for jobs, pack in [('1', 'off'), ('4', '1')]:
        monkeypatch.setenv('HEFRA_JOBS', jobs)
        monkeypatch.setenv('HEFRA_PACK_THRESHOLD', pack)
        root = tmp_path/jobs
        with pytest.warns(NumericWarning, match='Unknown'):
            a = compile_stage1(model, root/'model.s1', context=ctx, allow_research=True,
                               region_candidates=[TripleDouble()])
        b = verify_rns_artifact(a.root, allow_research=True)
        assert b.module.operation.verify() and b.root_digest == a.root_digest
        assert len(b.manifest['bootstrap']['plans']) == 2 and len(b.manifest['regions']['definitions']) == 3
        if pack != 'off':
            for scope in ('raw', 'pt'):
                store = ContentStore(b.root/scope)
                assert store.packed_ranges()
                store.verify_all_shards(workers=2)
        # The test checks the compiler, not inference. The same mock content
        # identities must be requested in either physical representation.
        requests = []

        def provider(request):
            names = [r['key_name'] for r in request['evks']]
            requests.append(names)
            return {name: sha256(name.encode()).hexdigest() for name in names}

        dest = root/'params'
        bundle = compile_stage2_cpu(b, root/'model.hefra', param_store_dir=dest, evk_content_ids=provider,
                                    encode_route='coeff', residue_format='canonical_u32_le', allow_research=True)
        assert len(requests) == 1 and requests[0]
        files = {p.relative_to(dest): sha256(p.read_bytes()).digest() for p in dest.rglob('*') if p.is_file()}
        assert {p.parts[0] for p in files} >= {'coeff', 'pt'}
        observed = b.root_digest, requests, sha256(bundle.read_bytes()).digest(), files
        if baseline is None:
            baseline = observed
        else:
            assert observed == baseline
