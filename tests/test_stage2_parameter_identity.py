"""Physical blob reuse must not conflate CKKS plaintext semantics."""
from hashlib import sha256
import json
import os
import shutil

import pytest

from oracle import ckks
from test_m0_golden import BUILTINS, U64, _flatten
from test_stage1_native import SLOTS, _catalog, _evaluate

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def _collision(root, a=.5, b=.25):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1.native import Profile, compile_stage1
    ctx, oracle = _catalog()
    s = ctx.ladder(Profile().bottom_scale)[-1]

    @fhe_func(logN=3, input_bounds={'x': .5})
    def model(x: fhe.Ciphertext):
        # a*S == b*(2*S): two meanings for identical NONZERO physical bytes.
        y = fhe.add_plain(x, a)
        return fhe.rescale_next(fhe.mul_plain(y, fhe.encode(b, scale=2*s)))

    artifact = compile_stage1(model, root/'model.s1', context=ctx)
    x = ckks.encrypt(SLOTS, oracle.basis_at_level[-1], s, ckks.keygen(oracle, 17), oracle, 23)
    result, = _evaluate(artifact, [x])
    return artifact, _flatten(x.components), _flatten(result.components)


@pytest.mark.parametrize('route', ['auto', 'pt', 'coeff'])
def test_physical_aliases_are_distinct_logical_mounts(tmp_path, route):
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    artifact, words, expected = _collision(tmp_path)
    store = tmp_path/'store'
    path = compile_stage2_cpu(artifact, tmp_path/'model.hefra', encode_route=route, param_store_dir=store)
    manifest = store/'manifest.json'
    catalog = json.loads(manifest.read_bytes())
    a, b = catalog['parameters']
    assert a['scope'] == b['scope'] == ('pt' if route == 'auto' else route)
    assert a['key'] == b['key'] and a['descriptor']['scale_bits'] != b['descriptor']['scale_bits']
    blob, = store.glob('*/*.bin')
    assert any(blob.read_bytes()) and sha256(blob.read_bytes()).hexdigest() == a['key']
    policy = dict(bundle_sha256=sha256(path.read_bytes()).digest(), allowlist=BUILTINS,
                  output_words=len(expected), residue_format=U64)
    catalog['parameters'].reverse()  # independent trusted ordering
    manifest.write_text(json.dumps(catalog))
    for mounts in (dict(param_store_dir=store), dict(mounts={(a['scope'], a['key']): blob})):
        out, _, info = run_cpu_bundle(path, words, **policy, **mounts)
        assert out == expected and info.validation_bytes_read == info.live_allocations == 0
    a['descriptor']['scale_bits'] = f"{int(a['descriptor']['scale_bits'], 16) ^ 1:016x}"
    manifest.write_text(json.dumps(catalog))
    with pytest.raises(RuntimeError, match='descriptor'):
        run_cpu_bundle(path, words, param_store_dir=store, **policy)


@pytest.mark.skipif(not shutil.which(os.environ.get('HEFRA_NVCC', 'nvcc')), reason='needs offline nvcc')
@pytest.mark.parametrize('mode', ['sync', 'async', 'packed'])
def test_cuda_scale_aliases(tmp_path, mode):
    from hefra.stage2 import compile_stage2_cuda, inspect_bundle
    from test_m1_gpu_golden import TARGET
    artifact, *_ = _collision(tmp_path)
    path = compile_stage2_cuda(artifact, tmp_path/'model.hefra', hw_query=TARGET[80],
                               async_queues=mode != 'sync', pack_slabs=mode == 'packed',
                               param_store_dir=tmp_path/'params', fuse_pointwise_nvptx=False)
    plan, = inspect_bundle(path)['plans'].values()
    entries = plan['param_index']['entries']
    if mode == 'packed':
        slab, = entries
        assert slab['scope'] == 'raw' and int(slab['byte_length']) == 3 * 8 * 8
    else:
        a, b = entries
        assert a['content_id'] == b['content_id'] and a['scale_bits'] != b['scale_bits']
