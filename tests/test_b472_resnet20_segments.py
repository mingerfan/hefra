"""B4.7.2: real diagonals, compiler gates and a tiny encrypted gather."""
from array import array
from contextlib import closing
from hashlib import sha256
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pytest

from benchmarks.resnet20_native import capacity, packing, scale_plan as p, segments, simulate as sim


@pytest.mark.parametrize('name,h,expected,direct', [
    ('stem', 32, [162], [162]), ('s1b0.conv1', 32, [144], [279]),
    ('s2b0.conv1', 32, [816, 128], [1632, 512]), ('s2b0.skip', 32, [16, 128], [16, 512]),
    ('s2b0.conv2', 16, [288], [567]), ('s3b0.conv1', 16, [864, 128], [2565, 512]),
    ('s3b0.skip', 16, [8, 128], [8, 512]), ('s3b0.conv2', 8, [576], [1143]),
])
def test_packed_chw(name, h, expected, direct):
    layer = sim.weights()[0][name]
    x = np.random.default_rng(472).uniform(-1., 1., (layer.w.shape[1], h, h))
    x[:, 0, 0], x[:, -1, -1] = 1., -1.
    slots = np.pad(x.ravel(), (0, p.SLOTS-x.size))
    ref = layer.chw(x)
    for control, sizes in [(False, expected), (True, direct)]:
        plan = packing.pack(layer, h, direct=control)
        result = plan.apply(slots, 25 if name == 'stem' else 8)
        assert [sum(map(len, m.groups.values())) for m in plan.maps] == sizes
        assert all(0 not in m.rotations() for m in plan.maps)
        assert plan.active == ref.size and not result[ref.size:].any()
        np.testing.assert_allclose(result[:ref.size], ref.ravel(), atol=1.e-12, rtol=0.)
        if name.endswith('skip'):
            assert not result[ref.size//2:].any()
        if not control and len(plan.maps) == 2:
            mid = plan.maps[0].apply(slots, 8, packing.Slots)
            assert not mid.reshape(-1, 2*h)[:, h//2:].any()


def test_bn_folded_before_packing():
    rng = np.random.default_rng(472)
    layer = sim.seeded_conv(rng, 16, 32, .30, 2)
    rng = np.random.default_rng(472)
    gamma, var, mean = rng.uniform(.8, 1.2, 32), rng.uniform(.7, 1.3, 32), rng.uniform(-.02, .02, 32)
    factor = gamma / np.sqrt(var+1.e-5)
    kernel = sim.normalize(rng.normal(size=(32, 16, 3, 3)), .30)/factor[:, None, None, None]
    beta = mean*factor + rng.uniform(-.005, .005, 32)
    x = rng.uniform(-1., 1., (16, 32, 32))
    unfused = sim.Conv(kernel, None, 2).chw(x)
    ref = (unfused - mean[:, None, None])*factor[:, None, None] + beta[:, None, None]
    z = packing.pack(layer, 32).apply(np.pad(x.ravel(), (0, p.SLOTS-x.size)))
    assert sim.errors(z, ref) < 1.e-12 and not z[ref.size:].any()


def test_invalid_geometry_and_gather_sign():
    layer = sim.weights()[0]['s2b0.conv1']
    with pytest.raises(ValueError, match='geometry'):
        packing.pack(layer, 32, slots=16384)
    gather = packing.pack(layer, 32).maps[1]
    x = np.zeros(p.SLOTS)
    x.reshape(-1, 64)[:, :16] = np.arange(8192).reshape(512, 16)
    expected = np.pad(np.arange(8192), (0, p.SLOTS-8192))
    np.testing.assert_array_equal(gather.apply(x, 7, packing.Slots), expected)
    gather.copies = (-48, 96)
    assert not np.array_equal(gather.apply(x, 7, packing.Slots), expected)


def test_full_ideal_network():
    model = sim.weights()
    layers, fc, bias = model
    image = sim.image(1)
    ref = sim.reference(model, image)

    def check(y, name):
        assert sim.errors(y, ref[name]) < 1.e-12
        sim.boundary(y, ref[name].size)
        return y

    def act(y, name):
        check(y, name+'.pre')
        return check(sim.polynomial(y, ref[name].size), name)

    x = np.pad(image.ravel(), (0, p.SLOTS-image.size))
    x = act(packing.pack(layers['stem'], 32).apply(x, 25), 'stem.act')
    for name, cin, cout, h in p.blocks():
        size = 2*h if cin != cout else h
        a = check(packing.pack(layers[name+'.conv1'], size).apply(x), name+'.boot1')
        b = check(packing.pack(layers[name+'.conv2'], h).apply(act(a, name+'.act1')), name+'.conv2')
        skip = x if cin == cout else packing.pack(layers[name+'.skip'], size).apply(x)
        x = act(check(b + check(skip, name+'.skip'), name+'.boot2'), name+'.act2')
    check(capacity.head(fc, bias, False).apply(x), 'logits')


def test_small_encrypted_downsample(tmp_path):
    from benchmarks._ckks_client import CkksClient
    from benchmarks._single_track_driver import CPU_BUILTINS
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import CryptoContext, compile_stage1, verify_rns_artifact
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    ctx = CryptoContext(256, p.Q[:8], p.P[:4], p.BASIS[:6], (p.Q[:4], p.Q[4:8]),
                        catalog='rational', security_profile='test-only-ternary')
    rng = np.random.default_rng(98)
    layer = sim.seeded_conv(rng, 2, 4, .3, 2)
    plan = packing.pack(layer, 4, slots=128)

    @fhe_func(logN=8, input_types=[segments.port(8)], input_bounds={'x': [-.5, .5]})
    def model(x):
        return plan.apply(x, ops=fhe)

    a = compile_stage1(model, tmp_path/'small', context=ctx, evk_storage='compact')
    a = verify_rns_artifact(a.root)
    assert a.module.operation.verify()
    port, = a.manifest['interface']['outputs']
    assert tuple(port['basis']) == p.Q[:6] and port['scale_bits'] == p.bits(p.D)
    fmt = 'canonical_u32_le'
    with closing(CkksClient(ctx, fmt, seed=17)) as client:
        ids, mounts = client.provision_evks(a.manifest['evks'], tmp_path/'evks', workers=1)
        store = tmp_path/'params'
        bundle = compile_stage2_cpu(a.root, tmp_path/'small.hefra', param_store_dir=store,
                                    residue_format=fmt, evk_content_ids=ids)
        x = rng.uniform(-.5, .5, (2, 4, 4))
        cipher = client.encrypt(x.ravel(), p.Q[:8], p.D, nonce=3)
        words, _, stats = run_cpu_bundle(bundle, cipher, bundle_sha256=sha256(bundle.read_bytes()).digest(),
                                          mounts=mounts, param_store_dir=store, allowlist=CPU_BUILTINS,
                                          residue_format=fmt, output_words=2*ctx.N*6)
        assert stats.invocations_completed == 1 and stats.live_allocations == stats.current_vram_bytes == 0
        assert sim.errors(np.asarray(client.decrypt(array('I', words), p.Q[:6], p.D)), layer.chw(x)) < 1.e-6


@pytest.mark.parametrize('case,keys,upper', [('relu', 0, .57), ('conv', 23, .305), ('down', 86, .305)])
def test_q43_native_segment(tmp_path, case, keys, upper):
    from hefra.stage1 import NumericWarning
    with tempfile.TemporaryDirectory(dir=tmp_path) as d, pytest.warns(NumericWarning, match='Unknown'):
        a = segments.compile_graph(Path(d)/'s1', case)
        result = segments.audit(a, case)
        assert segments.gate_report(case, a.manifest)['ideal_output'] < upper
        assert len({e['key_name'] for e in a.manifest['evks'] if e['kind'] == 'rot'}) == keys
        if case == 'relu':
            assert [s for q, _, s in result['ps_ports'] if q in (13, 11, 9) and s.startswith('44')] == [
                '444f740000200000', '444f6ac000200000', '446f67c000200000']


@pytest.mark.parametrize('name,h,expected', [('s2b0', 32, 945+16), ('s3b0', 16, 993+8)])
def test_q43_shared_gather_and_projected_skip(tmp_path, name, h, expected):
    from hefra.dsl import fhe_func
    from hefra.stage1 import NumericWarning, Profile, compile_stage1, verify_rns_artifact
    layers = sim.weights()[0]

    @fhe_func(logN=16, input_types=[segments.port(8)], input_bounds={'x': [-.5, .5]})
    def down(x):
        return (segments.convolution(x, layers[name+'.conv1'], h),
                segments.convolution(x, layers[name+'.skip'], h))

    with tempfile.TemporaryDirectory(dir=tmp_path) as d, pytest.warns(NumericWarning, match='Unknown'):
        a = compile_stage1(down, Path(d)/'s1', context=segments.context(), profile=Profile(E_max=1.e-8),
                           evk_storage='compact', allow_research=True)
        a = verify_rns_artifact(a.root, allow_research=True)
        assert a.module.operation.verify()
        assert a.manifest['numerical_status'] == a.manifest['conditional_status'] == 'Unknown'
        ports = a.manifest['interface']['outputs']
        assert [(len(v['basis']), v['scale_bits']) for v in ports] == [(6, p.bits(p.D))]*2
        names = [op.operation.name for op in a.module.body.operations[0].regions[0].blocks[0].operations]
        assert names.count('rns.rescale_last') == 8
        assert names.count('rns.encode_ckks') == expected  # 128 shared gather masks


@pytest.mark.parametrize('fault', ['leak', 'not_one', 'one_drop'])
def test_pair_gate_negative(tmp_path, fault):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import PlanningUnsat, compile_stage1

    @fhe_func(logN=16, input_types=[segments.port(14, p.B)])
    def bad(x):
        value = math.nextafter(1., 2.) if fault == 'not_one' else 1.
        unit = fhe.encode(value, scale=p.Q[13]*p.Q[12]/p.B)
        mid = fhe.rescale_next(fhe.mul_plain(fhe.relin(fhe.square(x)), unit))
        if fault == 'one_drop':
            return mid
        end = fhe.rescale_next(mid)
        return (end, mid) if fault == 'leak' else end

    with pytest.raises(PlanningUnsat, match='drift band'):
        compile_stage1(bad, tmp_path/'bad', context=segments.context(), allow_research=True)


def test_refresh_requires_opt_in(tmp_path):
    from hefra.stage1 import Stage1Error, compile_stage1
    with pytest.raises(Stage1Error, match='research'):
        compile_stage1(segments.graph('block'), tmp_path/'bad', context=segments.context(),
                       bootstrap_passes=[segments.PASS])


def _block_test(root):
    from hefra._build.build import build_native
    build_native(extensions='benchmarks/resnet20_native')
    from hefra.stage1 import NumericWarning, PlanningUnsat, Stage1Error, compile_stage1, verify_rns_artifact
    with pytest.warns(NumericWarning, match='bootstrap accuracy'):
        a = segments.compile_graph(root/'block', 'block')
    data = segments.audit(a, 'block')
    with pytest.raises(Stage1Error, match='research'):
        verify_rns_artifact(a.root)
    assert data['refresh_sites'] == data['ps_count'] == 2
    assert data['switches'] == dict(rot=198, cross=4, conj=4, relin=50)
    bounds = segments.gate_report('block', a.manifest)['ideal_entries']
    assert .30 < bounds[0] < .305 and .53 < bounds[1] < .54
    with pytest.raises(PlanningUnsat, match='bootstrap input outside reference domain'):
        compile_stage1(segments.graph('block'), root/'bad', context=segments.context(),
                       input_bounds={'x': [-1., 1.]}, bootstrap_passes=[segments.PASS], allow_research=True)


@pytest.mark.skipif(os.getenv('HEFRA_TEST_NATIVE') != '1', reason='4.5 GiB Q43 private template store')
def test_q43_block_and_out_of_domain_skip(tmp_path):
    # A fresh process selects only the benchmark's own extension profile.
    with tempfile.TemporaryDirectory(dir=tmp_path) as d:
        subprocess.run([sys.executable, '-c',
                        'from pathlib import Path; import sys; sys.path.insert(0, "tests"); '
                        'from test_b472_resnet20_segments import _block_test; _block_test(Path(sys.argv[1]))', d],
                       check=True, cwd=Path(__file__).resolve().parents[1])
