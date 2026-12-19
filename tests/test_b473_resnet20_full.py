"""Full native model topology, packed-vs-CHW, and the real Q2 exit gate."""
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pytest

from benchmarks.resnet20_native import capacity, full, run_full, scale_plan as p, segments, simulate as sim


@pytest.mark.parametrize('seed', range(3))
def test_all_packed_boundaries(seed):
    data, poly, relu, r = full.fixture(seed)
    assert not data[3*32*32:].any() and data.size == p.SLOTS
    assert r['max_packed_chw'] < 1.e-12 and r['ideal_input'] <= 1.
    assert len(r['ideal_entries']) == 18 and max(r['ideal_entries']) < .15
    assert (poly.shape, relu.shape) == ((10,), (10,))
    assert (poly.argmax(), relu.argmax()) == (4, 2)  # untrained fixture, not accuracy


def test_imaginary_error_and_tail_are_not_discarded():
    z = np.zeros(p.SLOTS, dtype=complex)
    z[3], z[20] = 1.e-5j, 2.e-5j
    r = run_full.metrics(z, np.zeros(10), np.zeros(10))
    assert r['max_complex'] == r['max_imag'] == r['max_complex_relu'] == 1.e-5
    assert r['max_real'] == 0. and r['tail'] == 2.e-5
    for index in (3, 20):
        z[index] = 1.j
        with pytest.raises(ValueError, match='mismatch'):
            run_full.metrics(z, np.zeros(10), np.zeros(10))
        z[index] = 0.


def test_full_native_topology():
    from hefra.mlir import inspect_type
    model = full.graph()
    module, raw = model.trace()
    del raw
    with module.context:
        assert module.operation.verify()
        fn, = module.body.operations
        block = fn.regions[0].blocks[0]
        image, = block.arguments
        assert inspect_type(image.type)['level'] == 22 and model.input_bounds['x'] == [-1., 1.]
        ops = [view.operation for view in block.operations]
        counts = Counter(op.name for op in ops)
        assert counts['fhe.bootstrap'] == 18 and counts['fhe.relin'] == 19*3
        assert counts['fhe.rotate'] == 847 and counts['fhe.mul_plain'] == 7832
        assert counts['fhe.rescale_next'] == 217 and counts['fhe.mod_drop'] == 100
        assert not any(counts[n] for n in ('fhe.reinterpret_scale', 'fhe.custom_call', 'func.call'))
        boots = [op for op in ops if op.name == 'fhe.bootstrap']
        for op in boots:
            assert op.attributes['real_projection'].value and int(op.attributes['target_level']) == 21
        # The skip must come from the pre-block activation, not conv1 or boot1.
        acts = [op.result for op in ops if op.name == 'fhe.add_plain' and
                op.operands[0].owner.operation.name == 'fhe.add']
        assert len(acts) == 19
        for i, (name, cin, cout, _) in enumerate(p.blocks()):
            first, second = [op.operands[0].owner.operation for op in boots[2*i:2*i+2]]
            assert first.name == ('fhe.add_plain' if cin != cout else 'fhe.mod_drop')
            assert second.name == 'fhe.add'
            main, skip = (v.owner.operation for v in second.operands)
            assert main.name == 'fhe.mod_drop' and int(main.attributes['target_level']) == 3
            if cin != cout:
                assert name in ('s2b0', 's3b0') and skip.name == 'fhe.rescale_next'
            else:
                assert skip.name == 'fhe.mod_drop' and int(skip.attributes['target_level']) == 3
                assert skip.operands[0] == acts[2*i]
        result, = ops[-1].operands
        assert ops[-1].name == 'func.return' and result.owner.operation.name == 'fhe.mod_drop'
        assert int(result.owner.attributes['target_level']) == 0


def test_real_head_gate_and_reload(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import NumericWarning, Profile, compile_stage1, verify_rns_artifact
    _, fc, bias = sim.weights()

    @fhe_func(logN=16, input_types=[segments.port(8)], input_bounds={'x': [-.5, .5]})
    def head(x):
        return fhe.mod_drop(capacity.head(fc, bias, False).apply(x, ops=fhe), 0)

    with pytest.warns(NumericWarning, match='Unknown'):
        a = compile_stage1(head, tmp_path/'head.s1', context=segments.context(), profile=Profile(E_max=1.e-8),
                           evk_storage='compact', allow_research=True)
    a = verify_rns_artifact(a.root, allow_research=True)
    assert a.module.operation.verify()
    assert a.manifest['numerical_status'] == a.manifest['conditional_status'] == 'Unknown'
    dst, = a.manifest['interface']['outputs']
    assert tuple(dst['basis']) == p.Q[:2] and dst['scale_bits'] == p.bits(p.D) and dst['ncomp'] == 2
    assert len({e['key_name'] for e in a.manifest['evks']}) == 30


@pytest.mark.skipif(not os.getenv('HEFRA_B473_WORK'), reason='requires an existing full Stage 1 directory')
def test_replay_full_artifact():
    # A clean process is needed to select the benchmark extension profile.
    work = Path(os.environ['HEFRA_B473_WORK']).resolve()
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        subprocess.run([sys.executable, '-m', 'benchmarks.resnet20_native.run_full', 'audit', str(work)],
                       cwd=Path(__file__).resolve().parents[1], check=True, env=dict(os.environ, TMPDIR=tmp))
    result = run_full.load(work/'audit.json')
    d3 = run_full.load(work/'stage1.json').get('c2s') == 'D3'
    assert result['unique_keys'] == dict(rot=221 if d3 else 215, relin=1, cross=2, conj=1)
    assert result['gate1a']['pairs'] == 57 and max(result['gate1a']['ideal_entries']) <= 1.
    assert result['pt_uses'] == 14316 and result['pt_unique'] == 7831
    if d3:
        assert result['evk_bytes'] == 7143948288
        assert result['private_pt_refs'] == 18*199+158
        assert result['regions']['calls'] == 54 and result['regions']['dynamic_ks'] == 684
        assert result['main_ct_states'] == 33372-18*348
    else:
        assert result['evk_bytes'] + result['pt_unique_u32_bytes'] == 22945202176
