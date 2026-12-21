"""6g accounting checks. No large-ring compiler, encoder or Golden needed."""
from dataclasses import replace
import json
import math
import os
from pathlib import Path
from statistics import median

import pytest

from benchmarks.resnet20_native import full, scale_plan as p, segments, summarize_full


def records(d3):
    # One physical PT per definition, but one ordinary reference per site.
    qp = [54]*32+[53]*63+[52]*63 if d3 else []
    for i, q in enumerate(qp+[6]*(357-len(qp))):
        item = dict(sha256=f'{i:064x}', byte_len=8*q*p.N, port=dict(basis=list(range(q))))
        yield from [item]*(1 if q > 43 else 18)


@pytest.mark.parametrize('d3', (False, True))
def test_private_template_multiplicity(d3):
    pts = list(records(d3))
    unique, qp = full.private_pts(pts, 18, d3)
    assert len(unique) == 357 and len(pts) == (3740 if d3 else 6426)
    assert qp == (4*p.N*(54*32+53*63+52*63) if d3 else 0)
    # Same count and unique set, wrong site multiplicity.
    pts[-1] = pts[-19]
    with pytest.raises(ValueError, match='private PT reuse'):
        full.private_pts(pts, 18, d3)


def test_qp_cannot_be_replicated_or_reseated():
    pts = list(records(True))
    with pytest.raises(ValueError, match='QP PT inventory'):
        full.private_pts(pts+[pts[0]], 18, True)
    pts[0]['port']['basis'].pop()
    with pytest.raises(ValueError, match='QP PT inventory'):
        full.private_pts(pts, 18, True)


@pytest.mark.skipif(os.getenv('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
def test_resnet_candidate_signed512(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import NumericWarning, compile_stage1, verify_rns_artifact
    from benchmarks.resnet20_native.c2s import TripleDouble
    ctx = replace(segments.context(), N=512, security_profile='test-only-ternary')
    drift = math.nextafter(ctx.divisor(21), 0.)

    @fhe_func(logN=9, input_bounds={'x': 1.}, input_types=[segments.port(6)])
    def graph(x):
        y = fhe.bootstrap(x, real_projection=True, target_level=21)
        z = fhe.mod_drop(fhe.rescale_next(fhe.mul_plain(y, fhe.encode(.5, scale=drift))), 3)
        return y, z, fhe.bootstrap(z, real_projection=True, target_level=21)

    with pytest.warns(NumericWarning, match='Unknown'):
        a = compile_stage1(graph, tmp_path/'signed', context=ctx, allow_research=True, region_candidates=[TripleDouble()])
    b = verify_rns_artifact(a.root, allow_research=True)
    assert b.root_digest == a.root_digest and b.module.operation.verify()
    plans = b.manifest['bootstrap']['plans']
    assert [plan['input_scale_bits'] for plan in plans] == ['4270000000000000', '426fffffffffffff']
    definitions = b.manifest['regions']['definitions']
    names = [d['definition_id'] for d in definitions]
    assert len(set(names)) == len(names) == 3
    assert [c['definition_id'] for plan in plans for c in plan['region_calls']] == names*2
    assert len(b.manifest['evks']) == 166
    assert sum(len(r['port']['basis']) > 43 for r in b.manifest['pt_blobs']) == 158


def test_published_evidence():
    report = json.loads(Path(full.__file__).with_name('b466-6g-c2s-results.json').read_bytes())
    twice = report['q43_twice']
    assert twice['A']['input_sha256'] == twice['D3']['input_sha256']
    d3 = twice['D3']
    assert len(set(d3['definitions'])) == 3 and d3['calls'] == d3['definitions']*2
    assert (d3['qp_pt'], d3['static_region_ks'], d3['dynamic_region_ks']) == (158, 38, 76)
    close = ('live_allocations', 'current_vram_bytes', 'validation_bytes_read', 'quarantined')
    for case in twice.values():
        assert case['input_scale_bits'] == ['4270000000000000', '426fffffffffffff']
        assert [port['q'] for port in case['outputs']] == [24, 6, 24]
        assert all(0 <= port['max_imag'] <= port['max_complex'] < 1.e-3 for port in case['outputs'])
        assert not any(case['cpu_close'][k] for k in close)
        assert sorted(r['sm'] for r in case['gpu']) == [70, 80]
        for gpu in case['gpu']:
            assert gpu['output_sha256'] == [port['sha256'] for port in case['outputs']]
            assert gpu['matched_words_per_invoke'] == 108*p.N
            stats = gpu['stats']
            assert stats['invocations_completed'] == 10 and stats['steady_parameter_bytes'] == 0
            assert not any(stats[k] for k in close)
    net = report['resnet20']
    baseline = json.loads(Path(full.__file__).with_name('b473-full-results.json').read_bytes())
    assert {str(sm): v for sm, v in summarize_full.comparison(net, baseline).items()} == net['comparison_b473']
    accuracy = net['accuracy_summary']
    assert accuracy['samples'] == accuracy['top1_poly'] == len(net['accuracy']) == 6 and not net['trained']
    for metric in ('max_complex', 'max_imag', 'tail'):
        assert max(x[metric] for x in net['accuracy']) == accuracy[metric] <= baseline['accuracy_summary'][metric]
    assert net['timed_invokes'] == 48 and net['cross_gpu_matched_words'] == 6*4*p.N
    assert not any(net['cpu']['stats'][k] for k in close)
    regions = net['audit']['regions']
    assert len(regions['definitions']) == 3 and regions['calls'] == 54 and net['audit']['private_pt_refs'] == 3740
    assert (regions['qp_pt'], regions['static_ks'], regions['dynamic_ks']) == (158, 38, 684)
    assert [r['seed'] for r in net['runs']] == [17, 23]
    for run in net['runs']:
        left, right = run['gpu']
        assert {left['sm'], right['sm']} == {70, 80}
        for x, y in zip(left['sessions'], right['sessions'], strict=True):
            assert x['output_sha256'] == y['output_sha256']
            if run['seed'] == 17 and x['image_seed'] == 0:
                assert x['output_sha256'] == net['cpu']['cpu_sha256']
    assert {t['sm'] for t in net['traces']} == {70, 80}
    for trace in net['traces']:
        assert trace['embed_p'] == 108 and trace['unassigned_kernels'] == 0
        assert trace['kernels'] == trace['hds_inference_sites'] == sum(x['kernels'] for x in trace['phases'].values())
        assert sum(x['kernels'] for x in trace['boot_parts'].values()) == trace['phases']['boot']['kernels']
        assert all(trace['session'][key] == '0' for key in ('runtime_dropped', 'gpu_dropped', 'gpu_unattributed'))
        sessions = [s for run in net['runs'] for g in run['gpu'] if g['sm'] == trace['sm'] for s in g['sessions']]
        assert len(sessions) == 6 and all(s['steady_parameter_bytes'] == 0 and s['repeats_bit_exact'] for s in sessions)
        assert not any(s[k] for s in sessions for k in close)
        samples = [t for s in sessions for t in s['steady_samples_ms']]
        assert len(samples) == 18 and median(samples) == net['pooled_steady'][str(trace['sm'])]['exec_ms']
