"""Stage 2 host-pipeline wiring, independent of VM lowering and the runtime."""
import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


@pytest.mark.parametrize('summary', [None, False, True])
def test_default_host_pipeline(summary):
    from hefra.stage2._native_host import SUMMARY, host_abi

    pipeline, contracts, has_summary = host_abi([], 'graph', 2, summary, None, nresults=3)
    assert has_summary is bool(summary)
    n = 2 + has_summary
    assert pipeline['ops'][0] == dict(op='fhe_call', callee='graph', operands=[dict(value=0), dict(value=1)],
                                      results=[n, n+1, n+2])
    assert len(pipeline['ops']) == 1 + has_summary
    if has_summary:
        assert contracts[SUMMARY] == (3, 3)
        assert pipeline['ops'][1] == dict(op='ext_call', callee=SUMMARY, operands=[dict(value=2)],
                                          results=[n+3], side_effect='io')
    assert pipeline['returns'] == [dict(value=i) for i in range(n, n+3+has_summary)]
    single, _, _ = host_abi([], 'graph', 2, summary, None)
    assert single['returns'] == [dict(value=i) for i in range(n, n+1+has_summary)]


def test_explicit_multi_result_call_between_host_extensions():
    from hefra.dsl.native import fhe, fhe_func, host, host_pipeline
    from hefra.stage2._native_host import SUMMARY, host_abi

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext):
        return x, -x, x

    @host_pipeline
    def pipeline(x, metadata):
        prepared = host.ext_call('bench_prepare', metadata)
        results = graph(x)
        return *results, host.ext_call(SUMMARY, prepared, side_effect='io')

    trace = pipeline.trace()
    linked, _, has_summary = host_abi(trace, 'graph', 1, None, {'bench_prepare': (2, 3)}, 3)
    assert has_summary and linked == trace
    assert [op['results'] for op in linked['ops']] == [[2], [3, 4, 5], [6]]
    assert linked['returns'] == [dict(value=i) for i in (3, 4, 5, 6)]
    with pytest.raises(ValueError, match='shape mismatch'):
        host_abi(trace, 'graph', 1, True, {'bench_prepare': (2, 4)}, 3)
    with pytest.raises(ValueError, match='result count'):
        host_abi(trace, 'graph', 1, True, {'bench_prepare': (2, 3)}, 2)


@pytest.mark.parametrize('ids', [(3, 2, 4), (2, 2, 4), (2, 4, 3), (2, 3), (2, 3, 3), (2, 3, 1)])
def test_reject_incorrect_host_return_order_or_count(ids):
    from hefra.stage2._native_host import host_abi

    pipeline, _, _ = host_abi([], 'graph', 1, True, None, 2)
    pipeline['returns'] = [dict(value=i) for i in ids]
    with pytest.raises(ValueError, match='return signature'):
        host_abi(pipeline, 'graph', 1, True, None, 2)


def test_only_the_single_fhe_call_can_return_multiple_results():
    from hefra.stage2._native_host import host_abi

    for count in (False, True, 0, -1, 1.5):
        with pytest.raises(ValueError, match='result count'):
            host_abi([], 'graph', 1, True, None, count)
    pipeline, _, _ = host_abi([], 'graph', 1, True, None, 2)
    pipeline['ops'][1]['results'].append(5)
    with pytest.raises(ValueError, match='extensions require one result'):
        host_abi(pipeline, 'graph', 1, True, None, 2)
    pipeline['ops'][1] = dict(pipeline['ops'][0], results=[4, 5])
    with pytest.raises(ValueError, match='FHE host entry'):
        host_abi(pipeline, 'graph', 1, True, None, 2)
