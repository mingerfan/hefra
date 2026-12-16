"""CUDA static parameter placement. Offline HVM1 checks do not require a GPU."""
import os
import shutil

import pytest

from test_m0_golden import U64
from test_m2_multigpu_golden import _m2_calls, _m2_target, _m2_trace


NATIVE = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
OFFLINE = pytest.mark.skipif(not shutil.which(os.environ.get('HEFRA_NVCC', 'nvcc')), reason='requires offline nvcc')


def _program(tmp_path, ranks, **options):
    from hefra.stage2 import compile_stage2_cuda, inspect_bundle
    s1 = tmp_path / 'program.s1'
    if not s1.exists():
        _m2_trace(s1, U64, overlap=False)
    target = _m2_target(tmp_path, 80, ranks, 'p2p' if ranks > 1 else None)
    path = compile_stage2_cuda(s1, tmp_path/'model.hefra', hw_query=target,
                               evk_content_ids={'ks0.relin': 'ab'*32, 'ks0.rot.13': 'cd'*32},
                               fuse_pointwise_nvptx=False, **options)
    report, data = inspect_bundle(path), path.read_bytes()
    plan = report['plans']['2']
    sections = {s['id']: data[s['offset']:s['offset']+s['length']] for s in report['toc']}
    meta = plan['metadata']
    code, him = sections[meta['vm_code_id']], sections[meta['imports_id']]
    loads = [[(a if op != 'param.load_slot' else (0, *a)) for op, a in _m2_calls(code, him, initializer=init)
              if op.startswith('param.load_slot')] for init in (True, False)]
    return plan['param_index']['entries'], list(map(int, meta['resources']['slot_bytes'])), *loads


@NATIVE
@OFFLINE
@pytest.mark.parametrize('ranks,scheduled', [(1, False), (1, True), (3, True)])
def test_resident_loads_only_at_open(tmp_path, ranks, scheduled):
    options = dict(async_queues=scheduled, parameter_residency='resident')
    entries, caps, init, infer = _program(tmp_path, ranks, **options)
    assert not infer and len(entries) == len(caps) == 3
    # A rank with no local plaintext limb must not load that slab either.
    _, _, before, streaming = _program(tmp_path, ranks, async_queues=scheduled)
    assert not before
    active = {(r, p) for r, p, *_ in streaming}
    assert {p for _, p in active} == set(range(len(entries)))
    assert {(r, p) for r, p, *_ in init} == active and len(init) == len(active)
    assert len({(r, s) for r, _, s, *_ in init}) == len(init)
    assert all(caps[s] == int(entries[p]['slot_bytes']) for _, p, s, *_ in init)
    if scheduled:
        assert all(a[-2:] == (1, 1) for a in init)  # one initializer-private fence after tables
    with pytest.raises(ValueError, match='slot budget'):
        _program(tmp_path, ranks, num_slots=2, **options)
    with pytest.raises(ValueError, match='parameter budget'):
        _program(tmp_path, ranks, parameter_budget_bytes=sum(caps)-1, **options)
    if ranks > 1:
        assert max(caps) < max(int(e['byte_length']) for e in entries)
        _program(tmp_path, ranks, slot_bytes=max(caps), **options)
        with pytest.raises(ValueError, match='slot byte capacity'):
            _program(tmp_path, ranks, slot_bytes=max(caps)-1, **options)


@NATIVE
@OFFLINE
@pytest.mark.parametrize('ranks,scheduled', [(1, False), (1, True), (3, True)])
def test_auto_residency_budgets(tmp_path, ranks, scheduled):
    options = dict(async_queues=scheduled, parameter_residency='auto')
    entries, caps, init, infer = _program(tmp_path, ranks, **options)
    assert init and not infer
    assert _program(tmp_path, ranks, parameter_budget_bytes=sum(caps), **options) == (entries, caps, init, infer)
    # A byte cap or count cap independently requires a mixed schedule.
    for budget in (dict(num_slots=2), dict(parameter_budget_bytes=sum(caps)-1)):
        _, mixed, start, stream = _program(tmp_path, ranks, **options, **budget)
        assert start and stream and len(mixed) == 2 and sum(mixed) < sum(caps)
        assert not {(r, s) for r, _, s, *_ in start}.intersection((r, s) for r, _, s, *_ in stream)
        assert {p for _, p, *_ in start + stream} == set(range(len(entries)))
    _, minimum, start, stream = _program(tmp_path, ranks, num_slots=1, **options)
    assert not start and stream and minimum == [max(caps)]
    with pytest.raises(ValueError, match='parameter budget'):
        _program(tmp_path, ranks, parameter_budget_bytes=max(caps)-1, **options)


def test_mixed_slot_shapes_and_hot_priority():
    from hefra.stage2._native_residency import auto_slots
    params = [dict(byte_length=n) for n in (100, 20, 20, 40, 8)]
    rows = [(0, 4), (1,), (2,), (1,), (3,), (1,)]
    mapping, caps, fixed = auto_slots(rows, params, 3, 128)
    assert fixed == {1: 0} and caps == [20, 100, 8]
    for row, placed in zip(rows, mapping, strict=True):
        assert set(placed) == set(row) and len(set(placed.values())) == len(row)
        assert all(params[p]['byte_length'] <= caps[s] and (s == 0) == (p == 1) for p, s in placed.items())
    with pytest.raises(ValueError, match='parameter budget'):
        auto_slots(rows, params, 3, 107)
    with pytest.raises(ValueError, match='slot budget'):
        auto_slots(rows, params, 1, 1000)
    # Two equal spill lanes allow the existing asynchronous prefetcher to
    # prepare the next version while the other lane still has a reader.
    rows = [(1,), (0,), (2,), (1,), (3,), (1,), (4,)]
    mapping, caps, fixed = auto_slots(rows, params, 3, 220)
    assert fixed == {1: 0} and len(caps) == 3 and mapping[1][0] != mapping[2][2]


def test_mixed_evks_do_not_evict_weight_slabs():
    from hefra.stage2._native_residency import auto_slots
    params = [dict(byte_length=30, scope='evk') for _ in range(3)]
    params += [dict(byte_length=64, scope='coeff') for _ in range(2)]
    # Many subviews, only one upload per slab. Pin key 0, not slab 3.
    rows = [(3,)] * 100 + [(0,), (3,), (1,), (0,), (4,), (2,), (4,), (0,)]
    mapping, caps, fixed = auto_slots(rows, params, None, 124)
    assert fixed == {0: 0} and caps == [30, 30, 64]
    assert all(s == (0 if not p else 1 if p < 3 else 2) for row in mapping for p, s in row.items())
    # When even the two independent lanes exceed the budget, share one.
    _, caps, fixed = auto_slots(rows, params, None, 64)
    assert caps == [64] and not fixed


@NATIVE
def test_residency_option_validation(tmp_path):
    from hefra.stage2 import compile_stage2_cpu
    with pytest.raises(ValueError, match='parameter_residency'):
        _program(tmp_path, 1, parameter_residency='dynamic')
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match='parameter_budget_bytes'):
            _program(tmp_path, 1, parameter_budget_bytes=invalid)
    with pytest.raises(ValueError, match='require CUDA'):
        compile_stage2_cpu(tmp_path/'program.s1', tmp_path/'cpu.hefra', parameter_residency='resident')
    assert not (tmp_path/'model.hefra').exists()
