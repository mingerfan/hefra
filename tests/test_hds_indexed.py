"""HDS1 v4: independently check the physical records, order and batch limits."""
from dataclasses import replace
from itertools import repeat
import os
import struct
from types import SimpleNamespace

import pytest

from hefra.stage2 import _hds
from hefra.stage2._native_async_schedule import schedule
from hefra.stage2._native_cuda_kernels import Launch, _Planner
from hefra.stage2._native_emit import _cuda_tables
from hefra.stage2._native_runtime import _scheduled_degree


INIT = Launch(0, 'hefra_init_mod_u64', (1, 1, 1), (256, 1, 1), 0,
              ((0, 2, 0, 32),), (1,), (8,), (32768, 786433))
CONTRACT = dict(binding_count=1, constant_count=2, binding_access=[1], binding_format=[2],
                binding_min_align=[8], fixed_block_dim=INIT.block, in_place_pairs=[], max_dynamic_shared_bytes=64)


def encode(rows):
    contracts = {INIT.name: CONTRACT, 'other': CONTRACT}
    return _cuda_tables(80, [(b'', contracts), (b'', contracts)], rows)[-1][2]


def test_dictionary_covers_all_physical_launch_fields():
    a = True, INIT, 0, 0
    distinct = [a, (False, INIT, 0, 0), (True, INIT, 1, 0), (True, INIT, 0, 2)]
    for change in (dict(constants=(32768, 97)), dict(grid=(2, 1, 1)), dict(shared=16),
                   dict(bindings=((0, 2, 32, 32),)), dict(bindings=((0, 2, 0, 16),)),
                   dict(bindings=((1, 2, 0, 32),)), dict(name='other'), dict(image=1)):
        distinct.append((True, replace(INIT, **change), 0, 0))
    # Same first-use order fixes both image-local ordinals. With no duplicates
    # the flat table wins; its body must exactly equal the v4 dictionary.
    flat = encode(distinct)
    assert struct.unpack_from('<4sIIIQ', flat) == (b'HDS1', 3, 0, len(distinct), 0)
    ids = [0, 1, 2, 0, 1, 2, *range(3, len(distinct)), 0, 4, 3]
    rows = [distinct[i] for i in ids]
    table = encode(rows)
    assert table == encode(rows)
    assert struct.unpack_from('<4sIIIQII', table) == (b'HDS1', 4, 0, len(ids), 0, len(distinct), len(flat)-24)
    assert table[32:] == flat[24:] + struct.pack(f'<{len(ids)}I', *ids)
    assert sum(_hds.record_bytes(s) for _, s, _, _ in distinct) == len(flat)-24
    assert _scheduled_degree(memoryview(table)) == _scheduled_degree(memoryview(flat)) == 32768


def test_capacity_uses_the_smaller_legal_layout(monkeypatch):
    # Scale the limit down for exact byte boundaries, keeping the real wire
    # headers. Even when the index alone tips v4 over, v3 must still work.
    a, b = bytes(100), bytes(101)
    monkeypatch.setattr(_hds, 'MAX_BYTES', 24 + len(a) + len(b))
    assert _hds.encode_static([a, b], 2)[24:] == a + b
    monkeypatch.setattr(_hds, 'MAX_BYTES', 32 + len(a) + 8)
    assert len(_hds.encode_static([a, a], 2)) == _hds.MAX_BYTES
    with pytest.raises(ValueError, match='capacity'):
        _hds.encode_static([b, b], 2)
    with pytest.raises(ValueError, match='length'):
        _hds.encode_static([], (1 << 21) + 1)
    with pytest.raises(ValueError, match='length'):
        _hds.encode_static([], 0)
    monkeypatch.setattr(_hds, 'MAX_DESCRIPTORS', 1)
    with pytest.raises(ValueError, match='descriptors=2'):
        _hds.encode_static([a, b], 2)


def test_large_schedule_crosses_old_site_limit():
    ctx = dict(ring={'N': 16}, working_prime_universe=[786433], ordered_P=[])
    planner = _Planner(ctx, 8, v3=True)
    planner.site_count = 262144
    planner.launch('k', (), INIT.bindings)
    assert planner.site_limit == 1 << 21
    n = 300000
    target = SimpleNamespace(devices=('gpu0',), limits=SimpleNamespace(shared_mem_per_block=0))
    batches, terminal, sites, _ = schedule([[('launch', 0, INIT)] * n], [], [{}], target, [], [], [])
    assert [b.args for b in batches] == [(0, 262144), (262144, n-262144)]
    assert batches[1].waits == (batches[0],) and terminal == (batches[1],)
    table = _cuda_tables(80, [(b'', {INIT.name: CONTRACT})], sites)[-1][2]
    assert struct.unpack_from('<4sIIIQII', table) == (b'HDS1', 4, 0, n, 0, 1, _hds.record_bytes(INIT))
    assert len(table) == 32 + _hds.record_bytes(INIT) + 4*n and not any(table[-4*n:])
    # The index limit is independent of both the flat-record and VM budgets.
    top = _hds.encode_static(repeat(table[32:-4*n], 1 << 21), 1 << 21)
    assert _hds.layout(top) == (4, 1 << 21, 1, 32)


NATIVE = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


@NATIVE
def test_high_site_start_survives_stream_to_hal():
    from hefra.mlir import create_context, ir
    from hefra.stage2._native_async_hal import lower_schedule
    from test_stage2_async_hal import alloc, execute, program

    def lower(first):
        text = program(alloc(0), execute('done', first, 'upload', [0]), output='done')
        text = text.replace('resource<slot>', 'resource<transient>').replace('alloc_id=2', 'alloc_id=0')
        text = text.replace('hefra.read_slots=array<i32:0>', 'hefra.read_slots=array<i32>')
        return lower_schedule(ir.Module.parse(text), queue_count=3)

    with create_context(), ir.Location.unknown():
        last = (1 << 21) - 1
        hal, cmds, queues = lower(last)
        assert hal.operation.verify() and queues == {last: 1}
        assert cmds == [('hal.dispatch_range_async', last, 1, 1, 1)]
        with pytest.raises(ValueError, match='invalid HDS1 site range'):
            lower(last + 1)


@NATIVE
@pytest.mark.parametrize('budget', ['MAX_BYTES', 'MAX_ASYNC_RANGE'])
def test_chunking_keeps_edges_and_limits_fanout(monkeypatch, budget):
    from hefra.mlir import create_context, ir
    from hefra.stage2._native_async_hal import lower_schedule
    from hefra.stage2._native_async_stream import scheduled_stream
    from test_stage2_async_ranked import A, B, target

    # One submission fits but not two: even matching waits must not permit
    # a cross-rank join fold beyond the recording budget.
    monkeypatch.setattr(_hds, budget, _hds.record_bytes(B[2]) if budget == 'MAX_BYTES' else 1)
    with create_context(), ir.Location.unknown():
        t = target('p2p')
        stream, sites, init = scheduled_stream([[A, B]], [A, A, A], [{}], t, [], [])
        assert init == [('hal.dispatch_range_async', i, 1, int(i > 0), 1) for i in range(3)]
        hal, cmds, _ = lower_schedule(stream, queue_count=3, launches=sites, target=t)
        assert stream.operation.verify() and hal.operation.verify()
        left, right, join = cmds
        assert left[:4] == ('hal.dispatch_range_async', 3, 1, 1)
        assert right[:4] == ('hal.dispatch_range_async', 4, 1, 1)
        assert join == ('hal.fence_join', 1, left[-1], right[-1])
        stream, sites, _ = scheduled_stream([[A, A, A]], [], [{}], t, [], [])
        hal, cmds, _ = lower_schedule(stream, queue_count=3, launches=sites, target=t)
        assert hal.operation.verify()
        compute = [c for c in cmds if c[0] == 'hal.dispatch_range_async']
        assert [c[1:3] for c in compute] == [(0, 1), (1, 1), (2, 1)]
        assert all(x[-1] == y[-2] != 0 for x, y in zip(compute, compute[1:]))
