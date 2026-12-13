"""Physical synchronous buffer calls, without a driver, kernels or a runtime."""
import os
from types import SimpleNamespace

import pytest

from hefra.stage2._native_async_schedule import schedule
from hefra.stage2._native_cuda_kernels import Launch
from hefra.stage2._native_wire import FENCE_SLOTS


@pytest.fixture
def native():
    if os.environ.get('HEFRA_TEST_NATIVE') != '1':
        pytest.skip('requires native MLIR')
    from hefra.mlir import create_context, ir
    with create_context(), ir.Location.unknown():
        yield ir


def target(n=2, transport='p2p'):
    devices = tuple(f'gpu{r}' for r in reversed(range(n)))
    return SimpleNamespace(backend='cuda', device=devices[0], devices=devices, width=8,
                           domain_id='test', transport=transport,
                           limits=SimpleNamespace(queues=3, shared_mem_per_block=1024))


def call(index, lengths=(32, 0), src=64, dst=16):
    return ('buffer_call', index, *(tuple((0, 2, off, n) for n in lengths) for off in (src, dst)))


def kernel(rank, name, *bindings):
    return ('launch', rank, Launch(0, name, (1, 1, 1), (32, 1, 1), 0,
                                   tuple((r, 2, off, 32) for r, off, _ in bindings),
                                   tuple(w for _, _, w in bindings), (8,)*len(bindings), ()))


# A produces the broadcast send, U also reads it and can overlap the group.
# The next host call reads the receive and reuses the send as its destination.
BROADCAST = (1, 0, 1, 4, (), ((0, 0, 16, 64), (0, 0, 0, 64)))
A = kernel(0, 'producer', (0, 16, 1))
U = kernel(0, 'independent', (0, 16, 0), (0, 112, 1))
FILL = ('fill', 1, 0, 16, 32, 0)


def test_reject_bad_sites_before_scheduling():
    first = call(0)
    _, _, reads, writes = first
    for commands, error in [([call(1)], 'out-of-order'), ([first, first], 'out-of-order'),
                            ([call(0, (32,))], 'rank count'), ([call(0, dst=80)], 'overlapping'),
                            ([('buffer_call', 0, reads, writes[::-1])], 'empty'),
                            ([call(0, src=-1)], 'span'), ([call(0, dst=2**63-1)], 'span'),
                            ([('buffer_call', 0, ((2, 2, 64, 32), reads[1]), writes)], 'span')]:
        with pytest.raises(ValueError, match=error):
            schedule([commands], [], [{}], target(), [], [], [])


def compile_schedule(t, groups, *, hcg=(), mappings=None, params=(), caps=()):
    from hefra.mlir import ir
    from hefra.stage2._native_async_hal import lower_schedule
    from hefra.stage2._native_async_stream import scheduled_stream
    stream, sites, init = scheduled_stream(groups, [], mappings or [{} for _ in groups], t, params, caps, hcg=hcg)
    assert not init and stream.operation.verify()
    stream = ir.Module.parse(str(stream))
    hal, commands, queues = lower_schedule(stream, queue_count=3, launches=sites, hcg=hcg, target=t)
    assert queues == {i: 0 for i in range(len(sites))}
    hal = ir.Module.parse(str(hal))
    assert hal.operation.verify()
    return stream, hal, sites, commands


def block(mod):
    return mod.body.operations[0].regions[0].blocks[0]


def ops(mod, name):
    return [v.operation for v in block(mod).operations if v.operation.name == name]


@pytest.mark.parametrize('lengths,count', [((32,), 1), ((32,), 3), ((48, 32), 2), ((32,) + (0,)*63, 1)])
def test_only_buffer_calls(native, lengths, count):
    from hefra.stage2._native_async_hal import _span
    t = target(len(lengths))
    calls = [call(i, lengths, *((16, 128) if i % 2 else (128, 16))) for i in range(count)]
    stream, hal, sites, commands = compile_schedule(t, [calls])
    assert not sites and commands == [('sync.buffers', i, 1, 1) for i in range(count)]
    for mod, dialect in ((stream, 'stream'), (hal, 'hal')):
        wait, = block(mod).arguments
        for i, op in enumerate(ops(mod, dialect + '.sync_buffer_call')):
            assert int(op.attributes['site_id']) == i and op.operands[-1] == wait
            assert list(op.attributes['operandSegmentSizes']) == [len(lengths), len(lengths), 1]
            wait = op.result
        assert block(mod).operations[-2 if dialect == 'stream' else -1].operands[0] == wait
    # The rank order, empty positions and offsets survive both textual IR round trips.
    devices = [op.result for op in ops(hal, 'hal.device_get')]
    for cmd, op in zip(calls, ops(hal, 'hal.sync_buffer_call'), strict=True):
        spans = [_span(v, dev) for v, dev in zip(op.operands[:-1], devices*2, strict=True)]
        assert spans == [(r, 0, off, n) for spans in cmd[2:] for r, _, off, n in spans]


def replay(commands):
    # Read the wait before overwriting an in-place signal. Track logical
    # completions, including synchronous calls, not recycled slot numbers.
    clocks, events = {0: set(), 1: {'uploads'}}, {}
    for name, *args in commands:
        if name == 'hal.fence_join':
            dst, x, y = args
            clocks[dst] = clocks[x] | clocks[y]
            continue
        tag = name, args[1] if name.startswith('param.') else args[0]
        wait, signal = args[-2:]
        assert 0 < signal < FENCE_SLOTS and tag not in events
        events[tag] = clocks[wait]
        clocks[signal] = clocks[wait] | {tag}
    assert clocks[1] == {'uploads', *events}
    return events


def test_wide_padding_frontier_joins_all_ranks(native):
    fills = [('fill', r, 0, 16, 32, 0) for r in range(1, 64)]
    host = call(0, (32,) + (0,)*63)
    _, _, sites, commands = compile_schedule(target(64), [[*fills, host]])
    assert not sites and commands[-1][-1] == 1
    events = replay(commands)
    assert all(events['hal.fill_rank', r] == {'uploads'} for r in range(1, 64))
    assert events['sync.buffers', 0] == {'uploads', *(('hal.fill_rank', r) for r in range(1, 64))}


@pytest.mark.parametrize('transport', ['p2p', 'host_staged'])
def test_close_collective_forks_and_empty_rank_fill(native, transport):
    # The second fork's compute and collective can commute with each other,
    # but neither can move into the first fork or bypass the host signal.
    b = kernel(1, 'after', (0, 16, 0), (0, 112, 1))
    cmds = [A, ('collective', 0), U, FILL, call(0), b, ('collective', 1), call(1)]
    _, _, sites, commands = compile_schedule(target(transport=transport), [cmds], hcg=[BROADCAST]*2)
    assert [site.name for _, site, _, _ in sites] == ['producer', 'independent', 'after']
    events = replay(commands)
    a, u, b = [('hal.dispatch_range_async', i) for i in range(3)]
    c, d = [('hal.collective_async', i) for i in range(2)]
    h, k = [('sync.buffers', i) for i in range(2)]
    assert a in events[c] and a in events[u] and u not in events[c] and c not in events[u]
    assert {c, u, ('hal.fill_rank', 1)} <= events[h]
    assert h in events[b] and h in events[d] and {b, d} <= events[k]
    assert b not in events[d] and d not in events[b]
    assert (list(events).index(u) < list(events).index(c)) == (transport == 'host_staged')
    assert commands[-1][0] == 'sync.buffers' and commands[-1][-1] == 1


def test_independent_prefetch_not_awaited_or_folded_across_call(native):
    before = kernel(0, 'before', (2, 0, 0), (0, 64, 1))
    after = kernel(0, 'after', (2, 0, 0), (3, 0, 0), (0, 16, 0))
    params = [dict(scope='raw', key=str(i), byte_length=32) for i in range(3)]
    _, _, _, commands = compile_schedule(target(1), [[before], [call(0, (32,))], [after]],
                                         mappings=[{0: 0}, {}, {1: 0, 2: 1}], params=params, caps=[32, 32])
    events = replay(commands)
    before, after = [('hal.dispatch_range_async', i) for i in range(2)]
    load, overwrite, fresh = [('param.load_slot_async_on', i) for i in range(3)]
    host = 'sync.buffers', 0
    assert events[host] == events[overwrite] == {'uploads', load, before}
    assert not events[fresh] and {host, overwrite, fresh} <= events[after]
    assert list(events).index(overwrite) < list(events).index(host)
    assert list(events).index(fresh) < list(events).index(host)


@pytest.mark.parametrize('missing', ['uploads', 'compute', 'fill', 'collective', 'call', 'terminal'])
def test_incomplete_frontier_rejected_after_lowering(native, missing):
    from hefra.stage2._native_async_hal import _resolve
    prior = {'compute': A, 'fill': FILL, 'collective': ('collective', 0)}
    cmds = [prior[missing]] if missing in prior else []
    cmds.append(call(0))
    if missing == 'call':
        cmds.append(call(1))
    hcg = [BROADCAST] if missing == 'collective' else []
    _, hal, sites, _ = compile_schedule(target(), [cmds], hcg=hcg)
    upload, = block(hal).arguments
    host = ops(hal, 'hal.sync_buffer_call')[-1]
    if missing == 'terminal':
        block(hal).operations[-1].operands[0] = upload
    else:
        host.operands[-1] = ops(hal, 'hal.fence_create')[0].result if missing == 'uploads' else upload
    assert hal.operation.verify()
    with pytest.raises(ValueError, match='incomplete (terminal await|buffer call wait)'):
        _resolve(hal, launches=sites, hcg=hcg, target=target())


@pytest.mark.parametrize('next_op', [A, FILL, ('collective', 0)])
def test_submissions_cannot_bypass_call(native, next_op):
    from hefra.stage2._native_async_hal import _resolve
    hcg = [BROADCAST] if next_op[0] == 'collective' else []
    _, hal, sites, _ = compile_schedule(target(), [[call(0), next_op]], hcg=hcg)
    upload, = block(hal).arguments
    if hcg:
        comm, = ops(hal, 'hal.channel_collective_group')
        comm.operands[-2] = comm.operands[-1] = upload
    else:
        dispatch, = ops(hal, 'hal.device_queue_execute')
        dispatch.operands[1] = upload
    assert hal.operation.verify()
    with pytest.raises(ValueError, match='does not wait for buffer call'):
        _resolve(hal, launches=sites, hcg=hcg, target=target())


def test_revalidate_sites_and_views(native):
    from hefra.stage2._native_async_hal import _resolve
    _, hal, _, _ = compile_schedule(target(), [[call(0), call(1)]])
    first, second = ops(hal, 'hal.sync_buffer_call')
    second.attributes['site_id'] = first.attributes['site_id']
    with pytest.raises(ValueError, match='out-of-order'):
        _resolve(hal)
    first.operands[2] = first.operands[0]
    with pytest.raises(ValueError, match='overlapping'):
        _resolve(hal)
    first.operands[0] = first.operands[1]
    with pytest.raises(ValueError, match='nonlocal'):
        _resolve(hal)
