"""Ranked schedule semantics, including mutations after physical planning."""
import os
from types import SimpleNamespace

import pytest

from hefra.stage2._native_async_schedule import schedule
from hefra.stage2._native_cuda_kernels import Launch
from hefra.stage2._native_wire import FENCE_SLOTS


# A sends workspace[16:48] on rank 0. Both ranks receive [64:96].
C = ('collective', 0)
BROADCAST = (1, 0, 1, 4, (), ((1, 1, 16, 64), (0, 1, 0, 64)))
GATHER = (2, 0, 1, 4, (), ((1, 1, 16, 64), (1, 1, 16, 64)))
NATIVE = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def kernel(name, rank, *bindings):
    spans = tuple((r, 1, off, length) for r, off, length, _ in bindings)
    return ('launch', rank, Launch(0, name, (1, 1, 1), (32, 1, 1), 0, spans,
                                   tuple(w for *_, w in bindings), (4,)*len(bindings), ()))


def target(transport):
    return SimpleNamespace(device='gpu1', backend='cuda', devices=('gpu1', 'gpu0'), domain_id='test',
                           width=8, transport=transport, limits=SimpleNamespace(queues=3, shared_mem_per_block=1024))


A = kernel('A', 0, (1, 16, 32, 1))
B = kernel('B', 1, (1, 64, 32, 0), (0, 0, 32, 1))
# A feeds both U and C. The shared send is read-only during the fork.
U = kernel('U', 0, (1, 16, 32, 0), (1, 48, 16, 1))


@pytest.mark.parametrize('transport', ['host_staged', 'p2p'])
@pytest.mark.parametrize('binding,rank,ok', [
    ((1, 44, 16, 1), 0, False),  # WAR: partial send overwrite
    ((1, 16, 32, 0), 0, True),   # read/read with send
    ((1, 16, 32, 1), 1, True),   # non-root doesn't send
    ((1, 48, 16, 1), 0, True),   # adjacent, not overlapping
    ((1, 60, 8, 0), 1, False),   # RAW: reads receive
    ((1, 88, 16, 1), 0, False),  # WAW: overwrites receive
    ((0, 16, 32, 0), 1, False),  # C-independent but RAW against intervening B
    ((0, 16, 32, 1), 1, False),  # WAW against B
    ((0, 16, 32, 1), 0, True),   # same offset, different rank/resource
])
def test_physical_commutation(transport, binding, rank, ok):
    commands = [A, C, B, kernel('candidate', rank, binding)]
    tasks, _, sites, _ = schedule([commands], [], [{}], target(transport), [], [], [BROADCAST])
    comm, = [t for t in tasks if t.kind == 'collective']
    producer = next(t for t in tasks if t.kind == 'dispatch' and sites[t.args[0]][1].name == 'A')
    candidate = next(t for t in tasks if t.kind == 'dispatch' and
                     any(s[1].name == 'candidate' for s in sites[t.args[0]:sum(t.args)]))
    assert producer in comm.waits and candidate not in comm.waits
    assert (comm not in candidate.waits) == ok
    assert (tasks.index(candidate) < tasks.index(comm)) == (ok and transport == 'host_staged')


def test_full_gather_extent_and_crossed_slot_version():
    read = kernel('readSecondShard', 1, (1, 96, 32, 0), (2, 0, 16, 0))
    later = kernel('later', 1, (2, 0, 16, 0))
    tasks, _, _, _ = schedule([[A, C], [read], [later]], [], [{}, {0: 0}, {1: 0}], target('host_staged'),
                              [dict(byte_length=16)]*2, [16], [GATHER])
    comm, = [t for t in tasks if t.kind == 'collective']
    first, second = [t for t in tasks if t.kind == 'dispatch' and t.rank == 1]
    reload, = [t for t in tasks if t.kind == 'load' and t.args == (0, 1)]
    assert comm in first.waits and reload.waits == (first,) and second.waits == (first, reload)


def _compile(ops, transport, hcg):
    from hefra.mlir import ir
    from hefra.stage2._native_async_hal import lower_schedule
    from hefra.stage2._native_async_stream import scheduled_stream
    t = target(transport)
    mod, sites, _ = scheduled_stream([ops], [], [{}], t, [], [], hcg=hcg)
    mod = ir.Module.parse(str(mod))
    hal, cmds, _ = lower_schedule(mod, queue_count=3, target=t, launches=sites, hcg=hcg)
    assert ir.Module.parse(str(hal)).operation.verify()
    return hal, sites, cmds


@NATIVE
@pytest.mark.parametrize('transport', ['host_staged', 'p2p'])
@pytest.mark.parametrize('pre', [False, True])
def test_fork_after_batching_and_fence_reuse(transport, pre):
    from hefra.mlir import create_context, ir
    with create_context(), ir.Location.unknown():
        # U may already precede C or follow B. Neither A+U nor U+B may hide
        # the fork. Multiple uses of the same two scratch spans stress joins.
        cmds = [A, U, C, B] if pre else [A, C, B, U]
        # Exercise both the ordinary fork and shared frontiers when the
        # uncompressed per-rank instruction estimate exceeds HVM1's limit.
        count = 600 if pre else 80
        ops = [(op[0], i) if op == C else op for i in range(count) for op in cmds]
        _, sites, commands = _compile(ops, transport, [BROADCAST]*count)
        clocks, events = {0: set(), 1: {'uploads'}}, {}
        for pc, (name, *args) in enumerate(commands):
            if name == 'hal.fence_join':
                dst, x, y = args
                clocks[dst] = clocks[x] | clocks[y]
                continue
            wait, signal = args[-2:]
            if name == 'hal.collective_async':
                tags = ['C']
            else:
                assert name == 'hal.dispatch_range_async'
                first, size = args[:2]
                tags = [s[1].name for s in sites[first:first+size]]
            for tag in tags:
                events.setdefault(tag, []).append((pc, clocks[wait]))
            assert 0 < signal < FENCE_SLOTS
            clocks[signal] = clocks[wait] | {pc}
        assert all(len(events[t]) == count for t in 'ACUB')
        for i in range(count):
            (a, _), (c, wc), (u, wu), (b, wb) = (events[t][i] for t in 'ACUB')
            assert a != u and a in wc and a in wu and c in wb
            assert c not in wu and u not in wc and (u < c) == (transport == 'host_staged')
            assert {a, c, u, b} <= clocks[1]
            if i:
                assert events['C'][i-1][0] in wc


@NATIVE
@pytest.mark.parametrize('slots', [32, 128])
def test_two_ranks_share_one_fence_bank_during_prefetch(slots):
    from hefra.mlir import create_context, ir
    from hefra.stage2._native_async_hal import lower_schedule
    from hefra.stage2._native_async_stream import scheduled_stream
    from hefra.stage2._native_multigpu import _physical_slots

    # Both ranks reload after producing their sends, before the gather.
    # Even 32 slots per rank need 64 simultaneous reload signals.
    t = target('p2p')
    params = [dict(scope='evk', key=f'p{i}', byte_length=8) for i in range(2 * slots)]
    mappings, caps = _physical_slots([range(slots), (), range(slots, 2 * slots)], params, t, slots)
    reads = [(2 + s, 0, 8, 0) for s in range(slots)]
    producers = [kernel('produce', r, (1, 16, 32, 1), *reads) for r in range(2)]
    consumers = [kernel('consume', r, (1, 64, 64, 0), *reads) for r in range(2)]
    with create_context(), ir.Location.unknown():
        mod, sites, _ = scheduled_stream([producers, [C], consumers], [], mappings, t, params, caps, hcg=[GATHER])
        hal, cmds, _ = lower_schedule(mod, queue_count=3, target=t, launches=sites, hcg=[GATHER])
        assert hal.operation.verify()
        comm = next(i for i, cmd in enumerate(cmds) if cmd[0] == 'hal.collective_async')
        reloads = {cmd[-1] for cmd in cmds[:comm] if cmd[0] == 'param.load_slot_async' and cmd[2] >= slots}
        assert len(reloads) == 2 * slots and 0 not in reloads
        assert reloads <= {f for cmd in cmds[comm+1:] if cmd[0] == 'hal.fence_join' for f in cmd[2:]}
        assert cmds[-1][:2] == ('hal.fence_join', 1)


@NATIVE
def test_hcg_and_fork_revalidated_at_link():
    from hefra.mlir import create_context, ir
    from hefra.stage2._native_async_hal import _resolve
    with create_context(), ir.Location.unknown():
        hal, sites, _ = _compile([A, C, U, B], 'p2p', [BROADCAST])
        with pytest.raises(ValueError, match='disagrees with HCG'):
            _resolve(hal, launches=sites, hcg=[GATHER], target=target('p2p'))
        # Replace only the immutable HDS entry after scheduling. Its wait
        # still bypasses the group, but now clobbers an outstanding send.
        i = next(i for i, site in enumerate(sites) if site[1].name == 'U')
        sites[i] = (False, kernel('bad', 0, (1, 44, 8, 1))[2], 0, 0)
        with pytest.raises(ValueError, match='unordered collective'):
            _resolve(hal, launches=sites, hcg=[BROADCAST], target=target('p2p'))


@NATIVE
def test_ranked_fanout_fold_needs_identical_waits_and_single_use():
    from hefra.mlir import create_context, ir
    with create_context(), ir.Location.unknown():
        # Distinct rank-local submissions have the same input, and the only
        # use of either completion is the terminal join. One HDS range suffices.
        _, _, cmds = _compile([A, B], 'p2p', [])
        assert cmds == [('hal.dispatch_range_async', 0, 2, 1, 1)]
        # Both producers feed C, but A also feeds U. Its signal must survive.
        other = kernel('other', 1, (1, 64, 32, 1))
        _, _, cmds = _compile([A, other, C, U], 'p2p', [BROADCAST])
        assert [cmd[2] for cmd in cmds if cmd[0] == 'hal.dispatch_range_async'] == [1, 1, 1]


@NATIVE
def test_batch_limit_bounds_each_rank_not_the_joined_range():
    from hefra.mlir import create_context, ir
    from hefra.stage2._native_async_hal import lower_schedule
    from hefra.stage2._native_async_stream import scheduled_stream
    from hefra.stage2._schedule_policy import check_ranges
    t = target('p2p')
    two = [A, U, B, kernel('B2', 1, (0, 0, 32, 1))]  # two dependent-in-order sites on each rank
    with create_context(), ir.Location.unknown():
        for ops, limit, ranges, stream in (([A, B], 1, [2], [1, 1]), (two, 2, [4], [2, 2]), (two, 1, None, [1]*4)):
            report = {}
            mod, sites, _ = scheduled_stream([ops], [], [{}], t, [], [], hcg=[], report=report,
                                             schedule_policy=dict(version=1, scope='inference', batch_limit=limit))
            _, cmds, _ = lower_schedule(mod, queue_count=3, target=t, launches=sites, hcg=[])
            counts = [c[2] for c in cmds if c[0] == 'hal.dispatch_range_async']
            assert [row['count'] for row in report['examples']] == stream and sum(counts) == len(ops)
            assert ranges is None or counts == ranges  # HAL joined both ranks beyond the limit
            found = check_ranges(cmds, sites, limit)
            assert report['max_batch_sites'] == found['rank_submission_max_sites'] == limit
            assert found['vm_range_max_sites'] == max(counts)
            assert found['vm_ranges'] + found['cross_rank_ranges'] == report['tasks']['dispatch']


@NATIVE
def test_wrong_slot_occupant_and_missing_terminal_are_rejected():
    from hefra.mlir import create_context, ir
    from hefra.stage2._native_async_hal import lower_schedule
    from hefra.stage2._native_async_stream import scheduled_stream
    with create_context(), ir.Location.unknown():
        t = target('host_staged')
        reader = kernel('reader', 0, (2, 0, 8, 0), (1, 16, 32, 1))
        params = [dict(scope='raw', key=k, byte_length=8) for k in ('first', 'second')]
        mod, sites, _ = scheduled_stream([[reader, C, U, B]], [], [{0: 0}], t, params, [8], hcg=[BROADCAST])
        ops = [v.operation for v in mod.body.operations[0].regions[0].blocks[0].operations]
        load, = (op for op in ops if op.name == 'stream.param_load')
        param = load.attributes['hefra.param']
        load.attributes['hefra.param'] = ir.IntegerAttr.get(param.type, 1)
        with pytest.raises(ValueError, match='slot occupant'):
            lower_schedule(mod, queue_count=3, launches=sites, target=t, hcg=[BROADCAST])
        load.attributes['hefra.param'] = param
        comm, = (op for op in ops if op.name == 'stream.cmd_collective')
        ops[-2].operands[0] = comm.results[0]  # loses both U and the final consumer
        with pytest.raises(ValueError, match='terminal await'):
            lower_schedule(mod, queue_count=3, launches=sites, target=t, hcg=[BROADCAST])
