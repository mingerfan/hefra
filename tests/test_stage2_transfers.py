"""Cross-rank byte hazards, HCG identity and link direction, without GPUs."""
import os
import struct

import pytest

from hefra.stage2._native_communication import Transfer, SCATTER, collective, required_links
from hefra.stage2._native_emit import _collective_table
from test_stage2_async_buffers import block, call, compile_schedule, kernel, ops, replay, target


@pytest.fixture
def native():
    if os.environ.get('HEFRA_TEST_NATIVE') != '1':
        pytest.skip('requires native MLIR')
    from hefra.mlir import create_context, ir
    with create_context(), ir.Location.unknown():
        yield ir


def transfer(src=0, dst=1, a=16, b=64, length=32):
    return Transfer(src, dst, (0, 0, a, length), (0, 0, b, length))


def test_placed_flow_to_vm(native):
    from hefra.stage2 import _native_runtime as rt
    from hefra.stage2._native_async_stream import placed_transfer_stream
    from hefra.stage2._native_async_hal import lower_schedule
    from hefra.stage2._native_emit import emit_cuda_bundle
    from hefra.stage2._native_vm import build_vm
    from hefra.stage2._native_mlir import _host
    flow = native.Module.parse('''module {
      func.func @infer(%x: tensor<2x4xi64>) -> tensor<2x4xi64> {
        %y = flow.tensor_transfer %x {src_affinity=#flow.device_affinity<@gpu1, [0]>,
            dst_affinity=#flow.device_affinity<@gpu0, [0]>, route="p2p"} : tensor<2x4xi64>
        %z = flow.tensor_transfer %y {src_affinity=#flow.device_affinity<@gpu0, [0]>,
            dst_affinity=#flow.device_affinity<@gpu1, [0]>, route="p2p"} : tensor<2x4xi64>
        return %z : tensor<2x4xi64>
      }
    }''')
    a, b = ops(flow, 'flow.tensor_transfer')
    placements = {a.operands[0]: (0, 0, 8, 64), a.result: (1, 1, 24, 64), b.result: (0, 0, 112, 64)}
    t = target()
    t.sm = 80
    stream, records = placed_transfer_stream(flow, placements, t)
    hal, commands, queues = lower_schedule(stream, queue_count=3, launches=[], hcg=records, target=t)
    assert not queues and len(ops(stream, 'stream.resource_transfer')) == 2
    assert len(ops(hal, 'hal.device_queue_transfer')) == 2
    deps = replay(commands)
    assert ('hal.transfer_async', 0) in deps['hal.transfer_async', 1]
    # The logical HOST_VIEW ABI supplies one shard per rank; the physical
    # transfer chain has no dispatch table, image or modulus initializer.
    for key, n in [('input_lengths', 64), ('input_offsets', 8)]:
        _host(hal).attributes['hefra.' + key] = native.DenseI64ArrayAttr.get([n])
    vm, outputs = build_vm(hal, 8, [(0, 112, 64)], commands, None, None, None, rank_count=2, async_mode=True)
    fmt = 'canonical_u64_le'
    blob = emit_cuda_bundle(vm, [], [], sm=t.sm, residue_format=fmt, arena_bytes=176, persistent_bytes=0,
                            workspace_bytes=88, slot_bytes=[], parameters=[], numerical_status='Unknown',
                            target=t, collective_groups=records, output_spans=outputs)
    plan, entries, ordinal, nargs, degree = rt._read_plan(rt._library(), blob, fmt, 'cuda', 0)
    assert (entries, ordinal, nargs, degree) == ([], 0, 2, None)
    assert not plan['exec_meta_ids'] and 'dispatch_table_id' not in plan and plan['collective_table_id']
    with pytest.raises(ValueError, match='route'):
        placed_transfer_stream(flow, placements, target(2, 'host_staged'))
    placements[a.result] = (1, 1, 24, 96)
    with pytest.raises(ValueError, match='wrong-size'):
        placed_transfer_stream(flow, placements, t)


def test_hcg_versions_and_exact_links():
    t = transfer(2, 0)
    gather = (4, 2, 1, 4, (), ((0, 0, 16, 0), (0, 0, 0, 0), (0, 1, 0, 56)))
    legacy = _collective_table([gather], 3, 8)
    mixed = _collective_table([t, gather], 3, 8)
    assert legacy[:16] == struct.pack('<4sIII', b'HCG1', 1, 0, 1)
    assert mixed[:16] == struct.pack('<4sIII', b'HCG1', 2, 0, 2)
    assert mixed[16:64] == struct.pack('<6I3Q', 5, 2, 0, 0, 0, 0, 16, 64, 32)
    assert mixed[64:] == legacy[16:]
    assert required_links([t, gather], 3, 8) == {(0, 2), (2, 0)}
    # A contributor can have no surviving Q limb; an idle rank receives nothing.
    scatter = (SCATTER, 0, 3, 8, (17, 19, 23), ((1, 1, 0, 400), (0, 1, 0, 0),
                                               (0, 0, 0, 0), (1, 0, 8, 0)), 2, 0b1001)
    group = collective(0, scatter, 4, 8)
    assert [a[3] for a in group.sends] == [384, 0, 0, 384]
    assert [a[3] for a in group.recvs] == [256, 256, 0, 0]
    assert required_links([scatter], 4, 8) == {(0, 3), (1, 0), (1, 3)}
    assert required_links([(3, 0, 1, 8, (17,), ((0, 1, 0, 0),)*4)], 4, 8) == {
        (i, j) for i in range(4) for j in range(4) if i != j}


def test_scatter_wire_rejects_invalid_resources_and_overlap():
    # Rank 2 supplies two components but receives nothing; rank 1 only reads
    # its new output. The two rank-0 views are adjacent, not in-place.
    bindings = ((1, 1, 0, 384), (0, 0, 0, 0), (1, 0, 0, 0))
    good = (SCATTER, 0, 3, 8, (17, 19, 23), bindings, 2, 5)
    assert _collective_table([good], 3, 8)[4] == 2
    for idx, value in [(7, 0), (7, 13), (6, 3), (3, 65537), (4, (17, 18, 23)),
                       (4, (17, 19, (1 << 60) + 1)), (5, ((1, 1, 0, 376), *bindings[1:])),
                       (5, ((2, 1, 0, 384), *bindings[1:])), (5, (*bindings[:2], (1, 0, 0, 8)))]:
        bad = list(good)
        bad[idx] = value
        with pytest.raises(ValueError):
            _collective_table([bad], 3, 8)


@pytest.mark.parametrize('bad', [transfer(1, 1), transfer(0, 3), transfer(a=4), transfer(length=0),
                                 transfer(length=10), Transfer(0, 1, (2, 0, 0, 8), (0, 0, 8, 8))])
def test_invalid_transfer(bad):
    with pytest.raises(ValueError, match='transfer'):
        _collective_table([bad], 3, 8)


@pytest.mark.parametrize('transport', ['p2p', 'host_staged'])
def test_remote_readers_and_independent_destinations(native, transport):
    # Split a single producer range between multiple outstanding remote reads.
    # A following read is safe; a partial overwrite must await BOTH readers.
    t = target(4, transport)
    hcg = [transfer(), transfer(0, 2, 32, 0), transfer(1, 3, 96, 0), transfer(1, 0, 80, 40)]
    cmd = [('transfer', i) for i in range(4)]
    seq = [kernel(0, 'producer', (0, 16, 1)), kernel(1, 'oldDstReader', (0, 64, 0)),
           *cmd[:3], kernel(0, 'shared', (0, 16, 0)), cmd[3], kernel(0, 'overwrite', (0, 32, 1)),
           kernel(1, 'consumer', (0, 56, 0)), call(0, (32, 0, 0, 0))]
    stream, hal, sites, commands = compile_schedule(t, [seq], hcg=hcg)
    assert len(ops(stream, 'stream.resource_transfer')) == len(ops(hal, 'hal.device_queue_transfer')) == 4
    deps = replay(commands)
    x, y, z, reverse = [('hal.transfer_async', i) for i in range(4)]
    tags = {s.name: ('hal.dispatch_range_async', i) for i, (_, s, _, _) in enumerate(sites)}
    assert tags['producer'] in deps[x] and tags['producer'] in deps[y]
    assert tags['oldDstReader'] in deps[x] and tags['oldDstReader'] not in deps[y]
    assert x not in deps[y] and deps[z] == {'uploads'}
    assert x not in deps[tags['shared']] and y not in deps[tags['shared']]
    assert {x, y, tags['shared']} <= deps[reverse] and z not in deps[reverse]
    assert reverse in deps[tags['overwrite']] and x in deps[tags['consumer']]
    assert {x, y, z, reverse} <= deps['sync.buffers', 0]


def test_mixed_group_order_not_a_transfer_barrier(native):
    group = (1, 0, 1, 4, (), ((0, 1, 16, 8), (0, 1, 0, 8)))
    hcg = [transfer(0, 1, 16, 64), group, transfer(1, 0, 96, 16)]
    seq = [('transfer', 0), ('collective', 1), ('transfer', 2)]
    _, _, sites, commands = compile_schedule(target(), [seq], hcg=hcg)
    assert not sites
    deps = replay(commands)
    x, c, y = ('hal.transfer_async', 0), ('hal.collective_async', 1), ('hal.transfer_async', 2)
    assert x not in deps[c] and {x, c} <= deps[y]


def test_revalidate_transfer_dependencies_and_views(native):
    from hefra.stage2._native_async_hal import _resolve
    t = target()
    seq = [('transfer', 0), kernel(0, 'other', (0, 48, 1)), call(0)]
    _, hal, sites, _ = compile_schedule(t, [seq], hcg=[transfer()])
    with pytest.raises(ValueError, match='disagrees with HCG'):
        _resolve(hal, target=t, launches=sites, hcg=[transfer(b=32)])
    bad = [(False, kernel(0, 'overlap', (0, 40, 1))[2], 0, 0)]
    with pytest.raises(ValueError, match='unordered transfer'):
        _resolve(hal, target=t, launches=bad, hcg=[transfer()])
    ops(hal, 'hal.sync_buffer_call')[0].operands[-1] = ops(hal, 'hal.device_queue_execute')[0].result
    with pytest.raises(ValueError, match='incomplete buffer call'):
        _resolve(hal, target=t, launches=sites, hcg=[transfer()])
    _, hal, sites, _ = compile_schedule(t, [[('transfer', 0)]], hcg=[transfer()])
    block(hal).operations[-1].operands[0] = block(hal).arguments[0]
    with pytest.raises(ValueError, match='incomplete terminal'):
        _resolve(hal, target=t, launches=sites, hcg=[transfer()])
