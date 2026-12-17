"""Driver-free checks of port-major CUDA buffer calls and their physical SSA."""
import pytest

from hefra.stage2._native_async_schedule import check_buffer_call, schedule
from test_stage2_async_buffers import compile_schedule, native, ops, target


def _span(off, size=32):
    return 0, 2, off, size


def test_independent_ports_and_rank_local_aliases():
    # Even a unary v3 signature can change basis length.
    check_buffer_call((_span(0), _span(0, 0)), (_span(64), _span(64)), 2)
    # Opposite offsets on separate devices are fine. An empty shard may be
    # inside a nonempty view on its own rank: it borrows no bytes.
    reads = (_span(0), _span(64), _span(0), _span(64), _span(128), _span(8, 0))
    writes = (_span(64), _span(0), _span(192), _span(192, 0))
    call = ('buffer_call', 0, reads, writes)
    tasks, terminal, launches, sizes = schedule([[call]], [], [{}], target(), [], [], [])
    task, = tasks
    assert not launches and task.args == call[1:] and task.waits == (None,) and terminal == (task,)
    assert sizes == [{0: 224}, {0: 192}]
    for bad in (_span(144), _span(80), _span(16)):
        with pytest.raises(ValueError, match='overlapping'):
            check_buffer_call(reads, (*writes[:2], bad, writes[3]), 2)
    with pytest.raises(ValueError, match='overlapping'):
        check_buffer_call(reads, (*writes[:3], _span(16)), 2)
    for bad in (_span(-1), _span(2**63 - 16), _span(200, -1), (2, 2, 0, 32)):
        with pytest.raises(ValueError, match='span'):
            check_buffer_call(reads, (*writes[:3], bad), 2)


def test_port_count_limits_per_direction():
    ranks = 64
    reads = (_span(0),) * (256*ranks)
    writes = tuple(_span(32*(p+1)) for p in range(256) for _ in range(ranks))
    check_buffer_call(reads, writes, ranks)
    for bad in ((), reads[:-1], reads + reads[:ranks]):
        for segments in ((bad, writes), (reads, bad)):
            with pytest.raises(ValueError, match='rank count'):
                check_buffer_call(*segments, ranks)


def test_revalidate_every_physical_operand(native):
    from hefra.stage2._native_async_hal import _resolve, _to_hal
    reads = (_span(0), _span(0), _span(64), _span(64, 0))
    writes = (_span(128), _span(128), _span(160), _span(160), _span(192), _span(192))
    stream, hal, _, cmds = compile_schedule(target(), [[('buffer_call', 0, reads, writes)]])
    assert cmds == [('sync.buffers', 0, 1, 1)]
    for module, dialect in ((stream, 'stream'), (hal, 'hal')):
        call, = ops(module, dialect + '.sync_buffer_call')
        assert tuple(call.attributes['operandSegmentSizes']) == (4, 6, 1)
    call.operands[8] = call.operands[2]  # last output overlaps second input
    with pytest.raises(ValueError, match='overlapping'):
        _resolve(hal)
    call.operands[8] = call.operands[9]  # rank-1 subview in rank-0 position
    with pytest.raises(ValueError, match='nonlocal'):
        _resolve(hal)
    call, = ops(stream, 'stream.sync_buffer_call')
    call.attributes['operandSegmentSizes'] = native.DenseI32ArrayAttr.get([3, 7, 1])
    with pytest.raises(ValueError, match='rank count'):
        _to_hal(stream, 3)


_Q = (17, 97, 113, 193, 241)
_CTX = dict(ring={'N': 8}, working_prime_universe=_Q, ordered_P=(257,))


def _port(ir, row, components, basis, width=8):
    from hefra.stage2._sync_host import BufferPort
    head = 'pt<ctx=@ctx' if components == 1 else f'ct<ctx=@ctx,keyset=@ks,ncomp={components}'
    ids = ','.join(map(str, basis))
    ty = ir.Type.parse(f'!rns.{head},basis=#rns.basis<ids=[{ids}]>,domain=ntt,scale=1.0:f64>')
    return BufferPort(ty, row*8*width, components*len(basis)*8*width)


def _site(index, inputs, outputs):
    from hefra.mlir import inspect_type
    from hefra.stage2._sync_host import HostSite, LinkedHostEntry
    ty = inputs[0].type
    first = inspect_type(ty)
    basis = tuple(first['basis'])
    impl = LinkedHostEntry('ext_multi', (first.get('ncomp', 1), len(basis), 8), basis, None, None, True, ty,
                           tuple(p.type for p in inputs), tuple(p.type for p in outputs), b'{}')
    return HostSite(impl, 0, 0, 0, index, inputs=inputs, outputs=outputs)


@pytest.mark.parametrize('width,ranks', [(4, 3), (8, 3), (8, 1)])
def test_per_definition_layouts_and_repeated_reads(native, width, ranks):
    from hefra.stage2._native_async_hal import _span as hal_span
    from hefra.stage2._native_multigpu import plan_rank_sites
    row = 8*width

    def port(offset, components, limbs):
        return _port(native, offset, components, _Q[:limbs], width)

    # The second call reuses the public input's exact span for a compact
    # CT2. Its CT3 result is both borrowed by the third call and returned.
    sites = [_site(0, (port(0, 2, 5),), (port(16, 3, 4), port(28, 1, 1))),
             _site(1, (port(28, 1, 1), port(16, 3, 4), port(28, 1, 1)), (port(0, 2, 5), port(32, 3, 4))),
             _site(2, (port(0, 2, 5), port(32, 3, 4)), (port(16, 2, 1), port(60, 1, 2)))]
    groups, init, workspace, persistent, hcg = plan_rank_sites(
        [], sites, _CTX, width, ranks, {}, [(0, 0, 10*row)], [(0, 32*row, 12*row), (0, 16*row, 2*row)], evks={})
    assert not (init or workspace or persistent or hcg)
    # Expected rows include component strides, but never padding on an empty rank.
    lengths = [((4, 4, 4), (6, 3, 3), (1, 0, 0)),
               ((1, 0, 0), (6, 3, 3), (1, 0, 0), (4, 4, 2), (6, 6, 6)),
               ((4, 4, 2), (6, 6, 6), (2, 0, 0), (1, 1, 0))]
    padded = [(True, False, False), (False, False, False, False, True), (False, True, True, False)]
    t = target(ranks)
    t.width = width
    _, hal, launches, cmds = compile_schedule(t, groups)
    assert not launches and cmds == [('sync.buffers', i, 1, 1) for i in range(len(sites))]
    devices = [op.result for op in ops(hal, 'hal.device_get')]
    for i, op in enumerate(ops(hal, 'hal.sync_buffer_call')):
        site = sites[i]
        assert tuple(op.attributes['operandSegmentSizes']) == (len(site.inputs)*ranks, len(site.outputs)*ranks, 1)
        for j, port in enumerate((*site.inputs, *site.outputs)):
            assert port.padded == (ranks > 1 and padded[i][j])
            for r, device in enumerate(devices):
                size = lengths[i][j][r]*row if ranks > 1 else port.size
                assert hal_span(op.operands[j*ranks+r], device) == (0, 0, port.offset, size)


@pytest.mark.parametrize('ranks', [1, 3])
def test_v2_producer_and_v3_consumer_share_one_compact_definition(native, ranks):
    from hefra.stage2._native_multigpu import plan_rank_sites
    from hefra.stage2._sync_host import HostSite, LinkedHostEntry
    x, y = _port(native, 0, 2, _Q), _port(native, 10, 2, _Q)
    legacy = LinkedHostEntry('ext_v2', (2, 5, 8), _Q, None, None, True, x.type)
    first = HostSite(legacy, x.offset, y.offset, x.size, 0)
    second = _site(1, (y, y), (x,))
    groups, *_ = plan_rank_sites([], [first, second], _CTX, 8, ranks, {}, [(0, 0, x.size)], [(0, 0, x.size)], evks={})
    assert first.src_padded == (ranks > 1) and not first.dst_padded and not y.padded
    assert groups[0][0][3] * 2 == groups[1][0][2]
    assert compile_schedule(target(ranks), groups)[3] == [('sync.buffers', 0, 1, 1), ('sync.buffers', 1, 1, 1)]


def test_reject_noncyclic_or_invalid_later_port(native):
    from hefra.stage2._native_multigpu import plan_rank_sites
    x, y = _port(native, 0, 2, _Q), _port(native, 10, 2, _Q)
    for port, error in [(_port(native, 20, 1, (17, 257)), 'non-cyclic'),
                        (_port(native, 19, 1, _Q), 'overlapping'),
                        (_port(native, 9, 1, _Q[:1]), 'overlapping')]:
        site = _site(0, (x,), (y, port))
        with pytest.raises(ValueError, match=error):
            plan_rank_sites([], [site], _CTX, 8, 3, {}, [(0, 0, x.size)], [(0, y.offset, y.size)], evks={})
    port = _port(native, 20, 1, _Q[:1])
    port.size += 8
    site = _site(0, (x,), (y, port))
    with pytest.raises(ValueError, match='port span'):
        plan_rank_sites([], [site], _CTX, 8, 3, {}, [(0, 0, x.size)], [(0, y.offset, y.size)], evks={})


def test_borrowed_plaintext_cannot_be_redirected_to_a_tile(native):
    from hefra.stage2._native_multigpu import plan_rank_sites
    x, pt, y = _port(native, 0, 2, _Q), _port(native, 10, 1, _Q[:2]), _port(native, 16, 2, _Q)
    poly = '!rns.poly<ctx=@ctx,basis=#rns.basis<ids=[17,97]>,domain=ntt>'
    mod = native.Module.parse(f'''module {{
      func.func @encode(%x: tensor<4xf64>) -> {poly} {{
        %a = "rns.encode_ckks"(%x) : (tensor<4xf64>) -> {pt.type}
        %b = "rns.pt_unpack"(%a) : ({pt.type}) -> {poly}
        %c = "rns.poly_neg"(%b) : ({poly}) -> {poly}
        return %c : {poly}
      }}
    }}''')
    assert mod.operation.verify()
    kernels, sites = [], []
    src = (2, 3, 0, 64)
    for i, name in enumerate(('rns.encode_ckks', 'rns.pt_unpack', 'rns.poly_neg')):
        op, = ops(mod, name)
        kernels.append(((op, 'coeff') if i == 0 else op, (op.operands[0].type,), (op.result.type,), 0, None))
        dst = _span(pt.offset + i*pt.size, pt.size)
        sites.append((i, f'k{i}', (1, 1, 1), (1, 1, 1), 0, [src, dst]))
        src = dst
    sites.append(_site(0, (x, pt, pt), (y,)))
    groups, *_ = plan_rank_sites(kernels, sites, _CTX, 8, 3, {(0, 0): [(2, 3, 0, 64)]*3},
                                 [(0, 0, x.size)], [(0, y.offset, y.size)], evks={}, tile_mappings=[{0: 0}, {}, {}, {}])
    (_, _, reads, _), = groups[-1]
    assert reads[3:6] == reads[6:] == (_span(pt.offset, 64), _span(pt.offset, 64), _span(pt.offset, 0))
    assert len(groups[1]) == 2  # both nonempty ranks still unpack the original arena value
    producers = {r: launch.bindings[-1] for _, r, launch in groups[0] if launch.name.startswith('hefra_ntt_')}
    for _, rank, launch in groups[1]:
        assert producers[rank] == launch.bindings[0] == reads[3 + rank]


def test_slot_materialization_precedes_the_whole_call(native):
    from hefra.stage2._native_multigpu import plan_rank_sites
    from hefra.stage2._native_residency import initialized_slots
    x, pt, y = _port(native, 0, 2, _Q), _port(native, 10, 1, _Q[:2]), _port(native, 12, 2, _Q)
    poly = '!rns.poly<ctx=@ctx,basis=#rns.basis<ids=[17,97]>,domain=ntt>'
    mod = native.Module.parse(f'''module {{
      func.func @copy(%x: {pt.type}) -> {poly} {{
        %p = "rns.pt_unpack"(%x) : ({pt.type}) -> {poly}
        return %p : {poly}
      }}
    }}''')
    assert mod.operation.verify()
    op, = ops(mod, 'rns.pt_unpack')
    entry = (op, (pt.type,), (op.result.type,), 0, None)
    copy = (0, 'k0', (1, 1, 1), (1, 1, 1), 0, [(2, 2, 0, pt.size), _span(pt.offset, pt.size)])
    views = {(0, 0): [(2, 2, 0, 64), (2, 2, 64, 64), (2, 2, 0, 0)]}
    sites = [copy, _site(0, (x, pt, pt), (y,))]
    groups, init, *_ = plan_rank_sites([entry], sites, _CTX, 8, 3, views, [(0, 0, x.size)],
                                       [(0, y.offset, y.size)], evks={})
    mappings = [{0: 0}, {}]
    assert initialized_slots(groups, mappings, {0: 0}) == {(0, 0): 0, (1, 0): 0}
    tasks, _, _, _ = schedule(groups, init, mappings, target(3), [dict(byte_length=pt.size)], [pt.size], [])
    call = tasks[-1]
    assert call.kind == 'buffer_call' and call.args[1][3:6] == call.args[1][6:]
    assert [t.rank for t in call.waits if t and t.kind == 'dispatch'] == [0, 1]
    assert all(any(dep and dep.kind == 'load' and dep.rank == t.rank for dep in t.waits)
               for t in call.waits if t)
