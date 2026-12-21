"""Static MAC4/MAC8: actual Flow captures, physical slots and HDS/HCK contracts."""
from collections import Counter
import os
from random import Random
import struct

import pytest

from test_m2_multigpu_golden import _async_hds
from test_region_c2s_exec import _ids, build_signed, small
from test_stage2_cuda import PERSISTENT, ROOT, TARGET, U32, U64, _wire_contract
from test_stage2_external_cuda import _read_bundle, _vm_calls
from test_stage2_mac_tree import _chain
from test_stage2_multigpu import OFFLINE, _require_sm70, _verify
from test_stage2_pt_view import _audit

pytestmark = pytest.mark.skipif(os.getenv('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


@pytest.mark.parametrize('k,width,mode,expected', [(4, 4, 'auto', [4]), (7, 8, '8', [4]), (8, 4, '4', [4, 4]),
                                                   (12, 8, 'auto', [8, 4]), (15, 4, '8', [8, 4])])
@pytest.mark.parametrize('residual,madd', [(True, 'off'), (False, 'static')])
def test_outlined_integer_replay(k, width, mode, expected, residual, madd):
    """Interpret the actual CUDA binding order, including C and scalar tails."""
    from hefra.mlir import create_context, ir
    from hefra.stage2._native_cuda_kernels import _Planner
    from hefra.stage2._native_fusion import FusionPolicy
    from hefra.stage2._native_mac import outline_mac_trees
    from hefra.stage2._native_mlir import _block, _host
    from hefra.stage2._native_simplify import contract_multiply_add_rns
    with create_context(), ir.Location.unknown():
        m = _chain(k, residual)
        m.operation.attributes['flow.affinity'] = ir.Attribute.parse('#flow.device_affinity<@gpu0,[0]>')
        _host(m).attributes['sym_name'] = ir.StringAttr.get('hefra_mac')
        contract_multiply_add_rns(m, mode=madd)
        outline_mac_trees(m, FusionPolicy(multi_mac=mode, madd=madd))
        assert m.operation.verify()
        qs = (4293918721 if width == 4 else 1152921504598720513, 97)
        ctx = dict(ring={'N': 8}, working_prime_universe=[dict(id=i, value=q) for i, q in zip((7, 3), qs)],
                   ordered_P=[])
        planner = _Planner(ctx, width)
        block = _block(_host(m))
        size = 16*width
        spans, data, widths = {}, {}, []
        rng = Random(41)

        def allocate(v):
            spans[v] = (0, planner.fmt, len(spans)*size, size)
            return spans[v]

        moduli = [q for q in qs for _ in range(8)]
        for arg in block.arguments:
            data[allocate(arg)] = [q-1 if i % 8 == 0 else rng.randrange(q) for i, q in enumerate(moduli)]
        *pairs, c = (data[spans[v]] for v in block.arguments)
        for view in block.operations:
            op = view.operation
            if op.name == 'arith.constant':
                continue
            if op.name == 'builtin.unrealized_conversion_cast':
                spans[op.result] = spans[op.operands[0]]
                continue
            if op.name == 'func.return':
                assert data[spans[op.operands[0]]] == [
                    (sum(pairs[t][i]*pairs[t+1][i] for t in range(0, 2*k, 2)) + (c[i] if residual else 0)) % q
                    for i, q in enumerate(moduli)]
                break
            out = allocate(op.result)
            if op.name == 'flow.dispatch':
                args = tuple(op.operands)[7:]
                symbol, _ = op.attributes['callee'].value
                exe = ir.SymbolTable(m.operation)[symbol].operation
                planner.flow(exe, [v.type for v in args], [op.result.type], tuple(spans[v] for v in args), (out,), None)
                site = planner.group.pop()
                count = (len(site.bindings)-3)//2
                assert site.name == f'hefra_poly_mac{count}_u{8*width}' and site.bindings[-1] == out
                assert site.constants == (8, int(bool(widths) or residual))
                widths.append(count)
                *factors, init, _, _ = site.bindings
                if not site.constants[1]:
                    assert init == factors[0]
                data[out] = [(sum(data[a][i]*data[b][i] for a, b in zip(factors[::2], factors[1::2])) +
                              (data[init][i] if site.constants[1] else 0)) % q for i, q in enumerate(moduli)]
            else:
                x, y, *z = [data[spans[v]] for v in op.operands]
                assert op.name in ('rns.poly_mul', 'rns.poly_add', 'rns.poly_madd')
                data[out] = [((x[i]+y[i]) if op.name == 'rns.poly_add' else x[i]*y[i]+(z[0][i] if z else 0)) % q
                             for i, q in enumerate(moduli)]
        assert widths == expected


def _compile(root, artifact, sm, fmt, mac, *, ks='all', queues=True, residency='resident', madd='static', **opts):
    from hefra.stage2 import compile_stage2_cuda
    return compile_stage2_cuda(artifact, root/'model.hefra', hw_query=TARGET[sm], residue_format=fmt,
                               param_store_dir=root/'params', ir_dump_dir=root, evk_content_ids=_ids,
                               allow_research=True, encode_route='pt', c2s0_only=artifact.context.N == 64,
                               async_queues=queues, pack_slabs=queues, parameter_residency=residency,
                               stage2_fusions=dict(cancel_ntt='on', madd=madd, ks_digits=ks, multi_mac=mac,
                                                   ntt_mod_down='off', ntt_rescale='off',
                                                   pt_view='auto' if residency == 'streaming' else 'resident'),
                               fuse_pointwise_nvptx=False, **opts)


def _scheduled(path, root, sm, fmt):
    # _audit verifies the native bundle, every HCK/HDS binding and alias,
    # then reopens Stream and HAL and checks read_slots against every range.
    sites, init, infer = _audit(path, root, sm, fmt)
    _, _, section, plan = _read_bundle(path)
    _, desc, order = _async_hds(section(plan['metadata']['dispatch_table_id'], 'RODATA'), 1)
    calls = []
    for i, (name, bindings) in zip(order, sites, strict=True):
        d = desc[i]
        if d.flags & 1:
            continue
        assert d.flags & 2
        constants = struct.unpack_from(f'<{d.nconst}Q', d.record, len(d.record)-8*d.nconst)
        calls.append((name, bindings, constants))
    return calls, init, infer


@OFFLINE
@pytest.mark.parametrize('fmt,mode,madd', [(U32, '4', 'static'), (U64, '8', 'off')])
def test_four_or_eight_distinct_resident_slabs(small, tmp_path, monkeypatch, fmt, mode, madd):
    from hefra.stage2 import _native_params
    assert small.context.N == 64
    size = 54*64*(4 if fmt == U32 else 8)
    monkeypatch.setattr(_native_params, 'SLAB_MAX_BYTES', size)  # exactly one QP item per slab
    path = _compile(tmp_path, small, 80, fmt, mode, madd=madd)
    sites, init, infer = _scheduled(path, tmp_path, 80, fmt)
    assert len(init) == 42 and not infer and not any('pt_unpack' in name for name, *_ in sites)
    chunks = [(bs, cs) for name, bs, cs in sites if name == f'hefra_poly_mac{mode}_{fmt.split("_")[1]}']
    assert len(chunks)*int(mode) == 64
    reads = Counter()
    for bs, (n, acc) in chunks:
        assert n == 64 and acc in (0, 1) and (acc or bs[-3] == bs[0])
        pt = [b for b in bs[:-3] if 2 <= b[0] < PERSISTENT]
        assert len(pt) == len({r for r, *_ in pt}) == int(mode)
        assert all(b[2:] == (0, size) for b in pt)
        reads.update(pt)
    assert len(reads) == 32 and set(reads.values()) == {2}
    if mode == '4':
        for (first, _), (second, cs) in zip(chunks[::2], chunks[1::2], strict=True):
            assert cs == (64, 1) and first[-1] == second[-3] != second[-1]


@OFFLINE
@pytest.mark.parametrize('residency', ['auto', 'streaming'])
def test_one_slot_preserves_scalar_schedule(small, tmp_path, monkeypatch, residency):
    from hefra.stage2 import _native_params
    monkeypatch.setattr(_native_params, 'SLAB_MAX_BYTES', 54*64*4)

    def run(mode):
        path = _compile(tmp_path, small, 80, U32, mode, residency=residency, num_slots=1)
        return _scheduled(path, tmp_path, 80, U32)
    sites, init, infer = run('auto')
    assert (sites, init, infer) == run('off') and not init and len(infer) == 42
    counts = Counter(name for name, *_ in sites)
    assert counts['hefra_poly_madd_u32'] == 56 and counts['hefra_pt_unpack_u32'] == 32
    assert not any('poly_mac' in name for name in counts)


@OFFLINE
def test_v2_repeated_chunks(small, tmp_path):
    path = _compile(tmp_path, small, 80, U64, '4', queues=False)
    data, _, section, plan = _read_bundle(path)
    _verify(data, U64)
    *_, sites = _wire_contract(path, 80, U64)
    meta = plan['metadata']
    calls = _vm_calls(section(meta['vm_code_id'], 'VM_CODE'), section(meta['imports_id'], 'IMPORTS'))
    chunks = [(sites[a[0]][3], a[1:]) for name, a in calls
              if name == 'hal.dispatch_c2' and sites[a[0]][0] == 'hefra_poly_mac4_u64']
    assert len(chunks) == 16
    for (first, _), (second, cs) in zip(chunks[::2], chunks[1::2], strict=True):
        assert cs == (64, 1) and first[-1][:3] == second[-3][:3]
        for bs in (first, second):
            r, off, size, write = bs[-1]
            assert write and all(rr != r or end+l <= off or off+size <= end for rr, end, l, _ in bs[:-1])


@OFFLINE
@pytest.mark.parametrize('sm', [70, 80])
def test_signed512_d3_all_fusions(tmp_path, monkeypatch, sm):
    if sm == 70:
        _require_sm70()
    monkeypatch.syspath_prepend(str(ROOT))
    from hefra.stage2 import _native_params
    artifact = build_signed(tmp_path, layers=3)
    assert artifact.context.N == 512
    monkeypatch.setattr(_native_params, 'SLAB_MAX_BYTES', 512 << 10)
    old, init, loads = _scheduled(_compile(tmp_path, artifact, sm, U32, 'off', ks='off'), tmp_path, sm, U32)
    new, now, infer = _scheduled(_compile(tmp_path, artifact, sm, U32, 'auto'), tmp_path, sm, U32)
    assert init == now and not loads and not infer
    counts = Counter(name for name, *_ in new)
    assert not counts['hefra_pt_unpack_u32']
    assert counts['hefra_key_switch_inner_d4_u32'] == 55 and counts['hefra_key_switch_inner_d3_u32'] == 8
    assert counts['hefra_poly_mac8_u32'] == 72 and counts['hefra_poly_mac4_u32'] == 8
    qp = Counter()
    for name, bs, cs in new:
        if 'key_switch_inner_d4' in name:
            n, stride, packed, acc = cs
            assert (n, packed, acc) == (512, 0x0003000200010000, 0)
            assert stride >= bs[-1][3]//2048
        if 'key_switch_inner_d4' in name or 'poly_mac' in name:
            rows = bs[-1][3]//2048
            if rows >= 52:
                qp[name, rows] += 1
    assert [qp['hefra_key_switch_inner_d4_u32', l] for l in (54, 53, 52)] == [11, 14, 14]
    assert [qp['hefra_poly_mac8_u32', l] for l in (54, 53, 52)] == [8, 14, 14]
    assert [qp['hefra_poly_mac4_u32', l] for l in (54, 53, 52)] == [0, 2, 2]
    # Ignore EVKs and the ABI's unused C=A0. The same canonical PT slices
    # must reach consumers with exactly the original multiplicities.
    def slices(sites):
        result = Counter()
        for name, bs, cs in sites:
            if 'key_switch' not in name:
                if 'poly_mac' in name and not cs[-1]:
                    bs = bs[:-3]
                result.update(b for b in bs if 2 <= b[0] < PERSISTENT)
        return result
    assert slices(new) == slices(old) and len(slices(new)) == 357
    assert len(old) - len(new) == 55*3 + 8*2 + (652 - 72 - 8*4)
