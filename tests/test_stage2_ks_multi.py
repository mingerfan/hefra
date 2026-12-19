"""Multi-digit KeySwitch: projected row coordinates and both single-rank wire paths."""
from random import Random
import struct
from types import SimpleNamespace

import pytest

from test_m2_multigpu_golden import _async_hds, _m2_target
from test_stage2_cuda import TARGET, U32, U64, _wire_contract
from test_stage2_external_cuda import _read_bundle, _vm_calls
from test_stage2_ks_storage import Q, USES, _key, _mock_artifact
from test_stage2_multigpu import OFFLINE, _verify
from test_stage2_pt_view import _audit


def _switch(width, positions, cap, *, alias=False):
    from hefra.stage2._native_cuda_kernels import _Planner
    qs = (4293918721, 97, 193) if width == 4 else (1152921504598720513, 97, 193)
    p = _Planner(dict(ring={'N': 8}, working_prime_universe=qs, ordered_P=[]), width)
    size = 2*p.row
    # The physical file IDs aren't the u16 positions. The live basis also
    # skips a column in the uploaded layout.
    layout = SimpleNamespace(basis=qs, digits=range(31, 31+3*(max(positions)+1), 3))
    layout.size = 2*p.row*len(qs)*len(layout.digits)
    spans = [(0, p.fmt, size*i, size) for i in range(len(positions)+2)]
    digits = [(span, layout.digits[i]) for span, i in zip(spans[:-2], positions, strict=True)]
    outs = (spans[-3] if alias else spans[-2], spans[-1])
    p.key_switch(digits, (2, p.fmt, 64, layout.size), layout, outs, qs[::2], max_digits=cap)
    return p, layout, spans


@pytest.mark.parametrize('width', [4, 8])
@pytest.mark.parametrize('count,cap,sizes', [(1, 4, [1]), (2, 4, [2]), (3, 4, [3]), (4, 4, [4]),
                                             (5, 4, [4, 1]), (6, 4, [4, 2]), (6, 3, [3, 3]),
                                             (5, 2, [2, 2, 1]), (3, 1, [1, 1, 1])])
def test_chunks_and_integer_replay(width, count, cap, sizes):
    positions = [5, 0, 2, 7, 4, 1][:count]
    planner, layout, spans = _switch(width, positions, cap)
    assert len(planner.group) == len(sizes)
    rng = Random(13)
    n, limbs = planner.n, len(layout.basis)
    words = {s: [rng.randrange(q) for q in layout.basis[::2] for _ in range(n)] for s in spans[:-2]}
    key = [rng.randrange(q) for _ in layout.digits for q in layout.basis for _ in range(2*n)]
    out = [[None]*(2*n) for _ in range(2)]
    start = 0
    for site, d in zip(planner.group, sizes, strict=True):
        tag = f'_d{d}' if d > 1 else ''
        assert site.name == f'hefra_key_switch_inner{tag}_u{width*8}'
        assert site.bindings[:d] == tuple(spans[start:start+d])
        assert site.bindings[d] == (2, planner.fmt, 64, layout.size)
        assert site.bindings[-2:] == tuple(spans[-2:])
        assert site.access == (0,)*(d+3)+(1, 1)
        packed = sum(pos << (16*t) for t, pos in enumerate(positions[start:start+d]))
        assert site.constants == (n, limbs, packed, int(start != 0))
        assert site.aligns == (width,)*(d+1)+(4, width, width, width)
        assert site.grid == (1, 2, 1)
        for k in range(2*n):
            idx, j = 2*(k//n), k % n
            for c in range(2):
                value = out[c][k] if site.constants[-1] else 0
                for t, s in enumerate(site.bindings[:d]):
                    i = (site.constants[2] >> (16*t)) & 65535
                    value += words[s][k]*key[(i*limbs+idx)*2*n+c*n+j]
                out[c][k] = value % layout.basis[idx]
        start += d
    assert start == count
    for c in range(2):
        for k in range(2*n):
            idx = 2*(k//n)
            assert out[c][k] == sum(words[spans[i]][k]*key[((pos*limbs+idx)*2+c)*n+k%n]
                                    for i, pos in enumerate(positions)) % layout.basis[idx]


def test_no_truncation_or_cross_chunk_overwrite():
    planner, *_ = _switch(4, [0, 1, 9, 65535], 4)
    assert planner.group[0].constants[2] == 0xffff000900010000
    with pytest.raises(ValueError, match='16 bits'):
        _switch(4, [0, 65536], 4)
    with pytest.raises(ValueError, match='overlapping'):
        _switch(4, list(range(6)), 4, alias=True)
    with pytest.raises(ValueError, match='width'):
        _switch(4, [0], 5)


@OFFLINE
@pytest.mark.parametrize('fmt', [U32, U64])
@pytest.mark.parametrize('queues,ranks', [(False, 1), (True, 1), (True, 2)])
def test_projected_ks_bundle(tmp_path, monkeypatch, fmt, queues, ranks):
    from hefra.stage2 import compile_stage2_cuda
    s1, ids, _ = _mock_artifact(tmp_path, monkeypatch, fmt)
    target = TARGET[80] if ranks == 1 else _m2_target(tmp_path, 80, ranks, 'p2p')
    path = compile_stage2_cuda(s1, tmp_path/'ks.hefra', hw_query=target, residue_format=fmt,
                               evk_content_ids=ids, async_queues=queues, fuse_pointwise_nvptx=False,
                               param_store_dir=tmp_path/'params', ir_dump_dir=tmp_path,
                               stage2_fusions={'ks_digits': '3', 'multi_mac': 'auto'})
    data, _, section, plan = _read_bundle(path)
    meta = plan['metadata']
    if queues:
        _audit(path, tmp_path, 80, fmt, ranks)
        _, desc, order = _async_hds(section(meta['dispatch_table_id'], 'RODATA'), ranks)
        switches = [(desc[i].name, struct.unpack('<4Q', desc[i].record[-32:])) for i in order
                    if desc[i].name.startswith('hefra_key_switch_inner')]
        if ranks > 1:
            assert switches and not any('_inner_d' in name for name, _ in switches)
            return
    else:
        _verify(data, fmt)
        *_, sites = _wire_contract(path, 80, fmt)
        calls = _vm_calls(section(meta['vm_code_id'], 'VM_CODE'), section(meta['imports_id'], 'IMPORTS'))
        switches = [(sites[a[0]][0], a[1:]) for cmd, a in calls
                    if cmd == 'hal.dispatch_c4' and sites[a[0]][0].startswith('hefra_key_switch_inner')]
    expected = []
    for name, level in USES:
        ctx = _key(name).ctx
        full = max(k for key, k in USES if name == key) + len(ctx.ordered_P)
        count = len(ctx.active_digits(Q[:level]))
        for start in range(0, count, 3):
            size = min(3, count-start)
            tag = f'_d{size}' if size > 1 else ''
            packed = sum((start+i) << (16*i) for i in range(size))
            expected.append((f'hefra_key_switch_inner{tag}_{fmt.split("_")[1]}', (8, full, packed, int(start != 0))))
    assert switches == expected
