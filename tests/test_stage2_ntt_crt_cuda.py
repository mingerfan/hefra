"""Suffix-only inverse NTTs: typed Flow, static ABI, physical schedules and words."""
from collections import Counter
from hashlib import sha256
import json
import os
import re
import subprocess
from types import SimpleNamespace

import pytest

from oracle import rns_math as rns
from test_cpu_multicore import _context
from test_m2_multigpu_golden import _m2_target
from test_region_c2s_exec import _ids, build_signed, small
from test_stage2_cuda import PERSISTENT, ROOT, SIDECAR, TARGET, U32, U64, _catalog, _hck, _stage1, _wire_contract
from test_stage2_external_cuda import _read_bundle, _vm_calls
from test_stage2_mac_cuda import _scheduled
from test_stage2_multigpu import OFFLINE, _require_sm70, _verify
from test_stage2_ntt_crt import _U32, _U64, _module, _window
from test_stage2_pt_view import _audit

pytestmark = pytest.mark.skipif(os.getenv('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
_ALL = dict(cancel_ntt='on', madd='static', pt_view='resident', ks_digits='all', multi_mac='auto',
            ntt_mod_down='auto', ntt_rescale='auto')


@OFFLINE
@pytest.mark.parametrize('sm', [70, 80])
def test_static_cubin_and_spills(tmp_path, sm):
    from hefra._native.cuda_image import audit_cuda_cubin, validate_cuda_sidecar
    if sm == 70:
        _require_sm70()
    source = SIDECAR.with_name('rns_dispatch_kernels.cu')
    meta = validate_cuda_sidecar(SIDECAR, expected_source=source.name)
    entries = {k['entry_name']: k for k in meta['kernels']}
    nvcc, assembler = os.getenv('HEFRA_NVCC', 'nvcc'), os.getenv('HEFRA_PTXAS')
    cubin, ptx = tmp_path/'static.cubin', tmp_path/'static.ptx'
    if assembler:
        subprocess.run([nvcc, '--ptx', '-O3', f'-arch=compute_{sm}', source, '-o', ptx], check=True)
        cmd = [assembler, '-v', ptx]
    else:
        cmd = [nvcc, '--cubin', '-Xptxas=-v', source]
    report = subprocess.run([*cmd, '-O3', f'-arch=sm_{sm}', '-o', cubin], capture_output=True, text=True, check=True)
    assert not audit_cuda_cubin(cubin, sm, SIDECAR, expected_source=source.name)
    # Audit the whole image above; register budgets below concern the six new entries.
    for w, fmt in [(4, U32), (8, U64)]:
        raw = 'raw_bytes'
        for key, formats in [('center', [fmt, raw, fmt]), ('correct', [fmt, fmt, raw, raw, fmt]),
                             ('correct_add', [fmt, fmt, raw, raw, fmt, fmt])]:
            name = f'hefra_ntt_crt_{key}_u{8*w}'
            k = entries[name]
            assert (k['binding_count'], k['constant_count']) == (len(formats), 2)
            assert k['binding_access'] == ['RO']*(len(formats)-1) + ['RW']
            assert k['binding_format'] == formats and k['binding_min_align'] == [w]*len(formats)
            assert k['fixed_block_dim'] == [256, 1, 1] and not k['in_place_pairs'] and not k['max_dynamic_shared_bytes']
            assert re.search(rf'Function properties for {name}\s+0 bytes stack frame, 0 bytes spill stores, '
                             '0 bytes spill loads', report.stdout + report.stderr)


def test_old_sdk_disables_only_missing_profile(tmp_path):
    from hefra.stage2._native_fusion import FusionPolicy
    from hefra.stage2.native import _static_fusions
    meta = json.loads(SIDECAR.read_bytes())
    meta['kernels'] = [k for k in meta['kernels'] if k['entry_name'] != 'hefra_ntt_crt_center_u32']
    (tmp_path/SIDECAR.name).write_text(json.dumps(meta))
    policy = FusionPolicy(**_ALL)
    assert _static_fusions(policy, tmp_path, 8) == policy
    assert _static_fusions(policy, tmp_path, 4) == FusionPolicy(**(_ALL | dict(ntt_mod_down='off', ntt_rescale='off')))


@pytest.mark.parametrize('down,order', [('plain', ['mod_down', 'rescale_last']), ('add', ['rescale_last', 'mod_down'])])
def test_competing_branches_and_late_capture(down, order):
    from hefra.mlir import create_context, ir
    from hefra.stage2._native_fusion import FusionPolicy
    from hefra.stage2._native_mlir import _block, _host
    from hefra.stage2._native_ntt_crt import outline_ntt_crt
    from test_stage2_ntt_crt import _CTX
    with create_context(), ir.Location.unknown():
        m = _module('''
          %i = rns.intt %x : (!m) -> !mc
          %d = rns.mod_down %i : (!mc) -> !c
          %f = rns.ntt %d : (!c) -> !n
          %j = rns.intt %y : (!s) -> !sc
          %r = rns.rescale_last %j : (!sc) -> !c
          %g = rns.ntt %r : (!c) -> !n
          %out = rns.poly_add %f, %g : (!n, !n) -> !n''')
        m.operation.attributes['flow.affinity'] = ir.Attribute.parse('#flow.device_affinity<@gpu0,[0]>')
        outline_ntt_crt(m, _CTX, FusionPolicy(ntt_mod_down=down, ntt_rescale='last'))
        assert m.operation.verify()
        calls = [v.operation for v in _block(_host(m)).operations if v.operation.name == 'flow.dispatch']
        table = ir.SymbolTable(m.operation)
        assert [table[c.attributes['callee'].value[0]].attributes['hefra.ntt_crt'].value for c in calls] == order
        assert [len(c.operands) for c in calls] == [8, 9]
        assert calls[1].operands[-1].owner.operands[0].owner.operands[0] == calls[0].result


@pytest.mark.parametrize('width,primes', [(4, _U32), (8, _U64)])
@pytest.mark.parametrize('add', [False, True])
def test_center_boundaries_and_split_ports(width, primes, add):
    from hefra.mlir import create_context, ir
    from hefra.stage2._native_cuda_kernels import _Planner
    from hefra.stage2._native_fusion import FusionPolicy
    from hefra.stage2._native_mlir import _block, _host
    from hefra.stage2._native_ntt_crt import eval_ntt_crt_reference, outline_ntt_crt
    # p lies between the two retained primes; include a negative multiple
    # of the smaller q and residues near both ends of the physical word.
    n, p = 8, primes[1]
    dst = (17, max(primes))
    src = (*dst, p)
    ctx = dict(ring={'N': n}, ordered_P=[], working_prime_universe=[
        dict(id=i, value=q) for i, q in zip((97, 193, 113), src, strict=True)])
    with create_context(), ir.Location.unknown():
        m = _window('rescale_last', addends='%b, %f')
        m.operation.attributes['flow.affinity'] = ir.Attribute.parse('#flow.device_affinity<@gpu0,[0]>')
        if not add:
            # Keep the consumer but make it ineligible for absorption.
            _block(_host(m)).operations[-2].attributes['hefra.other'] = ir.UnitAttr.get()
        outline_ntt_crt(m, ctx, FusionPolicy(ntt_rescale='last'))
        call, = (v.operation for v in _block(_host(m)).operations if v.operation.name == 'flow.dispatch')
        exe = ir.SymbolTable(m.operation)[call.attributes['callee'].value[0]].operation
        entry = exe, tuple(v.type for v in tuple(call.operands)[7:]), (call.result.type,), 0, None
        planner = _Planner(ctx, width)
        row, fmt = planner.row, planner.fmt
        spans = [(2, fmt, 64, 3*row)] + [(0, fmt, 64, 2*row)]*add + [(0, fmt, 64+2*row, 2*row)]
        planner.site(entry, spans, None, None)
        inv, center, fwd, correct = planner.group
        assert inv.bindings[0] == (2, fmt, 64+2*row, row) and correct.bindings[0] == (2, fmt, 64, 2*row)
        assert center.constants == (n, p) and correct.constants == (n, 1)
        assert all(s.grid == (1, 2, 1) for s in (center, fwd, correct))
        assert not any('indices' in s.name or 'garner' in s.name for s in (*planner.init, *planner.group))
        assert planner.scratch.peak == 4*row and planner.scratch.end == 0
        with pytest.raises(ValueError, match='pointwise'):
            planner.site(entry, spans, 'not_a_pointwise_kernel', None)
        if add:
            assert correct.bindings[-2:] == tuple(spans[-2:])
            with pytest.raises(ValueError, match='overlapping'):
                planner.site(entry, [*spans[:-1], spans[1]], None, None)
        with pytest.raises(ValueError, match='extent'):
            planner.site(entry, [(2, fmt, 64, 2*row), *spans[1:]], None, None)

    values = (0, 1, p//2, p//2+1, p-1, 17, p-17, p-18)
    a = rns.ntt(rns.Poly.from_coeffs(values, src))
    z = rns.Poly(dst, tuple((q-1,)*n for q in dst), 'ntt') if add else None
    expected = rns.ntt(rns.rescale_basis(rns.intt(a), src, dst))
    if add:
        expected = rns.poly_add(expected, z)
    old, new = eval_ntt_crt_reference(a.limbs, src, dst, z.limbs if z else None, word_bytes=width)
    assert old == new == expected.limbs
    # Replay the unsigned center formula separately from Python's signed %.
    for q in dst:
        for d in values:
            neg = d > center.constants[1] >> 1
            mag = p-d if neg else d
            r = mag % q if mag >= q else mag
            assert (q-r if neg and r else r) == rns.center(d, p) % q


def _windows(sites, n, w):
    """Audit actual HDS spans in issue order, with constants from HDS or the v2 VM."""
    counts = Counter()
    row, suffix = n*w, f'_u{8*w}'
    for i, (name, bs, cs) in enumerate(sites):
        if not name.startswith('hefra_ntt_crt_correct'):
            continue
        add = name == 'hefra_ntt_crt_correct_add'+suffix
        k, r, m, pairs, *tail, out = bs
        b, d = out[3]//row, cs[1]
        assert cs == (n, d) and len(tail) == int(add) and out[0] == 0
        assert k[3] == r[3] == out[3] == b*row and (not tail or tail[0][3] == b*row)
        assert m[0] == pairs[0] == PERSISTENT and (m[3], pairs[3]) == (4*b*w, 2*b*d*w)
        assert all(rr != out[0] or off+size <= out[2] or out[2]+out[3] <= off for rr, _, off, size in bs[:-1])
        inv, *project, fwd = sites[i-(3 if d == 1 else 4):i]
        assert (inv[0], fwd[0]) == ('hefra_intt_rows'+suffix, 'hefra_ntt_rows'+suffix)
        assert inv[1][0] == (*k[:2], k[2]+b*row, d*row) and inv[1][-1][3] == d*row
        assert fwd[1][-1] == r and fwd[1][2] == m and fwd[1][0][3] == b*row
        assert inv[1][-1][0] == r[0] == fwd[1][0][0] == 1
        if d == 1:
            center, = project
            assert center[0] == 'hefra_ntt_crt_center'+suffix
            assert center[1] == [inv[1][-1], m, fwd[1][0]] and center[2][0] == n
        else:
            garner, lift = project
            assert (garner[0], lift[0]) == ('hefra_garner'+suffix, 'hefra_mod_up'+suffix)
            assert garner[2] == lift[2] == cs
            u, indices, ms, ps, work = garner[1]
            assert u == inv[1][-1] and (indices[3], ms[3], ps[3]) == (4*d, 4*w*d, 2*w*d*d)
            assert work[:2] == (1, 0) and work[3] == (d+1)*row
            assert lift[1] == [work, m, pairs, fwd[1][0]]
        counts[d, add] += 1
    return counts


def _compile(root, artifact, fmt, sm, policy, *, queues=True, **options):
    from hefra.stage2 import compile_stage2_cuda
    path = compile_stage2_cuda(artifact, root/'cuda', hw_query=TARGET[sm], residue_format=fmt,
                               param_store_dir=root/'params', ir_dump_dir=root, evk_content_ids=_ids,
                               encode_route='pt', async_queues=queues, pack_slabs=queues,
                               parameter_residency='resident', stage2_fusions=policy,
                               fuse_pointwise_nvptx=False, **options)
    data, _, section, plan = _read_bundle(path)
    meta = plan['metadata']
    if queues:
        sites, init, loads = _scheduled(path, root, sm, fmt)
        assert not loads
    else:
        _verify(data, fmt)
        *_, wire = _wire_contract(path, sm, fmt)
        eid, = meta['exec_meta_ids']
        exe = json.loads(section(eid, 'EXEC_META'))
        formats = {k['name']: k['formats'] for k in _hck(section(exe['cuda_meta_id'], 'RODATA'), sm)}
        calls = _vm_calls(section(meta['vm_code_id'], 'VM_CODE'), section(meta['imports_id'], 'IMPORTS'))
        sites, init = [], None
        for cmd, args in calls:
            if cmd.startswith('hal.dispatch'):
                name, _, _, bs = wire[args[0]]
                ports = [(r, f, off, size) for (r, off, size, _), f in zip(bs, formats[name], strict=True)]
                sites.append((name, ports, args[1:]))
    peak = max(off+size for _, bs, _ in sites for r, _, off, size in bs if r == 1)
    assert peak == int(meta['resources']['workspace_bytes'])
    return sites, init, peak


@OFFLINE
@pytest.mark.parametrize('n,fmt', [(8, U32), (32, U64)])
@pytest.mark.parametrize('mode', ['plain', 'add'])
def test_single_queue_v2(tmp_path, n, fmt, mode):
    artifact = _stage1(tmp_path, 'x4', fmt, _catalog(fmt) if n == 8 else _context(n, fmt))
    sites, _, peak = _compile(tmp_path, artifact, fmt, 80, _ALL | dict(ntt_mod_down=mode), queues=False)
    w, d, b = (4, 3, 7) if n == 8 else (8, 2, 4)
    counts = _windows(sites, n, w)
    assert counts[d, True] == (2 if mode == 'add' else 0)
    assert counts[d, False] + counts[d, True] == 4
    assert counts[1, False] == counts[1, True] == (2 if n == 32 else 0)
    assert peak == 2*b*n*w


@OFFLINE
@pytest.mark.parametrize('mode', ['plain', 'add'])
def test_c2s_small(small, tmp_path, mode):
    assert small.context.N == 64
    sites, _, _ = _compile(tmp_path, small, U64, 80, _ALL | dict(ntt_mod_down=mode),
                           allow_research=True, c2s0_only=True)
    assert _windows(sites, 64, 8) == {(11, False): 2}
    assert sum(name == 'hefra_mod_down_u64' for name, *_ in sites) == 3


@OFFLINE
@pytest.mark.parametrize('residency', ['resident', 'streaming'])
def test_sliced_pt_and_z_in_one_slab(tmp_path, monkeypatch, residency):
    """A and Z share a physical slot; A also has a later whole-value reader."""
    from hefra.mlir import create_context, ir
    from hefra.stage1._native_mlir import attr
    from hefra.stage2 import native
    from test_stage1_b47_gates import _small
    ctx = _small()
    src, dst = ctx.basis_at_level[-1], ctx.basis_at_level[-2]
    assert ctx.N == 8 and (len(src), len(dst)) == (6, 5)
    root = tmp_path/'s1'
    (root/'pt').mkdir(parents=True)

    def ref(name, basis):
        data = b'\x01\0\0\0' * (8*len(basis))
        digest = sha256(data).hexdigest()
        (root/'pt'/(digest+'.bin')).write_bytes(data)
        return (f'rns.pt_ref {{pt_id="{name}", sha256="{digest}", byte_len={len(data)}:i64}} : () -> '
                f'!rns.pt<ctx=@ctx, basis=#rns.basis<ids={list(basis)}>, domain=ntt, scale=1.0:f64>')

    with create_context():
        m = ir.Module.parse(f'''
        !a = !rns.poly<ctx=@ctx, basis=#rns.basis<ids={list(src)}>, domain=ntt>
        !ac = !rns.poly<ctx=@ctx, basis=#rns.basis<ids={list(src)}>, domain=coeff>
        !c = !rns.poly<ctx=@ctx, basis=#rns.basis<ids={list(dst)}>, domain=coeff>
        !b = !rns.poly<ctx=@ctx, basis=#rns.basis<ids={list(dst)}>, domain=ntt>
        !ct = !rns.ct<ctx=@ctx, keyset=@ks, basis=#rns.basis<ids={list(dst)}>, ncomp=2, domain=ntt, scale=1.0:f64>
        module {{ func.func @host(%x: !ct) -> !ct {{
          %parts:2 = rns.ct_unpack %x : (!ct) -> (!b, !b)
          %pz = {ref('z', dst)}
          %z = rns.pt_unpack %pz : (!rns.pt<ctx=@ctx, basis=#rns.basis<ids={list(dst)}>, domain=ntt, scale=1.0:f64>) -> !b
          %pa = {ref('a', src)}
          %a = rns.pt_unpack %pa : (!rns.pt<ctx=@ctx, basis=#rns.basis<ids={list(src)}>, domain=ntt, scale=1.0:f64>) -> !a
          %i = rns.intt %a : (!a) -> !ac
          %d = rns.rescale_last %i : (!ac) -> !c
          %f = rns.ntt %d : (!c) -> !b
          %o = rns.poly_add %f, %z : (!b, !b) -> !b
          %keep = rns.drop_limbs %a {{target_basis=#rns.basis<ids={list(dst)}>}} : (!a) -> !b
          %y = rns.poly_add %parts#1, %keep : (!b, !b) -> !b
          %out = rns.ct_pack %o, %y : (!b, !b) -> !ct
          return %out : !ct
        }} }}''')
        m.operation.attributes['rns.crypto_context'] = attr(ctx.to_dict())
        assert m.operation.verify()
    artifact = SimpleNamespace(root=root, module=m, context=ctx, manifest=dict(
        version=1, imports=[], host_pipeline=None, evks=[], numerical_status='Unknown', crypto_context=ctx.to_dict()))
    monkeypatch.setattr(native, 'verify_stage1_artifact', lambda *a, **kw: artifact)
    target = tmp_path/'two.toml'
    target.write_text(TARGET[80].read_text().replace('queues = 3', 'queues = 2'))
    path = native.compile_stage2_cuda(root, tmp_path/'cuda', hw_query=target, residue_format=U32,
                                      ir_dump_dir=tmp_path, param_store_dir=tmp_path/'params',
                                      async_queues=True, pack_slabs=True, num_slots=1,
                                      parameter_residency=residency, stage2_fusions=dict(ntt_rescale='last'),
                                      fuse_pointwise_nvptx=False)
    sites, init, loads = _scheduled(path, tmp_path, 80, U32)
    assert _windows(sites, 8, 4) == {(1, True): 1}
    copies = [bs for name, bs, _ in sites if 'pt_unpack' in name]
    if residency == 'streaming':
        assert len(copies) == 2 and not init and len(loads) == 1
        return
    assert not copies and len(init) == 1 and not loads
    slots = [b for _, bs, _ in sites for b in bs if 2 <= b[0] < PERSISTENT]
    # INTT suffix, correct prefix + Z, then drop_limbs over all of A.
    assert slots == [(2, 1, 352, 32), (2, 1, 192, 160), (2, 1, 0, 160), (2, 1, 192, 192)]


@OFFLINE
def test_cpu_and_mesh_keep_original_path(tmp_path):
    from hefra.stage2 import compile_stage2_cpu, compile_stage2_cuda
    a = _stage1(tmp_path, 'x4', U64, _catalog(U64))
    opts = dict(residue_format=U64, evk_content_ids=_ids, ir_dump_dir=tmp_path,
                stage2_fusions=dict(ntt_rescale='auto', ntt_mod_down='add'))
    compile_stage2_cpu(a, tmp_path/'cpu', **opts)
    assert 'hefra.ntt_crt' not in (tmp_path/'logical.flow.mlir').read_text()
    mesh = _m2_target(tmp_path, 80, 2, 'p2p')
    path = compile_stage2_cuda(a, tmp_path/'cuda', hw_query=mesh, **opts)
    sites, *_ = _audit(path, tmp_path, 80, U64, ranks=2)
    assert not any('ntt_crt' in name for name, _ in sites)
    assert any(name == 'hefra_mod_down_u64' for name, _ in sites)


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
    off = _ALL | dict(ntt_mod_down='off', ntt_rescale='off')
    old, init, before = _compile(tmp_path, artifact, U32, sm, off, allow_research=True)
    plain, _, _ = _compile(tmp_path, artifact, U32, sm, _ALL | dict(ntt_mod_down='plain'), allow_research=True)
    assert _windows(plain, 512, 4) == {(11, False): 132, (2, False): 2, (1, False): 21, (1, True): 1}
    sites, now, peak = _compile(tmp_path, artifact, U32, sm, None, allow_research=True)
    assert init == now and init and before == peak == 108*512*4
    assert _windows(sites, 512, 4) == {(11, False): 69, (11, True): 63, (2, False): 1, (2, True): 1,
                                      (1, False): 21, (1, True): 1}
    counts = Counter(name for name, *_ in sites)
    assert counts['hefra_mod_down_u32'] == 17 and counts['hefra_ntt_crt_center_u32'] == 22
    assert counts['hefra_pt_unpack_u32'] == 0
    assert counts['hefra_key_switch_inner_d4_u32'] == 55 and counts['hefra_key_switch_inner_d3_u32'] == 8
    assert counts['hefra_poly_mac8_u32'] == 72 and counts['hefra_poly_mac4_u32'] == 8
    assert Counter(name for name, *_ in old)['hefra_mod_down_u32'] == 151

    def rows(calls):
        return sum(bs[0][3]//2048 for name, bs, _ in calls if name == 'hefra_intt_rows_u32')

    assert rows(old) == 8891 and rows(plain) == rows(sites) == 8891-2354-667
