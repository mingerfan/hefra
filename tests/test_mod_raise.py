"""Centered working-basis lift: native Stage 1 handoff and HVM1 backends.

The offline default is SM80. Use HEFRA_CUDA_ARCH=70 with a Volta-capable
nvcc for the V100 matrix; GPU execution also needs HEFRA_TEST_CUDA_STAGE2=1.
"""
from hashlib import sha256
from math import prod
import os
import struct

import pytest

from oracle.crypto_context import scale_bits
from oracle.rns_math import Poly, centered_crt, ntt
from test_m0_golden import BUILTINS, U32, U64, _catalog, _flatten
from test_m2_multigpu_golden import _async_hds, _decode_hcg, _m2_target
from test_stage2_cuda import GPU
from test_stage2_multigpu import OFFLINE, _verify, cubin_cache

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
SCALE = 2**25 + .125


def _context(fmt, bottom):
    from hefra.stage1.native import CryptoContext
    n, q, p, _, _ = _catalog(fmt)
    if fmt == U64:
        # Leave a destination prime beyond the 130-bit three-prime bottom.
        q, p = q + p[:1], p[1:]
    dual = fmt == U32 and bottom > 1
    levels = tuple(q[:i] for i in range(bottom, len(q)+1, 2 if dual else 1))
    # No single KS digit suffices to reconstruct a multi-prime input.
    digits = tuple((m,) for m in levels[-1])
    return CryptoContext(n, levels[-1], p, levels, digits, 'dual' if dual else 'single', 'test-only-ternary')


def _artifact(path, ctx, invalid=None):
    from hefra.mlir import create_context, dialect_module, ir
    from hefra.stage1._native_analysis import Analysis
    from hefra.stage1._native_contracts import _basis_attr
    from hefra.stage1._native_mlir import attr
    from hefra.stage1.native import Profile, serialize_stage1_artifact

    def ct(basis):
        return ir.Type.parse(f'!rns.ct<ctx=@ctx0, keyset=@ks0, basis={_basis_attr(basis)}, '
                             f'ncomp=2, domain=ntt, scale={SCALE}:f64>')

    def poly(basis, domain):
        return ir.Type.parse(f'!rns.poly<ctx=@ctx0, basis={_basis_attr(basis)}, domain={domain}>')

    src = ctx.basis_at_level[1 if invalid == 'nonbottom' else 0]
    dst = ctx.basis_at_level[{'nontop': 1, 'bottom+P': 0}.get(invalid, -1)]
    raised = dst + ctx.ordered_P if invalid in ('bottom+P', 'top+P') else dst
    with create_context(), ir.Location.unknown():
        func, rns = dialect_module('func'), dialect_module('rns')
        module = ir.Module.create()
        module.operation.attributes['rns.crypto_context'] = attr(ctx.to_dict())
        with ir.InsertionPoint(module.body):
            fn = func.FuncOp('lift', ([ct(src)], [ct(dst)]))
            block = fn.add_entry_block()
        with ir.InsertionPoint(block):
            parts = []
            for x in rns.ct_unpack([poly(src, 'ntt')]*2, block.arguments[0]):
                y = rns.mod_raise(poly(raised, 'coeff'), rns.intt(poly(src, 'coeff'), x))
                if invalid == 'digit':
                    y.owner.attributes['digit_idx'] = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 0)
                if raised != dst:  # Keep the ciphertext port valid; reject the intermediate lift itself.
                    y = rns.drop_limbs(poly(dst, 'coeff'), y, _basis_attr(dst))
                parts.append(rns.ntt(poly(dst, 'ntt'), y))
            func.ReturnOp([rns.ct_pack(ct(dst), parts)])
        assert module.operation.verify()
        artifact = serialize_stage1_artifact(
            module, path, context=ctx, profile=Profile(bottom_scale=SCALE), raw_sources={},
            analysis=Analysis('Unknown', '%x: arbitrary residues', {}, {}, 'Unknown'),
            input_names=['x'], input_records=[dict(max_abs_bound=1., error=0.)], recipes=[], custom_contracts=[])
    assert artifact.module.operation.verify()
    face = artifact.manifest['interface']
    assert face['inputs'][0]['scale_bits'] == face['outputs'][0]['scale_bits'] == scale_bits(SCALE)
    assert not artifact.manifest['evks']
    return path


@pytest.mark.parametrize('invalid', ['nonbottom', 'nontop', 'bottom+P', 'top+P', 'digit'])
def test_gate_rejects_invalid_mod_raise(tmp_path, invalid):
    from hefra.stage1.native import Stage1Error
    # All these maps satisfy the structural ordered-prefix check.
    with pytest.raises(Stage1Error, match='mod_raise'):
        _artifact(tmp_path/'bad.s1', _context(U32, 3), invalid)


def _oracle(ctx):
    src, dst = ctx.basis_at_level[0], ctx.basis_at_level[-1]
    d = prod(src)
    h = d // 2  # h and h+1 encode the two extremal signed representatives.
    rows = ((0, 1, d-1, h-1, h, h+1, h+2, src[0]//2+1),
            (-h, -h-1, d+3, -7, src[0], -src[0], d//3, -d//5))
    inputs = [Poly.from_coeffs(row, src) for row in rows]
    lifted = [Poly.from_coeffs(centered_crt(x, src), dst) for x in inputs]
    return _flatten(map(ntt, inputs)), _flatten(map(ntt, lifted))


@pytest.mark.parametrize('fmt', [U32, U64])
@pytest.mark.parametrize('bottom', [1, 2, 3])
def test_cpu_mod_raise(tmp_path, fmt, bottom):
    from hefra.stage2 import compile_stage2_cpu, inspect_bundle, run_cpu_bundle
    ctx = _context(fmt, bottom)
    s1 = _artifact(tmp_path/'lift.s1', ctx)
    path = compile_stage2_cpu(s1, tmp_path/'lift.hefra', residue_format=fmt)
    plan, = inspect_bundle(path)['plans'].values()
    assert (plan['vm_format'], plan['metadata']['numerical_status']) == ('HVM1', 'Unknown')
    inputs, expected = _oracle(ctx)
    words, _, stats = run_cpu_bundle(path, inputs, residue_format=fmt, allowlist=BUILTINS,
                                     bundle_sha256=sha256(path.read_bytes()).digest(), output_words=len(expected))
    assert stats.invocations_completed == 1
    assert words == expected


@pytest.fixture(params=[(U64, 1), (U32, 3)], ids=['one-u64', 'three-u32'])
def cuda_program(request, tmp_path, cubin_cache, ranks, monkeypatch):
    from hefra.stage2 import compile_stage2_cuda
    fmt, bottom = request.param
    ctx = _context(fmt, bottom)
    s1 = _artifact(tmp_path/'lift.s1', ctx)
    sm = int(os.environ.get('HEFRA_CUDA_ARCH', '80'))
    transport = {1: None, 2: 'p2p', 3: 'host_staged', 8: 'p2p'}[ranks]
    target = _m2_target(tmp_path, sm, ranks, transport)
    with monkeypatch.context() as offline:
        offline.setenv('CUDA_VISIBLE_DEVICES', '')
        path = compile_stage2_cuda(s1, tmp_path/'lift.hefra', hw_query=target, residue_format=fmt,
                                   cache_dir=cubin_cache, async_queues=True)
    return path, ctx, fmt, sm


@OFFLINE
@pytest.mark.parametrize('ranks', [1, 2, 3, 8])
def test_offline_mod_raise(cuda_program, ranks):
    from hefra.stage2 import inspect_bundle
    path, ctx, fmt, sm = cuda_program
    image = path.read_bytes()
    _verify(image, fmt)
    report = inspect_bundle(path)
    plan, = report['plans'].values()
    meta = plan['metadata']
    sections = {r['id']: image[r['offset']:r['offset']+r['length']] for r in report['toc']}
    assert (plan['vm_format'], meta['resources']['target_sm'], plan['logical_ranks']) == ('HVM1', sm, list(range(ranks)))
    # The projection kernel is shared with ModUp, but both components must use
    # ALL bottom limbs on every destination rank, not just one digit owner.
    bottom = len(ctx.basis_at_level[0])
    _, desc, order = _async_hds(sections[meta['dispatch_table_id']], ranks)
    kernel = 'hefra_mod_up_u32' if fmt == U32 else 'hefra_mod_up_u64'
    sites = [desc[i] for i in order if desc[i].name == kernel]
    live = min(ranks, len(ctx.basis_at_level[-1]))
    assert sorted(s.rank for s in sites) == [rank for rank in range(live) for _ in range(2)]
    for site in sites:
        assert site.nconst == 2 and site.flags & 2  # static (N, number of CRT radices)
        assert struct.unpack('<QQ', site.record[-16:]) == (ctx.N, bottom)
    if ranks == 1:
        assert plan['collective_groups'] == 0
    else:
        res = meta['resources']
        row = dict(ranks=ranks, N=ctx.N, residue_format=fmt,
                   root_bytes=[int(res[k]) for k in ('arena_bytes', 'workspace_bytes')])
        records = _decode_hcg(sections[meta['collective_table_id']], plan['collective_groups'], row)
        assert [r.op for r in records[-2:]] == [4, 4]  # Gather both striped results.
        lifts = records[:-2]
        if live == ranks:
            assert [(r.op, r.root, r.limbs) for r in lifts] == [(1, k % ranks, 1) for k in range(bottom)] * 2
        else:
            # Empty destination ranks must not receive CRT rows. Local copies
            # stay on the device and are not HCG transfers.
            width = 4 if fmt == U32 else 8
            assert all(r.op == 5 and r.length == ctx.N * width for r in lifts)
            pairs = [(k % ranks, dst) for k in range(bottom) for dst in range(live) if k % ranks != dst]
            assert sorted((r.src, r.dst) for r in lifts) == sorted(pairs * 2)


@GPU
@pytest.mark.parametrize('ranks', [1, 2, 3])
def test_gpu_mod_raise(cuda_program, ranks):
    from hefra.stage2 import CUDA_ASYNC_BUILTINS, MULTIGPU_BUILTINS, run_multigpu_bundle
    from hefra.stage2._native_runtime import _discover_cuda_uuids
    path, ctx, fmt, sm = cuda_program
    try:
        uuids = _discover_cuda_uuids(sm, ranks)
    except RuntimeError as exc:
        if 'visible CUDA device(s)' not in str(exc):
            raise
        pytest.skip(str(exc))
    inputs, expected = _oracle(ctx)
    words, stats = run_multigpu_bundle(path, inputs, cuda_uuids=uuids, residue_format=fmt,
                                       allowlist=CUDA_ASYNC_BUILTINS if ranks == 1 else MULTIGPU_BUILTINS,
                                       bundle_sha256=sha256(path.read_bytes()).digest(), output_words=len(expected),
                                       poly_degree=ctx.N)
    assert stats.rank_count == ranks
    assert words == expected


def export_cases(root, work, sm, sizes):
    """Publish no-parameter HVM1 fixtures for the standalone M2 verifier."""
    from array import array
    import json
    import shutil
    from hefra.stage2 import compile_stage2_cpu, compile_stage2_cuda, inspect_bundle, run_cpu_bundle
    from test_m2_multigpu_golden import SCRIPT

    root.mkdir(parents=True, exist_ok=False)
    cases = []
    for fmt, bottom, code in ((U64, 1, 'Q'), (U32, 3, 'I')):
        ctx = _context(fmt, bottom)
        prefix = f'raise_{fmt.split("_")[1]}'
        src = _artifact(work/(prefix+'.s1'), ctx)
        inputs, expected = _oracle(ctx)
        cpu = compile_stage2_cpu(src, work/(prefix+'.hefra'), residue_format=fmt)
        words, _, _ = run_cpu_bundle(cpu, inputs, residue_format=fmt, allowlist=BUILTINS,
                                     bundle_sha256=sha256(cpu.read_bytes()).digest(), output_words=len(expected))
        assert words == expected
        for suffix, data in (('input', inputs), ('oracle', expected), ('cpu', words)):
            (root/f'{prefix}.{suffix}').write_bytes(array(code, data).tobytes())
        for ranks in sizes:
            for transport in ((None,) if ranks == 1 else ('p2p', 'host_staged')):
                name = f'{prefix}_{ranks}x_{transport or "local"}'
                target = _m2_target(work, sm, ranks, transport)
                path = compile_stage2_cuda(src, root/(name+'.hefra'), hw_query=target, residue_format=fmt,
                                           cache_dir=work/'cache', async_queues=True)
                image = path.read_bytes()
                _verify(image, fmt)
                report = inspect_bundle(path)
                plan = report['plans']['2']
                meta = plan['metadata']
                res = meta['resources']
                assert plan['param_index'] is None and res['target_sm'] == sm and plan['transport'] == transport
                assert plan['logical_ranks'] == list(range(ranks))
                vm = next(e['offset'] for e in report['toc'] if e['id'] == meta['vm_code_id'])
                assert image[vm:vm+5] == b'HVM1\x02' and image[vm+5] in (0, 1)
                cases.append(dict(name=name, suite='mod_raise', N=ctx.N, residue_format=fmt,
                                  inputs=[prefix+'.input'], expected=prefix+'.oracle', cpu_expected=prefix+'.cpu',
                                  input_limbs=[bottom], output_limbs=len(ctx.basis_at_level[-1]),
                                  bundle=path.name, bundle_sha256=sha256(image).hexdigest(), mounts=[],
                                  root_bytes=[int(res[k]) for k in ('arena_bytes', 'workspace_bytes', 'persistent_bytes')],
                                  export_ordinal=1-image[vm+5], output_spans=res.get('output_spans', []),
                                  ranks=ranks, logical_ranks=plan['logical_ranks'], target_sm=sm,
                                  transport={None: 0, 'host_staged': 1, 'p2p': 2}[transport]))
    shutil.copyfile(SCRIPT, root/SCRIPT.name)
    (root/'manifest.json').write_text(json.dumps(dict(version=1, cases=cases, target_sm=sm), indent=2))


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    import tempfile

    parser = argparse.ArgumentParser(description=export_cases.__doc__)
    parser.add_argument('--export', required=True, type=Path)
    parser.add_argument('--target-sm', required=True, type=int, choices=(70, 80))
    parser.add_argument('--ranks', required=True, nargs='+', type=int, choices=(1, 2, 3, 4, 8))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        export_cases(args.export, Path(tmp), args.target_sm, args.ranks)
