"""Stage 2 NTT cancellation: typed SSA, exact CPU words and physical CUDA sites."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import os

import pytest

from oracle import ckks, rns_math as rns
from oracle.crypto_context import CryptoContext
from test_m0_golden import BUILTINS, U32, U64, _evk_blob, _flatten
from test_stage1_b47_gates import B, _ct, _pairs, _small
from test_stage1_native import _block, _evaluate, _ops
from test_stage2_cuda import TARGET, _wire_contract
from test_stage2_multigpu import OFFLINE, _require_sm70, _verify

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')

_TYPES = '''
!c = !rns.poly<ctx=@ctx, basis=#rns.basis<ids=[7,3]>, domain=coeff>
!n = !rns.poly<ctx=@ctx, basis=#rns.basis<ids=[7,3]>, domain=ntt>
!ct = !rns.ct<ctx=@ctx, keyset=@ks, basis=#rns.basis<ids=[7,3]>, ncomp=2, domain=ntt, scale=2.0:f64>
'''


def _roundtrip(*, source='%s = rns.poly_neg %x : (!c) -> !c', forward='', inverse='', extra='', result='%i : !c'):
    from hefra.mlir import ir
    return ir.Module.parse(_TYPES + f'''
    module {{ func.func @host(%x: !c) -> ({result.split(':')[1]}) {{
      {source}
      %n = rns.ntt {'%s' if source else '%x'} {forward} : (!c) -> !n
      %i = rns.intt %n {inverse} : (!n) -> !c
      {extra}
      return {result}
    }} }}''')


def test_off_and_invalid_modes():
    from hefra.stage2._native_simplify import cancel_inverse_pairs
    stats = {'untouched': 1}
    assert cancel_inverse_pairs(None, stats=stats) == 0 and stats == {'untouched': 1}
    with pytest.raises(ValueError, match='cancel_ntt'):
        cancel_inverse_pairs(None, mode='static')


@pytest.mark.parametrize('extra,result,pairs,bypasses', [
    ('', '%i : !c', 1, 0),
    ('%z = rns.poly_neg %n : (!n) -> !n', '%i, %z : !c, !n', 0, 1),
    ('%j = rns.intt %n : (!n) -> !c', '%i, %j : !c, !c', 1, 1),
    ('%m = rns.ntt %i : (!c) -> !n\n%j = rns.intt %m : (!n) -> !c', '%j : !c', 2, 0),
], ids=['single', 'shared', 'two-inverses', 'chain'])
def test_cancel_direct_edges(extra, result, pairs, bypasses):
    from hefra.mlir import create_context
    from hefra.stage2._native_simplify import cancel_inverse_pairs
    with create_context():
        m = _roundtrip(extra=extra, result=result)
        stats = {}
        assert cancel_inverse_pairs(m, mode='on', stats=stats) == pairs+bypasses
        assert stats == dict(pairs_deleted=pairs, bypasses_deleted=bypasses,
                             ntts_erased=pairs, intts_erased=pairs+bypasses)
        assert m.operation.verify() and not _ops(m, 'rns.intt')
        src = _block(m).operations[0].result
        ret = _block(m).operations[-1]
        assert ret.operands[0] == src
        if not pairs:
            ntt, = _ops(m, 'rns.ntt')
            assert ret.operands[1].owner.operands[0] == ntt.result and ntt.operands[0] == src
        else:
            assert not _ops(m, 'rns.ntt') and all(v == src for v in ret.operands)
        assert cancel_inverse_pairs(m, mode='auto') == 0


def test_fanout_checks_affinity_per_inverse():
    from hefra.mlir import create_context, ir
    from hefra.stage2._native_simplify import cancel_inverse_pairs
    with create_context():
        m = _roundtrip(inverse='{affinity=#flow.device_affinity<@gpu0,[0]>}',
                       extra='%j = rns.intt %n {flow.affinity=#flow.device_affinity<@gpu1,[0]>} : (!n) -> !c',
                       result='%i, %j : !c, !c')
        m.operation.attributes['flow.affinity'] = ir.Attribute.parse('#flow.device_affinity<@gpu0,[0]>')
        assert cancel_inverse_pairs(m, mode='auto') == 1
        src, ntt, inv, ret = _block(m).operations
        assert inv.operands[0] == ntt.result and tuple(ret.operands) == (src.result, inv.result)


def test_two_centered_divisions_remain_separate():
    from hefra.mlir import create_context, ir
    from hefra.stage2._native_simplify import cancel_inverse_pairs
    with create_context():
        m = ir.Module.parse(_TYPES + '''
        !a = !rns.poly<ctx=@ctx, basis=#rns.basis<ids=[7,3,11,2]>, domain=coeff>
        !b = !rns.poly<ctx=@ctx, basis=#rns.basis<ids=[7]>, domain=coeff>
        module { func.func @host(%x: !a) -> !b {
          %p = rns.rescale_basis %x : (!a) -> !c
          %t = rns.ntt %p : (!c) -> !n
          %i = rns.intt %t : (!n) -> !c
          %q = rns.rescale_last %i : (!c) -> !b
          return %q : !b
        } }''')
        assert cancel_inverse_pairs(m, mode='auto') == 1
        first, second, ret = _block(m).operations
        assert (first.operation.name, second.operation.name) == ('rns.rescale_basis', 'rns.rescale_last')
        assert second.operands[0] == first.result and ret.operands[0] == second.result


@pytest.mark.parametrize('options', [
    dict(source=''),  # A bare polynomial argument has no Gate 1B host range contract.
    dict(source='%s = builtin.unrealized_conversion_cast %x : !c to !c'),
    dict(inverse='{hefra.scale=3.0:f64}'),
    dict(forward='{affinity=#flow.device_affinity<@gpu0,[0]>}',
         inverse='{flow.affinity=#flow.device_affinity<@gpu1,[0]>}'),
    dict(forward='{flow.affinity=#flow.device_affinity<@gpu0,[1]>}'),
    dict(inverse='{affinity=#flow.device_affinity<@gpu0,[0]>, flow.affinity=#flow.device_affinity<@gpu0,[1]>}'),
], ids=['unverified-input', 'unknown-source', 'scale-annotation', 'different-device', 'one-sided', 'ambiguous'])
def test_no_unproven_cancellation(options):
    from hefra.mlir import create_context
    from hefra.stage2._native_simplify import cancel_inverse_pairs
    with create_context():
        m = _roundtrip(**options)
        before = str(m)
        assert cancel_inverse_pairs(m, mode='on') == 0 and str(m) == before


def test_no_lookthrough_across_packed_scale_external_call_or_reordered_basis():
    from hefra.mlir import create_context, ir
    from hefra.stage2._native_simplify import cancel_inverse_pairs
    with create_context():
        m = ir.Module.parse(_TYPES + '''
        !rev = !rns.poly<ctx=@ctx, basis=#rns.basis<ids=[3,7]>, domain=ntt>
        !out = !rns.poly<ctx=@ctx, basis=#rns.basis<ids=[3,7]>, domain=coeff>
        !src = !rns.ct<ctx=@ctx, keyset=@ks, basis=#rns.basis<ids=[7,3]>, ncomp=2, domain=ntt, scale=1.0:f64>
        module { func.func @host(%x: !src) -> (!c, !c, !out) {
          %parts:2 = rns.ct_unpack %x : (!src) -> (!n, !n)
          %s = rns.intt %parts#0 : (!n) -> !c
          %n = rns.ntt %s : (!c) -> !n
          %p = rns.ct_pack %n, %n : (!n, !n) -> !ct
          %a:2 = rns.ct_unpack %p : (!ct) -> (!n, !n)
          %i = rns.intt %a#0 : (!n) -> !c
          %e = rns.opaque_call %p {callee="external", contract_sha256="DIGEST"} : (!ct) -> !ct
          %b:2 = rns.ct_unpack %e : (!ct) -> (!n, !n)
          %j = rns.intt %b#1 : (!n) -> !c
          %r = rns.drop_limbs %n {target_basis=#rns.basis<ids=[3,7]>} : (!n) -> !rev
          %k = rns.intt %r : (!rev) -> !out
          return %i, %j, %k : !c, !c, !out
        } }'''.replace('DIGEST', 'a'*64))
        before = str(m)
        assert cancel_inverse_pairs(m, mode='auto') == 0 and str(m) == before


@pytest.mark.parametrize('fmt', [U32, U64])
def test_cpu_shared_intermediate_at_rounding_boundaries(tmp_path, fmt):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Profile, compile_stage1
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    c = replace(_small(), N=32)
    q = c.working_prime_universe
    d, h = q[-1], q[-2]//2
    scale = float(d*q[-2])*B

    @fhe_func(logN=5, input_types=[_ct(4, scale)], input_bounds={'x': .5})
    def graph(x):
        mid = fhe.rescale_next(x)
        return mid, fhe.rescale_next(mid)

    # Expose the first quotient at its actual higher scale. Each component
    # must retain its NTT for the return but not re-read it for division two.
    artifact = compile_stage1(graph, tmp_path/'shared.s1', context=c, profile=Profile(bottom_scale=B, drift_band=32.))
    ctx = CryptoContext(c.N, q, c.ordered_P, c.basis_at_level, c.digit_partition)
    values = [a*d+b for a in (0, 1, -1, h-1, h, h+1, -h, -h-1) for b in (0, d-1, d//2, d//2+1)]
    x = ckks.Ciphertext(tuple(rns.ntt(rns.Poly.from_coeffs(v, q, ctx)) for v in (values, values[::-1])), scale, 0)
    expected = [_flatten(ct.components) for ct in _evaluate(artifact, [x])]
    for mode in ('off', 'on'):
        path = compile_stage2_cpu(artifact, tmp_path/(mode+'.hefra'), residue_format=fmt,
                                  stage2_fusions={'cancel_ntt': mode}, ir_dump_dir=tmp_path/mode)
        flow = (tmp_path/mode/'logical.flow.mlir').read_text()
        assert flow.count('rns.ntt') == flow.count('rns.rescale_last') == 4
        assert flow.count('rns.intt') == (4 if mode == 'off' else 2)
        out, _, _ = run_cpu_bundle(path, _flatten(x.components), allowlist=BUILTINS, residue_format=fmt,
                                   bundle_sha256=sha256(path.read_bytes()).digest(),
                                   output_words=[len(words) for words in expected])
        assert list(out) == expected


@pytest.fixture(scope='module')
def pairs(tmp_path_factory):
    # Two real Gate 1B-checked double rescales, with different output scales.
    from hefra.stage1 import compile_stage1
    ctx = _small()
    return compile_stage1(_pairs(ctx), tmp_path_factory.mktemp('pairs')/'model.s1', context=ctx)


@pytest.mark.parametrize('fmt', [U32, U64])
def test_cpu_every_residue(pairs, tmp_path, fmt):
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    c = pairs.context
    ctx = CryptoContext(c.N, c.working_prime_universe, c.ordered_P, c.basis_at_level, c.digit_partition)
    sk = ckks.keygen(ctx, 20)
    rk = ckks.evk_gen_relin(sk, ctx, 21)
    inputs = [ckks.encrypt(slots, c.working_prime_universe, B, sk, ctx, seed) for slots, seed in
              [((-.375, .125, .25, -.5), 22), ((.25, -.375, .5, -.125), 23)]]
    expected = [_flatten(ct.components) for ct in _evaluate(pairs, inputs, {'ks0.relin': rk})]
    blob = _evk_blob(rk, fmt)
    digest = sha256(blob).hexdigest()
    key = tmp_path/'relin.bin'
    key.write_bytes(blob)
    for name, policy in [('legacy', {'cancel_ntt': 'off', 'madd': 'off'}), ('default', None),
                         ('cancel', {'cancel_ntt': 'on'}), ('both', {'cancel_ntt': 'auto', 'madd': 'auto'})]:
        store = tmp_path/name
        path = compile_stage2_cpu(pairs, tmp_path/(name+'.hefra'), residue_format=fmt, stage2_fusions=policy,
                                  evk_content_ids={'ks0.relin': digest}, param_store_dir=store, ir_dump_dir=store)
        flow = (store/'logical.flow.mlir').read_text()
        assert flow.count('rns.rescale_last') == 8
        assert flow.count('rns.intt') == (14 if name == 'legacy' else 10)
        out, _, stats = run_cpu_bundle(path, *(_flatten(x.components) for x in inputs), allowlist=BUILTINS,
                                       residue_format=fmt, bundle_sha256=sha256(path.read_bytes()).digest(),
                                       param_store_dir=store, mounts={('evk', digest): key})
        assert list(out) == expected and stats.live_allocations == 0


@OFFLINE
@pytest.mark.parametrize('sm', [70, 80])
def test_cuda_exact_transform_sites(pairs, tmp_path, sm):
    from hefra.stage2 import compile_stage2_cuda
    if sm == 70:
        _require_sm70()

    def launches(name, policy):
        path = compile_stage2_cuda(pairs, tmp_path/(name+'.hefra'), hw_query=TARGET[sm], residue_format=U32,
                                   stage2_fusions=policy, evk_content_ids={'ks0.relin': 'ab'*32},
                                   param_store_dir=tmp_path/name, async_queues=False, fuse_pointwise_nvptx=False)
        _verify(path.read_bytes(), U32)
        *_, sites = _wire_contract(path, sm, U32)
        return Counter(kernel for kernel, init, *_ in sites if not init)

    old = launches('legacy', {'cancel_ntt': 'off', 'madd': 'off', 'pt_view': 'off',
                              'ntt_mod_down': 'off', 'ntt_rescale': 'off'})
    new = launches('cancel', {'cancel_ntt': 'on', 'madd': 'off', 'pt_view': 'off',
                              'ntt_mod_down': 'off', 'ntt_rescale': 'off'})
    default = launches('default', None)
    # N=8 uses one row launch per direction, not a rows + cols pair.
    assert old['hefra_ntt_rows_u32'] == 18 and old['hefra_intt_rows_u32'] == 14
    assert new['hefra_rescale_last_u32'] == 8
    assert old == new + Counter(hefra_ntt_rows_u32=4, hefra_intt_rows_u32=4)
    assert default['hefra_ntt_rows_u32'] == new['hefra_ntt_rows_u32']
    assert default['hefra_intt_rows_u32'] == new['hefra_intt_rows_u32']
