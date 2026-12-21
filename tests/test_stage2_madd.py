"""Single-use modular MADD contraction before Flow outlining and arena packing."""
from collections import Counter
from hashlib import sha256
import os

import pytest

from oracle import ckks
from test_m0_golden import BUILTINS, U32, U64, _evk_blob, _flatten
from test_stage1_native import SLOTS, _block, _catalog, _evaluate, _ops
from test_stage2_cuda import TARGET, _wire_contract
from test_stage2_multigpu import OFFLINE, _require_sm70, _verify

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def _module(body):
    from hefra.mlir import ir
    return ir.Module.parse('''
    !p = !rns.poly<ctx=@ctx, basis=#rns.basis<ids=[7,3]>, domain=ntt>
    module { func.func @host(%a: !p, %b: !p, %c: !p) -> !p {
    ''' + body + '''
      return %out : !p
    } }''')


def test_off_and_invalid_modes():
    from hefra.stage2._native_simplify import contract_multiply_add_rns
    stats = {'untouched': 1}
    assert contract_multiply_add_rns(None, mode='off', stats=stats) == 0 and stats == {'untouched': 1}
    with pytest.raises(ValueError, match='madd'):
        contract_multiply_add_rns(None, mode='on')


@pytest.mark.parametrize('operands', ['%p, %y', '%y, %p'])
def test_left_or_right_at_consumer(operands):
    from hefra.mlir import create_context
    from hefra.stage2._native_simplify import contract_multiply_add_rns
    with create_context():
        m = _module('''
          %p = rns.poly_mul %a, %b {affinity=#flow.device_affinity<@gpu1,[1]>} : (!p,!p) -> !p
          %y = rns.poly_neg %c : (!p) -> !p
          %out = rns.poly_add ''' + operands + ''' {flow.affinity=#flow.device_affinity<@gpu1,[1]>} : (!p,!p) -> !p''')
        placement = _block(m).operations[-2].attributes['flow.affinity']
        stats = {}
        assert contract_multiply_add_rns(m, stats=stats) == 1 and stats == {'contracted': 1}
        neg, madd, ret = _block(m).operations
        a, b, _ = _block(m).arguments
        assert madd.operation.name == 'rns.poly_madd' and tuple(madd.operands) == (a, b, neg.result)
        assert madd.attributes['flow.affinity'] == placement
        assert ret.operands[0] == madd.result and m.operation.verify()
        assert contract_multiply_add_rns(m, mode='static') == 0


def test_double_product_and_existing_madd():
    from hefra.mlir import create_context
    from hefra.stage2._native_simplify import contract_multiply_add_rns
    with create_context():
        m = _module('''
          %p = rns.poly_mul %a, %b : (!p,!p) -> !p
          %q = rns.poly_mul %b, %c : (!p,!p) -> !p
          %s = rns.poly_add %p, %q : (!p,!p) -> !p
          %t = rns.poly_mul %s, %a : (!p,!p) -> !p
          %u = rns.poly_add %c, %t : (!p,!p) -> !p
          %out = rns.poly_madd %a, %b, %u : (!p,!p,!p) -> !p''')
        native, = _ops(m, 'rns.poly_madd')
        assert contract_multiply_add_rns(m, mode='static') == 2
        a, b, c = _block(m).arguments
        q, = _ops(m, 'rns.poly_mul')
        first, second, last = _ops(m, 'rns.poly_madd')
        assert tuple(q.operands) == (b, c) and tuple(first.operands) == (a, b, q.result)
        assert tuple(second.operands) == (first.result, a, c)
        assert last == native and tuple(last.operands) == (a, b, second.result)
        assert not _ops(m, 'rns.poly_add') and m.operation.verify()


def test_shared_left_product_does_not_hide_single_use_right():
    from hefra.mlir import create_context
    from hefra.stage2._native_simplify import contract_multiply_add_rns
    with create_context():
        m = _module('''
          %p = rns.poly_mul %a, %b : (!p,!p) -> !p
          %q = rns.poly_mul %b, %c : (!p,!p) -> !p
          %s = rns.poly_add %p, %q : (!p,!p) -> !p
          %out = rns.poly_sub %s, %p : (!p,!p) -> !p''')
        assert contract_multiply_add_rns(m) == 1
        p, madd, sub, _ = _block(m).operations
        a, b, c = _block(m).arguments
        assert tuple(p.operands) == (a, b) and tuple(madd.operands) == (b, c, p.result)
        assert tuple(sub.operands) == (madd.result, p.result)


@pytest.mark.parametrize('tail', [
    '%out = rns.poly_add %p, %p : (!p,!p) -> !p',
    '%y = rns.poly_neg %p : (!p) -> !p\n%out = rns.poly_add %p, %y : (!p,!p) -> !p',
    '%out = rns.poly_add %p, %c {affinity=#flow.device_affinity<@gpu0,[1]>} : (!p,!p) -> !p',
    '%out = rns.poly_add %p, %c {flow.affinity=#flow.device_affinity<@gpu1,[0]>} : (!p,!p) -> !p',
    '%out = rns.poly_add %p, %c {affinity="invalid"} : (!p,!p) -> !p',
], ids=['same-add-twice', 'fanout', 'other-queue', 'other-device', 'malformed'])
def test_shared_or_different_affinity(tail):
    from hefra.mlir import create_context
    from hefra.stage2._native_simplify import contract_multiply_add_rns
    with create_context():
        m = _module('%p = rns.poly_mul %a, %b {affinity=#flow.device_affinity<@gpu0,[0]>} : (!p,!p) -> !p\n' + tail)
        before = str(m)
        assert contract_multiply_add_rns(m) == 0 and str(m) == before


@pytest.fixture(scope='module', params=[U32, U64])
def product(request, tmp_path_factory):
    """The c0 product is consumed only *after* key switching. c1 has a native MADD."""
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Profile, compile_stage1
    fmt = request.param
    ctx, oracle = _catalog(dual=fmt == U32)
    profile = Profile(bottom_scale=ctx.divisor(1))

    @fhe_func(logN=3, input_bounds={'x': .5, 'y': .5})
    def graph(x: fhe.Ciphertext, y: fhe.Ciphertext):
        return fhe.relin(fhe.mul(x, y))

    artifact = compile_stage1(graph, tmp_path_factory.mktemp('product')/'model.s1', context=ctx, profile=profile)
    return artifact, fmt, oracle, ctx.ladder(profile.bottom_scale)[-1]


def test_cpu_every_residue(product, tmp_path):
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    artifact, fmt, ctx, scale = product
    sk = ckks.keygen(ctx, 17)
    rk = ckks.evk_gen_relin(sk, ctx, 31)
    inputs = [ckks.encrypt(slots, ctx.basis_at_level[-1], scale, sk, ctx, seed) for slots, seed in
              [(SLOTS, 23), (SLOTS[::-1], 29)]]
    expected, = _evaluate(artifact, inputs, {'ks0.relin': rk})
    blob = _evk_blob(rk, fmt)
    digest = sha256(blob).hexdigest()
    key = tmp_path/'relin.bin'
    key.write_bytes(blob)
    for name, policy in [('legacy', {'madd': 'off'}), ('default', None), ('contracted', {'madd': 'auto'})]:
        store = tmp_path/name
        path = compile_stage2_cpu(artifact, tmp_path/(name+'.hefra'), residue_format=fmt, stage2_fusions=policy,
                                  evk_content_ids={'ks0.relin': digest}, param_store_dir=store, ir_dump_dir=store)
        flow = (store/'logical.flow.mlir').read_text()
        assert flow.count('rns.poly_madd') == (1 if name == 'legacy' else 2)
        out, _, stats = run_cpu_bundle(path, *(_flatten(x.components) for x in inputs), allowlist=BUILTINS,
                                       residue_format=fmt, bundle_sha256=sha256(path.read_bytes()).digest(),
                                       param_store_dir=store, mounts={('evk', digest): key})
        assert out == _flatten(expected.components) and stats.live_allocations == 0


def _check_closed_intervals(sites, suffix):
    # The first MADD consumes both original c0 spans. Nothing in the intervening
    # key switch, nor the MADD's own output, may overwrite either last read.
    end = next(i for i, (name, _) in enumerate(sites) if name == 'hefra_poly_madd_'+suffix)
    factors = sites[end][1][:2]
    unpacks = [(i, bindings[-2]) for i, (name, bindings) in enumerate(sites) if name == 'hefra_ct_unpack_'+suffix]
    assert any('key_switch_inner' in name for name, _ in sites[:end])
    for (start, (r, off, size, rw)), factor in zip(unpacks, factors, strict=True):
        assert start < end and rw == 1 and factor == (r, off, size, 0)
        for _, bindings in sites[start+1:end+1]:
            for root, pos, length, write in bindings:
                if write and root == r:
                    assert pos+length <= off or off+size <= pos


@OFFLINE
@pytest.mark.parametrize('sm', [70, 80])
@pytest.mark.parametrize('fuse', [False, True])
def test_cuda_madd_sites(product, tmp_path, sm, fuse):
    from hefra import mlir
    from hefra.stage2 import compile_stage2_cuda
    if sm == 70:
        _require_sm70()
    artifact, fmt, _, _ = product
    suffix = fmt.split('_')[1]

    def launches(name, policy, *, expect_dispatches=2):
        path = compile_stage2_cuda(artifact, tmp_path/(name+'.hefra'), hw_query=TARGET[sm], residue_format=fmt,
                                   evk_content_ids={'ks0.relin': 'ab'*32}, param_store_dir=tmp_path/name,
                                   async_queues=False, fuse_pointwise_nvptx=fuse, stage2_fusions=policy,
                                   ir_dump_dir=tmp_path/name)
        _verify(path.read_bytes(), fmt)
        *_, sites = _wire_contract(path, sm, fmt)
        flow = (tmp_path/name/'logical.flow.mlir').read_text()
        if expect_dispatches is not None:
            assert flow.count('flow.dispatch') == expect_dispatches
        assert flow.count('rns.poly_madd') == (1 if name == 'legacy' else 2)
        return [(kernel, bindings) for kernel, init, _, bindings in sites if not init]

    iso = {'ntt_mod_down': 'off', 'ntt_rescale': 'off'}
    legacy = launches('legacy', {'madd': 'off', **iso})
    contracted = launches('contracted', {'madd': 'static', **iso})
    default = launches('default', None, expect_dispatches=None)
    assert default == launches('default_static', {'madd': 'static'}, expect_dispatches=None)
    old, new = (Counter(k for k, _ in sites) for sites in (legacy, contracted))
    if fuse and mlir.has_nvptx_codegen():
        # Both component trees are already one dispatch each in the NVPTX path.
        assert old == new and old['pointwise'] == old['pointwise_0'] == 1
    else:
        mul, add, madd = (f'hefra_poly_{op}_{suffix}' for op in ('mul', 'add', 'madd'))
        assert (old[mul], old[add], old[madd]) == (3, 2, 1)
        assert old + Counter([madd]) == new + Counter([mul, add])
        _check_closed_intervals(contracted, suffix)
