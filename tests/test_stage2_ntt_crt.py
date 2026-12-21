"""Exact centered NTT-CRT replay and post-cancellation SSA recipes."""
from collections import Counter
from math import prod
import os
from pathlib import Path
from random import Random

import pytest

from hefra.stage2 import _native_ntt_crt as crt
from oracle import rns_math as rns
from test_stage1_native import _block


# All are 1 mod 1024. Use decreasing as well as increasing radix widths:
# Garner must reduce an earlier digit modulo the new (possibly smaller) p.
_U32 = (1073738753, 2147473409, 4294957057, 4294955009, 1073732609, 2147415041, 4294935553,
        1073707009, 2147396609, 4294929409, 1073698817, 2147389441, 4294924289, 1073692673)
_U64 = (1152921504606830593, 1152921504606815233, 1152921504606791681, 1152921504606790657,
        1152921504606757889, 1152921504606748673, 1152921504606733313, 1152921504606704641,
        1152921504606696449, 1152921504606683137, 1152921504606647297, 1152921504606631937,
        1152921504606606337, 1152921504606601217)


def _check_words(a, dst, z, width):
    # Independent oracle reconstructs a single big integer with CRT weights,
    # not mixed-radix digits; its transform uses explicit bit-reversal tables.
    expected = rns.ntt(rns.rescale_basis(rns.intt(a), a.basis, dst))
    if z is not None:
        expected = rns.poly_add(expected, z)
    words = None if z is None else z.limbs
    old, new = crt.eval_ntt_crt_reference(a.limbs, a.basis, dst, words, word_bytes=width)
    assert old == new == expected.limbs
    if len(a.basis) == len(dst)+1:
        _, generic = crt.eval_ntt_crt_reference(a.limbs, a.basis, dst, words, fast_d1=False, word_bytes=width)
        assert generic == new


@pytest.mark.parametrize('width,basis', [(4, _U32), (8, _U64)], ids=['mixed-u32', 'u64'])
@pytest.mark.parametrize('d,n', [(1, 8), (2, 32), (11, 64)])
@pytest.mark.parametrize('add', [False, True])
def test_every_word(width, basis, d, n, add):
    src, dst = basis[:3+d], basis[:3]
    p = prod(src[3:])
    rng = Random(width*100+d)

    def random_ntt(qs):
        return rns.Poly(qs, tuple((0, 1, q-1, *(rng.randrange(q) for _ in range(n-3))) for q in qs), 'ntt')

    # The decisive digit may be the least significant one, even for P11.
    values = [0, 1, p-1, p//2-1, p//2, p//2+1, p//2+2, -p]
    values += [rng.randrange(-p, 2*p) for _ in range(n-len(values))]
    coeff = rns.Poly.from_coeffs(values, src)
    assert rns.centered_crt(coeff, src[3:])[4:6] == (p//2, -(p//2))
    for a in (rns.ntt(coeff), random_ntt(src), random_ntt(src)):
        _check_words(a, dst, random_ntt(dst) if add else None, width)


def test_d1_exhaustive_and_transform_counts(monkeypatch):
    # p > q: a negative d-p cannot be projected by an unsigned word cast.
    calls, columns = [], []
    original, garner = crt._intt, crt._garner

    def inverse(row, q):
        calls.append(q)
        return original(row, q)

    def count_garner(column, radices, inverses):
        columns.append(column)
        return garner(column, radices, inverses)

    monkeypatch.setattr(crt, '_intt', inverse)
    monkeypatch.setattr(crt, '_garner', count_garner)
    for start in range(0, 97, 8):
        a = rns.ntt(rns.Poly.from_coeffs(range(start, start+8), (17, 97)))
        _check_words(a, (17,), None, 4)
        assert calls == [17, 97, 97]*2  # full + suffix, then again with generic Garner
        assert len(columns) == 3*8  # two baselines, one generic suffix, no fast-path work table
        calls.clear()
        columns.clear()


@pytest.mark.parametrize('src,dst,words,tail', [
    ((97, 17), (17,), (0, 0), None),   # not a prefix
    ((97, 17), (97, 17), (0, 0), None),
    ((97, 97), (97,), (0, 0), None),
    ((97, 17), (97,), (97, 0), None),
    ((97, 17), (97,), (0, -1), None),
    ((97, 17), (97,), (0,), None),
    ((97, 17), (97,), (0, 0), [[97]*8]),
    ((97, 17), (97,), (0, 0), [[0]*7]),
])
def test_reject_invalid_reference_ports(src, dst, words, tail):
    with pytest.raises(ValueError):
        crt.eval_ntt_crt_reference([[x]*8 for x in words], src, dst, tail)


_native = pytest.mark.skipif(os.getenv('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


@pytest.fixture
def mlir():
    if os.getenv('HEFRA_TEST_NATIVE') != '1':
        pytest.skip('requires native MLIR')
    from hefra.mlir import create_context
    with create_context():
        yield


_TYPES = '''
!m = !rns.poly<ctx=@ctx, basis=#rns.basis<ids=[97,193,17,241]>, domain=ntt>
!mc = !rns.poly<ctx=@ctx, basis=#rns.basis<ids=[97,193,17,241]>, domain=coeff>
!s = !rns.poly<ctx=@ctx, basis=#rns.basis<ids=[97,193,113]>, domain=ntt>
!sc = !rns.poly<ctx=@ctx, basis=#rns.basis<ids=[97,193,113]>, domain=coeff>
!c = !rns.poly<ctx=@ctx, basis=#rns.basis<ids=[97,193]>, domain=coeff>
!n = !rns.poly<ctx=@ctx, basis=#rns.basis<ids=[97,193]>, domain=ntt>
!ct = !rns.ct<ctx=@ctx, keyset=@ks, basis=#rns.basis<ids=[97,193]>, ncomp=2, domain=ntt, scale=2.0:f64>
'''
_CTX = dict(working_prime_universe=(97, 193, 113), ordered_P=(17, 241))


def _module(body):
    from hefra.mlir import ir
    m = ir.Module.parse(_TYPES + '''
    module { func.func @host(%x: !m, %y: !s, %b: !n) -> !n {
    ''' + body + '''
      return %out : !n
    } }''')
    assert m.operation.verify()
    return m


def _window(kind='mod_down', *, middle='', after='', addends='%f, %b'):
    arg, t = ('%y', '!s') if kind == 'rescale_last' else ('%x', '!m')
    return _module(f'''
      %i = rns.intt {arg} : ({t}) -> {t}c
      {middle}
      %d = rns.{kind} %i : ({t}c) -> !c
      %f = rns.ntt %d : (!c) -> !n
      {after}
      %out = rns.poly_add {addends} : (!n, !n) -> !n''')


def _check_plan(plan):
    covered = set()
    for site in plan:
        assert site.all_ops[-1] == site.insert_anchor and site.output_val == site.insert_anchor.result
        assert site.input_val == site.intt_op.operands[0]
        assert site.src_basis == site.dst_basis + site.removed_basis
        assert site.keep_indices + site.removed_indices == tuple(range(len(site.src_basis)))
        assert len(set(site.all_ops)) == len(site.all_ops) and covered.isdisjoint(site.all_ops)
        covered.update(site.all_ops)
        for op, following in zip(site.all_ops, site.all_ops[1:]):
            user, = op.result.uses
            assert user.owner == following and op.is_before_in_block(following)
        if site.tail_add_op is not None:
            assert site.tail_addend in site.tail_add_op.operands
            assert site.tail_addend.type == site.ntt_op.result.type == site.output_val.type
    for a, b in zip(plan, plan[1:]):
        assert a.insert_anchor.is_before_in_block(b.insert_anchor)


@pytest.mark.parametrize('kind', ['mod_down', 'rescale_last'])
@pytest.mark.parametrize('late', [False, True])
def test_window_and_anchor(mlir, kind, late):
    from hefra.mlir import ir
    m = (_window(kind, after='%z = rns.poly_neg %b : (!n) -> !n', addends='%z, %f') if late else _window(kind))
    affinity = ir.Attribute.parse('#flow.device_affinity<@gpu0,[0]>')
    m.operation.attributes['flow.affinity'] = affinity
    block = _block(m)
    block.operations[0].attributes['affinity'] = affinity
    before, stats = str(m), {}
    plan = crt.match_ntt_crt(m, _CTX, stats=stats)
    assert str(m) == before and m.operation.verify() and plan.stats == stats
    _check_plan(plan)
    site, = plan
    assert site.kind == kind and site.affinity == ('gpu0', (0,)) and site.ctx_symbol == 'ctx'
    assert site.dst_basis == (97, 193) and site.removed_basis == ((17, 241) if kind == 'mod_down' else (113,))
    assert stats[kind] == stats[kind+'_add'] == 1 and stats['saved_intt_rows'] == 2
    assert stats['remaining_intt_rows'] == len(site.removed_basis)
    assert site.insert_anchor == block.operations[-2].operation
    if late:
        producer = site.tail_addend.owner.operation
        assert site.ntt_op.is_before_in_block(producer) and producer.is_before_in_block(site.insert_anchor)
    else:
        assert site.tail_addend == block.arguments[-1]
    plain, = crt.match_ntt_crt(m, _CTX, match_tail_add=False)
    assert plain.insert_anchor == site.ntt_op and plain.output_val == site.ntt_op.result
    assert plain.tail_add_op is plain.tail_addend is None
    assert not crt.match_ntt_crt(m, _CTX, **{'match_'+kind: False})
    stats['skipped_reasons']['extra'] = 1
    assert not plan.stats['skipped_reasons']
    with pytest.raises(TypeError):
        plan.stats['skipped_reasons']['extra'] = 1


@pytest.mark.parametrize('extra,addends,reason', [
    ('%u = rns.poly_neg %i : (!mc) -> !mc', '%f, %b', 'intt_multi_use'),
    ('%u = rns.poly_neg %d : (!c) -> !c', '%f, %b', 'crt_multi_use'),
    ('%u = rns.poly_neg %f : (!n) -> !n', '%f, %b', 'ntt_multi_use'),
    ('', '%f, %f', 'ntt_multi_use'),
])
def test_exclusive_edges(mlir, extra, addends, reason):
    m = _window(after=extra, addends=addends)
    plan = crt.match_ntt_crt(m, _CTX)
    if reason == 'ntt_multi_use':
        site, = plan
        assert site.tail_add_op is None and plan.stats['tail_skipped_reasons'] == {reason: 1}
    else:
        assert not plan and plan.stats['skipped_reasons'] == {reason: 1}


def test_two_branches_emit_once_in_dependency_order(mlir):
    m = _module('''
      %i = rns.intt %x : (!m) -> !mc
      %d = rns.mod_down %i : (!mc) -> !c
      %f = rns.ntt %d : (!c) -> !n
      %j = rns.intt %y : (!s) -> !sc
      %r = rns.rescale_last %j : (!sc) -> !c
      %g = rns.ntt %r : (!c) -> !n
      %out = rns.poly_add %f, %g : (!n, !n) -> !n''')
    plan = crt.match_ntt_crt(m, _CTX)
    _check_plan(plan)
    plain, plus = plan
    assert plain.tail_add_op is None and plus.tail_addend == plain.output_val
    assert plan.stats['mod_down_add'] + plan.stats['rescale_last_add'] == 1
    assert plan.stats['tail_skipped_reasons'] == {'claimed': 1}


@pytest.mark.parametrize('pos', range(4), ids=['intt', 'crt', 'ntt', 'add'])
@pytest.mark.parametrize('name,attr,reason', [
    ('flow.affinity', '#flow.device_affinity<@gpu1,[0]>', 'affinity'),
    ('affinity', '"invalid"', 'affinity'),
    ('hefra.scale', '3.0:f64', 'attribute'),
])
def test_incompatible_placement_or_attributes(mlir, pos, name, attr, reason):
    from hefra.mlir import ir
    m = _window()
    m.operation.attributes['flow.affinity'] = ir.Attribute.parse('#flow.device_affinity<@gpu0,[0]>')
    _block(m).operations[pos].attributes[name] = ir.Attribute.parse(attr)
    plan = crt.match_ntt_crt(m, _CTX)
    if pos == 3:
        site, = plan
        assert site.tail_add_op is None and plan.stats['tail_skipped_reasons'] == {reason: 1}
    else:
        assert not plan and plan.stats['skipped_reasons'] == {reason: 1}


def test_basis_and_type_guards_during_a_rewrite(mlir):
    from hefra.mlir import ir
    m = _window()
    inv, down, fwd, add, _ = _block(m).operations
    old = down.result.type, fwd.result.type
    # These mutations would also be rejected by the dialect verifier. Check
    # the matcher itself fails closed rather than relying on it to run again.
    for symbol, ids, reason in [('ctx', '97,17', 'basis'), ('ctx', '193,97', 'basis'),
                                ('ctx', '97,193,17,241', 'basis'), ('other', '97,193', 'type')]:
        for op, domain in ((down, 'coeff'), (fwd, 'ntt')):
            ty = f'!rns.poly<ctx=@{symbol}, basis=#rns.basis<ids=[{ids}]>, domain={domain}>'
            op.result.set_type(ir.Type.parse(ty))
        assert crt.match_ntt_crt(m, _CTX).stats['skipped_reasons'] == {reason: 1}
    down.result.set_type(old[0])
    fwd.result.set_type(old[1])
    b = add.operands[1]
    add.operands[1] = inv.operands[0]
    site, = crt.match_ntt_crt(m, _CTX)
    assert site.tail_add_op is None
    add.operands[1] = b
    assert m.operation.verify()
    unsupported = crt.match_ntt_crt(_window('rescale_basis'), _CTX)
    assert not unsupported and unsupported.stats['skipped_reasons'] == {'rescale_basis': 1}


def test_rescale_last_cannot_remove_two_rows(mlir):
    from hefra.mlir import ir
    m = _window('rescale_last')
    _, down, fwd, _, _ = _block(m).operations
    old = down.result.type, fwd.result.type
    # Keep both transforms well typed but shorten the rescale destination.
    for op, domain in ((down, 'coeff'), (fwd, 'ntt')):
        op.result.set_type(ir.Type.parse(f'!rns.poly<ctx=@ctx, basis=#rns.basis<ids=[97]>, domain={domain}>'))
    assert crt.match_ntt_crt(m, _CTX).stats['skipped_reasons'] == {'basis': 1}
    down.result.set_type(old[0])
    fwd.result.set_type(old[1])
    assert m.operation.verify()


def test_ordered_catalogue_and_kernel_indices(mlir, monkeypatch):
    from hefra.stage2 import _native_kernels
    m = _window()
    # P2 may be an active prefix of a larger auxiliary catalogue. IDs are
    # distinct from values on this fixture, just as for _native_kernels._catalog.
    ctx = dict(working_prime_universe=[{'id': 97, 'value': 337}, {'id': 193, 'value': 401}],
               ordered_P=[{'id': 17, 'value': 577}, {'id': 241, 'value': 593}, {'id': 5, 'value': 641}])
    site, = crt.match_ntt_crt(m, ctx)
    assert site.removed_basis == (17, 241) and site.removed_indices == (2, 3)
    wrong = dict(ctx, ordered_P=ctx['ordered_P'][::-1])
    assert crt.match_ntt_crt(m, wrong).stats['skipped_reasons'] == {'catalogue': 1}
    monkeypatch.setattr(_native_kernels, '_crt_indices', lambda op, ctx: (3, 2))
    assert crt.match_ntt_crt(m, ctx).stats['skipped_reasons'] == {'crt_indices': 1}


def test_direct_edge_in_another_block_is_not_a_window(mlir):
    # The unreachable block may mention the entry value, but is not a
    # legal place to sink its inverse transform.
    m = _module('''
      %i = rns.intt %x : (!m) -> !mc
      return %b : !n
    ^bb1:
      %d = rns.mod_down %i : (!mc) -> !c
      %out = rns.ntt %d : (!c) -> !n''')
    plan = crt.match_ntt_crt(m, _CTX)
    assert not plan and plan.stats['skipped_reasons'] == {'boundary': 1}


def test_dominance_cycles_and_barriers(mlir):
    m = _window(after='%z = rns.poly_neg %b : (!n) -> !n', addends='%f, %z')
    inv, down, fwd, neg, add, _ = _block(m).operations
    b = neg.operands[0]
    neg.operands[0] = add.result  # indirect cycle, even though neg precedes add
    plan = crt.match_ntt_crt(m, _CTX)
    assert plan[0].tail_add_op is None and plan.stats['tail_skipped_reasons'] == {'dominance': 1}
    neg.operands[0] = b
    fwd.move_before(down)
    assert crt.match_ntt_crt(m, _CTX).stats['skipped_reasons'] == {'dominance': 1}
    down.move_before(fwd)
    assert m.operation.verify()
    # Same type but unavailable at the original INTT, even though the source
    # would be available at the later add. Do not repair invalid SSA by sinking.
    other = _window(after='%z = rns.poly_neg %x : (!m) -> !m')
    first, _, _, source, _, _ = _block(other).operations
    x = first.operands[0]
    first.operands[0] = source.result
    assert crt.match_ntt_crt(other, _CTX).stats['skipped_reasons'] == {'dominance': 1}
    first.operands[0] = x
    assert other.operation.verify()
    barrier = '%pack = rns.ct_pack %b, %b : (!n, !n) -> !ct'
    assert not crt.match_ntt_crt(_window(middle=barrier), _CTX)
    site, = crt.match_ntt_crt(_window(after=barrier), _CTX)
    assert site.tail_add_op is None


@_native
def test_signed512_d3_post_cancel_and_madd(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from hefra.mlir import ir
    from hefra.stage2._native_c2s import cse_boundary, expand_c2s
    from hefra.stage2._native_params import ParamPlanner
    from hefra.stage2._native_simplify import cancel_inverse_pairs, contract_multiply_add_rns, simplify_rns
    from test_region_c2s_lowering import build_signed

    artifact = build_signed(tmp_path, layers=3)
    ctx, m = artifact.context, artifact.module
    assert ctx.N == 512
    with m.context, ir.Location.unknown():
        segments = expand_c2s(artifact, allow_research=True)
        assert len(segments) == 3
        layer_downs = [tuple(op for op in s.ops if op.name == 'rns.mod_down') for s in segments]
        m.operation.attributes['flow.affinity'] = ir.Attribute.parse('#flow.device_affinity<@gpu0,[0]>')
        params = ParamPlanner(artifact, 4, 'pt', tmp_path/'params')
        params.stage_qp_plaintexts()
        with cse_boundary(m, segments):
            simplify_rns(m, params)
        assert cancel_inverse_pairs(m, mode='on') == 100
        assert crt.match_ntt_crt(m, ctx).stats['mod_down_add'] == 86
        assert contract_multiply_add_rns(m, mode='static') == 604
        plan = crt.match_ntt_crt(m, ctx)
        assert m.operation.verify()
        _check_plan(plan)
        assert (plan.stats['mod_down'], plan.stats['mod_down_add']) == (134, 64)
        assert (plan.stats['rescale_last'], plan.stats['rescale_last_add']) == (22, 1)
        assert plan.stats['saved_intt_rows'] == 2354 + 667
        assert plan.stats['remaining_intt_rows'] == 1456 + 22
        assert plan.stats['skipped_reasons'] == dict(mod_down_no_ntt=17, rescale_basis=4,
                                                     rescale_last_no_ntt=62, no_intt=96, crt_multi_use=2)
        assert Counter(len(s.removed_basis) for s in plan) == {11: 132, 2: 2, 1: 22}

        ops = [v.operation for v in _block(m).operations]
        downs = {op for op in ops if op.name == 'rns.mod_down'}
        missing = downs - {s.crt_op for s in plan if s.kind == 'mod_down'}
        assert len(downs) == 151 and len(missing) == 17
        assert [len(missing.intersection(layer)) for layer in layer_downs] == [3, 7, 7]
        assert all([u.owner.name for u in op.result.uses] == ['rns.mod_up']*4 for op in missing)
        # No look-through along the surviving coefficient-domain quotient chains.
        isolated = {op for op in ops if op.name == 'rns.rescale_last'
                    and op.operands[0].owner.name == 'rns.intt'
                    and [u.owner.name for u in op.result.uses] == ['rns.ntt']}
        assert isolated == {s.crt_op for s in plan if s.kind == 'rescale_last'}
        late, = [s for s in plan if s.kind == 'rescale_last' and s.tail_add_op is not None]
        assert late.intt_op.is_before_in_block(late.tail_addend.owner.operation)
        assert late.tail_addend.owner.operation.is_before_in_block(late.insert_anchor)
