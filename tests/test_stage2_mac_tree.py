"""Pre-Flow Multi-MAC analysis: verified SSA, safety cuts and exact modular replay."""
from collections import Counter
from dataclasses import replace
import os
from pathlib import Path

import numpy as np
import pytest

from test_stage1_native import _block

pytestmark = pytest.mark.skipif(os.getenv('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


@pytest.fixture
def mlir():
    from hefra.mlir import create_context
    with create_context():
        yield


def _module(body, args='%a: !p, %b: !p, %c: !p', out='%out'):
    from hefra.mlir import ir
    module = ir.Module.parse('''
    !p = !rns.poly<ctx=@ctx, basis=#rns.basis<ids=[7,3]>, domain=ntt>
    !rev = !rns.poly<ctx=@ctx, basis=#rns.basis<ids=[3,7]>, domain=ntt>
    !pt = !rns.pt<ctx=@ctx, basis=#rns.basis<ids=[7,3]>, domain=ntt, scale=1.0:f64>
    !ct = !rns.ct<ctx=@ctx, keyset=@ks, basis=#rns.basis<ids=[7,3]>, ncomp=2, domain=ntt, scale=2.0:f64>
    ''' + f'''module {{ func.func @host({args}) -> !p {{
      {body}
      return {out} : !p
    }} }}''')
    assert module.operation.verify()
    return module


def _chain(k, residual=False):
    args = ', '.join(f'%x{i}: !p, %y{i}: !p' for i in range(k)) + ', %c: !p'
    ops = [f'%p{i} = rns.poly_mul %x{i}, %y{i} : (!p,!p) -> !p' for i in range(k)]
    prev = '%c' if residual else '%p0'
    for i in range(0 if residual else 1, k):
        ops.append(f'%s{i} = rns.poly_add {prev}, %p{i} : (!p,!p) -> !p')
        prev = f'%s{i}'
    return _module('\n'.join(ops), args, prev)


def _check_forest(plan):
    covered = set()
    for tree in plan:
        assert tree.root_op.result == tree.result and tree.result.type == tree.poly_type
        assert tree.all_ops == (*tree.internal_ops, tree.root_op)
        assert len(set(tree.all_ops)) == len(tree.all_ops) and covered.isdisjoint(tree.all_ops)
        covered.update(tree.all_ops)
        for op in tree.internal_ops:
            user, = op.result.uses
            assert user.owner in tree.all_ops and op.is_before_in_block(tree.root_op)
        for term in tree.terms:
            assert term.op in tree.all_ops and term.op.name in ('rns.poly_mul', 'rns.poly_madd')
            assert tuple(term.op.operands)[:2] == (term.lhs, term.rhs)
        chunks = plan.chunks_by_tree[tree]
        assert tuple(t for chunk in chunks for t in chunk.terms) == tree.terms
        assert chunks[0].init == tree.residual and all(c.init == 'acc' for c in chunks[1:])
        assert [c.is_final for c in chunks] == [False]*(len(chunks)-1)+[True]
    assert plan.stats['ops_replaced'] == len(covered)


def _check_residues(tree, chunks, basis, n, rng):
    """Independent oracle: interpret the *original* SSA in block order, not terms."""
    from hefra.stage2._native_mac import eval_mac_plan_reference
    ops = [(op.name, tuple(op.operands), op.result) for op in tree.all_ops]
    produced = {out for _, _, out in ops}
    inputs = tuple(dict.fromkeys(v for _, args, _ in ops for v in args if v not in produced))
    assert set(inputs) == set(tree.inputs)
    for q in basis:
        words = rng.integers(0, q, size=(len(inputs), n), dtype=np.uint64)
        words[:, :5] = [0, 1, q//2, q-2, q-1]
        # For q < 2**32, even (q-1)**2+(q-1) fits in uint64. Use Python
        # integers on the wide fixture; the planner's oracle always does so.
        if q >= 2**32:
            words = words.astype(object)
        env = dict(zip(inputs, words, strict=True))
        for name, args, out in ops:
            x, y, *z = (env[v] for v in args)
            if name == 'rns.poly_add':
                env[out] = (x+y) % q
            elif name == 'rns.poly_mul':
                env[out] = x*y % q
            else:
                assert name == 'rns.poly_madd'
                env[out] = (x*y+z[0]) % q
        actual = [eval_mac_plan_reference(chunks, dict(zip(inputs, col)), q) for col in zip(*words.tolist())]
        assert actual == env[tree.result].tolist()


@pytest.mark.parametrize('k,sizes', [(2, [None]), (4, [4]), (7, [4, None]), (8, [8]),
                                     (12, [8, 4]), (15, [8, 4, None])])
@pytest.mark.parametrize('residual', [False, True])
def test_chain_before_and_after_contraction(mlir, k, sizes, residual):
    from hefra.stage2._native_mac import match_mac_trees
    from hefra.stage2._native_simplify import contract_multiply_add_rns
    m = _chain(k, residual)
    *args, c = _block(m).arguments
    adds = k-1+residual
    for mode in ('off', 'static'):
        num = contract_multiply_add_rns(m, mode=mode)
        assert num == (0 if mode == 'off' else adds)
        before = str(m)
        stats = {}
        plan = match_mac_trees(m, stats=stats)
        assert str(m) == before and m.operation.verify() and plan.stats == stats
        tree, = plan
        _check_forest(plan)
        assert tree.residual == (c if residual else None)
        assert [(t.lhs, t.rhs) for t in tree.terms] == list(zip(args[::2], args[1::2]))
        assert stats['trees'] == 1 and stats['by_arity'] == {k: 1} and stats['terms_total'] == k
        assert stats['ops_replaced'] == k+adds-num and stats['max_live_inputs'] == 2*k+residual
        chunks = plan.chunks_by_tree[tree]
        assert [ch.width for ch in chunks] == sizes
        if sizes[-1] is None:
            assert chunks[-1].is_fallback and len(chunks[-1].terms) == k % 4
        if k == 12:
            # 8-term launch + 4-term accumulator read, against the actual IR.
            assert stats['estimated_word_ratio'] == (17+residual+10)/(3*(k+adds)-2*num)
            assert stats['max_bindings'] == 19 and stats['max_chunk_inputs'] == 16+residual
        _check_residues(tree, chunks, (4293918721, 1152921504598720513), 32, np.random.default_rng(7))


def test_widths_fallback_and_invalid_chains(mlir):
    from hefra.stage2._native_mac import eval_mac_plan_reference, match_mac_trees, plan_mac_chunks
    m = _chain(12)
    plan = match_mac_trees(m, max_width=4)
    tree, = plan
    assert [c.width for c in plan.chunks_by_tree[tree]] == [4, 4, 4]
    assert [c.width for c in plan_mac_chunks(tree, widths=(4, 8))] == [8, 4]
    assert not match_mac_trees(m, min_terms=13)
    eight, = match_mac_trees(_chain(8))
    assert [c.width for c in plan_mac_chunks(eight, widths=(6, 4), allow_madd_tail=False)] == [4, 4]
    seven, = match_mac_trees(_chain(7))
    assert plan_mac_chunks(seven, allow_madd_tail=False) == ()
    exact, = plan_mac_chunks(seven, widths=(7,))
    assert exact.width == 7 and not exact.is_fallback
    with pytest.raises(ValueError, match='widths'):
        plan_mac_chunks(tree, widths=(8, 0))
    with pytest.raises(ValueError, match='positive'):
        match_mac_trees(m, max_width=0)
    with pytest.raises(ValueError, match='chain'):
        eval_mac_plan_reference((replace(exact, init='acc'),), {}, 17)
    with pytest.raises(TypeError):
        plan.stats['by_arity'][12] = 0


def test_partial_contraction_native_madd_and_factor_boundary(mlir):
    from hefra.stage2._native_mac import match_mac_trees
    from hefra.stage2._native_simplify import contract_multiply_add_rns
    m = _module('''
      %p = rns.poly_mul %a, %b : (!p,!p) -> !p
      %q = rns.poly_mul %c, %a : (!p,!p) -> !p
      %s = rns.poly_add %p, %q : (!p,!p) -> !p
      %t = rns.poly_madd %a, %c, %b : (!p,!p,!p) -> !p
      %r = rns.poly_add %s, %t : (!p,!p) -> !p
      %u = rns.poly_mul %r, %a : (!p,!p) -> !p
      %out = rns.poly_madd %b, %c, %u : (!p,!p,!p) -> !p''')
    for mode in ('off', 'static'):
        assert contract_multiply_add_rns(m, mode=mode) == (mode == 'static')
        plan = match_mac_trees(m)
        first, last = plan
        _check_forest(plan)
        assert [len(t.terms) for t in plan] == [3, 2]
        assert first.residual == _block(m).arguments[1] and last.residual is None
        assert first.result in last.inputs and last.terms[1].lhs == first.result
        for tree in plan:
            _check_residues(tree, plan.chunks_by_tree[tree], (97,), 8, np.random.default_rng(31))


@pytest.mark.parametrize('start', [
    '%s = rns.poly_mul %a, %b : (!p,!p) -> !p',
    '''%p = rns.poly_mul %a, %b : (!p,!p) -> !p
       %q = rns.poly_mul %b, %c : (!p,!p) -> !p
       %s = rns.poly_add %p, %q : (!p,!p) -> !p''',
    '''%p = rns.poly_mul %b, %c : (!p,!p) -> !p
       %s = rns.poly_madd %a, %b, %p : (!p,!p,!p) -> !p''',
], ids=['mul', 'add', 'madd'])
def test_shared_value_is_a_capture_not_an_internal_op(mlir, start):
    from hefra.stage2._native_mac import match_mac_trees
    m = _module(start + '''
      %x = rns.poly_madd %a, %a, %s : (!p,!p,!p) -> !p
      %y = rns.poly_madd %b, %b, %x : (!p,!p,!p) -> !p
      %z = rns.poly_madd %b, %c, %s : (!p,!p,!p) -> !p
      %w = rns.poly_madd %c, %a, %z : (!p,!p,!p) -> !p
      %out = rns.poly_add %y, %w : (!p,!p) -> !p''')
    shared = _block(m).operations[-7].operation
    plan = match_mac_trees(m)
    _check_forest(plan)
    *prefix, left, right = plan
    assert left.residual == right.residual == shared.result
    assert all(shared not in t.internal_ops for t in plan)
    assert [t.root_op for t in prefix] == ([] if shared.name == 'rns.poly_mul' else [shared])
    assert plan.stats['skipped_reasons']['multiple_residuals'] == 1
    repeated = _module(start + '\n%out = rns.poly_add %s, %s : (!p,!p) -> !p')
    assert [t.root_op.name for t in match_mac_trees(repeated)] == [t.root_op.name for t in prefix]


@pytest.mark.parametrize('initial', [
    '%s = rns.poly_add %a, %b : (!p,!p) -> !p',
    '''%s = rns.poly_mul %a, %b : (!p,!p) -> !p
       %r = rns.automorphism %a {galois_elt=5} : (!p) -> !p''',
])
def test_materialized_initial_value_is_not_recomputed(mlir, initial):
    from hefra.stage2._native_mac import match_mac_trees
    m = _module(initial + '''
      %t = rns.poly_madd %a, %b, %s : (!p,!p,!p) -> !p
      %out = rns.poly_madd %c, %a, %t : (!p,!p,!p) -> !p''')
    tree, = match_mac_trees(m)
    assert tree.residual == _block(m).operations[0].result
    assert [op.name for op in tree.all_ops] == ['rns.poly_madd']*2


def _pair(attr='', barrier='', extra=''):
    return _module(f'''
      %p = rns.poly_mul %a, %b {attr} : (!p,!p) -> !p
      {barrier}
      %q = rns.poly_mul %a, %c : (!p,!p) -> !p
      %out = rns.poly_add %p, %q : (!p,!p) -> !p''', '%a: !p, %b: !p, %c: !p'+extra)


@pytest.mark.parametrize('attr,reason', [
    ('affinity=#flow.device_affinity<@gpu1,[0]>', 'affinity'),
    ('flow.affinity=#flow.device_affinity<@gpu0,[1]>', 'affinity'),
    ('affinity=#flow.device_affinity<@gpu0,[0]>, flow.affinity=#flow.device_affinity<@gpu1,[0]>', 'affinity'),
    ('affinity="invalid"', 'affinity'),
    ('hefra.scale=1.0:f64', 'attribute'),
])
def test_placement_and_unknown_attributes(mlir, attr, reason):
    from hefra.mlir import ir
    from hefra.stage2._native_mac import match_mac_trees
    m = _pair('{'+attr+'}')
    placement = ir.Attribute.parse('#flow.device_affinity<@gpu0,[0]>')
    m.operation.attributes['flow.affinity'] = placement
    plan = match_mac_trees(m)
    assert not plan and plan.stats['skipped_reasons'][reason]
    m = _pair('{affinity=#flow.device_affinity<@gpu0,[0]>}')
    m.operation.attributes['flow.affinity'] = placement
    tree, = match_mac_trees(m)
    assert tree.affinity == ('gpu0', (0,)) and len(tree.inputs) == 3


@pytest.mark.parametrize('barrier', [
    '%x = rns.automorphism %c {galois_elt=5} : (!p) -> !p',
    '%x = rns.ct_pack %a, %b : (!p,!p) -> !ct',
    '%x:2 = rns.ct_unpack %ct : (!ct) -> (!p,!p)',
    '%x = rns.opaque_call %ct {callee="external", contract_sha256="DIGEST"} : (!ct) -> !ct',
    '%x = flow.buffer_call %ct {binding="b", semantic_id="f", contract_sha256="DIGEST"} : (!ct) -> !ct',
])
def test_no_sinking_across_barriers(mlir, barrier):
    from hefra.stage2._native_mac import match_mac_trees
    m = _pair(barrier=barrier.replace('DIGEST', 'a'*64), extra=', %ct: !ct')
    assert not match_mac_trees(m)


def test_ordered_basis_and_dominance(mlir):
    from hefra.stage2._native_mac import match_mac_trees
    # The reorder is a real producer, not a transparent edge.
    m = _module('''
      %r = rns.poly_mul %x, %x : (!rev,!rev) -> !rev
      %p = rns.drop_limbs %r {target_basis=#rns.basis<ids=[7,3]>} : (!rev) -> !p
      %q = rns.poly_mul %a, %b : (!p,!p) -> !p
      %out = rns.poly_add %p, %q : (!p,!p) -> !p''', '%x: !rev, %a: !p, %b: !p')
    assert not match_mac_trees(m)
    # Also fail closed on a transient rewrite with a wrong-basis factor or
    # backedge, before the MLIR verifier can be run again.
    m = _pair(extra=', %x: !rev')
    block = _block(m)
    p, _, out, _ = block.operations
    for v, reason in [(block.arguments[-1], 'type'), (out.result, 'dominance')]:
        p.operands[0] = v
        plan = match_mac_trees(m)
        assert not plan and plan.stats['skipped_reasons'][reason]
    p.operands[0] = block.arguments[0]
    assert m.operation.verify() and len(match_mac_trees(m)) == 1


@pytest.mark.parametrize('factors,eligible', [('%p, %b', True), ('%neg, %a', True), ('%a, %b', False),
                                              ('%p, %p', False), ('%p, %neg', False)])
def test_exactly_one_plaintext_per_product(mlir, factors, eligible):
    from hefra.stage2._native_mac import match_mac_trees
    m = _module(f'''
      %p = rns.pt_unpack %w : (!pt) -> !p
      %neg = rns.poly_neg %p : (!p) -> !p
      %t = rns.poly_mul %a, %p : (!p,!p) -> !p
      %out = rns.poly_madd {factors}, %t : (!p,!p,!p) -> !p''', '%w: !pt, %a: !p, %b: !p')
    assert len(match_mac_trees(m)) == 1
    assert bool(match_mac_trees(m, require_pt_factor=True)) == eligible


def test_signed512_three_layers_every_residue(tmp_path, monkeypatch):
    """Real Stage 2 pre-Flow handoff, including all three Q||P regions."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from hefra.mlir import inspect_type, ir
    from hefra.stage2._native_c2s import cse_boundary, expand_c2s
    from hefra.stage2._native_mac import match_mac_trees
    from hefra.stage2._native_params import ParamPlanner
    from hefra.stage2._native_simplify import contract_multiply_add_rns, simplify_rns
    from test_region_c2s_lowering import build_signed

    artifact = build_signed(tmp_path, layers=3)
    ctx, m = artifact.context, artifact.module
    assert ctx.N == 512
    q, p = ctx.working_prime_universe, ctx.ordered_P
    expected = Counter()
    for basis, eights in [(q+p, 8), (q[:-1]+p, 14), (q[:-2]+p, 14), (q[:4], 8), (q[:5], 14), (q[:6], 14)]:
        expected[basis, 8] = eights
        if eights == 14:
            expected[basis, 7] = 2
    with m.context, ir.Location.unknown():
        segments = expand_c2s(artifact, allow_research=True)
        assert len(segments) == 3
        m.operation.attributes['flow.affinity'] = ir.Attribute.parse('#flow.device_affinity<@gpu0,[0]>')
        params = ParamPlanner(artifact, 4, 'pt', tmp_path/'params')
        params.stage_qp_plaintexts()
        with cse_boundary(m, segments):
            simplify_rns(m, params)
        for mode in ('off', 'static'):
            contract_multiply_add_rns(m, mode=mode)
            plan = match_mac_trees(m, require_pt_factor=True)
            _check_forest(plan)
            assert plan.stats['by_arity'] == {7: 8, 8: 72} and plan.stats['terms_total'] == 632
            assert match_mac_trees(m, min_terms=4).trees == plan.trees
            # 7a counts just the pure product trees. Here 20 also have a
            # directly adjacent SSA addend; retain it exactly once as C.
            assert sum(t.residual is not None for t in plan) == 20
            assert plan.stats['ops_replaced'] == (1184 if mode == 'off' else 632) + 20
            signature = [(tuple(inspect_type(t.poly_type)['basis']), tuple((x.lhs, x.rhs) for x in t.terms),
                          t.residual) for t in plan]
            assert Counter((basis, len(terms)) for basis, terms, _ in signature) == expected
            if mode == 'off':
                original = signature
            else:
                assert signature == original
            rng = np.random.default_rng(512)
            for tree, (basis, _, _) in zip(plan, signature, strict=True):
                chunks = plan.chunks_by_tree[tree]
                assert [c.width for c in chunks] == ([8] if len(tree.terms) == 8 else [4, None])
                _check_residues(tree, chunks, basis, ctx.N, rng)
            assert m.operation.verify()
