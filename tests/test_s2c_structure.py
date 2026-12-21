"""Exercise both wide RNS handoffs in memory, without building a multi-GiB PT store."""
from hashlib import sha256
import json
import os

import numpy as np
import pytest

from test_s2c_first import _ctx as q34, _proposal
from test_s2c_real import _ctx as q43

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def _bind_test_refs(args, literals, ctx, staged):
    # Gate 1B inspects references, not the underlying diagonal payloads. Only
    # the terminal real monomial has an independently checked encoding digest.
    from hefra.mlir import ir
    from hefra.stage1._native_mlir import attr, info
    from hefra.stage1._native_s2c_first import _constant
    for i, (arg, z) in enumerate(zip(args, literals, strict=True)):
        t = info(arg.type)
        data = _constant(t['basis'], ctx.N, t['scale'], z) if z == -1j else str(i).encode()
        h = sha256(data).hexdigest()
        attrs = dict(pt_id=attr('planner_pt_'+h), sha256=attr(h), byte_len=attr(8*ctx.N*len(t['basis'])))
        arg.replace_all_uses_with(ir.Operation.create('rns.pt_ref', results=[arg.type], attributes=attrs).result)


def _lower(monkeypatch, real):
    from hefra.cache import canonical_json
    from hefra.dsl import fhe, fhe_func
    from hefra.mlir import ir
    from hefra.stage1 import native, Profile, _native_s2c_first as s2c
    from hefra.stage1._native_bootstrap_plan import _inspect
    from hefra.stage1._native_bootstrap_strategy import BootstrapContract
    from hefra.stage1._native_keyswitch_plan import KS_BINDING
    from hefra.stage1._native_mlir import attr, unpack
    from hefra.stage1.nonlinear import digest

    ctx = q43() if real else q34()
    proposal = _proposal('s2c_q43_real_k17' if real else 's2c_q34')
    profile = Profile(bottom_scale=2.**(40 if real else 50))
    # A small diagonal family still exercises the native two-sided template,
    # both cross sites and all EvalMod layers. No large vector literals needed.
    monkeypatch.setattr(s2c, '_diagonals', lambda stride, inverse, slots: {i*stride: np.array([i+1.]) for i in range(8)})
    monkeypatch.setattr(s2c, 'bind_constants', _bind_test_refs)
    original = []

    def rewrite(self, module):
        ideal, _, _, cut = _inspect(module, ctx, True)
        original.append((ideal, cut))
        # Replace one prefix rotation +1 by +2, -1. The lift moves by one
        # instruction, but neither half's ideal expression changes.
        block = module.body.operations[0].regions[0].blocks[0]
        rot = next(v.operation for v in block.operations if v.operation.name == 'fhe.rotate')
        step = rot.attributes['step']
        assert int(step) == 1
        with ir.InsertionPoint(rot):
            first = ir.Operation.create('fhe.rotate', operands=[rot.operands[0]], results=[rot.result.type],
                                        attributes={'step': ir.IntegerAttr.get(step.type, 2)})
        rot.operands[0] = first.result
        rot.attributes['step'] = ir.IntegerAttr.get(step.type, -1)
        assert module.operation.verify()
    monkeypatch.setattr(BootstrapContract, 'rewrite', rewrite)

    @fhe_func(logN=16, input_types={'x': '!fhe.ct<ctx=@ctx0, keyset=@ks0, level=3, ncomp=2, scale=1.099511627776e12:f64>'})
    def graph(x):
        return fhe.bootstrap(x, real_projection=real, target_level=20 if real else 11)

    m, raw = graph.trace()
    native.fhe_expand_and_inline(m, ctx, raw_sources=raw)
    with m.context, ir.Location.unknown() as loc:
        _, m, raw, bindings, ks = native._select_plan(m, raw, [ctx], [proposal], profile, {}, native.DEFAULT_RECIPES,
                                                      native.DEFAULT_CUSTOM_CALLS, True, (), 'a'*64, False)
        plan, = bindings.plans
        assert original == [(plan.ideal, plan.pre_steps-1)]
        assert plan.manifest()['pre_steps'] == plan.pre_steps
        native.convert_fhe_to_rns(m, ctx, raw_sources=raw, bootstrap_profile=bindings, profile=profile,
                                  keyswitches=ks, allow_research=True)
        attrs = m.operation.attributes
        recipes = unpack(attrs['hefra.recipes'])
        del attrs['hefra.recipe_selectors'], attrs['hefra.recipes']
        fn = m.body.operations[0].operation
        block = fn.regions[0].blocks[0]
        m.operation.location = fn.location = loc
        block.arguments[0].set_location(loc)
        for view in block.operations:
            view.operation.location = loc
        record = json.loads(canonical_json(ks.manifest()))
        attrs[KS_BINDING] = attr(digest(record))
        manifest = dict(recipes=recipes, keyswitch=record, numerical_status='Unknown', conditional_status='Unknown',
                        evk_storage='compact', imports=[], custom_contracts=[])
        return ctx, m, manifest, [plan.manifest()]


@pytest.mark.parametrize('real', [False, True], ids=['q34', 'q43'])
def test_rebound_rescale_provenance_and_prefix_rewrite(monkeypatch, real):
    from hefra.mlir import ir
    from hefra.stage1 import Stage1Error
    from hefra.stage1._native_artifact import _bootstrap_record, _scan
    ctx, m, manifest, plans = _lower(monkeypatch, real)
    with m.context, ir.Location.unknown():
        fn = m.body.operations[0].operation
        ops = [v.operation for v in fn.regions[0].blocks[0].operations]

        face = (['x'], [dict(error=1e-8, max_abs_bound=1.)], {}, [], True)
        manifest.update(_scan(m, ctx, *face, compact=True, variable=True))

        def replay():
            assert m.operation.verify()
            manifest['bootstrap'] = _bootstrap_record(fn, plans)
            return _scan(m, ctx, *face, manifest)

        baseline = replay()
        drops = [op for op in ops if op.name in ('rns.rescale_last', 'rns.rescale_basis')]
        for i in (0, 4, 6, len(drops)-2):  # prefix, dual drop, inverse, terminal recovery
            left, right = drops[i:i+2]
            original = right.operands[0]
            right.operands[0] = left.operands[0]
            with pytest.raises(Stage1Error, match='rescale component provenance'):
                replay()
            right.operands[0] = original
        # Both drops still have distinct inputs and correct types, but the
        # components of the source aggregate have been reversed.
        left, right = (drop.operands[0].owner.operation for drop in drops[:2])
        left.operands[0], right.operands[0] = right.operands[0], left.operands[0]
        with pytest.raises(Stage1Error, match='rescale component provenance'):
            replay()
        left.operands[0], right.operands[0] = right.operands[0], left.operands[0]
        # A distinct c1 of the right type from a sibling CT is not a pair.
        sibling = next(op for op in ops if op.name == 'rns.ct_pack')
        original = right.operands[0]
        right.operands[0] = sibling.operands[1]
        with pytest.raises(Stage1Error, match='rescale component provenance'):
            replay()
        right.operands[0] = original
        if real:
            final = [op for op in ops if op.name == 'rns.drop_limbs']
            original = final[1].operands[0]
            final[1].operands[0] = final[0].operands[0]
            with pytest.raises(Stage1Error, match='recovery projection'):
                replay()
            final[1].operands[0] = original
            # Move independent recovery PT preparation ahead of the split.
            # It is still a public input, not a second complex branch.
            packs = [op for op in ops if op.name == 'rns.ct_pack']
            conj = next(op for op in packs if op.operands[0].owner.operation.name == 'rns.automorphism'
                        and int(op.operands[0].owner.attributes['galois_elt']) == 2*ctx.N-1)
            last_pt = next(op for op in reversed(ops) if op.name == 'rns.pt_unpack')
            last_pt.move_after(conj)
            # Component reuse also makes these two same-port aggregate
            # instructions independent. The split is no longer next to conj.
            split, doubled = packs[packs.index(conj)+1:packs.index(conj)+3]
            split.move_after(doubled)
            assert replay() == baseline
            # A real branch may not instead read a pre-split complex part.
            add = doubled.operands[0].owner.operation
            add.operands[0] = split.operands[0].owner.operands[0]
            with pytest.raises(Stage1Error, match='projection'):
                replay()
