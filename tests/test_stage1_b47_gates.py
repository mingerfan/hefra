"""B4.7 Gate 1A: real SSA, bound literals and two separate RN64 divisions."""
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pytest

from oracle import ckks
from oracle.crypto_context import CryptoContext as OracleContext, scale_bits
from test_m0_golden import BUILTINS, U32, _evk_blob, _flatten
from test_s2c_first import _proposal
from test_s2c_real import _ctx as _q43
from test_stage1_native import _block, _catalog, _evaluate, _ops

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
B, D = 2.**38, 2.**40


def _small():
    from hefra.stage1 import CryptoContext
    # The exact Q14 -> Q12 tail from the real plan, on an executable tiny ring.
    ctx = _q43()
    q = ctx.working_prime_universe[8:14]
    return CryptoContext(8, q, ctx.ordered_P[:3], tuple(q[:i] for i in range(2, 7)),
                         (q[:2], q[2:4], q[4:]), security_profile='test-only-ternary')


def _ct(level, scale):
    return f'!fhe.ct<ctx=@ctx0, keyset=@ks0, level={level}, ncomp=2, scale={scale:.17e}:f64>'


def _plan(model, ctx, **options):
    from hefra.stage1 import DEFAULT_CUSTOM_CALLS, fhe_expand_and_inline, fhe_level_and_scale_plan
    module, raw = model.trace()
    fhe_expand_and_inline(module, ctx, raw_sources=raw, custom_calls=options.get('custom_calls', DEFAULT_CUSTOM_CALLS))
    fhe_level_and_scale_plan(module, ctx, raw_sources=raw, **options)
    assert module.operation.verify()
    return module, raw


def _pair(x, y, q, target):
    from hefra.dsl import fhe
    unit = q[-1]*q[-2] / (B*B/target)
    rel = fhe.relin(fhe.square(x) if y is None else fhe.mul(x, y))
    lift = fhe.mul_plain(rel, fhe.encode(1., scale=unit))
    return fhe.rescale_next(fhe.rescale_next(lift))


def _pairs(ctx):
    from hefra.dsl import fhe_func
    port = _ct(4, B)

    @fhe_func(logN=3, input_types=[port, port], input_bounds={'x': [-.5, .5], 'y': [-.5, .5]})
    def model(x, y):
        q = ctx.working_prime_universe
        return _pair(x, None, q, B), _pair(x, y, q, D)
    return model


def _ports(module, name):
    from hefra.mlir import inspect_type
    return [inspect_type(op.results[0].type) for op in _ops(module, name)]


def test_pairs_stage2_cpu_and_decrypt(tmp_path):
    from hefra.stage1 import compile_stage1, verify_rns_artifact
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    ctx = _small()
    a = compile_stage1(_pairs(ctx), tmp_path/'pairs', context=ctx)
    a = verify_rns_artifact(a.root)
    assert a.module.operation.verify() and a.manifest['numerical_status'] == 'Verified'
    assert [p['scale_bits'] for p in a.manifest['interface']['outputs']] == [scale_bits(B), scale_bits(D)]
    q = ctx.working_prime_universe
    expected = []
    for target in (B, D):
        unit = float(Fraction(q[-1]*q[-2]*int(target), int(B*B)))
        lift = float(Fraction(B*B)*Fraction(unit))
        mid = float(Fraction(lift)/q[-1])
        assert float(Fraction(mid)/q[-2]) == target
        expected.extend([(6, 3, B*B), (6, 2, B*B), (6, 2, lift), (5, 2, mid), (4, 2, target)])
    assert [(len(t['basis']), t['ncomp'], scale_bits(t['scale'])) for t in _ports(a.module, 'rns.ct_pack')] == [
        (k, n, scale_bits(s)) for k, n, s in expected]
    assert len(_ops(a.module, 'rns.rescale_last')) == 8 and not _ops(a.module, 'rns.rescale_basis')

    c = OracleContext(ctx.N, q, ctx.ordered_P, ctx.basis_at_level, ctx.digit_partition)
    sk = ckks.keygen(c, 20)
    rk = ckks.evk_gen_relin(sk, c, 21)
    xs, ys = (-.375, .125, .25, -.5), (.25, -.375, .5, -.125)
    inputs = [ckks.encrypt(slots, q, B, sk, c, seed) for slots, seed in ((xs, 22), (ys, 23))]
    blob = _evk_blob(rk, U32)
    digest = sha256(blob).hexdigest()
    key = tmp_path/'relin.bin'
    key.write_bytes(blob)
    store = tmp_path/'params'
    path = compile_stage2_cpu(a.root, tmp_path/'pairs.hefra', param_store_dir=store, residue_format=U32,
                              evk_content_ids={'ks0.relin': digest})
    results, _, stats = run_cpu_bundle(path, *(_flatten(x.components) for x in inputs), allowlist=BUILTINS,
                                       residue_format=U32, bundle_sha256=sha256(path.read_bytes()).digest(),
                                       param_store_dir=store, mounts={('evk', digest): key})
    assert stats.invocations_completed == 1 and stats.live_allocations == 0
    oracle = _evaluate(a, inputs, {'ks0.relin': rk})
    for words, ct, rhs in zip(results, oracle, (xs, ys), strict=True):
        assert words == _flatten(ct.components)  # all CPU residues, not only the decoded slots
        assert ckks.decrypt(ct, sk, c) == pytest.approx([x*y for x, y in zip(xs, rhs)], abs=1.e-8, rel=0)


def test_planned_pair_replays_inline_witness(tmp_path):
    from hefra.stage1 import compile_stage1
    from hefra.stage1.native import verify_planned_artifact
    ctx = _small()
    a = compile_stage1(_pairs(ctx), tmp_path/'v2', context=ctx, preserve_fhe=True)
    b = verify_planned_artifact(a.root)
    assert b.root_digest == a.root_digest and b.manifest['version'] == 2
    assert b.manifest['numerical_status'] == 'Verified' and all(r['inline'] for r in b.manifest['raw_blobs'])
    assert len(_ops(b.module, 'fhe.rescale_next')) == 4


def _variant(ctx, fault, level=4):
    from hefra.dsl import fhe, fhe_func
    a = B/2 if fault in ('square_input', 'left_input') else B
    b = B/2 if fault == 'right_input' else B
    mul = fault in ('left_input', 'right_input')
    d = math.prod(Fraction(ctx.divisor(i)) for i in (level, level-1))
    if fault == 'triple':
        d *= Fraction(ctx.divisor(level-2))
    scale = float(d*int(D)/int(a*(b if mul else a)))
    if fault == 'low_pt':
        scale = 2.**24
    if fault == 'bad_end':
        scale *= 16
    if fault == 'no_relin':
        a *= a  # A CT2 with exactly the expected scale is not a relin.

    @fhe_func(logN=ctx.N.bit_length()-1, input_types=[_ct(level, a), _ct(level, b)])
    def graph(x, y):
        if fault == 'no_relin':
            rel = x
        else:
            prod = fhe.mul(x, y) if mul else fhe.square(x)
            rel = fhe.relin(prod)
        unit = {'not_one': [1., 1., math.nextafter(1., 2.), 1.], 'compact': [1., 1., 1.]}.get(fault, 1.)
        lift = fhe.mul_plain(rel, fhe.encode(unit, scale=scale))
        mid = fhe.rescale_next(lift)
        if fault == 'single':
            return mid
        if fault == 'drop_second':
            return fhe.mod_drop(mid, level-2)
        if fault == 'rotate':
            mid = fhe.rotate(mid, -1)
        if fault == 'add':
            mid = mid + mid
        end = fhe.rescale_next(mid)
        if fault == 'triple':
            return fhe.rescale_next(end)
        if fault == 'return_mid':
            return end, mid
        if fault == 'second_use':
            return end, fhe.rescale_next(mid)
        if fault == 'prod':
            return end, prod
        if fault == 'rel':
            return end, rel
        if fault == 'lift':
            return end, lift
        return end
    return graph


@pytest.mark.parametrize('fault', ['single', 'drop_second', 'rotate', 'add', 'return_mid', 'second_use', 'triple',
                                   'bad_end', 'square_input', 'left_input', 'right_input', 'no_relin', 'prod',
                                   'rel', 'lift', 'not_one', 'compact', 'low_pt'])
def test_pair_must_be_closed(fault):
    from hefra.stage1 import PlanningUnsat, Profile, verify_fhe_crypto_contract
    ctx = _small()
    # Construct an otherwise well-typed low-scale encode, then replay the default gate.
    m, raw = _plan(_variant(ctx, fault), ctx, profile=Profile(b_min=24.) if fault == 'low_pt' else Profile())
    failure = {'low_pt': 'below b_min', 'triple': 'drift band at level 2', 'bad_end': 'drift band at level 2',
               'square_input': 'drift band at level 4', 'left_input': 'drift band at level 4',
               'right_input': 'drift band at level 4'}.get(fault, 'drift band at level 3')
    with pytest.raises(PlanningUnsat, match=failure):
        verify_fhe_crypto_contract(m, ctx, raw_sources=raw)


def test_drop_in_place_of_first_quotient():
    from hefra.mlir import ir
    from hefra.stage1 import PlanningUnsat, verify_fhe_crypto_contract
    from hefra.stage1._native_mlir import ct_type, info
    ctx = _small()
    m, raw = _plan(_variant(ctx, None), ctx)
    # Rebuild the typed suffix *after* planning: no automatic management may
    # repair a substituted drop. Keep its one remaining real quotient correct.
    with m.context, ir.Location.unknown():
        first, second = (op.operation for op in _ops(m, 'fhe.rescale_next'))
        lift = first.operands[0]
        s = info(lift.type)['scale']
        drop = ir.Operation.create('fhe.mod_drop', operands=[lift], results=[ct_type(level=3, scale=s)],
                                   attributes={'target_level': ir.Attribute.parse('3:i32')}, ip=ir.InsertionPoint(first))
        second.operands[0] = drop.result
        first.erase()
        second.result.set_type(ct_type(level=2, scale=s/ctx.divisor(3)))
        fn = m.body.operations[0]
        fn.attributes['function_type'] = ir.TypeAttr.get(ir.FunctionType.get(fn.type.inputs, [second.result.type]))
        assert m.operation.verify()
    with pytest.raises(PlanningUnsat, match='drift band at level 2'):
        verify_fhe_crypto_contract(m, ctx, raw_sources=raw)


@pytest.mark.parametrize('level', [2, 37, 38], ids=['Q5-4-2', 'Q41-39-38', 'Q42-41-39'])
def test_no_double_prime_hop_in_either_position(level):
    from hefra.stage1 import PlanningUnsat, verify_fhe_crypto_contract
    ctx = _q43()
    m, raw = _plan(_variant(ctx, None, level), ctx)
    # The terminal would pass drift; the physical basis transition is the issue.
    assert _ports(m, 'fhe.rescale_next')[-1]['scale'] == pytest.approx(D, rel=1.e-15)
    with pytest.raises(PlanningUnsat, match=f'drift band at level {level-1}'):
        verify_fhe_crypto_contract(m, ctx, raw_sources=raw)


@pytest.mark.parametrize('swap', [False, True], ids=['non-tail', 'non-subset'])
def test_no_rational_basis_substitution(swap):
    from hefra.stage1 import PlanningUnsat, verify_fhe_crypto_contract
    ctx = _small()
    q = ctx.working_prime_universe
    levels = (q[:2], q[:3], q[:4], q[:3]+q[4:]) if swap else (q[:2], q[:3], q[:4], q[:4]+q[5:], q)
    ctx = replace(ctx, catalog='rational', basis_at_level=levels)
    m, raw = _plan(_variant(ctx, None, len(levels)-1), ctx)
    assert _ports(m, 'fhe.rescale_next')[-1]['scale'] == D
    with pytest.raises(PlanningUnsat, match='drift band'):
        verify_fhe_crypto_contract(m, ctx, raw_sources=raw)


def test_pair_does_not_exempt_native_rn64_check():
    from hefra.mlir import ir
    from hefra.stage1 import Stage1Error, verify_fhe_crypto_contract
    from hefra.stage1._native_mlir import ct_type, info
    ctx = _small()
    m, raw = _plan(_variant(ctx, None), ctx)
    with m.context, ir.Location.unknown():
        mid = _ops(m, 'fhe.rescale_next')[0].results[0]
        mid.set_type(ct_type(level=3, scale=math.nextafter(info(mid.type)['scale'], math.inf)))
    with pytest.raises(Stage1Error, match='RN64 rescale quotient'):
        verify_fhe_crypto_contract(m, ctx, raw_sources=raw)


def test_argument_cannot_witness_unit_even_with_exact_input_bound():
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import PlanningUnsat, verify_fhe_crypto_contract
    ctx = _small()
    q = ctx.working_prime_universe

    @fhe_func(logN=3, input_types=[_ct(4, B), 'tensor<4xf64>'])
    def graph(x, raw):
        lift = fhe.relin(fhe.square(x)) * fhe.encode(raw, scale=q[-1]*q[-2]/B)
        return fhe.rescale_next(fhe.rescale_next(lift))

    m, raw = _plan(graph, ctx)
    with pytest.raises(PlanningUnsat, match='drift band'):
        verify_fhe_crypto_contract(m, ctx, raw_sources=raw, input_bounds={1: [1., 1.]})


def test_pair_requires_exact_bytes_and_public_authorization(tmp_path):
    from hefra.mlir import ir
    from hefra.stage1 import (DEFAULT_CUSTOM_CALLS, DEFAULT_RECIPES, PlanningUnsat, Profile, Stage1Error,
                              verify_fhe_crypto_contract)
    from hefra.stage1._native_analysis import _hard_gate
    ctx = _small()
    m, raw = _plan(_variant(ctx, None), ctx)
    key, = raw
    path = tmp_path/'one'
    path.write_bytes(raw[key])
    with m.context, ir.Location.unknown(), pytest.raises(PlanningUnsat, match='drift band'):
        _hard_gate(m, ctx, Profile(), DEFAULT_CUSTOM_CALLS, False, DEFAULT_RECIPES, raw_sources=None)
    for sources in (None, {}, {key: path}, {key: bytearray(raw[key])}):
        with pytest.raises(PlanningUnsat, match='drift band'):
            verify_fhe_crypto_contract(m, ctx, raw_sources=sources)
    for data in (raw[key][:-1], bytes(len(raw[key]))):
        with pytest.raises(Stage1Error, match='constant content mismatch'):
            verify_fhe_crypto_contract(m, ctx, raw_sources={key: data})
    # Neither division is elided in the error proof, including its capacity check.
    a = verify_fhe_crypto_contract(m, ctx, raw_sources=raw)
    mid, end = [a.bounds[op.results[0]] for op in _ops(m, 'fhe.rescale_next')]
    assert a.conclusion == 'Verified' and end.error > mid.error > Profile().E_rescale
    a = verify_fhe_crypto_contract(m, ctx, input_bounds={0: 2.**60}, raw_sources=raw, warn=False)
    assert a.conclusion == 'Unknown' and 'capacity' in a.diagnostic


def _ps(x):
    from benchmarks.resnet20_native import scale_plan as p, simulate as sim
    from hefra.dsl import fhe
    q, c = p.Q, sim.C

    def times(v, w, scale):
        return fhe.rescale_next(fhe.mul_plain(v, fhe.encode(w, scale=scale)))

    x = fhe.mod_drop(times(x, 1., q[23]/4), 11)
    u = _pair(x, None, q[:14], B)
    v = _pair(u, None, q[:12], B)
    h = fhe.mod_drop(times(u, c[6], q[11]) + fhe.encode(c[4], scale=B), 7)
    high = _pair(h, v, q[:10], D)
    linear = fhe.mod_drop(times(x, c[1], 4*q[13]), 5)
    quadratic = fhe.mod_drop(times(u, c[2], 4*q[11]), 5)
    return linear + quadratic + high + fhe.encode(np.full(16*32*32, c[0]), scale=D)


def test_q43_degree_six_ps_all_ports(tmp_path):
    from benchmarks.resnet20_native import scale_plan as p
    from hefra.dsl import fhe_func
    from hefra.mlir import inspect_type
    from hefra.stage1 import compile_stage1, verify_fhe_crypto_contract, verify_rns_artifact
    ctx = _q43()
    model = fhe_func(logN=16, input_types=[_ct(21, D)], input_bounds={'x': [-.5, .5]})(_ps)
    m, raw = _plan(model, ctx)
    analysis = verify_fhe_crypto_contract(m, ctx, raw_sources=raw, input_bounds={0: [-.5, .5]})
    assert analysis.conclusion == 'Verified'
    plan = p.Plan()
    plan.activate('relu', replace(plan.edges[0], q=24))
    edges = plan.edges[1:]
    expected = [(e.q, 3 if e.op in ('square', 'mul') else 2, p.bits(e.scale)) for e in edges]
    pts = [(e.q, p.bits(e.pt)) for e in edges if e.pt is not None]
    names, actual = [], []
    for op in _block(m).operations:
        if op.operation.name in ('func.return', 'fhe.const_raw', 'fhe.encode'):
            continue
        t = inspect_type(op.results[0].type)
        names.append(op.operation.name.removeprefix('fhe.'))
        actual.append((p.PREFIX[t['level']], t['ncomp'], scale_bits(t['scale'])))
    assert names == [{'rs': 'rescale_next', 'drop': 'mod_drop'}.get(e.op, e.op) for e in edges]
    assert actual == expected
    assert [(p.PREFIX[t['level']], scale_bits(t['scale'])) for t in _ports(m, 'fhe.encode')] == pts
    a = compile_stage1(model, tmp_path/'ps', context=ctx)
    a = verify_rns_artifact(a.root)
    assert a.module.operation.verify() and a.manifest['numerical_status'] == 'Verified'
    assert [(len(t['basis']), t['ncomp'], scale_bits(t['scale'])) for t in _ports(a.module, 'rns.ct_pack')] == expected
    assert [(len(t['basis']), scale_bits(t['scale'])) for t in _ports(a.module, 'rns.encode_ckks')] == pts
    assert len(_ops(a.module, 'rns.rescale_last')) == 20 and not _ops(a.module, 'rns.rescale_basis')
    for side, q in [('inputs', 24), ('outputs', 8)]:
        port, = a.manifest['interface'][side]
        assert tuple(port['basis']) == p.Q[:q] and port['scale_bits'] == scale_bits(D)


def _masked_graph(case):
    from hefra.dsl import fhe, fhe_func
    q = _q43().working_prime_universe

    @fhe_func(logN=16, input_types=[_ct(5, D)])
    def masked(x):
        def term(v, index, w):
            mask = np.zeros(index+1)  # intentionally compact; all remaining slots are zero
            mask[index] = w
            return fhe.mul_plain(v, fhe.encode(mask, scale=q[7]))

        if case.startswith('wrap'):
            # With Hefra's left rotation slot zero lands at S-1, not at 1.
            first = fhe.rotate(term(x, 0, .625), 1-32768)
            total = first + term(x, 32767 if case == 'wrap_bad' else 1, .625)
        else:
            # 16 disjoint rows: sum of diagonal maxima = 5, max row L1 = .3125.
            # BSGS places the mask *before* the giant rotation.
            width = 4 if case == 'bsgs' else 16
            babies = [x] + [fhe.rotate(x, j) for j in range(1, width)]
            groups = []
            for g in range(0, 16, width):
                terms = []
                for j, v in enumerate(babies):
                    row = 0 if case == 'overlap' and j < 4 else g+j
                    terms.append(term(v, row+g, .3125 if j % 2 else -.3125))
                group = sum(terms[1:], terms[0])
                groups.append(fhe.rotate(group, g) if g else group)
            total = sum(groups[1:], groups[0])
        entry = fhe.mod_drop(fhe.rescale_next(total), 3)
        out = fhe.bootstrap(entry, target_level=21, real_projection=True)
        # A disjoint mask after refresh probes retention of both location and
        # the real domain. This zero ideal output still has uncertified noise.
        probe = fhe.rescale_next(out * fhe.encode([0.]*32 + [1.], scale=q[23]))
        return out, probe
    return masked


@pytest.fixture
def masked_plan(monkeypatch):
    from hefra.stage1._native_bootstrap_plan import BootstrapBindings, BootstrapTrial
    from hefra.stage1._native_bootstrap_strategy import BootstrapContract
    # The external strategy's rewrite phase is the identity. Isolate it here;
    # the full compilation below registers the real L2 pass in a child process.
    monkeypatch.setattr(BootstrapContract, 'rewrite', lambda self, module: None)
    ctx = _q43()

    def plan(case):
        trial = BootstrapTrial(_proposal('s2c_q43_real_k17').contract(ctx), ())
        m, raw = _plan(_masked_graph(case), ctx, bootstrap_profile=trial, allow_research=True)
        block, = (fn.regions[0].blocks[0] for fn in m.body.operations if len(fn.regions[0].blocks))
        bindings = BootstrapBindings(tuple(trial.plans))
        opts = dict(bootstrap_profile=replace(bindings, input_digest=bindings.origins(block)),
                    allow_research=True, warn=False)
        return m, raw, block, opts
    return plan


@pytest.mark.parametrize('case', ['direct', 'bsgs', 'wrap_ok'])
def test_masked_layers_into_real_refresh(masked_plan, case):
    from hefra.stage1 import verify_fhe_crypto_contract
    m, raw, block, opts = masked_plan(case)
    call, = (v.operation for v in block.operations if v.operation.name == 'func.call')
    for bound in ([-1., 1.], {'max_abs_bound': 1.}):
        a = verify_fhe_crypto_contract(m, _q43(), input_bounds={0: bound}, raw_sources=raw, **opts)
        entry, out = a.bounds[call.operands[0]], a.bounds[call.result]
        assert (entry.lo is None) == isinstance(bound, dict)
        expected = .625 if case == 'wrap_ok' else .3125
        assert expected <= entry.magnitude <= math.nextafter(expected, math.inf)
        assert math.isfinite(entry.error) and (out.lo, out.hi) == (-entry.magnitude, entry.magnitude)
        probe = a.bounds[block.operations[-1].operands[1]]
        assert probe.lo == probe.hi == 0.
        assert out.error == probe.error == math.inf
        assert a.conclusion == a.conditional_conclusion == 'Unknown' and 'bootstrap' in a.diagnostic


@pytest.mark.parametrize('case', ['overlap', 'wrap_bad'])
def test_one_bad_row_rejects_refresh(masked_plan, case):
    from hefra.stage1 import PlanningUnsat, verify_fhe_crypto_contract
    m, raw, _, opts = masked_plan(case)
    with pytest.raises(PlanningUnsat, match='bootstrap input outside reference domain'):
        verify_fhe_crypto_contract(m, _q43(), input_bounds={0: [-1., 1.]}, raw_sources=raw, **opts)


def test_unbound_mask_rejects_refresh(masked_plan, tmp_path):
    from hefra.stage1 import PlanningUnsat, Stage1Error, verify_fhe_crypto_contract
    m, raw, _, opts = masked_plan('direct')
    key = next(iter(raw))
    path = tmp_path/'mask'
    path.write_bytes(raw.pop(key))
    for sources in (raw, {**raw, key: path}):
        with pytest.raises(PlanningUnsat, match='bootstrap input outside reference domain'):
            verify_fhe_crypto_contract(m, _q43(), raw_sources=sources, **opts)
    with pytest.raises(Stage1Error, match='constant content mismatch'):
        verify_fhe_crypto_contract(m, _q43(), raw_sources={**raw, key: bytes(path.stat().st_size)}, **opts)


def test_complex_is_not_real_and_recipe_drops_polynomial_slots():
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Stage1Error, verify_fhe_crypto_contract
    ctx, _ = _catalog()

    @fhe_func(logN=3)
    def nonlinear(x: fhe.Ciphertext):
        return fhe.relu(x + [.5]) - [.375]

    m, raw = _plan(nonlinear, ctx)
    with pytest.raises(Stage1Error, match='requires real slots'):
        verify_fhe_crypto_contract(m, ctx, input_bounds={0: {'max_abs_bound': 0.}}, raw_sources=raw)
    a = verify_fhe_crypto_contract(m, ctx, input_bounds={0: [0., 0.]}, raw_sources=raw)
    b = a.bounds[_block(m).operations[-1].operands[0]]
    # The polynomial gives .375 in slot 0, but the source ReLU gives .5.
    assert b.hi >= .125 and b.error >= .125


@pytest.mark.parametrize('certified', [True, False])
def test_custom_doubling_or_no_slot_transfer(certified):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import CustomCall, CustomContract, CustomRegistry, NumericalTransfer, verify_fhe_crypto_contract
    ctx, _ = _catalog()
    c = CustomContract('test.doubling@1', numerical_transfer=NumericalTransfer(2) if certified else None)
    options = dict(custom_calls=CustomRegistry([CustomCall(c, 'B')]), allow_research=True)

    @fhe_func(logN=3)
    def model(x: fhe.Ciphertext):
        z = fhe.custom_call(c.semantic_id, x + [.125])
        return z, z - [.5], z - z

    m, raw = _plan(model, ctx, **options)
    a = verify_fhe_crypto_contract(m, ctx, raw_sources=raw, input_bounds={0: [0., 0.]}, warn=False, **options)
    z, diff, zero = [a.bounds[v] for v in _block(m).operations[-1].operands]
    if certified:
        assert z.hi == .5 and diff.lo == diff.hi == 0.
    else:
        assert z.magnitude == diff.magnitude == math.inf
    assert zero.lo == zero.hi == zero.error == 0.


def test_uniform_fast_path_and_live_slot_lifetime(monkeypatch):
    from weakref import WeakValueDictionary
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import _native_analysis as analysis
    ctx, _ = _catalog()

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext):
        uniform = x + .25
        start = uniform + [-.5]
        y = start
        for _ in range(128):
            y = fhe.rotate(y, 1)
        return uniform, start, y, -fhe.conjugate(y) + start

    m, raw = _plan(graph, ctx)
    live = WeakValueDictionary()
    bound = analysis._SlotBound
    peak = 0

    def track(lo, hi):
        nonlocal peak
        sb = bound(lo, hi)
        live[id(sb)] = sb
        peak = max(peak, len(live))
        return sb

    monkeypatch.setattr(analysis, '_SlotBound', track)
    a = analysis.verify_fhe_crypto_contract(m, ctx, raw_sources=raw, input_bounds={0: [0., 0.]})
    uniform, start, y, diff = [a.bounds[v] for v in _block(m).operations[-1].operands]
    assert uniform.lo == uniform.hi == .25
    assert start.lo == y.lo == -.25 and start.hi == y.hi == .25
    assert diff.magnitude <= 2*math.ulp(.25) and diff.error > y.error > start.error
    assert 0 < peak < 10 and not live  # not one vector per SSA value


def test_vector_outward_rounding_and_signed_corners():
    from hefra.stage1._native_analysis import _SlotBound, _slot_binary, _vec_add_outward, _vec_mul_outward
    tiny = math.ulp(0.)
    x = np.array([0., -.25, .375, tiny, -tiny, .1, 1., -1.])
    y = np.array([1., 0., -.375, .25, .25, .2, 2.**-53, 2.**-54])
    with np.errstate(under='ignore'):
        for op, exact in ((_vec_mul_outward, Fraction.__mul__), (_vec_add_outward, Fraction.__add__)):
            lo, hi = op(x, y, -math.inf), op(x, y, math.inf)
            for i, (a, b) in enumerate(zip(x.tolist(), y.tolist(), strict=True)):
                r = exact(Fraction(a), Fraction(b))
                assert float(lo[i]) <= r <= float(hi[i])
                if not a or not b or not r:
                    assert lo[i] == hi[i] == float(r)
    a = _SlotBound(np.array([-3., -2., 1.]), np.array([-2., 4., 3.]))
    b = _SlotBound(np.array([-5., -4., -2.]), np.array([2., 1., -1.]))
    for op, lhs, rhs, lo, hi in [('mul', a, b, [-6., -16., -6.], [15., 8., -1.]),
                                 ('square', a, a, [4., 0., 1.], [9., 16., 9.]),
                                 ('sub', a, b, [-5., -3., 2.], [3., 8., 5.])]:
        out = _slot_binary(op, lhs, rhs)
        assert np.all(out.lo <= lo) and np.all(out.hi >= hi)
        assert np.all(out.lo >= np.nextafter(lo, -math.inf)) and np.all(out.hi <= np.nextafter(hi, math.inf))
        if op == 'square':
            assert out.lo[1] == 0.


def test_vector_overflow_fails_closed():
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import verify_fhe_crypto_contract
    ctx, _ = _catalog()

    @fhe_func(logN=3)
    def model(x: fhe.Ciphertext):
        y = x + [1.]
        return y+y

    m, raw = _plan(model, ctx)
    a = verify_fhe_crypto_contract(m, ctx, input_bounds={0: 1.e308}, raw_sources=raw, warn=False)
    b = a.bounds[_block(m).operations[-1].operands[0]]
    assert b.magnitude == b.error == math.inf and a.conclusion == 'Unknown'


def _conv(x, layer, scale):
    """Actual seed-20 CHW, stride-one 3x3 diagonals with zero padding."""
    from hefra.dsl import fhe
    cout, cin, _, _ = layer.w.shape
    total = None
    for d in range(1-cout, cin):
        oc = np.arange(max(0, -d), min(cout, cin-d))
        for r in (-1, 0, 1):
            for c in (-1, 0, 1):
                mask = np.zeros((cout, 32, 32))
                mask[oc, max(0, -r):min(32, 32-r), max(0, -c):min(32, 32-c)] = (
                    layer.w[oc, oc+d, r+1, c+1, None, None])
                step = d*1024 + r*32 + c
                term = (fhe.rotate(x, step) if step else x) * fhe.encode(mask.ravel(), scale=scale)
                total = term if total is None else total + term
    return fhe.rescale_next(total) + fhe.encode(np.repeat(layer.b, 1024), scale=D)


def _compile_q43_chain(root):
    from hefra._build.build import build_native
    build_native(extensions='benchmarks/ckks_bootstrap')
    from benchmarks.resnet20_native import scale_plan as p, simulate as sim
    from hefra.bench.ckks_bootstrap import register_passes
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import NumericWarning, compile_stage1, verify_rns_artifact
    register_passes()
    layers, _, _ = sim.weights(20)

    @fhe_func(logN=16, input_types=[_ct(22, D)], input_bounds={'x': [-1., 1.]})
    def chain(x):
        stem = _conv(x, layers['stem'], p.Q[24])
        conv = _conv(_ps(stem), layers['s1b0.conv1'], p.Q[7])
        return fhe.bootstrap(fhe.mod_drop(conv, 3), target_level=21, real_projection=True)

    with pytest.warns(NumericWarning, match='bootstrap accuracy is not certified'):
        a = compile_stage1(chain, root, context=_q43(), allow_research=True,
                           bootstrap_passes=['bench-ckks-bootstrap-s2c-real{k=17}'])
    a = verify_rns_artifact(a.root, allow_research=True)
    assert a.module.operation.verify()
    m = a.manifest
    assert m['numerical_status'] == m['conditional_status'] == 'Unknown'
    plan, = m['bootstrap']['plans']
    assert plan['real_projection'] and plan['target_level'] == 21 and plan['input_scale_bits'] == p.bits(D)
    assert plan['proposal']['template'] == 's2c_q43_real_k17'
    assert len(_ops(a.module, 'rns.encode_ckks')) == 162+279+9+2
    out, = m['interface']['outputs']
    assert tuple(out['basis']) == p.Q[:24] and out['scale_bits'] == p.bits(D)


def test_q43_stem_ps_conv_bootstrap(tmp_path):
    # Native extensions are selected once per process. Release the multi-GiB
    # private template PT store immediately instead of retaining pytest roots.
    with tempfile.TemporaryDirectory(dir=tmp_path) as tmp:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), str(Path(tmp)/'chain')], check=True)


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    _compile_q43_chain(Path(sys.argv[1]))
