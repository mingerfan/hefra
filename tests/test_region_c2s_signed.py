"""B4.6.6-6f: SIGNED512 structure and adversarial portable handoffs, not a production DFT."""
from collections import Counter
from hashlib import sha256
import math
import os
import sys

import pytest

from test_region_c2s_lowering import (_calls, _copy, _ops, _rebind_giants, _rebind_implementation,
                                     _seal, _segment, _sites, build_signed)

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


@pytest.fixture(scope='module')
def twice(tmp_path_factory):
    return build_signed(tmp_path_factory.mktemp('signed'), twice=True)


@pytest.fixture
def forged(twice, tmp_path):
    # All mutations here are to controls, not payloads. Keep each edit in a
    # fresh MLIR context and never reuse a value from the fixture's module.
    from hefra.mlir import ir
    a = _copy(twice, tmp_path/'forged', share_blobs=True)
    with a.module.context, ir.Location.unknown():
        yield a


def _reject(a, match='Gate 1B', *, layout=False):
    from hefra.mlir import ir, passmanager
    from hefra.stage1 import Stage1Error, verify_rns_artifact
    _seal(a)  # Includes an ordinary MLIR verify: all signatures and dominance must still be legal.
    gate = passmanager.PassManager.parse('builtin.module(hefra-verify-rns-artifact)')
    gate.enable_verifier(False)
    if layout:
        with pytest.raises(ir.MLIRError):
            gate.run(a.module.operation)
    else:
        gate.run(a.module.operation)  # legal layout; the independent semantic gate must still reject
    with pytest.raises(Stage1Error, match=match) as rejected:
        verify_rns_artifact(a.root, allow_research=True)
    assert 'digest mismatch' not in str(rejected.value) and 'expansion binding mismatch' not in str(rejected.value)


def _tail(ops, call):
    start = ops.index(call)+1
    unpack, *steps, pack = ops[start:start+8]
    assert unpack.name == 'rns.ct_unpack' and unpack.operands[0] == call.result and pack.name == 'rns.ct_pack'
    return unpack, steps, pack


def _check_schedule(ctx, plan, layers):
    # Regenerate the *ordinary* two-sided FHE template only in the test. Gate
    # 1B itself must not run the proposal, the template builder or an encoder.
    from hefra.stage1 import Profile, scale_from_bits
    from hefra.stage1._native_bootstrap_plan import _inspect
    from hefra.stage1._native_bootstrap_strategy import BootstrapProposal
    c = BootstrapProposal(**plan['proposal']).contract(ctx)
    port = dict(ctx='ctx0', kind='fhe.ct', keyset='ks0', ncomp=2, level=3, scale=scale_from_bits(plan['input_scale_bits']))
    ref, _ = c.profile.build(ctx, c.internal_profile(Profile()), port, plan['target_level'], c.lift)
    _, schedule, _, start = _inspect(ref, ctx, True)
    assert start == plan['pre_steps']
    expected = list(schedule[:start])
    for length in (73, 139, 139)[:layers]:
        # One call result, then one distinct caller-side rescale result.
        expected.extend(schedule[start+length-1:start+length+1])
        start += length+1
    expected.extend(schedule[start:])
    assert expected == list(map(tuple, plan['schedule']))
    assert len(schedule)-len(expected) == {1: 72, 3: 348}[layers]


def _check_definition(a, layer, definition):
    from hefra.stage1 import scale_bits
    from hefra.stage1._native_mlir import info
    ctx = a.context
    q = ctx.basis_at_level[39-layer]
    qp = q+ctx.ordered_P
    assert len(qp) == 54-layer
    fn = a.module.body.operations[1+layer]
    assert fn.attributes['sym_name'].value == definition['definition_id']
    assert fn.attributes['sym_visibility'].value == 'private'
    assert fn.attributes['hefra.region_id'].value == definition['region_id'] == f'c2s.l{layer}'
    assert fn.attributes['hefra.region_policy'].value == definition['policy']
    block, = fn.regions[0].blocks
    arg, = block.arguments
    body = _segment(a, layer)
    assert body[0].name == 'rns.ct_unpack' and body[0].operands[0] == arg and body[-1].name == 'rns.ct_pack'
    for value, field in ((arg, 'input_scale_bits'), (body[-1].result, 'output_scale_bits')):
        t = info(value.type)
        assert t['kind'] == 'rns.ct' and tuple(t['basis']) == q and scale_bits(t['scale']) == definition[field]
    n, switches = (32, 10) if not layer else (63, 14)
    counts = Counter(op.name for op in body)
    assert counts['rns.ct_unpack'] == counts['rns.ct_pack'] == 1
    assert counts['rns.pt_unpack'] == counts['rns.pt_ref'] == definition['plaintexts']['count'] == n
    assert counts['rns.key_switch_inner'] == counts['rns.evk_ref'] == switches
    assert counts['rns.embed_p'] == 2 and counts['rns.poly_mul'] == 2*n
    assert (counts['rns.mod_up'], counts['rns.mod_down']) == ((16, 5) if not layer else (32, 9))
    assert not counts.keys() & {'func.call', 'rns.rescale_last', 'rns.rescale_basis', 'rns.mod_raise', 'rns.opaque_call'}
    refs = body[1:1+n+switches]
    assert [op.name for op in refs] == ['rns.pt_ref']*n + ['rns.evk_ref']*switches
    assert all(tuple(info(op.result.type)['basis']) == qp for op in refs)
    assert all(int(op.attributes['byte_len']) == 8*ctx.N*len(qp) for op in refs[:n])
    stride = (8, 2, 1)[layer]
    giants = (1, 2, 3) if not layer else (1, 2, 3, -4, -3, -2, -1)
    steps = [i*stride for i in range(1, 8)] + [g*8*stride for g in giants]
    expected = [pow(5, s % 256, 1024) for s in steps]
    assert [info(op.result.type)['galois_elt'] for op in refs[n:]] == expected
    reqs = [s['requirement'] for s in _sites(a, layer)]
    assert [r['galois_elt'] for r in reqs] == expected
    assert [r['source_value_id'] for r in reqs] == [0]*7 + list(range(1, len(giants)+1))
    assert all(tuple(r['working_basis']) == q for r in reqs)
    if layer:
        # PT numbers are cyclic-diagonal order, not signed-bucket order.
        # Exactly the seven nonzero babies feed PTs 32..38 of giant -4.
        for b, ref in enumerate(refs[32:39], 1):
            unpack, = (u.owner for u in ref.result.uses)
            pair = [op for op in body if op.name == 'rns.poly_mul' and op.operands[1] == unpack.result]
            assert len(pair) == 2
            assert all(int(mul.operands[0].owner.attributes['galois_elt']) == expected[b-1] for mul in pair)
    return [op.attributes['pt_id'].value for op in refs[:n]]


def _check_chain(a, layers):
    from hefra.stage1 import scale_bits
    from hefra.stage1._native_mlir import info
    from hefra.stage1._native_sse import verify_lifts
    m, ctx = a.manifest, a.context
    ops, calls = _ops(a), _calls(a)
    main = a.module.body.operations[0].regions[0].blocks[0]
    ports = {v: info(v.type) or {} for v in main.arguments}
    ports.update({v: info(v.type) or {} for op in ops for v in op.results})
    lifts = verify_lifts(ops, ports, ctx, m, True)
    main_cts = [v for v, t in ports.items() if t.get('kind') == 'rns.ct']
    defs = m['regions']['definitions']
    plans = m['bootstrap']['plans']
    assert len(lifts) == len(plans) and len(calls) == layers*len(plans)
    assert all(op.name != 'rns.embed_p' and (op.name != 'rns.pt_ref' or
               tuple(ports[op.result]['basis']) in ctx.basis_at_level) for op in ops)
    for site, (plan, lift) in enumerate(zip(plans, lifts.values(), strict=True)):
        assert 'region' not in plan and plan['real_projection']
        assert plan['region_calls'] == [dict(site_scope=plan['site_id'], region_id=d['region_id'],
                                            definition_id=d['definition_id']) for d in defs]
        _check_schedule(ctx, plan, layers)
        pack = ops[lift[2]-1]  # verify_lifts returns the exclusive end of the actual SSE interval.
        for layer, d in enumerate(defs):
            call = calls[site*layers+layer]
            assert call.attributes['callee'].value == d['definition_id'] and call.operands[0] == pack.result
            assert [u.owner for u in pack.result.uses] == [call]
            assert scale_bits(ports[call.operands[0]]['scale']) == d['input_scale_bits']
            assert scale_bits(ports[call.result]['scale']) == d['output_scale_bits']
            unpack, steps, pack = _tail(ops, call)
            drop_name = 'rns.rescale_basis' if layer == 2 else 'rns.rescale_last'
            assert [op.name for op in steps] == ['rns.intt', drop_name, 'rns.ntt']*2
            for j in range(2):
                inv, drop, fwd = steps[3*j:3*j+3]
                assert inv.operands[0] == unpack.results[j] and drop.operands[0] == inv.result
                assert fwd.operands[0] == drop.result and pack.operands[j] == fwd.result
            assert len(ports[pack.result]['basis']) == (42, 41, 39)[layer]
            assert ports[pack.result]['scale'] == ports[call.result]['scale']/ctx.divisor(39-layer)
        if layers == 3:
            # The split conjugation consumes the *caller*'s real Q39 tail.
            # Main CT numbering counts all six calls, not private body packs.
            split = next(s['requirement'] for s in m['keyswitch']['sites']
                         if s['requirement']['scope'] == plan['site_id'] and s['requirement']['kind'] == 'conj')
            assert main_cts[split['source_value_id']] == pack.result


def test_d1_signed_single_site(tmp_path):
    from hefra.mlir import ir
    a = build_signed(tmp_path, layers=1)
    with a.module.context, ir.Location.unknown():
        definition, = a.manifest['regions']['definitions']
        assert len(a.module.body.operations) == 2 and len(_check_definition(a, 0, definition)) == 32
        _check_chain(a, 1)


def test_d3_two_sites_share_three_definitions(twice, monkeypatch):
    from hefra.mlir import ir
    from hefra.stage1 import Stage1Error, scale_bits, verify_rns_artifact
    from hefra.stage1.nonlinear import digest
    from hefra.stage1._native_s2c_first import S2CFirst
    # Reopening must depend only on the trusted L0 verifier, not on L2.
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, 'benchmarks.ckks_bootstrap.c2s_layer0_double_region', None)
        patch.setattr(S2CFirst, 'build', lambda *args: pytest.fail('Gate 1B rebuilt the template'))
        with pytest.raises(Stage1Error, match='research'):
            verify_rns_artifact(twice.root)
        a = verify_rns_artifact(twice.root, allow_research=True)
    assert a.root_digest == twice.root_digest and a.module.operation.verify()
    m = a.manifest
    assert m['version'] == m['regions']['version'] == 1 and m['keyswitch']['version'] == 2
    assert m['numerical_status'] == m['conditional_status'] == 'Unknown'
    first, second = m['bootstrap']['plans']
    assert first['site_id'] != second['site_id'] and len(m['interface']['inputs'][0]['basis']) == 6
    outputs = m['interface']['outputs']
    assert [len(t['basis']) for t in outputs] == [24, 6, 24]
    assert first['input_scale_bits'] == outputs[0]['scale_bits'] == outputs[2]['scale_bits'] == scale_bits(2.**40)
    assert second['input_scale_bits'] == outputs[1]['scale_bits'] == scale_bits(math.nextafter(2.**40, 0.))
    defs = m['regions']['definitions']
    assert len(defs) == len({d['definition_id'] for d in defs}) == 3
    assert len(a.module.body.operations) == 4
    with a.module.context, ir.Location.unknown():
        assert a.module.operation.attributes['hefra.region_binding'].value == digest(m['regions'])
        ids = [pt for i, d in enumerate(defs) for pt in _check_definition(a, i, d)]
        assert len(ids) == len(set(ids)) == 158
        assert Counter(ids) == Counter(p['pt_id'] for p in m['pt_blobs'] if len(p['port']['basis']) > 43)
        _check_chain(a, 3)
        main_count = sum(op.name == 'rns.key_switch_inner' for op in _ops(a))
    ks = m['keyswitch']
    assert main_count == 2*(102-38)
    assert len(m['evks']) == len(ks['sites']) == main_count+38
    assert ks['inner_sites'] == list(range(main_count+38))
    assert ks['sites'][main_count:] == [s for i in range(3) for s in _sites(a, i)]
    assert [s['requirement']['scope'] for s in ks['sites'][:main_count]] == [first['site_id']]*64+[second['site_id']]*64
    counts = Counter(s['requirement']['scope'] for s in ks['sites'][main_count:])
    instances = {(call['site_scope'], call['definition_id'], j) for plan in (first, second)
                 for call in plan['region_calls'] for j in range(counts[call['definition_id']])}
    assert len(instances) == 76
    # A single rotation shared by all three layers needs Q43 coverage even
    # on the Q42 and Q41 records. None of these are replicated per call.
    shared = [k for k in m['evks'] if k['galois_elt'] == pow(5, 8, 1024)]
    assert {len(k['basis']) for k in shared} >= {54, 53, 52}
    assert all(tuple(k['storage']['storage_Q']) == a.context.working_prime_universe for k in shared)


def test_twice_strategy_costs_dynamic_calls_not_static_definitions(tmp_path, monkeypatch):
    from hefra.stage1 import _native_keyswitch_strategy as strategy
    from hefra.stage1._native_mlir import unpack
    run = strategy._run
    problems = []

    def observe(text, problem):
        problems.append(unpack(problem['sites']))
        return run(text, problem)

    monkeypatch.setattr(strategy, '_run', observe)
    a = build_signed(tmp_path, twice=True)
    rows, = problems
    assert len(a.manifest['keyswitch']['sites']) == 128 + 38
    assert [r['site_id'] for r in rows] == list(range(128 + 76))
    main, private = rows[:128], rows[128:]
    # Each call has one shared baby decomposition and one per nonzero
    # giant bucket. Identical static rotations share only the key, not SSA.
    sources = Counter(r['source_value_id'] for r in private)
    assert sources.keys().isdisjoint(r['source_value_id'] for r in main)
    assert Counter(sources.values()) == {7: 6, 1: 34}
    for left, right in zip(private[::2], private[1::2], strict=True):
        assert left['source_value_id'] != right['source_value_id'] and left['key'] == right['key']
        assert left['options'] == right['options'] and len(left['options']) == 1


@pytest.mark.parametrize('layer', [1, 2])
def test_signed_giants_resealed(forged, layer):
    a = forged
    jump = (16, 8)[layer-1]
    keys = [s['requirement']['galois_elt'] for s in _sites(a, layer)]
    pos, neg = [keys.index(pow(5, step % 256, 1024)) for step in (2*jump, -2*jump)]
    _rebind_giants(a, layer, pos, neg)
    _reject(a, 'C2S Reference terms differ')


@pytest.mark.parametrize('layer', [1, 2])
def test_partial_bucket_invent_zero_baby(forged, layer):
    body = _segment(forged, layer)
    refs = [op for op in body if op.name == 'rns.pt_ref']
    assert len(refs) == 63
    unpack, = (u.owner for u in refs[32].result.uses)
    pair = [op for op in body if op.name == 'rns.poly_mul' and op.operands[1] == unpack.result]
    # Replace b=1 with b=0 in g=-4, including both components. There are
    # still 63 PTs, 126 products and all baby/giant switches are still live.
    zero = [op.result for op in body if op.name == 'rns.embed_p']
    for mul, component in zip(pair, zero, strict=True):
        assert mul.operands[0].owner.operation.name == 'rns.automorphism'
        mul.operands[0] = component
    assert len(pair) == 2 and sum(op.name == 'rns.poly_mul' for op in body) == 126
    _rebind_implementation(forged, layer)
    _reject(forged, 'C2S Reference terms differ')


@pytest.mark.parametrize('layer', [0, 1, 2])
def test_wrong_callee_signature(forged, layer):
    # Unlike a wrong region_calls binding below, retargeting the physical
    # call alone breaks the func ABI. Exercise load-time MLIR verification,
    # not the (unreachable) semantic gate, with a valid outer byte digest.
    from hefra.cache import canonical_json
    from hefra.mlir import ir
    from hefra.stage1 import Stage1Error, verify_rns_artifact
    a = forged
    calls = _calls(a)
    calls[3+layer].attributes['callee'] = calls[(layer+1) % 3].attributes['callee']
    with pytest.raises(ir.MLIRError, match='func.call'):
        a.module.operation.verify()
    program = a.root/'program.rns.mlirbc'
    with program.open('wb') as f:
        a.module.operation.write_bytecode(f)
    a.manifest['program_sha256'] = sha256(program.read_bytes()).hexdigest()
    (a.root/'manifest.json').write_bytes(canonical_json(a.manifest))
    with pytest.raises(Stage1Error, match='func.call'):
        verify_rns_artifact(a.root, allow_research=True)


@pytest.mark.parametrize('fault', ['cross_site', 'extra_call', 'missing_call', 'orphan', 'missing_definition',
                                   'duplicate_scope', 'swap_instances', 'missing_record', 'wrong_l0', 'wrong_l1',
                                   'wrong_l2', 'coverage', 'legacy_mix'])
def test_call_graph_and_inventory(forged, fault):
    from hefra.mlir import ir
    a, m = forged, forged.manifest
    first, second = m['bootstrap']['plans']
    defs = m['regions']['definitions']
    calls = _calls(a)
    if fault == 'cross_site':
        original = calls[3].operands[0]
        assert calls[0].operands[0] != original and calls[0].operands[0].type == original.type
        calls[3].operands[0] = calls[0].operands[0]
        # Preserve a local use of the genuine exit: an 'unused SSE exit'
        # check is not sufficient to establish the call's input provenance.
        with ir.InsertionPoint(calls[4]):
            ir.Operation.create('rns.ct_unpack', operands=[original], results=[v.type for v in original.owner.operands])
    elif fault == 'extra_call':
        # Duplicate a complete call and its valid paired rescale, not a
        # dangling call that would fail the C++ single-use test immediately.
        with ir.InsertionPoint(calls[0]):
            mapped = {}
            ops = _ops(a)
            start = ops.index(calls[0])
            for op in ops[start:start+9]:
                clone = ir.Operation.create(op.name, operands=[mapped.get(v, v) for v in op.operands],
                                            results=[v.type for v in op.results], attributes=dict(op.attributes.items()))
                mapped.update(zip(op.results, clone.results, strict=True))
    elif fault == 'missing_call':
        # A local pack has the required type but bypasses the whole layer.
        # Leave every remaining real call's uses and the schedule count intact.
        old = calls[4]
        with ir.InsertionPoint(old):
            fake = ir.Operation.create('rns.ct_pack', operands=list(old.operands[0].owner.operands),
                                       results=[old.result.type])
        old.result.replace_all_uses_with(fake.result)
        old.erase()
    elif fault == 'orphan':
        name = '__hefra_region_orphan'
        with ir.InsertionPoint(a.module.body):
            extra = a.module.body.operations[1].operation.clone()
            extra.attributes['sym_name'] = ir.StringAttr.get(name)
        defs.append(dict(defs[0], definition_id=name))
    elif fault == 'missing_definition':
        defs.pop()
    elif fault == 'duplicate_scope':
        second['region_calls'][1]['site_scope'] = first['site_id']
    elif fault == 'swap_instances':
        first['region_calls'], second['region_calls'] = second['region_calls'], first['region_calls']
    elif fault == 'missing_record':
        second['region_calls'].pop()
    elif fault.startswith('wrong_l'):
        # Wrong dynamic target, with the right site, legal static KS table
        # and MLIR-typed physical calls. A signature check alone cannot tell.
        i = int(fault[-1])
        second['region_calls'][i]['definition_id'] = defs[(i+1) % 3]['definition_id']
    elif fault == 'coverage':
        shared = [k for k in m['evks'] if k['galois_elt'] == pow(5, 8, 1024)]
        assert {len(k['basis']) for k in shared} >= {54, 53, 52}
        for key in shared:
            key['storage']['storage_Q'] = list(a.context.basis_at_level[38])
    else:
        assert fault == 'legacy_mix'
        first['region'] = dict(defs[0], scope=first['site_id']+'.c2s0')
    _reject(a, layout=fault == 'orphan')


@pytest.mark.parametrize('fault', ['unpack_l0', 'unpack_l1', 'result_l0', 'result_l1', 'no_unpack',
                                   'mixed_l2', 'drop_l2', 'l2_polarity'])
def test_external_rescale_and_consumers(forged, fault):
    from hefra.mlir import ir
    from hefra.stage1._native_contracts import _basis_attr
    a = forged
    ops, calls = _ops(a), _calls(a)
    layer = int(fault[-1]) if fault.startswith(('unpack_', 'result_')) else 2
    call = calls[layer+3]
    unpack, steps, pack = _tail(ops, call)
    if layer < 2:
        # Exercise exclusivity on both sides of each external rescale.
        part = unpack.results[0] if fault.startswith('unpack_') else pack.operands[0]
        with ir.InsertionPoint(calls[layer+4]):
            ir.Operation.create('rns.poly_neg', operands=[part], results=[part.type])
    elif fault == 'no_unpack':
        previous = call.operands[0].owner.operation
        assert previous.name == 'rns.ct_pack'
        for part, src in zip(unpack.results, previous.operands, strict=True):
            part.replace_all_uses_with(src)
        unpack.erase()
    elif fault == 'mixed_l2':
        first, _, _ = _tail(ops, calls[2])
        steps[3].operands[0] = first.results[1]  # earlier, same type, same caller, wrong site
    elif fault == 'drop_l2':
        for drop in (steps[1], steps[4]):
            assert drop.name == 'rns.rescale_basis'
            with ir.InsertionPoint(drop):
                fake = ir.Operation.create('rns.drop_limbs', operands=list(drop.operands), results=[drop.result.type],
                                           attributes={'target_basis': _basis_attr(a.context.basis_at_level[36])})
            drop.result.replace_all_uses_with(fake.result)
            drop.erase()
    else:
        assert fault == 'l2_polarity'
        pack.operands[0], pack.operands[1] = pack.operands[1], pack.operands[0]
    _reject(a, layout=True)


@pytest.mark.parametrize('fault', ['rescale_last', 'rescale_basis', 'nested_call', 'poly_arg', 'main_embed',
                                   'main_qp_pt', 'visibility', 'ref_before_unpack', 'evk_before_pt'])
def test_portable_layout_and_abi(forged, fault):
    from hefra.mlir import ir
    a = forged
    layer = 2 if fault == 'rescale_basis' else 0
    private = a.module.body.operations[1+layer]
    block = private.regions[0].blocks[0]
    body = _segment(a, layer)
    entry, pack = body[0], body[-1]
    call = _calls(a)[layer]
    if fault.startswith('rescale_'):
        _, steps, _ = _tail(_ops(a), call)
        drop = steps[1]
        inv = next(op for op in body if op.name == 'rns.intt')
        assert drop.name == 'rns.'+fault and inv.result.type == drop.operands[0].type
        with ir.InsertionPoint(pack):
            ir.Operation.create(drop.name, operands=[inv.result], results=[drop.result.type])
    elif fault == 'nested_call':
        with ir.InsertionPoint(pack):
            ir.Operation.create('func.call', operands=[entry.operands[0]], results=[pack.result.type],
                                attributes=dict(call.attributes.items()))
    elif fault == 'poly_arg':
        # Mutate the entire ABI coherently; use only caller-local arguments
        # at call sites and only the new block argument inside the definition.
        arg = block.add_argument(entry.results[0].type, ir.Location.unknown())
        private.attributes['function_type'] = ir.TypeAttr.get(ir.FunctionType.get(
            [v.type for v in block.arguments], [pack.result.type]))
        next(op for op in body if op.name == 'rns.embed_p').operands[0] = arg
        for old in _calls(a)[::3]:
            src = old.operands[0]
            with ir.InsertionPoint(old):
                new = ir.Operation.create('func.call', operands=[src, src.owner.operands[0]],
                                          results=[old.result.type], attributes=dict(old.attributes.items()))
            old.result.replace_all_uses_with(new.result)
            old.erase()
    elif fault == 'main_embed':
        example = next(op for op in body if op.name == 'rns.embed_p')
        src = call.operands[0].owner.operands[0]
        with ir.InsertionPoint(call):
            ir.Operation.create('rns.embed_p', operands=[src], results=[example.result.type])
    elif fault == 'main_qp_pt':
        with ir.InsertionPoint(call):
            body[1].clone()  # pt_ref has no operands
    elif fault == 'visibility':
        private.attributes['sym_visibility'] = ir.StringAttr.get('public')
    elif fault == 'ref_before_unpack':
        body[1].move_before(entry)
    else:
        assert fault == 'evk_before_pt'
        next(op for op in body if op.name == 'rns.evk_ref').move_before(body[1])
    _reject(a, layout=True)
