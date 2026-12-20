"""Checked C2S: real native planning, explicit private definitions and sealed Gate 1B handoffs."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import math
import os
import shutil
from uuid import uuid4

import pytest

from test_s2c_real import _ctx

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def _compile(root, *, small=True, candidates=None, **options):
    from benchmarks.ckks_bootstrap.c2s_layer0_double_region import DoubleHoist
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import compile_stage1
    ctx = replace(_ctx(), N=64, security_profile='test-only-ternary') if small else _ctx()

    @fhe_func(logN=6 if small else 16, input_bounds={'x': .5}, input_types={
        'x': '!fhe.ct<ctx=@ctx0, keyset=@ks0, level=3, ncomp=2, scale=1.099511627776e12:f64>'})
    def graph(x):
        y = fhe.bootstrap(x, real_projection=True, target_level=21)
        return fhe.rotate(y, -1)

    options.setdefault('allow_research', True)
    if candidates is None:
        candidates = [DoubleHoist()]
    return compile_stage1(graph, root, context=ctx, region_candidates=candidates or None, **options)


def build_signed(tmp_path, *, twice=False, layers=3):
    """A fresh, independently reopened SIGNED512 handoff for Gate 1B and Stage 2 tests."""
    from benchmarks.ckks_bootstrap.c2s_layer0_double_region import DoubleHoist, TripleDouble
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import NumericWarning, compile_stage1, verify_rns_artifact
    ctx = replace(_ctx(), N=512, security_profile='test-only-ternary')
    candidate = {1: DoubleHoist, 3: TripleDouble}[layers]()
    pt_scale = math.nextafter(ctx.divisor(21), 0.)

    @fhe_func(logN=9, input_bounds={'x': 1.}, input_types={
        'x': '!fhe.ct<ctx=@ctx0, keyset=@ks0, level=3, ncomp=2, scale=1.099511627776e12:f64>'})
    def graph(x):
        if not twice:
            return fhe.bootstrap(x, real_projection=True, target_level=21)
        # q43_twice: the second input drifts through a real product and rescale.
        y = fhe.bootstrap(x, real_projection=True)
        z = fhe.rescale_next(fhe.mul_plain(y, fhe.encode(.5, scale=pt_scale)))
        z = fhe.mod_drop(z, target_level=3)
        return y, z, fhe.bootstrap(z, target_level=21, real_projection=True)

    with pytest.warns(NumericWarning, match='Unknown'):
        a = compile_stage1(graph, tmp_path/f'signed512-{uuid4().hex}', context=ctx, allow_research=True,
                           region_candidates=[candidate])
    b = verify_rns_artifact(a.root, allow_research=True)
    assert b.root_digest == a.root_digest and b.module.operation.verify()
    return b


def _ops(a, index=0):
    return [v.operation for v in a.module.body.operations[index].regions[0].blocks[0].operations]


def _segment(a, layer=0):
    # The function (not an inferred interval in the caller) is the boundary.
    *body, ret = _ops(a, 1+layer)
    assert ret.name == 'func.return' and ret.operands[0] == body[-1].result
    return body


def _calls(a):
    return [op for op in _ops(a) if op.name == 'func.call']


def _sites(a, layer=0):
    scope = a.manifest['regions']['definitions'][layer]['definition_id']
    return [s for s in a.manifest['keyswitch']['sites'] if s['requirement']['scope'] == scope]


@pytest.fixture(scope='module')
def small(tmp_path_factory):
    from hefra.stage1 import NumericWarning
    with pytest.warns(NumericWarning, match='Unknown'):
        return _compile(tmp_path_factory.mktemp('region')/'small')


def _check(a):
    from hefra.stage1 import verify_rns_artifact, Stage1Error
    from hefra.stage1._native_mlir import info
    with pytest.raises(Stage1Error, match='research'):
        verify_rns_artifact(a.root)
    b = verify_rns_artifact(a.root, allow_research=True)
    assert b.root_digest == a.root_digest
    assert b.module.operation.verify()
    m = b.manifest
    assert m['numerical_status'] == m['conditional_status'] == 'Unknown'
    plan, = m['bootstrap']['plans']
    sites = m['keyswitch']['sites']
    assert 'region' not in plan and m['regions']['version'] == 1 and m['keyswitch']['version'] == 2
    definition, = m['regions']['definitions']
    symbol = definition['definition_id']
    assert symbol.startswith('__hefra_region_') and definition['region_id'] == 'c2s.l0'
    assert plan['region_calls'] == [dict(site_scope=plan['site_id'], region_id='c2s.l0', definition_id=symbol)]
    rs = _sites(b)
    assert [p['requirement']['source_value_id'] for p in rs] == [0]*7+[1, 2, 3]
    assert sites[-10:] == rs
    assert sites[-11]['requirement']['scope'] is None and sites[-11]['requirement']['kind'] == 'rot'
    assert sum(p['requirement']['kind'] == 'cross' for p in sites) == 2
    assert m['keyswitch']['inner_sites'] == list(range(len(sites)))
    stride = b.context.N//64
    expected = [pow(5, i*stride, 2*b.context.N) for i in (*range(1, 8), 8, 16, 24)]
    assert [p['requirement']['galois_elt'] for p in rs] == expected
    with b.module.context:
        from hefra.stage1.nonlinear import digest
        assert b.module.operation.attributes['hefra.region_binding'].value == digest(m['regions'])
        _, private = b.module.body.operations
        assert private.attributes['sym_name'].value == symbol and private.attributes['sym_visibility'].value == 'private'
        assert private.attributes['hefra.region_id'].value == definition['region_id']
        assert private.attributes['hefra.region_policy'].value == definition['policy']
        block, = private.regions[0].blocks
        arg, = block.arguments
        body = _segment(b)
        assert body[0].name == 'rns.ct_unpack' and body[0].operands[0] == arg and body[-1].name == 'rns.ct_pack'
        assert [op.name for op in body[1:43]] == ['rns.pt_ref']*32 + ['rns.evk_ref']*10
        counts = Counter(op.name for op in body)
        assert counts['rns.mod_up'] == 16 and counts['rns.mod_down'] == 5
        assert counts['rns.embed_p'] == counts['rns.ct_pack']+counts['rns.ct_unpack'] == 2
        assert counts['rns.key_switch_inner'] == counts['rns.evk_ref'] == 10
        assert counts['rns.pt_ref'] == counts['rns.pt_unpack'] == 32
        assert counts['rns.poly_mul'] == 64 and counts['rns.automorphism'] == 20
        keys = [info(op.result.type)['galois_elt'] for op in body if op.name == 'rns.evk_ref']
        assert keys == expected and len(set(keys)) == 10
        assert all(tuple(info(op.result.type)['basis']) == b.context.working_prime_universe+b.context.ordered_P
                   for op in body if op.name == 'rns.pt_ref')
        call, = _calls(b)
        assert call.attributes['callee'].value == symbol
        assert call.operands[0].type == arg.type and call.result.type == body[-1].result.type
        ops = _ops(b)
        assert all(op.name != 'rns.embed_p' for op in ops)
        tail = ops[ops.index(call)+1]
        assert tail.name == 'rns.ct_unpack' and tail.operands[0] == call.result


def test_small(small, monkeypatch):
    from benchmarks.ckks_bootstrap.c2s_layer0_double_region import DoubleHoist
    from hefra.stage1._native_bootstrap_strategy import BootstrapContract
    def forbidden(*args):
        pytest.fail('Gate 1B must not run a proposal, template, encoder or KS pass')
    for name in ('match', 'witness', 'implement'):
        monkeypatch.setattr(DoubleHoist, name, forbidden)
    monkeypatch.setattr(BootstrapContract, 'rewrite', forbidden)
    monkeypatch.setattr('hefra.stage1._native_keyswitch_strategy._run', forbidden)
    monkeypatch.setattr('hefra.stage1._native_wide_encoding.WideEncoder._encode_qp', forbidden)
    _check(small)


@pytest.mark.skipif(os.environ.get('HEFRA_TEST_Q43') != '1', reason='remote-only N=65536')
def test_q43_full_diagonals_real_qp(tmp_path, monkeypatch):
    # Only unrelated STANDARD assets get stat-only sparse stand-ins. Real
    # C2S0 vectors, all 32 QP encodings and their independent replay run.
    from test_s2c_structure import _bind_test_refs
    from hefra.stage1 import NumericWarning, consume_qp_plaintexts
    from hefra.stage1 import _native_s2c_first as s2c
    def bind(args, literals, ctx, staged):
        from hefra.mlir import ir
        staged.directory.mkdir(exist_ok=True)
        _bind_test_refs(args, literals, ctx, staged)
        for arg in args:
            assert not list(arg.uses)
        for op in ir.InsertionPoint.current.block.operations:
            if op.operation.name == 'rns.pt_ref':
                path = staged.path(op.attributes['sha256'].value)
                with path.open('wb') as f:
                    f.truncate(int(op.attributes['byte_len']))
    monkeypatch.setattr(s2c, 'bind_constants', bind)
    with pytest.warns(NumericWarning, match='Unknown'):
        a = _compile(tmp_path/'q43', small=False)
    _check(a)
    assert sum(len(data) for _, data in consume_qp_plaintexts(a)) == 32*54*65536*8
    shutil.rmtree(a.root)  # don't retain 864 MiB per pytest session


def test_limb_oracle_qp_plaintexts(small):
    import numpy as np
    from oracle.ckks import encode_pt
    from hefra.stage1 import consume_qp_plaintexts, scale_from_bits
    from hefra.stage1._native_s2c_first import _diagonals
    ctx = small.context
    record = small.manifest['regions']['definitions'][0]['plaintexts']
    scale = scale_from_bits(record['scale_bits'])
    rows = _diagonals(1, True, 32)
    for i, (name, data) in enumerate(consume_qp_plaintexts(small)):
        assert name.startswith(f'c2s0_{i:02d}_')
        expected = encode_pt(np.roll(rows[i], i//8*8), ctx.working_prime_universe+ctx.ordered_P, scale)
        assert data == np.array(expected.limbs, dtype='<u8').tobytes()


def test_gate_1a_replays_witness_sources(tmp_path, monkeypatch):
    from hefra.stage1 import Stage1Error, native
    verify = native.verify_fhe_crypto_contract
    def corrupt(*args, **kwargs):
        ks = kwargs['keyswitches']
        sites = list(ks.sites)
        site = next(s for s in sites if (s.requirement.scope or '').startswith('__hefra_region_'))
        sites[site.requirement.site_id] = replace(site, requirement=replace(site.requirement, source_value_id=1))
        kwargs['keyswitches'] = replace(ks, sites=tuple(sites))
        return verify(*args, **kwargs)
    monkeypatch.setattr(native, 'verify_fhe_crypto_contract', corrupt)
    with pytest.raises(Stage1Error, match='Gate 1A: KeySwitch'):
        _compile(tmp_path/'bad')
    assert not (tmp_path/'bad').exists()


def _copy(a, root, *, share_blobs=False):
    from hefra.stage1 import verify_rns_artifact
    def copy(src, dst):
        if share_blobs and src.endswith('.bin'):
            return os.link(src, dst)
        return shutil.copyfile(src, dst)
    shutil.copytree(a.root, root, copy_function=copy)
    return verify_rns_artifact(root, allow_research=True)


def _seal(a):
    # Rebind the program, function, plan, KS and handoff after editing the
    # actual SSA. A failure at a stale digest would not test translation.
    from test_keyswitch_plan import _rebind
    from hefra.mlir import ir
    from hefra.stage1._native_artifact import _bootstrap_record
    from hefra.stage1._native_bootstrap_plan import PLAN_BINDING
    from hefra.stage1.nonlinear import digest
    m = a.manifest
    plans = m['bootstrap']['plans']
    m['bootstrap'] = _bootstrap_record(a.module.body.operations[0].operation, plans)
    a.module.operation.attributes[PLAN_BINDING] = ir.StringAttr.get(digest(plans))
    if 'regions' in m:
        a.module.operation.attributes['hefra.region_binding'] = ir.StringAttr.get(digest(m['regions']))
    assert a.module.operation.verify()
    _rebind(a, m)


def _swap_steps(ops, first, second):
    from hefra.stage1._native_mlir import info
    switches = [op for op in ops if op.name == 'rns.key_switch_inner']
    x, y = switches[first], switches[second]
    a, b = x.operands[-1], y.operands[-1]
    g, h = [info(v.type)['galois_elt'] for v in (a, b)]
    x.operands[len(x.operands)-1], y.operands[len(y.operands)-1] = b, a
    changes = Counter()
    for op in ops:
        if op.name == 'rns.automorphism':
            old = op.attributes['galois_elt']
            if int(old) in (g, h):
                from hefra.mlir import ir
                changes[int(old)] += 1
                op.attributes['galois_elt'] = ir.IntegerAttr.get(old.type, g if int(old) == h else h)
    assert changes == {g: 2, h: 2}


def _rebind_implementation(a, layer):
    """Even with a fresh implementation identity, the approved terms are immutable."""
    from hefra.mlir import ir
    from hefra.stage1._native_artifact import _bootstrap_record
    from hefra.stage1._native_c2s import layers
    from hefra.stage1._native_c2s_verify import implementation_digest
    m = a.manifest
    plans = m['bootstrap']['plans']
    # At this point only a *private* body has changed, not a caller or a plan.
    assert _bootstrap_record(a.module.body.operations[0].operation, plans) != m['bootstrap']
    defs = m['regions']['definitions']
    record = defs[layer]
    old = record['definition_id']
    first, *rest = _segment(a, layer)
    params = [first.operands[0], *(op.result for op in rest if op.name in ('rns.pt_ref', 'rns.evk_ref'))]
    body = [first, *(op for op in rest if op.name not in ('rns.pt_ref', 'rns.evk_ref'))]
    impl = implementation_digest(body, params)
    assert impl != record['implementation_sha256']
    sites = _sites(a, layer)
    defs[layer] = layers(a.context, len(defs))[layer].control(a.context, impl, record['witness_sha256'])
    new = defs[layer]['definition_id']
    assert new != old
    a.module.body.operations[layer+1].attributes['sym_name'] = ir.StringAttr.get(new)
    for call in _calls(a):
        if call.attributes['callee'].value == old:
            call.attributes['callee'] = ir.FlatSymbolRefAttr.get(new)
    for plan in plans:
        assert plan['region_calls'][layer]['definition_id'] == old
        plan['region_calls'][layer]['definition_id'] = new
    for site in sites:
        site['requirement']['scope'] = new


def _rebind_giants(a, layer, first, second):
    body = _segment(a, layer)
    counts = Counter(op.name for op in body)
    _swap_steps(body, first, second)
    region = _sites(a, layer)
    x, y = region[first], region[second]
    x['evk_id'], y['evk_id'] = y['evk_id'], x['evk_id']
    p, q = x['requirement'], y['requirement']
    p['galois_elt'], q['galois_elt'] = q['galois_elt'], p['galois_elt']
    assert Counter(op.name for op in _segment(a, layer)) == counts
    _rebind_implementation(a, layer)


def test_giant_rebinding_resealed(small, tmp_path):
    from hefra.mlir import ir
    from hefra.stage1 import Stage1Error, verify_rns_artifact
    a = _copy(small, tmp_path/'giants')
    with a.module.context, ir.Location.unknown():
        _rebind_giants(a, 0, 7, 8)
        _seal(a)
    with pytest.raises(Stage1Error, match='C2S Reference terms differ'):
        verify_rns_artifact(a.root, allow_research=True)


@pytest.mark.parametrize('fault', [
    'source', 'foreign', 'bucket_c0', 'pt_shift', 'pt_component', 'duplicate', 'zero_c0', 'zero_c1',
    'missing_residual', 'extra_P', 'giant_project_c0', 'project_both', 'missing_final', 'mixed_digit',
    'digit_order', 'polarity', 'dead', 'escape', 'bare_out', 'no_reunpack', 'ambiguous_entry', 'unowned_up',
    'unowned_down', 'logical_source', 'wrong_scope', 'standard_source', 'wrong_gadget', 'p_order', 'no_record',
    'no_derivation', 'scale', 'resealed_offset', 'unauthorized_policy', 'pt_scale', 'physical_scale', 'tail_order',
    'drop_residual', 'wrong_sign', 'extra_embed',
])
def test_resealed_rejections(small, tmp_path, fault):
    from hefra.mlir import ir
    from hefra.stage1 import Stage1Error, verify_rns_artifact
    a = _copy(small, tmp_path/fault)
    with a.module.context, ir.Location.unknown():
        body = _segment(a)
        ops = _ops(a)
        entry, pack = body[0], body[-1]
        arg = entry.operands[0]
        call, = _calls(a)
        exit_pack = call.operands[0].owner.operation
        tail = ops[ops.index(call)+1]
        assert exit_pack.name == 'rns.ct_pack' and tail.name == 'rns.ct_unpack'
        keys = a.manifest['keyswitch']
        region, = a.manifest['regions']['definitions']
        sites = _sites(a)

        def select(name):
            return [op for op in body if op.name == 'rns.'+name]

        def put(before, name, vs, ty, **fields):
            with ir.InsertionPoint(before):
                return ir.Operation.create('rns.'+name, operands=vs, results=[ty], attributes=fields).result

        inv = select('intt')[0]
        adds, pts, ups, downs = map(select, ('poly_add', 'pt_unpack', 'mod_up', 'mod_down'))
        first, second = select('embed_p')
        if fault == 'source':
            inv.operands[0] = entry.results[0]
        elif fault == 'foreign':
            first.operands[0] = entry.results[1]  # shape-correct but not c0
        elif fault == 'bucket_c0':
            pivot = select('key_switch_inner')[8]
            add, = (u.owner for u in pivot.results[0].uses)
            add.operands[0] = next(iter(select('key_switch_inner')[7].results[0].uses)).owner.operands[0]
        elif fault == 'pt_shift':
            pts[0].operands[0], pts[8].operands[0] = pts[8].operands[0], pts[0].operands[0]
        elif fault == 'pt_component':
            select('poly_mul')[3].operands[1] = pts[0].result
        elif fault == 'duplicate':
            for mul in select('poly_mul')[2:4]:
                mul.operands[1] = pts[0].result
        elif fault in ('zero_c0', 'zero_c1'):
            embed = first if fault == 'zero_c0' else second
            # A real ModUp is shape-correct but cannot replace EmbedP.
            c = put(embed, 'intt', [embed.operands[0]], inv.result.type)
            up = put(embed, 'mod_up', [c], ups[0].result.type, digit_idx=ups[0].attributes['digit_idx'])
            embed.result.replace_all_uses_with(put(embed, 'ntt', [up], embed.result.type))
            embed.erase()
        elif fault == 'missing_residual':
            adds[0].operands[0] = second.result
        elif fault == 'extra_P':
            adds[0].operands[0] = put(adds[0], 'poly_add', [first.result, first.result], first.result.type)
        elif fault == 'drop_residual':
            adds[0].result.replace_all_uses_with(adds[0].operands[1])
            adds[0].erase()
        elif fault == 'wrong_sign':
            sub = put(adds[0], 'poly_sub', list(adds[0].operands), first.result.type)
            adds[0].result.replace_all_uses_with(sub)
            adds[0].erase()
        elif fault == 'extra_embed':
            put(pack, 'embed_p', [pack.operands[0]], first.result.type)
        elif fault in ('giant_project_c0', 'project_both'):
            pivot = select('key_switch_inner')[7]
            add, = (u.owner for u in pivot.results[0].uses)
            residual = add.operands[0]
            if fault == 'giant_project_c0':
                downs[0].operands[0].owner.operands[0] = residual
            else:
                x = put(add, 'intt', [residual], downs[0].operands[0].type)
                x = put(add, 'mod_down', [x], downs[0].result.type)
                x = put(add, 'ntt', [x], entry.results[0].type)
                add.operands[0] = put(add, 'embed_p', [x], residual.type)
        elif fault == 'missing_final':
            last = downs[-1]
            last.result.replace_all_uses_with(downs[-2].result)
            last.erase()
        elif fault == 'mixed_digit':
            ups[-1].operands[0] = ups[0].operands[0]
        elif fault == 'digit_order':
            inner = select('key_switch_inner')[0]
            inner.operands[0], inner.operands[1] = inner.operands[1], inner.operands[0]
        elif fault == 'polarity':
            pack.operands[0], pack.operands[1] = pack.operands[1], pack.operands[0]
        elif fault == 'dead':
            put(pack, 'poly_neg', [first.result], first.result.type)
        elif fault == 'escape':
            # Keep the QP consumer in its defining function, but after the required final pack.
            put(_ops(a, 1)[-1], 'poly_neg', [first.result], first.result.type)
        elif fault in ('bare_out', 'no_reunpack'):
            # A same-basis pair available in the caller, never a private SSA value.
            tail.results[0].replace_all_uses_with(exit_pack.operands[0])
            if fault == 'no_reunpack':
                tail.results[1].replace_all_uses_with(exit_pack.operands[1])
                tail.erase()
        elif fault == 'ambiguous_entry':
            with ir.InsertionPoint(entry):
                ir.Operation.create('rns.ct_unpack', operands=[arg], results=[v.type for v in entry.results])
        elif fault in ('unowned_up', 'unowned_down'):
            example = next(op for op in ops if op.name == ('rns.mod_up' if fault == 'unowned_up' else 'rns.mod_down'))
            # Outside the checked interval. Its old primitive must still be verified.
            put(example, example.name[4:], list(example.operands), example.result.type, **dict(example.attributes.items()))
        elif fault == 'logical_source':
            sites[-1]['requirement']['source_value_id'] = 2
        elif fault == 'wrong_scope':
            sites[0]['requirement']['scope'] = None
        elif fault == 'standard_source':
            outer = next(s for s in keys['sites'] if s['requirement']['scope'] is None)
            outer['requirement']['source_value_id'] = 0
        elif fault == 'wrong_gadget':
            a.manifest['crypto_context']['ks_gadget'] = 'power-of-two'
        elif fault == 'p_order':
            a.manifest['evks'][0]['storage']['ordered_P'].reverse()
        elif fault == 'no_record':
            del a.manifest['bootstrap']['plans'][0]['region_calls']
        elif fault == 'no_derivation':
            del region['plaintexts']
        elif fault == 'scale':
            region['output_scale_bits'] = region['input_scale_bits']
        elif fault == 'physical_scale':
            pack.result.set_type(arg.type)
            call.result.set_type(arg.type)
            fn = a.module.body.operations[1]
            fn.attributes['function_type'] = ir.TypeAttr.get(ir.FunctionType.get([arg.type], [arg.type]))
        elif fault == 'pt_scale':
            from hefra.stage1._native_contracts import _basis_attr
            basis = _basis_attr(a.context.working_prime_universe+a.context.ordered_P)
            select('pt_ref')[0].result.set_type(ir.Type.parse(
                f'!rns.pt<ctx=@ctx0, basis={basis}, domain=ntt, scale=1.0:f64>'))
        elif fault == 'tail_order':
            left, right = [op for op in ops[ops.index(tail):] if op.name == 'rns.intt'][:2]
            left.operands[0], right.operands[0] = right.operands[0], left.operands[0]
        elif fault == 'resealed_offset':
            region['skip'] = [0, len(body)-1]
        elif fault == 'unauthorized_policy':
            region['policy'] = 'defer-all-projections'
        else:
            pytest.fail(fault)
        _seal(a)
    with pytest.raises(Stage1Error, match='Gate 1B'):
        verify_rns_artifact(a.root, allow_research=True)


@pytest.mark.parametrize('fault', ['times_P', 'bad_Q', 'bad_P', 'noncanonical'])
def test_qp_bytes_and_resealed_handles(small, tmp_path, fault):
    import numpy as np
    from hefra.mlir import ir
    from hefra.stage1 import Stage1Error, consume_qp_plaintexts, verify_rns_artifact
    a = _copy(small, tmp_path/'pt')
    ctx = a.context
    ref = next(r for r in a.manifest['pt_blobs'] if r['pt_id'].startswith('c2s0_00_'))
    old = ref['sha256']
    path = a.root/'pt'/(old+'.bin')
    data = np.fromfile(path, dtype='<u8').reshape(-1, ctx.N)
    if fault == 'times_P':
        for row, q in zip(data, ctx.working_prime_universe+ctx.ordered_P, strict=True):
            row[:] = (row * (math.prod(ctx.ordered_P) % q)) % q
    elif fault == 'noncanonical':
        data[0, 0] = ctx.working_prime_universe[0]
    else:
        data[0 if fault == 'bad_Q' else -1, 0] ^= 1
    path.chmod(0o600)
    data.tofile(path)
    # Stat-only reopening deliberately makes no assertion about these bytes.
    light = verify_rns_artifact(a.root, allow_research=True)
    with pytest.raises(Stage1Error, match='QP PT payload'):
        next(consume_qp_plaintexts(light))
    new = sha256(data.tobytes()).hexdigest()
    assert new != old
    path.rename(path.with_name(new+'.bin'))
    with a.module.context, ir.Location.unknown():
        op = next(op for op in _segment(a) if op.name == 'rns.pt_ref' and op.attributes['sha256'].value == old)
        ref['pt_id'] = ref['pt_id'].replace(old, new)
        ref['sha256'] = new
        for k in ('sha256', 'pt_id'):
            op.attributes[k] = ir.StringAttr.get(ref[k])
        _seal(a)
    with pytest.raises(Stage1Error, match='QP PT binding'):
        verify_rns_artifact(a.root, allow_research=True)


def test_poisoned_producer_not_published(tmp_path, monkeypatch):
    from hefra.stage1 import NumericWarning, Stage1Error
    from hefra.stage1._native_wide_encoding import WideEncoder
    encode = WideEncoder._encode_qp
    def corrupted(*args, **kwargs):
        data = encode(*args, **kwargs)
        return data[:-1]+bytes([data[-1] ^ 1])
    # This fault is injected into the Python oracle, not the native batch.
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'python')
    monkeypatch.setattr(WideEncoder, '_encode_qp', corrupted)
    with pytest.warns(NumericWarning), pytest.raises(Stage1Error, match='QP PT derivation'):
        _compile(tmp_path/'bad')
    assert not (tmp_path/'bad').exists()


@pytest.mark.parametrize('fault', ['main', 'template', 'boundary', 'reference', 'witness', 'signature', 'outside',
                                   'evk_ref', 'implementation', 'giants', 'self_certify', 'fake_unsat', 'extra',
                                   'research', 'preserve_fhe', 'neg_island'])
def test_invalid_proposal_never_falls_back(tmp_path, fault):
    from benchmarks.ckks_bootstrap.c2s_layer0_double_region import DoubleHoist, _block
    from hefra.mlir import ir
    from hefra.stage1 import PlanningUnsat, Stage1Error
    forged = []
    class Invalid(DoubleHoist):
        def match(self, main, template):
            start, out = super().match(main, template)
            if fault in ('main', 'template'):
                (main if fault == 'main' else template).operation.attributes['hefra.forged'] = ir.BoolAttr.get(True)
                return None
            if fault == 'fake_unsat':
                raise PlanningUnsat('do not fall back')
            return start, next(iter(out.uses)).owner.result if fault == 'boundary' else out

        def witness(self, ref, stride, module):
            super().witness(ref, stride, module)
            if fault == 'reference':
                ref.operation.attributes['hefra.forged'] = ir.BoolAttr.get(True)
            if fault == 'witness':
                products = [v.operation for v in _block(module).operations if v.operation.name == 'fhe.mul_plain']
                a, b = products[:2]
                a.operands[1], b.operands[1] = b.operands[1], a.operands[1]
            if fault == 'signature':
                module.body.operations[0].attributes['sym_visibility'] = ir.StringAttr.get('public')

        def implement(self, module):
            super().implement(module)
            body = [v.operation for v in _block(module).operations]
            if fault == 'outside':
                # An implementation cannot introduce arbitrary parameter refs,
                # even with the exact required type and plausible byte length.
                pt = next(op for op in body if op.name == 'rns.pt_unpack')
                with ir.InsertionPoint(pt):
                    pt.operands[0] = ir.Operation.create('rns.pt_ref', results=[pt.operands[0].type], attributes={
                        'pt_id': ir.StringAttr.get('forged'), 'sha256': ir.StringAttr.get('f'*64),
                        'byte_len': ir.IntegerAttr.get(ir.IntegerType.get_signless(64), 27648)}).result
            if fault == 'evk_ref':
                from hefra.stage1._native_contracts import _basis_attr
                from hefra.stage1._native_mlir import attr, info
                inner = next(op for op in body if op.name == 'rns.key_switch_inner')
                ty = inner.operands[-1].type
                t = info(ty)
                attrs = dict(key_name=attr(f"ks0.rot.{t['galois_elt']}"), kind=attr('rot'), dir=attr('s->inv_sigma_s'),
                             galois_elt=attr(t['galois_elt']), basis=_basis_attr(t['basis']),
                             active_digits=ir.DenseI32ArrayAttr.get(t['active_digits']))
                with ir.InsertionPoint(inner):
                    inner.operands[len(inner.operands)-1] = ir.Operation.create(
                        'rns.evk_ref', results=[ty], attributes=attrs).result
            if fault in ('outside', 'evk_ref'):
                # An ill-typed fake would only exercise ODS, not the L0 ownership check.
                forged.append(module.operation.verify())
            if fault == 'implementation':
                body[1].operands[0] = body[0].results[1]
            if fault == 'giants':
                _swap_steps(body, 7, 8)
            if fault == 'self_certify':
                body[0].attributes['hefra.verified'] = ir.BoolAttr.get(True)

    options = {'extra': dict(extra_passes=['canonicalize']), 'research': dict(allow_research=False),
               'preserve_fhe': dict(preserve_fhe=True), 'neg_island': dict(preserve_fhe=True, prelower_neg=True)}
    with pytest.raises(Stage1Error, match='C2S') as exc:
        _compile(tmp_path/'invalid', candidates=[Invalid(), DoubleHoist()], **options.get(fault, {}))
    assert not isinstance(exc.value, PlanningUnsat) and not (tmp_path/'invalid').exists()
    if fault in ('outside', 'evk_ref'):
        assert forged == [True]


def test_candidate_decline_signed_shifts_and_cache(tmp_path):
    from benchmarks.ckks_bootstrap.c2s_layer0_double_region import DoubleHoist, _block
    from hefra.mlir import ir
    from hefra.stage1 import NumericWarning, Stage1Error
    events = []
    class Decline(DoubleHoist):
        def match(self, main, template):
            events.append('declined')
            return None
    class Signed(DoubleHoist):
        def witness(self, ref, stride, module):
            events.append('witness')
            super().witness(ref, stride, module)
            for op in _block(module).operations:
                if op.operation.name == 'fhe.rotate':
                    step = op.attributes['step']
                    op.attributes['step'] = ir.IntegerAttr.get(step.type, int(step)-32)
        def implement(self, module):
            events.append('implementation')
            super().implement(module)
    options = dict(candidates=[Decline(), Signed()], cache_dir=tmp_path/'cache')
    with pytest.warns(NumericWarning):
        first = _compile(tmp_path/'first', **options)
    hit = _compile(tmp_path/'hit', **options)
    assert hit.cache_hit and first.root_digest == hit.root_digest
    assert events == ['declined', 'witness', 'implementation']*2
    with pytest.warns(NumericWarning):
        ordinary = _compile(tmp_path/'ordinary', cache_dir=tmp_path/'cache')
    assert not ordinary.cache_hit and ordinary.manifest['cache_key'] != first.manifest['cache_key']
    # A policy name or an old valid cache object must not endorse new IR.
    class Bad(Signed):
        def implement(self, module):
            super().implement(module)
            _swap_steps([v.operation for v in _block(module).operations], 7, 8)
    with pytest.raises(Stage1Error, match='Reference terms'):
        _compile(tmp_path/'bad-hit', candidates=[Bad()], cache_dir=tmp_path/'cache')


@pytest.mark.parametrize('fault', ['witness', 'truncated'])
def test_corrupt_cache_not_republished(tmp_path, fault):
    from hefra.mlir import ir
    from hefra.stage1 import NumericWarning, Stage1Error, verify_rns_artifact
    cache = tmp_path/'cache'
    with pytest.warns(NumericWarning):
        a = _compile(tmp_path/'published', cache_dir=cache)
    root = cache/'stage1'/a.manifest['cache_key']
    if fault == 'witness':
        # Witness bytecode identity is cache evidence, not the logical anchor
        # table. Keep the artifact otherwise valid in isolation (even its key,
        # plan and KS bindings); the compiler must compare *all* definitions.
        cached = verify_rns_artifact(root, allow_research=True)
        with cached.module.context, ir.Location.unknown():
            cached.manifest['regions']['definitions'][0]['witness_sha256'] = '0'*64
            _seal(cached)
        assert verify_rns_artifact(root, allow_research=True).root_digest != a.root_digest
        error = 'cached artifact key mismatch'
    else:
        program = root/'program.rns.mlirbc'
        program.write_bytes(program.read_bytes()[:-1])
        error = 'bytecode digest mismatch'
    with pytest.raises(Stage1Error, match=error):
        _compile(tmp_path/'poisoned', cache_dir=cache)
    assert not (tmp_path/'poisoned').exists()


@pytest.mark.parametrize('fault', ['projection', 'second_function', 'call'])
def test_standard_keeps_fixed_topology(tmp_path, fault):
    from test_keyswitch_plan import _model, _catalog, _rebind
    from hefra.mlir import ir
    from hefra.stage1 import Stage1Error, compile_stage1, verify_rns_artifact
    a = compile_stage1(_model(), tmp_path/'standard', context=_catalog()[0])
    assert a.manifest['version'] == a.manifest['keyswitch']['version'] == 1
    assert 'regions' not in a.manifest and 'hefra.region_binding' not in a.module.operation.attributes
    assert len(a.module.body.operations) == 1 and not _calls(a)
    assert verify_rns_artifact(a.root).root_digest == a.root_digest
    with a.module.context, ir.Location.unknown():
        main = a.module.body.operations[0].operation
        if fault == 'projection':
            first, second = [op for op in _ops(a) if op.name == 'rns.mod_down'][:2]
            second.operands[0] = first.operands[0]
        elif fault == 'second_function':
            with ir.InsertionPoint(a.module.body):
                extra = main.clone()
                extra.attributes['sym_name'] = ir.StringAttr.get('__hefra_region_rogue')
                extra.attributes['sym_visibility'] = ir.StringAttr.get('private')
        else:
            # A recursive, correctly typed call needs no second symbol.
            ret = _ops(a)[-1]
            with ir.InsertionPoint(ret):
                ir.Operation.create('func.call', operands=list(main.regions[0].blocks[0].arguments),
                                    results=[v.type for v in ret.operands],
                                    attributes={'callee': ir.FlatSymbolRefAttr.get(main.attributes['sym_name'].value)})
        _rebind(a, a.manifest)
        if fault != 'projection':
            from hefra.mlir import passmanager
            gate = passmanager.PassManager.parse('builtin.module(hefra-verify-rns-artifact)')
            with pytest.raises(ir.MLIRError):
                gate.run(a.module.operation)
    with pytest.raises(Stage1Error, match='KeySwitch projection' if fault == 'projection' else 'Gate 1B'):
        verify_rns_artifact(a.root)


@pytest.mark.parametrize('fault', ['missing', 'uppercase', 'short', 'stale'])
def test_region_binding_required_in_both_directions(small, tmp_path, fault):
    from test_keyswitch_plan import _rebind
    from hefra.mlir import ir, passmanager
    from hefra.stage1 import Stage1Error, verify_rns_artifact
    a = _copy(small, tmp_path/fault)
    with a.module.context, ir.Location.unknown():
        attrs = a.module.operation.attributes
        if fault == 'missing':
            del attrs['hefra.region_binding']
        else:
            value = {'uppercase': 'A'*64, 'short': 'a'*63, 'stale': '0'*64}[fault]
            attrs['hefra.region_binding'] = ir.StringAttr.get(value)
        _rebind(a, a.manifest)  # intentionally leave *only* the region binding incorrect
        gate = passmanager.PassManager.parse('builtin.module(hefra-verify-rns-artifact)')
        if fault == 'stale':
            gate.run(a.module.operation)  # C++ sees the syntax, not the manifest.
        else:
            with pytest.raises(ir.MLIRError):
                gate.run(a.module.operation)
    with pytest.raises(Stage1Error, match='Gate 1B'):
        verify_rns_artifact(a.root, allow_research=True)


def test_retired_flat_plan_requires_recompile(small, tmp_path):
    from hefra.mlir import ir
    from hefra.stage1 import Stage1Error, verify_rns_artifact
    a = _copy(small, tmp_path/'retired')
    m = a.manifest
    with a.module.context, ir.Location.unknown():
        # Construct the retired layout only as a rejection fixture. Rebuild
        # each operation with caller-local operands; never move a foreign SSA.
        body = _segment(a)
        call, = _calls(a)
        values = {body[0].operands[0]: call.operands[0]}
        with ir.InsertionPoint(call):
            for op in body:
                clone = ir.Operation.create(op.name, operands=[values[v] for v in op.operands],
                                            results=[v.type for v in op.results], attributes=dict(op.attributes.items()))
                values.update(zip(op.results, clone.results, strict=True))
        call.result.replace_all_uses_with(values[body[-1].result])
        call.erase()
        a.module.body.operations[1].operation.erase()
        del a.module.operation.attributes['hefra.region_binding']
        plan, = m['bootstrap']['plans']
        del plan['region_calls']
        definition, = m.pop('regions')['definitions']
        plan['region'] = {k: definition[k] for k in ('input_scale_bits', 'output_scale_bits', 'plaintexts',
                                                     'reference_sha256', 'witness_sites_sha256')}
        plan['region'].update(scope=plan['site_id']+'.c2s0', policy='c2s0.double-hybrid-c1-final-pair.v1')
        _seal(a)
    with pytest.raises(Stage1Error, match='(?i)recompil'):
        verify_rns_artifact(a.root, allow_research=True)


def test_embed_p_dialect(small):
    from hefra.mlir import create_context, ir
    from hefra.stage1._native_mlir import attr
    ctx = small.context
    with create_context(), ir.Location.unknown():
        q, p = list(ctx.basis_at_level[2]), list(ctx.ordered_P)
        def build(a, b, x='ntt', y='ntt', target='ctx0', catalog=True):
            src = f'!rns.poly<ctx=@ctx0, basis=#rns.basis<ids={a}>, domain={x}>'
            out = f'!rns.poly<ctx=@{target}, basis=#rns.basis<ids={b}>, domain={y}>'
            m = ir.Module.parse('module { func.func @f(%x: '+src+') -> '+out+' { %v = rns.embed_p %x : ('+
                                src+') -> '+out+'\n return %v : '+out+' } }')
            if catalog:
                m.operation.attributes['rns.crypto_context'] = attr(ctx.to_dict())
            assert m.operation.verify()
        build(q, q+p)
        build([3, 2], [3, 2, 8], catalog=False)
        for args in ((q, q), (q, q[::-1]+p), (q, q+p, 'coeff'), (q, q+p, 'ntt', 'coeff'),
                     (q, q+p, 'ntt', 'ntt', 'ctx1'), (q, q+p[:-1]), (q, q+p[::-1]), ([3], [3]+p)):
            with pytest.raises(ir.MLIRError, match='embed_p'):
                build(*args)
