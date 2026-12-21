"""Portable, independently reverified Gate 1A bytecode and one mixed boundary."""
from hashlib import sha256
import json
import os
import struct
import subprocess
import sys

import pytest

from test_stage1_native import _catalog


pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def _graph():
    from hefra.dsl import fhe, fhe_func

    @fhe_func(logN=3, input_bounds={'x': [-.5, .5]})
    def graph(x: fhe.Ciphertext):
        return fhe.rotate(x, 1) + fhe.neg(x)

    return graph


def _ops(module, fn=0):
    return [v.operation for v in module.body.operations[fn].regions[0].blocks[0].operations]


def _rewrite(artifact, edit):
    """Rebind *both* digests: content identity must not stand in for a proof."""
    from hefra.cache import canonical_json
    from hefra.mlir import ir
    root, module = artifact.root, artifact.module
    m = json.loads((root/'manifest.json').read_bytes())
    del m['program_sha256']
    with module.context, ir.Location.unknown():
        edit(m, module)
        module.operation.attributes['hefra.handoff_sha256'] = ir.StringAttr.get(sha256(canonical_json(m)).hexdigest())
        assert module.operation.verify()
        with (root/'program.mlirbc').open('wb') as f:
            module.operation.write_bytecode(f)
    m['program_sha256'] = sha256((root/'program.mlirbc').read_bytes()).hexdigest()
    (root/'manifest.json').write_bytes(canonical_json(m))


@pytest.mark.parametrize('shared', [False, True])
@pytest.mark.parametrize('square', [False, True])
def test_explicit_ct3_edge_keeps_raw_product_without_spurious_evk(tmp_path, shared, square):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import (CustomCall, CustomContract, CustomRegistry, NumericWarning, OutputRule,
                              compile_stage1, verify_stage1_artifact)
    contract = CustomContract('test.consume_product@1', ('ct3',), (OutputRule.exact(0, 2.**40),))

    @fhe_func(logN=3, input_bounds={'x': .25, 'y': .25})
    def graph(x: fhe.Ciphertext, y: fhe.Ciphertext):
        product = fhe.square(x) if square else x*y
        result = fhe.custom_call(contract.semantic_id, product)
        return (result, product) if shared else result

    with pytest.warns(NumericWarning):
        art = compile_stage1(graph, tmp_path/'ct3', context=_catalog()[0], preserve_fhe=True,
                             allow_research=True, custom_calls=CustomRegistry([CustomCall(contract, 'B')]))
    loaded = verify_stage1_artifact(art.root, allow_research=True)
    assert loaded.module.operation.verify()
    ops = _ops(loaded.module)
    assert ops[0].name == ('fhe.square' if square else 'fhe.mul')
    assert next(o for o in ops if o.name == 'fhe.custom_call').operands[0] == ops[0].result
    assert [o.name for o in ops[1:-2]] == (['fhe.relin', 'fhe.rescale_next'] if shared else [])
    assert [e['key_name'] for e in loaded.manifest['evks']] == (['ks0.relin'] if shared else [])


def test_versions_and_cache_keys(tmp_path):
    from hefra.stage1 import compile_stage1, verify_stage1_artifact, verify_rns_artifact
    from hefra.stage1.native import verify_stage1_artifact as native_verify
    assert native_verify is verify_stage1_artifact
    graph, ctx = _graph(), _catalog()[0]
    keys = set()
    for name, options in [('rns', {}), ('planned', dict(preserve_fhe=True)),
                          ('mixed', dict(preserve_fhe=True, prelower_neg=True))]:
        def build(path):
            return compile_stage1(graph, tmp_path/path, context=ctx, cache_dir=tmp_path/'cache', **options)

        a = build(name)
        hit = build(name+'-hit')
        assert hit.cache_hit and not a.cache_hit and hit.root_digest == a.root_digest
        keys.add(a.manifest['cache_key'])
        loaded = verify_stage1_artifact(a.root)
        assert loaded.module.context != a.module.context and loaded.module.operation.verify()
        assert loaded.manifest == a.manifest and loaded.root_digest == a.root_digest
        assert a.manifest['version'] == (2 if options else 1)
        assert a.manifest['evks'][0]['key_name'] == 'ks0.rot.5'
        if options:
            assert (a.root/'program.mlirbc').read_bytes().startswith(b'ML\xefR')
            assert not (a.root/'program.rns.mlirbc').exists()
            assert [op.name for op in _ops(a.module)] == [
                'fhe.rotate', 'func.call' if name == 'mixed' else 'fhe.neg', 'fhe.add', 'func.return']
            with pytest.raises(ValueError, match='Gate 1B'):
                verify_rns_artifact(a.root)
            (a.root/'program.rns.mlirbc').write_bytes((tmp_path/'rns'/'program.rns.mlirbc').read_bytes())
            with pytest.raises(ValueError, match='unexpected'):
                verify_stage1_artifact(a.root)
        else:
            assert verify_rns_artifact(a.root).root_digest == a.root_digest
            assert 'rns.key_switch_inner' in [op.name for op in _ops(a.module)]
    assert len(keys) == 3


@pytest.mark.parametrize('dual', [False, True])
def test_reload_mixed_and_inline_on_real_conversion(tmp_path, dual):
    from hefra.mlir import ir, passmanager
    from hefra.stage1 import Profile, compile_stage1, verify_stage1_artifact
    from hefra.stage1._native_templates import finish_templates
    ctx = _catalog(dual)[0]
    profile = Profile(bottom_scale=float(2**(58 if dual else 40)))
    graph = _graph()
    reference = compile_stage1(graph, tmp_path/'reference', context=ctx, profile=profile)
    root = tmp_path/'mixed'
    compile_stage1(graph, root, context=ctx, profile=profile, preserve_fhe=True, prelower_neg=True)
    a = verify_stage1_artifact(root)
    assert a.manifest['numerical_status'] == 'Verified' and a.manifest['rns_islands'][0]['index'] == 1
    assert a.manifest['evks'] == reference.manifest['evks']
    assert [op.name for op in _ops(a.module, 2)] == [
        'rns.ct_unpack', 'rns.poly_neg', 'rns.poly_neg', 'rns.ct_pack', 'func.return']
    from hefra.stage1._native_keyswitch_plan import plan_keyswitches
    with a.module.context, ir.Location.unknown():
        keys = plan_keyswitches(a.module, ctx, a.custom_calls, None, profile)
        keys.annotate(a.module, a.module.body.operations[0].regions[0].blocks[0], ctx)
        passmanager.PassManager.parse('builtin.module(hefra-convert-fhe-to-rns)').run(a.module.operation)
        keys.converted(a.module)
        _, slot, body = a.module.body.operations
        assert slot.attributes['function_type'] == body.attributes['function_type']
        finish_templates(a.module, a.context, a.custom_calls, keyswitches=keys)
        assert a.module.operation.verify() and len(a.module.body.operations) == 1
    # Compare actual SSA including operand order/types, not the two different
    # disk metadata digests on the enclosing modules.
    def generic(artifact):
        return artifact.module.body.operations[0].operation.get_asm(print_generic_op_form=True)
    assert generic(a) == generic(reference)


@pytest.mark.parametrize('inline', [False, True])
def test_fresh_process_raw_blob_gate(tmp_path, inline):
    from hefra.dsl import fhe, fhe_func, host_pipeline
    from hefra.stage1 import compile_stage1, verify_stage1_artifact, NumericWarning
    src = tmp_path/'not-an-artifact-input.f64'
    data = struct.pack('<4d', 0., .125, .25, .5)
    src.write_bytes(data)

    @fhe_func(logN=3)
    def weighted(x: fhe.Ciphertext):
        return x + fhe.const_raw('weight', **({'data': data} if inline else {'path': src}))

    @host_pipeline
    def pipeline(x):
        return weighted(x)

    root = tmp_path/'weights.s1'
    ctx = _catalog()[0]
    if inline:
        a = compile_stage1(weighted, root, context=ctx, host_pipeline=pipeline, preserve_fhe=True)
    else:
        with pytest.warns(NumericWarning, match='Unknown'):
            a = compile_stage1(weighted, root, context=ctx, host_pipeline=pipeline, preserve_fhe=True)
    src.unlink()
    assert a.manifest['host_pipeline']['ops'][0]['callee'] == 'weighted'
    assert a.manifest['numerical_status'] == ('Verified' if inline else 'Unknown')
    assert all(os.fsencode(src) not in f.read_bytes() for f in root.iterdir() if f.is_file())
    subprocess.run([sys.executable, '-c', '''
import sys
from hefra.stage1 import verify_stage1_artifact, convert_fhe_to_rns
artifact = verify_stage1_artifact(sys.argv[1])
assert artifact.root_digest == sys.argv[2]
convert_fhe_to_rns(artifact.module, artifact.context, custom_calls=artifact.custom_calls)
assert artifact.module.operation.verify() and 'rns.encode_ckks' in str(artifact.module)
''', str(root), a.root_digest], cwd=tmp_path, check=True)
    blob, = (root/'raw').iterdir()
    blob.unlink()
    blob.write_bytes(bytes(len(data)))
    with pytest.raises(ValueError, match='blob digest'):
        verify_stage1_artifact(root)


@pytest.mark.parametrize('exact', [False, True])
def test_research_registry_multislot_and_mixed(tmp_path, exact):
    from hefra.dsl import fhe, fhe_func
    from hefra.mlir import inspect_type
    from hefra.stage1 import (CustomCall, CustomContract, CustomRegistry, EVKRequirement, NumericWarning,
                              OutputRule, compile_stage1, convert_fhe_to_rns, verify_stage1_artifact)
    ctx = _catalog()[0]
    second = OutputRule.exact(1, 2.**39) if exact else OutputRule(0, 1, 'project')
    c = CustomContract('test.pair@1', inputs=('ct2', 'ct2', 'pt'),
                       outputs=(OutputRule(1), second),
                       required_evks=(EVKRequirement(0, 'rot', -1),))
    calls = CustomRegistry([CustomCall(c, 'B')])

    @fhe_func(logN=3)
    def model(x: fhe.Ciphertext):
        w = fhe.const_raw('weight', data=bytes(32))
        pt = fhe.encode(w, level=2, scale=ctx.ladder(2.**40)[-1])
        a, b = fhe.custom_call(c.semantic_id, x, x, pt, params={'steps': [1, 2]},
                               result_types=(fhe.Ciphertext, fhe.Ciphertext))
        return a + fhe.neg(x), b, x

    with pytest.raises(ValueError, match='research'):
        compile_stage1(model, tmp_path/'denied', context=ctx, custom_calls=calls, preserve_fhe=True)
    with pytest.warns(NumericWarning, match='Unknown'):
        compile_stage1(model, tmp_path/'model', context=ctx, custom_calls=calls, allow_research=True,
                       preserve_fhe=True, prelower_neg=True)
    with pytest.raises(ValueError, match='research'):
        verify_stage1_artifact(tmp_path/'model')
    a = verify_stage1_artifact(tmp_path/'model', allow_research=True)
    assert a.custom_calls.resolve(c.semantic_id) == CustomCall(c, 'B')
    assert a.manifest['numerical_status'] == a.manifest['conditional_status'] == 'Unknown'
    assert a.manifest['imports'] == [dict(callee=c.semantic_id, contract_sha256=c.sha256, params={'steps': [1, 2]},
                                          approval='pending', call_site_proven=False, dependent_outputs=[0, 1])]
    assert a.manifest['evks'][0]['galois_elt'] == 13
    convert_fhe_to_rns(a.module, ctx, custom_calls=a.custom_calls, allow_research=True)
    call, = [op for op in _ops(a.module) if op.name == 'rns.opaque_call']
    assert call.operands[0] == call.operands[1]
    assert [inspect_type(v.type)['kind'] for v in call.operands] == ['rns.ct', 'rns.ct', 'rns.pt', 'rns.evk']
    assert [inspect_type(v.type)['basis'] for v in call.results] == [list(row) for row in ctx.basis_at_level[:0:-1]]
    assert inspect_type(call.results[1].type)['scale'] == (2.**39 if exact else ctx.ladder(2.**40)[-1])

    def forge(m, module):
        op, = [op for op in _ops(module) if op.name == 'fhe.custom_call']
        from hefra.mlir import ir
        op.attributes['contract_sha256'] = ir.StringAttr.get('0'*64)
    _rewrite(verify_stage1_artifact(a.root, allow_research=True), forge)
    with pytest.raises(ValueError, match='contract'):
        verify_stage1_artifact(a.root, allow_research=True)


@pytest.mark.parametrize('change', ['component', 'keyset', 'location', 'extra_attr', 'logical_key', 'input', 'scale'])
def test_reject_rebound_forgery(tmp_path, change):
    from hefra.mlir import ir
    from hefra.stage1 import compile_stage1, verify_stage1_artifact
    a = compile_stage1(_graph(), tmp_path/'planned', context=_catalog()[0], preserve_fhe=True, prelower_neg=True)

    def forge(m, module):
        body = module.body.operations[2]
        unpack, neg0, neg1, pack, ret = _ops(module, 2)
        if change == 'component':
            neg1.operands[0] = neg0.operands[0]  # Basis, domain, arity and ordered types still match.
        elif change == 'keyset':
            arg = body.regions[0].blocks[0].arguments[0]
            ty = ir.Type.parse(str(arg.type).replace('@ks0', '@ks1'))
            arg.set_type(ty)
            pack.result.set_type(ty)
            body.attributes['function_type'] = ir.TypeAttr.get(ir.FunctionType.get([ty], [ty]))
        elif change == 'location':
            ret.location = ir.Location.file('/tmp/author.py', 1, 2)
        elif change == 'extra_attr':
            _ops(module)[0].attributes['hefra.binary'] = ir.StringAttr.get('/tmp/provider.so')
        elif change == 'logical_key':
            m['evks'][0]['key_name'] = 'ks1.rot.5'
        elif change == 'input':
            # Replay must notice this is no longer a Verified computation.
            m['interface']['input_bounds'][0]['error'] = 1.
        else:
            m['interface']['outputs'][0]['scale_bits'] = '4270000000000000'

    _rewrite(a, forge)
    with pytest.raises(ValueError, match='island|metadata|attributes'):
        verify_stage1_artifact(a.root)


@pytest.mark.parametrize('mixed', [False, True])
def test_no_implicit_authority_for_extra_typed_declarations(tmp_path, mixed):
    from hefra.mlir import ir
    from hefra.stage1 import compile_stage1, verify_stage1_artifact
    a = compile_stage1(_graph(), tmp_path/'planned', context=_catalog()[0], preserve_fhe=True, prelower_neg=mixed)

    def forge(m, module):
        rotate = _ops(module)[0]
        ty = rotate.result.type
        symbol = '__test_other_slot'
        ir.Operation.create('func.func', regions=1, ip=ir.InsertionPoint(module.body), attributes={
            'sym_name': ir.StringAttr.get(symbol), 'sym_visibility': ir.StringAttr.get('private'),
            'function_type': ir.TypeAttr.get(ir.FunctionType.get([ty], [ty]))})
        slot = ir.Operation.create('func.call', operands=list(rotate.operands), results=[ty],
                                   attributes={'callee': ir.FlatSymbolRefAttr.get(symbol)}, ip=ir.InsertionPoint(rotate))
        rotate.result.replace_all_uses_with(slot.result)
        rotate.erase()
    _rewrite(a, forge)
    with pytest.raises(ValueError, match='declaration|island layout'):
        verify_stage1_artifact(a.root)


def test_planned_rejects_unsupported_routes_and_recipes(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import CustomCall, CustomContract, CustomRegistry, SelfAddTemplate, compile_stage1
    ctx = _catalog()[0]
    c = CustomContract('test.double@1')
    route_a = CustomRegistry([CustomCall(c, 'A', SelfAddTemplate(1))])

    @fhe_func(logN=3)
    def custom(x: fhe.Ciphertext):
        return fhe.custom_call(c.semantic_id, x)

    @fhe_func(logN=3)
    def recipe(x: fhe.Ciphertext):
        return fhe.relu(x)

    @fhe_func(logN=3)
    def refresh(x: fhe.Ciphertext):
        return fhe.bootstrap(x, real_projection=True)

    for options in [dict(bootstrap_passes=['hefra-bootstrap-dense']), dict(keyswitch_passes=['hefra-ks-fixed']),
                    dict(evk_storage='compact')]:
        with pytest.raises(ValueError, match='planned artifacts do not support'):
            compile_stage1(_graph(), tmp_path/'rejected', context=ctx, preserve_fhe=True, **options)
    for graph, reason in [(custom, 'Route A'), (recipe, 'recipes'), (refresh, 'bootstrap')]:
        with pytest.raises(ValueError, match=reason):
            compile_stage1(graph, tmp_path/'rejected', context=ctx, preserve_fhe=True, custom_calls=route_a)
        assert not (tmp_path/'rejected').exists()
    with pytest.raises(ValueError, match='preserve_fhe'):
        compile_stage1(_graph(), tmp_path/'rejected', context=ctx, prelower_neg=True)


def test_planned_cannot_expose_reserved_sparse_keyset(tmp_path):
    from hefra.dsl import fhe_func
    from hefra.stage1 import compile_stage1
    ty = '!fhe.ct<ctx=@ctx0, keyset=@boot_sparse_h4, level=1, ncomp=2, scale=1.099511627776e12:f64>'

    @fhe_func(logN=3, input_types={'x': ty})
    def graph(x):
        return -x

    with pytest.raises(ValueError, match='unbound sparse keyset'):
        compile_stage1(graph, tmp_path/'reserved', context=_catalog()[0], preserve_fhe=True, allow_research=True)
