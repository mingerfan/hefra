"""D1 Open: real KeySwitch and refresh programs; semantics belong to the author."""
from hashlib import sha256
import os

import pytest

from oracle import ckks
from test_m0_golden import BUILTINS, U32, U64, _evk_blob, _flatten
from test_rns_hook_unit import _register, _reject
from test_stage1_native import SLOTS, _catalog

pytestmark = pytest.mark.skipif(os.getenv('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def _rotate(root, storage='full', *, dual=False):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import compile_stage1

    @fhe_func(logN=3, input_bounds={'x': .5})
    def graph(x: fhe.Ciphertext):
        return fhe.rotate(x, 1)

    return compile_stage1(graph, root, context=_catalog(dual)[0], evk_storage=storage)


def _host(module):
    fn, = [v.operation for v in module.regions[0].blocks[0].operations if v.operation.name == 'func.func']
    return fn.regions[0].blocks[0]


def _ops(module, name):
    return [v.operation for v in _host(module).operations if v.operation.name == name]


def test_deleted_switch_has_no_live_resources(tmp_path, monkeypatch):
    from hefra.stage2 import compile_stage2_cpu, inspect_bundle
    a = _rotate(tmp_path/'s1')
    calls = []

    def bypass(module):
        block = _host(module)
        block.operations[-1].operands[0] = block.arguments[0]  # leave the ENTIRE unused chain
        key, = _ops(module, 'rns.evk_ref')
        assert any(key.result.uses)

    _register(monkeypatch, bypass=bypass)
    bundle = compile_stage2_cpu(a, tmp_path/'test.hefra', rns_passes=('bypass',), allow_research=True,
                                evk_content_ids=lambda req: calls.append(req) or {}, ir_dump_dir=tmp_path)
    request, = calls
    assert a.manifest['evks'] and not request['evks']
    assert 'rns.key_switch_inner' in (tmp_path/'rns.before.mlir').read_text()
    after = (tmp_path/'rns.after.mlir').read_text()
    assert not any(name in after for name in ('rns.key_switch_inner', 'rns.evk_ref', 'rns.mod_up', 'rns.intt'))
    plan, = inspect_bundle(bundle)['plans'].values()
    assert plan['param_index'] is None and int(plan['metadata']['feature_bits']) & 4


@pytest.mark.parametrize('storage', ['full', 'compact'])
@pytest.mark.parametrize('fmt', [U64, U32])
def test_swap_inner_results_is_executable_but_wrong(tmp_path, monkeypatch, storage, fmt):
    """Compare against the independent integer rotation, not just the IR or the compiler's status."""
    from hefra.stage1 import Profile
    from hefra.stage2 import compile_stage2_cpu, inspect_bundle, run_cpu_bundle
    a = _rotate(tmp_path/'s1', storage, dual=fmt == U32)
    ctx, oracle = _catalog(fmt == U32)
    sk = ckks.keygen(oracle, 17)
    x = ckks.encrypt(SLOTS, oracle.basis_at_level[-1], ctx.ladder(Profile().bottom_scale)[-1], sk, oracle, 23)
    key = ckks.evk_gen_rot(1, sk, oracle, 37)
    expected = _flatten(ckks.rotate(x, 1, key).components)
    data = _evk_blob(key, fmt)
    digest = sha256(data).hexdigest()
    mount = tmp_path/'rot.bin'
    mount.write_bytes(data)
    supplied = []

    def provision(request):
        ref, = request['evks']
        assert ref['key_name'] == 'ks0.rot.5' and ('storage' in ref) == (storage == 'compact')
        supplied.append(ref)
        return {'ks0.rot.5': digest}

    def swap(module):
        inner, = _ops(module, 'rns.key_switch_inner')
        a, b = inner.results
        first, = a.uses
        second, = b.uses
        first.owner.operands[first.operand_number] = b
        second.owner.operands[second.operand_number] = a

    def control(module):
        # Independent control at the existing post-outline Flow hook. Connect
        # the two inverse transforms explicitly instead of editing use lists.
        inner, = _ops(module, 'rns.key_switch_inner')
        left, right = [op for op in _ops(module, 'rns.intt') if op.operands[0].owner == inner]
        left.operands[0], right.operands[0] = inner.results[1], inner.results[0]

    _register(monkeypatch, swap=swap)
    _register(monkeypatch, flow=True, control=control)
    options = dict(allow_research=True, evk_content_ids=provision, residue_format=fmt)
    for wrong in (False, True):
        # A separate, reviewed Flow-only control fixes the expected package
        # digest; the candidate never supplies its own execution pin.
        prefix = tmp_path/('swapped' if wrong else 'original')
        prefix.mkdir()
        reference = compile_stage2_cpu(a, prefix/'reference', extra_passes=('control' if wrong else 'func.func(cse)',),
                                       **options)
        pin = sha256(reference.read_bytes()).digest()
        bundle = compile_stage2_cpu(a, prefix/'actual', rns_passes=('swap' if wrong else 'cse',), **options)
        assert bundle.read_bytes() == reference.read_bytes()
        plan, = inspect_bundle(bundle)['plans'].values()
        assert plan['metadata']['numerical_status'] == 'Unknown' and int(plan['metadata']['feature_bits']) & 4
        result, _, stats = run_cpu_bundle(bundle, _flatten(x.components), bundle_sha256=pin, residue_format=fmt,
                                          mounts={('evk', digest): mount}, allowlist=BUILTINS, allow_research=True)
        assert not stats.live_allocations and len(result) == len(expected)
        assert (list(result) != expected) == wrong
    assert len(supplied) == 4


def test_missing_live_key_rejected_before_supply(tmp_path, monkeypatch):
    from hefra.mlir import ir
    a = _rotate(tmp_path/'s1')

    def missing(module):
        key, = _ops(module, 'rns.evk_ref')
        key.attributes['key_name'] = ir.StringAttr.get('not_declared')

    _register(monkeypatch, missing=missing)
    _reject(a, tmp_path, ('missing',), 'missing EVK reference')


def test_complete_binding_can_change_but_not_mislabel_a_key(tmp_path, monkeypatch):
    from hefra.dsl import fhe, fhe_func
    from hefra.mlir import ir
    from hefra.stage1 import compile_stage1
    from hefra.stage2 import compile_stage2_cpu

    @fhe_func(logN=3, input_bounds={'x': .5})
    def graph(x: fhe.Ciphertext):
        return fhe.rotate(x, 1), fhe.conjugate(x)

    a = compile_stage1(graph, tmp_path/'s1', context=_catalog()[0], evk_storage='compact')

    def mislabel(module):
        rot, conj = _ops(module, 'rns.evk_ref')
        conj.attributes['key_name'] = rot.attributes['key_name']

    other = []

    def rebind(module):
        rot, conj = _ops(module, 'rns.evk_ref')
        other.append((conj.result.type, dict(conj.attributes.items())))
        conj.result.replace_all_uses_with(rot.result)
        for op in _ops(module, 'rns.key_switch_inner'):
            op.attributes['hefra.evk_source'] = ir.UnitAttr.get()  # cannot select a physical layout

    _register(monkeypatch, mislabel=mislabel, rebind=rebind)
    _reject(a, tmp_path, ('mislabel',), 'EVK identity mismatch')
    calls = []

    def provision(req):
        calls.append(req)
        return {'ks0.rot.5': '5'*64}

    compile_stage2_cpu(a, tmp_path/'rebound', rns_passes=('rebind',), allow_research=True, evk_content_ids=provision)
    request, = calls
    assert {k['key_name'] for k in request['evks']} == {k['key_name'] for k in request['evk_sources']} == {'ks0.rot.5'}

    def late(module):
        # A real, declared key, but no longer among the requested mounts.
        rot, = _ops(module, 'rns.evk_ref')
        ty, attrs = other[-1]
        rot.result.set_type(ty)
        for name, value in attrs.items():
            rot.attributes[name] = value

    calls.clear()
    _register(monkeypatch, flow=True, late=late)
    with pytest.raises(ValueError, match='ks0.conj.15: supply the immutable EVK'):
        compile_stage2_cpu(a, tmp_path/'late', rns_passes=('rebind',), extra_passes=('late',),
                           allow_research=True, evk_content_ids=provision, param_store_dir=tmp_path/'late-store')
    assert len(calls) == 1 and not (tmp_path/'late').exists() and not (tmp_path/'late-store/manifest.json').exists()


@pytest.mark.parametrize('storage', ['full', 'compact'])
@pytest.mark.parametrize('widen', [False, True])
def test_retarget_live_view_against_frozen_storage(tmp_path, monkeypatch, storage, widen):
    """Only one key survives. Its new view need not appear in Stage 1."""
    from hefra.dsl import fhe, fhe_func
    from hefra.mlir import ir
    from hefra.stage1 import compile_stage1
    from hefra.stage2 import compile_stage2_cpu

    @fhe_func(logN=3, input_bounds={'x': .5})
    def graph(x: fhe.Ciphertext):
        return fhe.rotate(x, 1), fhe.rotate(fhe.mod_drop(x, 1), -1)

    ctx, _ = _catalog()
    a = compile_stage1(graph, tmp_path/'s1', context=ctx, evk_storage=storage)

    def retarget(module):
        high, low = _ops(module, 'rns.evk_ref')
        view, source = (high, low) if widen else (low, high)
        # Use the other key, retaining this site's basis and digit rows.
        old, new = (op.attributes['galois_elt'].value for op in (view, source))
        ty = str(view.result.type).replace(f'galois_elt = {old}', f'galois_elt = {new}')
        view.result.set_type(ir.Type.parse(ty))
        for field in ('key_name', 'galois_elt'):
            view.attributes[field] = source.attributes[field]
        if not widen:
            block = _host(module)
            block.operations[-1].operands[0] = block.arguments[0]

    _register(monkeypatch, retarget=retarget)
    if widen and storage == 'compact':
        _reject(a, tmp_path, ('retarget',), 'storage does not cover')
        return
    calls = []
    key = 'ks0.rot.13' if widen else 'ks0.rot.5'
    compile_stage2_cpu(a, tmp_path/'linked', allow_research=True, rns_passes=('retarget',),
                       evk_content_ids=lambda req: calls.append(req) or {key: '7'*64})
    request, = calls
    assert {r['key_name'] for r in request['evks']} == {key}
    assert {tuple(r['active_digits']) for r in request['evks']} == ({(0,), (0, 1)} if widen else {(0,)})
    if storage == 'compact':
        live, = request['evks']
        assert live['basis'] == list(ctx.basis_at_level[1] + ctx.ordered_P)
        assert live['storage']['storage_Q'] == list(ctx.working_prime_universe)


def test_bootstrap_can_run_native_rns_pipeline(tmp_path):
    from hefra.stage2 import compile_stage2_cpu
    from test_bootstrap_native import _compile, toy_context
    a = _compile(tmp_path/'s1', toy_context(8, remaining=2))
    calls = []

    def provision(request):
        calls.append(request)
        return {r['key_name']: sha256(r['key_name'].encode()).hexdigest() for r in request['evks']}

    compile_stage2_cpu(a, tmp_path/'boot', rns_passes=('func.func(hefra-rns-cancel-inverse{report=true})',),
                       allow_research=True, evk_content_ids=provision, ir_dump_dir=tmp_path)
    before = (tmp_path/'rns.before.mlir').read_text()
    after = (tmp_path/'rns.after.mlir').read_text()
    assert len(calls) == 1 and calls[0]['evks']
    assert after.count('rns.mod_raise') == 4 and 'hefra.c3_counts' in after
    assert after.count('rns.intt') < before.count('rns.intt')
