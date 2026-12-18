"""Fixed-v1 KeySwitch: real SSA planning, unchanged arithmetic and hostile handoffs."""
from dataclasses import replace
from hashlib import sha256
import json
import os

import pytest

from test_stage1_native import _block, _catalog, _ops

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def _model():
    from hefra.dsl import fhe, fhe_func

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext, y: fhe.Ciphertext):
        return (fhe.rotate(x, -1), fhe.rotate(x, 3), fhe.rotate(y, -1), fhe.rotate(x, 4),
                fhe.conjugate(x), fhe.rotate(fhe.mod_drop(x, 1), -1))
    return graph


def test_fixed_projection_cache_and_identity(tmp_path):
    from hefra.stage1 import compile_stage1, verify_rns_artifact
    from hefra.stage1._native_keyswitch_scheme import KeySwitchScheme
    from hefra.stage1.nonlinear import digest
    from hefra.dsl import fhe, fhe_func
    ctx, _ = _catalog()
    a, b, c = ctx.working_prime_universe
    ctx = replace(ctx, digit_partition=((b,), (c,), (a,)))
    opts = dict(cache_dir=tmp_path/'cache')
    model = _model()
    first = compile_stage1(model, tmp_path/'first', context=ctx, **opts)
    hit = compile_stage1(model, tmp_path/'hit', context=ctx, **opts)
    assert hit.cache_hit and first.root_digest == hit.root_digest
    other = compile_stage1(model, tmp_path/'other', context=replace(ctx, ordered_P=ctx.ordered_P[::-1]), **opts)
    assert not other.cache_hit and other.manifest['cache_key'] != first.manifest['cache_key']
    artifact = verify_rns_artifact(first.root)
    ks = artifact.manifest['keyswitch']
    scheme = ks['scheme']
    assert scheme['storage_Q'] == [a, b, c] and scheme['ordered_P'] == list(ctx.ordered_P)
    assert digest(scheme) == KeySwitchScheme.fixed(ctx).scheme_id != digest(other.manifest['keyswitch']['scheme'])
    sites = ks['sites']
    assert ks['inner_sites'] == list(range(5)) and len(_ops(artifact.module, 'rns.key_switch_inner')) == 5
    assert [s['requirement']['site_id'] for s in sites] == ks['inner_sites']
    assert [s['requirement']['source_value_id'] for s in sites[:4]] == [0, 0, 1, 0]
    assert [s['evk_id'] for s in sites] == ['ks0.rot.13']*3 + ['ks0.conj.15', 'ks0.rot.13']
    assert {s['scheme_id'] for s in sites} == {digest(scheme)}
    assert sites[-1]['requirement']['working_basis'] == [a, b] and sites[-1]['active_digit_ids'] == [0, 2]
    assert len({k['key_name'] for k in artifact.manifest['evks']}) == 2
    assert 'hefra.keyswitch_planned' not in str(artifact.module)

    @fhe_func(logN=3)
    def identity(x: fhe.Ciphertext):
        return fhe.rotate(x, -8)
    m = compile_stage1(identity, tmp_path/'identity', context=ctx).manifest
    assert 'keyswitch' not in m and not m['evks']


def test_selection_discards_late_unsat_but_not_errors(tmp_path, monkeypatch):
    from hefra.stage1 import PlanningUnsat, PrimeCatalog, Stage1Error, compile_stage1
    from hefra.stage1._native_keyswitch_scheme import KeySwitchScheme
    ctx, _ = _catalog()
    other = replace(ctx, ordered_P=ctx.ordered_P[::-1])
    choose = KeySwitchScheme.fixed
    error = PlanningUnsat

    def trial(candidate):
        if candidate == ctx:
            raise error('fixed candidate unavailable')
        return choose(candidate)
    monkeypatch.setattr(KeySwitchScheme, 'fixed', staticmethod(trial))
    catalog = PrimeCatalog((ctx, other))
    selected = compile_stage1(_model(), tmp_path/'ok', context=catalog)
    assert selected.context == other and selected.manifest['keyswitch']['scheme']['context_id'] == other.context_id
    error = Stage1Error
    with pytest.raises(Stage1Error, match='fixed candidate unavailable'):
        compile_stage1(_model(), tmp_path/'bad', context=catalog)
    assert not (tmp_path/'bad').exists()


def test_gate_1a_and_extra_pass_cannot_redirect(tmp_path, monkeypatch):
    from hefra.stage1 import DEFAULT_CUSTOM_CALLS, Profile, Stage1Error, compile_stage1, native
    from hefra.stage1._native_keyswitch_plan import plan_keyswitches
    ctx, _ = _catalog()
    model = _model()
    module, raw = model.trace()
    native.fhe_expand_and_inline(module, ctx, raw_sources=raw)
    native.fhe_level_and_scale_plan(module, ctx, raw_sources=raw)
    with module.context:
        ks = plan_keyswitches(module, ctx, DEFAULT_CUSTOM_CALLS, None, Profile())
        bad = replace(ks, sites=(replace(ks.sites[0], active_digit_ids=(1,)), *ks.sites[1:]))
        with pytest.raises(Stage1Error, match='Gate 1A: KeySwitch'):
            native.verify_fhe_crypto_contract(module, ctx, keyswitches=bad)
        with pytest.raises(Stage1Error, match='before conversion'):
            native.convert_fhe_to_rns(module, ctx, keyswitches=bad)

    def redirect(module, pipeline):
        assert pipeline == 'redirect'
        _ops(module, 'fhe.rotate')[0].operation.operands[0] = _block(module).arguments[1]
        assert module.operation.verify()
    monkeypatch.setattr(native, '_run', redirect)
    with pytest.raises(Stage1Error, match='input SSA changed'):
        compile_stage1(model, tmp_path/'redirect', context=ctx, extra_passes=['redirect'])


def _rebind(a, m):
    """Recompute all three digests, not merely JSON. No credentials or private inputs."""
    from hefra.cache import canonical_json
    from hefra.mlir import ir
    from hefra.stage1._native_keyswitch_plan import KS_BINDING
    from hefra.stage1.nonlinear import digest
    program = a.root/'program.rns.mlirbc'
    m.pop('program_sha256')
    with a.module.context, program.open('wb') as f:
        attrs = a.module.operation.attributes
        if 'keyswitch' in m:
            attrs[KS_BINDING] = ir.StringAttr.get(digest(m['keyswitch']))
        attrs['hefra.handoff_sha256'] = ir.StringAttr.get(digest(m))
        assert a.module.operation.verify()
        a.module.operation.write_bytecode(f)
    m['program_sha256'] = sha256(program.read_bytes()).hexdigest()
    (a.root/'manifest.json').write_bytes(canonical_json(m))


def test_rebound_plan_and_wrong_real_source(tmp_path):
    from hefra.stage1 import Stage1Error, compile_stage1, verify_rns_artifact
    from hefra.stage1.nonlinear import digest
    a = compile_stage1(_model(), tmp_path/'graph', context=_catalog()[0])
    for field in ('storage_Q', 'ordered_P', 'digit_partition', 'gadget', 'scheme_id', 'active_digit_ids', 'evk_id',
                  'working_basis', 'destination_keyset', 'source_keyset', 'source_value_id', 'scope', 'site_id',
                  'inner_sites', 'missing', 'rewire'):
        m = json.loads(json.dumps(a.manifest))
        ks = m['keyswitch']
        site = ks['sites'][0]
        if field in ks['scheme']:
            ks['scheme'][field] = ks['scheme'][field][::-1]
            for s in ks['sites']:
                s['scheme_id'] = digest(ks['scheme'])
        elif field in site:
            site[field] = site[field][::-1]
        elif field in site['requirement']:
            req = site['requirement']
            req[field] = {'working_basis': req['working_basis'][:-1], 'site_id': False,
                          'source_value_id': 1}.get(field, 'forged')
        elif field == 'inner_sites':
            ks[field][:2] = [1, 0]  # identical EVK, different site
        elif field == 'missing':
            del m['keyswitch']
        else:
            # Same keyset, component, type and level. Even with the original
            # plan and valid RNS types this is a different source ciphertext.
            with a.module.context:
                _ops(a.module, 'rns.ct_unpack')[0].operation.operands[0] = _block(a.module).arguments[1]
        _rebind(a, m)
        with pytest.raises(Stage1Error, match='KeySwitch'):
            verify_rns_artifact(a.root)


def test_rebound_swapped_projection_outputs(tmp_path):
    from hefra.stage1 import Stage1Error, compile_stage1, verify_rns_artifact
    a = compile_stage1(_model(), tmp_path/'projection', context=_catalog()[0])
    with a.module.context:
        # Both components have the same extended type and Galois label. Merely
        # checking those would admit a switch whose projected pair is reversed.
        sw = _ops(a.module, 'rns.key_switch_inner')[0].operation
        a0, a1 = [next(iter(v.uses)).owner for v in sw.results]
        a0.operands[0], a1.operands[0] = sw.results[1], sw.results[0]
    _rebind(a, dict(a.manifest))
    with pytest.raises(Stage1Error, match='KeySwitch projection wiring'):
        verify_rns_artifact(a.root)


def test_legacy_without_either_binding(tmp_path):
    from hefra.stage1 import Stage1Error, compile_stage1, verify_rns_artifact
    from hefra.stage1._native_keyswitch_plan import KS_BINDING
    model = _model()
    opts = dict(context=_catalog()[0], cache_dir=tmp_path/'cache')
    a = compile_stage1(model, tmp_path/'legacy', **opts)
    cached = verify_rns_artifact(opts['cache_dir']/'stage1'/a.manifest['cache_key'])
    with cached.module.context:
        del cached.module.operation.attributes[KS_BINDING]
    _rebind(cached, {k: v for k, v in cached.manifest.items() if k != 'keyswitch'})
    assert verify_rns_artifact(cached.root).manifest['evks'] == a.manifest['evks']
    # Legacy read compatibility must not allow a cache hit without the plan.
    with pytest.raises(Stage1Error, match='cached artifact key mismatch'):
        compile_stage1(model, tmp_path/'wrong', **opts)


@pytest.mark.parametrize('passes', [None, ['hefra-ks-fixed']])
def test_template_reuses_one_declared_key_and_returns_an_alias(tmp_path, passes):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import (CustomCall, CustomContract, CustomRegistry, EVKRequirement, NumericWarning,
                              RnsTemplate, TemplateStep, TemplateType, compile_stage1)
    ctx, _ = _catalog()
    c = CustomContract('test.template@1', required_evks=(EVKRequirement(0, 'rot', -1),))
    ntt, coeff = (TemplateType('input', 0, d) for d in ('ntt', 'coeff'))
    up, fwd = (TemplateType('evk', 0, d) for d in ('coeff', 'ntt'))
    # Deliberately retain only the original CT as a template output. Count
    # real inner products, not declarations, references, or returned CTs.
    inner = TemplateStep('key_switch_inner', (6, 8, 1), (fwd, fwd), (('active_digit_ids', (0, 1)),))
    template = RnsTemplate((TemplateStep('ct_unpack', (0,), (ntt, ntt)),
                            TemplateStep('intt', (3,), (coeff,)),
                            TemplateStep('mod_up', (4,), (up,), (('digit_idx', 0),)),
                            TemplateStep('ntt', (5,), (fwd,)),
                            TemplateStep('mod_up', (4,), (up,), (('digit_idx', 1),)),
                            TemplateStep('ntt', (7,), (fwd,)), inner, inner), (0,))
    registry = CustomRegistry([CustomCall(c, 'A', template)])

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext):
        return fhe.conjugate(fhe.custom_call(c.semantic_id, x))
    with pytest.warns(NumericWarning):
        a = compile_stage1(graph, tmp_path/'template', context=ctx, custom_calls=registry, keyswitch_passes=passes)
    assert all(('storage' in k) == bool(passes) for k in a.manifest['evks'])
    ks = a.manifest['keyswitch']
    assert ks['inner_sites'] == [0, 0, 1] and len(a.manifest['evks']) == 2
    assert [p['requirement']['source_value_id'] for p in ks['sites']] == [0, 0]


@pytest.mark.parametrize('passes', [None, ['hefra-ks-uniform{p-count=1 digit-width=1}', 'hefra-ks-fixed']])
def test_opaque_evk_reuse_and_catalog_retry(tmp_path, passes):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import (CustomCall, CustomContract, CustomRegistry, EVKRequirement, NumericWarning,
                              PrimeCatalog, compile_stage1)
    ctx, _ = _catalog()
    c = CustomContract('test.external@1', required_evks=(EVKRequirement(0, 'rot', -1),))
    registry = CustomRegistry([CustomCall(c, 'B')])

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext):
        y = fhe.custom_call(c.semantic_id, x)
        return y, fhe.custom_call(c.semantic_id, y)
    with pytest.warns(NumericWarning):
        a = compile_stage1(graph, tmp_path/'opaque', context=PrimeCatalog((replace(ctx, ordered_P=()), ctx)),
                           custom_calls=registry, allow_research=True, keyswitch_passes=passes)
    ks = a.manifest['keyswitch']
    if passes:
        assert ks['strategy'] == 'hefra-ks-fixed' and a.manifest['evk_storage'] == 'compact'
        assert 'storage' not in a.manifest['evks'][0]  # full provider ABI
    assert a.context == ctx and [p['requirement']['source_value_id'] for p in ks['sites']] == [0, 1]
    assert not ks['inner_sites'] and len(a.manifest['evks']) == 1 and len(a.manifest['imports']) == 2


def test_bootstrap_scope_and_application_share_relin(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import NumericWarning, compile_stage1
    from test_bootstrap_strategy import _options, DENSE

    @fhe_func(logN=3, input_bounds={'x': .5})
    def graph(x: fhe.Ciphertext):
        y = fhe.bootstrap(x)
        return y, fhe.bootstrap(y**4, target_level=1)
    with pytest.warns(NumericWarning):
        a = compile_stage1(graph, tmp_path/'twice', **_options(DENSE))
    m = a.manifest
    ks = m['keyswitch']
    first, second = m['bootstrap']['plans']
    assert [p['requirement']['scope'] for p in ks['sites']] == [first['site_id']]*43 + [None]*2 + [second['site_id']]*43
    assert len(ks['inner_sites']) == len(m['evks']) == 88 and len({p['evk_id'] for p in ks['sites']}) == 5
    assert {p['evk_id'] for p in ks['sites'][43:45]} == {'ks0.relin'}
    assert m['numerical_status'] == m['conditional_status'] == 'Unknown'
