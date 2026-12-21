"""E1 skips the winning trial's numeric walk, not the final verification."""
from dataclasses import replace
import json
import os
import warnings

import pytest

from test_bootstrap_native import _context
from test_bootstrap_oracle import SCALE, toy_context
from test_region_c2s_lowering import _compile, build_signed

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


@pytest.fixture
def gates(monkeypatch):
    from hefra.stage1 import _cpp_stage1 as cpp
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    monkeypatch.delenv('HEFRA_E1_REUSE', raising=False)
    run, gates = cpp.run, []

    def record(phase, module, control, *args):
        if control.startswith(b'HFA1'):
            request = json.loads(control[4:])
            if request['sites']:  # not an internal template or C2S witness
                gates.append(request['hard'])
        return run(phase, module, control, *args)

    monkeypatch.setattr(cpp, 'run', record)
    return gates


def test_signed_d3_keeps_both_gates_and_shadow_oracle(tmp_path, monkeypatch, gates):
    from hefra.stage1 import _cpp_stage1 as cpp, native
    from test_cpp_c1_stage1 import _files
    verify, same = native.verify_fhe_crypto_contract, cpp.same_analysis
    entrances, checked = [], []

    def observe(*args, **kw):
        entrances.append(kw.get('warn', True))
        result = verify(*args, **kw)
        if not entrances[-1]:
            result.bounds.clear()  # the trial's mutable Analysis must not escape
        else:
            assert result.bounds and result.conclusion == result.conditional_conclusion == 'Unknown'
        return result

    def compare(actual, expected):
        checked.append(same(actual, expected))
        return checked[-1]

    monkeypatch.setattr(native, 'verify_fhe_crypto_contract', observe)
    monkeypatch.setattr(cpp, 'same_analysis', compare)
    monkeypatch.setenv('HEFRA_E1_REUSE', '0')
    baseline = build_signed(tmp_path, twice=True)
    assert gates == [False, False]
    monkeypatch.delenv('HEFRA_E1_REUSE')
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'shadow')
    current = build_signed(tmp_path, twice=True)
    assert gates == [False, False, False, True]
    assert entrances == [False, True]*2 and checked == [True, True]
    assert current.root_digest == baseline.root_digest and _files(current.root) == _files(baseline.root)


def test_warning_once_on_miss_never_on_late_hit(tmp_path, gates):
    from hefra.stage1 import NumericWarning
    options = dict(cache_dir=tmp_path/'cache')
    with pytest.warns(NumericWarning, match='bootstrap') as records:
        cold = _compile(tmp_path/'cold', **options)
    assert len(records) == 1 and gates == [False, True]
    with warnings.catch_warnings():
        warnings.simplefilter('error', NumericWarning)
        hit = _compile(tmp_path/'hit', **options)
        assert hit.cache_hit and hit.root_digest == cold.root_digest and gates == [False, True, False]
        with pytest.raises(NumericWarning, match='bootstrap'):
            _compile(tmp_path/'failed')
    assert gates[-2:] == [False, True] and not (tmp_path/'failed').exists()


@pytest.mark.parametrize('unsupported', ['trial', 'final'])
def test_native_unsupported_still_dispatches_to_full_oracle(tmp_path, monkeypatch, gates, unsupported):
    from hefra.stage1 import NumericWarning, _cpp_stage1 as cpp, _native_analysis as analysis
    run, walk, walks = cpp.run, analysis._walk, []

    def decline(phase, module, control, *args):
        result = run(phase, module, control, *args)
        if control.startswith(b'HFA1') and json.loads(control[4:])['sites']:
            if len(gates) == (1 if unsupported == 'trial' else 2):
                return None
        return result

    def count(*args):
        walks.append(len(gates))
        return walk(*args)

    monkeypatch.setattr(cpp, 'run', decline)
    monkeypatch.setattr(analysis, '_walk', count)
    with pytest.warns(NumericWarning):
        _ordinary(tmp_path/'ordinary')
    assert gates == [False, unsupported == 'final']
    assert walks == ([1] if unsupported == 'trial' else [2])


def test_declined_candidate_disables_reuse(tmp_path, gates):
    from benchmarks.ckks_bootstrap.c2s_layer0_double_region import DoubleHoist
    from hefra.stage1 import NumericWarning

    class Decline(DoubleHoist):
        def match(self, main, template):
            return None

    with pytest.warns(NumericWarning):
        _compile(tmp_path/'fallback', candidates=[Decline(), DoubleHoist()])
    assert gates == [False, False]


def test_implement_can_change_nested_bounds_but_not_skip_domain_check(tmp_path, gates):
    from benchmarks.ckks_bootstrap.c2s_layer0_double_region import DoubleHoist
    from hefra.stage1 import PlanningUnsat
    bounds = [0., .5]

    class Candidate(DoubleHoist):
        def implement(self, module):
            assert gates == [False]
            super().implement(module)
            bounds[1] = 2.

    with pytest.raises(PlanningUnsat, match='bootstrap input outside reference domain'):
        _compile(tmp_path/'bad', input_bounds={'x': bounds}, candidates=[Candidate()])
    assert gates == [False, False] and not (tmp_path/'bad').exists()


def test_valid_new_ks_identity_needs_fresh_propagation(tmp_path, monkeypatch, gates):
    from hefra.stage1 import NumericWarning, native
    verify = native.verify_fhe_crypto_contract

    def reseal(module, *args, **kw):
        if kw.get('warn', True):
            # A valid replay with an identical error bitmap isn't the same selection.
            ks = kw['keyswitches']
            selection = replace(ks.selection, implementation_sha256='f'*64)
            kw['keyswitches'] = replace(ks, selection=selection)
        return verify(module, *args, **kw)

    monkeypatch.setattr(native, 'verify_fhe_crypto_contract', reseal)
    with pytest.warns(NumericWarning):
        _compile(tmp_path/'rebound')
    assert gates == [False, False]


@pytest.mark.parametrize('fault', ['source', 'scope', 'witness', 'implementation', 'signature'])
def test_final_replays_d3_authorization(tmp_path, monkeypatch, gates, fault):
    from hefra.mlir import ir
    from hefra.stage1 import Stage1Error, native
    verify = native.verify_fhe_crypto_contract

    def corrupt(module, *args, **kw):
        if kw.get('warn', True):
            if fault in ('source', 'scope'):
                ks = kw['keyswitches']
                site = ks.sites[-1]
                changes = dict(source_value_id=0) if fault == 'source' else dict(scope=None)
                bad = replace(site, requirement=replace(site.requirement, **changes))
                kw['keyswitches'] = replace(ks, sites=(*ks.sites[:-1], bad))
            elif fault == 'signature':
                decl = module.body.operations[0]
                decl.attributes['hefra.bootstrap_target'] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), 1)
            else:
                bindings = kw['bootstrap_profile']
                plan, = bindings.plans
                region, = plan.regions
                changed = replace(region, **{fault: region.reference})
                kw['bootstrap_profile'] = replace(bindings, plans=(replace(plan, regions=(changed,)),))
        return verify(module, *args, **kw)

    monkeypatch.setattr(native, 'verify_fhe_crypto_contract', corrupt)
    with pytest.raises(Stage1Error, match='KeySwitch|C2S|bootstrap planned signature'):
        _compile(tmp_path/'bad')
    assert gates == [False] and not (tmp_path/'bad').exists()


def _ordinary(root, **options):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import BootstrapProfile, Profile, compile_stage1

    @fhe_func(logN=3, input_types={'x': '!fhe.ct<ctx=@ctx0, keyset=@alice, level=0, ncomp=2>'},
              input_bounds={'x': [0., .5]})
    def graph(x):
        y = fhe.bootstrap(x, target_level=2)
        return y, -y, y+.25

    return compile_stage1(graph, root, context=_context(toy_context(8)), profile=Profile(bottom_scale=SCALE),
                          bootstrap_profile=BootstrapProfile(4), **options)


@pytest.mark.parametrize('fault', ['unchanged', 'extra_pass', 'reparse', 'replace', 'operand', 'raw', 'mutable',
                                   'signed_zero', 'profile', 'registry'])
def test_only_the_live_unchanged_request_qualifies(tmp_path, monkeypatch, gates, fault):
    from hefra.mlir import ir
    from hefra.stage1 import NumericWarning, RecipeRegistry, Stage1Error, native
    from hefra.stage1._native_c2s_plan import snapshot
    verify = native.verify_fhe_crypto_contract

    class Checked(Exception):
        pass

    def change(module, ctx, profile, **kw):
        if not kw.get('warn', True):
            return verify(module, ctx, profile, **kw)
        block = module.body.operations[-1].regions[0].blocks[0]
        if fault == 'reparse':
            module = ir.Module.parse(snapshot(module))
        elif fault == 'replace':
            before = snapshot(module)
            raw = block.operations[2].operation
            clone = ir.Operation.create('fhe.const_raw', results=[raw.result.type], attributes=dict(raw.attributes.items()),
                                        loc=raw.location, ip=ir.InsertionPoint(raw))
            raw.result.replace_all_uses_with(clone.result)
            raw.erase()
            assert snapshot(module) == before
        elif fault == 'operand':  # after the last bootstrap: origins alone cannot see this
            block.operations[-2].operands[0] = block.operations[1].result
        elif fault in ('raw', 'mutable'):
            raw = kw['raw_sources']
            key, = raw
            raw[key] = bytes(len(raw[key])) if fault == 'raw' else bytearray(raw[key])
        elif fault == 'signed_zero':
            kw['input_bounds'][0][0] = -0.
        elif fault == 'profile':
            profile = replace(profile, E_max=.125)
        elif fault == 'registry':
            kw['recipes'] = RecipeRegistry()
        verify(module, ctx, profile, **kw)
        raise Checked  # never serialize a deliberately altered test request

    monkeypatch.setattr(native, 'verify_fhe_crypto_contract', change)
    if fault == 'raw':
        with pytest.raises(Stage1Error, match='constant content mismatch'):
            _ordinary(tmp_path/'bad')
    else:
        with pytest.warns(NumericWarning), pytest.raises(Checked):
            _ordinary(tmp_path/'checked', extra_passes=['canonicalize'] if fault == 'extra_pass' else ())
    assert gates == [False, fault == 'unchanged']
