"""Verifiable partitions on actual Stage 1 SSA. No model or frontend."""
from dataclasses import FrozenInstanceError, replace
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import time

import pytest

from hefra.cache import ContentStore
from test_s2c_real import _ctx
from test_stage1_b47_gates import B, D, _ct, _pair, _plan
from test_stage1_bootstrap_domain_diagnostics import CAUTION, PREFIX, _boot, _ops
from test_stage1_trusted_raw_intervals import _check_native, _report, _signed

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


@pytest.fixture(autouse=True)
def no_gate_fallback(monkeypatch):
    _check_native(monkeypatch)


def _block(module):
    block, = (fn.regions[0].blocks[0] for fn in module.body.operations if len(fn.regions[0].blocks))
    return block


def _gate(model, ctx, *, store=None):
    from hefra.stage1 import Profile, verify_fhe_crypto_contract
    from hefra.stage1._native_bootstrap_plan import BootstrapBindings, BootstrapTrial
    from hefra.stage1._native_bootstrap_strategy import BootstrapProposal, C2S_BASE
    template = 's2c_q43_real_k17' if ctx.N == 65536 else 's2c_signed512'
    proposal = BootstrapProposal(C2S_BASE, template, 1., '0'*64, input_level=3)
    trial = BootstrapTrial(proposal.contract(ctx), ())
    profile = Profile(drift_band=12., E_max=1.e-8)
    m, raw = _plan(model, ctx, profile=profile, bootstrap_profile=trial, allow_research=True)
    block = _block(m)
    bindings = BootstrapBindings(tuple(trial.plans))
    bindings = replace(bindings, input_digest=bindings.origins(block))

    def verify(bounds, *hints):
        return verify_fhe_crypto_contract(m, ctx, profile, input_bounds=bounds, raw_sources=raw, raw_store=store,
                                          bootstrap_profile=bindings, allow_research=True, warn=False,
                                          range_refinements=hints)
    return block, verify


def _polynomial(ctx, source):
    from hefra.dsl import fhe, fhe_func
    s = ctx.divisor(5)

    @fhe_func(logN=16, input_types=[_ct(5, s)])
    def graph(x):
        square = fhe.rescale_next(fhe.relin(fhe.square(x)))
        y = fhe.sub(fhe.mod_drop(x, 4), square)
        one = fhe.encode(fhe.const_raw('one', **source), scale=D*ctx.divisor(4)/s)
        return _boot(fhe.range_anchor(fhe.rescale_next(fhe.mul_plain(y, one)), 'y'))
    return graph


def _cases():
    return [(.75, {}, (-.5625, .75)), (1.5, {}, None),
            (1.5, dict(splits=tuple(i/8 for i in range(13))), (-.875, .375)),
            (1.5, dict(pieces=12), (-.875, .375)),
            (2., dict(pieces=12), None), (2., dict(pieces=1024), None)]


def _accepted(analysis, out, expected):
    b = analysis.bounds[out]
    assert (b.lo, b.hi) == expected and b.magnitude <= 1.
    assert analysis.conclusion == analysis.conditional_conclusion == 'Unknown'
    assert 'bootstrap accuracy is not certified' in analysis.diagnostic
    return _report(analysis)


def _rejected(invoke, upper):
    from hefra.stage1 import PlanningUnsat
    with pytest.raises(PlanningUnsat) as err:
        invoke()
    text = str(err.value)
    assert PREFIX + ' at site 0, input %' in text
    assert text.endswith('Required max_abs <= 1 (max_abs_input). ' + CAUTION)
    if upper == 1.5:
        assert 'interval=[-2.25, 1.5], max_abs=2.25.' in text
    else:
        assert float(re.search(r'max_abs=(.*?)\. Required', text)[1]) >= 2.
    return text


@pytest.mark.parametrize('kind', ['data', 'path'])
def test_q43p11_verify_controls(tmp_path, kind):
    from hefra.stage1 import RangeRefinement
    ctx = _ctx()
    unit = struct.pack('<d', 1.) * (ctx.N//2)
    path = tmp_path/'one.f64'
    path.write_bytes(unit)
    store = ContentStore(tmp_path/'raw') if kind == 'path' else None
    if store:
        store.put_bytes(unit)
    block, verify = _gate(_polynomial(ctx, {kind: path if store else unit}), ctx, store=store)
    path.unlink()  # authentication and replay must not depend on the source path
    out = _ops(block, 'func.call')[0].operands[0]
    reports = []
    for upper, spec, expected in _cases():
        hints = [RangeRefinement(block.arguments[0], out, **spec)] if spec else []

        def run():
            return verify({0: [0., upper]}, *hints)

        if expected:
            reports.append(_accepted(run(), out, expected))
        print('verify', kind, upper, spec, expected or _rejected(run, upper))
    assert reports[1] == reports[2]


def test_q43p11_compile_controls(tmp_path):
    # Register the genuine strategy in its own native extension profile.
    subprocess.run([sys.executable, str(Path(__file__).resolve()), str(tmp_path)], check=True)


def _compile_controls(tmp_path, patch):
    from hefra._build.build import build_native
    build_native(extensions='benchmarks/ckks_bootstrap')
    from hefra.bench.ckks_bootstrap import register_passes
    from hefra.stage1 import NumericWarning, Profile, RangeRefinement, native, verify_rns_artifact
    register_passes()
    _check_native(patch)
    ctx = _ctx()
    unit = struct.pack('<d', 1.) * (ctx.N//2)
    path = tmp_path/'one.f64'
    path.write_bytes(unit)
    original, gates = native.verify_fhe_crypto_contract, []

    def observe(module, *args, **kwargs):
        report = original(module, *args, **kwargs)
        out = _ops(_block(module), 'func.call')[0].operands[0]
        gates.append((kwargs.get('warn', True), _accepted(report, out, expected)))
        return report

    patch.setattr(native, 'verify_fhe_crypto_contract', observe)
    for upper, spec, expected in _cases():
        hints = [RangeRefinement('x', 'y', **spec)] if spec else None
        controls = []
        for source in (dict(data=unit), dict(path=path)):
            gates.clear()
            # Release the multi-GiB plaintext pack before the next compile.
            with tempfile.TemporaryDirectory(dir=tmp_path) as work:
                root = Path(work)/'model.s1'

                def build():
                    return native.compile_stage1(_polynomial(ctx, source), root, context=ctx, allow_research=True,
                                                 profile=Profile(drift_band=12., E_max=1.e-8),
                                                 input_bounds={0: [0., upper]}, range_refinements=hints,
                                                 bootstrap_passes=['bench-ckks-bootstrap-s2c-real{k=17}'])

                if expected is None:
                    controls.append(_rejected(build, upper))
                    assert not root.exists()
                else:
                    with pytest.warns(NumericWarning, match='bootstrap accuracy is not certified'):
                        build()
                    art = verify_rns_artifact(root, allow_research=True)
                    assert art.manifest['numerical_status'] == art.manifest['conditional_status'] == 'Unknown'
                    assert art.manifest['bootstrap']['plans'][0]['proposal']['template'] == 's2c_q43_real_k17'
                    assert [warn for warn, _ in gates] == [False, True]
                    assert gates[0][1] == gates[1][1]
                    controls.append(gates[0][1])
                print('compile', next(iter(source)), upper, spec, expected or controls[-1], flush=True)
        assert controls[0] == controls[1]


@pytest.mark.parametrize('pieces', [16384, 131072])
def test_degree_128_composition(pieces, monkeypatch):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import PlanningUnsat, RangeRefinement, _cpp_stage1 as cpp
    ctx = _ctx()

    @fhe_func(logN=16, input_types=[_ct(18, B)])
    def graph(x):
        # Seven compositions of z-z²: [0,1] -> [0,1/4] -> ... ⊆ [0,1/4].
        for level in range(18, 4, -2):
            square = _pair(x, None, ctx.basis_at_level[level], B)
            x = fhe.mod_drop(x, level-2) - square
        return _boot(fhe.rescale_next(fhe.mul_plain(x, fhe.encode(1., scale=D*ctx.divisor(4)/B))))

    block, verify = _gate(graph, ctx)
    out = _ops(block, 'func.call')[0].operands[0]
    with pytest.raises(PlanningUnsat, match=PREFIX) as err:
        verify({0: [0., 1.]})
    ordinary = float(re.search(r'max_abs=(.*?)\. Required', str(err.value))[1])
    assert ordinary > 1.e10
    h = RangeRefinement(block.arguments[0], out, pieces=pieces)
    original, durations = cpp.run, []

    def measure(phase, module, control, *args):
        before = time.perf_counter()
        report = original(phase, module, control, *args)
        if control.startswith(b'HFA1') and b'"ranges":' in control:
            durations.append((time.perf_counter() - before)*1000)
        return report

    monkeypatch.setattr(cpp, 'run', measure)
    start = time.perf_counter()
    a = verify({0: [0., 1.]}, h)
    elapsed = time.perf_counter() - start
    b = a.bounds[out]
    assert b.lo <= 0. < b.hi and b.magnitude <= .8 and a.conclusion == 'Unknown'
    assert len(durations) == int(cpp.backend() != 'python')
    native_ms = f'{durations[0]:.3f}' if durations else 'n/a'
    print(f'composition degree=128 pieces={pieces} ordinary={ordinary} interval=[{b.lo}, {b.hi}] '
          f'status={a.conclusion} gate_s={elapsed:.6f} hfa1_ms={native_ms}', flush=True)


@pytest.mark.parametrize('spec', [
    {}, dict(splits=(0., 1.), pieces=2), dict(splits=()), dict(splits=(0.,)), dict(splits=[0., 1.]),
    dict(splits=(0., .5, .5, 1.)), dict(splits=(0., 1., .5)), dict(splits=(0., math.inf)),
    dict(splits=(math.nan, 1.)), dict(splits=(-math.inf, 1.)), dict(splits=(False, 1.)),
    dict(splits=(0., '1')), dict(pieces=True), dict(pieces=2.), dict(pieces=-1), dict(pieces=1),
    dict(pieces=262145),
])
def test_invalid_partition(spec):
    from hefra.stage1 import RangeRefinement, Stage1Error
    with pytest.raises(Stage1Error):
        RangeRefinement('x', 'y', **spec)


def test_entry_validation_and_budget(tmp_path):
    from hefra.dsl import fhe_func
    from hefra.stage1 import Planning, RangeRefinement, Stage1Error, compile_stage1, verify_fhe_crypto_contract
    ctx = _signed()

    @fhe_func(logN=9, input_types=[_ct(3, D)])
    def model(x):
        return -x

    h = RangeRefinement('x', 'y', pieces=262144)
    with pytest.raises(FrozenInstanceError):
        h.pieces = 2
    with pytest.raises(Stage1Error, match='endpoints'):
        RangeRefinement('x', 'y', splits=tuple(range(262146)))
    with pytest.raises(Stage1Error, match='SSA values'):
        RangeRefinement('x', lambda: None, pieces=2)
    for hints in ((h, h, h), (object(),), {h}, (dict(output=(-1., 1.)),)):
        with pytest.raises(Stage1Error):
            compile_stage1(model, tmp_path/'bad', context=ctx, range_refinements=hints)
    with pytest.raises(Stage1Error, match='planned artifacts do not support range'):
        compile_stage1(model, tmp_path/'bad', context=ctx, range_refinements=(h,), preserve_fhe=True)
    with pytest.raises(Stage1Error, match='research opt-in'):
        compile_stage1(model, tmp_path/'bad', context=ctx, range_refinements=(h,), planning=Planning(passes=['cse']))
    assert not (tmp_path/'bad').exists()
    m, _ = _plan(model, ctx)
    block = _block(m)
    edge = RangeRefinement(block.arguments[0], block.operations[-1].operands[0], pieces=262144)
    with pytest.raises(Stage1Error, match='524288'):
        verify_fhe_crypto_contract(m, ctx, range_refinements=(edge, edge, edge))
    object.__setattr__(edge, 'pieces', True)
    with pytest.raises(Stage1Error, match='pieces'):
        verify_fhe_crypto_contract(m, ctx, range_refinements=(edge,))


def _failure(verify, bounds, *hints):
    from hefra.stage1 import PlanningUnsat
    with pytest.raises(PlanningUnsat, match=PREFIX) as err:
        verify(bounds, *hints)
    return str(err.value)


def test_native_control_revalidates_partitions(monkeypatch):
    from hefra.cache import canonical_json
    from hefra.dsl import fhe_func
    from hefra.stage1 import (DEFAULT_CUSTOM_CALLS, DEFAULT_RECIPES, Profile,
                              RangeRefinement, Stage1Error, _cpp_stage1 as cpp)
    ctx = _signed()

    @fhe_func(logN=9, input_types=[_ct(3, D)])
    def graph(x):
        return x - -(-x)

    m, raw = _plan(graph, ctx)
    block = _block(m)
    out = block.operations[-1].operands[0]
    original, controls = cpp.run, []

    def observe(phase, module, request, *args):
        if request.startswith(b'HFA1'):
            controls.append(json.loads(request[4:]))
        return original(phase, module, request, *args)

    monkeypatch.setattr(cpp, 'run', observe)
    h = RangeRefinement(block.arguments[0], out, pieces=12)
    for hints in ((), (h,)):
        cpp.analyze(m, ctx, Profile(), DEFAULT_CUSTOM_CALLS, False, DEFAULT_RECIPES, None,
                    raw, input_bounds={0: [0., 1.5]}, range_refinements=hints)
    plain, active = controls
    assert 'ranges' not in plain and active == plain | {'ranges': [[3, 0, 12, []]]}
    for rows in ([[3, 0, 0, []]], [[3, 0, True, []]], [[3, 0, 1, []]], [[3, 0, 262145, []]],
                 [[3, 0, 262144, []]]*3, [[3, 0, 2, [0, 1]]], [[3, 0, 0, [1, 1]]],
                 [[3, 0, 0, [1, 0]]], [[3, 0, 0, [0, cpp._bits(math.inf)]]]):
        with pytest.raises(Stage1Error, match='invalid Stage 1 analysis control'):
            original('analyze', m, b'HFA1' + canonical_json(plain | {'ranges': rows}))


def test_coverage_real_interval_and_edge_identity():
    from hefra.dsl import fhe_func
    from hefra.stage1 import RangeRefinement

    @fhe_func(logN=9, input_types=[_ct(3, D)])
    def graph(x):
        return _boot(x - -(-x))

    block, verify = _gate(graph, _signed())
    other, _ = _gate(graph, _signed())
    x, y = block.arguments[0], _ops(block, 'func.call')[0].operands[0]
    bounds = {0: [0., 1.5]}
    expected = _failure(verify, bounds)
    assert 'interval=[-1.5, 1.5]' in expected
    for bad in (RangeRefinement(x, y, splits=(math.ulp(0.), .75, 1.5)),
                RangeRefinement(x, y, splits=(0., .75, math.nextafter(1.5, 0.))),
                RangeRefinement(y, x, pieces=12), RangeRefinement(y, y, pieces=12),
                RangeRefinement(other.arguments[0], y, pieces=12),
                RangeRefinement(x, _ops(other, 'func.call')[0].operands[0], pieces=12)):
        assert _failure(verify, bounds, bad) == expected
    h = RangeRefinement(x, y, splits=(-2., -1., .5, 1., 3.))
    _accepted(verify(bounds, h), y, (-.5, .5))
    disk = {0: {'max_abs_bound': 1.5}}
    assert _failure(verify, disk, h) == _failure(verify, disk)


def test_phase_decline_cannot_grant_an_oracle_only_refinement(monkeypatch):
    from hefra.dsl import fhe_func
    from hefra.stage1 import RangeRefinement, _cpp_stage1 as cpp

    @fhe_func(logN=9, input_types=[_ct(3, D)])
    def graph(x):
        return x - -(-x)

    block, verify = _ordinary(graph)
    y = block.operations[-1].operands[0]
    h = RangeRefinement(block.arguments[0], y, pieces=12)
    domain = [0., 1.5]
    original = verify(domain)
    assert verify(domain, h).bounds[y].magnitude == .125
    if cpp.backend() != 'python':
        # Simulate a whole-phase UNSUPPORTED, separate from the real native
        # calls above, which are guarded by no_gate_fallback.
        with monkeypatch.context() as patch:
            patch.setattr(cpp, 'analyze', lambda *args, **kw: None)
            with pytest.warns(RuntimeWarning, match='without range refinements'):
                assert _report(verify(domain, h)) == _report(original)


@pytest.mark.parametrize('op', ['rotate', 'conjugate', 'external', 'raw', 'unbounded', 'call'])
def test_untrusted_cones_retain_original_rejection(tmp_path, op):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import RangeRefinement
    path = tmp_path/'untrusted.f64'
    path.write_bytes(struct.pack('<d', .25)*256)

    @fhe_func(logN=9, input_types=[_ct(3, D)]*2)
    def graph(x, z):
        if op == 'call':
            u = fhe.mod_drop(_boot(x), 3)
            d = u - -(-u)
            return _boot(d+d)
        if op == 'unbounded':
            x = x + fhe.const_raw('raw', path=path)
        d = x - -(-x)
        if op == 'rotate':
            d = fhe.rotate(d, 1)
        elif op == 'conjugate':
            d = fhe.conjugate(d)
        elif op == 'external':
            d = d + (z-z)
        elif op == 'raw':
            u = x + fhe.const_raw('raw', path=path)
            d = d + (u-u)  # even an exact cancellation must check all ancestors
        return _boot(d)

    block, verify = _gate(graph, _signed())
    x = _ops(block, 'fhe.add_plain')[0].result if op == 'unbounded' else block.arguments[0]
    calls = _ops(block, 'func.call')
    y = calls[-1].operands[0]
    bounds = {0: [0., .75 if op == 'call' else 1.5], 1: [-1., 1.]}
    expected = _failure(verify, bounds)
    assert _failure(verify, bounds, RangeRefinement(x, y, pieces=12)) == expected
    if op == 'unbounded':
        assert 'unknown/unbounded' in expected
    if op == 'call':
        assert 'site 1' in expected
        a = verify(bounds, RangeRefinement(calls[0].result, y, pieces=12))
        assert a.bounds[y].magnitude <= .125 and a.conclusion == 'Unknown'


def _ordinary(model, ctx=None):
    from hefra.stage1 import Profile, verify_fhe_crypto_contract
    ctx = _signed() if ctx is None else ctx
    profile = Profile(drift_band=12.)
    m, raw = _plan(model, ctx, profile=profile)

    def verify(domain, *hints):
        return verify_fhe_crypto_contract(m, ctx, profile, raw_sources=raw, warn=False,
                                          input_bounds={0: domain}, range_refinements=hints)
    return _block(m), verify


def test_internal_wrap_is_still_proven_broken():
    from hefra.dsl import fhe_func
    from hefra.stage1 import RangeRefinement, Stage1Error

    @fhe_func(logN=9, input_types=[_ct(3, D)])
    def graph(x):
        v = (x-x) + 2.**200
        return v-v

    block, verify = _ordinary(graph)
    y = block.operations[-1].operands[0]
    h = RangeRefinement(block.arguments[0], y, pieces=12)
    errors = []
    for hints in ((), (h,)):
        with pytest.raises(Stage1Error, match=r'Unsafe \(Proven Broken\).*exact coefficient') as err:
            verify([0., 1.5], *hints)
        errors.append(str(err.value))
    assert errors[0] == errors[1]


def test_error_coefficients_and_overflow_are_not_erased():
    from hefra.dsl import fhe_func
    from hefra.stage1 import RangeRefinement

    @fhe_func(logN=9, input_types=[_ct(3, D)])
    def graph(x):
        w = x+x
        return (x - -(-x)) + (w-w), (x-x) + .5

    block, verify = _ordinary(graph)
    x = block.arguments[0]
    y, z = block.operations[-1].operands
    hints = (RangeRefinement(x, y, pieces=12), RangeRefinement(x, z, pieces=12))
    base, tight = verify([0., 1.5]), verify([0., 1.5], *hints)
    assert base.bounds[y].magnitude == 1.5 and tight.bounds[y].magnitude == .125
    assert tight.bounds[z].coeffs[0] == D/2
    for v, b in base.bounds.items():
        assert (b.error, b.coeffs) == (tight.bounds[v].error, tight.bounds[v].coeffs)
    # w overflows in only the last pieces. Its later cancellation does not
    # authorize accepting a partial hull, even though y is finite.
    domain = [8.e307, 1.e308]
    assert _report(verify(domain, *hints)) == _report(verify(domain))


def test_compact_padding_slot_clamp_and_shared_sibling():
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import RangeRefinement

    @fhe_func(logN=9, input_types=[_ct(4, D)])
    def graph(x):
        y = x - -(-x) + [4.]
        cut = fhe.mod_drop(y, 3)
        return cut, cut - [2.], y - [2.]

    block, verify = _ordinary(graph)
    cut, after, sibling = block.operations[-1].operands
    h = RangeRefinement(block.arguments[0], cut, pieces=12)
    old = verify([0., 1.5])
    a = verify([0., 1.5], h)
    assert (a.bounds[cut].lo, a.bounds[cut].hi) == (-.125, 4.125)
    assert -.126 < a.bounds[after].lo <= -.125 and 2.125 <= a.bounds[after].hi < 2.126
    assert a.bounds[sibling] == old.bounds[sibling] and a.bounds[sibling].hi >= 3.5


def test_cache_keys_planning_and_gate1b_erase_anchors(tmp_path, monkeypatch):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Planning, RangeRefinement, native, verify_rns_artifact
    ctx = _signed()

    @fhe_func(logN=9, input_types=[_ct(4, D)])
    def graph(x):
        y = fhe.range_anchor(fhe.region(lambda t: t - -(-t), x), 'y')
        return y, fhe.range_anchor(-y, 'z')

    original, seen = native.convert_fhe_to_rns, []

    def record(m, context, analysis, **kwargs):
        assert 'hefra.range_anchor' not in str(m)
        seen.append(tuple(analysis.bounds[v].magnitude for v in _block(m).operations[-1].operands))
        return original(m, context, analysis, **kwargs)

    monkeypatch.setattr(native, 'convert_fhe_to_rns', record)
    h = RangeRefinement('x', 'y', pieces=12)
    other = replace(h, output='z')
    explicit = RangeRefinement('x', 'y', splits=(0., .75, 1.5))
    keys = []

    def build(hints, *, source=graph, **kwargs):
        root = tmp_path/f'out{len(keys)}'
        a = native.compile_stage1(source, root, context=ctx, cache_dir=tmp_path/'cache',
                                  input_bounds={0: [0., 1.5]}, range_refinements=hints, **kwargs)
        art = verify_rns_artifact(root, allow_research=kwargs.get('allow_research', False))
        assert art.module.operation.verify() and 'hefra.range_anchor' not in str(art.module)
        keys.append(a.manifest['cache_key'])
        return a.cache_hit

    assert not build(None) and build(())
    assert not build([h]) and not build([replace(h, pieces=6)]) and not build([other])
    assert not build([explicit]) and build([replace(explicit, splits=(-0., .75, 1.5))])
    assert not build([h, other]) and build([other, h])
    assert len(set(keys)) == 6
    assert [v[0] for v in seen] == [1.5, .125, .25, 1.5, .75, .125]
    assert not build([h], planning=Planning(passes=('cse',)), extra_passes=['cse'], allow_research=True)
    assert seen[-1] == (.125, .125)
    m, raw = graph.trace()
    b = _block(m)
    direct = RangeRefinement(b.arguments[0], b.operations[-1].operands[0], pieces=12)
    assert not build([direct], source=(m, raw))
    assert seen[-1] == (.125, .125) and 'hefra.range_anchor' not in str(m)


def test_implicit_management_preserves_the_selected_cut(tmp_path, monkeypatch):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Profile, RangeRefinement, native
    ctx = _signed()
    s = math.nextafter(ctx.divisor(5), math.inf)

    @fhe_func(logN=9, input_types=[_ct(5, s)], input_bounds={'x': [0., 1.5]})
    def graph(x):
        u = fhe.range_anchor(-(-x), 'u')
        return fhe.range_anchor(u - fhe.square(u), 'v')

    original = native.convert_fhe_to_rns

    def inspect(m, context, analysis, **kwargs):
        block = _block(m)
        for name in ('mod_drop', 'relin', 'rescale_next', 'reinterpret_scale'):
            assert _ops(block, 'fhe.' + name)
        y = analysis.bounds[block.operations[-1].operands[0]]
        assert (y.lo, y.hi) == (-.875, .375)
        return original(m, context, analysis, **kwargs)

    monkeypatch.setattr(native, 'convert_fhe_to_rns', inspect)
    art = native.compile_stage1(graph, tmp_path/'auto', context=ctx, profile=Profile(drift_band=12.),
                                range_refinements=[RangeRefinement('u', 'v', pieces=12)])
    assert 'hefra.range_anchor' not in str(art.module)


@pytest.mark.parametrize('change', [False, True])
def test_e1_replays_only_identical_partitions(tmp_path, monkeypatch, change):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import (BootstrapProfile, NumericWarning, PlanningUnsat, Profile,
                              RangeRefinement, _cpp_stage1 as cpp, native)
    from test_bootstrap_native import _context
    from test_bootstrap_oracle import SCALE, toy_context

    @fhe_func(logN=3, input_types=[_ct(0, SCALE)], input_bounds={'x': [0., 1.5]})
    def graph(x):
        return fhe.bootstrap(fhe.range_anchor(x - -(-x), 'y'), target_level=2)

    monkeypatch.delenv('HEFRA_E1_REUSE', raising=False)
    original, run, requests = native.verify_fhe_crypto_contract, cpp.run, []

    def observe(phase, module, control, *args):
        if control.startswith(b'HFA1'):
            request = json.loads(control[4:])
            if request['sites']:
                assert len(request['ranges']) == 1
                requests.append(request['hard'])
        return run(phase, module, control, *args)

    def final(*args, **kwargs):
        if change and kwargs.get('warn', True):
            h, = kwargs['range_refinements']
            kwargs['range_refinements'] = [replace(h, pieces=None, splits=(0., 1.5))]
        return original(*args, **kwargs)

    monkeypatch.setattr(cpp, 'run', observe)
    monkeypatch.setattr(native, 'verify_fhe_crypto_contract', final)

    def build():
        return native.compile_stage1(graph, tmp_path/'s1', context=_context(toy_context(8)),
                                     profile=Profile(bottom_scale=SCALE), bootstrap_profile=BootstrapProfile(4),
                                     range_refinements=(RangeRefinement('x', 'y', pieces=12),))

    if change:
        with pytest.raises(PlanningUnsat, match=PREFIX):
            build()
        assert not (tmp_path/'s1').exists()
    else:
        with pytest.warns(NumericWarning, match='bootstrap'):
            assert build().manifest['numerical_status'] == 'Unknown'
    assert requests == ([] if cpp.backend() == 'python' else [False, not change])


def test_recipe_reference_and_domain_stay_authoritative():
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import (RangeRefinement, Recipe, RecipeRegistry, RecipeStep, Stage1Error,
                              fhe_expand_and_inline, fhe_level_and_scale_plan, verify_fhe_crypto_contract)
    recipe = Recipe('hefra.exp@1', 'test.affine@1', (-.5, .5), .25,
                    (RecipeStep('poly_eval', (0,), ('monomial', (1., 1.))),), 'Taylor remainder < 1/4')
    recipes, ctx = RecipeRegistry((recipe,)), _signed()

    @fhe_func(logN=9, input_types=[_ct(4, D)])
    def graph(x):
        y = fhe.exp(x, profile=recipe.profile)
        return y, y - -(-y)

    m, raw = graph.trace()
    fhe_expand_and_inline(m, ctx, raw_sources=raw, recipes=recipes)
    fhe_level_and_scale_plan(m, ctx, raw_sources=raw)
    b = _block(m)
    x, (y, z) = b.arguments[0], b.operations[-1].operands
    hints = (RangeRefinement(x, y, pieces=12), RangeRefinement(x, z, pieces=12))

    def verify(domain, refinements):
        return verify_fhe_crypto_contract(m, ctx, raw_sources=raw, recipes=recipes, warn=False,
                                          input_bounds={0: domain}, range_refinements=refinements)

    assert _report(verify(recipe.domain, hints)) == _report(verify(recipe.domain, None))
    with pytest.raises(Stage1Error, match='nonlinear domain violation'):
        verify([-1., 1.], hints)


def test_rounding_matches_independent_piece_walks():
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import RangeRefinement
    from hefra.stage1._cpp_stage1 import _bits
    s = _signed().divisor(5)

    @fhe_func(logN=9, input_types=[_ct(5, s)])
    def graph(x):
        a = fhe.reinterpret_scale(x, math.nextafter(s, math.inf))
        y = fhe.rescale_next(fhe.relin(fhe.mul(a, -a)))
        z = fhe.rescale_next(fhe.relin(fhe.square(x)))
        return y+z, y - (-z + .1), (y + .3) - (-z + .3)

    block, verify = _ordinary(graph)
    outs = block.operations[-1].operands
    for points in ((-.875, -.57, -.11, 0., .2, .7), (-1.e-150, -1.e-160, 1.e-162, 1.e-155),
                   (-math.ulp(0.), 0., math.ulp(0.))):
        domain = (points[0], points[-1])
        full = verify(domain)
        parts = [verify(pair) for pair in zip(points, points[1:])]
        hints = [RangeRefinement(block.arguments[0], v, splits=points) for v in outs]
        tight = verify(domain, *hints)
        for v in outs:
            b = full.bounds[v]
            expected = replace(b, lo=max(b.lo, min(p.bounds[v].lo for p in parts)),
                               hi=min(b.hi, max(p.bounds[v].hi for p in parts)))
            actual = tight.bounds[v]
            assert (_bits(actual.lo), _bits(actual.hi)) == (_bits(expected.lo), _bits(expected.hi))
            assert actual == expected


def test_pieces_cover_extreme_and_adjacent_endpoints():
    from hefra.dsl import fhe_func
    from hefra.stage1 import RangeRefinement
    from hefra.stage1._range_refinement import _segments

    @fhe_func(logN=9, input_types=[_ct(3, D)])
    def graph(x):
        return x - -(-x)

    b, verify = _ordinary(graph)
    x, y = b.arguments[0], b.operations[-1].operands[0]
    h = RangeRefinement(x, y, pieces=13)
    for lo, hi in ((-1.7e308, 1.65e308), (1.e308, 1.7e308), (.3, math.nextafter(.3, 1.)), (.5, .5),
                   (-math.ulp(0.), math.ulp(0.)), (-0., .75), (-.67, .31)):
        pieces = list(_segments(h, lo, hi))
        assert len(pieces) == h.pieces and pieces[0][0] == lo and pieces[-1][1] == hi
        assert all(lo <= a <= b <= hi for a, b in pieces)
        assert all(a[1] == b[0] for a, b in zip(pieces, pieces[1:]))
        bound = verify((lo, hi), h).bounds[y]
        assert math.isfinite(bound.magnitude) and bound.lo <= 0. <= bound.hi
        assert bound.magnitude == max(right-left for left, right in pieces)


if __name__ == '__main__':
    with pytest.MonkeyPatch.context() as patch:
        _compile_controls(Path(sys.argv[1]), patch)
