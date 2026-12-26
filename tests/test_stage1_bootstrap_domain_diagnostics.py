"""Gate 1A reference-domain failures on real planned SSA, without a model frontend."""
from dataclasses import replace
import math
import os
import struct

import pytest

from test_s2c_real import _ctx
from test_stage1_b47_gates import D, _ct, _plan

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')

PREFIX = 'UNSAT: bootstrap input outside reference domain'
CAUTION = 'A conservative upper bound above the limit does not prove an actual input is out of domain.'
NO_DATA = 'no inline data (path=, external or missing source).'


@pytest.fixture(autouse=True)
def no_gate_fallback(monkeypatch):
    from hefra.stage1 import _cpp_stage1 as cpp
    analyze = cpp.analyze

    def checked(*args, **kwargs):
        result = analyze(*args, **kwargs)
        assert result is not None, 'unexpected Gate 1A fallback to Python'
        return result

    monkeypatch.setattr(cpp, 'analyze', checked)


def _boot(x):
    from hefra.dsl import fhe
    return fhe.bootstrap(x, target_level=21, real_projection=True)


def _gate(model, *, q43=False, limit=1., **options):
    from hefra.stage1 import Profile, verify_fhe_crypto_contract
    from hefra.stage1._native_bootstrap_plan import BootstrapBindings, BootstrapTrial
    from hefra.stage1._native_bootstrap_strategy import BootstrapProposal, C2S_BASE
    ctx = _ctx() if q43 else replace(_ctx(), N=512, security_profile='test-only-ternary')
    template = 's2c_q43_real_k17' if q43 else 's2c_signed512'
    proposal = BootstrapProposal(C2S_BASE, template, limit, '0'*64, input_level=3)
    trial = BootstrapTrial(proposal.contract(ctx), ())
    profile = Profile(drift_band=12., E_max=1.e-8)
    module, raw = _plan(model, ctx, profile=profile, bootstrap_profile=trial, allow_research=True, **options)
    block, = (f.regions[0].blocks[0] for f in module.body.operations if len(f.regions[0].blocks))
    bindings = BootstrapBindings(tuple(trial.plans))
    bindings = replace(bindings, input_digest=bindings.origins(block))

    def verify(bounds=None):
        return verify_fhe_crypto_contract(module, ctx, profile, input_bounds=bounds, raw_sources=raw,
                                          bootstrap_profile=bindings, allow_research=True, warn=False, **options)

    return block, verify


def _ops(block, name):
    return [v.operation for v in block.operations if v.operation.name == name]


def _reject(block, verify, bounds, *, site=0, limit='1'):
    from hefra._native.compiler_abi import CompilerNativeError
    from hefra.stage1 import PlanningUnsat, _cpp_stage1 as cpp
    with pytest.raises(PlanningUnsat) as err:
        verify(bounds)
    if cpp.backend() != 'python':
        assert isinstance(err.value.__cause__, CompilerNativeError)
    value = _ops(block, 'func.call')[site].operands[0]
    prefix = f'{PREFIX} at site {site}, input {value.get_name()}: '
    message = str(err.value)
    print(message)
    assert message.startswith(prefix)
    detail, explanation = message[len(prefix):].split(f'. Required max_abs <= {limit} (max_abs_input). ')
    return detail, explanation


def _unknown(root, reason):
    return ('max_abs=unknown/unbounded',
            f'First loss of a finite bound at {root.result.get_name()} ({root.name}): {reason}')


@pytest.mark.parametrize('source,upper,expected', [
    ('path', .75, 'unknown'),
    ('data', .75, 'accepted'),
    ('data', 1.5, 'interval=[-2.25, 1.5], max_abs=2.25'),
    ('data', 2., 'interval=[-4, 2], max_abs=4'),
])
def test_q43p11_x_minus_square(tmp_path, source, upper, expected):
    from hefra.dsl import fhe, fhe_func
    ctx = _ctx()
    s = ctx.divisor(5)
    unit = struct.pack('<d', 1.) * (ctx.N//2)
    if source == 'path':
        path = tmp_path/'unit.f64'
        path.write_bytes(unit)

    @fhe_func(logN=16, input_types=[_ct(5, s)])
    def graph(x):
        square = fhe.rescale_next(fhe.relin(fhe.square(x)))
        y = fhe.sub(fhe.mod_drop(x, 4), square)
        raw = fhe.const_raw('unit', path=path) if source == 'path' else fhe.const_raw('unit', data=unit)
        one = fhe.encode(raw, scale=D*ctx.divisor(4)/s)
        return _boot(fhe.rescale_next(fhe.mul_plain(y, one)))

    block, verify = _gate(graph, q43=True)
    bounds = {0: [0., upper]}
    if expected == 'accepted':
        result = verify(bounds)
        assert result.conclusion == result.conditional_conclusion == 'Unknown'
        b = result.bounds[_ops(block, 'func.call')[0].operands[0]]
        assert (b.lo, b.hi) == (-.5625, .75)
    elif expected == 'unknown':
        raw, = _ops(block, 'fhe.const_raw')
        assert _reject(block, verify, bounds) == _unknown(raw, NO_DATA)
    else:
        assert _reject(block, verify, bounds) == (expected, CAUTION)


def test_second_site_uses_reference_bound_despite_uncertified_error():
    from hefra.dsl import fhe, fhe_func

    @fhe_func(logN=9, input_types=[_ct(3, D)])
    def twice(x):
        y = _boot(x)
        return _boot(fhe.mod_drop(y + y, 3))

    block, verify = _gate(twice)
    assert _reject(block, verify, {0: [0., .75]}, site=1) == ('interval=[0, 1.5], max_abs=1.5', CAUTION)


def test_first_loss_is_local_to_nonfinite_dependencies(tmp_path):
    from hefra.dsl import fhe, fhe_func

    def external(name, value):
        path = tmp_path/name
        path.write_bytes(struct.pack('<d', value)*256)
        return fhe.encode(fhe.const_raw(name, path=path))

    @fhe_func(logN=9, input_types=[_ct(3, D)])
    def branches(x):
        unrelated = x + external('unrelated', .125)
        masked = x + external('masked', .25)
        first = x + external('first', .5)
        last = x + external('last', .75)
        # A finite x-x cuts the dependency. DFS encounters the last loss first.
        return unrelated, _boot((masked - masked) + (first + last))

    block, verify = _gate(branches)
    _, _, first, _ = _ops(block, 'fhe.const_raw')
    assert _reject(block, verify, {0: .25}) == _unknown(first, NO_DATA)


@pytest.mark.parametrize('op', ['add', 'sub', 'mul', 'square', 'add_plain', 'sub_plain', 'mul_plain'])
def test_first_arithmetic_overflow(op):
    from hefra.dsl import fhe, fhe_func
    q = _ctx().divisor(4)
    port = (_ct(4, math.sqrt(D*q)) if op in ('mul', 'square') else
            _ct(4, D) if op == 'mul_plain' else _ct(3, D))

    @fhe_func(logN=9, input_types=[port, port])
    def overflow(x, y):
        if op in ('mul', 'square'):
            z = fhe.mul(x, y) if op == 'mul' else fhe.square(x)
            z = fhe.rescale_next(fhe.relin(z))
        elif op == 'mul_plain':
            z = fhe.rescale_next(fhe.mul_plain(x, fhe.encode(2., scale=q)))
        elif op in ('add_plain', 'sub_plain'):
            # Compact and nonuniform, so there is no exact coefficient witness.
            z = getattr(fhe, op)(x, fhe.encode([1.e308]))
        else:
            z = getattr(fhe, op)(x, y)
        return _boot(z)

    block, verify = _gate(overflow)
    source, = _ops(block, 'fhe.' + op)
    bounds = {0: 1.e308, 1: 1.e308}
    assert _reject(block, verify, bounds) == _unknown(source, 'floating-point overflow during interval propagation.')


def test_disk_real_and_binary64_formatting():
    from hefra.dsl import fhe_func

    @fhe_func(logN=9, input_types=[_ct(3, D)])
    def direct(x):
        return _boot(x)

    block, verify = _gate(direct, limit=.875)
    assert verify({0: .875}).conclusion == 'Unknown'
    for domain, expected in [
        ({'max_abs_bound': 1.25}, 'max_abs=1.25'),
        ([-0., 1.], 'interval=[0, 1], max_abs=1'),
        ([-math.ulp(0.), math.nextafter(1., math.inf)],
         'interval=[-4.9406564584124654e-324, 1.0000000000000002], max_abs=1.0000000000000002'),
        ([-1.e-5, 1.e20], 'interval=[-1.0000000000000001e-05, 1e+20], max_abs=1e+20'),
        (float.fromhex('0x1.fffffffffffffp+1023'), 'max_abs=1.7976931348623157e+308'),
    ]:
        assert _reject(block, verify, {0: domain}, limit='0.875') == (expected, CAUTION)


def test_argument_contract_and_internal_unbounded_root():
    from hefra.dsl import fhe_func
    from hefra.stage1 import Stage1Error
    from hefra.stage1._native_analysis import _UNBOUNDED, _bootstrap_domain_error
    from hefra.stage1._native_bootstrap import BootstrapProfile, BootstrapSite

    @fhe_func(logN=9, input_types=[_ct(3, D)]*2)
    def add(x, y):
        return _boot(x + y)

    block, verify = _gate(add)
    # A missing port uses the context's finite default. Explicit infinity is
    # rejected before the numeric walk, including by the native adapter.
    assert _reject(block, verify, None) == ('max_abs=2', CAUTION)
    with pytest.raises(Stage1Error, match='invalid input max_abs_bound'):
        verify({0: math.inf})

    # Exercise the otherwise unreachable state without relaxing the input ABI.
    call, = _ops(block, 'func.call')
    a, b = block.arguments
    env = dict.fromkeys([a, b, call.operands[0]], _UNBOUNDED)
    message = _bootstrap_domain_error(call, env, {call: BootstrapSite(BootstrapProfile(4), 2)})
    assert message.endswith(f'First loss of a finite bound at {a.get_name()} (block argument): '
                            'input bound undeclared or unbounded.')


def test_python_custom_call_without_certified_transfer(monkeypatch):
    # Opaque calls are deliberately Python-only in Gate 1A. Request that
    # backend explicitly, so the native/shadow cases never silently fall back.
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import CustomCall, CustomContract, CustomRegistry
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'python')
    contract = CustomContract('test.opaque@1')

    @fhe_func(logN=9, input_types=[_ct(3, D)])
    def graph(x):
        return _boot(fhe.custom_call(contract.semantic_id, x))

    block, verify = _gate(graph, custom_calls=CustomRegistry([CustomCall(contract, 'B')]))
    call, = _ops(block, 'fhe.custom_call')
    assert _reject(block, verify, {0: .5}) == _unknown(call, 'custom call lacks a certified numerical transfer.')
