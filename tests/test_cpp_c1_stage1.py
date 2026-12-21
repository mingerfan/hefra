"""C1 differential witnesses. Only small rings, including the public SIGNED512 fixture."""
from collections import defaultdict
from dataclasses import replace
from hashlib import file_digest, sha256
import math
import os
import struct
from time import perf_counter

import pytest

from test_region_c2s_lowering import build_signed
from test_s2c_real import _ctx
from test_stage1_b47_gates import _ct, _pairs, _plan, _small, _variant, D
from test_stage1_native import _block, _ops

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def _signed():
    return replace(_ctx(), N=512, security_profile='test-only-ternary')


def test_batch_control_and_limits(monkeypatch):
    from hefra import mlir
    from hefra._native.compiler_abi import (CompilerCapability, CompilerNativeError, CompilerStatus,
                                            CompilerUnsupportedError, compiler_capabilities)
    from hefra._native.compile_limits import CompileLimits
    from hefra.stage1 import _cpp_stage1 as cpp
    monkeypatch.delenv('HEFRA_COMPILER_BACKEND', raising=False)
    assert cpp.backend() == 'native'
    bits = CompilerCapability.STAGE1_ANALYZE | CompilerCapability.STAGE1_GATE1B
    assert compiler_capabilities() & bits == bits
    with mlir.create_context():
        module = mlir.ir.Module.parse('module {}')
        with pytest.raises(CompilerUnsupportedError):
            mlir._registration._s1_run_v1('analyze', module, b'old', [], CompileLimits(1, 4096))
        for phase, control in [('analyze', b'HFA1{}'), ('derive', b'[]'), ('replay', b'[1]')]:
            with pytest.raises(CompilerNativeError) as exc:
                mlir._registration._s1_run_v1(phase, module, control, [], CompileLimits(1, 4096))
            assert exc.value.status == CompilerStatus.INVALID_ARGUMENT
        assert module.operation.verify()


def _no_fallback(monkeypatch):
    from hefra.stage1 import _cpp_stage1 as cpp
    original = cpp.run
    phases = []

    def checked(phase, *args):
        phases.append(phase)
        result = original(phase, *args)
        assert result is not None, f'unexpected fallback from {phase}'
        return result

    monkeypatch.setattr(cpp, 'run', checked)
    return phases


def test_vector_and_scalar_rounding(monkeypatch):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Profile, verify_fhe_crypto_contract
    from hefra.stage1._cpp_stage1 import same_analysis
    ctx = _signed()
    tiny = math.ulp(0.)
    profile = Profile(drift_band=60.)

    @fhe_func(logN=9, input_types=[_ct(21, D), _ct(21, D)])
    def graph(x, y):
        # Distinct endpoints, short literals, true zero factors, subnormal
        # products, independent corners, cancellation and a crossing square.
        z = x + [0., -0., .25, .1, -.125, 1., -1., tiny, -tiny]
        u = fhe.rotate(z, -1)
        mask = fhe.encode([.25, .5, -.25, -.5, -0., 1., 2.**-53, .25, -.25], scale=ctx.divisor(21))
        return z, u, u-z, u+y, -z, fhe.square(z), fhe.mul(z, u), x-x, fhe.rescale_next(z*mask), x+y

    m, raw = _plan(graph, ctx)
    phases = _no_fallback(monkeypatch)
    for domain in ([0., 0.], [-1., .5], [-tiny, tiny], [1., 1.], [1.e308, 1.e308], 1.e308,
                   [.1, .3], 1., [-0., 0.], [tiny, tiny]):
        args = dict(raw_sources=raw, input_bounds={0: domain, 1: [2.**-53, 2.**-53]}, warn=False)
        monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'python')
        expected = verify_fhe_crypto_contract(m, ctx, profile, **args)
        monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
        actual = verify_fhe_crypto_contract(m, ctx, profile, **args)
        assert same_analysis(actual, expected)
        if domain == [1., 1.]:
            b = actual.bounds[_block(m).operations[-1].operands[-1]]
            assert b.lo == 1. and b.hi == math.nextafter(1., math.inf)
    assert phases == ['analyze']*10 and m.operation.verify()


def test_exact_unit_and_drift(monkeypatch):
    from hefra.mlir import ir
    from hefra.stage1 import PlanningUnsat, Stage1Error, verify_fhe_crypto_contract
    from hefra.stage1._native_mlir import ct_type, info
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'shadow')
    ctx = _small()
    m, raw = _plan(_pairs(ctx), ctx)
    phases = _no_fallback(monkeypatch)
    assert verify_fhe_crypto_contract(m, ctx, raw_sources=raw).conclusion == 'Verified'
    assert phases == ['analyze']
    with pytest.raises(Stage1Error, match='constant content mismatch'):
        verify_fhe_crypto_contract(m, ctx, raw_sources={k: bytes(len(v)) for k, v in raw.items()})
    with pytest.raises(PlanningUnsat, match='drift band'):
        verify_fhe_crypto_contract(m, ctx, raw_sources={k: bytearray(v) for k, v in raw.items()})
    for fault in ('not_one', 'compact', 'prod', 'rel', 'lift', 'second_use', 'square_input', 'bad_end'):
        bad, sources = _plan(_variant(ctx, fault), ctx)
        with pytest.raises(PlanningUnsat, match='drift band'):
            verify_fhe_crypto_contract(bad, ctx, raw_sources=sources)
    with m.context, ir.Location.unknown():
        mid = _ops(m, 'fhe.rescale_next')[0].results[0]
        mid.set_type(ct_type(level=3, scale=math.nextafter(info(mid.type)['scale'], math.inf)))
    with pytest.raises(Stage1Error, match='RN64 rescale quotient'):
        verify_fhe_crypto_contract(m, ctx, raw_sources=raw)


@pytest.mark.parametrize('level', [2, 37, 38])
def test_non_single_tail_cannot_claim_pair(monkeypatch, level):
    from hefra.stage1 import PlanningUnsat, verify_fhe_crypto_contract
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'shadow')
    ctx = _signed()
    m, raw = _plan(_variant(ctx, None, level), ctx)
    with pytest.raises(PlanningUnsat, match=f'drift band at level {level-1}'):
        verify_fhe_crypto_contract(m, ctx, raw_sources=raw)


@pytest.mark.parametrize('overlap', [False, True])
def test_signed_projected_slot_domain(monkeypatch, overlap):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import PlanningUnsat, Stage1Error, verify_fhe_crypto_contract
    from hefra.stage1._native_bootstrap_plan import BootstrapBindings, BootstrapTrial
    from hefra.stage1._native_bootstrap_strategy import BootstrapProposal, C2S_BASE
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'shadow')
    ctx = _signed()
    q = ctx.working_prime_universe
    trial = BootstrapTrial(BootstrapProposal(C2S_BASE, 's2c_signed512', 1., '0'*64, input_level=3).contract(ctx), ())

    @fhe_func(logN=9, input_types=[_ct(5, D)])
    def graph(x):
        # A left rotation sends slot 0 to 255. A wrong sign or accidental
        # scalarization changes whether the actual refresh is permitted.
        first = fhe.rotate(x * fhe.encode([.625], scale=q[7]), 1)
        second = x * fhe.encode([0.]*(255 if overlap else 1) + [.625], scale=q[7])
        z = fhe.mod_drop(fhe.rescale_next(first + second), 3)
        y = fhe.bootstrap(z, target_level=21, real_projection=True)
        return y, fhe.rescale_next(y * fhe.encode([0., 0., 1.], scale=q[23]))

    m, raw = _plan(graph, ctx, bootstrap_profile=trial, allow_research=True)
    block, = (f.regions[0].blocks[0] for f in m.body.operations if len(f.regions[0].blocks))
    bindings = BootstrapBindings(tuple(trial.plans))
    bindings = replace(bindings, input_digest=bindings.origins(block))
    options = dict(bootstrap_profile=bindings, warn=False, allow_research=True, raw_sources=raw)
    _no_fallback(monkeypatch)
    if overlap:
        with pytest.raises(PlanningUnsat, match='bootstrap input outside reference domain'):
            verify_fhe_crypto_contract(m, ctx, **options)
    else:
        for domain in (1., [-1., 1.]):
            a = verify_fhe_crypto_contract(m, ctx, input_bounds={0: domain}, **options)
            y, probe = (a.bounds[v] for v in block.operations[-1].operands)
            assert y.lo == -y.hi and .625 <= y.hi <= math.nextafter(.625, math.inf)
            assert probe.lo == probe.hi == 0. and y.error == probe.error == math.inf
            assert a.conclusion == a.conditional_conclusion == 'Unknown'
        with pytest.raises(Stage1Error, match='bootstrap plan input SSA changed'):
            verify_fhe_crypto_contract(m, ctx, **(options | {'bootstrap_profile': replace(bindings, input_digest='0'*64)}))


def test_last_use_pool_and_zero_reductions(monkeypatch):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import verify_fhe_crypto_contract
    ctx = _signed()
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'shadow')
    monkeypatch.setenv('HEFRA_COMPILE_MEMORY_MIB', '1')

    @fhe_func(logN=9, input_types=[_ct(21, D)])
    def chain(x):
        first = x + [.25, -.5]
        y = first
        for _ in range(320):
            y = fhe.rotate(y, -1)
        return first, y, y-first

    m, raw = _plan(chain, ctx)
    with monkeypatch.context() as patch:
        phases = _no_fallback(patch)
        a = verify_fhe_crypto_contract(m, ctx, input_bounds={0: [0., 0.]}, raw_sources=raw)
        assert len(a.bounds) > 320 and phases == ['analyze']

    @fhe_func(logN=9, input_types=[_ct(21, D)])
    def ambiguous(x):
        return x + [0., -0.] + ([0., -0.] + [1.]*254)

    m, raw = _plan(ambiguous, ctx)
    # On hosts where SIMD reduction order changes a tied zero's sign the
    # entire phase must use NumPy, not assume a left-to-right reduction.
    verify_fhe_crypto_contract(m, ctx, raw_sources=raw)


def test_live_vectors_exhaust_budget_without_fallback(monkeypatch):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import _native_analysis, verify_fhe_crypto_contract
    ctx = _signed()

    @fhe_func(logN=9, input_types=[_ct(21, D)])
    def fanout(x):
        first = x + [.25, -.5]
        return tuple(fhe.rotate(first, 1) for _ in range(320))

    m, raw = _plan(fanout, ctx)
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    monkeypatch.setenv('HEFRA_COMPILE_MEMORY_MIB', '1')
    monkeypatch.setattr(_native_analysis, '_walk', lambda *args: pytest.fail('retried after MEMORY_LIMIT'))
    with pytest.raises(MemoryError, match='Stage 1 working memory exhausted'):
        verify_fhe_crypto_contract(m, ctx, raw_sources=raw)
    assert m.operation.verify()
    monkeypatch.setenv('HEFRA_COMPILE_MEMORY_MIB', '8')
    assert verify_fhe_crypto_contract(m, ctx, raw_sources=raw).conclusion == 'Verified'


def test_resealed_wrong_basis_scale_and_same_typed_origin(tmp_path, monkeypatch):
    from copy import deepcopy
    from hefra.stage1 import Stage1Error, compile_stage1, verify_rns_artifact
    from test_keyswitch_plan import _model, _rebind
    from test_stage1_native import _catalog
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    a = compile_stage1(_model(), tmp_path/'original', context=_catalog()[0])
    for fault in ('basis', 'scale', 'source_level', 'source'):
        manifest = deepcopy(a.manifest)
        out = manifest['interface']['outputs'][0]
        if fault == 'basis':
            out['basis'].reverse()
        elif fault == 'scale':
            out['scale_bits'] = f"{int(out['scale_bits'], 16) ^ 1:016x}"
        elif fault == 'source_level':
            manifest['keyswitch']['sites'][-1]['requirement']['source_value_id'] = 0
        else:
            with a.module.context:
                _ops(a.module, 'rns.ct_unpack')[0].operation.operands[0] = _block(a.module).arguments[1]
        _rebind(a, manifest)
        errors = []
        for mode in ('python', 'shadow', 'native'):
            monkeypatch.setenv('HEFRA_COMPILER_BACKEND', mode)
            with pytest.raises(Stage1Error, match='Gate 1B') as exc:
                verify_rns_artifact(a.root)
            errors.append(str(exc.value))
        assert len(set(errors)) == 1
        expected = {'source': 'KeySwitch source SSA mismatch', 'source_level': 'KeySwitch plan mismatch'}
        assert expected.get(fault, 'manifest/program interface') in errors[0]


def test_corrupt_native_qp_producer_not_published(tmp_path, monkeypatch):
    # WideEncoder._encode_qp is only the Python producer. Inject at the
    # native batch boundary with a self-consistent, but noncanonical, digest.
    from hefra._native import offline
    from hefra.stage1 import NumericWarning, Stage1Error
    from test_region_c2s_lowering import _compile
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    run = offline.run_batch
    poisoned = []

    def corrupt(tasks, **kwargs):
        results = list(run(tasks, **kwargs))
        if tasks[0].p:
            assert kwargs['backend'] == 'native'
            data = results[0].data
            bad = data[:-1] + bytes([data[-1] ^ 1])
            results[0] = replace(results[0], data=bad, sha256=sha256(bad).hexdigest())
            poisoned.append(True)
        return tuple(results)

    monkeypatch.setattr(offline, 'run_batch', corrupt)
    with pytest.warns(NumericWarning), pytest.raises(Stage1Error, match='QP PT derivation'):
        _compile(tmp_path/'bad')
    assert poisoned and not (tmp_path/'bad').exists()


def test_constant_cache_matches_bits_and_lifetime(monkeypatch):
    from hefra.mlir import inspect_scope
    from hefra.stage1 import _native_bootstrap_plan as plan
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    original = plan._constants_python
    calls = []

    def count(literals):
        calls.append(1)
        return original(literals)

    monkeypatch.setattr(plan, '_constants_python', count)
    row = struct.pack('<dd', .5, -0.)*512
    with inspect_scope():
        first = plan._constants([row, 0.])
        assert plan._constants((bytes(bytearray(row)), 0.)) == first
        assert plan._constants((row, -0.)) != first
        assert plan._constants((row[:-1] + b'\x01', -0.)) != first
    assert len(calls) == 3
    with inspect_scope():
        assert plan._constants((row, 0.)) == first
    assert len(calls) == 4


def _files(root):
    def identity(path):
        with path.open('rb') as f:
            return path.stat().st_size, file_digest(f, 'sha256').hexdigest()
    return {p.relative_to(root).as_posix(): identity(p) for p in sorted(root.rglob('*')) if p.is_file()}


def test_signed512_d3_byte_parity_and_replay(tmp_path, monkeypatch):
    from hefra.stage1 import _native_artifact as artifact, native, Stage1Error
    from hefra.stage1 import _cpp_stage1 as cpp
    from hefra.stage1._native_c2s import verify_qp_store as qp_oracle
    from hefra.mlir import ir
    times = defaultdict(float)
    calls = defaultdict(int)

    def instrument(owner, attr):
        fn = getattr(owner, attr)

        def measured(*args, **kwargs):
            start = perf_counter()
            result = fn(*args, **kwargs)
            key = cpp.backend(), attr
            times[key] += perf_counter()-start
            calls[key] += 1
            return result

        monkeypatch.setattr(owner, attr, measured)

    instrument(artifact, '_scan')
    instrument(native, 'verify_fhe_crypto_contract')
    phases = _no_fallback(monkeypatch)
    for mode, jobs in [('python', 1), ('shadow', 2), ('native', 3)]:
        monkeypatch.setenv('HEFRA_COMPILER_BACKEND', mode)
        monkeypatch.setenv('HEFRA_JOBS', str(jobs))
        phases.clear()
        a = build_signed(tmp_path, twice=True, layers=3)
        assert a.module.operation.verify()
        if mode == 'python':
            expected = a.root_digest, _files(a.root)
            controls = {name: (a.root/name).read_bytes() for name in
                        ('program.rns.mlirbc', 'manifest.json', 'stat-index.json')}
            assert not phases
        else:
            assert phases.count('derive') == 1 and phases.count('replay') == 2 and 'analyze' in phases
            assert (a.root_digest, _files(a.root)) == expected
            assert all((a.root/name).read_bytes() == data for name, data in controls.items())
        assert calls[mode, '_scan'] == 3 and calls[mode, 'verify_fhe_crypto_contract'] == 2
    for name in ('_scan', 'verify_fhe_crypto_contract'):
        py, cpp_time = times['python', name], times['native', name]
        print(f'SIGNED512 D3 x2 {name}: Python {py:.6f}s native {cpp_time:.6f}s {py/cpp_time:.2f}x')
    print('SIGNED512 D3 root:', expected[0])

    # Same-length damage must not be hidden by a stat or by hashing a second
    # definition's QP payload. Modify only the private fixture, never the cache.
    ref = next(r for r in a.manifest['pt_blobs'] if r['pt_id'].startswith('c2s1_'))
    path = a.root/'pt'/(ref['sha256']+'.bin')
    data = path.read_bytes()
    path.unlink()
    path.write_bytes(bytes([data[0] ^ 1])+data[1:])
    for mode, verify in [('python', qp_oracle), ('shadow', cpp.verify_qp_store), ('native', cpp.verify_qp_store)]:
        monkeypatch.setenv('HEFRA_COMPILER_BACKEND', mode)
        with pytest.raises(Stage1Error, match='^noncanonical C2S QP PT payload$'):
            verify(a)
    path.write_bytes(data)

    # Directly exercise DERIVE and REPLAY; stale outer digests cannot mask
    # missing structural checks. Full resealed mutations run in the signed suite.
    face = a.manifest['interface']
    args = a.module, a.context, face['input_names'], face['input_bounds'], {}, [], True
    with a.module.context, ir.Location.unknown():
        def rejected(message):
            for mode in ('python', 'shadow', 'native'):
                monkeypatch.setenv('HEFRA_COMPILER_BACKEND', mode)
                for manifest in (None, a.manifest):
                    with pytest.raises(Stage1Error, match=message) as exc:
                        artifact._scan(*args, manifest, compact=True, variable=True, regions=a.manifest['regions'])
                    assert 'shadow diagnostic mismatch' not in str(exc.value)

        main, private, *_ = (fn.regions[0].blocks[0] for fn in a.module.body.operations)
        monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'shadow')
        with pytest.raises(Stage1Error, match='^C2S requires research opt-in$'):
            artifact._scan(*args[:-1], False, a.manifest)

        # Reusing a diagonal also makes its original PT unpack dead. The
        # reference mismatch must win before the secondary liveness error.
        muls = [v.operation for v in private.operations if v.operation.name == 'rns.poly_mul']
        saved = muls[2].operands[1]
        muls[2].operands[1] = muls[3].operands[1] = muls[0].operands[1]
        with pytest.raises(Stage1Error, match='^C2S Reference terms differ$'):
            artifact._scan(*args, a.manifest)
        muls[2].operands[1] = muls[3].operands[1] = saved

        op = next(v.operation for v in main.operations if v.operation.name == 'rns.poly_mul')
        op.attributes['bogus'] = ir.StringAttr.get('not portable')
        rejected('operation or attributes')
        del op.attributes['bogus']

        # Same CT type, but the entry's SSA is never live in a private body.
        call = next(v.operation for v in main.operations if v.operation.name == 'func.call')
        unpack = private.operations[0].operation
        assert unpack.operands[0].type == call.operands[0].type
        unpack.operands[0] = call.operands[0]
        try:
            rejected('native Gate 1B rejected the RNS module')
        finally:
            unpack.operands[0] = private.arguments[0]
        assert a.module.operation.verify()

        ret = main.operations[-1].operation
        ir.Operation.create('func.return', operands=list(ret.operands), ip=ir.InsertionPoint(ret),
                            loc=ir.Location.name('foreign-debug-location'))
        ret.erase()
        assert a.module.operation.verify()
        rejected('nonportable debug locations')
