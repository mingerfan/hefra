"""Compiler-only D3 proposal isolation and checked, invocation-local term reuse."""
from collections import Counter
from dataclasses import replace
from functools import wraps
import os
from types import MethodType, SimpleNamespace

import pytest

from test_s2c_real import _ctx

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def _signed():
    from hefra.dsl import fhe, fhe_func
    ctx = replace(_ctx(), N=512, security_profile='test-only-ternary')
    ty = '!fhe.ct<ctx=@ctx0, keyset=@ks0, level=3, ncomp=2, scale=1.099511627776e12:f64>'

    @fhe_func(logN=9, input_types=[ty, ty], input_bounds={'x': .25, 'y': .5})
    def graph(x, y):
        return (fhe.bootstrap(x, real_projection=True, target_level=21),
                fhe.bootstrap(y, real_projection=True, target_level=21))
    return ctx, graph


@pytest.fixture(autouse=True)
def native(monkeypatch):
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    monkeypatch.delenv('HEFRA_E1_REUSE', raising=False)


@pytest.fixture(scope='module')
def planned():
    from hefra.stage1 import fhe_expand_and_inline, fhe_level_and_scale_plan
    from hefra.stage1._native_bootstrap_plan import BootstrapBindings, BootstrapTrial
    from hefra.stage1._native_bootstrap_strategy import BootstrapProposal, C2S_BASE
    from hefra.stage1._native_c2s_plan import snapshot
    ctx, graph = _signed()
    module, raw = graph.trace()
    proposal = BootstrapProposal(C2S_BASE, 's2c_signed512', 1., '0'*64, input_level=3)
    trial = BootstrapTrial(proposal.contract(ctx), ())
    fhe_expand_and_inline(module, ctx, raw_sources=raw)
    fhe_level_and_scale_plan(module, ctx, raw_sources=raw, bootstrap_profile=trial, allow_research=True)
    assert module.operation.verify() and trial.plans[0].body == trial.plans[1].body
    return snapshot(module), BootstrapBindings(tuple(trial.plans)), ctx


@pytest.fixture
def inputs(planned):
    from hefra.mlir import create_context, inspect_scope, ir
    data, plans, ctx = planned
    with create_context(), ir.Location.unknown(), inspect_scope():
        yield ir.Module.parse(data), plans, ctx


def test_d3_byte_parity_and_per_site_callbacks(tmp_path, monkeypatch):
    from benchmarks.resnet20_native.c2s import TripleDouble
    from hefra.mlir import ir
    from hefra.stage1 import NumericWarning, compile_stage1, verify_rns_artifact
    from hefra.stage1 import _native_analysis as analysis, _native_c2s_plan as cp, native
    from test_cpp_c1_stage1 import _files
    ctx, graph = _signed()
    calls, templates, gates = Counter(), [], []
    propose, snapshot, verify = cp.propose, cp.snapshot, native.verify_fhe_crypto_contract

    def measure(main, *args):
        original = snapshot(main)

        def parse(data):
            calls['main parses'] += data == original
            return ir.Module.parse(data)

        def save(module):
            data = snapshot(module)
            calls['main snapshots'] += data == original
            return data

        class IR:
            Module = SimpleNamespace(create=ir.Module.create, parse=parse)

            def __getattr__(self, name):
                return getattr(ir, name)

        with monkeypatch.context() as hooks:
            hooks.setattr(cp, 'ir', IR())
            hooks.setattr(cp, 'snapshot', save)
            return propose(main, *args)

    def observe(*args, **kwargs):
        gates.append(kwargs.get('warn', True))
        return verify(*args, **kwargs)

    def count(obj, name):
        callback = getattr(obj, name)

        def wrapped(*args, **kwargs):
            calls[name] += 1
            if name == 'match_template':
                _, template = args
                assert ir.InsertionPoint.current.block == template.body
                assert all(template is not prior for prior in templates)
                templates.append(template)
            return callback(*args, **kwargs)
        monkeypatch.setattr(obj, name, wrapped)

    monkeypatch.setattr(cp, 'propose', measure)
    monkeypatch.setattr(native, 'verify_fhe_crypto_contract', observe)
    for name in ('match_template', 'witness', 'implement'):
        count(TripleDouble, name)
    count(analysis, '_hard_gate')
    count(cp, '_expand')
    for enabled in ('0', '1'):
        calls.clear()
        gates.clear()
        monkeypatch.setenv('HEFRA_E1_REUSE', enabled)
        with pytest.warns(NumericWarning, match='Unknown'):
            a = compile_stage1(graph, tmp_path/enabled, context=ctx, allow_research=True,
                               region_candidates=[TripleDouble()])
        b = verify_rns_artifact(a.root, allow_research=True)
        assert a.root_digest == b.root_digest and b.module.operation.verify()
        assert gates == [False, True]
        assert (calls['match_template'], calls['witness'], calls['implement']) == (2, 6, 3)
        if enabled == '0':
            assert (calls['main parses'], calls['main snapshots']) == (2, 6)
            assert calls['_expand'] > 6
            baseline = b.root_digest, _files(b.root), calls['_hard_gate']
        else:
            assert (calls['main parses'], calls['main snapshots']) == (0, 2)
            assert calls['_expand'] == 6
            assert (b.root_digest, _files(b.root), calls['_hard_gate']) == baseline


@pytest.mark.parametrize('kind', ['old', 'subclass', 'instance', 'class', 'code', 'dynamic'])
def test_match_override_still_receives_a_fresh_main(inputs, kind, monkeypatch):
    from benchmarks.ckks_bootstrap.c2s_layer0_double_region import DoubleHoist
    from benchmarks.resnet20_native.c2s import TripleDouble
    from hefra.mlir import ir
    from hefra.stage1 import _native_c2s_plan as cp
    main, _, _ = inputs
    copies = []

    @wraps(TripleDouble.match)
    def legacy(self, graph, template):
        assert graph is not main and cp.snapshot(graph) == cp.snapshot(main)
        assert ir.InsertionPoint.current.block == graph.body and all(graph is not p for p in copies)
        copies.append(graph)
        return DoubleHoist.match(self, graph, template)

    class Old(DoubleHoist):
        match = legacy

        def match_template(self, template):
            pytest.fail('a method name alone is not an opt-in')

    class Subclass(TripleDouble):
        match = legacy

    class Dynamic(TripleDouble):
        def __getattribute__(self, name):
            if name == 'match':
                assert ir.InsertionPoint.current.block != main.body
                return MethodType(legacy, self)
            return super().__getattribute__(name)

    class Late(TripleDouble):
        def match_template(self, template):
            # Replace *between* two byte-identical sites, after dispatching the first.
            if kind == 'instance':
                self.match = MethodType(legacy, self)
            else:
                type(self).match = legacy
            return DoubleHoist.match(self, None, template)

    candidate = {'old': Old, 'subclass': Subclass, 'dynamic': Dynamic, 'code': TripleDouble}.get(kind, Late)()
    if kind == 'code':
        def replacement(self, graph, template):
            return self.legacy(graph, template)
        candidate.legacy = MethodType(legacy, candidate)
        monkeypatch.setattr(TripleDouble.match, '__code__', replacement.__code__)
    result = cp.propose(*inputs, candidate)
    assert len(result.plans) == 2 and len(copies) == (1 if kind in ('class', 'instance') else 2)


@pytest.mark.parametrize('fault,diagnostic', [
    ('template', 'changed its input'), ('main', 'changed original graph'), ('boundary', 'unauthorized'),
    ('reference', 'changed its input'), ('witness', 'Witness and Reference terms differ'),
    ('equivalent', 'identical approved specializations'), ('decline', 'candidate declined'),
    ('forged', 'proposal failed'), ('override', 'changed its input')])
def test_invalid_second_site_not_hidden_by_first(inputs, fault, diagnostic):
    from benchmarks.resnet20_native.c2s import TripleDouble, _block
    from hefra.mlir import ir
    from hefra.stage1 import PlanningUnsat, Stage1Error
    from hefra.stage1._native_c2s_plan import propose
    main, _, _ = inputs
    sites = []

    def tamper(module):
        module.operation.attributes['hefra.forged'] = ir.BoolAttr.get(True)

    class Candidate(TripleDouble):
        def match_template(self, template):
            sites.append(template)
            match = super().match_template(template)
            if len(sites) == 1:
                self.first = match
                if fault == 'override':
                    self.match = lambda graph, template: tamper(graph)
            elif fault == 'template':
                tamper(template)
                return None
            elif fault == 'main':
                tamper(main)
            elif fault == 'boundary':
                return self.first  # same bytes, foreign SSA
            elif fault == 'decline':
                return None
            elif fault == 'forged':
                raise PlanningUnsat('not a decline')
            return match

        def witness(self, ref, stride, module):
            super().witness(ref, stride, module)
            if len(sites) == 2 and fault == 'reference':
                tamper(ref)
            if len(sites) == 2 and fault == 'witness':
                a, b, *_ = [op for op in _block(module).operations if op.operation.name == 'fhe.mul_plain']
                a.operands[1], b.operands[1] = b.operands[1], a.operands[1]
                assert module.operation.verify()
            if len(sites) == 2 and fault == 'equivalent':
                # Equal rotation modulo the slot count, different witness evidence.
                rot = next(op for op in _block(module).operations if op.operation.name == 'fhe.rotate')
                step = rot.attributes['step']
                rot.attributes['step'] = ir.IntegerAttr.get(step.type, int(step)-256)

    with pytest.raises(Stage1Error, match=diagnostic) as exc:
        propose(*inputs, Candidate())
    assert isinstance(exc.value, PlanningUnsat) == (fault == 'decline')
    assert len(sites) == (1 if fault == 'override' else 2)


def test_isolated_expansion_hits_do_not_approve_a_region(inputs, monkeypatch):
    from benchmarks.resnet20_native.c2s import TripleDouble
    from hefra.mlir import create_context, inspect_scope, ir
    from hefra.stage1 import Stage1Error, _native_c2s_plan as cp
    _, _, ctx = inputs
    plan = cp.propose(*inputs, TripleDouble()).plans[0]
    r = plan.regions[0]
    expand, calls = cp._expand, []

    def count(*args):
        calls.append(True)
        return expand(*args)

    def read(spec=r.spec):
        return cp._linear(ir.Module.parse(r.witness), ctx, spec, witness=True)

    monkeypatch.setattr(cp, '_expand', count)
    read().clear()
    assert read() == r.spec.terms('input') and len(calls) == 1
    with inspect_scope():
        assert read() == r.spec.terms('input') and len(calls) == 2
    assert read() == r.spec.terms('input') and len(calls) == 2
    with create_context(), ir.Location.unknown():
        assert read() == r.spec.terms('input') and len(calls) == 3
    assert read() == r.spec.terms('input') and len(calls) == 4
    with pytest.raises(Stage1Error, match='Witness baby source'):
        read(replace(r.spec, stride=1))
    with pytest.raises(Stage1Error, match='serial baby order'):
        cp._linear(ir.Module.parse(r.witness), ctx, r.spec, witness=False)
    for backend in ('python', 'shadow'):
        monkeypatch.setenv('HEFRA_COMPILER_BACKEND', backend)
        before = len(calls)
        assert read() == read() and len(calls) == before+2
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    template = ir.Module.parse(plan.body)
    block = cp._block(template)
    assert r.replay(ctx, block) == r.spec.anchors
    for changed in (dict(record=r.record | {'witness_sha256': '0'*64}), dict(reference=r.witness),
                    dict(indices=r.indices[::-1])):
        with pytest.raises(Stage1Error, match='frozen Reference/Witness mismatch'):
            replace(r, **changed).replay(ctx, block)
