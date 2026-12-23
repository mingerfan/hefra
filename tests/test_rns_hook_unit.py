"""Stage 2 RNS boundary, independent of any benchmark extension or profile."""
from dataclasses import replace
import os
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(os.getenv('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


@pytest.fixture(scope='module')
def handoff(tmp_path_factory):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import compile_stage1
    from test_stage1_native import _catalog

    @fhe_func(logN=3, input_bounds={'x': .25})
    def add(x: fhe.Ciphertext):
        a = fhe.encode([.125, .25, -.125, -.25])
        b = fhe.encode([.25, -.125, -.25, .125])
        return x + a + b

    ctx, _ = _catalog()
    return compile_stage1(add, tmp_path_factory.mktemp('rns-hook') / 'model.s1', context=ctx)


def _files(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}


@pytest.mark.parametrize('request_value', [None, False, '', 'cse', b'cse', {}, {'cse'}, iter(['cse']),
                                           [None], ('',), ['cse', ' \t'], [lambda: None]])
def test_reject_invalid_requests_before_opening_input(request_value):
    from hefra.stage2 import compile_stage2_cpu
    with pytest.raises(ValueError, match='rns_passes'):
        compile_stage2_cpu(None, None, rns_passes=request_value, allow_research=True)


@pytest.mark.parametrize('permission', [False, 1, 'yes', None])
def test_even_cse_requires_explicit_permission(permission):
    from hefra.stage2 import compile_stage2_cpu
    with pytest.raises(ValueError, match='rns_passes.*allow_research=True'):
        compile_stage2_cpu(None, None, rns_passes=['cse'], allow_research=permission)


def test_external_selectors_still_excluded_with_overrides():
    from hefra.stage2 import compile_stage2_cuda
    with pytest.raises(ValueError, match='kernel_bindings'):
        compile_stage2_cuda(None, None, rns_passes=['cse'], allow_research=True, kernel_bindings={}, kernel_overrides={})


def test_override_validation_still_runs_with_rns_passes():
    from hefra.stage2 import compile_stage2_cuda
    with pytest.raises(ValueError, match='expected a KernelOverride'):
        compile_stage2_cuda(None, None, rns_passes=['cse'], allow_research=True,
                            kernel_overrides={'hefra_poly_madd_u64': 'madd.cubin'})


@pytest.mark.parametrize('manifest,devices,replicas', [
    ({'version': 2}, ('gpu',), ()), ({'imports': [{}]}, ('gpu',), ()),
    ({'bootstrap': {}}, ('gpu',), ()), ({'regions': {}}, ('gpu',), ()),
    ({'evks': [{}]}, ('gpu',), ()), ({'keyswitch': {}}, ('gpu',), ()),
    ({}, ('g0', 'g1'), ()), ({}, ('g0',), ('g0',)),
])
def test_scope_rejected_before_author(handoff, manifest, devices, replicas, tmp_path):
    from hefra.stage2 import _rns_passes
    target = SimpleNamespace(backend='cuda', devices=devices, replicas=replicas)
    artifact = replace(handoff, manifest=handoff.manifest | manifest)
    with pytest.raises(ValueError, match='rns_passes'):
        _rns_passes.check_scope(artifact, target, tmp_path / 'out', None)


def test_empty_requests_do_not_enter_hook(handoff, tmp_path, monkeypatch):
    from hefra.stage2 import _rns_passes, compile_stage2_cpu

    def unexpected(*args):
        pytest.fail('empty request entered the RNS hook')

    monkeypatch.setattr(_rns_passes, 'check_scope', unexpected)
    monkeypatch.setattr(_rns_passes, 'run', unexpected)
    baseline = None
    for i, options in enumerate(({}, {'rns_passes': []}, {'rns_passes': ()}, {'allow_research': True})):
        report = {}
        root = tmp_path / str(i)
        bundle = compile_stage2_cpu(handoff, root / 'out', param_store_dir=root / 'params',
                                    ir_dump_dir=root / 'ir', report=report, **options)
        assert 'rns_passes' not in report and not list((root / 'ir').glob('rns.*'))
        result = bundle.read_bytes(), _files(root / 'params')
        if baseline is None:
            baseline = result
        assert result == baseline


@pytest.mark.parametrize('extra', [('cse',), ('cse', 'func.func(cse)')])
def test_real_pipelines_and_flow_report_are_independent(handoff, tmp_path, extra):
    from hefra.stage2 import compile_stage2_cpu, inspect_bundle
    pipelines = ['cse', 'builtin.module(canonicalize)']
    calls, report = [], {}
    dumps = tmp_path / 'ir'
    before = str(handoff.module), _files(handoff.root)

    def provision(request):
        assert request['evks'] == request['external_calls'] == []
        assert all((dumps / f'rns.{phase}.mlir').is_file() for phase in ('before', 'after'))
        assert not (dumps / 'logical.flow.mlir').exists()
        calls.append(request)
        return {}

    bundle = compile_stage2_cpu(handoff, tmp_path / 'out', rns_passes=pipelines, extra_passes=extra,
                                allow_research=True, evk_content_ids=provision, report=report,
                                param_store_dir=tmp_path / 'params', ir_dump_dir=dumps)
    assert len(calls) == 1 and report['rns_passes'] == pipelines and report['extra_passes'] == list(extra)
    if len(extra) == 1:
        assert 'research_passes' not in report
    else:
        assert report['research_passes'] == [extra[1]]
    plan, = inspect_bundle(bundle)['plans'].values()
    assert plan['metadata']['numerical_status'] == 'Unknown' and int(plan['metadata']['feature_bits']) & 4
    assert (dumps / 'logical.flow.mlir').is_file() and before == (str(handoff.module), _files(handoff.root))


def _reject(handoff, tmp_path, pipelines, reason):
    from hefra.mlir import ir
    from hefra.stage2 import compile_stage2_cpu
    before = str(handoff.module), _files(handoff.root)
    output, store = tmp_path / 'out.hefra', tmp_path / 'params'
    with pytest.raises((ValueError, ir.MLIRError), match=reason):
        compile_stage2_cpu(handoff, output, rns_passes=pipelines, allow_research=True, param_store_dir=store,
                           evk_content_ids=lambda _: pytest.fail('provisioning after a rejected pipeline'))
    assert not output.exists() and not (store / 'manifest.json').exists()
    assert before == (str(handoff.module), _files(handoff.root))


@pytest.mark.parametrize('pipeline,reason', [
    ('not-a-registered-rns-pass', 'not-a-registered-rns-pass'),
    ('hefra-flow-fuse-pointwise', 'single-block Stage 1 entry point'),
    ('func.func(hefra-rns-contract-madd{mode=invalid})', 'invalid mode'),
])
def test_native_parse_execution_and_outlining_rejections(handoff, tmp_path, pipeline, reason):
    _reject(handoff, tmp_path, (pipeline,), reason)


def _reject_mutation(handoff, tmp_path, monkeypatch, mutate, reason):
    """Inject one MLIR-valid edit. A following cleanup must never get to hide it."""
    from hefra.stage2 import _rns_passes
    verified = []

    def run(module):
        mutate(module)
        assert module.verify()
        verified.append(True)

    def parse(text):
        assert text == 'builtin.module(inject-fault)'
        return SimpleNamespace(run=run)

    monkeypatch.setattr(_rns_passes, 'passmanager', SimpleNamespace(PassManager=SimpleNamespace(parse=parse)))
    _reject(handoff, tmp_path, ('inject-fault', 'cse'), reason)
    assert verified == [True]


@pytest.mark.parametrize('fault,reason', [
    ('func.func', 'expected one single-block Stage 1 entry point'),
    ('func.call', r'rns_passes do not support func\.call'),
    ('rns.opaque_call', r'rns_passes do not support rns\.opaque_call'),
    ('rns.evk_ref', r'rns_passes do not support rns\.evk_ref'),
])
def test_author_cannot_add_functions_calls_or_keys(handoff, tmp_path, monkeypatch, fault, reason):
    from hefra.mlir import dialect_module, inspect_type, ir

    def mutate(module):
        body = module.regions[0].blocks[0]
        fn = body.operations[0].operation
        if fault == 'func.func':
            with ir.InsertionPoint(body):
                extra = fn.clone()
                extra.attributes['sym_name'] = ir.StringAttr.get('extra')
            return

        block = fn.regions[0].blocks[0]
        arg, = block.arguments
        ret = block.operations[-1].operation
        with ir.InsertionPoint(ret):
            if fault == 'func.call':
                # Reuse the host symbol so the call is the only forbidden edit.
                callee = ir.FlatSymbolRefAttr.get(fn.attributes['sym_name'].value)
                ir.Operation.create('func.call', operands=[arg], results=[ret.operands[0].type],
                                    attributes={'callee': callee})
            elif fault == 'rns.opaque_call':
                ir.Operation.create('rns.opaque_call', operands=[arg], results=[arg.type], attributes={
                    'callee': ir.StringAttr.get('external'), 'contract_sha256': ir.StringAttr.get('a' * 64)})
            else:
                # Even an unused key reference must be rejected before the next pipeline.
                ctx = handoff.context
                q = tuple(inspect_type(arg.type)['basis'])
                basis = ir.Attribute.parse(f'#rns.basis<ids={list(q + ctx.ordered_P)}>')
                digits = list(ctx.active_digits(q))
                evk = ir.Type.parse('!rns.evk<ctx=@ctx0, keyset=@ks0, kind=relin, src="s^2", dst="s", '
                                    f'basis={basis}, active_digits={digits}>')
                dialect_module('rns').evk_ref(evk, 'ks0.relin', 'relin', 's^2->s', digits, basis)

    _reject_mutation(handoff, tmp_path, monkeypatch, mutate, reason)


@pytest.mark.parametrize('fault', ['context', 'affinity', 'symbol', 'port', 'raw', 'duplicate', 'encode',
                                   'scale', 'binding', 'unpack', 'arithmetic-attribute'])
def test_each_pipeline_must_preserve_the_boundary(handoff, tmp_path, monkeypatch, fault):
    from hefra.mlir import ir

    def mutate(module):
        fn = module.regions[0].blocks[0].operations[0].operation
        ops = [v.operation for v in fn.regions[0].blocks[0].operations]
        raw = [op for op in ops if op.name == 'rns.raw_ref']
        enc = [op for op in ops if op.name == 'rns.encode_ckks']
        unpack = [op for op in ops if op.name == 'rns.pt_unpack']
        assert len(raw) == len(enc) == len(unpack) == 2
        if fault == 'context':
            module.attributes['rns.crypto_context'] = ir.DictAttr.get({})
        elif fault == 'affinity':
            del module.attributes['flow.affinity']
        elif fault == 'symbol':
            fn.attributes['sym_name'] = ir.StringAttr.get('changed')
        elif fault == 'port':
            result = ops[-1].operands[0]
            changed = ir.Type.parse(str(result.type).replace('@ks0', '@another_keyset'))
            assert changed != result.type
            result.set_type(changed)
            args = [v.type for v in fn.regions[0].blocks[0].arguments]
            fn.attributes['function_type'] = ir.TypeAttr.get(ir.FunctionType.get(args, [changed]))
        elif fault == 'raw':
            raw[0].attributes['sha256'] = ir.StringAttr.get('a' * 64)
        elif fault == 'duplicate':
            with ir.InsertionPoint(ops[-1]):
                raw[0].clone()
        elif fault == 'encode':
            enc[1].attributes['hefra.unexpected'] = ir.UnitAttr.get()
        elif fault == 'scale':
            from hefra.mlir import inspect_type
            basis = list(inspect_type(enc[0].result.type)['basis'])
            enc[0].result.set_type(ir.Type.parse(
                f'!rns.pt<ctx=@ctx0, basis=#rns.basis<ids={basis}>, domain=ntt, scale=1.0:f64>'))
        elif fault == 'binding':
            enc[1].operands[0] = enc[0].operands[0]
        elif fault == 'unpack':
            unpack[1].operands[0] = unpack[0].operands[0]
        else:
            next(op for op in ops if op.name == 'rns.poly_add').attributes['hefra.unexpected'] = ir.UnitAttr.get()

    _reject_mutation(handoff, tmp_path, monkeypatch, mutate, 'rns_passes|unexpected Stage 1 operation')


def test_actual_equal_type_swap_and_pt_ref_identity(handoff):
    from hefra.mlir import inspect_type, ir
    from hefra.stage1 import verify_rns_artifact
    from hefra.stage2 import _rns_passes
    a = verify_rns_artifact(handoff.root)
    with a.module.context, ir.Location.unknown():
        a.module.operation.attributes['flow.affinity'] = ir.Attribute.parse('#flow.device_affinity<@cpu, [0]>')
        ops = [v.operation for v in a.module.body.operations[0].regions[0].blocks[0].operations]
        left, right = (op for op in ops if op.name == 'rns.encode_ckks')
        x, y = left.operands[0], right.operands[0]
        assert x != y and x.type == y.type and left.result.type == right.result.type
        y.owner.operation.move_before(left)
        ty = left.result.type
        size = 8 * a.context.N * len(inspect_type(ty)['basis'])
        with ir.InsertionPoint(ops[-1]):
            ref = ir.Operation.create('rns.pt_ref', results=[ty], attributes={
                'pt_id': ir.StringAttr.get('unused'), 'sha256': ir.StringAttr.get('a' * 64),
                'byte_len': ir.IntegerAttr.get(ir.IntegerType.get_signless(64), size)})
        baseline = _rns_passes._check(a)
        left.operands[0], right.operands[0] = y, x
        with pytest.raises(ValueError, match='parameter'):
            _rns_passes._check(a, baseline)
        left.operands[0], right.operands[0] = x, y
        ref.attributes['pt_id'] = ir.StringAttr.get('other')
        with pytest.raises(ValueError, match='parameter'):
            _rns_passes._check(a, baseline)
