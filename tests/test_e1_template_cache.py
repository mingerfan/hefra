"""E1: reuse only the pre-rewrite S2C template and exact ordinary PT identities."""
from collections import Counter
from dataclasses import replace
from hashlib import file_digest
import math
import os
from types import SimpleNamespace

import pytest

from test_s2c_real import _ctx

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


@pytest.fixture
def counts(monkeypatch):
    from hefra.stage1 import _native_analysis as analysis, _native_bootstrap_plan as plan
    from hefra.stage1 import _native_offline as offline, _native_s2c_first as s2c
    from hefra.stage1._native_bootstrap_strategy import BootstrapContract
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    monkeypatch.setenv('HEFRA_E1_REUSE', '1')
    calls = Counter()

    def count(owner, name):
        fn = getattr(owner, name)

        def measured(*args, **kwargs):
            calls[name if name != '_key' or not args[1].p else 'qp_key'] += 1
            return fn(*args, **kwargs)

        monkeypatch.setattr(owner, name, measured)

    for owner, name in ((s2c.S2CFirst, 'check'), (s2c.S2CFirst, 'build'), (s2c, '_diagonals'),
                        (analysis, '_hard_gate'), (plan, '_inspect'), (BootstrapContract, 'rewrite'), (offline, '_key')):
        count(owner, name)
    return calls


def _small():
    from hefra.stage1._native_bootstrap_strategy import BootstrapProposal, C2S_BASE
    ctx = replace(_ctx(), N=64, security_profile='test-only-ternary')
    return ctx, BootstrapProposal(C2S_BASE, 's2c_n64_real_k17', 1., '0'*64, input_level=3).contract(ctx)


def test_rewrite_on_fresh_ir_and_recheck_each_site(monkeypatch, counts):
    from hefra.mlir import create_context, inspect_scope, ir
    from hefra.stage1 import Profile, Stage1Error
    from hefra.stage1._native_bootstrap_plan import BootstrapPlan
    from hefra.stage1._native_bootstrap_strategy import BootstrapContract
    from hefra.stage1._native_mlir import ct_type
    ctx, contract = _small()
    modules = []

    def rewrite(self, module):
        block = module.body.operations[0].regions[0].blocks[0]
        rot = next(v.operation for v in block.operations if v.operation.name == 'fhe.rotate')
        step = rot.attributes['step']
        assert int(step) == 1 and all(module is not m for m in modules)
        modules.append(module)
        if len(modules) == 1:  # Same ideal rotation, different bytecode.
            rot.attributes['step'] = ir.IntegerAttr.get(step.type, 1-ctx.N//2)
        if len(modules) == 3:
            rot.attributes['step'] = ir.IntegerAttr.get(step.type, 2)
        assert module.operation.verify()

    monkeypatch.setattr(BootstrapContract, 'rewrite', rewrite)
    with create_context(), ir.Location.unknown(), inspect_scope():
        x = SimpleNamespace(type=ct_type(level=3, scale=2.**40))
        args = contract, ctx, Profile(), x, 21
        first, second = (BootstrapPlan.freeze(symbol, *args) for symbol in ('a', 'b'))
        assert first.literals is second.literals and first.body != second.body and first.ideal == second.ideal
        with pytest.raises(Stage1Error, match='changed the ideal'):
            BootstrapPlan.freeze('c', *args)
        assert len(modules) == counts['check'] == counts['_hard_gate'] == 3
        assert counts['_inspect'] == 6 and counts['build'] == 1


def test_request_invalidation_and_lifetime(counts):
    from hefra.mlir import create_context, inspect_scope, ir
    from hefra.stage1 import Profile, Stage1Error
    from hefra.stage1._native_bootstrap_plan import BootstrapPlan
    from hefra.stage1._native_mlir import ct_type
    ctx, contract = _small()

    def freeze(c=contract, context=ctx, numeric=Profile(), scale=2.**40, target=21):
        x = SimpleNamespace(type=ct_type(level=3, scale=scale))
        return BootstrapPlan.freeze('s', c, context, numeric, x, target)

    with create_context(), ir.Location.unknown():
        with inspect_scope():
            first = freeze()
            assert freeze().literals is first.literals
            with inspect_scope():
                assert freeze().literals is not first.literals
            assert freeze().literals is first.literals and counts['build'] == 2
            assert freeze(target=20).target == 20
            drift = math.nextafter(2.**40, 0.)
            assert freeze(target=20, scale=drift).input_scale_bits != first.input_scale_bits
            p = Profile(E_max=.125)
            freeze(numeric=p, target=20, scale=drift)
            other = replace(contract, proposal=replace(contract.proposal, implementation_sha256='1'*64))
            freeze(other, numeric=p, target=20, scale=drift)
            assert counts['build'] == 6
            with pytest.raises(Stage1Error, match='test-only C2S fixture'):
                freeze(other, replace(ctx, ordered_P=ctx.ordered_P[::-1]), p, drift, 20)
            with pytest.raises(Stage1Error, match='lift'):
                freeze(replace(other, lift=replace(other.lift, weight=16)), ctx, p, drift, 20)
            assert counts['build'] == 8
        with inspect_scope():
            freeze(other, numeric=p, target=20, scale=drift)
            assert counts['build'] == 9


def test_ordinary_key_matches_exact_request_only(counts):
    from hefra.mlir import inspect_scope
    from hefra.stage1._native_offline import _template_keys, template_task
    ctx, _ = _small()
    a = template_task(ctx, ctx.basis_at_level[1], 2.**40, complex(1., 0.))
    b = template_task(ctx, ctx.basis_at_level[1], 2.**40, complex(1., -0.))
    with inspect_scope():
        keys = _template_keys(ctx, [a, b], 'r', 'native')
        assert keys[0] != keys[1]
        assert _template_keys(ctx, [replace(a), replace(b)], 'r', 'native') == keys and counts['_key'] == 2
        for t in (replace(a, scale=math.nextafter(a.scale, 0.)), replace(a, q=a.q[::-1]), b, a):
            actual = _template_keys(ctx, [t, b], 'r', 'native')
            assert (actual == keys) == (t == a)
        assert _template_keys(ctx, [a, b], 'r2', 'native') != keys
        assert counts['_key'] == 12


def test_key_reuse_does_not_authorize_shared_payload(tmp_path, counts):
    from hefra.cache import ContentStore
    from hefra.mlir import inspect_scope
    from hefra.stage1 import Stage1Error
    from hefra.stage1._native_offline import stage_templates, template_task
    ctx, _ = _small()
    store = ContentStore(tmp_path/'pt')
    tasks = [template_task(ctx, ctx.basis_at_level[1], 2.**40, 1.)]
    with inspect_scope():
        (h, size), = stage_templates(ctx, store, tasks, recipe='r')
        path = store.path(h)
        path.chmod(0o644)
        path.write_bytes(bytes(size))
        path.chmod(0o444)
        with pytest.raises(Stage1Error, match='blob digest mismatch'):
            stage_templates(ctx, store, tasks, recipe='r')
        assert counts['_key'] == 1


def test_signed512_two_sites_byte_parity_and_callbacks(tmp_path, monkeypatch, counts):
    from benchmarks.ckks_bootstrap.c2s_layer0_double_region import TripleDouble
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import NumericWarning, compile_stage1, verify_rns_artifact
    ctx = replace(_ctx(), N=512, security_profile='test-only-ternary')
    ty = '!fhe.ct<ctx=@ctx0, keyset=@ks0, level=3, ncomp=2, scale=1.099511627776e12:f64>'

    @fhe_func(logN=9, input_types=[ty, ty], input_bounds={'x': .25, 'y': .5})
    def graph(x, y):
        return (fhe.bootstrap(x, real_projection=True, target_level=21),
                fhe.bootstrap(y, real_projection=True, target_level=21))

    class Candidate(TripleDouble):
        def match(self, *args):
            counts['match'] += 1
            return super().match(*args)

        def witness(self, *args):
            counts['witness'] += 1
            return super().witness(*args)

        def implement(self, *args):
            counts['implement'] += 1
            return super().implement(*args)

    def files(root):
        for path in sorted(root.rglob('*')):
            if path.is_file():
                with path.open('rb') as f:
                    yield path.relative_to(root), file_digest(f, 'sha256').digest()

    for enabled, builds in [('0', 2), ('1', 1)]:
        counts.clear()
        monkeypatch.setenv('HEFRA_E1_REUSE', enabled)
        with pytest.warns(NumericWarning, match='Unknown'):
            a = compile_stage1(graph, tmp_path/enabled, context=ctx, allow_research=True, region_candidates=[Candidate()])
        b = verify_rns_artifact(a.root, allow_research=True)
        assert a.root_digest == b.root_digest and b.module.operation.verify()
        left, right = b.manifest['bootstrap']['plans']
        assert left['site_id'] != right['site_id'] and left['decomposition_sha256'] == right['decomposition_sha256']
        assert counts['match'] == counts['rewrite'] == 2 and counts['witness'] == 6 and counts['implement'] == 3
        assert counts['build'] == builds and counts['_diagonals'] == builds*6
        assert counts['_key'] == builds*199 and counts['qp_key'] == 158
        if enabled == '0':
            expected = b.root_digest, list(files(b.root))
            reference = counts.copy()
        else:
            assert (b.root_digest, list(files(b.root))) == expected
            for name in ('check', '_hard_gate', '_inspect'):
                assert counts[name] == reference[name] > 0
