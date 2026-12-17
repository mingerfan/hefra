"""End-to-end frozen KeySwitch schemes, source projections and hostile v2 handoffs."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path

import pytest

from test_keyswitch_plan import _model, _rebind
from test_stage1_native import _catalog, _ops

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
FIXED = 'hefra-ks-fixed'
ONE = 'hefra-ks-uniform{p-count=1 digit-width=1}'
BAD = 'hefra-ks-uniform{p-count=1 digit-width=2}'


def _run(a, work, *, seed=17):
    from benchmarks._ckks_client import CkksClient
    from benchmarks._single_track_driver import CPU_BUILTINS
    from hefra.stage1 import scale_from_bits
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    m = a.manifest
    src, = m['interface']['inputs']
    outputs = m['interface']['outputs']
    fmt = 'canonical_u64_le'
    client = CkksClient(a.context, fmt, seed=seed)
    try:
        ids, mounts = client.provision_evks(m['evks'], work/'evk', workers=1)
        path = compile_stage2_cpu(a.root, work/'model.hefra', evk_content_ids=ids, param_store_dir=work/'params',
                                  residue_format=fmt, allow_research=True)
        x = client.encrypt([.125+.125j, -.25, .375, -.5], src['basis'], scale_from_bits(src['scale_bits']))
        sizes = [2*a.context.N*len(p['basis']) for p in outputs]
        ys, _, stats = run_cpu_bundle(path, x, bundle_sha256=sha256(path.read_bytes()).digest(),
                                      residue_format=fmt, param_store_dir=work/'params', allowlist=CPU_BUILTINS,
                                      output_words=sizes if len(sizes)>1 else sizes[0], mounts=mounts)
        assert not stats.live_allocations
        if not isinstance(ys, tuple):
            ys = (ys,)
        decoded = [client.decrypt(y, p['basis'], scale_from_bits(p['scale_bits']))
                   for y, p in zip(ys, outputs, strict=True)]
        return ys, decoded, sum(Path(v).stat().st_size for v in mounts.values())
    finally:
        client.close()


def test_sparse_original_digits_and_low_ct_cpu(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import compile_stage1
    ctx = _catalog()[0]
    a, b, c = ctx.working_prime_universe
    ctx = replace(ctx, digit_partition=((b,), (c,), (a,)))

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext):
        y = fhe.mod_drop(x, 1)
        return fhe.rotate(y, 1), fhe.conjugate(y)

    full, compact = [compile_stage1(graph, tmp_path/s, context=ctx, evk_storage=s, cache_dir=tmp_path/'cache')
                     for s in ('full', 'compact')]
    assert full.manifest['keyswitch'] == compact.manifest['keyswitch']
    assert full.manifest['cache_key'] != compact.manifest['cache_key']
    assert full.manifest['interface'] == compact.manifest['interface']
    assert all(e['storage']['digit_ids'] == [0, 2] and e['storage']['storage_Q'] == [a, b]
               for e in compact.manifest['evks'])
    ys, _, old = _run(full, tmp_path/'cpu0')
    zs, _, new = _run(compact, tmp_path/'cpu1')
    assert ys == zs and (old, new) == (2*3*5*128, 2*2*4*128)


def test_uniform_variable_p_replay_and_cpu(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import NumericWarning, Stage1Error, compile_stage1, verify_rns_artifact
    from hefra.stage2 import compile_stage2_cpu

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext):
        return fhe.rotate(x, 1), fhe.conjugate(x), fhe.relin(fhe.square(x))

    opts = dict(context=_catalog()[0], keyswitch_passes=[BAD, ONE, FIXED], allow_research=True,
                cache_dir=tmp_path/'cache')
    with pytest.warns(NumericWarning, match='variable KeySwitch'):
        artifact = compile_stage1(graph, tmp_path/'first', **opts)
    hit = compile_stage1(graph, tmp_path/'hit', **opts)
    assert hit.cache_hit and hit.root_digest == artifact.root_digest
    m = hit.manifest
    assert m['keyswitch']['strategy'] == ONE and m['keyswitch']['version'] == 2
    assert m['numerical_status'] == m['conditional_status'] == 'Unknown'
    assert all(k['key_name'].endswith('.p1.w1') and len(k['basis']) == 4 for k in m['evks'])
    with pytest.raises(Stage1Error, match='research opt-in'):
        verify_rns_artifact(hit.root)
    with pytest.raises(Stage1Error, match='research opt-in'):
        compile_stage2_cpu(hit.root, tmp_path/'no.hefra')
    _, actual, size = _run(hit, tmp_path/'cpu')
    z = [.125+.125j, -.25, .375, -.5]
    for got, expected in zip(actual, [z[1:]+z[:1], [v.conjugate() for v in z], [v*v for v in z]], strict=True):
        assert max(abs(x-y) for x, y in zip(got, expected, strict=True)) < 1e-6
    assert size == 3*3*4*128


def test_uniform_options_are_unordered_and_canonical_in_cache(tmp_path):
    from hefra.stage1 import NumericWarning, Stage1Error, compile_stage1
    options = dict(context=_catalog()[0], cache_dir=tmp_path/'cache', allow_research=True)
    reversed_order = 'hefra-ks-uniform{digit-width=1  p-count=1}'
    with pytest.warns(NumericWarning):
        a = compile_stage1(_model(), tmp_path/'first', keyswitch_passes=[reversed_order], **options)
    b = compile_stage1(_model(), tmp_path/'second', keyswitch_passes=[ONE], **options)
    assert a.manifest['keyswitch']['strategy'] == ONE and b.cache_hit and a.root_digest == b.root_digest
    with pytest.raises(Stage1Error, match='duplicate KeySwitch'):
        compile_stage1(_model(), tmp_path/'dup', keyswitch_passes=[reversed_order, ONE], **options)
    for fields in ('p-count=1', 'digit-width=1 p-count=1 p-count=1', 'invalid=1 p-count=1',
                   'p-count=0 digit-width=1', 'digit-width=-1 p-count=1', 'p-count=1 digit-width=1.0'):
        with pytest.raises(Stage1Error, match='expected hefra-ks-uniform'):
            compile_stage1(_model(), tmp_path/'bad', keyswitch_passes=['hefra-ks-uniform{'+fields+'}'], **options)


@pytest.mark.parametrize('extra_use', [True, False])
def test_variable_digit_needs_only_actual_switch_readers(tmp_path, extra_use):
    from hefra.mlir import ir
    from hefra.stage1 import NumericWarning, Stage1Error, compile_stage1, verify_rns_artifact
    with pytest.warns(NumericWarning):
        a = compile_stage1(_model(), tmp_path/'variable', context=_catalog()[0], keyswitch_passes=[ONE],
                           allow_research=True)
    with a.module.context, ir.Location.unknown():
        sw = _ops(a.module, 'rns.key_switch_inner')[0].operation
        digit = sw.operands[0]
        if extra_use:
            ir.Operation.create('rns.poly_neg', operands=[digit], results=[digit.type], ip=ir.InsertionPoint(sw))
        else:
            # A structurally valid but dead second ModUp -> NTT chain.
            up = digit.owner.operands[0].owner.operation
            with ir.InsertionPoint(sw):
                clone = up.clone()
                ir.Operation.create('rns.ntt', operands=[clone.result], results=[digit.type])
        _rebind(a, a.manifest)
    with pytest.raises(Stage1Error, match='unbound variable KeySwitch ModUp'):
        verify_rns_artifact(a.root, allow_research=True)


def test_dense_twice_fixed_compact_and_new_scheme(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import compile_stage1, NumericWarning
    from test_bootstrap_strategy import _options, DENSE

    @fhe_func(logN=3, input_bounds={'x': .75})
    def graph(x: fhe.Ciphertext):
        y = fhe.bootstrap(x, target_level=2)
        return y, fhe.bootstrap(y**4, target_level=1)

    original = None
    for i, extra in enumerate(({}, dict(evk_storage='compact'), dict(keyswitch_passes=[ONE], allow_research=True))):
        with pytest.warns(NumericWarning):
            a = compile_stage1(graph, tmp_path/f'a{i}', **_options(DENSE), **extra)
        m = a.manifest
        ys, (first, second), size = _run(a, tmp_path/f'cpu{i}')
        if i == 0:
            original = ys, m
        elif i == 1:
            assert ys == original[0] and original[1]['interface'] == m['interface']
            assert original[1]['bootstrap'] == m['bootstrap'] and size == 152192
        assert len({s['evk_id'] for s in m['keyswitch']['sites']}) == 5
        for x, y, w in zip([.125+.125j, -.25, .375, -.5], first, second, strict=True):
            assert abs(y-x) < 1e-5 and abs(w-x**4) < 1e-5


def test_non_nested_union_and_rebound_storage(tmp_path):
    from hefra.stage1 import Stage1Error, compile_stage1, verify_rns_artifact
    from hefra.stage1._native_keyswitch_scheme import KeySwitchScheme
    ctx = _catalog()[0]
    a, b, c = ctx.working_prime_universe
    ctx = replace(ctx, basis_at_level=((a,), (a, c), (a, b, c)), catalog='rational')
    assert KeySwitchScheme.fixed(ctx).storage({c, a})['storage_Q'] == (a, c)
    first = compile_stage1(_model(), tmp_path/'graph', context=ctx, evk_storage='compact')
    for field in ('storage_Q', 'digit_ids', 'ordered_P', 'digit_partition', 'context_id', 'scheme_id', 'version'):
        m = deepcopy(first.manifest)
        s = m['evks'][0]['storage']
        s[field] = True if field == 'version' else s[field][::-1]
        _rebind(first, m)
        with pytest.raises(Stage1Error, match='metadata mismatch'):
            verify_rns_artifact(first.root)


def test_strategy_approval_fallback_and_fail_closed(tmp_path):
    from hefra.stage1 import PlanningUnsat, Stage1Error, compile_stage1
    opts = dict(context=_catalog()[0], allow_research=True)
    for choices in ([], ONE, [ONE, ONE], ['canonicalize,cse'], ['hefra-ks-fixed{p-count=0}'], [lambda: 1],
                    ['canonicalize', FIXED], ['not-a-registered-pass', FIXED]):
        with pytest.raises(Stage1Error):
            compile_stage1(_model(), tmp_path/'bad', keyswitch_passes=choices, **opts)
    with pytest.raises(PlanningUnsat):
        compile_stage1(_model(), tmp_path/'bad', keyswitch_passes=[BAD], **opts)
    with pytest.raises(Stage1Error, match='research opt-in'):
        compile_stage1(_model(), tmp_path/'bad', context=opts['context'], keyswitch_passes=[ONE])
    with pytest.raises(Stage1Error, match='compact'):
        compile_stage1(_model(), tmp_path/'bad', keyswitch_passes=[ONE], evk_storage='full', **opts)
    assert not (tmp_path/'bad').exists()
    a = compile_stage1(_model(), tmp_path/'ok', keyswitch_passes=[BAD, FIXED], **opts)
    assert a.manifest['keyswitch']['strategy'] == FIXED


def test_rebound_v2_and_wrong_decomposition(tmp_path):
    from hefra.stage1 import NumericWarning, Stage1Error, compile_stage1, verify_rns_artifact
    from hefra.stage1._native_mlir import attr
    with pytest.warns(NumericWarning):
        a = compile_stage1(_model(), tmp_path/'v2', context=_catalog()[0], keyswitch_passes=[ONE], allow_research=True)
    for field in ('scheme_id', 'p_count', 'digit_width', 'strategy', 'numerical_status', 'storage', 'digit'):
        m = deepcopy(a.manifest)
        record = m['keyswitch']
        if field in record['schemes'][0]:
            record['schemes'][0][field] = 0
        elif field == 'strategy':
            record[field] = FIXED
        elif field == 'numerical_status':
            m[field] = m['conditional_status'] = 'Verified'
            m['diagnostic'] = None
        elif field == 'storage':
            del m['evk_storage']
            for ref in m['evks']:
                del ref['storage']
        else:
            with a.module.context:
                _ops(a.module, 'rns.mod_up')[0].attributes['hefra.digit_width'] = attr(2)
        _rebind(a, m)
        with pytest.raises(Stage1Error):
            verify_rns_artifact(a.root, allow_research=True)
