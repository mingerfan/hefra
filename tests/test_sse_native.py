"""B4.6.3: an authorized closed lift, not a sparse-key encryption API."""
from array import array
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from itertools import count, islice
import os
from pathlib import Path

import pytest

from oracle import sse
from test_ckks_cross import Q, P, DIGITS, N, FORMATS
from test_keyswitch_plan import _rebind
from test_stage1_native import _ops, _block

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def _ctx():
    from hefra.stage1 import CryptoContext
    return CryptoContext(N, Q, P, (Q[:2], Q[:4], Q), DIGITS, catalog='rational', security_profile='test-only-ternary')


def _lift(root, weight=32, **kw):
    from hefra.stage1._native_sse import compile_sse_lift
    return compile_sse_lift(root, context=_ctx(), scale=2.**40, weight=weight, allow_research=True, **kw)


def _cpu(a, tmp, fmt, client, x):
    from benchmarks._single_track_driver import CPU_BUILTINS
    from hefra.cache import canonical_json
    from hefra.stage2 import compile_stage2_cpu, inspect_bundle, run_cpu_bundle
    def provision(request):
        nonlocal ids, mounts
        assert request['evk_sources'] == a.manifest['evks']
        ids, mounts = client.provision_evks(request['evk_sources'], tmp/'keys', workers=1)
        return ids

    ids, mounts = None, None
    store = tmp/'store'
    path = compile_stage2_cpu(a.root, tmp/'cpu.hefra', param_store_dir=store, allow_research=True,
                              residue_format=fmt, evk_content_ids=provision)
    entries = inspect_bundle(path)['plans']['2']['param_index']['entries']
    cross = {k['key_name']: sha256(canonical_json(['hefra:wire-cross:v1', k['src'], k['dst']])).hexdigest()
             for k in a.manifest['evks'] if k['kind'] == 'cross'}
    assert len(set(cross.values())) == 2
    assert {e['content_id']: e['keyset_id'] for e in entries if e.get('evk_direction') == 'cross'} == {
        ids[name]: identity for name, identity in cross.items()}
    n = 2*client.N*len(a.manifest['interface']['outputs'][0]['basis'])
    words, _, stats = run_cpu_bundle(path, x, bundle_sha256=sha256(path.read_bytes()).digest(),
                                     residue_format=fmt, mounts=mounts, allowlist=CPU_BUILTINS,
                                     output_words=n, param_store_dir=store)
    assert stats.live_allocations == stats.validation_bytes_read == 0
    return array(FORMATS[fmt], words), [mounts['evk', ids[k['key_name']]] for k in a.manifest['evks']]


@pytest.mark.parametrize('weight', [4, 32, 48, 64])
def test_sse_cpu_matches_independent_oracle(tmp_path, weight):
    from benchmarks._ckks_client import CkksClient
    from hefra.stage1 import Stage1Error, verify_rns_artifact, scale_bits
    from hefra.stage2 import compile_stage2_cpu
    a = _lift(tmp_path/'a', weight, keyswitch_passes=['hefra-ks-uniform{p-count=2 digit-width=2}', 'hefra-ks-fixed'])
    with pytest.raises(Stage1Error, match='research opt-in'):
        verify_rns_artifact(a.root)
    with pytest.raises(Stage1Error, match='research opt-in'):
        compile_stage2_cpu(a.root, tmp_path/'denied.hefra')
    a = verify_rns_artifact(a.root, allow_research=True)
    m = a.manifest
    assert m['numerical_status'] == m['conditional_status'] == 'Unknown'
    assert not m['research'] and not m['imports'] and not m['recipes']
    assert m['keyswitch']['strategy'] == 'hefra-ks-fixed'
    assert [s['requirement']['source_value_id'] for s in m['keyswitch']['sites']] == [0, 2]
    assert len(_ops(a.module, 'rns.mod_raise')) == 2 and not _ops(a.module, 'rns.automorphism')
    for port in m['interface']['inputs'] + m['interface']['outputs']:
        assert port['scale_bits'] == scale_bits(2.**40) and port['keyset'] == 'ks0'
    outputs = []
    for fmt, code in FORMATS.items():
        with closing(CkksClient(a.context, fmt, seed=17)) as c:
            x = c.encrypt([.25-.125j]*32, Q[:2], 2.**40, nonce=43)
            y, paths = _cpu(a, tmp_path/fmt, fmt, c, x)
            low, lifted, high = sse.run(N, Q, P, DIGITS, x, *(array(code, Path(f).read_bytes()) for f in paths))
            assert list(y) == high
            sparse = f'boot_sparse_h{weight}'
            z = c.phase(low, Q[:2], keyset=sparse)
            top = c.phase(lifted, Q, keyset=sparse)
            for u, v in zip(z, top, strict=True):
                i, r = divmod(v-u, Q[0]*Q[1])
                assert not r and abs(i) <= weight//2
            outputs.append(list(y))
    assert outputs[0] == outputs[1]


def test_sse_entry_preconditions(tmp_path):
    from hefra.stage1 import Stage1Error
    from hefra.stage1._native_sse import compile_sse_lift
    ctx = _ctx()
    with pytest.raises(Stage1Error, match='research opt-in'):
        compile_sse_lift(tmp_path/'a', context=ctx, scale=2.**40)
    for h in (0, True, 1, 3, 128):
        with pytest.raises(Stage1Error, match='weight'):
            _lift(tmp_path/'a', h)
    for bad in (replace(ctx, ordered_P=P[:2]), replace(ctx, basis_at_level=(Q[:3], Q)),
                replace(ctx, ordered_P=(257, 769, P[-1])),
                replace(ctx, digit_partition=(Q,))):
        with pytest.raises(Stage1Error, match='SSE'):
            compile_sse_lift(tmp_path/'a', context=bad, scale=2.**40, allow_research=True)
    assert not (tmp_path/'a').exists()


@pytest.mark.parametrize('attack', ['site', 'scope', 'swap', 'source', 'residual', 'escape', 'output', 'storage',
                                    'status', 'width', 'missing', 'label'])
def test_rebound_guards(tmp_path, attack):
    from hefra.mlir import ir
    from hefra.stage1 import Stage1Error, verify_rns_artifact
    a = _lift(tmp_path/'a')
    m = dict(a.manifest)
    site = m['keyswitch']['sites'][0]
    with a.module.context, ir.Location.unknown():
        low, high, out = (v.operation for v in _ops(a.module, 'rns.ct_pack'))
        if attack == 'site':
            site['requirement']['destination_keyset'] = 'boot_sparse_h48'
        elif attack == 'scope':
            site['requirement']['scope'] = 'fake'
        elif attack == 'swap':
            m['keyswitch']['inner_sites'].reverse()
        elif attack == 'source':
            _ops(a.module, 'rns.ct_unpack')[1].operation.operands[0] = _block(a.module).arguments[0]
        elif attack == 'residual':
            add = _ops(a.module, 'rns.poly_add')[0].operation
            add.operands[0] = _ops(a.module, 'rns.ct_unpack')[0].operation.results[1]
        elif attack == 'escape':
            ir.Operation.create('rns.ct_pack', operands=tuple(high.operands), results=[out.result.type],
                                ip=ir.InsertionPoint(_block(a.module).operations[-1]))
        elif attack == 'output':
            out.operands[0] = high.operands[0]
        elif attack == 'storage':
            m['evks'][0]['storage']['storage_Q'] = list(Q)
        elif attack == 'status':
            m.update(numerical_status='Verified', conditional_status='Verified', diagnostic=None)
        elif attack == 'width':
            del _ops(a.module, 'rns.mod_up')[0].operation.attributes['hefra.digit_width']
        elif attack == 'label':
            low.result.set_type(_block(a.module).arguments[0].type)
        else:
            del m['keyswitch']
            del a.module.operation.attributes['hefra.keyswitch_plan_sha256']
        _rebind(a, m)
    with pytest.raises(Stage1Error):
        verify_rns_artifact(a.root, allow_research=True)


def _toy():
    from hefra.stage1 import CryptoContext
    from hefra.stage1._native_data import _is_prime
    from test_bootstrap_oracle import toy_context
    def primes(bits, size):
        return tuple(islice(filter(_is_prime, count(2**bits-15, -16)), size))
    q = primes(29, 2) + toy_context(8).working_prime_universe[1:]
    return CryptoContext(8, q, primes(59, 3), tuple(q[:j] for j in range(2, len(q)+1)),
                         tuple(q[i:i+3] for i in range(0, len(q), 3)), security_profile='test-only-ternary')


def test_unapproved_practical_ring_and_budget(tmp_path):
    from hefra.stage1 import CryptoContext, Stage1Error
    from hefra.stage1._native_sse import SparseLift
    # N=32768, real NTT primes, either a disabled budget or >881 bits.
    from hefra.stage1._native_data import _is_prime
    primes = tuple(islice(filter(_is_prime, count(2**32-65535, -65536)), 32))
    q = primes[4:]
    ctx = CryptoContext(32768, q, primes[:4], (q[:2], q), tuple(q[i:i+4] for i in range(0, len(q), 4)),
                        catalog='rational')
    with pytest.raises(Stage1Error, match='audited budget'):
        SparseLift(32).check(ctx)
    with pytest.raises(Stage1Error, match='full modulus budget'):
        SparseLift(32).check(replace(ctx, security_profile='test-only-ternary'))


def test_opaque_import_rejects_sse_before_constructing_template(tmp_path, monkeypatch):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import CustomCall, CustomContract, CustomRegistry, PlanningUnsat, Profile, compile_stage1
    from hefra.stage1 import _native_bootstrap_strategy as bs
    from hefra.stage1._native_bootstrap_plan import BootstrapPlan
    from hefra.stage1._native_mlir import attr
    c = CustomContract('test.external@1')

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext):
        return fhe.custom_call(c.semantic_id, fhe.bootstrap(x))

    def propose(strategy, module, phase):
        assert phase == 'propose'
        module.operation.attributes['hefra.bootstrap_proposal'] = attr(dict(version=1, template='sse_dense',
                                                                           max_abs_input=1.))
    monkeypatch.setattr(bs, '_run', propose)
    monkeypatch.setattr(BootstrapPlan, 'freeze', lambda *args: pytest.fail('SSE template constructed'))
    with pytest.raises(PlanningUnsat, match='SSE.*opaque imports'):
        compile_stage1(graph, tmp_path/'bad', context=_toy(), profile=Profile(bottom_scale=2.**49),
                       bootstrap_passes=['external-sse'], custom_calls=CustomRegistry([CustomCall(c, 'B')]),
                       allow_research=True)
    assert not (tmp_path/'bad').exists()


def test_sse_template_cache_and_repeat(tmp_path, monkeypatch):
    from benchmarks._ckks_client import CkksClient
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import (CustomCall, CustomContract, CustomRegistry, Profile, Stage1Error,
                              compile_stage1, scale_from_bits)
    from hefra.stage1 import _native_bootstrap_strategy as bs
    from hefra.stage1._native_mlir import attr

    @fhe_func(logN=3, input_bounds={'x': .5})
    def graph(x: fhe.Ciphertext):
        y = fhe.bootstrap(x, target_level=2)
        return fhe.bootstrap(y**4, target_level=1)

    def propose(strategy, module, phase):
        if phase == 'propose':
            module.operation.attributes['hefra.bootstrap_proposal'] = attr(dict(version=1, template='sse_dense',
                                                                               max_abs_input=1.))
    monkeypatch.setattr(bs, '_run', propose)
    # Registration alone does not create an opaque import.
    unused = CustomRegistry([CustomCall(CustomContract('test.unused@1'), 'B')])
    opts = dict(context=_toy(), profile=Profile(bottom_scale=2.**49), bootstrap_passes=['external-sse'],
                cache_dir=tmp_path/'cache', allow_research=True, custom_calls=unused)
    with pytest.raises(Stage1Error, match='compact'):
        compile_stage1(graph, tmp_path/'denied', evk_storage='full', **opts)
    a = compile_stage1(graph, tmp_path/'graph', **opts)
    assert compile_stage1(graph, tmp_path/'cached', **opts).cache_hit
    plans = a.manifest['bootstrap']['plans']
    assert len(plans) == 2 and plans[0]['input_scale_bits'] != plans[1]['input_scale_bits']
    cross = [s['requirement'] for s in a.manifest['keyswitch']['sites'] if s['requirement']['kind'] == 'cross']
    assert [s['scope'] for s in cross] == [p['site_id'] for p in plans for _ in range(2)]
    with closing(CkksClient(a.context, 'canonical_u64_le', seed=17)) as c:
        values = [.25+.125j, -.2j, -.125, .375]
        x = c.encrypt(values, a.context.basis_at_level[0], 2.**49, nonce=43)
        y, _ = _cpu(a, tmp_path, c.residue_format, c, x)
        port, = a.manifest['interface']['outputs']
        actual = c.decrypt(y, port['basis'], scale_from_bits(port['scale_bits']))
        assert max(abs(z-v**4) for z, v in zip(actual, values, strict=True)) < 1e-5
