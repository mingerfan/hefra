"""Target selection, trusted provisioning and independent v3 port lifetimes."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

import pytest

from test_m0_golden import BUILTINS, U64
from test_stage1_native import _catalog

ROOT = Path(__file__).resolve().parents[1]
SYMBOL = 'bench_sideway_ports'
pytestmark = pytest.mark.skipif(os.getenv('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


@pytest.fixture(scope='module')
def image(tmp_path_factory):
    out = tmp_path_factory.mktemp('dso')/'ports.so'
    subprocess.run(['cc', '-std=c11', '-O2', '-fvisibility=hidden', '-fPIC', '-shared', '-I', ROOT/'include',
                    ROOT/'tests/fixtures/buffer_ports_v3.c', '-o', out], check=True)
    return out


def _run(bundle, *inputs):
    from hefra.stage2 import run_cpu_bundle
    values, _, stats = run_cpu_bundle(bundle, *inputs, bundle_sha256=sha256(bundle.read_bytes()).digest(),
                                      residue_format=U64, allowlist=(*BUILTINS, SYMBOL),
                                      param_store_dir=bundle.parent/'store', allow_research=True)
    assert stats.live_allocations == 0 and stats.invocations_completed == 1
    return values


def _compile(root, model, ctx, contracts, image, *, planned=True, cuda=False, **options):
    from hefra.stage1 import CustomRegistry, CustomCall, NumericWarning, compile_stage1
    from hefra.stage2 import SyncHostFunction, compile_stage2_cpu, compile_stage2_cuda, inspect_bundle
    registry = CustomRegistry(CustomCall(c, 'B') for c in contracts)
    with pytest.warns(NumericWarning, match='Unknown'):
        artifact = compile_stage1(model, root/'input', context=ctx, allow_research=True, preserve_fhe=planned,
                                  custom_calls=registry)
    assert artifact.module.operation.verify()

    def select(call, target):
        assert call.context_id == ctx.context_id and call.ring_degree == 8
        params = dict(call.params)
        call.params.clear()  # the selector cannot edit the verified logical parameters
        if image is None:
            return SyncHostFunction.ports(symbol=SYMBOL)
        return SyncHostFunction.ports(symbol=SYMBOL, image=image, entry='run', params=None if cuda else params or None)

    compile = compile_stage2_cuda if cuda else compile_stage2_cpu
    path = compile(artifact, root/'bundle', allow_research=True, param_store_dir=root/'store',
                   kernel_bindings={(c.semantic_id, c.sha256): select for c in contracts},
                   ir_dump_dir=root/'ir', **options)
    plan, = inspect_bundle(path)['plans'].values()
    sites = plan['metadata']['host_buffer_sites']
    assert all(site['version'] == 3 for site in sites)
    assert (root/'ir/logical.flow.mlir').read_text().count('flow.buffer_call') == len(sites)
    return path, sites


@pytest.mark.parametrize('planned', [False, True])
def test_pair_fanout_and_lift(tmp_path, image, planned):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import CryptoContext, CustomContract, InputRule, OutputRule
    from benchmarks._native_dsl_engine import _ntt_primes
    primes = _ntt_primes(8, 40, 32)
    q = primes[:-1]
    ctx = CryptoContext(8, q, primes[-1:], tuple(q[:i] for i in range(1, 32)), (q,), 'single', 'test-only-ternary')
    pair = CustomContract('test.pair', inputs=('ct2',)*4, input_rules=(None,) + (InputRule(same_as=0),)*3,
                          outputs=(OutputRule(),)*2).specialize(op='pair')
    fan = CustomContract('test.fan', outputs=tuple(OutputRule(0, i, 'project') for i in range(14, 26)))
    lift = CustomContract('test.zero_pad', outputs=(OutputRule.exact(30, 2**40),))

    @fhe_func(logN=3)
    def model(x: fhe.Ciphertext, y: fhe.Ciphertext):
        a, b = fhe.custom_call(pair.semantic_id, x, y, x, x, params={'op': 'pair'}, result_types=(fhe.Ciphertext,)*2)
        parts = fhe.custom_call(fan.semantic_id, a, result_types=(fhe.Ciphertext,)*12)
        padded = fhe.custom_call(lift.semantic_id, parts[-1])
        return a, b, *parts, padded, -b

    path, sites = _compile(tmp_path, model, ctx, (pair, fan, lift), image, planned=planned)
    assert [(len(s['inputs']), len(s['outputs'])) for s in sites] == [(4, 2), (1, 12), (1, 1)]
    x, y = [list(range(i, i+31*16)) for i in (1, 101)]
    a, b, *rest = _run(path, x, y)
    assert a == [u+v for u, v in zip(x, y)] and b == [2*u for u in x]
    parts, padded, neg = rest[:-2], rest[-2], rest[-1]
    assert parts == [a[:i*8]+a[31*8:(31+i)*8] for i in range(17, 5, -1)]
    assert padded == a[:48]+[0]*200+a[248:296]+[0]*200
    assert neg == [q[i//8 % 31]-v for i, v in enumerate(b)]


def _plain_graph(ctx, *, reuse_slot=False):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import CustomContract, InputRule, OutputRule
    scale = ctx.ladder(2.**40)[-1]
    c = CustomContract('test.plain', inputs=('ct2', 'ct2', 'pt'),
                       input_rules=(InputRule.exact(2, scale), InputRule(same_as=0), InputRule(same_as=0)),
                       outputs=(OutputRule(), OutputRule.exact(0, 2**39), OutputRule(2, ncomp=1))).specialize(op='plain')

    @fhe_func(logN=3)
    def model(x: fhe.Ciphertext, y: fhe.Ciphertext):
        w = fhe.encode([.125, .25, .375, .5])  # deferred until the strict input constraint
        a, b, p = fhe.custom_call(c.semantic_id, x, y, w, params={'op': 'plain'},
                                  result_types=(fhe.Ciphertext, fhe.Ciphertext, fhe.Plaintext))
        first = a + p, x + w, b
        if not reuse_slot:
            return first
        v = fhe.encode([.5, -.25, .125, -.125])
        d, e, t = fhe.custom_call(c.semantic_id, x, y, v, params={'op': 'plain'},
                                  result_types=(fhe.Ciphertext, fhe.Ciphertext, fhe.Plaintext))
        return *first, d + t, x + v, e, a + p
    return model, c


@pytest.mark.parametrize('route', ['pt', 'coeff', 'raw'])
def test_encoded_pt_and_heterogeneous_results(tmp_path, image, route):
    ctx = _catalog()[0]
    model, c = _plain_graph(ctx)
    path, (site,) = _compile(tmp_path, model, ctx, [c], image, encode_route=route)
    assert [p['ncomp'] for p in site['inputs']] == [2, 2, 1]
    assert [len(p['basis']) for p in site['outputs']] == [3, 1, 3]
    assert [p['ncomp'] for p in site['outputs']] == [2, 2, 1]
    x, y = list(range(48)), list(range(50, 98))
    a, ref, b = _run(path, x, y)
    assert a == ref != x and b == y[:8]+y[24:32]


@pytest.mark.skipif(not os.getenv('HEFRA_CUDA_KERNEL_DIR'), reason='offline CUDA toolchain')
def test_mixed_empty_ranks_and_parameter_load(tmp_path):
    ctx = _catalog()[0]
    model, c = _plain_graph(ctx)
    _, (site,) = _compile(tmp_path, model, ctx, [c], None, cuda=True, encode_route='pt', num_slots=1,
                          hw_query=ROOT/'targets/2x_v100_pcie_staged.toml', fuse_pointwise_nvptx=False)
    assert bytes.fromhex(site['params']) == b'{"op":"plain"}'
    assert len(site['outputs'][1]['basis']) == 1  # only this port is empty on rank one
    schedule = (tmp_path/'ir/scheduled.hal.mlir').read_text()
    assert schedule.index('hal.device_queue_param_load') < schedule.index('hal.sync_buffer_call')


def _ranked_pack(root):
    from test_stage2_sync_host_buffers import _toolkit
    image = root/'device.so'
    subprocess.run(['cc', '-std=c11', '-O2', '-fvisibility=hidden', '-fPIC', '-shared', '-Wl,-z,defs',
                    '-I', ROOT/'include', ROOT/'tests/fixtures/buffer_ports_cuda.c', *_toolkit(), '-o', image], check=True)
    ctx = _catalog()[0]
    model, c = _plain_graph(ctx, reuse_slot=True)
    path, sites = _compile(root, model, ctx, [c], image, cuda=True, encode_route='pt', num_slots=1,
                           hw_query=ROOT/'targets/2x_v100_pcie_staged.toml', fuse_pointwise_nvptx=False)
    assert len(sites) == 2 and sites[0]['params'] == sites[1]['params']
    return path


@pytest.mark.skipif(not os.getenv('HEFRA_CUDA_KERNEL_DIR'), reason='offline CUDA toolchain')
def test_ranked_pt_slot_reuse(tmp_path):
    from hefra.stage2 import run_multigpu_bundle, MULTIGPU_BUILTINS
    path = _ranked_pack(tmp_path)
    hal = (tmp_path/'ir/scheduled.hal.mlir').read_text()
    assert hal.count('hal.device_queue_param_load') == 4 and hal.count('hal.sync_buffer_call') == 2
    if not os.getenv('HEFRA_SIDEWAY_V100_UUIDS'):
        return  # offline verification only
    x, y = list(range(48)), list(range(50, 98))
    results, stats = run_multigpu_bundle(path, x, y, cuda_uuids=os.environ['HEFRA_SIDEWAY_V100_UUIDS'].split(','),
        bundle_sha256=sha256(path.read_bytes()).digest(), param_store_dir=tmp_path/'store',
        residue_format=U64, allowlist=(*MULTIGPU_BUILTINS, SYMBOL), allow_research=True)
    a, ref, b, d, ref2, e, repeated = results
    assert a == ref == repeated and d == ref2 and a != d and b == e == y[:8]+y[24:32]
    assert stats.live_allocations == 0


def test_mixed_selection_and_provisioning(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import compile_stage1
    from hefra.stage2 import ckks, NATIVE, SyncHostFunction, compile_stage2_cpu, inspect_bundle
    ctx = _catalog()[0]

    @fhe_func(logN=3)
    def rotations(x: fhe.Ciphertext):
        return fhe.rotate(x, 1) + fhe.rotate(x, 2) + fhe.neg(x)

    seen, requests = [], []

    def select(call, target):
        seen.append(call.params['step'])
        if call.params['step'] == 2:
            return NATIVE
        return SyncHostFunction.ports(symbol=SYMBOL, params={'profile': 'trusted_v2', **call.params})

    def provision(request):
        requests.append(json.dumps(request, sort_keys=True))
        assert [e['key_name'] for e in request['evks']] == ['ks0.rot.9']
        external, = request['external_calls']
        assert external['semantic_id'] == 'fhe.rotate' and external['params'] == {'step': 1}
        assert bytes.fromhex(external['params_hex']) == b'{"profile":"trusted_v2","step":1}'
        return {'ks0.rot.9': 'b'*64}  # compile-only: no key material or registered implementation

    for i in range(2):
        m = compile_stage1(rotations, tmp_path/f's1_{i}', context=ctx, preserve_fhe=True, prelower_neg=True,
                           cache_dir=tmp_path/'cache')
        assert m.cache_hit == bool(i) and len(m.manifest['evks']) == 2
        path = compile_stage2_cpu(m, tmp_path/f'model{i}', allow_research=True, evk_content_ids=provision,
                                  kernel_bindings={ckks.rotate.key: select}, ir_dump_dir=tmp_path/'ir')
        plan, = inspect_bundle(path)['plans'].values()
        assert plan['metadata']['numerical_status'] == 'Unknown'
        ir = (tmp_path/'ir/logical.flow.mlir').read_text()
        assert ir.count('rns.key_switch_inner') == ir.count('flow.buffer_call') == 1
        assert 'ks0.rot.5' not in ir and 'ks0.rot.9' in ir and 'func.call' not in ir
    assert seen == [1, 2, 1, 2] and len(requests) == 2 and requests[0] == requests[1]


def test_mixed_island_switch_source_verified_before_provision(tmp_path, monkeypatch):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import compile_stage1
    from hefra.stage2 import ckks, NATIVE, SyncHostFunction, compile_stage2_cpu, _native_fhe

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext, y: fhe.Ciphertext):
        return fhe.rotate(x, 1), fhe.rotate(fhe.neg(y), 2)

    a = compile_stage1(graph, tmp_path/'s1', context=_catalog()[0], preserve_fhe=True, prelower_neg=True)
    requested = []

    def select(call, target):
        return NATIVE if call.params['step'] == 2 else SyncHostFunction.ports(symbol=SYMBOL)

    def provision(request):
        requested.append([e['key_name'] for e in request['evks']])
        return {'ks0.rot.9': 'b'*64}

    opts = dict(allow_research=True, evk_content_ids=provision, kernel_bindings={ckks.rotate.key: select})
    compile_stage2_cpu(a, tmp_path/'ok', **opts)
    assert requested == [['ks0.rot.9']]
    convert = _native_fhe.convert_fhe_to_rns

    def wrong_source(module, *args, **kwargs):
        result = convert(module, *args, **kwargs)
        ops = [v.operation for v in module.body.operations[0].regions[0].blocks[0].operations]
        # Redirect the native decomposition to the unnegated same-type component.
        unpack, = [op for op in ops if op.name == 'rns.ct_unpack']
        inv = next(op for op in ops if op.name == 'rns.intt')
        inv.operands[0] = unpack.results[1]
        assert module.operation.verify()
        return result

    monkeypatch.setattr(_native_fhe, 'convert_fhe_to_rns', wrong_source)
    with pytest.raises(ValueError, match='KeySwitch source SSA mismatch'):
        compile_stage2_cpu(a, tmp_path/'bad', **opts)
    assert requested == [['ks0.rot.9']]


def test_real_native_key_before_and_after_buffer_call(tmp_path, image):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import compile_stage1
    from hefra.stage2 import ckks as builtins, SyncHostFunction, compile_stage2_cpu
    from oracle import ckks
    from test_m0_golden import _evk_blob, _flatten
    from test_stage1_native import SLOTS
    ctx, oracle = _catalog()
    sk = ckks.keygen(oracle, 11)
    key = ckks.evk_gen_rot(1, sk, oracle, 17)
    store = tmp_path/'store'

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext):
        a = fhe.rotate(x, 1)
        return fhe.rotate(-a, 1) + x

    def provision(request):
        assert {evk['key_name'] for evk in request['evks']} == {'ks0.rot.5'}
        site, = request['external_calls']
        assert site['image_sha256'] == sha256(image.read_bytes()).hexdigest()
        data = _evk_blob(key, U64)
        digest = sha256(data).hexdigest()
        (store/'evk').mkdir(parents=True)
        (store/'evk'/f'{digest}.bin').write_bytes(data)
        return {'ks0.rot.5': digest}

    binding = SyncHostFunction.ports(symbol=SYMBOL, image=image, entry='run', params={'op': 'neg'})
    artifact = compile_stage1(graph, tmp_path/'s1', context=ctx, preserve_fhe=True)
    bundle = compile_stage2_cpu(artifact, tmp_path/'model', param_store_dir=store, allow_research=True,
                                kernel_bindings={builtins.neg.key: lambda *_: binding}, evk_content_ids=provision)
    for seed in (31, 43):
        x = ckks.encrypt(SLOTS, oracle.basis_at_level[-1], ctx.ladder(2.**40)[-1], sk, oracle, seed)
        a = ckks.rotate(x, 1, key)
        neg = ckks.sub(ckks.sub(a, a), a)
        ref = ckks.add(ckks.rotate(neg, 1, key), x)
        assert _run(bundle, _flatten(x.components)) == _flatten(ref.components)


@pytest.mark.parametrize('planned', [False, True])
def test_specialized_params_and_input_constraints(tmp_path, planned):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import CustomContract, CustomCall, CustomRegistry, InputRule, NumericWarning, compile_stage1
    from hefra.stage2 import NATIVE, compile_stage2_cpu
    ctx = _catalog()[0]
    scale = ctx.ladder(2.**40)[-1]
    c = CustomContract('test.spec', input_rules=(InputRule.exact(2, scale),)).specialize(steps=[-2, 1])

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext):
        return fhe.custom_call(c.semantic_id, x, params={'steps': [-2, 1]})

    def build(contract):
        return compile_stage1(graph, tmp_path/'s1', context=ctx, preserve_fhe=planned, allow_research=True,
                              custom_calls=CustomRegistry([CustomCall(contract, 'B')]))

    with pytest.raises(ValueError, match='static parameters'):
        build(c.specialize(steps=[1, -2]))
    with pytest.raises(ValueError, match='level or scale mismatch'):
        build(CustomContract(c.semantic_id, input_rules=(InputRule.exact(1, scale),)))
    with pytest.warns(NumericWarning):
        artifact = build(c)
    with pytest.raises(ValueError, match='no NATIVE'):
        compile_stage2_cpu(artifact, tmp_path/'model', allow_research=True,
                           kernel_bindings={(c.semantic_id, c.sha256): lambda *_: NATIVE})


def test_direct_invoke_and_fail_closed(tmp_path, image):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import compile_stage1
    from hefra.stage2 import ckks, NATIVE, SyncHostFunction, compile_stage2_cpu
    ctx = _catalog()[0]

    @fhe_func(logN=3)
    def graph(x: fhe.Ciphertext):
        return -x + x

    v1 = compile_stage1(graph, tmp_path/'old', context=ctx)
    planned = compile_stage1(graph, tmp_path/'planned', context=ctx, preserve_fhe=True)
    out = tmp_path/'bundle'
    binding = SyncHostFunction.ports(symbol=SYMBOL, image=image, entry='run', params={'op': 'neg'})
    for artifact, impl, allow, match in [(v1, binding, True, 'preserve_fhe'), (planned, binding, False, 'research'),
                                          (planned, None, True, 'None'), (planned, SyncHostFunction.ports(
                                              symbol=SYMBOL, params={'arg': 'x'*65536}), True, '64 KiB')]:
        with pytest.raises(ValueError, match=match):
            compile_stage2_cpu(artifact, out, allow_research=allow, kernel_bindings={ckks.neg.key: lambda *_: impl})
        assert not out.exists()
    for impl in (NATIVE, binding):
        compile_stage2_cpu(planned, out, allow_research=impl is binding, kernel_bindings={ckks.neg.key: lambda *_: impl})
        assert _run(out, list(range(48))) == [0]*48
