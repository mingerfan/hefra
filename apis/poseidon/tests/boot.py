"""Export the research-only, explicit manual sine-map Boot. No secret, GPU or Poseidon library needed."""
from hashlib import sha256
from pathlib import Path
import random
import struct
import sys


def public_test_secret():
    rng = random.Random(631)
    coeffs = [0]*65536
    for i in rng.sample(range(65536), 192):
        coeffs[i] = rng.choice([-1, 1])
    return tuple(coeffs)


def export(out, target, fixture):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import (CryptoContext, CustomCall, CustomContract, CustomRegistry, InputRule,
                              OutputRule, compile_stage1)
    from hefra.stage2 import SyncHostFunction, compile_stage2_cuda, inspect_bundle

    words = fixture.read_text().split()
    if words[:3] != ['RELU_PRECISION_V1', '50', '25']:
        raise ValueError('expected the manual Q50/P25 fixture')
    primes = tuple(map(int, words[3:78]))
    profile = sha256(struct.pack('<75I', *primes)).hexdigest()
    q = primes[:31]
    # Native rotation uses P4. The Boot's private P25 and temporary Q50
    # levels are not parameters of the native pipeline.
    rows = tuple(q[:i] for i in range(2, 32))
    digits = tuple(q[i:i+3] for i in range(0, len(q), 3))
    ctx = CryptoContext(65536, q, primes[50:54], rows, digits, 'single', 'test-only-ternary')
    scale = 2.**40
    contract = CustomContract('poseidon.manual_real_sine@1', ('ct2',), (OutputRule.exact(29, scale),),
                              input_rules=(InputRule.exact(4, scale),)).specialize()

    def boot(x):
        return fhe.custom_call(contract.semantic_id, x)

    def weighted(x, factor):
        # Divide by the exact encoded scalar scale to recover 2^40 on Q6.
        return fhe.rescale_next(fhe.mul_plain(x, fhe.encode(factor, level=5, scale=float(q[6]))))

    @fhe_func(logN=16, input_bounds={'x': .1}, input_types={
        'x': '!fhe.ct<ctx=@ctx0, keyset=@ks0, ncomp=2, level=5, scale=1099511627776.0 : f64>'})
    def graph(x):
        a = boot(weighted(x, -1.))
        b = boot(weighted(fhe.rotate(fhe.mod_drop(a, 5), 1), -.75))
        return a, b

    def select(call, target):
        if (target.backend != 'cuda' or target.width != 4 or len(target.devices) != 1 or
                call.context_id != ctx.context_id or call.params or
                tuple(call.inputs[0]['basis']) != q[:6] or tuple(call.outputs[0]['basis']) != q):
            raise ValueError('unsupported manual Boot target or profile')
        return SyncHostFunction.ports(symbol='ext_poseidon_manual_boot', params={'profile': profile})

    out.mkdir(parents=True, exist_ok=True)
    s1 = compile_stage1(graph, out/'graph.s1', context=ctx, preserve_fhe=True, allow_research=True,
                        custom_calls=CustomRegistry([CustomCall(contract, 'B')]))
    assert s1.module.operation.verify()

    def provision(request):
        # Test-only, host-side generation. No cross-benchmark dependency in ops.py or the bridge.
        from benchmarks._ckks_client import CkksClient
        record, = request['evks']
        assert record['key_name'] == 'ks0.rot.5' and record['dir'] == 's->inv_sigma_s'
        client = CkksClient(ctx, 'canonical_u32_le', seed=631)
        client.sk = public_test_secret()  # before the first NTT basis is created
        try:
            data = client.evk_blob('rot', 5)
        finally:
            client.close()
        digest = sha256(data).hexdigest()
        (out/'store/evk').mkdir(parents=True)
        (out/'store/evk'/f'{digest}.bin').write_bytes(data)
        return {record['key_name']: digest}

    model = compile_stage2_cuda(s1, out/'model.hefra', hw_query=target, allow_research=True,
        evk_content_ids=provision, param_store_dir=out/'store', encode_route='pt',
        kernel_bindings={(contract.semantic_id, contract.sha256): select}, residue_format='canonical_u32_le',
        ir_dump_dir=out/'ir', fuse_pointwise_nvptx=False)
    report = inspect_bundle(model)
    (plan_id, plan), = report['plans'].items()
    meta = plan['metadata']
    assert plan['buffer_calls'] == ['ext_poseidon_manual_boot']*2 and plan['dispatch_sites']
    assert meta['numerical_status'] == 'Unknown'
    data = model.read_bytes()
    code, = (item for item in report['toc'] if item['id'] == meta['vm_code_id'])
    ordinal = int(data[code['offset'] + 5] == 0)
    from hefra.stage2._native_wire import binding_format
    entries = plan['param_index']['entries']
    assert {e['scope'] for e in entries} == {'pt', 'evk'}
    mounts = [f"{binding_format(e, 'canonical_u32_le')}:{e['scope']}/{e['content_id']}.bin" for e in entries]
    print('Approved test arguments:', plan_id, ordinal, sha256(data).hexdigest(), meta['param_index_id'], *mounts)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('run without -O')
    if sys.argv[1:] == ['--public-test-key']:
        sys.stdout.buffer.write(bytes(v % 256 for v in public_test_secret()))
    else:
        export(*map(Path, sys.argv[1:]))
