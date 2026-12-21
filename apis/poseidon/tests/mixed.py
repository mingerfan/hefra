"""Exercise both EVK formats on one encrypted edge. Public test key, never deploy."""
import argparse
from array import array
import ctypes as ct
from hashlib import sha256
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory

from check import N, Q, P, SCALE, check_decrypted, encrypt, ntt, rotate

PT_SCALE = 2**30
RELIN_P = (*P, 4265476097)  # private P3; native and Poseidon rotations use P2
DIVISOR = Q[-1] * Q[-2]
REDUCED_SCALE = SCALE * SCALE / float(DIVISOR)
FORMAT = 'canonical_u32_le'


def test_polynomial():
    rng = random.Random(2601)
    s = [0]*N
    for i in rng.sample(range(N), 64):
        s[i] = rng.choice([-1, 1])
    return s


def export(root, target):
    from hefra.api.poseidon import ops
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import (CryptoContext, CustomCall, CustomContract, CustomRegistry, InputRule,
                              OutputRule, Profile, compile_stage1)
    from hefra.stage2 import ckks, NATIVE, compile_stage2_cuda
    # Only the test client uses the independent test oracle. Neither the
    # adapter nor the deployment process needs the oracle or an MLIR build.
    from oracle import ckks as oracle
    from oracle.crypto_context import CryptoContext as OracleContext

    spec = N, Q, P, (Q[:2], Q), (Q[:2], Q[2:])
    ctx = CryptoContext(*spec, 'dual', 'test-only-ternary')
    pair = CustomContract('test.shared_plain@1', ('ct2', 'ct2', 'pt'),
                          tuple(OutputRule.exact(1, SCALE*PT_SCALE, input_index=i) for i in range(2)),
                          input_rules=(InputRule.exact(1, SCALE), InputRule(same_as=0), InputRule.exact(1, PT_SCALE)))

    reduce = CustomContract('test.relin_x2@1', ('ct3',), (OutputRule.exact(0, REDUCED_SCALE),),
                            input_rules=(InputRule.exact(1, SCALE*SCALE),))

    @fhe_func(logN=12, input_bounds={'x': .01})
    def graph(x: fhe.Ciphertext):
        a = fhe.rotate(x, 1)  # Poseidon
        b = fhe.rotate(a, 2)  # native, consumes Poseidon output
        c = fhe.rotate(b, 1)  # Poseidon, consumes native key-switch output
        d, e = fhe.custom_call(pair.semantic_id, b, c, fhe.encode(1.), result_types=(fhe.Ciphertext,)*2)
        f = fhe.custom_call(reduce.semantic_id, b*c)  # raw native Q4 C3 -> external Q2 C2
        return a, b, c, d, e, d - e, f, fhe.neg(f)

    root.mkdir(parents=True, exist_ok=True)
    s1 = compile_stage1(graph, root/'graph.s1', context=ctx, preserve_fhe=True, profile=Profile(drift_band=24),
                        custom_calls=CustomRegistry([CustomCall(k, 'B') for k in (pair, reduce)]), allow_research=True)
    assert s1.module.operation.verify()
    seen = []

    def choose(call, target):
        seen.append(call.params['step'])
        return NATIVE if call.params['step'] == 2 else ops.rotate.select(call, target)

    def client(request):
        keys = ops.engine_request(request, ctx, relin_p=RELIN_P)
        assert keys['steps'] == (1,) and keys['p'] == P and keys['relin_p'] == RELIN_P
        record, = request['evks']
        assert record['key_name'] == 'ks0.rot.25' and record['dir'] == 's->inv_sigma_s'
        ref = OracleContext(*spec)
        sk = oracle.SecretKey(ref, tuple(test_polynomial()), 0)
        key = oracle.evk_gen_rot(2, sk, ref, seed=17)
        data = array('I', (v for b, a in key.rows for row in zip(b.limbs, a.limbs, strict=True)
                           for component in row for v in component)).tobytes()
        digest = sha256(data).hexdigest()
        (root/'store/evk').mkdir(parents=True)
        (root/'store/evk'/f'{digest}.bin').write_bytes(data)
        return {record['key_name']: digest}

    model = compile_stage2_cuda(s1, root/'model.hefra', hw_query=target, allow_research=True, residue_format=FORMAT,
        kernel_bindings={ckks.rotate.key: choose, (pair.semantic_id, pair.sha256): ops.multiply_plain_pair.select,
                         (reduce.semantic_id, reduce.sha256): ops.relin_x2.select},
        evk_content_ids=client, param_store_dir=root/'store', encode_route='pt', fuse_pointwise_nvptx=False,
        ir_dump_dir=root/'ir')
    assert seen == [1, 2, 1]
    ir = (root/'ir/logical.flow.mlir').read_text()
    assert ir.count('rns.key_switch_inner') == 1 and ir.count('flow.buffer_call') == 4
    print('Approved test model SHA-256:', sha256(model.read_bytes()).hexdigest())


def serve(root, build, runtime, uuid, digest, packages, vectors):
    from hefra.stage2 import CUDA_ASYNC_BUILTINS, run_cuda_bundle
    from hefra._native.ffi import _Status, _check
    ptr, u32 = ct.c_void_p, ct.c_uint32
    rt, api = ct.CDLL(str(runtime.resolve())), ct.CDLL(str(build.resolve()/'libposeidon_bridge.so'))
    create, destroy = api.ext_poseidon_create, api.ext_poseidon_destroy
    create.restype, create.argtypes = ptr, [ct.c_int, u32, ptr, u32, ptr, u32, ptr, ct.c_size_t, ptr, ct.POINTER(_Status)]
    destroy.restype, destroy.argtypes = None, [ptr, ct.POINTER(_Status)]
    register = rt.hefra_register_buffer_fn_v3
    register.restype, register.argtypes = ct.c_char_p, [ct.c_char_p, ptr, u32, ptr]
    status = _Status()
    engines = []
    symbols = {P: ('ext_poseidon_rotate', 'ext_poseidon_multiply_plain_pair'), RELIN_P: ('ext_poseidon_relin_x2',)}
    names = symbols[P] + symbols[RELIN_P]
    try:
        for p, (package, approved) in packages.items():
            engine = create(0, N, (u32*len(Q))(*Q), len(Q), (u32*len(p))(*p), len(p), package, len(package),
                            approved, ct.byref(status))
            _check(status, 'create')
            engines.append(engine)
            for name in symbols[p]:
                error = register(name.encode(), getattr(api, name), 7, engine)  # HEFRA_DTYPE_U32
                if error:
                    raise RuntimeError(error.decode())
        results = []
        for x in vectors:
            values, stats = run_cuda_bundle(root/'model.hefra', x, cuda_uuid=uuid, runtime_lib=runtime,
                bundle_sha256=digest, allow_research=True, allowlist=(*CUDA_ASYNC_BUILTINS, *names),
                residue_format=FORMAT, param_store_dir=root/'store')
            assert stats.live_allocations == 0 and stats.invocations_completed == 1
            results.append(values)
        return results
    finally:
        # No more registrations or Sessions in this process.
        for engine in reversed(engines):
            destroy(engine, ct.byref(status))
            _check(status, 'destroy')


def product_error(msg, ct, neg, sk):
    # Independent sparse negacyclic convolution, before encryption noise.
    left, right = [[(i, x) for i, x in enumerate(rotate(msg, s)) if x] for s in (3, 4)]
    want = [0]*N
    for i, a in left:
        for j, b in right:
            want[(i+j) % N] += a*b if i+j < N else -a*b
    assert len(ct) == len(neg) == 4*N
    last = None
    for limb, q in enumerate(Q[:2]):
        i = limb*N
        assert all((x+y) % q == 0 and 0 <= x < q and 0 <= y < q for base in (i, i+2*N)
                   for x, y in zip(ct[base:base+N], neg[base:base+N], strict=True))
        clear = ntt([(x + s*y) % q for x, s, y in zip(ct[i:i+N], sk[limb], ct[i+2*N:i+3*N], strict=True)], q, True)
        error = [(x - (w + DIVISOR//2)//DIVISOR + q//2) % q - q//2 for x, w in zip(clear, want, strict=True)]
        assert last is None or last == error, 'Q2 disagree after fused key-switch/rescale'
        last = error
    bound = (sum(map(abs, last)) + N/2) / REDUCED_SCALE
    assert bound < 1e-7, ('fused product error', bound)
    return bound


def check(root, build, runtime, uuid, digest):
    secret = test_polynomial()
    sk = [ntt(secret, q) for q in Q]
    rng = random.Random(390)
    messages = [[0]*N for _ in range(2)]
    for msg in messages:
        for i in rng.sample(range(N), 16):
            msg[i] = rng.choice((-1, 1)) * rng.randint(10**12, 2*10**12)
    inputs = [encrypt(m, sk, rng) for m in messages]
    packages = {}
    with TemporaryDirectory() as tmp:
        for p, mode in ((P, '1'), (RELIN_P, 'relin')):
            path = Path(tmp)/mode
            subprocess.run([build/'prepare', str(N), ','.join(map(str, Q)), ','.join(map(str, p)), mode, path],
                           input=array('b', secret).tobytes(), check=True)
            package = path.read_bytes()
            packages[p] = package, sha256(package).digest()
    results = serve(root, build, runtime, uuid, bytes.fromhex(digest), packages, inputs)
    for msg, (a, b, c, d, e, diff, f, neg) in zip(messages, results, strict=True):
        errors = [check_decrypted(v, rotate(msg, step), sk) for v, step in ((a, 1), (b, 3), (c, 4))]
        for i, (x, y, u, v, z) in enumerate(zip(b, c, d, e, diff, strict=True)):
            q = Q[i//N % len(Q)]
            assert (u, v, z) == (x*PT_SCALE % q, y*PT_SCALE % q, (u-v) % q)
        print('PASS Poseidon -> native -> Poseidon; rotation slot error bound', max(errors),
              'shared PT and native subtraction exact; P3 relin_x2 -> native neg bound', product_error(msg, f, neg, sk))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('run without -O')
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True)
    for action, fields in [(export, ['root', 'target']), (check, ['root', 'build', 'runtime', 'uuid', 'digest'])]:
        command = actions.add_parser(action.__name__)
        command.set_defaults(action=action)
        for field in fields:
            command.add_argument(field, type=str if field in ('uuid', 'digest') else Path)
    args = vars(parser.parse_args())
    args.pop('action')(**args)
