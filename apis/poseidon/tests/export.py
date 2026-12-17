"""Produce a small test-only mixed, registered CUDA model. No live GPU needed."""
import argparse
from hashlib import sha256
from pathlib import Path

from hefra.api.poseidon import ops
from hefra.dsl import fhe, fhe_func
from hefra.stage1 import (CryptoContext, CustomCall, CustomContract, CustomRegistry, InputRule,
                          OutputRule, Profile, compile_stage1)
from hefra.stage2 import ckks, compile_stage2_cuda, inspect_bundle


def export(out, target):
    q = (4255252481, 4255645697, 4258922497, 4260364289)
    p = (4261675009, 4264427521)
    ctx = CryptoContext(4096, q, p, (q[:2], q), (q[:2], q[2:]), 'dual', 'test-only-ternary')
    pair = CustomContract('test.add_pair@1', ('ct2',)*4, (OutputRule(), OutputRule(2)),
                          input_rules=(None, InputRule(same_as=0), None, InputRule(same_as=2)))
    steps = [1, -2, 3]
    batch = CustomContract('test.hoisted_batch@1', ('ct2',)*2,
                           tuple(OutputRule(i) for i in (0, 1) for _ in steps)).specialize(steps=steps)

    @fhe_func(logN=12, input_bounds={'x': .01, 'y': .01})
    def graph(x: fhe.Ciphertext, y: fhe.Ciphertext):
        a, b = fhe.custom_call(pair.semantic_id, x + y, x, y, y, result_types=(fhe.Ciphertext,)*2)
        c = a - b
        d, e = fhe.rotate(c, 1), fhe.rotate(c, -2)
        many = fhe.custom_call(batch.semantic_id, a, b, params={'steps': steps},
                               result_types=(fhe.Ciphertext,)*6)
        return a, b, c, d, e, *many, d - e

    out.mkdir(parents=True, exist_ok=True)
    artifact = compile_stage1(graph, out / 'model.s1', context=ctx, preserve_fhe=True,
                              profile=Profile(drift_band=24), allow_research=True, cache_dir=out / 'cache',
                              custom_calls=CustomRegistry([CustomCall(c, 'B') for c in (pair, batch)]))
    if not artifact.module.operation.verify():
        raise RuntimeError('invalid Stage 1 module')
    model = out / 'model.hefra'
    bindings = {(pair.semantic_id, pair.sha256): ops.add_pair.select,
                (batch.semantic_id, batch.sha256): ops.hoisted_batch.select,
                ckks.rotate.key: ops.rotate.select}

    def provision(requirements):
        engine = ops.engine_request(requirements, ctx)
        if requirements['evks'] or engine != dict(context_id=ctx.context_id, keyset='ks0', degree=4096,
                                                 q=q, p=p, steps=tuple(steps)):
            raise RuntimeError('expected only external direct Galois keys')
        return {}  # no native key files; check.py provisions the external test keys separately

    compile_stage2_cuda(out / 'model.s1', model, hw_query=target, kernel_bindings=bindings,
                        evk_content_ids=provision, allow_research=True, residue_format='canonical_u32_le',
                        fuse_pointwise_nvptx=False, cache_dir=out / 'cache')
    report = inspect_bundle(model)
    (plan_id, plan), = report['plans'].items()
    meta = plan['metadata']
    if (plan['buffer_calls'] != ['ext_poseidon_' + name for name in ('add_pair', 'rotate', 'rotate', 'hoisted_batch')]
            or not plan['dispatch_sites'] or meta['numerical_status'] != 'Unknown'
            or any(site['version'] != 3 for site in meta['host_buffer_sites'])):
        raise RuntimeError('expected four v3 sites and native arithmetic')
    code, = (item for item in report['toc'] if item['id'] == meta['vm_code_id'])
    data = model.read_bytes()
    ordinal = int(data[code['offset'] + 5] == 0)  # skip HVM1 initializer if present
    (out / 'approval.txt').write_text(f'{plan_id} {ordinal} {sha256(data).hexdigest()}\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('target', type=Path)
    args = parser.parse_args()
    export(args.output, args.target)
