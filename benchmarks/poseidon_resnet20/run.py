"""Compile the CIFAR-10 Q49 Poseidon application as 66 checked Hefra v3 calls."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

# Public Q31 prefix of the Q49 short chain: remove physical prime 8 from
# Poseidon's Q50 fixture. Q32..49 and the variable special bases are private.
Q = (4255252481, 4255645697, 4258922497, 4260364289, 4261675009, 4264427521, 4265476097,
     4266393601, 1040842753, 1042415617, 1043464193, 1045430273, 1048707073, 1049100289,
     1051721729, 1052508161, 1053818881, 1054212097, 1055260673, 1056178177, 1056440321,
     1060765697, 1062469633, 1062862849, 1064697857, 1065484289, 1068236801, 1070727169,
     1071513601, 1073479681, 2135162881)
SYMBOL = 'bench_poseidon_resnet20_layer'
COUNT = dict(stem=1, conv=18, boot=18, relu=19, residual=9, head=1)
# (input Q counts, output Q count). Residual includes the two Option A shortcuts.
LAYERS = dict(stem=((31,)*27, 30), conv=((8,), 6), boot=((6,), 30), relu=((30,), 8),
              residual=((6, 8), 6), head=((8,), 3))


def compile_network(root, target):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import (CryptoContext, CustomCall, CustomContract, CustomRegistry, InputRule,
                              OutputRule, compile_stage1)
    from hefra.stage2 import SyncHostFunction, compile_stage2_cuda, inspect_bundle

    ctx = CryptoContext(65536, Q, (4293918721, 4291952641), tuple(Q[:i] for i in range(2, 32)),
                        (Q,), 'single', 'test-only-ternary')
    # The real ReLU tail does not yield exactly 2**40. Do not silently
    # relabel a ciphertext. This scale propagates to Conv, add and the head.
    def scale(q):
        return float(2**40) if q >= 30 else float.fromhex('0x1.ffffffffe7d5ap+39')

    contracts = {}
    for kind, (inputs, out) in LAYERS.items():
        contracts[kind] = CustomContract(f'bench.resnet20.{kind}@1', ('ct2',)*len(inputs),
            (OutputRule.exact(out-2, scale(out)),), input_rules=tuple(InputRule.exact(q-2, scale(q)) for q in inputs))

    def layer(kind, i, *args):
        return fhe.custom_call(contracts[kind].semantic_id, *args, params={'index': i})

    port = '!fhe.ct<ctx=@ctx0, keyset=@ks0, ncomp=2, level=29, scale=1099511627776.0 : f64>'

    @fhe_func(logN=16, input_types=[port]*27, input_bounds={f'x{i}': 1. for i in range(27)})
    def resnet20(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13,
                 x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26):
        h = layer('stem', 0, x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13,
                  x14, x15, x16, x17, x18, x19, x20, x21, x22, x23, x24, x25, x26)
        h = layer('relu', 0, h)
        for b in range(9):
            skip = h
            for i in (2*b, 2*b+1):
                h = layer('conv', i, h)
                if i % 2:
                    h = layer('residual', b, h, skip)
                h = layer('boot', i, h)
                h = layer('relu', i+1, h)
        return layer('head', 0, h)

    s1 = compile_stage1(resnet20, root/'network.s1', context=ctx, preserve_fhe=True, allow_research=True,
                        custom_calls=CustomRegistry(CustomCall(c, 'B') for c in contracts.values()))
    if not s1.module.operation.verify() or s1.manifest['evks']:
        raise RuntimeError('expected verified topology with author-provided keys only')
    selected = Counter()

    def selector(kind):
        def select(call, target):
            if (target.backend != 'cuda' or target.width != 4 or len(target.devices) != 1 or
                    call.context_id != ctx.context_id or call.params != {'index': selected[kind]}):
                raise ValueError('unsupported target or out-of-order ResNet layer')
            selected[kind] += 1
            return SyncHostFunction.ports(symbol=SYMBOL, params={'kind': kind, **call.params})
        return select

    model = compile_stage2_cuda(s1, root/'network.hefra', hw_query=target, allow_research=True,
        residue_format='canonical_u32_le', fuse_pointwise_nvptx=False, ir_dump_dir=root/'ir',
        kernel_bindings={(c.semantic_id, c.sha256): selector(k) for k, c in contracts.items()})
    report = inspect_bundle(model)
    (plan_id, plan), = report['plans'].items()
    meta = plan['metadata']
    if (selected != COUNT or plan['buffer_calls'] != [SYMBOL]*66 or meta['numerical_status'] != 'Unknown' or
            any(site['version'] != 3 for site in meta['host_buffer_sites'])):
        raise RuntimeError('wrong sites or authorization status')
    data = model.read_bytes()
    code, = (v for v in report['toc'] if v['id'] == meta['vm_code_id'])
    ordinal = int(data[code['offset'] + 5] == 0)
    print('Verified offline: 27 encrypted patches -> 66 calls (9 blocks, 18 Boots) -> 1 CT of logits')
    print('Approved test arguments:', plan_id, ordinal, sha256(data).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=Path, default=Path('targets/1x_v100_pcie.toml'))
    parser.add_argument('--export', type=Path, help='write the model and IR to a new directory')
    args = parser.parse_args()
    if args.export:
        args.export.mkdir(parents=True)
        compile_network(args.export, args.target)
    else:
        with TemporaryDirectory() as tmp:
            compile_network(Path(tmp), args.target)
