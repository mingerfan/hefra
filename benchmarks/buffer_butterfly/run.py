"""Author build, Route B compilation and CPU check or offline CUDA export."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from verify import CPU_IMPORTS, MODULI, N, SYMBOL, callbacks, check_results, vectors

HERE = Path(__file__).resolve().parent


def stage1(path, bits):
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import (CryptoContext, CustomCall, CustomContract, CustomRegistry,
                                     OutputRule, compile_stage1)

    q = MODULI[bits]
    # The context schema requires a nonempty P even without an EVK or key switch.
    p = (4265476097,) if bits == 32 else (1152921504606683137,)
    context = CryptoContext(N, q, p, (q,), tuple((m,) for m in q),
                            'dual' if bits == 32 else 'single', 'test-only-ternary')
    contract = CustomContract('bench.buffer_butterfly@1', inputs=('ct2', 'ct2'),
                              outputs=(OutputRule(), OutputRule()))

    def butterfly(x, y, site):
        return fhe.custom_call(contract.semantic_id, x, y, params={'site': site},
                               result_types=(fhe.Ciphertext, fhe.Ciphertext))

    @fhe_func(logN=3, input_bounds={'x': .5, 'y': .5})
    def graph(x: fhe.Ciphertext, y: fhe.Ciphertext):
        plus, minus = butterfly(x, y, 0)
        twice_y = plus - minus  # native consumer, order-sensitive even without returning the pair
        repeated, _ = butterfly(minus, minus, 1)  # repeated SSA operand, unused second result
        return plus, minus, twice_y, repeated, x + y, x - y

    registry = CustomRegistry([CustomCall(contract, 'B')])
    artifact = compile_stage1(graph, path, context=context, custom_calls=registry, allow_research=True)
    if not artifact.module.operation.verify() or artifact.manifest['numerical_status'] != 'Unknown':
        raise RuntimeError('expected verified IR and an uncertified numerical contract')
    return context, contract


def compile_model(work, backend, bits, image, target):
    from hefra.stage2 import SyncHostFunction, compile_stage2_cpu, compile_stage2_cuda, inspect_bundle

    s1, model = work / 'model.s1', work / 'model.hefra'
    context, contract = stage1(s1, bits)
    selected = []

    def select(call, target):
        x, y = call.inputs
        if (call.context_id != context.context_id or call.ring_degree != N
                or call.params not in ({'site': 0}, {'site': 1}) or x != y or call.outputs != (x, x)
                or x['kind'] != 'rns.ct' or x['ncomp'] != 2 or x['domain'] != 'ntt'
                or x['scale'] != 2**40 or tuple(x['basis']) != MODULI[bits]
                or target.backend != backend or target.width * 8 != bits):
            raise ValueError('unsupported butterfly site or target')
        selected.append(call.params['site'])
        return SyncHostFunction.ports(symbol=SYMBOL, image=image, entry='run')

    bindings = {(contract.semantic_id, contract.sha256): select}
    opts = dict(kernel_bindings=bindings, allow_research=True, residue_format=f'canonical_u{bits}_le')
    if backend == 'cpu':
        compile_stage2_cpu(s1, model, **opts)
    else:
        compile_stage2_cuda(s1, model, hw_query=target, fuse_pointwise_nvptx=False, **opts)

    report = inspect_bundle(model)
    (plan_id, plan), = report['plans'].items()
    meta = plan['metadata']
    if (selected != [0, 1] or plan['buffer_calls'] != [SYMBOL, SYMBOL] or not plan['dispatch_sites']
            or meta['numerical_status'] != 'Unknown' or meta['resources']['device_kind'] != backend
            or any(s['version'] != 3 for s in meta['host_buffer_sites'])):
        raise RuntimeError('expected two v3 sites and native arithmetic in the research plan')
    # Publish the inference ordinal, not the optional private initializer. HVM1
    # stores its initializer ordinal (0 or 255=none for this emitter) at byte 5.
    data = model.read_bytes()
    code, = (s for s in report['toc'] if s['id'] == meta['vm_code_id'])
    ordinal = int(data[code['offset'] + 5] == 0)
    approval = dict(backend=backend, bits=bits, plan=int(plan_id), ordinal=ordinal,
                    ranks=plan['logical_ranks'], sha256=sha256(data).hexdigest())
    return model, approval


def check_cpu(model, approval):
    from hefra.stage2 import run_cpu_bundle

    bits = approval['bits']
    policy = dict(bundle_sha256=bytes.fromhex(approval['sha256']), residue_format=f'canonical_u{bits}_le',
                  allowlist=CPU_IMPORTS, allow_research=True)
    inputs, expected = vectors(bits)
    with callbacks():
        actual, summary, stats = run_cpu_bundle(model, *inputs, **policy)
    check_results(actual, expected)
    if summary is not None or stats.invocations_completed != 1 or not stats.dispatch_submissions or stats.live_allocations:
        raise RuntimeError('unexpected native execution or cleanup')
    with callbacks(fail=True):
        try:
            run_cpu_bundle(model, *inputs, **policy)
        except RuntimeError as error:
            if 'injected butterfly failure' not in str(error):
                raise
        else:
            raise AssertionError('failed callback published results')
    print(f'PASS CPU u{bits}: six ordered CT2s, one callback/site, failure stops the chain')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--bits', type=int, choices=(32, 64), default=32)
    parser.add_argument('--target', type=Path, help='CUDA target TOML (offline)')
    parser.add_argument('--export', type=Path, help='write a standalone pack to an empty directory')
    parser.add_argument('--image', type=Path, help='use a separately built DSO instead of running make first')
    args = parser.parse_args()
    if args.backend == 'cuda' and not (args.target and args.export):
        parser.error('CUDA export requires --target TOML and --export DIR')
    if args.backend == 'cpu' and args.target:
        parser.error('--target is CUDA-only')
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)
        if any(args.export.iterdir()):
            parser.error('use an empty export directory')

    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        image = args.image
        if image is None:
            # Explicit author build step, not a compile hook or selector side effect.
            subprocess.run(['make', '-C', HERE, args.backend, f'BITS={args.bits}', f'OUT={work}'], check=True)
            image = work / f'{args.backend}-{args.bits}.so'
        model, approval = compile_model(work, args.backend, args.bits, image, args.target)
        if args.image is None:
            image.unlink()  # deployment must use the embedded image
        if args.backend == 'cpu':
            check_cpu(model, approval)
        if args.export:
            shutil.copyfile(model, args.export / model.name)
            shutil.copyfile(HERE / 'verify.py', args.export / 'verify.py')
            (args.export / 'approval.json').write_text(json.dumps(approval, indent=2) + '\n')
            print(f"Exported {args.backend} u{args.bits} to {args.export}; SHA-256 {approval['sha256']}")


if __name__ == '__main__':
    main()
