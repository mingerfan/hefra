"""Compile CPU plans and check their logical Flow outputs; never self-pin a bundle."""
import argparse
import cmath
import json
import math
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from hefra.bench.rns_fusion_demo import register_passes
from hefra.bench.rns_fusion_demo.model import A, B, CASES, PASS, Q, build
from hefra.cache import ContentStore
from hefra.mlir import inspect_type, ir
from hefra.stage1 import compile_stage1, scale_bits, scale_from_bits, verify_rns_artifact
from hefra.stage1._native_encoding import encode_coeffs
from hefra.stage2 import compile_stage2_cpu, inspect_bundle, run_cpu_bundle

U64 = 'canonical_u64_le'
# Each input has two *constant polynomial* components, not an encryption.
X, Y = (.125, -.375), (-.3125, .1875)


def host(module):
    if not module.operation.verify():
        raise ValueError('MLIR verification failed')
    fn, = (op for op in module.body.operations if op.operation.name == 'func.func')
    block, = fn.regions[0].blocks
    return block


def evaluate(module, inputs, raw):
    """Follow the emitted SSA, including both calls to the shared early add.

    Keep signed coefficients throughout (so NTT/INTT are changes of view).
    Here the first factor is always a constant polynomial and no coefficient
    approaches half the product of the working primes. Not a general evaluator.
    """
    symbols = ir.SymbolTable(module.operation)

    def run(block, arguments):
        values = dict(zip(block.arguments, arguments, strict=True))
        for view in block.operations:
            op = view.operation
            name = op.name
            args = tuple(values[v] for v in op.operands)
            if name == 'func.return':
                return args
            if name == 'rns.ct_unpack':
                results, = args
            elif name == 'rns.ct_pack':
                results = (args,)
            elif name == 'rns.raw_ref':
                data = raw.read_bytes(op.attributes['sha256'].value, 32)
                results = (struct.unpack('<4d', data),)
            elif name == 'rns.encode_ckks':
                results = (encode_coeffs(args[0], inspect_type(op.result.type)['scale'], 8),)
            elif name in ('rns.pt_unpack', 'rns.intt', 'rns.ntt', 'builtin.unrealized_conversion_cast'):
                results = args
            elif name in ('rns.poly_mul', 'rns.poly_madd'):
                scalar, weight, *rest = args
                if type(scalar) is not int or len(weight) != 8:
                    raise ValueError('expected a constant component times an encoded weight')
                product = tuple(scalar * c for c in weight)
                results = (add(product, rest[0]) if rest else product,)
            elif name == 'rns.poly_add':
                results = (add(*args),)
            elif name == 'rns.rescale_last':
                results = (tuple((c + Q[-1] // 2) // Q[-1] for c in args[0]),)
            elif name == 'arith.constant':
                results = (int(op.attributes['value']),)
            elif name == 'flow.dispatch':
                symbol, entry = op.attributes['callee'].value
                fn = ir.SymbolTable(symbols[symbol].operation)[entry]
                results = run(fn.regions[0].blocks[0], args[7:])  # six grid/block dims + smem
            else:
                raise ValueError(f'unexpected smoke op: {name}')
            values.update(zip(op.results, results, strict=True))
        raise ValueError('missing return')

    def add(a, b):
        return tuple(x + y for x, y in zip(a, b, strict=True))

    output, = run(host(module), inputs)
    return output


def check_slots(output, scale):
    errors = []
    for coeffs, x, y in zip(output, X, Y, strict=True):
        for i, (a, b) in enumerate(zip(A, B, strict=True)):
            root = cmath.exp(1j * math.pi * pow(5, i, 16) / 8)
            actual = sum(c * root**j for j, c in enumerate(coeffs)) / scale
            errors.append(abs(actual - (x*a + y*b)))
    if not all(math.isfinite(e) and e < 1e-7 for e in errors):
        raise ValueError(f'component slot errors: {errors}')
    return max(errors)


def edges(block, early):
    """Identify absorbed products by input and component, not MADD counts."""
    def source(value, *, product):
        if product:
            mul = value.owner.operation
            if mul.name != 'rns.poly_mul':
                raise ValueError('expected remaining product')
            value = mul.operands[0]
        unpack = value.owner.operation
        if unpack.name != 'rns.ct_unpack':
            raise ValueError('expected unpacked input')
        return list(unpack.results).index(value), list(block.arguments).index(unpack.operands[0])

    found = {}
    calls = 0
    for view in block.operations:
        op = view.operation
        calls += op.name == 'flow.dispatch'
        if op.name not in ('rns.poly_add', 'rns.poly_madd'):
            continue
        fused = op.name == 'rns.poly_madd'
        i, left = source(op.operands[0], product=not fused)
        j, right = source(op.operands[-1], product=True)
        if i != j or i in found or {left, right} != {0, 1}:
            raise ValueError('unexpected component or input binding')
        found[i] = 'LR'[left] if fused else '-'
    if early and not found and calls == 2:
        return 'outlined'
    if early or calls or set(found) != {0, 1}:
        raise ValueError(f'unexpected host graph: {found=}, {calls=}')
    return found[0] + found[1]


def execute(bundle, pin, inputs, output, author):
    """Optional native check. The caller supplies the independent approval."""
    from hefra.stage1._native_ntt import ntt

    grants = ('hal.upload', 'hal.download_like', 'hal.download_results', 'hal.copy', 'param.load',
              'hal.dispatch', 'hal.dispatch_c1', 'hal.dispatch_c2', 'hal.dispatch_c3', 'hal.dispatch_c4',
              'hal.dispatch_range')
    words = [[c % q for c in ct for q in Q for _ in range(8)] for ct in inputs]
    expected = [v for part in output for q in Q[:2] for v in ntt([c % q for c in part], q)]
    actual, _, stats = run_cpu_bundle(bundle, *words, bundle_sha256=bytes.fromhex(pin),
                                      allowlist=grants, residue_format=U64, output_words=32,
                                      param_store_dir=bundle.parent / 'params', allow_research=author)
    if (len(expected) != 32 or list(actual) != expected or stats.live_allocations != 0
            or stats.invocations_completed != 1 or not stats.dispatch_submissions):
        raise ValueError(f'{bundle}: CPU invocation, residue or cleanup mismatch')


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}


def smoke(root, case, allow_research, pins):
    model, context, profile = build(case)
    s1 = compile_stage1(model, root / case / 'model.s1', context=context, profile=profile)
    original = snapshot(s1.root)
    checked = verify_rns_artifact(s1.root)
    block = host(checked.module)
    early = case == 'early'
    interface = checked.manifest['interface']
    scale = context.ladder(profile.bottom_scale)[-1]
    bits = '425fffffffe21000' if case == 'late_low' else '426fffffffe21000'
    ports = [(tuple(p['basis']), p['ncomp'], p['domain'], p['scale_bits'])
             for p in (*interface['inputs'], *interface['outputs'])]
    expected_ports = [(Q, 2, 'ntt', scale_bits(scale))] * 2 + [(Q[:2], 2, 'ntt', bits)]
    rescales = sum(op.operation.name == 'rns.rescale_last' for op in block.operations)
    adds = sum(op.operation.name == 'rns.poly_add' for op in block.operations)
    if (s1.root_digest != checked.root_digest or ports != expected_ports or checked.manifest['evks']
            or adds != 2 or rescales != (4 if early else 2)):
        raise ValueError(f'{case}: unexpected Stage 1 handoff: {ports=}, {rescales=}, {adds=}')
    raw = ContentStore(s1.root / 'raw')
    inputs = [tuple(round(x * scale) for x in pair) for pair in (X, Y)]
    reference = evaluate(checked.module, inputs, raw)
    print(f'{case}: scale_bits={bits} rescale_last={rescales} root={s1.root_digest}')

    variants = ('off', 'builtin', 'author') if allow_research else ('off', 'builtin')
    for variant in variants:
        author = variant == 'author'
        key = f'{case}/{variant}'
        dst = root / key
        dst.mkdir()
        policy = dict(madd='static' if variant == 'builtin' else 'off', multi_mac='off',
                      ntt_rescale='off', ntt_mod_down='off')
        report = {}
        bundle = compile_stage2_cpu(s1.root, dst / 'model.hefra', param_store_dir=dst / 'params',
                                    ir_dump_dir=dst / 'ir', report=report, residue_format=U64,
                                    encode_route='coeff', stage2_fusions=policy,
                                    extra_passes=(PASS,) if author else (), allow_research=author)
        plan, = inspect_bundle(bundle)['plans'].values()
        meta = plan['metadata']
        if (bool(int(meta['feature_bits']) & 4) != author
                or meta['numerical_status'] != ('Unknown' if author else 'Proven Safe')
                or report.get('research_passes', []) != ([PASS] if author else [])):
            raise ValueError(f'{key}: unexpected research state')
        with checked.module.context:
            flow = ir.Module.parse((dst / 'ir/logical.flow.mlir').read_text())
            actual_edges = edges(host(flow), early)
            output = evaluate(flow, inputs, raw)
        wanted = 'outlined' if early else {'off': '--', 'builtin': 'LL', 'author': 'RR'}[variant]
        if actual_edges != wanted or output != reference:
            raise ValueError(f'{key}: expected {wanted} and exact Stage 1 coefficients; got {actual_edges}, {output}')
        error = check_slots(output, scale_from_bits(bits))
        if pins is not None:
            execute(bundle, pins[key], inputs, output, author)
        if snapshot(s1.root) != original or verify_rns_artifact(s1.root).root_digest != checked.root_digest:
            raise ValueError(f'{key}: Stage 1 handoff changed')
        print(f'  {variant}: edges={actual_edges} max_slot_error={error:.3g} '
              f'status={meta["numerical_status"]} CPU={"32/32" if pins is not None else "not executed"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--allow-research', action='store_true', help='also run the private Flow pass')
    parser.add_argument('--out', type=Path, help='retain artifacts in a new directory for inspection')
    parser.add_argument('--cpu-pins', type=Path, help='also execute with independent, reviewed CPU bundle pins (JSON)')
    args = parser.parse_args()
    pins = json.loads(args.cpu_pins.read_bytes()) if args.cpu_pins else None
    if args.cpu_pins and not isinstance(pins, dict):
        parser.error('--cpu-pins requires a JSON object')
    register_passes()
    with TemporaryDirectory() as tmp:
        root = args.out or Path(tmp)
        if args.out:
            root.mkdir(parents=True, exist_ok=False)
        bad, context, profile = build('too_low')
        try:
            compile_stage1(bad, root / 'bad.s1', context=context, profile=profile)
        except ValueError as exc:
            if 'outside drift band' not in str(exc) or (root / 'bad.s1').exists():
                raise
            print('too_low: rejected outside drift band')
        else:
            raise ValueError('Stage 1 accepted too_low')
        for case in CASES:
            smoke(root, case, args.allow_research, pins)


if __name__ == '__main__':
    main()
