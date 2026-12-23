"""Check the default Stage 1 plan or opt in to the private planning passes."""
# Derived from: benchmarks/rns_fusion_demo/run.py
# Check only the reloaded RNS SSA, not Stage 2 fusion or runtime packages.
import argparse
import cmath
import math
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from hefra.bench.planning_demo.model import A, B, CASES, Q, SCALE, build
from hefra.cache import ContentStore
from hefra.mlir import inspect_type
from hefra.stage1 import Stage1Error, compile_stage1, scale_bits, scale_from_bits, verify_rns_artifact
from hefra.stage1._native_encoding import encode_coeffs

# Two constant-polynomial components per input, not encrypted samples.
X, Y = (.125, -.375), (-.3125, .1875)


def evaluate(block, raw, input_scale):
    """Evaluate this fixture in signed coefficients, following the actual SSA."""
    inputs = [tuple(round(v * input_scale) for v in pair) for pair in (X, Y)]
    values = dict(zip(block.arguments, inputs, strict=True))
    for view in block.operations:
        op = view.operation
        args = tuple(values[v] for v in op.operands)
        if op.name == 'func.return':
            output, = args
            return output
        if op.name == 'rns.ct_unpack':
            results, = args
        elif op.name == 'rns.ct_pack':
            results = (args,)
        elif op.name == 'rns.raw_ref':
            data = raw.read_bytes(op.attributes['sha256'].value, 32)
            results = (struct.unpack('<4d', data),)
        elif op.name == 'rns.encode_ckks':
            results = (encode_coeffs(args[0], inspect_type(op.result.type)['scale'], 8),)
        elif op.name in ('rns.pt_unpack', 'rns.intt', 'rns.ntt', 'builtin.unrealized_conversion_cast'):
            results = args
        elif op.name == 'rns.poly_mul':
            scalar, weight = args
            results = (tuple(scalar * c for c in weight),)
        elif op.name == 'rns.poly_add':
            results = (tuple(a + b for a, b in zip(*args, strict=True)),)
        elif op.name == 'rns.rescale_last':
            results = (tuple((c + Q[-1] // 2) // Q[-1] for c in args[0]),)
        else:
            raise ValueError(f'unexpected RNS smoke operation: {op.name}')
        values.update(zip(op.results, results, strict=True))
    raise ValueError('missing return')


def check(artifact, case, input_scale):
    checked = verify_rns_artifact(artifact.root)
    if checked.root_digest != artifact.root_digest or not checked.module.operation.verify():
        raise ValueError(f'{case}: invalid Stage 1 handoff')
    fn, = checked.module.body.operations
    block, = fn.regions[0].blocks
    interface = checked.manifest['interface']
    ports = [(tuple(p['basis']), p['ncomp'], p['scale_bits'])
             for p in (*interface['inputs'], *interface['outputs'])]
    bits = '425fffffffe21000' if case == 'late_low' else '426fffffffe21000'
    rescales = sum(op.operation.name == 'rns.rescale_last' for op in block.operations)
    if (ports != [(Q, 2, scale_bits(input_scale))] * 2 + [(Q[:2], 2, bits)] or
            rescales != (4 if case in ('default', 'early') else 2)):
        raise ValueError(f'{case}: unexpected {ports=}, {rescales=}')

    # Keep checked (the Module owner) alive for all borrowed SSA handles.
    output = evaluate(block, ContentStore(checked.root / 'raw'), input_scale)
    output_scale = scale_from_bits(bits)
    errors = []
    for coeffs, x, y in zip(output, X, Y, strict=True):
        for i, (a, b) in enumerate(zip(A, B, strict=True)):
            root = cmath.exp(1j * math.pi * pow(5, i, 16) / 8)
            actual = sum(c * root**j for j, c in enumerate(coeffs)) / output_scale
            errors.append(abs(actual - (x * a + y * b)))
    if not all(math.isfinite(e) and e < 1e-7 for e in errors):
        raise ValueError(f'{case}: component slot errors: {errors}')
    print(f'{case}: scale_bits={bits} rescale_last={rescales} max_slot_error={max(errors):.3g}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--allow-research', action='store_true', help='run the private strict scale policies')
    parser.add_argument('--out', type=Path, help='retain .s1 artifacts in a new directory')
    args = parser.parse_args()
    model, context, profile = build()
    input_scale = context.ladder(profile.bottom_scale)[-1]
    with TemporaryDirectory() as tmp:
        root = args.out or Path(tmp)
        if args.out:
            root.mkdir(parents=True, exist_ok=False)
        if not args.allow_research:
            artifact = compile_stage1(model, root / 'default.s1', context=context, profile=profile)
            check(artifact, 'default', input_scale)
            return

        from hefra.bench.planning_demo import register_passes
        from hefra.stage1 import Planning

        register_passes()

        def compile_policy(case):
            planning = Planning(passes=(f'{SCALE}{{policy={case}}}',), scale='strict')
            return compile_stage1(model, root / f'{case}.s1', context=context, profile=profile,
                                  planning=planning, allow_research=True)

        for case in CASES:
            check(compile_policy(case), case, input_scale)
        try:
            compile_policy('too_low')
        except Stage1Error as exc:
            if 'outside drift band' not in str(exc) or (root / 'too_low.s1').exists():
                raise
            print('too_low: rejected outside drift band; no artifact published')
        else:
            raise ValueError('Stage 1 accepted too_low')


if __name__ == '__main__':
    main()
