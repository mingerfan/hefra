"""Research proposal for Stage 1 only. No execution or secret material.

Use compile_stage1(..., allow_research=True, region_candidates=[DoubleHoist()])
with a Q43/P11 real K17 bootstrap graph. All three MLIR views are temporary.
"""
from functools import reduce

from hefra.mlir import ir, inspect_type


def _block(module):
    return module.body.operations[0].regions[0].blocks[0]


def _integer(n, width=64):
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(width), n)


def _reduce(pairs, add):
    return tuple(reduce(add, parts) for parts in zip(*pairs, strict=True))


def _buckets(count):
    # Arguments follow sorted cyclic diagonal offsets: 0..31, then -31..-1.
    # In particular the negative Horner tail starts at (-4, baby 1).
    buckets = {}
    for i in range(count):
        g, b = divmod(i if i < 32 else i-count, 8)
        buckets.setdefault(g, []).append((b, i))
    return buckets


class DoubleHoist:
    policy = 'c2s.double-hybrid-c1-final-pair.v1'

    def match(self, main, template):
        block = _block(template)
        top = [v for v in block.arguments if inspect_type(v.type)['kind'] == 'fhe.ct'][-1]
        for view in block.operations:
            op = view.operation
            if op.name == 'fhe.rescale_next' and inspect_type(op.operands[0].type)['level'] == inspect_type(top.type)['level']:
                return top, op.operands[0]

    def witness(self, reference, stride, module):
        # Direct rotations of the SSE exit, then direct rotations of buckets.
        # The PT arguments are *already* pre-rotated. Never roll them again.
        block = _block(module)
        x, *pts = block.arguments
        ty = _block(reference).operations[-1].operands[0].type

        def rotate(v, i):
            return ir.Operation.create('fhe.rotate', operands=[v], results=[v.type],
                                       attributes={'step': _integer(i*stride, 32)}).result

        def add(x, y):
            return ir.Operation.create('fhe.add', operands=[x, y], results=[ty]).result

        with ir.InsertionPoint(block):
            babies = [x] + [rotate(x, i) for i in range(1, 8)]
            buckets = []
            for g, items in _buckets(len(pts)).items():
                terms = [ir.Operation.create('fhe.mul_plain', operands=[babies[b], pts[i]], results=[ty]).result
                         for b, i in items]
                bucket = reduce(add, terms)
                buckets.append(rotate(bucket, 8*g) if g else bucket)
            ir.Operation.create('func.return', operands=[reduce(add, buckets)])

    def implement(self, module):
        # All parameter types are supplied by L0 after the global KS trial.
        # Only L0 binds refs; this module contains no paths or byte payloads.
        block = _block(module)
        x, *args = block.arguments
        count = sum(inspect_type(v.type)['kind'] == 'rns.pt' for v in args)
        pts, keys = args[:count], args[count:]
        output = ir.FunctionType(module.body.operations[0].attributes['function_type'].value).results[0]

        def poly(v, domain):
            basis = inspect_type(v.type)['basis']
            return ir.Type.parse(f'!rns.poly<ctx=@ctx0, basis=#rns.basis<ids={basis}>, domain={domain}>')

        q, qc = poly(x, 'ntt'), poly(x, 'coeff')
        qp, qpc = poly(pts[0], 'ntt'), poly(pts[0], 'coeff')
        active = inspect_type(keys[0].type)['active_digits']

        def emit(name, *values, ty=qp, **fields):
            return ir.Operation.create('rns.'+name, operands=values, results=[ty], attributes=fields).result

        def digits(c):
            return [emit('ntt', emit('mod_up', c, ty=qpc, digit_idx=_integer(i, 32))) for i in active]

        def project(v):
            return emit('mod_down', emit('intt', v, ty=qpc), ty=qc)

        def add(v, w):
            return emit('poly_add', v, w)

        def switch(residual, ds, key):
            ids = ir.Attribute.parse(f'dense<{active}> : tensor<{len(active)}xi32>')
            u, v = ir.Operation.create('rns.key_switch_inner', operands=[*ds, key], results=[qp, qp],
                                       attributes={'active_digit_ids': ids}).results
            g = _integer(inspect_type(key.type)['galois_elt'])
            return tuple(emit('automorphism', z, galois_elt=g) for z in (add(residual, u), v))

        with ir.InsertionPoint(block):
            c0, c1 = ir.Operation.create('rns.ct_unpack', operands=[x], results=[q, q]).results
            zero = emit('embed_p', c0), emit('embed_p', c1)
            shared = digits(emit('intt', c1, ty=qc))
            babies = [zero] + [switch(zero[0], shared, key) for key in keys[:7]]
            buckets = []
            for j, items in enumerate(_buckets(len(pts)).values()):
                terms = []
                for b, i in items:
                    pt = emit('pt_unpack', pts[i])
                    terms.append(tuple(emit('poly_mul', z, pt) for z in babies[b]))
                u, v = _reduce(terms, add)
                # No Q CT here: u stays in QP; only v is rounded for the KS.
                buckets.append(switch(u, digits(project(v)), keys[6+j]) if j else (u, v))
            final = [emit('ntt', project(z), ty=q) for z in _reduce(buckets, add)]
            ir.Operation.create('func.return', operands=[emit('ct_pack', *final, ty=output)])


class TripleDouble(DoubleHoist):
    """Propose all three intervals, excluding their genuine rescale ops."""
    def match(self, main, template):
        start, _ = super().match(main, template)
        intervals = []
        for view in _block(template).operations:
            op = view.operation
            if op.name == 'fhe.rescale_next' and inspect_type(op.operands[0].type)['level'] == 39-len(intervals):
                intervals.append((start, op.operands[0]))
                start = op.result
                if len(intervals) == 3:
                    return tuple(intervals)


def main():
    import argparse
    from dataclasses import replace
    from benchmarks.ckks_bootstrap.wide import context
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import compile_stage1, verify_rns_artifact

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', help='new Stage 1 artifact directory')
    parser.add_argument('--q43', action='store_true', help='real N=65536; requires several GiB of PT storage')
    args = parser.parse_args()
    ctx = context('q43p11')
    if not args.q43:
        ctx = replace(ctx, N=64, security_profile='test-only-ternary')
    ty = '!fhe.ct<ctx=@ctx0, keyset=@ks0, level=3, ncomp=2, scale=1.099511627776e12:f64>'

    @fhe_func(logN=ctx.N.bit_length()-1, input_types={'x': ty}, input_bounds={'x': 1.})
    def graph(x):
        return fhe.bootstrap(x, real_projection=True, target_level=21)

    a = compile_stage1(graph, args.root, context=ctx, allow_research=True, region_candidates=[DoubleHoist()])
    b = verify_rns_artifact(a.root, allow_research=True)
    print(f'N={ctx.N} {b.manifest["numerical_status"]} {b.root_digest}')


if __name__ == '__main__':
    main()
