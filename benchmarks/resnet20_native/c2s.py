"""Three-layer real Q43 C2S proposal. L0 owns the PT and EVK bindings."""
# Derived from: benchmarks/ckks_bootstrap/c2s_layer0_double_region.py
# Only the complete three-layer policy is offered for the full network.
from functools import reduce

from hefra.mlir import ir, inspect_type
from hefra.stage1._native_c2s_plan import template_only


def _block(module):
    return module.body.operations[0].regions[0].blocks[0]


def _integer(n, width=64):
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(width), n)


def _reduce(pairs, add):
    return tuple(reduce(add, parts) for parts in zip(*pairs, strict=True))


def _buckets(count):
    # Cyclic diagonal order: 0..31, then -31..-1 (negative giant steps).
    buckets = {}
    for i in range(count):
        g, b = divmod(i if i < 32 else i-count, 8)
        buckets.setdefault(g, []).append((b, i))
    return buckets


class TripleDouble:
    policy = 'c2s.double-hybrid-c1-final-pair.v1'
    match = template_only

    def match_template(self, template):
        block = _block(template)
        start = [v for v in block.arguments if inspect_type(v.type)['kind'] == 'fhe.ct'][-1]
        intervals = []
        for view in block.operations:
            op = view.operation
            if op.name == 'fhe.rescale_next' and inspect_type(op.operands[0].type)['level'] == 39-len(intervals):
                intervals.append((start, op.operands[0]))
                start = op.result
                if len(intervals) == 3:
                    return tuple(intervals)

    def witness(self, reference, stride, module):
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
                # Keep u in QP and round only the giant-step KS input v.
                buckets.append(switch(u, digits(project(v)), keys[6+j]) if j else (u, v))
            final = [emit('ntt', project(z), ty=q) for z in _reduce(buckets, add)]
            ir.Operation.create('func.return', operands=[emit('ct_pack', *final, ty=output)])
