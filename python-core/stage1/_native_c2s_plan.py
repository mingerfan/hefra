"""One experimental, closed C2S0 candidate in a whole-graph Stage 1 trial."""
from collections import Counter
from dataclasses import dataclass, replace
from io import BytesIO

from ..mlir import ir
from ._native_c2s import BABY, COUNT, POLICY, REFERENCE_OPS, anchors, bind_qp, control, pt_type, scales, terms
from ._native_c2s_verify import validate
from ._native_data import Stage1Error, feasible, require, scale_bits
from ._native_mlir import attr, crypto_attr, ct_type, info, pt_type as fhe_pt, unpack
from ._native_s2c_first import Q43, SMALL
from .nonlinear import digest


def snapshot(module):
    data = BytesIO()
    module.operation.write_bytecode(data)
    return data.getvalue()


def _block(module):
    return module.body.operations[0].regions[0].blocks[0]


def _shell(ctx, inputs, output, *, rns=False):
    m = ir.Module.create()
    if rns:
        m.operation.attributes['rns.crypto_context'] = attr(ctx.to_dict())
    else:
        m.operation.attributes['fhe.crypto_context'] = crypto_attr(ctx)
    sig = ir.FunctionType.get(inputs, [output])
    with ir.InsertionPoint(m.body):
        fn = ir.Operation.create('func.func', regions=1, attributes={
            'sym_name': attr('c2s0'), 'sym_visibility': attr('private'), 'function_type': ir.TypeAttr.get(sig)})
        fn.regions[0].blocks.append(*inputs)
    return m


def _signature(m):
    require(len(m.body.operations) == 1 and not m.body.arguments, 'C2S private module layout')
    fn = m.body.operations[0].operation
    require(fn.name == 'func.func' and len(fn.regions[0].blocks) == 1, 'C2S private single-block function')
    return dict(m.operation.attributes.items()), dict(fn.attributes.items())


def _invoke(callback, *args, readonly=()):
    # Invalid IR, exceptions (including a forged PlanningUnsat), or mutation
    # of read-only copies are never interpreted as candidate infeasibility.
    before = [snapshot(m) for m in readonly]
    try:
        result = callback(*args)
        require(before == [snapshot(m) for m in readonly], 'C2S proposal changed its input graph')
        return result
    except Exception as exc:
        raise Stage1Error(f'C2S proposal failed: {exc}') from exc


def _emit(callback, shell, *args, readonly=()):
    signature = _signature(shell)
    # Shadow any ambient caller insertion point, including during inlining.
    with ir.InsertionPoint(_block(shell)):
        require(_invoke(callback, *args, shell, readonly=readonly) is None, 'C2S unexpected proposal output')
    try:
        shell.operation.verify()
        require(_signature(shell) == signature, 'C2S changed context or private signature')
        # Never splice operations or retain handles owned by an extension.
        return ir.Module.parse(snapshot(shell))
    except Exception as exc:
        raise Stage1Error(f'invalid C2S private module: {exc}') from exc


def _cut(block, pre):
    """The authorized convex interval is exactly SSE exit -> first rescale."""
    _, top = (v for v in block.arguments if info(v.type)['kind'] == 'fhe.ct')
    ops = [v.operation for v in block.operations][pre:]
    tail = next((i for i, op in enumerate(ops) if op.name == 'fhe.rescale_next'), None)
    require(tail == REFERENCE_OPS and ops[tail].operands[0] == ops[tail-1].result, 'C2S Reference extent')
    layer = ops[:tail]
    selected = set(layer)
    pts = [v for v in block.arguments if info(v.type)['kind'] == 'fhe.pt']
    used = {op.operands[1] for op in layer if op.name == 'fhe.mul_plain'}
    indices = tuple(i for i, v in enumerate(pts) if v in used)
    require(len(used) == len(indices) == COUNT, 'C2S needs 32 original PT arguments')
    inputs = [top, *(pts[i] for i in indices)]
    live = set(inputs)
    for op in layer:
        require(all(v in live for v in op.operands) and len(op.results) == 1, 'C2S non-convex input')
        live.add(op.result)
    require(all(all(u.owner in selected for u in v.uses) for v in live-{layer[-1].result}) and
            [u.owner for u in layer[-1].result.uses] == [ops[tail]], 'C2S Reference escape')
    return layer, inputs, indices


def _extract(ctx, block, pre):
    layer, inputs, indices = _cut(block, pre)
    s, p, y = scales(ctx)
    level = len(ctx.basis_at_level)-1
    types = [ct_type(level=level, scale=s)] + [fhe_pt(level=level, scale=p)]*COUNT
    output = ct_type(level=level, scale=y)
    require([v.type for v in inputs] == types and layer[-1].result.type == output, 'C2S Reference scale or level')
    ref = _shell(ctx, types, output)
    b = _block(ref)
    values = dict(zip(inputs, b.arguments, strict=True))
    with ir.InsertionPoint(b):
        for op in layer:
            values[op.result] = ir.Operation.create(op.name, operands=[values[v] for v in op.operands],
                    results=[op.result.type], attributes=dict(op.attributes.items())).result
        ir.Operation.create('func.return', operands=[values[layer[-1].result]])
    ref.operation.verify()
    return ref, indices


def _linear(m, ctx, *, witness):
    """Read typed ordinary FHE. No physical QP semantics in this algebra."""
    from ._native_analysis import _hard_gate
    from ._native_contracts import DEFAULT_CUSTOM_CALLS
    from ._native_data import Profile
    from .nonlinear import DEFAULT_RECIPES
    args, ops, returns, _, _, _ = _hard_gate(m, ctx, Profile(), DEFAULT_CUSTOM_CALLS, False, DEFAULT_RECIPES)
    x, *pts = args
    require(len(pts) == COUNT and len(returns) == 1 and len(ops) == REFERENCE_OPS and
            not _block(m).operations[-1].attributes, 'C2S FHE signature or coverage')
    slots = ctx.N//2
    # A value is either an unweighted rotated source or a multiset of
    # weighted terms. Propagate the PT shift as well as the source shift.
    shifts, sums, switches = {x: 0}, {}, []
    stride = ctx.N//64
    for op in ops:
        require(len(op.results) == 1 and list(op.result.uses) and
                set(op.attributes) == ({'step'} if op.name == 'fhe.rotate' else set()), 'invalid C2S FHE operation')
        a = op.operands[0]
        if op.name == 'fhe.rotate':
            step = unpack(op.attributes['step']) % slots
            require(step, 'C2S identity switch')
            origin = 0
            if a in shifts:
                if witness:
                    require(a == x, 'C2S Witness baby must read SSE exit')
                else:
                    require(step == stride and shifts[a] == len(switches)*stride,
                            'C2S Reference must have serial babies')
                shifts[op.result] = (shifts[a]+step) % slots
            else:
                require(a in sums, 'invalid C2S rotation source')
                if witness:
                    origin = step//(BABY*stride)
                    start = origin*BABY
                    expect = Counter(('sse.exit', b*stride, start+b, 0) for b in range(BABY))
                    require(origin and sums[a] == expect, 'C2S Witness giant source bucket')
                else:
                    require(step == BABY*stride, 'C2S Reference giant Horner step')
                sums[op.result] = Counter((src, (r+step) % slots, pt, (p+step) % slots)
                                          for src, r, pt, p in sums[a].elements())
            switches.append((origin, pow(5, step, 2*ctx.N)))
        elif op.name == 'fhe.mul_plain':
            pt = op.operands[1]
            require(a in shifts and pt in pts, 'C2S expects an original PT')
            sums[op.result] = Counter([('sse.exit', shifts[a], pts.index(pt), 0)])
        else:
            require(op.name == 'fhe.add' and all(v in sums for v in op.operands), 'unexpected C2S linear operator')
            sums[op.result] = sums[a] + sums[op.operands[1]]
            require(sums[op.result].total() <= COUNT, 'C2S excessive multiplicity')
    require(returns[0] in sums, 'missing C2S linear output')
    if witness:
        require(tuple(switches) == anchors(ctx), 'C2S Witness switch source or step')
    return sums[returns[0]], tuple(switches)


@dataclass(frozen=True)
class Region:
    reference: bytes
    witness: bytes
    indices: tuple
    switches: tuple
    record: dict
    implementation: bytes | None = None

    def replay(self, ctx, plan, block):
        ref, indices = _extract(ctx, block, plan.pre_steps)
        witness = ir.Module.parse(self.witness)
        actual, switches = _linear(witness, ctx, witness=True)
        require(snapshot(ref) == self.reference and indices == self.indices and
                _signature(ref) == _signature(witness) and switches == self.switches and
                actual == _linear(ref, ctx, witness=False)[0] == terms(ctx, 'sse.exit') and
                self.record == control(ctx, plan.symbol), 'C2S frozen Reference/Witness mismatch')
        return switches

    def detach(self, module, plan):
        # A fresh formal forces conversion to explicitly unpack the result
        # before the REAL rescale. The asymmetric pair never has a CT type.
        b = _block(module)
        layer, _, _ = _cut(b, plan.pre_steps)
        result = layer[-1].result
        result.replace_all_uses_with(b.add_argument(result.type, ir.Location.unknown()))
        for op in reversed(layer):
            op.erase()
        module.body.operations[0].attributes['function_type'] = ir.TypeAttr.get(ir.FunctionType.get(
            [v.type for v in b.arguments], [v.type for v in b.operations[-1].operands]))
        module.operation.verify()

    def _ports(self, ctx, bindings):
        from ._native_sse import _ct
        from ._native_templates import _evk_fields
        sites = [p for p in bindings.sites if p.requirement.scope == self.record['scope']]
        require(len(sites) == len(self.switches) and all(not bindings.width(p) for p in sites), 'C2S fixed KS only')
        s, _, y = scales(ctx)
        q = ctx.basis_at_level[-1]
        source = _ct(q, 'ks0', s)
        keys = [_evk_fields(source, p, bindings.scheme) for p in sites]
        types = [source, *([pt_type(ctx)]*COUNT), *(t for t, _ in keys)]
        return _shell(ctx, types, _ct(q, 'ks0', y), rns=True), keys

    @staticmethod
    def _check(ctx, impl):
        block = _block(impl)
        *body, ret = [v.operation for v in block.operations]
        require(ret.name == 'func.return' and not ret.attributes and len(ret.operands) == 1, 'invalid C2S return')
        result = ret.operands[0]
        x, *params = block.arguments
        validate(ctx, body, x, result, params[:COUNT], params[COUNT:])
        return x, params, body, ret, result

    def inline(self, ctx, bindings, raised, output, literals, staged, anchor):
        shell, keys = self._ports(ctx, bindings)
        impl = ir.Module.parse(self.implementation)
        require(_signature(impl) == _signature(shell), 'C2S frozen port mismatch')
        x, params, body, ret, result = self._check(ctx, impl)
        require(x.type == raised.type and result.type == output.type, 'C2S handoff mismatch')
        x.replace_all_uses_with(raised)
        body[0].move_before(anchor)
        with ir.InsertionPoint(anchor):
            refs = bind_qp(ctx, [literals[i] for i in self.indices], staged)
            refs.extend(ir.Operation.create('rns.evk_ref', results=[ty], attributes=a).result for ty, a in keys)
        for formal, value in zip(params, refs, strict=True):
            formal.replace_all_uses_with(value)
        ret.erase()
        for op in body[1:]:
            op.move_before(anchor)
        output.replace_all_uses_with(result)


def implement(main, bindings, ctx, switches, candidate):
    """After Gate 1A, before cache lookup. Retain no extension object."""
    plan, = bindings.plans
    original = snapshot(main)
    try:
        shell, _ = plan.region._ports(ctx, switches)
        impl = _emit(candidate.implement, shell)
        plan.region._check(ctx, impl)
        require(snapshot(main) == original, 'C2S changed original graph')
        frozen = replace(plan.region, implementation=snapshot(impl))
        return replace(bindings, plans=(replace(plan, region=frozen),))
    except Exception as exc:
        raise Stage1Error(f'C2S Implementation: {exc}') from exc


def propose(main, bindings, ctx, candidate):
    """Only called after the *whole* outer graph has been level/scale planned."""
    from ._native_bootstrap import _PROFILE
    feasible(ctx.context_id in (SMALL, Q43[0]) and len(bindings.plans) == 1,
             'C2S Region requires one Q43/P11 or N64 refresh')
    plan, = bindings.plans
    feasible(plan.contract.real_projection and plan.contract.profile.k == 17 and
             plan.input_scale_bits == scale_bits(2.**40), 'C2S requires the fixed K17 real profile')
    require(getattr(candidate, 'policy', None) == POLICY, 'unknown C2S rounding policy')
    original = snapshot(main)
    graph, template = ir.Module.parse(original), ir.Module.parse(plan.body)
    with ir.InsertionPoint(graph.body):
        match = _invoke(candidate.match, graph, template, readonly=(graph, template))
    feasible(match is not None, 'C2S candidate declined')
    block = _block(template)
    layer, inputs, _ = _cut(block, plan.pre_steps)
    require(type(match) is tuple and match == (inputs[0], layer[-1].result), 'unauthorized C2S Region boundary')
    ref, indices = _extract(ctx, block, plan.pre_steps)
    expected, _ = _linear(ref, ctx, witness=False)
    require(expected == terms(ctx, 'sse.exit'), 'C2S Reference terms differ')
    reference = snapshot(ref)
    shell = _shell(ctx, [v.type for v in inputs], layer[-1].result.type)
    witness = _emit(candidate.witness, shell, ref, ctx.N//64, readonly=(ref,))
    actual, switches = _linear(witness, ctx, witness=True)
    require(actual == expected, 'C2S Witness and Reference terms differ')
    require(snapshot(main) == original, 'C2S changed original graph')
    region = Region(reference, snapshot(witness), indices, switches, control(ctx, plan.symbol))
    updated = replace(plan, region=region)
    # Rebind only the authorized declaration, before the outer input digest
    # and KS resources are frozen. All other calls/ports remain untouched.
    decl, = [op for op in main.body.operations if unpack(op.attributes['sym_name']) == plan.symbol]
    require(decl.attributes[_PROFILE] == attr(digest(plan.manifest())), 'C2S changed original declaration')
    decl.attributes[_PROFILE] = attr(digest(updated.manifest()))
    return replace(bindings, plans=(updated,))
