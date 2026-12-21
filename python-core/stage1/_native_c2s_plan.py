"""Check isolated C2S proposals, then bind unique private RNS definitions."""
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from inspect import getattr_static
from io import BytesIO
import os
from types import MethodType

from .._native.inspect_cache import active_scope
from ..mlir import ir
from . import _cpp_stage1 as cpp
from ._native_c2s import BABY, POLICY, Layer, bind_qp, layers
from ._native_c2s_verify import implementation_digest, validate
from ._native_data import CryptoContext, Stage1Error, feasible, require, scale_from_bits
from ._native_mlir import attr, crypto_attr, ct_type, info, pt_type as fhe_pt, unpack
from ._native_s2c_first import Q43, SIGNED512, SMALL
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
            'sym_name': attr('c2s'), 'sym_visibility': attr('private'), 'function_type': ir.TypeAttr.get(sig)})
        fn.regions[0].blocks.append(*inputs)
    return m


def _signature(m):
    require(len(m.body.operations) == 1 and not m.body.arguments, 'C2S private module layout')
    fn = m.body.operations[0].operation
    require(fn.name == 'func.func' and len(fn.regions[0].blocks) == 1, 'C2S private single-block function')
    return dict(m.operation.attributes.items()), dict(fn.attributes.items())


def _invoke(callback, *args, readonly=()):
    before = [snapshot(m) for m in readonly]
    try:
        result = callback(*args)
        require(before == [snapshot(m) for m in readonly], 'C2S proposal changed its input graph')
        return result
    except Exception as exc:
        # Even a forged PlanningUnsat is a producer error, not a decline.
        raise Stage1Error(f'C2S proposal failed: {exc}') from exc


def template_only(self, main, template):
    """Opt in with ``match = template_only`` and implement ``match_template(self, template)``.

    Return boundaries in this site's read-only template, or None to decline.
    Keep the two-argument adapter for direct callers and super().match(...).
    Even the implicit insertion point belongs to the disposable template.
    """
    with ir.InsertionPoint(template.body):
        return self.match_template(template)


_TEMPLATE_ONLY_CODE = template_only.__code__


def _match(candidate, original, body):
    # Resolve afresh at every site. Don't probe legacy descriptors or dynamic
    # attribute hooks outside their original graph insertion point. A wrapper
    # (even functools.wraps), class override or instance replacement needs main.
    cls = type(candidate)
    if (os.environ.get('HEFRA_E1_REUSE') != '0' and type(cls) is type and
            getattr_static(cls, 'match', None) is template_only and
            getattr_static(cls, '__getattribute__') is object.__getattribute__):
        callback = candidate.match
        if (type(callback) is MethodType and callback.__self__ is candidate and callback.__func__ is template_only and
                callback.__func__.__code__ is _TEMPLATE_ONLY_CODE):
            template = ir.Module.parse(body)
            return template, _invoke(callback, None, template, readonly=(template,))
    graph, template = ir.Module.parse(original), ir.Module.parse(body)
    with ir.InsertionPoint(graph.body):
        return template, _invoke(candidate.match, graph, template, readonly=(graph, template))


def _emit(callback, shell, *args, readonly=()):
    signature = _signature(shell)
    with ir.InsertionPoint(_block(shell)):
        require(_invoke(callback, *args, shell, readonly=readonly) is None, 'C2S unexpected proposal output')
    try:
        shell.operation.verify()
        require(_signature(shell) == signature, 'C2S changed context or private signature')
        return ir.Module.parse(snapshot(shell))  # never splice extension-owned IR
    except Exception as exc:
        raise Stage1Error(f'invalid C2S private module: {exc}') from exc


def _cut(block, start, spec):
    ops = [v.operation for v in block.operations]
    end = start+spec.extent
    layer = ops[start:end]
    require(ops[end].name == 'fhe.rescale_next' and ops[end].operands[0] == layer[-1].result,
            'C2S Reference extent')
    cts, pts = [], []
    for v in block.arguments:
        kind = info(v.type)['kind']
        if kind == 'fhe.ct':
            cts.append(v)
        elif kind == 'fhe.pt':
            pts.append(v)
    _, top = cts
    source = ops[start-1].result if spec.index else top
    selected = set(layer)
    used = {op.operands[1] for op in layer if op.name == 'fhe.mul_plain'}
    indices = tuple(i for i, v in enumerate(pts) if v in used)
    require(len(used) == len(indices) == spec.count, 'C2S original PT arguments')
    inputs = [source, *(pts[i] for i in indices)]
    live = set(inputs)
    for op in layer:
        require(all(v in live for v in op.operands) and len(op.results) == 1, 'C2S non-convex input')
        live.add(op.result)
    require(all(all(u.owner in selected for u in v.uses) for v in live-{layer[-1].result}) and
            [u.owner for u in layer[-1].result.uses] == [ops[end]], 'C2S Reference escape')
    return layer, inputs, indices


def _extract(ctx, block, start, spec):
    layer, inputs, indices = _cut(block, start, spec)
    s, p, y = spec.scales
    types = [ct_type(level=spec.level, scale=s)] + [fhe_pt(level=spec.level, scale=p)]*spec.count
    output = ct_type(level=spec.level, scale=y)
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
    return ref, indices, (inputs[0], layer[-1].result)


def _linear(m, ctx, spec, *, witness):
    """Read typed ordinary FHE; propagate source AND pre-rotated PT shifts."""
    from ._native_analysis import _hard_gate
    from ._native_contracts import DEFAULT_CUSTOM_CALLS
    from ._native_data import Profile
    from .nonlinear import DEFAULT_RECIPES
    args, ops, returns, _, _, _ = _hard_gate(m, ctx, Profile(), DEFAULT_CUSTOM_CALLS, False, DEFAULT_RECIPES)
    x, *pts = args
    require(len(pts) == spec.count and len(returns) == 1 and len(ops) == spec.extent and
            not _block(m).operations[-1].attributes, 'C2S FHE signature or coverage')
    # The registered verifier, hard gate and signature checks above run even
    # on hits. Reuse only the pure expansion of this exact isolated module,
    # never an SSA value, mutable Counter, callback result or authorization.
    scope = active_scope()
    if (scope is None or os.environ.get('HEFRA_E1_REUSE') == '0' or cpp.backend() != 'native' or
            type(ctx) is not CryptoContext or type(spec) is not Layer or type(witness) is not bool or
            (scope.ctx is not None and scope.ctx is not m.context) or
            not all(type(n) is int for n in (spec.index, spec.stride, spec.slots)) or spec.index not in (0, 1, 2)):
        return _expand(x, pts, ops, returns[0], ctx, spec, witness)
    # The bytecode includes the actual checked crypto context and all typed
    # operands, scales and attributes. Only these Layer fields affect expansion;
    # literal roots and the per-site control are independently checked outside.
    slot = _expand, spec.index, witness
    data = snapshot(m)
    key = ctx.context_id, spec.stride, spec.slots, data
    prior = scope.pt_refs.get(slot)
    if prior is not None and prior[0] is m.context and prior[1] == key:
        return Counter(prior[2])
    result = _expand(x, pts, ops, returns[0], ctx, spec, witness)
    if len(data) <= 64 << 10:  # at most one small snapshot per role and layer
        scope.pt_refs[slot] = m.context, key, tuple(result.elements())
    return result


def _expand(x, pts, ops, output, ctx, spec, witness):
    slots, stride = spec.slots, spec.stride
    shifts, sums, switches = {x: 0}, {}, []
    buckets, rotations = list(spec.buckets.values()), spec.by_galois
    for op in ops:
        require(len(op.results) == 1 and list(op.result.uses) and
                set(op.attributes) == ({'step'} if op.name == 'fhe.rotate' else set()), 'invalid C2S FHE operation')
        a = op.operands[0]
        if op.name == 'fhe.rotate':
            step = unpack(op.attributes['step']) % slots
            require(step, 'C2S identity switch')
            g = pow(5, step, 2*ctx.N)
            origin = 0
            if a in shifts:
                if witness:
                    require(a == x and g in rotations and rotations[g][0] == 'baby', 'C2S Witness baby source')
                else:
                    require(step == stride and shifts[a] == len(switches)*stride, 'C2S serial baby order')
                shifts[op.result] = (shifts[a]+step) % slots
            else:
                require(a in sums, 'invalid C2S rotation source')
                if witness:
                    require(g in rotations and rotations[g][0] == 'giant', 'C2S Witness giant step')
                    origin = rotations[g][2]
                    expect = Counter(('input', b*stride, i, 0) for b, i in buckets[origin])
                    require(sums[a] == expect, 'C2S Witness giant source bucket')
                else:
                    require(step == BABY*stride or spec.index and step == (-BABY*stride) % slots,
                            'C2S Reference giant Horner step')
                sums[op.result] = Counter((src, (r+step) % slots, pt, (p+step) % slots)
                                          for src, r, pt, p in sums[a].elements())
            switches.append((origin, g))
        elif op.name == 'fhe.mul_plain':
            pt = op.operands[1]
            require(a in shifts and pt in pts, 'C2S expects an original PT')
            sums[op.result] = Counter([('input', shifts[a], pts.index(pt), 0)])
        else:
            require(op.name == 'fhe.add' and all(v in sums for v in op.operands), 'unexpected C2S linear operator')
            sums[op.result] = sums[a] + sums[op.operands[1]]
            require(sums[op.result].total() <= spec.count, 'C2S excessive multiplicity')
    require(output in sums, 'missing C2S linear output')
    if witness:
        require(tuple(switches) == spec.anchors, 'C2S Witness switch source or step')
    return sums[output]


@dataclass(frozen=True)
class Region:
    spec: Layer
    start: int  # transient FHE coordinate, never a portable authorization
    reference: bytes
    witness: bytes
    indices: tuple
    record: dict
    implementation: bytes | None = None

    @property
    def symbol(self):
        return self.record['definition_id']

    def replay(self, ctx, block):
        ref, indices, _ = _extract(ctx, block, self.start, self.spec)
        witness = ir.Module.parse(self.witness)
        actual = _linear(witness, ctx, self.spec, witness=True)
        require(snapshot(ref) == self.reference and indices == self.indices and
                _signature(ref) == _signature(witness) and
                actual == _linear(ref, ctx, self.spec, witness=False) == self.spec.terms('input') and
                self.record == self.spec.control(ctx, self.record['implementation_sha256'], sha256(self.witness).hexdigest()),
                'C2S frozen Reference/Witness mismatch')
        return self.spec.anchors

    def _ports(self, ctx, bindings):
        from ._native_sse import _ct
        from ._native_templates import _evk_fields
        sites = [p for p in bindings.sites if p.requirement.scope == self.symbol]
        require(len(sites) == len(self.spec.rotations) and all(not bindings.width(p) for p in sites), 'C2S fixed KS only')
        s, _, y = self.spec.scales
        q = ctx.basis_at_level[self.spec.level]
        source = _ct(q, 'ks0', s)
        keys = [_evk_fields(source, p, bindings.scheme) for p in sites]
        types = [source, *([self.spec.pt_type(ctx)]*self.spec.count), *(t for t, _ in keys)]
        return _shell(ctx, types, _ct(q, 'ks0', y), rns=True), keys

    def _check(self, ctx, impl):
        block = _block(impl)
        *body, ret = [v.operation for v in block.operations]
        require(ret.name == 'func.return' and not ret.attributes and len(ret.operands) == 1, 'invalid C2S return')
        x, *params = block.arguments
        n = self.spec.count
        validate(ctx, self.spec, body, x, ret.operands[0], params[:n], params[n:])
        return implementation_digest(body, block.arguments)

    def persist(self, module, ctx, bindings, literals, staged):
        shell, keys = self._ports(ctx, bindings)
        impl = ir.Module.parse(self.implementation)
        require(_signature(impl) == _signature(shell) and self._check(ctx, impl) == self.record['implementation_sha256'],
                'C2S frozen implementation mismatch')
        block = _block(impl)
        x, *params = block.arguments
        ret = block.operations[-1].operation
        # Convert the isolated ABI in place. Only L0 owns the local refs.
        with ir.InsertionPoint(block.operations[1]):
            refs = bind_qp(ctx, self.spec, [literals[i] for i in self.indices], staged)
            refs.extend(ir.Operation.create('rns.evk_ref', results=[ty], attributes=a).result for ty, a in keys)
        for formal, value in zip(params, refs, strict=True):
            formal.replace_all_uses_with(value)
        for i in reversed(range(1, len(params)+1)):
            block.erase_argument(i)
        fn = impl.body.operations[0].operation
        fn.attributes['function_type'] = ir.TypeAttr.get(ir.FunctionType.get([x.type], [ret.operands[0].type]))
        fn.attributes['sym_name'] = attr(self.symbol)
        fn.attributes['hefra.region_id'] = attr(self.spec.region_id)
        fn.attributes['hefra.region_policy'] = attr(POLICY)
        impl.operation.verify()
        fn.move_after(module.body.operations[-1].operation)


def detach(module, regions):
    """Separate ALL cuts before conversion, retaining real paired rescale ops.

    Temporarily return inter-layer CTs to prevent DCE. A fresh formal per
    call output forces conversion to unpack it instead of forwarding parts.
    """
    b = _block(module)
    cuts = [_cut(b, r.start, r.spec) for r in regions]
    ret = b.operations[-1].operation
    low, final = ret.operands
    outputs = [low, *(inputs[0] for _, inputs, _ in cuts[1:]), final]
    with ir.InsertionPoint(ret):
        ir.Operation.create('func.return', operands=outputs)
    ret.erase()
    for layer, _, _ in cuts:
        result = layer[-1].result
        result.replace_all_uses_with(b.add_argument(result.type, ir.Location.unknown()))
        for op in reversed(layer):
            op.erase()
    module.body.operations[0].attributes['function_type'] = ir.TypeAttr.get(ir.FunctionType.get(
        [v.type for v in b.arguments], [v.type for v in outputs]))
    module.operation.verify()


def _update(main, plan, regions):
    from ._native_bootstrap import _PROFILE
    updated = replace(plan, regions=tuple(regions))
    decl, = [op for op in main.body.operations if unpack(op.attributes['sym_name']) == plan.symbol]
    require(decl.attributes[_PROFILE] == attr(digest(plan.manifest())), 'C2S changed original declaration')
    decl.attributes[_PROFILE] = attr(digest(updated.manifest()))
    return updated


def implement(main, bindings, ctx, switches, candidate):
    """Freeze each unique implementation only after Gate 1A. Re-key exactly
    the pending KS scopes; the final Gate 1A replays the entire static table.
    """
    original = snapshot(main)
    frozen = {}
    try:
        for region in bindings.definitions():
            shell, _ = region._ports(ctx, switches)
            impl = _emit(candidate.implement, shell)
            h = region._check(ctx, impl)
            record = region.spec.control(ctx, h, sha256(region.witness).hexdigest())
            frozen[region.symbol] = replace(region, implementation=snapshot(impl), record=record)
        require(snapshot(main) == original, 'C2S changed original graph')
        plans = tuple(_update(main, p, [replace(r, implementation=frozen[r.symbol].implementation,
                      record=frozen[r.symbol].record) for r in p.regions]) for p in bindings.plans)
        sites = tuple(replace(site, requirement=replace(site.requirement, scope=frozen[site.requirement.scope].symbol))
                      if site.requirement.scope in frozen else site for site in switches.sites)
        return replace(bindings, plans=plans), replace(switches, sites=sites)
    except Exception as exc:
        raise Stage1Error(f'C2S Implementation: {exc}') from exc


def propose(main, bindings, ctx, candidate):
    """Called only after the whole outer graph has been level/scale planned."""
    feasible(ctx.context_id in (SMALL, SIGNED512, Q43[0]) and bindings.plans, 'C2S requires a Q43/P11 refresh')
    require(getattr(candidate, 'policy', None) == POLICY, 'unknown C2S rounding policy')
    original = snapshot(main)
    proposed = []
    for plan in bindings.plans:
        feasible(plan.contract.real_projection and plan.contract.profile.k == 17, 'C2S requires the K17 real profile')
        template, match = _match(candidate, original, plan.body)
        feasible(match is not None, 'C2S candidate declined')
        require(type(match) is tuple, 'invalid C2S proposal')
        matches = (match,) if len(match) == 2 else match
        specs = layers(ctx, len(matches), scale_from_bits(plan.input_scale_bits))
        start, regions = plan.pre_steps, []
        for spec, pair in zip(specs, matches, strict=True):
            ref, indices, endpoints = _extract(ctx, _block(template), start, spec)
            require(type(pair) is tuple and pair == endpoints, 'unauthorized C2S Region boundary')
            expected = _linear(ref, ctx, spec, witness=False)
            require(expected == spec.terms('input'), 'C2S Reference terms differ')
            reference = snapshot(ref)
            shell = _shell(ctx, [v.type for v in _block(ref).arguments], endpoints[1].type)
            witness = _emit(candidate.witness, shell, ref, spec.stride, readonly=(ref,))
            require(_linear(witness, ctx, spec, witness=True) == expected, 'C2S Witness and Reference terms differ')
            data = snapshot(witness)
            record = spec.control(ctx, None, sha256(data).hexdigest())
            regions.append(Region(spec, start, reference, data, indices, record))
            start += spec.extent+1
        require(not proposed or [r.record for r in regions] == [r.record for r in proposed[0]],
                'C2S sites require identical approved specializations')
        proposed.append(regions)
    require(snapshot(main) == original, 'C2S changed original graph')
    return replace(bindings, plans=tuple(_update(main, p, rs) for p, rs in zip(bindings.plans, proposed, strict=True)))
