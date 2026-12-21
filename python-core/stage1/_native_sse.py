"""Research-only, closed Q2 -> Qtop lift. No sparse CT is an ABI port."""
from dataclasses import dataclass
from math import prod

from ..mlir import create_context, dialect_module, ir, passmanager
from ._native_contracts import _basis_attr
from ._native_data import Profile, feasible, positive, require
from ._native_keyswitch_scheme import KeySwitchRequirement
from ._native_mlir import attr, crypto_attr, ct_type, info


@dataclass(frozen=True)
class SparseLift:
    weight: int

    @property
    def temporary(self):
        return f'boot_sparse_h{self.weight}'

    def check(self, ctx):
        ctx.security_check()
        require(ctx.N < 32768 or ctx.security_profile == '128-bit-ternary',
                'practical-ring SSE requires the full modulus budget check')
        allowed = (32, 48, 64) if ctx.N >= 1024 else (2, 4, 8, 16, 32, 48, 64)
        require(type(self.weight) is int and self.weight in allowed and self.weight <= ctx.N,
                'unsupported sparse secret weight')
        q, p = ctx.working_prime_universe, ctx.ordered_P
        feasible(len(q) > 2 and len(p) > 2 and ctx.basis_at_level[0] == q[:2] and ctx.basis_at_level[-1] == q,
                 'SSE requires Q2 bottom, full top and more than two auxiliary primes')
        feasible(prod(p[:2]) > prod(q[:2]) and prod(p) > max(map(prod, ctx.digit_partition)),
                 'insufficient SSE digit product')

    def requests(self, ctx, scope, first, source, raised):
        self.check(ctx)
        return (KeySwitchRequirement(first, source, 'cross', 'ks0', self.temporary, None, ctx.basis_at_level[0], scope),
                KeySwitchRequirement(first+1, raised, 'cross', self.temporary, 'ks0', None, ctx.basis_at_level[-1], scope))

    def inline(self, ctx, bindings, scope, value, anchor):
        from ._native_bootstrap import _lift
        enter, leave = (p for p in bindings.sites if p.requirement.scope == scope and p.requirement.kind == 'cross')
        require(enter.requirement.destination_keyset == self.temporary == leave.requirement.source_keyset,
                'SSE keyset mismatch')
        low = _cross(ctx, bindings, enter, value, anchor)
        with ir.InsertionPoint(anchor):
            top = _lift(low, _ct(ctx.basis_at_level[-1], self.temporary, info(value.type)['scale']))
        return _cross(ctx, bindings, leave, top, anchor)


def _ct(q, keyset, scale):
    return ir.Type.parse(f'!rns.ct<ctx=@ctx0, keyset=@{keyset}, basis={_basis_attr(q)}, '
                         f'ncomp=2, domain=ntt, scale={scale:.17e}:f64>')


def _cross(ctx, bindings, site, value, anchor):
    """Consume a frozen site via the registered native conversion, not a second evaluator."""
    req = site.requirement
    level = ctx.basis_at_level.index(req.working_basis)
    scale = info(value.type)['scale']
    src, dst = (ct_type(keyset=k, level=level, scale=scale) for k in (req.source_keyset, req.destination_keyset))
    module = ir.Module.create()
    module.operation.attributes['fhe.crypto_context'] = crypto_attr(ctx)
    module.operation.attributes['hefra.keyswitch_planned'] = attr(True)
    func = dialect_module('func')
    with ir.InsertionPoint(module.body):
        block = func.FuncOp('cross', ([src], [dst])).add_entry_block()
    with ir.InsertionPoint(block):
        attrs = {'destination': ir.FlatSymbolRefAttr.get(req.destination_keyset),
                 'hefra.keyswitch': attr(bindings.lowering(site))}
        y = ir.Operation.create('fhe.key_switch', operands=[block.arguments[0]], results=[dst], attributes=attrs)
        func.ReturnOp([y.result])
    module.operation.verify()
    passmanager.PassManager.parse('builtin.module(hefra-convert-fhe-to-rns)').run(module.operation)
    block = module.body.operations[0].regions[0].blocks[0]
    *body, ret = [v.operation for v in block.operations]
    result = ret.operands[0]
    require(value.type == block.arguments[0].type and result.type == _ct(req.working_basis, req.destination_keyset, scale),
            'cross KeySwitch converted port mismatch')
    block.arguments[0].replace_all_uses_with(value)
    ret.erase()
    for op in body:
        op.move_before(anchor)
    return result


def verify_lifts(ops, ports, ctx, manifest, allow_research):
    """Recognize closed RNS regions independently of the claimed sites.

    The ordinary switch gate additionally replays each projection, residual,
    original digit and CT source. Before CSE the two switches are contiguous;
    no interior value (including bare polynomials) may have an outside use.
    """
    sparse = {v for v, t in ports.items() if t.get('keyset', '').startswith('boot_sparse_')}
    refs = [i for i, op in enumerate(ops) if op.name == 'rns.evk_ref' and ports[op.result]['evk_kind'] == 'cross']
    if not refs:
        require(not sparse, 'unbound sparse keyset')
        return {}
    require(allow_research is True, 'SSE requires research opt-in')
    require(len(refs) % 2 == 0 and manifest.get('keyswitch', {}).get('version') == 2 and
            manifest.get('evk_storage') == 'compact' and not manifest['imports'] and
            manifest['numerical_status'] == manifest['conditional_status'] == 'Unknown', 'invalid SSE handoff')
    require(all(t.get('keyset', 'ks0') == 'ks0' or v in sparse for v, t in ports.items()),
            'unrelated SSE keyset')
    q, p = ctx.working_prime_universe, ctx.ordered_P
    regions = {}
    previous = 0
    for left, right in zip(refs[::2], refs[1::2], strict=True):
        a, b = (ports[ops[i].result] for i in (left, right))
        temporary = a['dst']
        weight = temporary.removeprefix('boot_sparse_h')
        require(weight.isdigit() and len(weight) <= 2, 'invalid SSE temporary keyset')
        contract = SparseLift(int(weight))
        contract.check(ctx)
        require(temporary == contract.temporary and (a['src'], b['src'], b['dst']) == ('ks0', temporary, 'ks0') and
                tuple(a['basis']) == q[:2]+p[:2] and tuple(b['basis']) == q+p, 'invalid SSE directions or bases')
        # Per switch: unpack + INTT + 2 ops/digit, EVK ref + inner,
        # 2x(INTT/down/NTT), add, pack. Between switches: eight lift ops.
        start, lift, end = left-4, left+10, right+10
        require(previous <= start and lift+8+2+2*len(ctx.digit_partition) == right and end < len(ops),
                'invalid SSE region extent')
        previous = end
        low, high, out = ops[lift-1], ops[lift+7], ops[end-1]
        require(all(op.name == 'rns.ct_pack' for op in (low, high, out)) and ops[start].name == 'rns.ct_unpack',
                'invalid SSE ciphertext ports')
        src = ops[start].operands[0]
        t = ports[src]
        require(t['keyset'] == 'ks0' and t['ncomp'] == 2 and tuple(t['basis']) == q[:2] and
                ports[low.result] == dict(t, keyset=temporary) and
                ports[high.result] == dict(t, keyset=temporary, basis=list(q)) and
                ports[out.result] == dict(t, basis=list(q)), 'SSE changed scale, keyset or basis')
        for begin, ref, x in ((start, left, src), (lift+8, right, high.result)):
            unpack, inv = ops[begin:begin+2]
            inner = ops[ref+1]
            require(unpack.name == 'rns.ct_unpack' and unpack.operands[0] == x and inv.name == 'rns.intt' and
                    inv.operands[0] == unpack.results[1] and inner.name == 'rns.key_switch_inner' and
                    inner.operands[-1] == ops[ref].result, 'invalid SSE switch source')
            for j, value in enumerate(inner.operands[:-1]):
                up, fwd = ops[begin+2+2*j:begin+4+2*j]
                require(up.name == 'rns.mod_up' and up.operands[0] == inv.result and fwd.name == 'rns.ntt' and
                        fwd.operands[0] == up.result and value == fwd.result, 'invalid SSE decomposition')
        unpack = ops[lift]
        require(unpack.name == 'rns.ct_unpack' and unpack.operands[0] == low.result, 'invalid SSE lift source')
        for j in range(2):
            inv, raised, fwd = ops[lift+1+3*j:lift+4+3*j]
            require(inv.name == 'rns.intt' and inv.operands[0] == unpack.results[j] and
                    raised.name == 'rns.mod_raise' and raised.operands[0] == inv.result and
                    fwd.name == 'rns.ntt' and fwd.operands[0] == raised.result and high.operands[j] == fwd.result,
                    'invalid SSE lift wiring')
        region = set(ops[start:end])
        for op in ops[start:end-1]:
            for v in op.results:
                require(all(use.owner in region for use in v.uses), 'SSE intermediate escaped')
        require(list(out.result.uses), 'unused SSE exit')
        sparse.difference_update((low.result, high.result, ops[right].result))
        regions[lift] = (contract, start, end, ops[left+1], ops[right+1])
    require(not sparse, 'unbound sparse keyset')
    if 'bootstrap' not in manifest:
        # The standalone primitive has no template to authorize any other work.
        require(len(regions) == 1 and start == 0 and end == len(ops)-1 and
                len(ops[-1].operands) == 1 and ops[-1].operands[0] == out.result and
                len(manifest['interface']['inputs']) == 1, 'invalid standalone SSE boundary')
    return regions


def compile_sse_lift(root, *, context, scale, weight=32, allow_research=False, keyswitch_passes=None):
    """Isolated primitive probe, NOT a bootstrap. Its result still contains B*I."""
    from ._native_analysis import Analysis
    from ._native_artifact import serialize_stage1_artifact
    from ._native_keyswitch_plan import bind_requests
    from ._native_keyswitch_strategy import candidates
    from .native import _native_identity
    from .nonlinear import digest
    require(allow_research is True, 'SSE requires research opt-in')
    passes, _ = candidates(keyswitch_passes, 'compact', allow_research)
    ctx, scale = context, positive(scale)
    lift = SparseLift(weight)
    requests = lift.requests(ctx, None, 0, 0, 2)
    with create_context(), ir.Location.unknown():
        bindings = bind_requests(ctx, requests, (0, 1), passes, digest(_native_identity()), None, True)
        module = ir.Module.create()
        module.operation.attributes['rns.crypto_context'] = attr(ctx.to_dict())
        func = dialect_module('func')
        lo, hi = (_ct(ctx.basis_at_level[i], 'ks0', scale) for i in (0, -1))
        with ir.InsertionPoint(module.body):
            block = func.FuncOp('sse_lift', ([lo], [hi])).add_entry_block()
        with ir.InsertionPoint(block):
            ret = func.ReturnOp([block.arguments[0]]).operation
        ret.operands[0] = lift.inline(ctx, bindings, None, block.arguments[0], ret)
        module.operation.verify()
        analysis = Analysis('Unknown', '%x: lifted phase includes integer carries', {}, {}, 'Unknown')
        return serialize_stage1_artifact(module, root, context=ctx, profile=Profile(bottom_scale=scale),
                                         raw_sources={}, analysis=analysis, input_names=['x'], recipes=[],
                                         input_records=[dict(max_abs_bound=1., error=0.)], custom_contracts=[],
                                         allow_research=True, keyswitches=bindings, evk_storage='compact')
