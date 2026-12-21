"""Translation validation of a closed C2S definition and its actual calls.

No L2 imports, no FHE rebuild, no trust in an interval or a term list on
disk. ODS verifies arities, transform domains, ordered types and EVK attrs
before this walk. The walk fixes each remaining degree of freedom.
"""
from collections import Counter
from dataclasses import dataclass, field

from ..mlir import ir
from ._native_c2s import resolve_refs
from ._native_data import require
from ._native_mlir import info, unpack
from ._native_sse import _ct
from .nonlinear import digest


def _uses(v):
    return [u.owner for u in v.uses]


def _producer(v, name, index=0):
    require(isinstance(v, ir.OpResult) and v.owner.operation.name == 'rns.'+name and
            v.owner.results[index] == v, 'C2S expected '+name+' component '+str(index))
    return v.owner.operation


def _key(ctx, spec, v, g):
    t = info(v.type)
    require(t['kind'] == 'rns.evk' and t['ctx'] == 'ctx0' and t['keyset'] == 'ks0' and
            (t['evk_kind'], t['galois_elt'], t['src'], t['dst']) == ('rot', g, 's', 'inv_sigma_s') and
            tuple(t['basis']) == spec.qp(ctx) and
            tuple(t['active_digits']) == tuple(ctx.active_digits(ctx.basis_at_level[spec.level])),
            'C2S EVK direction or basis')


def implementation_digest(body, params):
    """Fingerprint the same SSA on both sides of the ABI change.

    Local plaintext/key refs in the portable function have exactly the
    formal argument ordinals of the isolated, unbound implementation.
    """
    ids = {v: i for i, v in enumerate(params)}
    rows = []
    for op in body:
        rows.append((op.name, [ids[v] for v in op.operands], [str(v.type) for v in op.results],
                     sorted((k, str(v)) for k, v in op.attributes.items())))
        for v in op.results:
            ids[v] = len(ids)
    return digest(rows)


def validate(ctx, spec, body, src, result, pts, keys):
    """Validate the L2 implementation, or a persisted definition minus L0 refs."""
    s, _, out = spec.scales
    q = ctx.basis_at_level[spec.level]
    slots = spec.slots
    require(src.type == _ct(q, 'ks0', s) and result.type == _ct(q, 'ks0', out), 'C2S CT port/scale')
    pt = spec.pt_type(ctx)
    require(len(set(pts)) == len(pts) == spec.count and all(v.type == pt for v in pts), 'C2S PT port/scale')
    identities = {v: i for i, v in enumerate(pts)}
    by_g = spec.by_galois
    require(len(set(keys)) == len(keys) == len(by_g), 'C2S EVK coverage')
    fields = {'mod_up': {'digit_idx'}, 'automorphism': {'galois_elt'}, 'key_switch_inner': {'active_digit_ids'}}
    seen, recovered, shared, switches = set(), Counter(), {}, {}

    def read(v, name, index=0):
        op = _producer(v, name, index)
        require(not op.regions and set(op.attributes) == fields.get(name, set()), 'invalid C2S '+name+' attributes')
        seen.add(op)
        return op

    def unary(v, name):
        return read(v, name).operands[0]

    def project(v):
        return unary(unary(v, 'mod_down'), 'intt')

    def summands(v, n):
        if n == 1:
            return [v]
        a, b = read(v, 'poly_add').operands
        return summands(a, n-1) + [b]

    def switch(a, b, expected_role):
        left, right = read(a, 'automorphism'), read(b, 'automorphism')
        g = unpack(left.attributes['galois_elt'])
        require(g in by_g and g == unpack(right.attributes['galois_elt']), 'C2S Galois orientation')
        role, step, source = by_g[g]
        require(role == expected_role, 'C2S switch role')
        residual, u = read(left.operands[0], 'poly_add').operands
        inner = read(u, 'key_switch_inner')
        require(read(right.operands[0], 'key_switch_inner', 1) == inner, 'C2S mixed inner components')
        *ds, key = inner.operands
        require(key in keys, 'C2S external EVK')
        _key(ctx, spec, key, g)
        sources = set()
        for j, d in enumerate(ds):
            up = read(unary(d, 'ntt'), 'mod_up')
            t = info(up.operands[0].type)
            require(unpack(up.attributes['digit_idx']) == j and tuple(t['basis']) == q and t['domain'] == 'coeff',
                    'C2S digit order or working basis')
            sources.add(up.operands[0])
        require(len(sources) == 1 and len(ds) == len(ctx.digit_partition), 'C2S mixed digit sources')
        switches[inner] = source, g
        return step, residual, sources.pop(), ds

    pack = read(result, 'ct_pack')
    require(body[0].name == 'rns.ct_unpack' and tuple(body[0].operands) == (src,) and
            _uses(src) == [body[0]] and body[-1] == pack, 'C2S requires exclusive unpack/pack')
    c0, c1 = body[0].results
    read(c0, 'ct_unpack')
    groups = spec.buckets
    totals = [summands(project(unary(v, 'ntt')), len(groups)) for v in pack.operands]
    for a, b, items in zip(*totals, groups.values(), strict=True):
        giant = 0
        if a.owner.operation.name == 'rns.automorphism':
            giant, a, v, _ = switch(a, b, 'giant')
            b = project(v)  # ONLY c1, from the bucket paired below
        for x, y in zip(summands(a, len(items)), summands(b, len(items)), strict=True):
            u, p = read(x, 'poly_mul').operands
            v, other = read(y, 'poly_mul').operands
            literal = unary(p, 'pt_unpack')
            require(other == p and literal in identities, 'C2S different PT on two components')
            if u.owner.operation.name == 'rns.automorphism':
                baby, residual, high, ds = switch(u, v, 'baby')
                require(unary(high, 'intt') == c1 and shared.setdefault('digits', ds) == ds,
                        'C2S baby source/decomposition')
            else:
                baby, residual = 0, u
                require(unary(v, 'embed_p') == c1, 'C2S zero c1 embedding')
            require(unary(residual, 'embed_p') == c0 and shared.setdefault('residual', residual) == residual,
                    'C2S residual embedding')
            require(shared.setdefault(baby, (u, v)) == (u, v), 'C2S inconsistent baby pair')
            recovered[src, (baby+giant) % slots, identities[literal], giant % slots] += 1
    require(recovered == spec.terms(src), 'C2S Reference terms differ')
    require(set(body) == seen and all(_uses(v) for op in body for v in op.results), 'dead or external C2S operation')
    ordered = [op for op in body if op.name == 'rns.key_switch_inner']
    require(tuple(switches[op] for op in ordered) == spec.anchors and
            [op.operands[-1] for op in ordered] == list(keys), 'C2S Witness/inner mismatch')
    return switches


@dataclass
class CheckedDefinitions:
    operations: set = field(default_factory=set)
    switches: dict = field(default_factory=dict)
    scopes: dict = field(default_factory=dict)
    bases: dict = field(default_factory=dict)

    def add(self, ctx, fn, spec, record):
        block = fn.regions[0].blocks[0]
        x, = block.arguments
        first, *rest, ret = [v.operation for v in block.operations]
        result, = ret.operands
        k = spec.count
        end = k + len(spec.rotations)
        require(all(op.name == 'rns.pt_ref' for op in rest[:k]) and
                all(op.name == 'rns.evk_ref' for op in rest[k:end]), 'C2S local reference order')
        pts = resolve_refs(ctx, spec, [op.result for op in rest[:k]])
        keys = [op.result for op in rest[k:end]]
        body = [first, *rest[end:]]
        switches = validate(ctx, spec, body, x, result, pts, keys)
        require(implementation_digest(body, [x, *pts, *keys]) == record['implementation_sha256'],
                'C2S implementation fingerprint mismatch')
        scope = record['definition_id']
        self.operations.update([first, *rest])
        self.switches.update(switches)
        self.scopes.update(dict.fromkeys(switches, scope))
        self.bases[scope] = ctx.basis_at_level[spec.level]


def verify_chain(ctx, specs, records, suffix, exit_pack, pairs):
    """Follow the *current* SSE exit through the direct calls and real drops.

    Do not infer a source from an identically typed neighboring site. Between
    layers even the NTT components of a tail pack are exclusive. The final
    rescaled pair may feed the ordinary converter directly.
    """
    source = exit_pack.result
    calls = [op for op in suffix if op.name == 'func.call']
    require(len(calls) == len(specs), 'C2S call count mismatch')
    tails = list(pairs)[:len(specs)]
    for i, (call, spec, record, tail) in enumerate(zip(calls, specs, records, tails, strict=True)):
        require(_uses(source) == [call] and list(call.operands) == [source] and
                unpack(call.attributes['callee']) == record['definition_id'], 'C2S call source or definition mismatch')
        require(pairs[tail] == call.result and tail.result.type == _ct(ctx.basis_at_level[spec.level-1], 'ks0',
                spec.scales[2]/ctx.divisor(spec.level)), 'C2S real rescale port or source')
        users = _uses(call.result)
        require(len(users) == 1 and users[0].name == 'rns.ct_unpack', 'C2S fresh downstream unpack required')
        unpacked, = users
        for v, fwd in zip(unpacked.results, tail.operands, strict=True):
            ntt = _producer(fwd, 'ntt')
            drop = _producer(ntt.operands[0], 'rescale_basis' if spec.index == 2 else 'rescale_last')
            inv = _producer(drop.operands[0], 'intt')
            require(inv.operands[0] == v and _uses(v) == [inv] and _uses(inv.result) == [drop] and
                    _uses(drop.result) == [ntt] and (i == len(specs)-1 or _uses(fwd) == [tail]),
                    'C2S rescale component escape or polarity')
        source = tail.result
