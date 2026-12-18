"""Reverse, syntax-directed translation validation of C2S0 RNS SSA.

No L2 imports, no FHE rebuild, no trust in an interval or a term list on
disk. ODS verifies arities, transform domains, ordered types and EVK attrs
before this walk. The walk fixes each remaining degree of freedom.
"""
from collections import Counter
from dataclasses import dataclass

from ..mlir import ir
from ._native_c2s import BABY, COUNT, anchors, pt_type, resolve_refs, scales, steps, terms
from ._native_data import require
from ._native_mlir import info, unpack
from ._native_sse import _ct


@dataclass(frozen=True)
class Recovered:
    operations: frozenset
    switches: dict  # actual inner -> (logical witness source, Galois element)
    tail: object


def _uses(v):
    return [u.owner for u in v.uses]


def _producer(v, name, index=0):
    require(isinstance(v, ir.OpResult) and v.owner.operation.name == 'rns.'+name and
            v.owner.results[index] == v, 'C2S expected '+name+' component '+str(index))
    return v.owner.operation


def _key(ctx, v, g):
    t = info(v.type)
    require(t['kind'] == 'rns.evk' and t['ctx'] == 'ctx0' and t['keyset'] == 'ks0' and
            (t['evk_kind'], t['galois_elt'], t['src'], t['dst']) == ('rot', g, 's', 'inv_sigma_s') and
            tuple(t['basis']) == ctx.working_prime_universe+ctx.ordered_P and
            tuple(t['active_digits']) == tuple(range(len(ctx.digit_partition))), 'C2S EVK direction or basis')


def validate(ctx, body, src, result, pts, keys):
    """Validate a private implementation, or the recovered body minus L0 refs."""
    s, _, out = scales(ctx)
    q = ctx.basis_at_level[-1]
    slots = ctx.N//2
    require(src.type == _ct(q, 'ks0', s) and result.type == _ct(q, 'ks0', out), 'C2S CT port/scale')
    pt = pt_type(ctx)
    require(len(set(pts)) == len(pts) == COUNT and all(v.type == pt for v in pts), 'C2S PT port/scale')
    identities = {v: i for i, v in enumerate(pts)}
    by_g = {pow(5, step, 2*ctx.N): step for step in steps(ctx)}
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
        # Returns the lazy QP NTT value, whether the caller needs the
        # coefficient-domain quotient (giant) or its NTT (final pair).
        return unary(unary(v, 'mod_down'), 'intt')

    def summands(v, n):
        # A fixed number of positive leaves; no cancellation or implicit sign.
        if n == 1:
            return [v]
        a, b = read(v, 'poly_add').operands
        return summands(a, n-1) + [b]

    def switch(a, b):
        left, right = read(a, 'automorphism'), read(b, 'automorphism')
        g = unpack(left.attributes['galois_elt'])
        require(g in by_g and g == unpack(right.attributes['galois_elt']), 'C2S Galois orientation')
        residual, u = read(left.operands[0], 'poly_add').operands
        inner = read(u, 'key_switch_inner')
        require(read(right.operands[0], 'key_switch_inner', 1) == inner, 'C2S mixed inner components')
        *ds, key = inner.operands
        require(key in keys, 'C2S external EVK')
        _key(ctx, key, g)
        sources = set()
        for j, d in enumerate(ds):
            up = read(unary(d, 'ntt'), 'mod_up')
            t = info(up.operands[0].type)
            require(unpack(up.attributes['digit_idx']) == j and tuple(t['basis']) == q and t['domain'] == 'coeff',
                    'C2S digit order or working basis')
            sources.add(up.operands[0])
        require(len(sources) == 1 and len(ds) == len(ctx.digit_partition), 'C2S mixed digit sources')
        step = by_g[g]
        switches[inner] = step//(BABY*(ctx.N//64)), g
        return step, residual, sources.pop(), ds

    pack = read(result, 'ct_pack')
    require(body[0].name == 'rns.ct_unpack' and tuple(body[0].operands) == (src,) and body[-1] == pack,
            'C2S requires exclusive unpack/pack')
    c0, c1 = body[0].results
    read(c0, 'ct_unpack')
    totals = [summands(project(unary(v, 'ntt')), COUNT//BABY) for v in pack.operands]
    for a, b in zip(*totals, strict=True):
        giant = 0
        if a.owner.operation.name == 'rns.automorphism':
            giant, a, v, _ = switch(a, b)
            require(giant % (BABY*(ctx.N//64)) == 0, 'C2S giant step')
            b = project(v)  # ONLY c1, from exactly the bucket paired below
        for x, y in zip(summands(a, BABY), summands(b, BABY), strict=True):
            u, p = read(x, 'poly_mul').operands
            v, other = read(y, 'poly_mul').operands
            literal = unary(p, 'pt_unpack')
            require(other == p and literal in identities, 'C2S different PT on two components')
            if u.owner.operation.name == 'rns.automorphism':
                baby, residual, high, ds = switch(u, v)
                require(baby < BABY*(ctx.N//64) and unary(high, 'intt') == c1 and
                        shared.setdefault('digits', ds) == ds, 'C2S baby source/decomposition')
            else:
                baby, residual = 0, u
                require(unary(v, 'embed_p') == c1, 'C2S zero c1 embedding')
            require(unary(residual, 'embed_p') == c0 and shared.setdefault('residual', residual) == residual,
                    'C2S residual embedding')
            require(shared.setdefault(baby, (u, v)) == (u, v), 'C2S inconsistent baby pair')
            recovered[src, (baby+giant) % slots, identities[literal], giant % slots] += 1
    require(recovered == terms(ctx, src), 'C2S Reference terms differ')
    require(set(body) == seen and all(_uses(v) for op in body for v in op.results), 'dead or external C2S operation')
    ordered = [op for op in body if op.name == 'rns.key_switch_inner']
    require(tuple(switches[op] for op in ordered) == anchors(ctx) and
            {op.operands[-1] for op in ordered} == set(keys), 'C2S Witness/inner mismatch')
    return switches


def recover(ctx, ops, exit_pack):
    """Follow the actual SSE exit forward and the first real rescale pair back.

    No schedule length, offset or user-provided port enters this calculation.
    Also usable by a later Stage 2 immediately after Gate 1B, before CSE.
    """
    start = ops.index(exit_pack)+1
    src = exit_pack.result
    require(_uses(src) == [ops[start]] and ops[start].name == 'rns.ct_unpack', 'ambiguous C2S input boundary')
    drops = []
    for op in ops[start:]:
        if op.name in ('rns.rescale_last', 'rns.rescale_basis'):
            drops.append(op)
            if len(drops) == 2:
                break
    require(len(drops) == 2, 'missing C2S rescale pair')
    inputs, outputs = [], []
    for drop in drops:
        inv = _producer(drop.operands[0], 'intt')
        require(_uses(inv.result) == [drop] and len(_uses(drop.result)) == 1, 'C2S rescale escape')
        fwd, = _uses(drop.result)
        require(fwd.name == 'rns.ntt', 'C2S rescale output')
        inputs.append(inv.operands[0])
        outputs.append(fwd.result)
    downstream = _producer(inputs[0], 'ct_unpack')
    require(tuple(downstream.results) == tuple(inputs) and all(len(_uses(v)) == 1 for v in inputs),
            'C2S requires fresh paired downstream unpack')
    # The ordinary converter reuses the tail pack's components downstream.
    packs = {u for v in outputs for u in _uses(v) if u.name == 'rns.ct_pack'}
    require(len(packs) == 1, 'ambiguous C2S rescale output')
    tail, = packs
    require(tuple(tail.operands) == tuple(outputs), 'C2S rescale polarities')
    d = ctx.divisor(len(ctx.basis_at_level)-1)
    require(tail.result.type == _ct(ctx.basis_at_level[-2], 'ks0', scales(ctx)[2]/d), 'C2S rescale port')
    result = downstream.operands[0]
    pack = _producer(result, 'ct_pack')
    end = ops.index(downstream)
    require(start < end and ops[end-1] == pack and _uses(result) == [downstream], 'ambiguous C2S output boundary')
    segment = ops[start:end]
    region = frozenset(segment)
    live = {src}
    refs, keys, body = [], [], []
    for op in segment:
        require(all(v in live for v in op.operands), 'C2S external operand')
        for v in op.results:
            require(v == result or _uses(v) and all(u in region for u in _uses(v)), 'C2S escape or dead value')
        live.update(op.results)
        if op.name == 'rns.pt_ref':
            refs.append(op.result)
        elif op.name == 'rns.evk_ref':
            keys.append(op.result)
        else:
            body.append(op)
    switches = validate(ctx, body, src, result, resolve_refs(ctx, refs), keys)
    return Recovered(region, switches, tail)
