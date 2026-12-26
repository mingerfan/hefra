"""Expansion and CKKS planning over registered MLIR operations and SSA edges."""
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import math
import struct

from ..mlir import ir
from ._native_bootstrap import BootstrapProfile, BootstrapSite
from ._native_bootstrap_plan import BootstrapTrial
from ._native_contracts import DEFAULT_CUSTOM_CALLS, SelfAddTemplate, logical_data
from ._native_data import (PlanningUnsat, Profile, Stage1Error, catalog_candidates, feasible, positive, require,
                           scale_bits, scale_from_bits)
from ._native_mlir import attr, crypto_attr, ct_type, info, pt_type, unpack
from ._native_templates import emit_template_call, function_layout
from ._planning import SEAL
from .nonlinear import DEFAULT_RECIPES


_BASIC = {'add', 'sub', 'neg', 'mul', 'square', 'add_plain', 'sub_plain', 'mul_plain',
          'rotate', 'conjugate', 'relin', 'rescale_next', 'mod_drop', 'reinterpret_scale', 'encode', 'const_raw'}
_ENTRY, _EXIT = 'hefra.recipe_entry', 'hefra.recipe_exit'
_SOURCE_ATTRS = {
    'region': {'contract'}, 'nonlinear': {'fn', 'profile', 'params', 'domain'},
    'poly_eval': {'coeffs', 'basis', 'domain'}, 'custom_call': {'callee', 'params'},
    'const_raw': {'raw_id', 'shape', 'sha256'}, 'encode': {'level', 'scale'},
    'rotate': {'step'}, 'mod_drop': {'target_level'}, 'bootstrap': {'target_level', 'real_projection'},
    'reinterpret_scale': {'target_scale'},
}


def _function(module, custom_calls=None, bootstrap_profile=None):
    return function_layout(module, custom_calls, bootstrap_profile)[0]


def _ops(block):
    return [view.operation for view in block.operations]


def _attrs(op):
    return dict(op.attributes.items())


def _field(op, key, default=None):
    return unpack(op.attributes[key]) if key in op.attributes else default


def _callee(op):
    return ir.FlatSymbolRefAttr(op.attributes['callee']).value


def _op(name, xs, ts, attrs=None):
    return ir.Operation.create(name, operands=list(xs), results=list(ts), attributes=attrs or {})


def _ct(x, **updates):
    t = info(x.type)
    require(t and t['kind'] == 'fhe.ct', 'expected a ciphertext')
    return ct_type(**({k: t[k] for k in ('ctx', 'keyset', 'ncomp', 'level', 'scale')} | updates))


def _contract_attr(c):
    # Use the registered structural attribute, not an opaque string payload.
    # Relative operations recompute scale. An exact rule only declares it.
    level = [{'input': r.input_index, 'rule': r.level_rule, 'levels': r.levels,
              'ncomp': r.ncomp} for r in c.outputs]
    scale = [{'input': r.input_index, 'rule': 'divide_rn64' if r.level_rule == 'rescale' else 'preserve',
              'steps': r.levels if r.level_rule == 'rescale' else 0} for r in c.outputs]
    for i, rule in enumerate(c.outputs):
        if rule.level_rule == 'exact':
            scale[i] = {'rule': 'exact', 'scale_bits': rule.scale_bits}
    evks = [{k: v for k, v in e.items() if v is not None} for e in c.manifest()['required_evks']]
    fields = {'level_rule': {'outputs': level}, 'scale_rule': {'outputs': scale}, 'required_evks': evks}
    if c.numerical_transfer is not None:
        fields['numerical_transfer'] = c.manifest()['numerical_transfer']
    return ir.Attribute.parse('#fhe.custom_contract<' + ', '.join(f'{k} = {attr(v)}' for k, v in fields.items()) + '>')


def _i32(i):
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), i)


def _f64(f):
    return ir.FloatAttr.get(ir.F64Type.get(), f)


class _Literals:
    """Content-addressed generated f64 splats. The payload lives outside the IR."""
    def __init__(self, context, sources):
        self.slots = context.N // 2
        self.sources = sources
        self.values = {}

    def get(self, c):
        scalar = struct.pack('<d', c)
        if scalar not in self.values:
            data = scalar * self.slots
            h = sha256(data).hexdigest()
            key = 'planner_' + h
            require(key not in self.sources or self.sources[key] == data, 'generated raw_id collision')
            self.sources[key] = data
            ty = ir.RankedTensorType.get([self.slots], ir.F64Type.get())
            self.values[scalar] = _op('fhe.const_raw', (), [ty], {
                'shape': ir.DenseI64ArrayAttr.get([self.slots]), 'sha256': attr(h), 'raw_id': attr(key)}).result
        return self.values[scalar]


class _Expand:
    def __init__(self, module, context, recipes, custom_calls, sources, manual, inferred, range_edges):
        self.manual, self.inferred = manual, inferred
        self.range_edges = range_edges
        self.module = module
        self.recipes = recipes
        self.calls = custom_calls
        self.literals = _Literals(context, sources)
        self.fingerprints = []
        self.selectors = []

    def ct(self, name, x, *ys):
        # Products need three components in verified *unplanned* MLIR too.
        # Materialize their management chain rather than claiming a ct2 result.
        product = name in ('mul', 'square')
        t = _ct(x, level=None, scale=None, ncomp=3 if product else info(x.type)['ncomp'])
        v = _op('fhe.' + name, (x, *ys), (t,)).result
        if product:
            require(not self.manual, 'strict scale: polynomial management needs explicit expansion or a planning pass')
            t = _ct(x, level=None, scale=None, ncomp=2)
            reduced = _op('fhe.relin', [v], [t]).result
            v = _op('fhe.rescale_next', [reduced], [t]).result
            if self.inferred is not None:
                self.inferred.update((reduced.owner, v.owner))
        return v

    def plain(self, name, x, c):
        p = _op('fhe.encode', [self.literals.get(c)], [pt_type(ctx=info(x.type)['ctx'])]).result
        return self.ct(name, x, p)

    def poly(self, x, coeffs, basis):
        """Balanced Paterson–Stockmeyer with reusable baby and giant powers.

        For Chebyshev, divide symbolically using T[g+i] = 2*T[g]*T[i]-T[g-i].
        Coefficient arithmetic is exact dyadic arithmetic: regrouping cannot
        silently round away a term in a certified recipe.
        """
        require(basis in ('monomial', 'chebyshev') and coeffs and all(map(math.isfinite, coeffs)),
                'invalid polynomial basis or coefficients')
        cs = list(map(Fraction, coeffs))
        while len(cs) > 1 and not cs[-1]:
            cs.pop()
        # Power-of-two block size close to sqrt(degree) keeps depth logarithmic.
        m = 1 << (max(1, math.isqrt(len(cs))).bit_length() - 1)
        powers = {1: x}

        def power(k):
            if k not in powers:
                j, odd = divmod(k, 2)
                a = power(j)
                z = self.ct('mul', a, power(j + 1)) if odd else self.ct('square', a)
                if basis == 'chebyshev':
                    z = self.ct('add', z, z)
                    z = self.ct('sub', z, x) if odd else self.plain('add_plain', z, -1.)
                powers[k] = z
            return powers[k]

        def pieces(c):
            # Exact sums/differences of binary64 coefficients need not fit a
            # mantissa. Emit the (usually single) representable pieces.
            while c:
                try:
                    f = float(c)
                except OverflowError as e:
                    raise Stage1Error('unrepresentable polynomial coefficient') from e
                yield f
                c -= Fraction(f)

        def scaled(v, c):
            if c in (1, -1, 2, -2):
                if abs(c) == 2:
                    v = self.ct('add', v, v)
                return self.ct('neg', v) if c < 0 else v
            return summed([self.plain('mul_plain', v, f) for f in pieces(c)])

        def summed(vs):
            while len(vs) > 1:
                vs = [self.ct('add', vs[i], vs[i+1]) if i+1 < len(vs) else vs[i] for i in range(0, len(vs), 2)]
            return vs[0] if vs else None

        def block(a):
            # Return ciphertext part and scalar offset separately so a constant
            # quotient costs no CT×CT multiplication (e.g. T16, x^32).
            while len(a) > 1 and not a[-1]:
                a.pop()
            d = len(a) - 1
            if d <= m:
                return summed([scaled(power(i), a[i]) for i in range(1, d+1) if a[i]]), a[0]
            g = m << ((d // m).bit_length() - 1)
            rem, q = a[:g], a[g:]
            if basis == 'chebyshev':
                for i in range(1, len(q)):
                    rem[g-i] -= q[i]
                    q[i] *= 2
            qv, qc = block(q)
            rv, rc = block(rem)
            giant = power(g)
            if qv is None:
                high = scaled(giant, qc)
            else:
                for f in pieces(qc):
                    qv = self.plain('add_plain', qv, f)
                high = self.ct('mul', giant, qv)
            return high if rv is None else self.ct('add', rv, high), rc

        v, c = block(cs)
        if v is None:
            v = self.ct('sub', x, x)
        for f in pieces(c):
            v = self.plain('add_plain', v, f)
        return v

    def expand_poly_op(self, op):
        coeffs = tuple(ir.DenseFPElementsAttr(op.attributes['coeffs']))
        return self.poly(op.operands[0], coeffs, _field(op, 'basis'))

    def recipe_step(self, step, ins, domain):
        if step.op != 'poly_eval':
            return self.ct(step.op, *ins)
        basis, cs = step.data
        # Materialize the registered recipe instruction, then use the very
        # same lowering as for a source-level polynomial. No secondary IR.
        op = _op('fhe.poly_eval', ins, [_ct(ins[0], level=None, scale=None)], {
            'basis': attr(basis), 'domain': attr(list(map(float, domain))),
            'coeffs': ir.DenseElementsAttr.get([_f64(c) for c in cs])})
        op.verify()
        v = self.expand_poly_op(op)
        op.erase()
        return v

    def replace(self, old, new):
        if self.range_edges:
            for key, edge in self.range_edges.items():
                if edge == old:
                    self.range_edges[key] = new
        old.replace_all_uses_with(new)

    def visit(self, op, depth=0):
        name = op.name.removeprefix('fhe.')
        require(op.name.startswith('fhe.'), f'illegal Stage 1 source operation {op.name}')
        require(set(op.attributes) <= _SOURCE_ATTRS.get(name, set()), f'unexpected source attributes on {op.name}')
        if name == 'const_raw' and depth:
            source = self.literals.sources.get(_field(op, 'raw_id'))
            require(source is None or type(source) is bytes, 'an isolated fhe.region cannot read external raw sources')
        if name == 'region':
            # MLIR verification before expansion checked IsolatedFromAbove,
            # effect freedom, the contract, ports, and terminator.
            require(depth < 128, 'excessive region nesting')
            body = op.regions[0].blocks[0]
            for formal, actual in zip(body.arguments, op.operands, strict=True):
                self.replace(formal, actual)
            *inner, term = _ops(body)
            for nested in inner:
                nested.move_before(op)
                self.visit(nested, depth + 1)
            outputs = list(term.operands)
        elif name == 'custom_call':
            require(not depth and logical_data(_field(op, 'params', {})), 'non-pure or non-logical custom call')
            c = self.calls.resolve(_callee(op)).contract
            require(len(op.operands) == len(c.inputs) and len(op.results) == len(c.outputs), 'custom call signature mismatch')
            return
        elif name in ('nonlinear', 'poly_eval'):
            x, = op.operands
            with op.location, ir.InsertionPoint(op):
                if name == 'poly_eval':
                    v = self.expand_poly_op(op)
                else:
                    selector = {k: _field(op, k) for k in ('fn', 'profile', 'params', 'domain') if k in op.attributes}
                    recipe = self.recipes.resolve(**selector)
                    i = len(self.selectors)
                    self.selectors.append(selector)
                    self.fingerprints.append(recipe.fingerprint())
                    # Distinct, neutral boundary operations keep real SSA uses
                    # even for an identity or a folded-to-constant recipe.
                    entry = self.plain('add_plain', x, 0.)
                    entry.owner.attributes[_ENTRY] = attr(i)
                    values = [entry]
                    for s in recipe.steps:
                        ins = [values[j] for j in s.inputs]
                        values.append(self.recipe_step(s, ins, recipe.domain))
                    v = self.plain('add_plain', values[-1], 0.)
                    v.owner.attributes[_EXIT] = attr(i)
            outputs = [v]
        else:
            require(name in _BASIC or name == 'bootstrap',
                    f'unverified or unsupported Stage 1 source operation {op.name}')
            return
        for old, new in zip(op.results, outputs, strict=True):
            self.replace(old, new)
        op.erase()


def fhe_expand_and_inline(module, context, *, recipes=DEFAULT_RECIPES, custom_calls=DEFAULT_CUSTOM_CALLS,
                          raw_sources=None, _manual=False, _inferred=None, _range_edges=None):
    """Inline checked regions and expand declarative polynomials on native SSA."""
    context = catalog_candidates(context)[0]  # expansion uses only the common ring degree
    with module.context, ir.Location.unknown():
        module.operation.verify()
        exp = _Expand(module, context, recipes, custom_calls, {} if raw_sources is None else raw_sources,
                      _manual, _inferred, _range_edges)
        fn = _function(module)
        b = fn.regions[0].blocks[0]
        *ops, ret = _ops(b)
        require(ret.name == 'func.return' and len(ret.operands), 'expected nonempty func.return')
        for op in ops:
            exp.visit(op)
        fn.attributes['function_type'] = ir.TypeAttr.get(ir.FunctionType.get([v.type for v in b.arguments],
                                                                            [v.type for v in ret.operands]))
        module.operation.attributes['hefra.recipes'] = attr(exp.fingerprints)
        module.operation.attributes['hefra.recipe_selectors'] = attr(exp.selectors)
        module.operation.verify()
    return module


@dataclass(frozen=True)
class Anchor:
    inp: object
    out: object
    recipe: object


def resolve_recipe_anchors(module, recipes=DEFAULT_RECIPES, custom_calls=DEFAULT_CUSTOM_CALLS, bootstrap_profile=None):
    """Resolve *current* SSA edges after L2; never reuse pre-rewrite handles."""
    selectors = _field(module.operation, 'hefra.recipe_selectors', [])
    fingerprints = _field(module.operation, 'hefra.recipes', [])
    require(len(selectors) == len(fingerprints), 'nonlinear recipe metadata mismatch')
    ins, outs = {}, {}
    for op in _ops(_function(module, custom_calls, bootstrap_profile).regions[0].blocks[0]):
        for mark, table in ((_ENTRY, ins), (_EXIT, outs)):
            if mark not in op.attributes:
                continue
            i = _field(op, mark)
            require(type(i) is int and 0 <= i < len(selectors) and i not in table and op.name == 'fhe.add_plain',
                    'lost, duplicated or invalid nonlinear anchor')
            require(mark == _ENTRY or i in ins, 'nonlinear anchor exit precedes entry')
            table[i] = op.operands[0] if mark == _ENTRY else op.result
    require(len(ins) == len(outs) == len(selectors), 'dangling nonlinear anchor after rewriting')
    result = []
    for i, selector in enumerate(selectors):
        recipe = recipes.resolve(**selector)
        require(recipe.fingerprint() == fingerprints[i], 'nonlinear anchor recipe fingerprint mismatch')
        result.append(Anchor(ins[i], outs[i], recipe))
    return tuple(result)


resolve_anchors = resolve_recipe_anchors


def _close(a, b, tol):
    # This is an authorization bound, not a scale-producing IR operation.
    # Don't authorize a view just because the quotient rounded down to tol.
    return a == b or abs(Fraction(a) - Fraction(b)) <= Fraction(tol) * max(Fraction(a), Fraction(b))


class _Plan:
    """Topological SSA rewrite. All scale arithmetic below is node-local RN64."""
    def __init__(self, ctx, profile, calls, sources, bootstrap_profile=None, planning=None):
        self.planning = planning
        self.strict = planning is not None and planning.scale == 'strict'
        self.ctx, self.p, self.calls = ctx, profile, calls
        self.bootstrap = bootstrap_profile
        self.ladder = ctx.ladder(profile.bottom_scale)
        self.literals = _Literals(ctx, sources)
        self.values, self.pending, self.encodes, self.origins = {}, {}, {}, {}
        self.has_opaque = False

    def level(self, l):
        feasible(type(l) is int and 0 <= l < len(self.ladder), 'FHE level outside catalogue')
        return l

    def input(self, ty, *, default_level=None):
        if isinstance(ty, ir.RankedTensorType):
            t = ir.RankedTensorType(ty)
            require(len(t.shape) == 1 and 0 < t.shape[0] <= self.ctx.N//2 and isinstance(t.element_type, ir.F64Type),
                    'raw slot tensor must fit N/2')
            return ty
        t = info(ty)
        require(t and t['kind'] in ('fhe.ct', 'fhe.pt') and t['ctx'] == 'ctx0', 'invalid FHE port')
        if t['kind'] == 'fhe.pt':
            require(t['level'] is not None and t['scale'] is not None, 'external PT needs a fixed type')
            self.level(t['level'])
            positive(t['scale'])
            return ty
        if self.strict:
            require(t['scale'] is not None and t['level'] is not None,
                    'strict scale: specify ciphertext input level and scale')
        default = len(self.ladder)-1 if default_level is None else self.level(default_level)
        l = default if t['level'] is None else self.level(t['level'])
        return ct_type(ctx=t['ctx'], keyset=t['keyset'], ncomp=t['ncomp'], level=l,
                       scale=self.ladder[l] if t['scale'] is None else positive(t['scale']))

    def emit(self, name, xs, **fields):
        x = xs[0]
        t = info(x.type)
        require(t and t['kind'] == 'fhe.ct', f'fhe.{name} requires a ciphertext')
        l, s, n = t['level'], t['scale'], t['ncomp']
        if len(xs) == 2:
            u = info(xs[1].type)
            plain = name.endswith('_plain')
            require(u and u['kind'] == ('fhe.pt' if plain else 'fhe.ct') and u['ctx'] == t['ctx']
                    and (plain or t['keyset'] == u['keyset']) and l == u['level'], f'fhe.{name}: incompatible operands')
            if name in ('mul', 'mul_plain'):
                s = positive(s * u['scale'])
                if not plain:
                    require(n == u['ncomp'] == 2, 'mul expects 2 components')
                    n = 3
            else:
                require(s == u['scale'], 'scale_bits mismatch')
                if not plain:
                    n = max(n, u['ncomp'])
        elif name == 'square':
            require(n == 2, 'square expects 2 components')
            s, n = positive(s*s), 3
        elif name in ('relin', 'rotate', 'conjugate'):
            require(n == (3 if name == 'relin' else 2), f'{name}: invalid component count')
            feasible(self.ctx.ordered_P, f'{name}: missing auxiliary basis P')
            n = 2
        elif name == 'rescale_next':
            s, l = positive(s / self.ctx.divisor(l)), l - 1
        elif name == 'mod_drop':
            dst = self.level(fields['target_level'])
            require(dst < l and set(self.ctx.basis_at_level[dst]) < set(self.ctx.basis_at_level[l]),
                    'mod_drop target must be a lower strict subset')
            l = dst
        elif name == 'reinterpret_scale':
            target = positive(fields['target_scale'])
            require(s < target and _close(s, target, self.p.rel_tol),
                    'reinterpret_scale must raise the smaller scale within rel_tol')
            s = target
        else:
            require(name == 'neg', f'unsupported FHE primitive {name}')
        attrs = {k: _f64(v) if k == 'target_scale' else _i32(v) for k, v in fields.items()}
        y = _op('fhe.' + name, xs, [_ct(x, level=l, scale=s, ncomp=n)], attrs).result
        if name == 'mod_drop':
            self.origins[y] = self.origins.get(x, x)
        return y

    def encode(self, raw, l, s, ctx='ctx0'):
        self.level(l)
        feasible(math.log2(positive(s)) >= self.p.b_min, 'encode scale below b_min')
        owner = raw.owner
        source = ((_field(owner, 'sha256'), raw.type) if isinstance(raw, ir.OpResult)
                  and owner.operation.name == 'fhe.const_raw' else raw)
        key = (source, ctx, l, scale_bits(s))
        if key not in self.encodes:
            self.encodes[key] = _op('fhe.encode', [raw], [pt_type(ctx=ctx, level=l, scale=s)],
                                    {'level': _i32(l), 'scale': _f64(s)}).result
        return self.encodes[key]

    def get(self, v, l=None, s=None):
        # A downstream PT, whether pre-encoded or deferred, can constrain
        # the selected exit of an upstream automatic bootstrap.
        check = feasible if self.planning is not None else require
        if v not in self.pending:
            x = self.values[v]
            if l is not None or s is not None:
                t = info(x.type)
                check(t and t['kind'] == 'fhe.pt' and (l is None or t['level'] == l) and (s is None or t['scale'] == s),
                      'externally encoded PT conflicts with consumer')
            return x
        raw, ctx, fixed_l, fixed_s = self.pending[v]
        check((l is None or fixed_l is None or fixed_l == l) and (s is None or fixed_s is None or fixed_s == s),
              'explicit encode conflicts with its consumer')
        l = fixed_l if l is None else l
        s = fixed_s if s is None else s
        require(l is not None and s is not None, 'encode needs a fixed or consumer-constrained level and scale')
        if self.strict:
            # A unique consumer constraint may fill a hole, but automatic
            # per-use specialization would make another planning decision.
            self.pending[v] = raw, ctx, l, s
        return self.encode(raw, l, s, ctx)

    def custom_inputs(self, c, vs, op):
        # Select the actual edge before resolving references: a shared product
        # can have both a raw CT3 and a managed CT2 version in this call.
        require(len(vs) == len(c.inputs), 'custom call input count mismatch')
        xs = []
        for i, (v, kind) in enumerate(zip(vs, c.inputs, strict=True)):
            if kind == 'ct3' and v in self.products:
                xs.append(self.products[v])
            else:
                xs.append(None if v in self.pending else self._operand(op, i, v))
        if all(x is not None for x in xs):
            return xs

        ports, _ = c._input_ports((v if x is None else x).type for v, x in zip(vs, xs, strict=True))
        levels, scales = {}, {}
        links = [[] for _ in vs]
        for i, p in enumerate(ports):
            l, s = self.pending[vs[i]][2:] if xs[i] is None else (p['level'], p['scale'])
            if l is not None:
                levels[i] = l
            if s is not None:
                scales[i] = s
        for i, rule in enumerate(c.input_rules):
            if rule is None:
                continue
            j = rule.same_as
            if j is None:
                levels.setdefault(i, rule.level)
                scales.setdefault(i, scale_from_bits(rule.scale_bits))
            else:
                links[i].append(j)
                links[j].append(i)

        # Equality is symmetric. Propagate each field independently so partial
        # encodes can anchor a cycle. Never overwrite a fixed value: get rejects
        # missing anchors and infer checks all edges for conflicting anchors.
        for known in (levels, scales):
            work = list(known)
            while work:
                i = work.pop()
                for j in links[i]:
                    if j not in known:
                        known[j] = known[i]
                        work.append(j)
        return [self.get(vs[i], levels.get(i), scales.get(i)) if x is None else x for i, x in enumerate(xs)]

    def solve(self, x, target):
        t = info(x.type)
        return positive(positive(self.ctx.divisor(t['level']) * target) / t['scale'])

    def repair(self, x, target):
        t = info(x.type)
        pt = self.encode(self.literals.get(1.), t['level'], self.solve(x, target), t['ctx'])
        return self.emit('rescale_next', [self.emit('mul_plain', [x, pt])])

    def subset(self, l, dst):
        return set(self.ctx.basis_at_level[dst]) < set(self.ctx.basis_at_level[l])

    def to_level(self, x, dst):
        while (l := info(x.type)['level']) > dst:
            if self.subset(l, dst):
                return self.emit('mod_drop', [x], target_level=dst)
            x = self.repair(x, self.ladder[l-1])
        return x

    def tiny(self, x, y, *, repaired=False):
        s, t = info(x.type)['scale'], info(y.type)['scale']
        feasible(_close(s, t, self.p.rel_tol) and
                 (not repaired or s == t or math.nextafter(min(s,t), math.inf) == max(s,t)),
                 'forward-recomputed scales cannot be aligned')
        if s < t:
            x = self.emit('reinterpret_scale', [x], target_scale=t)
        elif t < s:
            y = self.emit('reinterpret_scale', [y], target_scale=s)
        return x, y

    def align(self, x, y):
        a, b = info(x.type), info(y.type)
        l, k = a['level'], b['level']
        if l < k:
            return self.align(y, x)[::-1]
        close = _close(a['scale'], b['scale'], self.p.rel_tol)
        if close and (l == k or self.subset(l, k)):
            return self.tiny(self.to_level(x, k), y)
        if l > k:
            return self.tiny(self.repair(self.to_level(x, k+1), b['scale']), y, repaired=True)
        for v, other, reverse in ((x, y, False), (y, x, True)):
            if v in self.origins:
                restored = self.to_level(self.origins[v], k+1)
                pair = self.tiny(self.repair(restored, info(other.type)['scale']), other, repaired=True)
                return pair[::-1] if reverse else pair
        feasible(l > 0, 'cannot align different scales at level 0')
        return self.tiny(self.repair(x, self.ladder[l-1]), self.repair(y, self.ladder[l-1]), repaired=True)

    def private_symbol(self):
        symbol = f'__hefra_template_{self.site}'
        self.site += 1
        return symbol + '_' if symbol == _field(self.fn, 'sym_name') else symbol

    def _operand(self, op, i, v):
        if self.planning is not None and (op, i) in self.direct and v in self.products:
            return self.products[v]
        return self.get(v)

    def _align_to(self, x, fixed):
        """Only the non-sealed operand may be changed at this join."""
        t, goal = info(x.type), info(fixed.type)
        level, s = goal['level'], goal['scale']
        feasible(t['level'] >= level, 'cannot raise the other operand to a sealed level')
        if t['level'] > level and (not self.subset(t['level'], level) or t['scale'] > s or
                                   not _close(t['scale'], s, self.p.rel_tol)):
            x = self.repair(self.to_level(x, level + 1), s)
        else:
            x = self.to_level(x, level)
        feasible(info(x.type)['scale'] <= s, 'cannot adjust a sealed scale')
        return self.tiny(x, fixed)[0]

    def visit(self, op, explicit, rescales):
        name = op.name.removeprefix('fhe.')
        require(op.name.startswith('fhe.') and name in _BASIC | {'custom_call', 'bootstrap'},
                f'unsupported or unexpanded source operation {op.name}')
        vs = list(op.operands)
        raw_product = None
        if name == 'const_raw':
            self.input(op.result.type)
            ys = [_op(op.name, [], [op.result.type], _attrs(op)).result]
        elif name == 'encode':
            t = info(op.result.type)
            l, s = _field(op, 'level', t['level']), _field(op, 'scale', t['scale'])
            if l is not None:
                self.level(l)
            if s is not None:
                positive(s)
            self.pending[op.result] = (self.get(vs[0]), t['ctx'], l, s)
            return
        elif name.endswith('_plain'):
            x = self._operand(op, 0, vs[0])
            t = info(x.type)
            l = t['level']
            auto = not self.strict and name == 'mul_plain' and op.result not in explicit
            free = vs[1] in self.pending and self.pending[vs[1]][3] is None
            solve = not self.strict and ((auto and (self.planning is None or free)) or
                                         (name == 'mul_plain' and op.result in rescales and free))
            s = self.solve(x, self.ladder[l-1]) if solve else (None if name == 'mul_plain' else t['scale'])
            v = self.emit(name, [x, self.get(vs[1], l, s)])
            if self.planning is not None and name == 'mul_plain':
                self.products[op.result] = raw_product = v
            if auto:
                v = self.emit('rescale_next', [v])
                if solve:
                    feasible(_close(info(v.type)['scale'], self.ladder[l-1], self.p.rel_tol),
                             'forward-recomputed mul_plain scale outside rel_tol')
            ys = [v]
        elif name == 'bootstrap':
            require(set(op.attributes) <= _SOURCE_ATTRS[name], 'unexpected source attributes on fhe.bootstrap')
            project = _field(op, 'real_projection', False)
            require(type(project) is bool, 'invalid bootstrap real_projection')
            port = info(op.result.type)
            target = _field(op, 'target_level', port['level'])
            if self.planning is not None and self.planning.boot == 'strict':
                require(target is not None, 'strict boot: specify target_level for each bootstrap')
            x = self._operand(op, 0, vs[0])
            if type(self.bootstrap) is BootstrapTrial:
                v = self.bootstrap.emit(self, x, target, real_projection=project)
            else:
                require(not project, 'real_projection needs a matching bootstrap strategy')
                require(type(self.bootstrap) is BootstrapProfile, 'unverified bootstrap: supply a BootstrapProfile')
                if target is None:
                    target = len(self.ladder)-1-self.bootstrap.depth
                site = BootstrapSite(self.bootstrap, target)
                v = site.emit(self.fn, self.private_symbol(), x, self.ctx, self.p)
            feasible(port['scale'] is None or port['scale'] == info(v.type)['scale'],
                     'conflicting fixed bootstrap result scale')
            ys = [v]
        elif name == 'custom_call':
            call = self.calls.resolve(_callee(op))
            c = call.contract
            require(set(op.attributes) <= _SOURCE_ATTRS[name] and logical_data(_field(op, 'params', {})),
                    'unexpected custom call attributes or parameters')
            c.check_params(_field(op, 'params', {}))
            require(len(op.results) == len(c.outputs) and
                    all((info(a.type) or {}).get('kind') == ('fhe.pt' if rule.ncomp == 1 else 'fhe.ct')
                        for a, rule in zip(op.results, c.outputs, strict=True)), 'custom call result kind mismatch')
            xs = self.custom_inputs(c, vs, op)
            types = c.infer(tuple(x.type for x in xs), self.ctx, planning=True)
            if call.route == 'A' and isinstance(call.template, SelfAddTemplate):
                v, = xs
                for _ in range(call.template.doublings):
                    v = self.emit('add', [v, v])
                require((v.type,) == tuple(types), 'Route A template violates frozen contract')
                ys = [v]
            elif call.route == 'A':
                ys = emit_template_call(self.fn, self.private_symbol(), call, xs, types, op.attributes.get('params'))
            else:
                self.has_opaque = True
                attrs = _attrs(op) | {'contract': _contract_attr(c), 'contract_sha256': attr(c.sha256),
                                      'hefra.custom_route': attr(call.route)}
                ys = list(_op(op.name, xs, types, attrs).results)
        else:
            require(name in _BASIC, f'unsupported or unexpanded source op {op.name}')
            xs = [self._operand(op, i, v) for i, v in enumerate(vs)]
            if name in ('add', 'sub', 'mul'):
                locked = self.sealed.get(op, ()) if self.planning is not None else ()
                if self.strict or len(locked) == 2:
                    a, b = (info(x.type) for x in xs)
                    feasible(a['level'] == b['level'] and (name == 'mul' or a['scale'] == b['scale']),
                             f'fhe.{name}: level or scale_bits mismatch (automatic alignment disabled)')
                elif locked:
                    i, = locked
                    if name == 'mul':
                        level = info(xs[i].type)['level']
                        feasible(info(xs[1-i].type)['level'] >= level, 'cannot raise to a sealed level')
                        xs[1-i] = self.to_level(xs[1-i], level)
                    else:
                        xs[1-i] = self._align_to(xs[1-i], xs[i])
                elif name in ('add', 'sub'):
                    xs = self.align(*xs)
                else:
                    level = min(info(x.type)['level'] for x in xs)
                    xs = [self.to_level(x, level) for x in xs]
            fields = {k: _field(op, k) for k in ('step', 'target_level', 'target_scale') if k in op.attributes}
            v = self.emit(name, xs, **fields)
            if name == 'mod_drop' and self.planning is not None:
                self.origins.pop(v, None)  # align may undo only its own implicit projections
            if name in ('square', 'mul'):
                self.products[op.result] = raw_product = v
                if not self.strict and op.result not in explicit:
                    v = self.emit('rescale_next', [self.emit('relin', [v])])
            ys = [v]
        if self.planning is not None and name != 'const_raw':
            for src, dst in zip(op.results, ys, strict=True):
                before = info(src.type)
                after = info((dst if raw_product is None else raw_product).type)
                feasible(all(before[k] is None or before[k] == after[k] for k in ('level', 'scale')),
                         f'fhe.{name}: fixed result level or scale conflicts with actual arithmetic')
        for k in (_ENTRY, _EXIT):
            if k in op.attributes:
                ys[0].owner.attributes[k] = op.attributes[k]
        self.values.update(zip(op.results, ys, strict=True))

    def function(self, fn):
        b = fn.regions[0].blocks[0]
        def entry_level(v):
            # One global contract: every direct refresh requests the same
            # level. Other consumers retain the ordinary top-level default.
            if self.bootstrap is None or {u.owner.name for u in v.uses} != {'fhe.bootstrap'}:
                return None
            return self.bootstrap.contract.proposal.input_level if type(self.bootstrap) is BootstrapTrial else 0
        types = [self.input(v.type, default_level=entry_level(v)) for v in b.arguments]
        new = ir.Operation.create('func.func', regions=1, attributes=_attrs(fn))
        self.fn, self.site = new, 0
        entry = new.regions[0].blocks.append(*types)
        self.values.update(zip(b.arguments, entry.arguments, strict=True))
        *ops, ret = _ops(b)
        require(ret.name == 'func.return', 'expected func.return')
        self.products = {}
        if self.planning is not None:
            explicit, rescales = self._application_edges(ops, ret)
        else:
            explicit, rescales = self._default_edges(ops, ret)
        with ir.InsertionPoint(entry):
            for op in ops:
                with op.location:
                    self.visit(op, explicit, rescales)
            ys = [self._operand(ret, i, v) for i, v in enumerate(ret.operands)]
            _op('func.return', ys, [])
        new.attributes['function_type'] = ir.TypeAttr.get(ir.FunctionType.get(types, [v.type for v in ys]))
        return new

    def _application_edges(self, ops, ret):
        # The same producer can feed a delayed reduction, an ordinary use
        # and a return. Keep the raw product for precisely the former uses.
        self.direct, self.sealed = set(), {}
        if self.strict:
            return set(), set()
        linear = {'fhe.add', 'fhe.sub', 'fhe.neg', 'fhe.rotate', 'fhe.conjugate'}
        products = {'fhe.mul_plain', 'fhe.mul', 'fhe.square'}
        pre, uses, rescales = set(), {}, set()
        for op in (*ops, ret):
            if SEAL in op.attributes:
                indices = unpack(op.attributes[SEAL])
                del op.attributes[SEAL]
                require(type(indices) is list and all(type(i) is int and 0 <= i < len(op.operands) for i in indices),
                        'hefra.seal must list operand indices')
                self.sealed[op] = set(indices)
            if op.name in products or op.name == 'fhe.relin' or (op.name in linear and all(v in pre for v in op.operands)):
                pre.add(op.result)
            if op.name == 'fhe.rescale_next':
                rescales.add(op.operands[0])
            kinds = self.calls.resolve(_callee(op)).contract.inputs if op.name == 'fhe.custom_call' else ()
            for i, v in enumerate(op.operands):
                uses.setdefault(v, []).append((op, i))
                if (i in self.sealed.get(op, ()) or (i < len(kinds) and kinds[i] == 'ct3') or
                        op.name in ('fhe.relin', 'fhe.rescale_next', 'fhe.mod_drop', 'fhe.reinterpret_scale')):
                    self.direct.add((op, i))
        for op in reversed(ops):
            if op.name in linear and op.result in pre and all(e in self.direct for e in uses.get(op.result, ())):
                self.direct.update((op, i) for i in range(len(op.operands)))
                if op.result in rescales:
                    rescales.update(op.operands)
        return {v for v, edges in uses.items() if all(e in self.direct for e in edges)}, rescales

    def _default_edges(self, ops, ret):
        rescales = {o.operands[0] for o in ops if o.name == 'fhe.rescale_next'}
        if rescales:
            # A linear reduction of products can share one trailing rescale. Do
            # not pull steady-scale values (in particular residuals) into it.
            linear = {'fhe.add', 'fhe.sub', 'fhe.neg', 'fhe.rotate', 'fhe.conjugate'}
            pre_rescale, uses = set(), {}
            for op in (*ops, ret):
                for v in op.operands:
                    uses.setdefault(v, []).append(op)
                if (op.name in ('fhe.mul_plain', 'fhe.relin') or
                        op.name in linear and all(v in pre_rescale for v in op.operands)):
                    pre_rescale.add(op.result)

            # Only defer if every consumer agrees. func.return is a use too,
            # so an independently observed product keeps its ordinary scale.
            for op in reversed(ops):
                if op.name in linear and op.result in rescales and op.result in pre_rescale:
                    if all(u.name == 'fhe.rescale_next' or (len(u.results) == 1 and u.result in rescales)
                           for v in op.operands for u in uses[v]):
                        rescales.update(op.operands)
        explicit = rescales | {o.operands[0] for o in ops if o.name == 'fhe.relin'}
        # A CT3 input explicitly requests the raw product on that edge. Keep
        # ordinary consumers' automatic C2 path, but never create a dead
        # relin/rescale (and require its EVK) for an exclusively CT3 product.
        raw, other = set(), set()
        for op in (*ops, ret):
            kinds = self.calls.resolve(_callee(op)).contract.inputs if op.name == 'fhe.custom_call' else ()
            for i, v in enumerate(op.operands):
                (raw if i < len(kinds) and kinds[i] == 'ct3' else other).add(v)
        explicit.update(raw - other)
        return explicit, rescales


def fhe_level_and_scale_plan(module, context, profile=Profile(), *, custom_calls=DEFAULT_CUSTOM_CALLS,
                             raw_sources=None, allow_research=False, bootstrap_profile=None):
    """Plan to a fresh native function, publishing only a fully verified candidate."""
    return _materialize(module, context, profile, custom_calls, raw_sources, allow_research, bootstrap_profile, None)


def _materialize(module, context, profile, custom_calls, raw_sources, allow_research, bootstrap_profile, planning,
                 range_edges=None):
    contexts = catalog_candidates(context)
    with module.context, ir.Location.unknown():
        if planning is None or not planning.passes:  # otherwise checked at author handoff
            module.operation.verify()
        fn = _function(module)
        for i, ctx in enumerate(contexts):
            ctx.security_check()
            scratch = ir.Module.create()
            sources = {} if raw_sources is None else dict(raw_sources)
            with ir.InsertionPoint(scratch.body):
                try:
                    plan = _Plan(ctx, profile, custom_calls, sources, bootstrap_profile, planning)
                    plan.function(fn)
                    # Let the planner reject incompatible candidates (including
                    # a missing P for key switching) before parsing the context.
                    crypto = crypto_attr(ctx)
                    scratch.operation.attributes['fhe.crypto_context'] = crypto
                    scratch.operation.verify()
                except PlanningUnsat:
                    if i+1 < len(contexts):
                        continue
                    raise
            # Publish the whole verified symbol table, including temporary
            # Route A and bootstrap declarations referenced by the definition.
            for view in list(scratch.body.operations):
                view.operation.move_before(fn)
            if range_edges:
                # Resolve to the actual result after implicit relin/rescale and
                # other management. No analysis tag enters the planned graph.
                for key, edge in range_edges.items():
                    range_edges[key] = plan.values.get(edge)
            fn.erase()
            module.operation.attributes['fhe.crypto_context'] = crypto
            if allow_research and plan.has_opaque:
                module.operation.attributes['hefra.research_opaque'] = ir.BoolAttr.get(True)
            elif 'hefra.research_opaque' in module.operation.attributes:
                del module.operation.attributes['hefra.research_opaque']
            if raw_sources is not None:
                raw_sources.update(sources)
            module.operation.verify()
            return module
