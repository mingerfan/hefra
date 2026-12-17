"""Native Gate 1A: structural verification followed by one numeric SSA walk.

Bounds describe the *source* reference value and a separate perturbation in
current decoded-slot units. Failure to prove a bound is not evidence of wrap.
Only deterministic unwrapped integer coefficients can witness an unsafe edge.
"""
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
import math
import struct
import warnings

from ..mlir import ir, passmanager, inspect_attr
from ._native_bootstrap import BootstrapSite
from ._native_bootstrap_plan import BootstrapBindings
from ._native_contracts import DEFAULT_CUSTOM_CALLS, logical_data
from ._native_data import (CryptoContext, NumericWarning, Profile, Stage1Error, feasible,
                           _fields, _integer, _nonnegative, _real_sequence,
                           positive, require)
from ._native_keyswitch_plan import plan_keyswitches, primitive
from ._native_mlir import info, unpack
from ._native_plan import _close, _contract_attr, resolve_recipe_anchors
from ._native_templates import function_layout
from .nonlinear import DEFAULT_RECIPES


@dataclass(frozen=True)
class Bound:
    lo: float | None
    hi: float  # magnitude if lo is None; a magnitude does not imply real slots
    error: float
    coeffs: tuple[int, ...] | None = None

    @property
    def magnitude(self):
        return self.hi if self.lo is None else max(abs(self.lo), abs(self.hi))


@dataclass(frozen=True)
class Analysis:
    conclusion: str
    diagnostic: str | None
    bounds: dict  # keyed by actual ir.Value, not names or wrapper identity
    pending: dict
    conditional_conclusion: str


_UNBOUNDED = Bound(None, math.inf, math.inf)


def _round(q, direction=math.inf):
    """Round an exact rational outwards, including subnormal and overflow cases."""
    try:
        f = float(q)
    except OverflowError:
        f = math.inf if q > 0 else -math.inf
    if (direction > 0 and f < q) or (direction < 0 and f > q):
        f = math.nextafter(f, direction)
    return f


def _finite(*xs):
    return all(math.isfinite(x.magnitude) and math.isfinite(x.error) for x in xs)


def _add(a, b, subtract):
    # An uncertified HE error does not erase the ideal source domain. This
    # distinction matters at a second bootstrap after ordinary arithmetic.
    if not (math.isfinite(a.magnitude) and math.isfinite(b.magnitude)):
        return _UNBOUNDED
    e = _round(Fraction(a.error) + Fraction(b.error)) if _finite(a, b) else math.inf
    if a.lo is None or b.lo is None:
        y = Bound(None, _round(Fraction(a.magnitude) + Fraction(b.magnitude)), e)
    else:
        lo = Fraction(a.lo) + Fraction(-b.hi if subtract else b.lo)
        hi = Fraction(a.hi) + Fraction(-b.lo if subtract else b.hi)
        y = Bound(_round(lo, -math.inf), _round(hi), e)
    if a.coeffs is not None and b.coeffs is not None:
        y = replace(y, coeffs=tuple(x-z if subtract else x+z for x, z in zip(a.coeffs, b.coeffs, strict=True)))
    return y


def _mul(a, b, *, square=False):
    if not (math.isfinite(a.magnitude) and math.isfinite(b.magnitude)):
        return _UNBOUNDED
    m, n = Fraction(a.magnitude), Fraction(b.magnitude)
    error = math.inf
    if _finite(a, b):
        e, f = Fraction(a.error), Fraction(b.error)
        error = _round(m*f + n*e + e*f)
    if a.lo is None or b.lo is None:
        return Bound(None, _round(m*n), error)
    if square:
        lo = 0 if a.lo <= 0 <= a.hi else min(Fraction(a.lo)**2, Fraction(a.hi)**2)
        hi = m*m
    else:
        products = [Fraction(x)*Fraction(y) for x in (a.lo, a.hi) for y in (b.lo, b.hi)]
        lo, hi = min(products), max(products)
    return Bound(_round(lo, -math.inf), _round(hi), error)


def _scale_error(x, ratio=Fraction(1), extra=0.):
    error = math.inf
    if _finite(x) and math.isfinite(extra):
        error = _round(ratio*Fraction(x.error) + abs(ratio-1)*Fraction(x.magnitude) + Fraction(extra))
    return replace(x, error=error)


def _bounds_for_args(args, context, profile, input_bounds):
    require(type(input_bounds) is dict and all(_integer(i, 0, len(args)) for i in input_bounds),
            'input bounds must be indexed by argument position')
    bounds = {}
    for i, v in enumerate(args):
        d = input_bounds.get(i, {})
        if type(d) in (tuple, list):
            d = {'real_interval': d}
        elif type(d) in (int, float):
            d = {'max_abs_bound': d}
        require(_fields(d, (), ('real_interval', 'max_abs_bound', 'error'))
                and not ('real_interval' in d and 'max_abs_bound' in d), 'invalid input bounds')
        e = d.get('error', 0. if isinstance(v.type, ir.RankedTensorType) else profile.E_init)
        require(_nonnegative(e), 'invalid input absolute error bound')
        if 'real_interval' in d:
            r = d['real_interval']
            require(_real_sequence(r, 2) and r[0] <= r[1], 'invalid input real_interval')
            bounds[v] = Bound(_round(r[0], -math.inf), _round(r[1]), _round(e))
        else:
            m = d.get('max_abs_bound', context.default_input_bound)
            require(_nonnegative(m), 'invalid input max_abs_bound')
            bounds[v] = Bound(None, _round(m), _round(e))
    return bounds


@lru_cache(maxsize=16)
def _cos_bounds(n, unit):
    """Outward integer intervals for unit*cos(pi*k/n) via positive half angles."""
    if n == 2:
        return ((unit, unit), (0, 0))
    prev = _cos_bounds(n//2, unit)
    row = [(unit, unit)]
    for k in range(1, n//2):
        if not k % 2:
            row.append(prev[k//2])
        else:
            lo, hi = prev[k] if k <= n//4 else (-prev[n//2-k][1], -prev[n//2-k][0])
            row.append((math.isqrt(unit*(unit+lo)//2), 1 + math.isqrt(unit*(unit+hi)//2)))
    return (*row, (0, 0))


def _small_coeffs(values, scale, n):
    """Exact ties-to-even coefficients for small real or complex slot vectors.

    Combine conjugate-pair contributions in Q[z]/(z**n+1) before bounding
    cosines. A surviving nonconstant basis coefficient rules out a half tie.
    No FFT rounding (or execution of shadow IR) enters a rejection decision.
    """
    factor = Fraction(scale)/n
    # Re((a+ib) exp(-i theta)) = a cos(theta) + b cos(theta-pi/2).
    # Accumulate BOTH before rounding, including the X^(N/2) coefficient.
    terms = [(pow(5, i, 2*n), shift, Fraction(w)*factor) for i, v in enumerate(values)
             for shift, w in ((0, v.real), (n//2, v.imag)) if w]
    coeffs = []
    for j in range(n):
        p = [0]*n
        for e, shift, weight in terms:
            for exponent in (j*e-shift, shift-j*e):
                sign, k = divmod(exponent % (2*n), n)
                p[k] += -weight if sign else weight
        pairs = [(k, 2*p[k]) for k in range(1, n//2) if p[k]]
        if not pairs:
            coeffs.append(round(p[0]))
            continue
        unit = 1 << 80
        while True:
            lo = hi = p[0]*unit
            cs = _cos_bounds(n, unit)
            for k, w in pairs:
                a, b = cs[k]
                lo += w*(a if w > 0 else b)
                hi += w*(b if w > 0 else a)
            a, b = round(Fraction(lo, unit)), round(Fraction(hi, unit))
            if a == b:
                coeffs.append(a)
                break
            unit *= unit
    return tuple(coeffs)


def _encode(x, values, count, scale, context, profile):
    n = context.N
    c = None
    if values is not None:
        x = Bound(min(values), max(values), 0.)
    # Compact tensors omit trailing slots; the *encoded* range includes zero.
    if count < n//2 and x.lo is not None:
        x = replace(x, lo=min(x.lo, 0.), hi=max(x.hi, 0.))
    if values is not None:
        if x.lo == x.hi:
            c = (round(Fraction(x.lo)*Fraction(scale)),) + (0,)*(n-1)
        elif n <= 64:
            c = _small_coeffs(values, scale, n)
    e = max(profile.E_enc_allow, _round(Fraction(n, 2)/Fraction(scale)))
    if c is not None and x.lo == x.hi and c[0] == Fraction(x.lo)*Fraction(scale):
        e = profile.E_enc_allow
    return replace(_scale_error(x, extra=e), coeffs=c)


def _steady(t, profile):
    feasible(abs(math.log2(t['scale']) - math.log2(profile.bottom_scale)) <= profile.drift_band,
             f"post-rescale steady scale outside drift band at level {t['level']}")


def _recipe_exit(y, bb, fn, approx_error):
    """Switch *both* the reference and its error back to the source function."""
    eps = Fraction(approx_error)
    lo, hi = None, math.inf
    if y.lo is not None and math.isfinite(y.magnitude):
        lo, hi = _round(Fraction(y.lo)-eps, -math.inf), _round(Fraction(y.hi)+eps)
    if fn == 'hefra.relu@1':
        f_lo, f_hi = max(0., bb.lo), max(0., bb.hi)
        lo, hi = (f_lo, f_hi) if lo is None else (max(lo, f_lo), min(hi, f_hi))
        require(lo <= hi, 'nonlinear approximation record contradicts audited function range')
    return Bound(lo, hi, _round(Fraction(y.error)+eps) if math.isfinite(y.error) else math.inf)


def _type(t, context):
    if isinstance(t, ir.RankedTensorType):
        require(len(t.shape) == 1 and _integer(t.shape[0], 1, context.N//2+1)
                and isinstance(t.element_type, ir.F64Type), 'expected compact real slot tensor fitting N/2')
        return dict(kind='tensor', count=t.shape[0])
    d = info(t)
    require(d and d['kind'] in ('fhe.ct', 'fhe.pt') and d['ctx'] == 'ctx0'
            and _integer(d['level'], 0, len(context.basis_at_level)),
            'expected a planned CKKS type with level in the context')
    positive(d['scale'])
    return d


def _check_call(op, outs, context, profile, custom_calls, allow_research, declarations):
    attrs = op.attributes
    callee = ir.FlatSymbolRefAttr(attrs['callee']).value
    if op.name == 'func.call':
        # function_layout bound the private declaration to this template and
        # checked there are no other callees. MLIR checked the signature.
        _, call = declarations[callee]
        if isinstance(call, BootstrapSite):
            require(len(op.operands) == len(outs) == 1 and
                    op.result.type == call.result_type(op.operands[0].type, context, profile),
                    'bootstrap planned signature mismatch')
            _steady(outs[0], profile)
            return call
    else:
        call = custom_calls.resolve(callee)
        require(call.route == 'B' and allow_research, 'opaque custom call requires research opt-in')
        require('contract_sha256' in attrs and unpack(attrs['contract_sha256']) == call.contract.sha256
                and 'contract' in attrs and attrs['contract'] == _contract_attr(call.contract),
                'custom contract digest or descriptor mismatch')
        require('hefra.custom_route' not in attrs or unpack(attrs['hefra.custom_route']) == call.route,
                'custom call route does not match registry')
        require('params' not in attrs or logical_data(unpack(attrs['params'])), 'invalid custom call parameters')
        call.contract.check_params(unpack(attrs['params']) if 'params' in attrs else {})
    c = call.contract
    require(c.infer(tuple(v.type for v in op.operands), context) == tuple(v.type for v in op.results),
            'custom result type does not match registered contract')
    for out, rule in zip(outs, c.outputs, strict=True):
        if rule.level_rule == 'rescale':
            _steady(out, profile)
    return call


_PRIMITIVES = {'fhe.' + s for s in ('add', 'sub', 'neg', 'square', 'mul', 'mul_plain', 'add_plain',
                                      'sub_plain', 'mod_drop', 'rescale_next', 'relin', 'rotate',
                                      'conjugate', 'encode', 'const_raw', 'reinterpret_scale', 'custom_call')}


def _hard_gate(module, context, profile, custom_calls, allow_research, recipes, bootstrap_profile=None):
    # Use the *registered native pass* to replay the dialect verifiers. In
    # particular, scale products/quotients are checked in APFloat binary64.
    try:
        pm = passmanager.PassManager.parse('builtin.module(hefra-verify-fhe-crypto-contract)')
        pm.run(module.operation)
    except Exception as exc:
        raise Stage1Error(f'Gate 1A: {exc}') from exc
    context.security_check()
    attrs = module.operation.attributes
    require('fhe.crypto_context' in attrs, 'Gate 1A requires the planned module context')
    spec = inspect_attr(attrs['fhe.crypto_context'])
    require(spec and CryptoContext.from_dict(spec['spec']) == context, 'Gate 1A context mismatch')
    fn, declarations = function_layout(module, custom_calls, bootstrap_profile)
    block = fn.regions[0].blocks[0]
    if type(bootstrap_profile) is BootstrapBindings:
        require(bootstrap_profile.input_digest == bootstrap_profile.origins(block), 'bootstrap plan input SSA changed')
    args = tuple(block.arguments)
    ops = tuple(view.operation for view in block.operations)
    require(ops and ops[-1].name == 'func.return' and len(ops[-1].operands), 'expected static Stage 1 returns')
    returns = tuple(ops[-1].operands)
    types = {v: _type(v.type, context) for v in args}
    calls = {}
    for op in ops[:-1]:
        require((op.name in _PRIMITIVES or op.name == 'func.call') and not op.regions,
                f'Gate 1A: unsupported operation {op.name}')
        ins = [types[v] for v in op.operands]
        outs = [_type(v.type, context) for v in op.results]
        types.update(zip(op.results, outs, strict=True))
        if op.name == 'fhe.encode':
            feasible(math.log2(outs[0]['scale']) >= profile.b_min, 'encode scale below b_min')
        elif op.name == 'fhe.rescale_next':
            _steady(outs[0], profile)
        elif op.name == 'fhe.reinterpret_scale':
            require(ins[0]['scale'] < outs[0]['scale'] and _close(ins[0]['scale'], outs[0]['scale'], profile.rel_tol),
                    'reinterpret_scale must raise the smaller scale within rel_tol')
        elif op.name in ('fhe.relin', 'fhe.rotate', 'fhe.conjugate'):
            require(context.ordered_P, 'key switching requires a nonempty auxiliary basis P')
        elif op.name in ('fhe.custom_call', 'func.call'):
            calls[op] = _check_call(op, outs, context, profile, custom_calls, allow_research, declarations)
    require(all(types[v]['kind'] in ('fhe.ct', 'fhe.pt') for v in returns), 'Stage 1 must return CKKS values')
    return args, ops[:-1], returns, types, calls, resolve_recipe_anchors(module, recipes, custom_calls, bootstrap_profile)


def _inline_values(op, count, raw_sources):
    # Bind all trusted bytes to the content ID on this exact SSA edge. Paths,
    # external content-store entries and absent sources supply *no* interval.
    digest = unpack(op.attributes['sha256'])
    raw_id = unpack(op.attributes['raw_id'])
    source = raw_sources.get(raw_id)
    if type(source) is not bytes:
        return None
    require(len(source) == 8*count and sha256(source).hexdigest() == digest, 'constant content mismatch')
    values = tuple(x for (x,) in struct.iter_unpack('<d', source))
    require(all(map(math.isfinite, values)), 'nonfinite inline raw value')
    return values


def _walk(args, ops, returns, types, calls, anchors, context, profile, input_bounds, raw_sources, warn, changed):
    env = _bounds_for_args(args, context, profile, input_bounds)
    literals, pending = {}, {}
    unknown = None
    failed_proof = False
    moduli = tuple(map(math.prod, context.basis_at_level))

    def note(v, reason, *, awaiting_approval=False):
        nonlocal failed_proof, unknown
        failed_proof |= not awaiting_approval
        if unknown is None:
            unknown = f'{v.get_name()}: {reason}'

    def capacity(v, b):
        t = types[v]
        modulus = moduli[t['level']]
        if b.coeffs is not None and any(2*abs(c) >= modulus for c in b.coeffs):
            raise Stage1Error(f'Unsafe (Proven Broken) at {v.get_name()}: exact coefficient exceeds centered modulus capacity')
        if not _finite(b) or 2*(Fraction(b.magnitude) + Fraction(b.error))*Fraction(t['scale']) >= modulus:
            note(v, 'coefficient capacity cannot be proven')
            return False
        return True

    entries, exits, captured = {}, {}, {}
    for a in anchors:
        require(a.out not in exits, 'conflicting nonlinear exit anchor')
        entries.setdefault(a.inp, []).append(a)
        exits[a.out] = a.recipe

    def capture(v):
        for a in entries.get(v, ()):
            b = env[v]
            lo, hi = a.recipe.domain
            require(b.lo is not None and lo <= b.lo <= b.hi <= hi,
                    f'nonlinear domain violation at {v.get_name()}: {a.recipe.profile} requires real slots within {a.recipe.domain}')
            captured[a.out] = b

    for v in args:
        if types[v]['kind'] != 'tensor':
            capacity(v, env[v])
        capture(v)
    for op in ops:
        vs = tuple(op.operands)
        out = op.results[0]
        t = types[out]
        name = op.name.removeprefix('fhe.')
        if name == 'const_raw':
            values = _inline_values(op, t['count'], raw_sources)
            env[out] = _UNBOUNDED if values is None else Bound(min(values), max(values), 0.)
            literals[out] = values
            continue
        x = env[vs[0]]
        src = types[vs[0]]
        if name == 'encode':
            y = _encode(x, literals.get(vs[0]), src['count'], t['scale'], context, profile)
        elif name in ('add', 'add_plain', 'sub', 'sub_plain'):
            sub = name.startswith('sub')
            # Distinct Python wrappers may refer to the same native value.
            y = Bound(0., 0., 0., (0,)*context.N) if sub and vs[0] == vs[1] else _add(x, env[vs[1]], sub)
        elif name in ('mul', 'mul_plain', 'square'):
            rhs = vs[0] if name == 'square' else vs[1]
            y = _mul(x, env[rhs], square=name == 'square')
            y = _scale_error(y, Fraction(src['scale'])*Fraction(types[rhs]['scale'])/Fraction(t['scale']))
        elif name == 'neg':
            y = Bound(None if x.lo is None else -x.hi, x.hi if x.lo is None else -x.lo, x.error,
                      None if x.coeffs is None else tuple(-c for c in x.coeffs))
        elif name == 'reinterpret_scale':
            y = _scale_error(x, Fraction(src['scale'])/Fraction(t['scale']))
        elif name == 'mod_drop':
            y = x
        elif name in ('rotate', 'conjugate', 'relin'):
            if op in changed:
                # The fixed-profile E_ks is not a proof for a different P or digit.
                y = replace(x, error=math.inf, coeffs=None)
                note(out, 'variable KeySwitch accuracy is not certified')
            else:
                y = replace(_scale_error(x, extra=profile.E_ks), coeffs=None)
        elif name == 'rescale_next':
            before, after = set(context.basis_at_level[src['level']]), set(context.basis_at_level[t['level']])
            divisor = Fraction(math.prod(before-after), math.prod(after-before))
            ratio = Fraction(src['scale'])/(divisor*Fraction(t['scale']))
            e = max(profile.E_rescale, _round(Fraction(context.N, 2)/Fraction(t['scale'])))
            y = _scale_error(x, ratio, e)
            y = replace(y, coeffs=None if x.coeffs is None else tuple(round(c/divisor) for c in x.coeffs))
        elif isinstance(calls.get(op), BootstrapSite):
            feasible(x.magnitude <= calls[op].profile.max_abs_input, 'bootstrap input outside reference domain')
            # Project only the ideal domain, never the uncertified HE error.
            site = calls[op]
            if site.plan and site.plan.contract.real_projection and x.lo is None:
                y = Bound(-x.magnitude, x.magnitude, math.inf)
            else:
                y = replace(x, error=math.inf, coeffs=None)
            note(out, 'bootstrap accuracy is not certified')
        elif op in calls:
            transfer = calls[op].contract.numerical_transfer
            site_proven = not failed_proof
            for result in op.results:
                if transfer is None:
                    env[result] = _UNBOUNDED
                    note(result, 'custom call lacks an applicable certified numerical transfer')
                    site_proven = False
                else:
                    m = 1 << transfer.doublings
                    y = _mul(x, Bound(m, m, 0.))
                    site_proven = capacity(result, y) and site_proven
                    if y.error > profile.E_max:
                        note(result, 'custom call output error budget cannot be proven')
                        site_proven = False
                    env[result] = y
                capture(result)
            if calls[op].route == 'B':
                pending[out] = site_proven
                note(out, 'custom call awaits Stage 2 numerical provider approval', awaiting_approval=True)
            continue
        else:
            raise Stage1Error(f'unsupported Gate 1A transfer for {op.name}')
        capacity(out, y)
        if out in exits:
            require(out in captured, 'nonlinear anchor must start before its exit')
            r = exits[out]
            y = _recipe_exit(y, captured.pop(out), r.fn, r.approx_error)
            capacity(out, y)
        env[out] = y
        capture(out)
    require(not captured, 'dangling nonlinear anchor')
    for v in returns:
        if env[v].error > profile.E_max:
            note(v, 'output error budget cannot be proven')
    if unknown is not None and warn:
        warnings.warn('Unknown: ' + unknown, NumericWarning, stacklevel=3)
    return Analysis('Verified' if unknown is None else 'Unknown', unknown, env, pending,
                    'Unknown' if failed_proof else 'Verified')


def verify_fhe_crypto_contract(module, context, profile=Profile(), *, input_bounds=None,
                               custom_calls=DEFAULT_CUSTOM_CALLS, allow_research=False,
                               recipes=DEFAULT_RECIPES, raw_sources=None, warn=True, bootstrap_profile=None,
                               keyswitches=None) -> Analysis:
    """Reject structural errors and deterministic wrap; warn once on a failed proof."""
    with module.context, ir.Location.unknown():
        graph = _hard_gate(module, context, profile, custom_calls, allow_research, recipes, bootstrap_profile)
        changed = set()
        if keyswitches is not None:
            require(keyswitches == plan_keyswitches(module, context, custom_calls, bootstrap_profile, profile,
                                                     replay=keyswitches, allow_research=allow_research),
                    'Gate 1A: KeySwitch plan or source SSA changed')
            if keyswitches.selection:
                sites = (p for p in keyswitches.sites if p.requirement.scope is None and p.requirement.contract_id is None)
                ops = (op for op in graph[1] if primitive(op, context))
                changed = {op for op, p in zip(ops, sites, strict=True) if keyswitches.width(p)}
        return _walk(*graph, context, profile, {} if input_bounds is None else input_bounds,
                     {} if raw_sources is None else raw_sources, warn, changed)
