"""Native Gate 1A: structural verification followed by one numeric SSA walk.

Bounds describe the *source* reference value and a separate perturbation in
current decoded-slot units. Failure to prove a bound is not evidence of wrap.
Only deterministic unwrapped integer coefficients can witness an unsafe edge.
"""
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
import math
import struct
import warnings

import numpy as np

from ..mlir import ir, passmanager, inspect_attr
from ._native_bootstrap import BootstrapSite
from ._native_bootstrap_plan import BootstrapBindings
from ._native_contracts import DEFAULT_CUSTOM_CALLS, logical_data
from ._native_data import (CryptoContext, NumericWarning, PlanningUnsat, Profile, Stage1Error, feasible,
                           _fields, _integer, _nonnegative, _real_sequence,
                           positive, require)
from ._native_keyswitch_plan import plan_keyswitches, primitive
from ._native_mlir import info, unpack
from ._native_plan import _close, _contract_attr, resolve_recipe_anchors
from ._native_templates import function_layout
from ._raw_store import file_witness, read_literal, read_store
from . import _range_refinement as ranges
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


@dataclass(frozen=True)
class _SlotBound:
    """Ideal slots only. None for lo denotes complex disks, not real intervals."""
    lo: np.ndarray | None
    hi: np.ndarray

    @property
    def magnitude(self):
        return self.hi if self.lo is None else np.maximum(-self.lo, self.hi)

    def map(self, fn):
        return _SlotBound(None if self.lo is None else fn(self.lo), fn(self.hi))

    def tighten(self, y):
        hi = float(self.hi.max())
        if self.lo is None:
            return replace(y, hi=min(y.hi, hi))
        return replace(y, lo=max(y.lo, float(self.lo.min())), hi=min(y.hi, hi))


def _vec_mul_outward(a, b, direction):
    r = a * b
    # Only an exact zero factor justifies skipping the outward step. In
    # particular a nonzero product that underflows to zero still needs it.
    return np.nextafter(r, direction, out=r, where=(a != 0) & (b != 0))


def _vec_add_outward(a, b, direction):
    r = a + b
    return np.nextafter(r, direction, out=r, where=(a != 0) & (b != 0) & (a != -b))


def _slot_binary(name, a, b):
    add = name in ('add', 'add_plain', 'sub', 'sub_plain')
    if a.lo is None or b.lo is None:
        op = _vec_add_outward if add else _vec_mul_outward
        return _SlotBound(None, op(a.magnitude, b.magnitude, math.inf))
    if add:
        lo, hi = (-b.hi, -b.lo) if name.startswith('sub') else (b.lo, b.hi)
        return _SlotBound(_vec_add_outward(a.lo, lo, -math.inf), _vec_add_outward(a.hi, hi, math.inf))
    if name == 'square':
        # The minimum can be in the interior, unlike independent products.
        near = np.maximum(0., np.maximum(a.lo, -a.hi))
        far = a.magnitude
        return _SlotBound(_vec_mul_outward(near, near, -math.inf), _vec_mul_outward(far, far, math.inf))
    # A literal has just one endpoint. Otherwise all four corners matter.
    def endpoints(v):
        return (v.lo,) if v.lo is v.hi else (v.lo, v.hi)

    corners = product(endpoints(a), endpoints(b))
    x, z = next(corners)
    lo, hi = _vec_mul_outward(x, z, -math.inf), _vec_mul_outward(x, z, math.inf)
    for x, z in corners:
        np.minimum(lo, _vec_mul_outward(x, z, -math.inf), out=lo)
        np.maximum(hi, _vec_mul_outward(x, z, math.inf), out=hi)
    return _SlotBound(lo, hi)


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
    # Compact tensors omit trailing slots; the *encoded* range includes zero.
    if count < n//2 and x.lo is not None:
        x = replace(x, lo=min(x.lo, 0.), hi=max(x.hi, 0.))
    if values is not None:
        if x.lo == x.hi:
            c = (round(Fraction(x.lo)*Fraction(scale)),) + (0,)*(n-1)
        elif n <= 64:
            c = _small_coeffs(values.tolist(), scale, n)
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


def _closed_rescale_pair(rs1, types, context, profile, raw_sources=None, raw_store=None, refs=None):
    """Only the internal quotient of a closed, unit-lifted CT product may drift."""
    if raw_sources is None and raw_store is None:
        return False
    mid = rs1.result
    uses = list(mid.uses)
    if len(uses) != 1:
        return False
    rs2 = uses[0].owner
    if rs2.name != 'fhe.rescale_next' or rs2.operands[0] != mid:
        return False
    lift = rs1.operands[0]
    level = types[lift]['level']
    basis = context.basis_at_level
    # rs2 is ahead of the walk; read its actual type, not a predicted port.
    if not (level >= 2 and types[mid]['level'] == level-1 and _type(rs2.result.type, context)['level'] == level-2
            and basis[level][:-1] == basis[level-1] and basis[level-1][:-1] == basis[level-2]):
        return False

    def defined_by(v, *names):
        return isinstance(v, ir.OpResult) and v.owner.operation.name in names

    def closed(v, ncomp, *names):
        return (defined_by(v, *names) and types[v]['kind'] == 'fhe.ct'
                and types[v]['ncomp'] == ncomp and len(list(v.uses)) == 1)

    if not closed(lift, 2, 'fhe.mul_plain'):
        return False
    rel, unit = lift.owner.operands
    if not closed(rel, 2, 'fhe.relin') or not defined_by(unit, 'fhe.encode'):
        return False
    prod = rel.owner.operands[0]
    if not closed(prod, 3, 'fhe.square', 'fhe.mul'):
        return False
    for inp in prod.owner.operands:
        t = types[inp]
        if not (t['kind'] == 'fhe.ct' and t['ncomp'] == 2 and t['ctx'] == types[lift]['ctx']
                and t['keyset'] == types[lift]['keyset']):
            return False
        _steady(t, profile)
    raw = unit.owner.operands[0]
    slots = context.N//2
    if not defined_by(raw, 'fhe.const_raw') or types[raw]['count'] != slots:
        return False
    return _literal_bytes(raw.owner, slots, raw_sources, read_store(raw_store), refs) == struct.pack('<d', 1.) * slots


def _begin_gate(module, context):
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


def _hard_gate_python(module, context, profile, custom_calls, allow_research, recipes, bootstrap_profile, raw_sources,
                      raw_store=None):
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
    units = {} if raw_store is not None else None
    for op in ops[:-1]:
        require((op.name in _PRIMITIVES or op.name == 'func.call') and not op.regions,
                f'Gate 1A: unsupported operation {op.name}')
        ins = [types[v] for v in op.operands]
        outs = [_type(v.type, context) for v in op.results]
        types.update(zip(op.results, outs, strict=True))
        if op.name == 'fhe.encode':
            feasible(math.log2(outs[0]['scale']) >= profile.b_min, 'encode scale below b_min')
        elif op.name == 'fhe.rescale_next':
            try:
                _steady(outs[0], profile)
            except PlanningUnsat:
                # The second quotient cannot match: it consumes rs1, not a lift.
                if not _closed_rescale_pair(op, types, context, profile, raw_sources, raw_store, units):
                    raise
        elif op.name == 'fhe.reinterpret_scale':
            require(ins[0]['scale'] < outs[0]['scale'] and _close(ins[0]['scale'], outs[0]['scale'], profile.rel_tol),
                    'reinterpret_scale must raise the smaller scale within rel_tol')
        elif op.name in ('fhe.relin', 'fhe.rotate', 'fhe.conjugate'):
            require(context.ordered_P, 'key switching requires a nonempty auxiliary basis P')
        elif op.name in ('fhe.custom_call', 'func.call'):
            calls[op] = _check_call(op, outs, context, profile, custom_calls, allow_research, declarations)
    require(all(types[v]['kind'] in ('fhe.ct', 'fhe.pt') for v in returns), 'Stage 1 must return CKKS values')
    return args, ops[:-1], returns, types, calls, resolve_recipe_anchors(module, recipes, custom_calls, bootstrap_profile)


def _hard_gate(module, context, profile, custom_calls, allow_research, recipes, bootstrap_profile=None,
               raw_sources=None, *, raw_store=None, validate_only=False):
    from . import _cpp_stage1 as cpp
    _begin_gate(module, context)
    raw_store = read_store(raw_store)
    args = module, context, profile, custom_calls, allow_research, recipes, bootstrap_profile, raw_sources, raw_store

    def native():
        block = cpp.analyze(*args, hard=True)
        if block is None or validate_only:
            return block
        # Keep the low-level graph API used by the isolated C2S witness checker.
        # Only ordinary single-function graphs can take the native hard-only path.
        inputs = tuple(block.arguments)
        *ops, ret = (v.operation for v in block.operations)
        types, cache = {}, {}
        for v in (*inputs, *(op.result for op in ops)):
            ty = v.type
            if ty not in cache:
                cache[ty] = _type(ty, context)
            types[v] = cache[ty]
        return inputs, tuple(ops), tuple(ret.operands), types, {}, ()

    return cpp.dispatch(cpp.backend(), native, lambda: _hard_gate_python(*args),
                        lambda a, b: validate_only or a == b, 'Gate 1A')


def _literal_bytes(op, count, raw_sources, raw_store, refs=None):
    # A supplied source table also defines visibility (notably for v2 replay).
    # No file name in it is ever opened by the verifier.
    digest = unpack(op.attributes['sha256'])
    raw_id = unpack(op.attributes['raw_id'])
    source = None if raw_sources is None else raw_sources.get(raw_id)
    if type(source) is bytes:
        require(len(source) == 8*count and sha256(source).hexdigest() == digest, 'constant content mismatch')
        return source
    if raw_store is not None and file_witness(raw_sources, raw_id, digest, 8*count, refs):
        return read_literal(raw_store, digest, 8*count)
    return None


def _literal_values(data):
    values = np.frombuffer(data, dtype='<f8')
    # Both reductions propagate NaN. Checking both extrema also catches
    # either infinity without allocating a separate per-slot boolean array.
    lo, hi = float(values.min()), float(values.max())
    require(math.isfinite(lo) and math.isfinite(hi), 'nonfinite inline raw value')
    return values, Bound(lo, hi, 0.)


def _first_unbounded(value, env):
    """Earliest definition in the nonfinite cone, independent of operand order."""
    first = value
    work, seen = [value], set()
    while work:
        v = work.pop()
        if v in seen:
            continue
        seen.add(v)
        if isinstance(v, ir.BlockArgument):
            if isinstance(first, ir.OpResult) or v.arg_number < first.arg_number:
                first = v
            continue
        op = v.owner.operation
        # An unbounded operand always precedes its user, so the earliest
        # visited value necessarily has no unbounded operands of its own.
        work.extend(x for x in op.operands if not math.isfinite(env[x].magnitude))
        if isinstance(first, ir.OpResult):
            other = first.owner.operation
            if op.is_before_in_block(other) or (op == other and v.result_number < first.result_number):
                first = v
    return first


def _bootstrap_domain_error(op, env, calls):
    # _hard_gate_python records calls in body order, including non-bootstrap calls.
    index = [o for o, call in calls.items() if isinstance(call, BootstrapSite)].index(op)
    value = op.operands[0]
    b = env[value]

    def number(x):
        return format(0. if x == 0. else x, '.17g')

    message = f'UNSAT: bootstrap input outside reference domain at site {index}, input {value.get_name()}: '
    limit = f'. Required max_abs <= {number(calls[op].profile.max_abs_input)} (max_abs_input). '
    if math.isfinite(b.magnitude):
        if b.lo is not None:
            message += f'interval=[{number(b.lo)}, {number(b.hi)}], '
        return (message + f'max_abs={number(b.magnitude)}' + limit +
                'A conservative upper bound above the limit does not prove an actual input is out of domain.')
    root = _first_unbounded(value, env)
    message += 'max_abs=unknown/unbounded' + limit + f'First loss of a finite bound at {root.get_name()}'
    if isinstance(root, ir.BlockArgument):
        return message + ' (block argument): input bound undeclared or unbounded.'
    source = root.owner.operation
    message += f' ({source.name}): '
    if source.name == 'fhe.const_raw':
        return message + 'no inline data (path=, external or missing source).'
    if source in calls and calls[source].contract.numerical_transfer is None:
        return message + 'custom call lacks a certified numerical transfer.'
    return message + 'floating-point overflow during interval propagation.'


def _walk(args, ops, returns, types, calls, anchors, context, profile, input_bounds, raw_sources, warn, changed,
          raw_store=None, range_refinements=()):
    env = _bounds_for_args(args, context, profile, input_bounds)
    literals, pending = {}, {}
    files = {} if raw_store is not None else None
    slots = context.N//2
    # Missing entries use their scalar Bound, broadcast only when mixed with
    # a nonuniform edge. Never retain slot vectors in Analysis.bounds.
    slot_env = None
    remaining = Counter(returns)
    for op in ops:
        remaining.update(op.operands)

    def consume(vs):
        for v in vs:
            remaining[v] -= 1
            if not remaining[v]:
                literals.pop(v, None)
                if slot_env is not None:
                    slot_env.pop(v, None)

    def broadcast(v):
        b = env[v]
        return _SlotBound(None if b.lo is None else np.broadcast_to(b.lo, slots), np.broadcast_to(b.hi, slots))

    def arithmetic(name, vs, y, doublings=None):
        if slot_env is None:
            return y, None
        a, b = slot_env.get(vs[0]), slot_env.get(vs[-1])
        if doublings is not None:
            if a is None or not math.isfinite(env[vs[0]].magnitude):
                return y, None
        elif (a is None and b is None) or any(not math.isfinite(env[v].magnitude) for v in vs):
            return y, None
        # Do not let nextafter turn an overflowing intermediate back into
        # a finite endpoint. Subnormal rounding, on the other hand, is valid.
        try:
            with np.errstate(over='raise', invalid='raise', under='ignore'):
                if doublings is not None:
                    sb = a.map(lambda z: np.ldexp(z, doublings))
                else:
                    sb = _slot_binary(name, a or broadcast(vs[0]), b or broadcast(vs[-1]))
            if np.all(np.isfinite(sb.hi)) and (sb.lo is None or np.all(np.isfinite(sb.lo))):
                return sb.tighten(y), sb
        except FloatingPointError:
            pass
        # A lost interval must not discard a deterministic wrap witness.
        return replace(_UNBOUNDED, coeffs=y.coeffs), None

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
    if range_refinements:
        order, groups = ranges.register(range_refinements, types, exits)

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
            data = _literal_bytes(op, t['count'], raw_sources, raw_store, files)
            if data is None:
                env[out] = _UNBOUNDED
            else:
                values, env[out] = _literal_values(data)
                if remaining[out]:
                    literals[out] = values
                del values, data
            continue
        x = env[vs[0]]
        src = types[vs[0]]
        # Unary identity/permutation transfers inherit an already intersected
        # scalar bound; only arithmetic can produce a tighter slot envelope.
        sb = None if slot_env is None else slot_env.get(vs[0])
        if name == 'encode':
            values = literals.get(vs[0])
            y = _encode(x, values, src['count'], t['scale'], context, profile)
            if values is not None and (src['count'] < slots or x.lo != x.hi):
                if slot_env is None:
                    slot_env = {}
                if src['count'] < slots:
                    values = np.pad(values, (0, slots-src['count']))
                sb = _SlotBound(values, values)
            del values
        elif name in ('add', 'add_plain', 'sub', 'sub_plain'):
            sub = name.startswith('sub')
            # Distinct Python wrappers may refer to the same native value.
            if sub and vs[0] == vs[1]:
                y, sb = Bound(0., 0., 0., (0,)*context.N), None
            else:
                y, sb = arithmetic(name, vs, _add(x, env[vs[1]], sub))
        elif name in ('mul', 'mul_plain', 'square'):
            rhs = vs[0] if name == 'square' else vs[1]
            y = _mul(x, env[rhs], square=name == 'square')
            y = _scale_error(y, Fraction(src['scale'])*Fraction(types[rhs]['scale'])/Fraction(t['scale']))
            y, sb = arithmetic(name, vs, y)
        elif name == 'neg':
            y = Bound(None if x.lo is None else -x.hi, x.hi if x.lo is None else -x.lo, x.error,
                      None if x.coeffs is None else tuple(-c for c in x.coeffs))
            if sb is not None and sb.lo is not None:
                sb = _SlotBound(-sb.hi, -sb.lo)
        elif name == 'reinterpret_scale':
            y = _scale_error(x, Fraction(src['scale'])/Fraction(t['scale']))
        elif name == 'mod_drop':
            y = x
        elif name in ('rotate', 'conjugate', 'relin'):
            if sb is not None and name == 'rotate':
                step = unpack(op.attributes['step']) % slots
                sb = sb.map(lambda z: np.roll(z, -step))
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
            if not x.magnitude <= calls[op].profile.max_abs_input:
                raise PlanningUnsat(_bootstrap_domain_error(op, env, calls))
            # Project only the ideal domain, never the uncertified HE error.
            site = calls[op]
            if site.plan and site.plan.contract.real_projection and x.lo is None:
                y = Bound(-x.magnitude, x.magnitude, math.inf)
                if sb is not None:
                    sb = _SlotBound(-sb.hi, sb.hi)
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
                    y, sb = arithmetic(name, vs, _mul(x, Bound(m, m, 0.)), transfer.doublings)
                    if sb is not None and remaining[result]:
                        slot_env[result] = sb
                    site_proven = capacity(result, y) and site_proven
                    if y.error > profile.E_max:
                        note(result, 'custom call output error budget cannot be proven')
                        site_proven = False
                    env[result] = y
                capture(result)
            if calls[op].route == 'B':
                pending[out] = site_proven
                note(out, 'custom call awaits Stage 2 numerical provider approval', awaiting_approval=True)
            consume(vs)
            continue
        else:
            raise Stage1Error(f'unsupported Gate 1A transfer for {op.name}')
        if out in exits:
            r = exits[out]
            if r is None:
                y, sb = ranges.tighten(groups[out], order, y, sb, env)
            else:
                capacity(out, y)
                require(out in captured, 'nonlinear anchor must start before its exit')
                y = _recipe_exit(y, captured.pop(out), r.fn, r.approx_error)
                sb = None  # The polynomial's slots no longer describe the reference function.
        capacity(out, y)
        if sb is not None and remaining[out]:
            slot_env[out] = sb
        consume(vs)
        env[out] = y
        capture(out)
    require(not captured, 'dangling nonlinear anchor')
    for v in returns:
        if env[v].error > profile.E_max:
            note(v, 'output error budget cannot be proven')
    consume(returns)
    if unknown is not None and warn:
        warnings.warn('Unknown: ' + unknown, NumericWarning, stacklevel=3)
    return Analysis('Verified' if unknown is None else 'Unknown', unknown, env, pending,
                    'Unknown' if failed_proof else 'Verified')


def verify_fhe_crypto_contract(module, context, profile=Profile(), *, input_bounds=None,
                               custom_calls=DEFAULT_CUSTOM_CALLS, allow_research=False,
                               recipes=DEFAULT_RECIPES, raw_sources=None, warn=True, bootstrap_profile=None,
                               keyswitches=None, raw_store=None, range_refinements=None) -> Analysis:
    """Reject structural errors and deterministic wrap; warn once on a failed proof.

    raw_store is a ContentStore or sealed PackWriter. Resolve by SSA digest,
    never by path. With raw_sources, only listed IDs are visible and inline
    bytes take precedence. Without a store only immutable bytes are visible.
    RangeRefinement candidates use SSA values from this planned module.
    Ineligible cones or incomplete partitions leave ordinary bounds intact.
    """
    from . import _cpp_stage1 as cpp
    hints = ranges.checked(range_refinements)
    raw_store = read_store(raw_store)
    args = module, context, profile, custom_calls, allow_research, recipes, bootstrap_profile, raw_sources, raw_store

    def oracle():
        graph = _hard_gate_python(*args)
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
                     raw_sources, False, changed, raw_store, hints)

    def native():
        nonlocal hints
        result = cpp.analyze(*args, input_bounds=input_bounds, keyswitches=keyswitches, range_refinements=hints)
        if result is None and hints:
            # Some legacy graphs require the oracle for the entire phase.
            # Never grant an oracle-only refinement on a native request.
            hints = ()
            warnings.warn('Native Gate 1A unavailable for this graph. Checking ordinary bounds in Python '
                          'without range refinements', RuntimeWarning, stacklevel=3)
        return result

    with module.context, ir.Location.unknown():
        _begin_gate(module, context)
        result = cpp.dispatch(cpp.backend(), native, oracle, cpp.same_analysis, 'Gate 1A')
        if warn and result.diagnostic is not None:
            warnings.warn('Unknown: ' + result.diagnostic, NumericWarning, stacklevel=2)
        return result
