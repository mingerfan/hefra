"""Hardware-independent CKKS planning, verification and disk handoff.

Pass boundaries use identity-based SSA edges. The kernel interpreter is not
used to infer types; Gate 1A replays them and Gate 1B checks the disk graph.
"""
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from functools import cached_property
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import math
import os
import re
import shutil
import stat
import struct
import tempfile
import warnings

from ..cache import ContentStore, StatIndex, canonical_json, stage1_key, stage1_root_digest
from .custom_call import CustomContract, DEFAULT_CUSTOM_CALLS, RnsTemplate, logical_data, logical_id
from .ir import (Builder, FheCT, FhePT, Op, Program, RnsCT, RnsEVK, RnsPoly, RnsPT, Tensor,
                 parse_mlir, print_mlir)
from .nonlinear import DEFAULT_RECIPES


class Stage1Error(ValueError):
    pass


class NumericWarning(UserWarning):
    pass


def require(condition, message):
    if not condition:
        raise Stage1Error(message)


def positive(x):
    require(type(x) in (float, int), 'scale must be a positive finite binary64')
    try:
        x = float(x)
    except OverflowError:
        raise Stage1Error('scale must be a positive finite binary64') from None
    require(x > 0. and math.isfinite(x), 'scale must be a positive finite binary64')
    return x


def scale_bits(x):
    return struct.pack('>d', positive(x)).hex()


def scale_from_bits(bits):
    require(type(bits) is str and re.fullmatch('[0-9a-f]{16}', bits), 'invalid scale_bits')
    return positive(struct.unpack('>d', bytes.fromhex(bits))[0])


def rn64_div_ints(n, d):
    # Python int true division rounds the exact quotient, rather than the operands.
    try:
        return n / d
    except OverflowError:
        raise Stage1Error('unrepresentable logical divisor') from None


def _is_prime(n):
    d = (n - 1) & (1 - n)
    odd = (n - 1) // d
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, odd, n)
        if x != 1 and x != n - 1:
            for _ in range(d.bit_length() - 2):
                x = x * x % n
                if x == n - 1:
                    break
            else:
                return False
    return True


_SECURITY_BITS = {1024: 27, 2048: 54, 4096: 109, 8192: 218, 16384: 438, 32768: 881, 65536: 1770}
_ENCODER = 'canonical-embedding/compact-le/binary64/nearest-even/RN64-v1'


@dataclass(frozen=True)
class CryptoContext:
    N: int
    working_prime_universe: tuple[int, ...]
    ordered_P: tuple[int, ...]
    basis_at_level: tuple[tuple[int, ...], ...]
    digit_partition: tuple[tuple[int, ...], ...]
    catalog: str = 'single'
    security_profile: str = '128-bit-ternary'
    default_input_bound: float = 1.

    def __post_init__(self):
        require(type(self.N) is int and self.N >= 2 and self.N & (self.N - 1) == 0, 'N must be a power of two')
        for name in ('working_prime_universe', 'ordered_P'):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for name in ('basis_at_level', 'digit_partition'):
            object.__setattr__(self, name, tuple(map(tuple, getattr(self, name))))
        require(self.catalog in ('single', 'dual', 'rational'), 'unknown logical catalog')
        require(self.security_profile in ('128-bit-ternary', 'test-only-ternary'), 'unknown security profile')
        require(_nonnegative(self.default_input_bound), 'invalid default input bound')
        universe, extended = self.working_prime_universe, self.working_prime_universe + self.ordered_P
        limit = 1 << (32 if self.catalog == 'dual' else 60)
        require(all(type(m) is int and 2 < m < limit and m % (2*self.N) == 1 and _is_prime(m) for m in extended)
                and len(set(extended)) == len(extended), 'expected distinct catalog primes congruent to 1 modulo 2N')
        levels = self.basis_at_level
        require(levels and 1 <= len(levels[0]) <= 3 and len(set(levels)) == len(levels)
                and all(b and b == tuple(m for m in universe if m in b) for b in levels)
                and set().union(*levels) == set(universe), 'invalid ordered basis_at_level')
        if self.catalog == 'dual':
            require(2 <= len(levels[0]) <= 3, 'dual-prime catalog needs 2–3 bottom primes')
        for dst, src in zip(levels, levels[1:]):
            if self.catalog != 'rational':
                removed = 2 if self.catalog == 'dual' else 1
                require(src[:-removed] == dst, 'catalog requires an ordered single/dual prime tail drop')
            else:
                require(set(src) - set(dst), 'rescale transition requires a dropped prime')
        flat = tuple(m for group in self.digit_partition for m in group)
        require(all(self.digit_partition) and len(set(flat)) == len(flat) and set(flat) == set(universe),
                'digit_partition must partition the working universe')

    def security_check(self):
        if self.security_profile != 'test-only-ternary':
            budget = _SECURITY_BITS.get(self.N)
            require(budget is not None and math.prod(self.working_prime_universe + self.ordered_P) <= 1 << budget,
                    '128-bit security: union of working modulus and P exceeds the audited budget')

    def active_digits(self, basis):
        return {j: active for j, digit in enumerate(self.digit_partition)
                if (active := tuple(m for m in digit if m in basis))}

    def divisor(self, level):
        require(type(level) is int and 0 < level < len(self.basis_at_level), 'UNSAT: rescale requires level > 0')
        src, dst = map(set, (self.basis_at_level[level], self.basis_at_level[level-1]))
        return positive(rn64_div_ints(math.prod(src - dst), math.prod(dst - src)))

    def ladder(self, bottom):
        ladder = [positive(bottom)]
        for level in range(1, len(self.basis_at_level)):
            ladder.append(positive(math.sqrt(positive(self.divisor(level) * ladder[-1]))))
        return tuple(ladder)

    def to_dict(self):
        return {k: v for k, v in asdict(self).items() if k != 'N'} | {
            'scheme': 'CKKS', 'ring': {'N': self.N, 'polynomial': 'X^N+1'},
            'ntt_convention': 'least-quadratic-nonresidue/negacyclic/bit-reversed',
            'arith_convention': 'canonical', 'slot_map': 'pow5', 'rotation_order': 'switch-first',
            'encoder_convention': _ENCODER, 'ks_gadget': 'hybrid-crt-idempotent',
        }

    @classmethod
    def from_dict(cls, d):
        keys = ('working_prime_universe', 'ordered_P', 'basis_at_level', 'digit_partition',
                'catalog', 'security_profile', 'default_input_bound')
        ctx = cls(d['ring']['N'], **{k: d[k] for k in keys})
        require(canonical_json(d) == canonical_json(ctx.to_dict()), 'invalid crypto context conventions')
        return ctx

    @cached_property
    def context_id(self):
        return sha256(canonical_json(self.to_dict())).hexdigest()


@dataclass(frozen=True)
class Profile:
    bottom_scale: float = float(2**40)
    rel_tol: float = 8 * 2**-52
    b_min: float = 25.
    drift_band: float = 2.
    E_init: float = 1e-8
    E_enc_allow: float = 1e-9
    E_ks: float = 1e-8
    E_rescale: float = 1e-8
    E_max: float = .25

    def __post_init__(self):
        positive(self.bottom_scale)
        require(_nonnegative(self.rel_tol) and self.rel_tol < 1, 'rel_tol must be in [0,1)')
        require(all(_nonnegative(getattr(self, f)) for f in
                    ('b_min', 'drift_band', 'E_init', 'E_enc_allow', 'E_ks', 'E_rescale', 'E_max')),
                'invalid numeric profile')

    def manifest(self):
        d = asdict(self)
        d['bottom_scale_bits'] = scale_bits(d.pop('bottom_scale'))
        return d

    @classmethod
    def from_manifest(cls, d):
        d = dict(d)
        require(set(d) == set(cls().manifest()), 'invalid numeric profile schema')
        d['bottom_scale'] = scale_from_bits(d.pop('bottom_scale_bits'))
        return cls(**d)


def _nonnegative(x):
    return type(x) in (int, float) and 0 <= x <= float.fromhex('0x1.fffffffffffffp+1023')


_RAW_BYTES = {'f16': 2, 'f32': 4, 'f64': 8, 'complex<f64>': 16}
_SHA = re.compile('[0-9a-f]{64}\\Z')


def _is_sha(s):
    return type(s) is str and _SHA.fullmatch(s) is not None


def _fields(d, required=(), optional=()):
    return type(d) is dict and set(required) <= d.keys() <= set(required) | set(optional)


def _integer(value, low, high):
    return type(value) is int and low <= value < high


def _real_sequence(xs, n=None):
    return type(xs) in (tuple, list) and (n is None or len(xs) == n) and all(
        type(x) in (int, float) and -float.fromhex('0x1.fffffffffffffp+1023') <= x <= float.fromhex('0x1.fffffffffffffp+1023') for x in xs)


def _raw_size(t, ctx):
    require(type(t) is Tensor and t.dtype in _RAW_BYTES and type(t.shape) is tuple and len(t.shape) == 1
            and _integer(t.shape[0], 1, ctx.N//2 + 1), 'expected a compact slot tensor fitting N/2')
    return math.prod(t.shape) * _RAW_BYTES[t.dtype]


def _ssa(program):
    require(isinstance(program, Program) and logical_id(program.name) and program.returns, 'invalid function')
    values, ids = set(), set()

    def define(v):
        require(type(v.id) is int and v.id >= 0 and v.id not in ids, 'duplicate or invalid SSA definition')
        values.add(v)
        ids.add(v.id)
    for v in program.args:
        define(v)
    for op in program.ops:
        require(all(v in values for v in op.operands) and type(op.attrs) is dict, f'{op.name}: non-isolated SSA use')
        for v in op.results:
            define(v)
    require(all(v in values for v in program.returns), 'invalid SSA return')


@dataclass(frozen=True)
class Anchor:
    inp: object
    out: object
    recipe: object


@dataclass(frozen=True)
class BootstrapSite:
    inp: object
    out: object
    target_level: int


@dataclass(frozen=True)
class Expanded:
    program: Program
    anchors: tuple[Anchor, ...]
    boot_sites: tuple[BootstrapSite, ...] = ()


_BASIC = {'add': 2, 'sub': 2, 'neg': 1, 'mul': 2, 'square': 1, 'mul_plain': 2,
          'add_plain': 2, 'sub_plain': 2, 'rotate': 1, 'conjugate': 1, 'relin': 1,
          'rescale_next': 1, 'mod_drop': 1, 'encode': 1, 'const_raw': 0}


def fhe_expand_and_inline(program, context, *, recipes=DEFAULT_RECIPES, custom_calls=DEFAULT_CUSTOM_CALLS,
                          bootstrap_profile=None):
    """Pass 1.1: only isolated declarative recipe/region graphs are inlined."""
    b = Builder(program.name, [v.type for v in program.args])
    anchors, literals, boot_sites = [], {}, []

    def ct(op, *xs):
        t = xs[0].type
        require(type(t) is FheCT, f'{op} requires a ciphertext')
        return b.emit('fhe.' + op, xs, (FheCT(t.ctx, t.keyset, ncomp=3 if op in ('mul', 'square') else 2),))[0]

    def add_plain(x, c, op='add_plain'):
        if c not in literals:
            # Repeated real scalar slots encode a constant polynomial.
            s = struct.pack('<d', c) * (context.N // 2)
            literals[c] = b.emit('fhe.const_raw', types=(Tensor((context.N // 2,)),),
                                 attrs={'raw_id': f'coeff_{len(literals)}', 'data': s})[0]
        pt = b.emit('fhe.encode', (literals[c],), (FhePT(x.type.ctx),))[0]
        return ct(op, x, pt)

    def poly(x, coefficients, basis):
        # Memoized balanced power tree. For Chebyshev use the exact doubling
        # identities, preserving square nodes for signed interval analysis.
        memo = {1: x}

        def power(k):
            if k not in memo:
                m, odd = divmod(k, 2)
                if basis == 'monomial':
                    v = ct('mul', power(m), power(m+1)) if odd else ct('square', power(m))
                elif odd:
                    v = ct('mul', power(m), power(m+1))
                    v = ct('sub', ct('add', v, v), x)
                else:
                    v = ct('square', power(m))
                    v = add_plain(ct('add', v, v), -1.)
                memo[k] = v
            return memo[k]

        terms = []
        for k, c in enumerate(coefficients[1:], 1):
            if c:
                term = power(k)
                terms.append(term if c == 1 else ct('neg', term) if c == -1 else add_plain(term, c, 'mul_plain'))
        if not terms:
            terms.append(ct('sub', x, x))
        while len(terms) > 1:
            terms = [ct('add', terms[i], terms[i+1]) if i+1 < len(terms) else terms[i]
                     for i in range(0, len(terms), 2)]
        return add_plain(terms[0], coefficients[0]) if coefficients[0] else terms[0]

    def inline(p, args, *, in_region=False, stack=()):
        _ssa(p)
        require(id(p) not in stack and len(stack) < 128, 'recursive or excessively nested fhe.region')
        env = dict(zip(p.args, args, strict=True))
        for v in p.args:
            _fhe_type(v.type, context, frozen=False)
        for op in p.ops:
            for v in op.results:
                if v.type is not None:
                    _fhe_type(v.type, context, frozen=False)
            xs, name, a = tuple(env[x] for x in op.operands), op.name.removeprefix('fhe.'), op.attrs
            require(op.name.startswith('fhe.'), f'illegal Stage 1 source op {op.name}')
            if name == 'region':
                require(_fields(a, ('body', 'contract')) and type(a['body']) is Program
                        and _fields(a['contract'], ('depth_cost', 'scale_mode'))
                        and _integer(a['contract']['depth_cost'], 0, 1 << 31)
                        and a['contract']['scale_mode'] == 'preserve'
                        and tuple(v.type for v in a['body'].args) == tuple(v.type for v in xs),
                        'invalid isolated fhe.region contract or ports')
                ys = inline(a['body'], xs, in_region=True, stack=(*stack, id(p)))
            elif name == 'bootstrap':
                require(bootstrap_profile is not None, 'unverified fhe.bootstrap')
                require(_fields(a, ('target_level',)) and len(xs) == len(op.results) == 1 and
                        type(xs[0].type) is FheCT, 'invalid fhe.bootstrap')
                recipe = _bootstrap_recipe(context, bootstrap_profile, xs[0].type, a['target_level'])
                local = {recipe.args[0]: xs[0]}
                for node in recipe.ops:
                    out, = node.results
                    local[out], = b.emit(node.name, (local[v] for v in node.operands), (out.type,), node.attrs)
                ys = (local[recipe.returns[0]],)
                boot_sites.append(BootstrapSite(xs[0], ys[0], a['target_level']))
            elif name == 'nonlinear':
                require(len(xs) == len(op.results) == 1 and type(xs[0].type) is FheCT
                        and _fields(a, ('fn', 'profile'), ('params', 'domain'))
                        and ('domain' not in a or _real_sequence(a['domain'], 2)), 'invalid fhe.nonlinear')
                r = recipes.resolve(a['fn'], a['profile'], a.get('params'), a.get('domain'))
                local = [xs[0]]
                for step in r.steps:
                    ins = tuple(local[i] for i in step.inputs)
                    local.append(poly(ins[0], step.data[1], step.data[0]) if step.op == 'poly_eval' else ct(step.op, *ins))
                # Give each exit its own SSA edge (even identity recipes).
                out = add_plain(local[-1], 0.)
                anchors.append(Anchor(xs[0], out, r))
                ys = (out,)
            elif name == 'poly_eval':
                require(len(xs) == len(op.results) == 1 and type(xs[0].type) is FheCT
                        and _fields(a, ('basis', 'coeffs'), ('domain',)) and a['basis'] in ('monomial', 'chebyshev')
                        and _real_sequence(a['coeffs']) and a['coeffs']
                        and ('domain' not in a or (_real_sequence(a['domain'], 2) and a['domain'][0] <= a['domain'][1])),
                        'invalid fhe.poly_eval')
                ys = (poly(xs[0], a['coeffs'], a['basis']),)
            elif name == 'custom_call':
                require(not in_region and _fields(a, ('callee',), ('params',)) and type(a.get('params', {})) is dict
                        and logical_data(a.get('params', {})), 'invalid or non-pure fhe.custom_call')
                call = custom_calls.resolve(a['callee'])
                require(len(xs) == len(call.contract.inputs) and len(op.results) == len(call.contract.outputs), 'custom call signature mismatch')
                ys = b.emit(op.name, xs, [v.type for v in op.results], a)
            else:
                require(name in _BASIC, f'unverified or unsupported Stage 1 source op {op.name}')
                require(len(xs) == _BASIC[name] and len(op.results) == 1, f'{op.name}: wrong arity')
                expected = {'rotate': ('step',), 'mod_drop': ('target_level',), 'const_raw': ('raw_id',)}.get(name, ())
                optional = {'const_raw': ('path', 'data', 'sha256'), 'encode': ('level', 'scale')}.get(name, ())
                require(_fields(a, expected, optional), f'{op.name}: invalid attributes')
                if name == 'const_raw':
                    require(not (in_region and 'path' in a) and logical_data(a['raw_id'])
                            and type(a['raw_id']) is str and (('path' in a) != ('data' in a))
                            and ('path' not in a or type(a['path']) is str) and ('data' not in a or type(a['data']) is bytes)
                            and ('sha256' not in a or _is_sha(a['sha256'])), 'invalid raw constant source')
                    size = _raw_size(op.results[0].type, context)
                    require('data' not in a or len(a['data']) == size, 'raw constant byte length mismatch')
                ys = b.emit(op.name, xs, [v.type for v in op.results], a)
            require(len(ys) == len(op.results), f'{op.name}: result count mismatch')
            env.update(zip(op.results, ys, strict=True))
        return tuple(env[x] for x in p.returns)

    return Expanded(b.finish(inline(program, b.args)), tuple(anchors), tuple(boot_sites))


def _bootstrap_recipe(context, profile, input_type, target):
    from ..boot.bootstrap import build_program
    require(context.security_profile == 'test-only-ternary' and context.catalog == 'single',
            'bootstrap profile is test-only, single-prime CKKS')
    require(type(target) is int, 'bootstrap requires integer target_level')
    try:
        return build_program(context.N, context.basis_at_level, profile, keyset=input_type.keyset,
                             target_level=target)
    except ValueError as exc:
        raise Stage1Error(str(exc)) from exc


@dataclass(frozen=True)
class Planned:
    program: Program
    anchors: tuple[Anchor, ...]
    reinterpret_ops: frozenset[int]
    boot_sites: tuple[BootstrapSite, ...] = ()


def _fhe_type(t, context, *, frozen=True):
    if type(t) is Tensor:
        _raw_size(t, context)
        return t
    require(type(t) in (FheCT, FhePT) and t.ctx == 'ctx0', 'invalid CKKS type or ctx symbol')
    if type(t) is FheCT:
        require(logical_data(t.keyset) and type(t.keyset) is str and type(t.ncomp) is int and t.ncomp in (2, 3),
                'invalid ciphertext keyset/component count')
    if frozen or t.level is not None:
        require(_integer(t.level, 0, len(context.basis_at_level)), 'invalid FHE level')
    if frozen or t.scale is not None:
        positive(t.scale)
    return t


def _basis(ctx, level):
    return ctx.basis_at_level[level]


def _evk_type(t, kind, step, ctx):
    basis = t.basis if isinstance(t, RnsCT) else _basis(ctx, t.level)
    require(ctx.ordered_P, 'key switching requires a nonempty auxiliary basis P')
    g = None if kind == 'relin' else (2*ctx.N-1 if kind == 'conj' else pow(5, step % (ctx.N//2), 2*ctx.N))
    return RnsEVK(t.ctx, t.keyset, kind, g, 's^2' if g is None else 's', 's' if g is None else 'inv_sigma_s',
                  basis + ctx.ordered_P, tuple(ctx.active_digits(basis)))


def _result_types(name, ts, a, ctx, profile, custom_calls):
    """Independent local operation typing, shared by planning and Gate 1A replay."""
    if name == 'encode':
        require(len(ts) == 1 and type(ts[0]) is Tensor and _fields(a, ('level', 'scale')), 'invalid encode')
        require(math.log2(positive(a['scale'])) >= profile.b_min, 'UNSAT: encode scale below b_min')
        return (_fhe_type(FhePT(level=a['level'], scale=a['scale']), ctx),)
    if name == 'custom_call':
        require(_fields(a, ('callee',), ('params',)) and type(a.get('params', {})) is dict
                and logical_data(a.get('params', {})), 'invalid custom call attributes')
        c = custom_calls.resolve(a['callee']).contract
        for e in c.required_evks:
            require(len(ts) == len(c.inputs) and type(ts[e.input_index]) is FheCT, 'invalid custom call EVK input')
            _evk_type(ts[e.input_index], e.kind, e.step, ctx)
        return c.infer(ts, ctx)
    arity = _BASIC.get(name, 1 if name in ('reinterpret_scale', 'mod_raise') else None)
    attrs = {'mod_drop': ('target_level',), 'rotate': ('step',), 'reinterpret_scale': ('target_scale',)}.get(name, ())
    require(arity == len(ts) and bool(ts) and type(ts[0]) is FheCT and _fields(a, attrs), f'invalid fhe.{name}')
    t = ts[0]
    if len(ts) == 2:
        u = ts[1]
        pt = name.endswith('_plain')
        require(type(u) is (FhePT if pt else FheCT) and u.level == t.level and u.ctx == t.ctx
                and (pt or u.keyset == t.keyset), f'fhe.{name}: operand context, keyset, or level mismatch')
        if name in ('add', 'sub', 'add_plain', 'sub_plain'):
            require(scale_bits(t.scale) == scale_bits(u.scale), f'fhe.{name}: scale_bits mismatch')
            if not pt:
                t = replace(t, ncomp=max(t.ncomp, u.ncomp))
        elif name == 'mul':
            require(t.ncomp == u.ncomp == 2, 'mul expects two 2-component ciphertexts')
            t = replace(t, scale=positive(t.scale * u.scale), ncomp=3)
        else:
            t = replace(t, scale=positive(t.scale * u.scale))
    elif name == 'square':
        require(t.ncomp == 2, 'square expects 2 components')
        t = replace(t, ncomp=3, scale=positive(t.scale*t.scale))
    elif name in ('relin', 'rotate', 'conjugate'):
        require(t.ncomp == (3 if name == 'relin' else 2), f'{name}: invalid component count')
        if name == 'rotate':
            require(_integer(a['step'], -(1 << 31), 1 << 31), 'invalid rotate step')
        _evk_type(t, 'rot' if name == 'rotate' else 'conj' if name == 'conjugate' else name, a.get('step'), ctx)
        t = replace(t, ncomp=2)
    elif name == 'rescale_next':
        t = replace(t, scale=positive(t.scale / ctx.divisor(t.level)), level=t.level - 1)
    elif name == 'mod_drop':
        l = a['target_level']
        require(_integer(l, 0, t.level) and set(_basis(ctx, l)) < set(_basis(ctx, t.level)),
                'mod_drop target must be a lower strict subset')
        t = replace(t, level=l)
    elif name == 'mod_raise':
        require(t.level == 0 and t.ncomp == 2 and ctx.catalog == 'single', 'mod_raise needs two B_0 components')
        t = replace(t, level=len(ctx.basis_at_level)-1)
    elif name == 'reinterpret_scale':
        target = positive(a['target_scale'])
        require(target > t.scale and (target - t.scale)/target <= profile.rel_tol,
                'reinterpret_scale must only raise the smaller scale within rel_tol')
        t = replace(t, scale=target)
    return (t,)


def fhe_level_and_scale_plan(expanded, context, profile=Profile(), *, custom_calls=DEFAULT_CUSTOM_CALLS):
    """Pass 1.2: solve encodes per use, and replay binary64 at every edge."""
    p = expanded.program
    _ssa(p)
    ladder = context.ladder(profile.bottom_scale)
    args = []
    for v in p.args:
        t = _fhe_type(v.type, context, frozen=False)
        if type(t) in (FheCT, FhePT):
            l = len(ladder)-1 if t.level is None else t.level
            require(type(t) is FheCT or (t.level is not None and t.scale is not None), 'external PT needs a fixed type')
            t = replace(t, level=l, scale=ladder[l] if t.scale is None else positive(t.scale))
        args.append(t)
    b = Builder(p.name, args)
    env = dict(zip(p.args, b.args, strict=True))
    encodes, raw_hash, pending, origins, views = {}, {}, {}, {}, set()
    explicit_rescale = {op.operands[0] for op in p.ops if op.name == 'fhe.rescale_next'}
    explicit = explicit_rescale | {op.operands[0] for op in p.ops if op.name == 'fhe.relin'}

    def emit(name, xs, a=None):
        a = {} if a is None else a
        ts = _result_types(name, tuple(x.type for x in xs), a, context, profile, custom_calls)
        out = b.emit('fhe.' + name, xs, ts, a)
        if name == 'reinterpret_scale':
            views.add(out[0].id)
        return out

    def one(name, *xs, **a):
        return emit(name, xs, a)[0]

    def encode(raw, l, s):
        # Bytes with different declared interpretations are not interchangeable.
        key = ((raw_hash[raw], raw.type) if raw in raw_hash else raw, l, scale_bits(s))
        if key not in encodes:
            encodes[key] = one('encode', raw, level=l, scale=s)
        return encodes[key]

    def recover(raw_encode, l=None, s=None):
        if raw_encode not in pending:
            pt = env[raw_encode]
            require(type(pt.type) is FhePT and (l is None or l == pt.type.level)
                    and (s is None or scale_bits(s) == scale_bits(pt.type.scale)), 'externally encoded PT conflicts with its consumer')
            return pt
        raw, t = pending[raw_encode]
        if l is None:
            l = t.level
        if s is None:
            s = t.scale
        require(l is not None and s is not None and (t.level is None or l == t.level)
                and (t.scale is None or scale_bits(s) == scale_bits(t.scale)), 'explicit encode conflicts with its consumer')
        return encode(raw, l, s)

    def data_one():
        blob = struct.pack('<d', 1.) * (context.N//2)
        h = sha256(blob).hexdigest()
        existing = next((r for r, rh in raw_hash.items() if h == rh and r.type == Tensor((context.N//2,))), None)
        if existing is not None:
            return existing
        r = b.emit('fhe.const_raw', types=(Tensor((context.N//2,)),),
                   attrs={'raw_id': 'align_one', 'data': blob, 'sha256': h})[0]
        raw_hash[r] = h
        return r

    def dropped(x, l):
        if x.type.level == l:
            return x
        y = one('mod_drop', x, target_level=l)
        origins[y] = origins.get(x, x)
        return y

    def solve(x, T):
        f = context.divisor(x.type.level)
        return positive(positive(f*T)/x.type.scale)

    def mul_step(x, raw, T):
        l = x.type.level
        u = solve(x, T)
        pt = encode(raw, l, u)
        return one('rescale_next', one('mul_plain', x, pt))

    def to_level(x, l):
        while x.type.level > l:
            if set(_basis(context, l)) < set(_basis(context, x.type.level)):
                return dropped(x, l)
            x = mul_step(x, data_one(), ladder[x.type.level-1])
        return x

    def delta(s, t):
        return abs(s-t)/max(s,t)

    def tiny(x, y):
        s, t = x.type.scale, y.type.scale
        require(delta(s, t) <= profile.rel_tol, 'UNSAT: forward-recomputed alignment scale outside rel_tol')
        if s < t:
            x = one('reinterpret_scale', x, target_scale=t)
        elif t < s:
            y = one('reinterpret_scale', y, target_scale=s)
        return x, y

    def repaired(x, y):
        s, t = sorted((x.type.scale, y.type.scale))
        require(s == t or math.nextafter(s, math.inf) == t, 'UNSAT: repaired scales differ by more than one ULP')
        return tiny(x, y)

    def align(x, y):
        lx, ly = x.type.level, y.type.level
        if lx < ly:
            return align(y, x)[::-1]
        if lx > ly:
            if delta(x.type.scale, y.type.scale) <= profile.rel_tol and set(_basis(context, ly)) < set(_basis(context, lx)):
                return tiny(dropped(x, ly), y)
            x = to_level(x, ly + 1)
            return repaired(mul_step(x, data_one(), y.type.scale), y)
        if delta(x.type.scale, y.type.scale) <= profile.rel_tol:
            return tiny(x, y)
        require(lx > 0, 'UNSAT: cannot align different scales at level 0')
        for a, z, swapped in ((x, y, False), (y, x, True)):
            prev = origins.get(a)
            if prev is not None and prev.type.level > lx:
                a = mul_step(to_level(prev, lx + 1), data_one(), z.type.scale)
                out = repaired(a, z)
                return out[::-1] if swapped else out
        return repaired(mul_step(x, data_one(), ladder[lx-1]), mul_step(y, data_one(), ladder[lx-1]))

    for op in p.ops:
        name, a = op.name.removeprefix('fhe.'), op.attrs
        if name == 'const_raw':
            t = op.results[0].type
            _raw_size(t, context)
            h = a.get('sha256') or (sha256(a['data']).hexdigest() if 'data' in a else None)
            require(_is_sha(h), 'raw file must have content identity before planning')
            ys = b.emit(op.name, types=(t,), attrs=dict(a, sha256=h))
            raw_hash[ys[0]] = h
        elif name == 'encode':
            t = _fhe_type(op.results[0].type, context, frozen=False)
            raw = env.get(op.operands[0])
            require(type(t) is FhePT and raw is not None and type(raw.type) is Tensor, 'invalid source encode')
            require(a.get('level', t.level) == t.level and a.get('scale', t.scale) == t.scale, 'encode attributes/type mismatch')
            pending[op.results[0]] = (raw, t)
            continue
        elif name in ('add_plain', 'sub_plain', 'mul_plain'):
            x, pt = op.operands
            x = env.get(x)
            require(x is not None and type(x.type) is FheCT, 'expected ciphertext before plaintext')
            l = x.type.level
            auto = op.results[0] not in explicit and name == 'mul_plain'
            unresolved = pt in pending and pending[pt][1].scale is None
            if auto or (name == 'mul_plain' and unresolved and op.results[0] in explicit_rescale):
                s = solve(x, ladder[l-1])
            else:
                s = x.type.scale if name != 'mul_plain' else None
            ys = emit(name, (x, recover(pt, l, s)))
            if auto:
                ys = (one('rescale_next', ys[0]),)
                require(delta(ys[0].type.scale, ladder[l-1]) <= profile.rel_tol,
                        'UNSAT: forward-recomputed mul_plain output scale outside rel_tol')
        else:
            xs = tuple(env[x] if x in env else recover(x) for x in op.operands)
            if name in ('add', 'sub', 'mul', 'square'):
                require(all(type(x.type) is FheCT for x in xs), 'expected ciphertext arithmetic operands')
            if name in ('add', 'sub'):
                xs = align(*xs)
            if name == 'mul':
                l = min(x.type.level for x in xs)
                xs = tuple(to_level(x, l) for x in xs)
            ys = emit(name, xs, a)
            if name in ('mul', 'square') and op.results[0] not in explicit:
                ys = (one('rescale_next', one('relin', ys[0])),)
            if name == 'mod_drop':
                origins[ys[0]] = origins.get(xs[0], xs[0])
        env.update(zip(op.results, ys, strict=True))
    returns = tuple(env[v] if v in env else recover(v) for v in p.returns)
    return Planned(b.finish(returns), tuple(Anchor(env[a.inp], env[a.out], a.recipe) for a in expanded.anchors),
                   frozenset(views), tuple(replace(s, inp=env[s.inp], out=env[s.out]) for s in expanded.boot_sites))


@dataclass(frozen=True)
class Bound:
    lo: float | None
    hi: float  # magnitude when lo is None
    error: float
    coeffs: tuple[int, ...] | None = None  # exact unwrapped decoded-message coefficients, when known

    @property
    def magnitude(self):
        return self.hi if self.lo is None else max(abs(self.lo), abs(self.hi))


@dataclass(frozen=True)
class Analysis:
    conclusion: str
    diagnostic: str | None
    bounds: dict
    pending: dict
    conditional_conclusion: str


_UNBOUNDED = Bound(None, math.inf, math.inf)


def _bounds_for_args(p, context, profile, input_bounds):
    require(type(input_bounds) is dict and all(type(i) is int and 0 <= i < len(p.args) for i in input_bounds),
            'input bounds must be indexed by argument position')
    bounds, records = {}, []
    for i, v in enumerate(p.args):
        d = input_bounds.get(i, {})
        if type(d) in (tuple, list):
            d = {'real_interval': d}
        elif type(d) in (int, float):
            d = {'max_abs_bound': d}
        require(_fields(d, (), ('real_interval', 'max_abs_bound', 'error'))
                and not ('real_interval' in d and 'max_abs_bound' in d), 'invalid input bounds')
        e = d.get('error', 0. if type(v.type) is Tensor else profile.E_init)
        require(_nonnegative(e), 'invalid input absolute error bound')
        if 'real_interval' in d:
            interval = d['real_interval']
            require(_real_sequence(interval, 2) and interval[0] <= interval[1], 'invalid input real_interval')
            lo, hi = map(float, interval)
            bounds[v] = Bound(lo, hi, float(e))
            d = {'real_interval': [lo, hi], 'error': float(e)}
        else:
            m = d.get('max_abs_bound', context.default_input_bound)
            require(_nonnegative(m), 'invalid input max_abs_bound')
            bounds[v] = Bound(None, float(m), float(e))
            d = {'max_abs_bound': float(m), 'error': float(e)}
        records.append(d)
    return bounds, records


def _round_bound(q, direction=math.inf):
    try:
        f = float(q)
    except OverflowError:
        return math.inf if q >= 0 else -math.inf
    if (direction > 0 and f < q) or (direction < 0 and f > q):
        return math.nextafter(f, direction)
    return f


def _add_bounds(a, b, subtract=False):
    require_signed = a.lo is not None and b.lo is not None
    if not all(map(math.isfinite, (a.magnitude, b.magnitude, a.error, b.error))):
        return _UNBOUNDED
    e = _round_bound(Fraction(a.error) + Fraction(b.error))
    if require_signed:
        lo, hi = Fraction(a.lo), Fraction(a.hi)
        lo += Fraction(-b.hi if subtract else b.lo)
        hi += Fraction(-b.lo if subtract else b.hi)
        return Bound(_round_bound(lo, -math.inf), _round_bound(hi), e)
    return Bound(None, _round_bound(Fraction(a.magnitude) + Fraction(b.magnitude)), e)


def _mul_bounds(a, b, square=False):
    if not all(map(math.isfinite, (a.magnitude, b.magnitude, a.error, b.error))):
        return _UNBOUNDED
    m, n, e, f = map(Fraction, (a.magnitude, b.magnitude, a.error, b.error))
    error = _round_bound(m*f + n*e + e*f)
    if a.lo is not None and b.lo is not None:
        if square:
            lo = 0 if a.lo <= 0 <= a.hi else min(Fraction(a.lo)**2, Fraction(a.hi)**2)
            hi = m*m
        else:
            xs = [Fraction(x)*Fraction(y) for x in (a.lo, a.hi) for y in (b.lo, b.hi)]
            lo, hi = min(xs), max(xs)
        return Bound(_round_bound(lo, -math.inf), _round_bound(hi), error)
    return Bound(None, _round_bound(m*n), error)


def _scale_error(x, ratio, extra=0):
    if not all(map(math.isfinite, (x.error, x.magnitude, extra))):
        return replace(x, error=math.inf)
    return replace(x, error=_round_bound(ratio*Fraction(x.error) + abs(ratio-1)*Fraction(x.magnitude) + Fraction(extra)))


def _steady(t, profile):
    require(abs(math.log2(t.scale) - math.log2(profile.bottom_scale)) <= profile.drift_band,
            f'post-rescale steady scale outside drift band at level {t.level}')


def _verify_bootstrap_sites(planned, context, profile):
    """Match each frozen sub-DAG to the built-in recipe, including literal identity.

    Match SSA edges rather than a textual op list: Pass 1.2 can intern encodes.
    A lift is never a standalone level-reset entitlement.
    """
    require(profile is not None, 'Gate 1A: unverified bootstrap decomposition')
    p = planned.program
    defs = {v: op for op in p.ops for v in op.results}
    lifts = {v for v, op in defs.items() if op.name == 'fhe.mod_raise'}
    uses = {}
    for op in p.ops:
        for v in op.operands:
            uses.setdefault(v, set()).update(op.results)
    for site in planned.boot_sites:
        recipe = _bootstrap_recipe(context, profile, site.inp.type, site.target_level)
        nodes = {op.results[0]: op for op in recipe.ops}
        stack = [(recipe.returns[0], site.out)]
        matched = {recipe.args[0]: site.inp}
        require(site.inp.type == recipe.args[0].type, 'Gate 1A: bootstrap input contract mismatch')
        while stack:
            ref, actual = stack.pop()
            require(ref.type == actual.type, 'Gate 1A: bootstrap type mismatch')
            if ref in matched:
                require(matched[ref] is actual, 'Gate 1A: bootstrap SSA mismatch')
                continue
            expected, op = nodes[ref], defs.get(actual)
            require(op and op.name == expected.name, 'Gate 1A: bootstrap primitive mismatch')
            if op.name == 'fhe.const_raw':
                require(op.attrs.get('sha256') == sha256(expected.attrs['data']).hexdigest(),
                        'Gate 1A: bootstrap constant mismatch')
            else:
                require(op.attrs == expected.attrs, 'Gate 1A: bootstrap attributes mismatch')
            matched[ref] = actual
            stack.extend(zip(expected.operands, op.operands, strict=True))
            if op.name == 'fhe.mod_raise':
                require(actual in lifts, 'Gate 1A: shared or invalid bootstrap lift')
                lifts.remove(actual)
        region = set(matched.values())
        for v in region - {site.inp, site.out}:
            if type(v.type) is FheCT:
                require(v not in p.returns and uses.get(v, set()) <= region,
                        'Gate 1A: escaping bootstrap intermediate')
    require(not lifts, 'Gate 1A: unverified standalone mod_raise')


def verify_fhe_crypto_contract(planned, context, profile=Profile(), *, input_bounds=None,
                               custom_calls=DEFAULT_CUSTOM_CALLS, allow_research=False, warn=True,
                               bootstrap_profile=None):
    """Gate 1A. Hard replay first; a single analytical walk follows."""
    p = planned.program
    _ssa(p)
    context.security_check()
    if planned.boot_sites or any(op.name == 'fhe.mod_raise' for op in p.ops):
        _verify_bootstrap_sites(planned, context, bootstrap_profile)
    for a, out in [(x, False) for x in p.args] + [(x, True) for x in p.returns]:
        _fhe_type(a.type, context)
        require(not out or type(a.type) in (FheCT, FhePT), 'Stage 1 must return CKKS values')
    raw, views = {}, set()
    for op in p.ops:
        try:
            name, a = op.name.removeprefix('fhe.'), op.attrs
            require(op.name.startswith('fhe.'), 'illegal FHE dialect operation')
            for v in op.results:
                _fhe_type(v.type, context)
            if name == 'const_raw':
                require(not op.operands and len(op.results) == 1 and _fields(a, ('raw_id', 'sha256'), ('data', 'path'))
                        and logical_data(a['raw_id']) and type(a['raw_id']) is str and _is_sha(a['sha256'])
                        and ('path' in a) != ('data' in a), 'invalid constant metadata')
                size = _raw_size(op.results[0].type, context)
                require('data' not in a or (type(a['data']) is bytes and len(a['data']) == size and
                                            sha256(a['data']).hexdigest() == a['sha256']), 'constant content mismatch')
                raw[op.results[0]] = a
                continue
            ts = _result_types(name, tuple(v.type for v in op.operands), a, context, profile, custom_calls)
            require(tuple(v.type for v in op.results) == ts, 'result type does not match independent replay')
            if name == 'reinterpret_scale':
                views.add(op.results[0].id)
            if name == 'rescale_next':
                _steady(ts[0], profile)
            if name == 'custom_call':
                call = custom_calls.resolve(a['callee'])
                require(call.route != 'B' or allow_research, 'opaque custom call requires research opt-in')
                for t, rule in zip(ts, call.contract.outputs, strict=True):
                    if rule.level_rule == 'rescale':
                        _steady(t, profile)
        except ValueError as exc:
            raise Stage1Error(f"Gate 1A {op.name} %{','.join(str(v.id) for v in op.results)}: {exc}") from exc
    require(views == planned.reinterpret_ops, 'reinterpret_scale is reserved for verified planning')

    # Part B. Keep reference range and error separate; a capacity overestimate
    # is never itself a witness of wrapping.
    env, _ = _bounds_for_args(p, context, profile, {} if input_bounds is None else input_bounds)
    entry, exits, seen = {}, {}, set(p.args)
    for a in planned.anchors:
        require(a.out not in exits, 'conflicting nonlinear exit anchor')
        entry.setdefault(a.inp, []).append(a)
        exits[a.out] = a
    captured, pending = {}, {}
    unknown = None
    failed_proof = False

    def warn_first(v, reason, *, awaiting_approval=False):
        nonlocal unknown, failed_proof
        failed_proof |= not awaiting_approval
        if unknown is None:
            unknown = f'%{v.id}: {reason}'

    def capacity(v, b):
        t = v.type
        modulus = math.prod(_basis(context, t.level))
        if b.coeffs is not None and any(2*abs(c) >= modulus for c in b.coeffs):
            raise Stage1Error(f'Proven Broken at %{v.id}: exact constant exceeds centered modulus capacity')
        if (not all(map(math.isfinite, (b.magnitude, b.error))) or
                2 * (Fraction(b.magnitude) + Fraction(b.error)) * Fraction(t.scale) >= modulus):
            warn_first(v, 'coefficient capacity cannot be proven')
            return False
        return True

    def capture(v):
        for a in entry.get(v, ()):
            bb = env[v]
            lo, hi = a.recipe.domain
            require(bb.lo is not None and lo <= bb.lo <= bb.hi <= hi,
                    f'nonlinear domain violation at %{v.id}: {a.recipe.profile} requires real slots within {a.recipe.domain}')
            captured[a.out] = bb

    for v in p.args:
        if type(v.type) is not Tensor:
            capacity(v, env[v])
        capture(v)
    for op in p.ops:
        name, vs = op.name.removeprefix('fhe.'), op.operands
        if name == 'const_raw':
            continue
        t = op.results[0].type
        xs = [env.get(v, _UNBOUNDED) for v in vs]
        x = xs[0]
        c = None
        if name == 'encode':
            a = raw.get(vs[0], {})
            if 'data' in a:
                from .evaluator import encode_coeff
                dtype = vs[0].type.dtype
                if dtype == 'complex<f64>':
                    values = tuple(complex(*v) for v in struct.iter_unpack('<dd', a['data']))
                    require(all(math.isfinite(v.real) and math.isfinite(v.imag) for v in values), 'nonfinite inline raw value')
                    magnitude = max(Fraction(abs(v.real)) + Fraction(abs(v.imag)) for v in values)
                    x = Bound(None, _round_bound(magnitude), 0.)
                else:
                    values = tuple(v[0] for v in struct.iter_unpack({'f16': '<e', 'f32': '<f', 'f64': '<d'}[dtype], a['data']))
                    require(all(map(math.isfinite, values)), 'nonfinite inline raw value')
                    full = len(values) == context.N//2
                    x = Bound(min(values) if full else min(0., *values), max(values) if full else max(0., *values), 0.)
                if len(values) == context.N//2 and x.lo == x.hi:
                    lo = x.lo
                    c = (round(Fraction(lo)*Fraction(t.scale)),) + (0,) * (context.N-1)
                elif context.N <= 64:
                    c = tuple(encode_coeff(values, t.scale, N=context.N))
            enc_err = max(profile.E_enc_allow, _round_bound(Fraction(context.N, 2)/Fraction(t.scale)))
            if c is not None and x.lo == x.hi and c[0] == Fraction(x.lo)*Fraction(t.scale):
                enc_err = profile.E_enc_allow
            y = _scale_error(x, Fraction(1), enc_err)
        elif name in ('add', 'add_plain', 'sub', 'sub_plain'):
            sub = name.startswith('sub')
            z = xs[1]
            if sub and vs[0] is vs[1]:
                y, c = Bound(0., 0., 0.), (0,)*context.N
            else:
                y = _add_bounds(x, z, sub)
                if x.coeffs is not None and z.coeffs is not None:
                    c = tuple(u - v if sub else u + v for u, v in zip(x.coeffs, z.coeffs, strict=True))
        elif name in ('mul', 'mul_plain', 'square'):
            z = x if name == 'square' else xs[1]
            y = _mul_bounds(x, z, square=name == 'square')
            other = vs[0] if name == 'square' else vs[1]
            y = _scale_error(y, Fraction(vs[0].type.scale)*Fraction(other.type.scale)/Fraction(t.scale))
        elif name == 'neg':
            y = Bound(None if x.lo is None else -x.hi, x.hi if x.lo is None else -x.lo, x.error)
            c = None if x.coeffs is None else tuple(-a for a in x.coeffs)
        elif name == 'reinterpret_scale':
            y = _scale_error(x, Fraction(vs[0].type.scale)/Fraction(t.scale))
            c = x.coeffs
        elif name in ('rotate', 'conjugate', 'relin'):
            y = _scale_error(x, Fraction(1), profile.E_ks)
        elif name == 'rescale_next':
            src, dst = map(set, (_basis(context, vs[0].type.level), _basis(context, t.level)))
            factor = Fraction(math.prod(src-dst), math.prod(dst-src))
            e = max(profile.E_rescale, _round_bound(Fraction(context.N, 2)/Fraction(t.scale)))
            y = _scale_error(x, Fraction(vs[0].type.scale)/(factor*Fraction(t.scale)), e)
            if x.coeffs is not None:
                c = tuple(round(Fraction(v)/factor) for v in x.coeffs)
        elif name == 'mod_raise':
            # A centered component lift introduces encrypted multiples of q0.
            # v0's ordinary slot-bound transfer cannot certify EvalMod precision.
            y = _UNBOUNDED
            warn_first(op.results[0], 'bootstrap carry and approximation error not certified')
        elif name == 'mod_drop':
            y, c = x, x.coeffs
        elif name == 'custom_call':
            call = custom_calls.resolve(op.attrs['callee'])
            transfer = call.contract.numerical_transfer
            site_proven = not failed_proof
            for out in op.results:
                y = _UNBOUNDED
                if transfer is not None:
                    m = 1 << transfer.doublings
                    y = _mul_bounds(x, Bound(m, m, 0.))
                    site_proven = capacity(out, y) and site_proven
                    if y.error > profile.E_max:
                        warn_first(out, 'custom call output error budget cannot be proven')
                        site_proven = False
                else:
                    warn_first(out, 'custom call lacks an applicable certified numerical transfer')
                    site_proven = False
                env[out] = y
            if call.route == 'B':
                pending[op.results[0]] = site_proven
                warn_first(op.results[0], 'custom call awaits Stage 2 numerical provider approval', awaiting_approval=True)
        else:
            raise AssertionError(name)
        if name != 'custom_call':
            out = op.results[0]
            y = replace(y, coeffs=c)
            capacity(out, y)
            if out in exits:
                require(out in captured, 'nonlinear anchor must start before its exit')
                bb, recipe = captured[out], exits[out].recipe
                eps = Fraction(recipe.approx_error)
                lo, hi = None, math.inf
                if y.lo is not None and math.isfinite(y.magnitude):
                    lo, hi = _round_bound(Fraction(y.lo)-eps, -math.inf), _round_bound(Fraction(y.hi)+eps)
                if recipe.fn == 'hefra.relu@1':
                    f_lo, f_hi = max(0., bb.lo), max(0., bb.hi)
                    lo, hi = (f_lo, f_hi) if lo is None else (max(lo, f_lo), min(hi, f_hi))
                    require(lo <= hi, 'nonlinear approximation record contradicts audited function range')
                e = _round_bound(Fraction(y.error)+eps) if math.isfinite(y.error) else math.inf
                y = Bound(lo, hi, e)
                capacity(out, y)
            env[out] = y
        for out in op.results:
            seen.add(out)
            capture(out)
    require(all(a.inp in seen and a.out in seen and a.out in captured for a in planned.anchors), 'dangling nonlinear anchor')
    for v in p.returns:
        if env[v].error > profile.E_max:
            warn_first(v, 'output error budget cannot be proven')
    if unknown is not None and warn:
        warnings.warn('Unknown: ' + unknown, NumericWarning, stacklevel=2)
    return Analysis('Proven Safe' if unknown is None else 'Unknown', unknown, env, pending,
                    'Unknown' if failed_proof else 'Proven Safe')


@dataclass(frozen=True)
class Lowered:
    program: Program
    sources: dict
    imports: dict


def _rns_type(t, context):
    if type(t) is FheCT:
        return RnsCT(t.ctx, t.keyset, _basis(context, t.level), t.ncomp, 'ntt', t.scale)
    if type(t) is FhePT:
        return RnsPT(t.ctx, _basis(context, t.level), 'ntt', t.scale)
    return t


def _key_name(t):
    return f'{t.keyset}.{t.kind}' + ('' if t.galois_elt is None else f'.{t.galois_elt}')


def _evk_attrs(t):
    return dict(key_name=_key_name(t), kind=t.kind, dir=(t.src, t.dst), basis=t.basis, active_digits=t.active_digits,
                **({} if t.galois_elt is None else {'galois_elt': t.galois_elt}))


def _poly_type(t):
    return RnsPoly(t.ctx, t.basis, t.domain)


def convert_fhe_to_rns(planned, context, analysis, *, custom_calls=DEFAULT_CUSTOM_CALLS, allow_research=False):
    """Pass 1.3: convert every mathematical operation to canonical RNS SSA."""
    p = planned.program
    b = Builder(p.name, [_rns_type(v.type, context) for v in p.args])
    env = dict(zip(p.args, b.args, strict=True))
    components, raws, sources, evks, imports = {}, {}, {}, {}, {}

    def many(name, xs, types, **a):
        return b.emit('rns.' + name, xs, types, a)

    def emit(name, xs, t, **a):
        return many(name, xs, (t,), **a)[0]

    def arith(name, *xs):
        return emit('poly_' + name, xs, xs[0].type)

    def unpack(x):
        if x not in components:
            components[x] = many('ct_unpack', (x,), (_poly_type(x.type),)*x.type.ncomp)
        return components[x]

    def pack(parts, t):
        parts = tuple(parts)
        v = emit('ct_pack', parts, t)
        components[v] = parts
        return v

    def fft(x, domain):
        return emit('ntt' if domain == 'ntt' else 'intt', (x,), replace(x.type, domain=domain))

    def get_evk(t, kind, step=None):
        et = _evk_type(t, kind, step, context)
        if et not in evks:
            evks[et] = emit('evk_ref', (), et, **_evk_attrs(et))
        return evks[et]

    def switch(x, evk):
        et = evk.type
        coeff = fft(x, 'coeff')
        digits = tuple(fft(emit('mod_up', (coeff,), replace(coeff.type, basis=et.basis), digit_idx=j), 'ntt')
                       for j in et.active_digits)
        v0, v1 = many('key_switch_inner', (*digits, evk), (replace(x.type, basis=et.basis),)*2,
                      active_digit_ids=et.active_digits)
        return tuple(fft(emit('mod_down', (fft(v, 'coeff'),), coeff.type), 'ntt') for v in (v0, v1))

    def dependent_outputs(call_results):
        dependent = set(call_results)
        for node in p.ops:
            if any(x in dependent for x in node.operands):
                dependent.update(node.results)
        return tuple(i for i, x in enumerate(p.returns) if x in dependent)

    for op in p.ops:
        name, a = op.name.removeprefix('fhe.'), op.attrs
        xs, ts = tuple(env[x] for x in op.operands), tuple(_rns_type(v.type, context) for v in op.results)
        t = ts[0]
        if name == 'const_raw':
            key = a['sha256'], t
            if key not in raws:
                raws[key] = emit('raw_ref', (), t, raw_id=a['raw_id'], sha256=a['sha256'], shape=t.shape,
                                 dtype=t.dtype, byte_len=_raw_size(t, context))
                sources[a['sha256']] = a
            v = raws[key]
        elif name == 'encode':
            v = emit('encode_ckks', xs, t)
        elif name == 'custom_call':
            call = custom_calls.resolve(a['callee'])
            if call.route == 'A' and type(call.template) is RnsTemplate:
                keys = tuple(get_evk(xs[e.input_index].type, e.kind, e.step) for e in call.contract.required_evks)
                ys = call.template.expand(b, xs, ts, keys)
                env.update(zip(op.results, ys, strict=True))
                continue
            if call.route == 'A':
                parts = unpack(xs[0])
                for _ in range(call.template.doublings):
                    parts = tuple(arith('add', part, part) for part in parts)
                v = pack(parts, t)
            else:
                require(allow_research, 'rns.opaque_call requires research opt-in')
                c = call.contract
                for rule in c.outputs:
                    if rule.level_rule == 'rescale':
                        src = context.basis_at_level.index(xs[rule.input_index].type.basis)
                        for j in range(src, src-rule.levels, -1):
                            require(set(_basis(context, j-1)) < set(_basis(context, j)), 'rational rescale is not enabled')
                keys = tuple(get_evk(xs[e.input_index].type, e.kind, e.step) for e in c.required_evks)
                ys = many('opaque_call', xs + keys, ts, callee=c.semantic_id, contract_sha256=c.sha256,
                          params=a.get('params', {}))
                imports[str(ys[0].id)] = dict(callee=c.semantic_id, contract_sha256=c.sha256, contract=c.manifest(),
                                              approval='pending', dependent_outputs=dependent_outputs(op.results),
                                              call_site_proven=analysis.pending[op.results[0]])
                env.update(zip(op.results, ys, strict=True))
                continue
        else:
            x = unpack(xs[0])
            if name in ('add', 'sub'):
                y = unpack(xs[1])
                parts = tuple(arith(name, u, w) for u, w in zip(x, y)) + x[len(y):] + tuple(
                    arith('neg', w) if name == 'sub' else w for w in y[len(x):])
            elif name == 'neg':
                parts = tuple(arith('neg', u) for u in x)
            elif name.endswith('_plain'):
                y = emit('pt_unpack', (xs[1],), _poly_type(xs[1].type))
                kind = name.removesuffix('_plain')
                parts = tuple(arith(kind, u, y) for u in x) if kind == 'mul' else (arith(kind, x[0], y), *x[1:])
            elif name in ('mul', 'square'):
                y = x if name == 'square' else unpack(xs[1])
                cross = arith('mul', x[1], y[0])
                parts = arith('mul', x[0], y[0]), arith('madd', x[0], y[1], cross), arith('mul', x[1], y[1])
            elif name in ('relin', 'rotate', 'conjugate'):
                kind = {'relin': 'relin', 'rotate': 'rot', 'conjugate': 'conj'}[name]
                e = get_evk(xs[0].type, kind, a.get('step'))
                z0, z1 = switch(x[-1], e)
                parts = (arith('add', x[0], z0), arith('add', x[1], z1)) if kind == 'relin' else tuple(
                    emit('automorphism', (u,), u.type, galois_elt=e.type.galois_elt) for u in (arith('add', x[0], z0), z1))
            elif name == 'mod_raise':
                parts = tuple(fft(emit('mod_raise', (fft(u, 'coeff'),), replace(_poly_type(t), domain='coeff')), 'ntt') for u in x)
            elif name == 'mod_drop':
                parts = tuple(emit('drop_limbs', (u,), _poly_type(t), target_basis=t.basis) for u in x)
            elif name == 'reinterpret_scale':
                parts = x  # zero RNS arithmetic; only the aggregate's scale changes
            elif name == 'rescale_next':
                src, dst = x[0].type.basis, t.basis
                require(set(dst) < set(src) and len(set(src)-set(dst)) in (1, 2), 'rational/unsupported rescale is not enabled')
                parts = tuple(fft(emit('rescale_basis', (fft(u, 'coeff'),), replace(_poly_type(t), domain='coeff')), 'ntt') for u in x)
            else:
                raise AssertionError(name)
            v = pack(parts, t)
        env[op.results[0]] = v
    return Lowered(b.finish(env[x] for x in p.returns), sources, imports)


def _type_record(t):
    if isinstance(t, Tensor):
        return dict(kind='tensor', shape=t.shape, dtype=t.dtype)
    d = asdict(t)
    if 'scale' in d:
        d['scale_bits'] = scale_bits(d.pop('scale'))
    return dict(kind={'RnsCT': 'ct', 'RnsPT': 'pt', 'RnsPoly': 'poly', 'RnsEVK': 'evk'}[type(t).__name__], type=d)


def _evk_manifest(p):
    return [dict(op.attrs, keyset=op.results[0].type.keyset) for op in p.ops if op.name == 'rns.evk_ref']


def _blob_manifest(p, name):
    return [op.attrs for op in p.ops if op.name == name]


def rns_collect_raw_blobs(lowered, directory, *, staged=None):
    """Pass 1.4: write or reuse immutable blobs by SHA-256, without path links to sources."""
    store = ContentStore(directory)
    store.directory.mkdir(parents=True, exist_ok=True)
    sizes = {a['sha256']: a['byte_len'] for a in _blob_manifest(lowered.program, 'rns.raw_ref')}
    for h, a in lowered.sources.items():
        if staged is not None and staged.path(h).exists():
            # The staging store contains private, immutable copies made while
            # hashing raw inputs, never caller-owned editable source files.
            os.link(staged.validate(h, sizes[h]), store.path(h))
        elif 'data' in a:
            store.put(BytesIO(a['data']), expected_sha256=h, expected_size=sizes[h])
        else:
            with Path(a['path']).open('rb') as f:
                store.put(f, expected_sha256=h, expected_size=sizes[h])


def serialize_stage1_artifact(lowered, root, *, context, profile, analysis, input_records,
                              input_names, host_pipeline=(), staged=None, allow_research=False):
    """Emit 1.5: publish a verified immutable directory by atomic rename."""
    root = Path(root)
    require(not root.exists() and not root.is_symlink(), 'artifact destination already exists')
    p = lowered.program
    interface = dict(version=1, crypto_context=context.to_dict(), context_id=context.context_id,
                     profile=profile.manifest(), function=p.name, input_names=input_names, input_bounds=input_records,
                     inputs=[_type_record(x.type) for x in p.args], outputs=[_type_record(x.type) for x in p.returns],
                     required_evks=_evk_manifest(p), raw_refs=_blob_manifest(p, 'rns.raw_ref'),
                     pt_refs=_blob_manifest(p, 'rns.pt_ref'), imports=lowered.imports, research=bool(lowered.imports),
                     numerical=dict(conclusion=analysis.conclusion, diagnostic=analysis.diagnostic,
                                    conditional_conclusion=analysis.conditional_conclusion),
                     host_pipeline=host_pipeline)
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.s1-', dir=root.parent) as temporary:
        directory = Path(temporary) / 'artifact'
        directory.mkdir()
        rns_collect_raw_blobs(lowered, directory / 'raw_blobs', staged=staged)
        (directory / 'program.rns.mlir').write_text(print_mlir(p), encoding='utf-8')
        (directory / 'interface.json').write_bytes(canonical_json(interface) + b'\n')
        verify_rns_artifact(directory, allow_research=allow_research)
        directory.rename(root)
    return verify_rns_artifact(root, allow_research=allow_research)


@dataclass(frozen=True)
class VerifiedArtifact:
    program: Program
    context: CryptoContext
    interface: dict
    root: Path
    root_digest: str
    cache_hit: bool = False


def _rns_check_type(t, ctx):
    if type(t) is Tensor:
        require(type(t.shape) is tuple and all(_integer(x, 1, 1 << 63) for x in t.shape)
                and t.dtype in {*_RAW_BYTES, 'i32', 'i64', 'ui32', 'ui64'}, 'unsupported RNS tensor type')
        return
    require(type(t) in (RnsPoly, RnsCT, RnsPT, RnsEVK) and t.ctx == 'ctx0', 'invalid RNS type or context')
    require(type(t.basis) is tuple and t.basis and t.basis == tuple(m for m in ctx.working_prime_universe + ctx.ordered_P if m in t.basis),
            'invalid ordered RNS basis')
    if not isinstance(t, RnsEVK):
        require(t.domain in ('ntt', 'coeff'), 'invalid RNS domain')
    if isinstance(t, (RnsCT, RnsPT)):
        require(t.basis in ctx.basis_at_level and t.domain == 'ntt', 'CKKS ports require an ordered working level in NTT')
        positive(t.scale)
    if isinstance(t, RnsCT):
        require(type(t.ncomp) is int and t.ncomp in (2, 3), 'invalid ciphertext components')
    if isinstance(t, (RnsCT, RnsEVK)):
        require(type(t.keyset) is str and logical_data(t.keyset), 'invalid logical keyset')
    if isinstance(t, RnsEVK):
        w = tuple(m for m in t.basis if m not in ctx.ordered_P)
        require(ctx.ordered_P and w in ctx.basis_at_level and t.basis == w + ctx.ordered_P
                and t.active_digits == tuple(ctx.active_digits(w)), 'EVK basis or active digits mismatch')
        g = t.galois_elt
        if t.kind == 'relin':
            ok = g is None and (t.src, t.dst) == ('s^2', 's')
        else:
            ok = ((t.src, t.dst) == ('s', 'inv_sigma_s') and _integer(g, 1, 2*ctx.N)
                  and ((t.kind == 'rot' and g % 4 == 1) or (t.kind == 'conj' and g == 2*ctx.N-1)))
        require(ok, 'invalid EVK kind or direction')


def _same_json(a, b):
    return canonical_json(a) == canonical_json(b)


def _rescale_supported(src, dst, *, last=False):
    removed = set(src) - set(dst)
    return (set(dst) < set(src) and (len(removed) in (1, 2) if not last else dst == src[:-1]))


def _verify_rns_ops(p, ctx, interface, root, allow_research):
    _ssa(p)
    definitions = {}
    for v in p.args:
        _rns_check_type(v.type, ctx)
    for op in p.ops:
        definitions.update((v, op) for v in op.results)
    imports = interface['imports']
    expected_import_ids = set()
    require(type(imports) is dict and type(interface['research']) is bool and interface['research'] == bool(imports)
            and (not imports or allow_research is True), 'invalid opaque imports or missing research opt-in')
    switched, component_roles = {}, {}
    for op in p.ops:
        name, a = op.name, op.attrs
        try:
            ts = tuple(v.type for v in op.operands)
            rs = tuple(v.type for v in op.results)
            for t in rs:
                _rns_check_type(t, ctx)
            require(name.startswith('rns.'), 'operation outside RNS dialect whitelist')
            n = name[4:]
            x, y = ts[0] if ts else None, rs[0] if rs else None
            poly = type(x) is RnsPoly and type(y) is RnsPoly
            exact = {'poly_add': 2, 'poly_sub': 2, 'poly_neg': 1, 'poly_mul': 2, 'poly_madd': 3}
            if n in exact:
                ok = (poly and len(ts) == exact[n] and rs == (x,) and all(t == x for t in ts)
                      and (n not in ('poly_mul', 'poly_madd') or x.domain == 'ntt') and not a)
                if n == 'poly_add':
                    labels = {switched[v] for v in op.operands if v in switched}
                    require(len(labels) <= 1, 'incompatible key switch directions')
                    if labels:
                        switched[op.results[0]], = labels
            elif n in ('ntt', 'intt'):
                domain, dst = ('coeff', 'ntt') if n == 'ntt' else ('ntt', 'coeff')
                ok = poly and len(ts) == 1 and x.domain == domain and rs == (replace(x, domain=dst),) and not a
            elif n == 'drop_limbs':
                ok = (poly and len(ts) == len(rs) == 1 and x.domain == y.domain and set(y.basis) <= set(x.basis)
                      and _fields(a, ('target_basis',)) and a['target_basis'] == y.basis)
            elif n in ('rescale_basis', 'rescale_last'):
                ok = (poly and len(ts) == len(rs) == 1 and x.domain == y.domain == 'coeff' and not a
                      and set(x.basis) <= set(ctx.working_prime_universe)
                      and _rescale_supported(x.basis, y.basis, last=n == 'rescale_last'))
            elif n == 'mod_raise':
                ok = (poly and len(ts) == len(rs) == 1 and not a and x.domain == y.domain == 'coeff'
                      and ctx.security_profile == 'test-only-ternary' and ctx.catalog == 'single'
                      and x.basis == ctx.basis_at_level[0] and y.basis == ctx.basis_at_level[-1]
                      and set(x.basis) < set(y.basis))
            elif n == 'mod_up':
                ok = (poly and len(ts) == len(rs) == 1 and x.domain == y.domain == 'coeff'
                      and set(x.basis) <= set(ctx.working_prime_universe) and y.basis == x.basis + ctx.ordered_P and bool(ctx.ordered_P) and _fields(a, ('digit_idx',))
                      and type(a['digit_idx']) is int and a['digit_idx'] in ctx.active_digits(x.basis))
            elif n == 'mod_down':
                ok = (poly and len(ts) == len(rs) == 1 and x.domain == y.domain == 'coeff'
                      and set(y.basis) <= set(ctx.working_prime_universe) and x.basis == y.basis + ctx.ordered_P
                      and bool(ctx.ordered_P) and not a)
            elif n == 'evk_ref':
                ok = not ts and len(rs) == 1 and type(y) is RnsEVK and a == _evk_attrs(y)
            elif n == 'key_switch_inner':
                e = ts[-1] if ts else None
                ok = (type(e) is RnsEVK and _fields(a, ('active_digit_ids',)) and a['active_digit_ids'] == e.active_digits
                      and len(ts) == 1 + len(e.active_digits) and len(rs) == 2
                      and rs == (RnsPoly(e.ctx, e.basis, 'ntt'),)*2 and all(t == y for t in ts[:-1]))
                if ok:
                    source = None
                    for v, j in zip(op.operands[:-1], e.active_digits, strict=True):
                        fft = definitions.get(v)
                        up = definitions.get(fft.operands[0]) if fft and fft.name == 'rns.ntt' else None
                        require(up is not None and up.name == 'rns.mod_up' and up.attrs['digit_idx'] == j,
                                'key_switch_inner digit is missing or out of order')
                        if source is None:
                            source = up.operands[0]
                        require(up.operands[0] is source, 'key_switch_inner digits do not share a source')
                    if source in component_roles:
                        required_role = (e.keyset, 2 if e.kind == 'relin' else 1)
                        require(required_role in component_roles[source], 'EVK keyset or source component direction mismatch')
                    if e.kind != 'relin':
                        switched.update((v, e.galois_elt) for v in op.results)
            elif n == 'automorphism':
                ok = (poly and len(ts) == 1 and rs == (x,) and _fields(a, ('galois_elt',))
                      and _integer(a['galois_elt'], 1, 2*ctx.N) and a['galois_elt'] % 2 == 1
                      and switched.get(op.operands[0], a['galois_elt']) == a['galois_elt'])
            elif n == 'ct_pack':
                ok = type(y) is RnsCT and len(rs) == 1 and ts == (_poly_type(y),)*y.ncomp and not a
                require(not any(v in switched for v in op.operands), 'rotation key switch must be followed by the matching automorphism')
            elif n == 'ct_unpack':
                ok = type(x) is RnsCT and len(ts) == 1 and rs == (_poly_type(x),)*x.ncomp and not a
            elif n == 'pt_unpack':
                ok = type(x) is RnsPT and len(ts) == 1 and rs == (_poly_type(x),) and not a
            elif n == 'encode_ckks':
                ok = type(x) is Tensor and len(ts) == len(rs) == 1 and type(y) is RnsPT and not a
                if ok:
                    _raw_size(x, ctx)
            elif n == 'mod_reduce':
                ok = (type(x) is Tensor and x.dtype in ('i32', 'i64', 'ui32', 'ui64') and len(ts) == len(rs) == 1
                      and type(y) is RnsPoly and math.prod(x.shape) == ctx.N * len(y.basis)
                      and _fields(a, ('basis',)) and a['basis'] == y.basis)
            elif n == 'raw_ref':
                ok = (not ts and len(rs) == 1 and type(y) is Tensor and _fields(a, ('raw_id', 'sha256', 'shape', 'dtype', 'byte_len'))
                      and type(a['raw_id']) is str and logical_data(a['raw_id']) and a['shape'] == y.shape and a['dtype'] == y.dtype
                      and type(a['byte_len']) is int and a['byte_len'] == _raw_size(y, ctx))
                if ok:
                    ContentStore(root / 'raw_blobs').validate(a['sha256'], a['byte_len'])
            elif n == 'pt_ref':
                ok = (not ts and len(rs) == 1 and type(y) is RnsPT and _fields(a, ('pt_id', 'sha256', 'byte_len'))
                      and type(a['pt_id']) is str and logical_data(a['pt_id']) and type(a['byte_len']) is int
                      and (a['byte_len'] == 8*ctx.N*len(y.basis) or
                           (a['byte_len'] == 4*ctx.N*len(y.basis) and max(y.basis) < 2**32)))
                if ok:
                    ContentStore(root / 'pt_blobs').validate(a['sha256'], a['byte_len'])
            elif n == 'opaque_call':
                require(rs and _fields(a, ('callee', 'contract_sha256'), ('params',)) and type(a.get('params', {})) is dict
                        and logical_data(a.get('params', {})), 'invalid opaque call attributes')
                key = str(op.results[0].id)
                d = imports.get(key)
                expected_import_ids.add(key)
                require(_fields(d, ('callee', 'contract_sha256', 'contract', 'approval', 'dependent_outputs', 'call_site_proven'))
                        and d['approval'] == 'pending' and type(d['call_site_proven']) is bool,
                        'missing opaque call approval condition')
                c = CustomContract.from_manifest(d['contract'])
                require((d['callee'], d['contract_sha256']) == (a['callee'], a['contract_sha256']) == (c.semantic_id, c.sha256),
                        'opaque call contract digest mismatch')
                require(len(ts) == len(c.inputs) + len(c.required_evks), 'opaque call operand count mismatch')
                frozen = ts[:len(c.inputs)]
                keys = tuple(_evk_type(frozen[e.input_index], e.kind, e.step, ctx) for e in c.required_evks)
                require(ts[len(c.inputs):] == keys and tuple(c.infer(frozen, ctx)) == rs, 'opaque call frozen ports/EVKs mismatch')
                for rule in c.outputs:
                    if rule.level_rule == 'rescale':
                        src = ctx.basis_at_level.index(frozen[rule.input_index].basis)
                        require(all(_rescale_supported(_basis(ctx, l), _basis(ctx, l-1)) for l in range(src, src-rule.levels, -1)),
                                'opaque call rational rescale is not enabled')
                dependent = set(op.results)
                for node in p.ops:
                    if any(x in dependent for x in node.operands):
                        dependent.update(node.results)
                ok = _same_json(d['dependent_outputs'], [i for i, x in enumerate(p.returns) if x in dependent])
            else:
                ok = False
            require(ok, f'unknown operation or invalid ports, domain, ordered basis, or attributes: {name}')
            if n in ('ntt', 'intt', 'mod_down') and op.operands[0] in switched:
                switched[op.results[0]] = switched[op.operands[0]]
            if n in ('ct_pack', 'ct_unpack'):
                parts, ct = (op.operands, y) if n == 'ct_pack' else (op.results, x)
                for i, part in enumerate(parts):
                    component_roles.setdefault(part, set()).add((ct.keyset, i))
            if n in ('ntt', 'intt', 'drop_limbs') and op.operands[0] in component_roles:
                component_roles[op.results[0]] = component_roles[op.operands[0]].copy()
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise Stage1Error(f'Gate 1B {name}: {exc}') from exc
    require(not any(v in switched for v in p.returns), 'unresolved rotation key direction')
    require(expected_import_ids == set(imports), 'opaque import declarations do not match the program')


def _no_duplicate_keys(items):
    out = dict(items)
    require(len(items) == len(out), 'duplicate interface key')
    return out


def _control(root, filename):
    path = root / filename
    require(stat.S_ISREG(path.lstat().st_mode), f'{filename}: expected regular control file')
    return path.read_bytes()


def verify_rns_artifact(root, *, allow_research=False):
    """Gate 1B: reload the control files. Payload validation is stat-only."""
    root = Path(root)
    try:
        require(stat.S_ISDIR(root.lstat().st_mode), 'artifact root must be a directory')
        for name in ('raw_blobs', 'pt_blobs'):
            path = root / name
            if name == 'raw_blobs' or path.exists() or path.is_symlink():
                require(stat.S_ISDIR(path.lstat().st_mode), f'{name} must be a directory')
        data, mlir = _control(root, 'interface.json'), _control(root, 'program.rns.mlir')
        d = json.loads(data, object_pairs_hook=_no_duplicate_keys)
        require(_fields(d, ('version', 'crypto_context', 'context_id', 'profile', 'function', 'input_names', 'input_bounds',
                            'inputs', 'outputs', 'required_evks', 'raw_refs', 'pt_refs', 'imports', 'research', 'numerical', 'host_pipeline'))
                and type(d['version']) is int and d['version'] == 1, 'invalid interface schema')
        ctx = CryptoContext.from_dict(d['crypto_context'])
        ctx.security_check()
        require(ctx.context_id == d['context_id'], 'crypto context digest mismatch')
        profile = Profile.from_manifest(d['profile'])
        p = parse_mlir(mlir.decode('utf-8'))
        _verify_rns_ops(p, ctx, d, root, allow_research)
        require(d['function'] == p.name and _same_json(d['inputs'], [_type_record(x.type) for x in p.args])
                and _same_json(d['outputs'], [_type_record(x.type) for x in p.returns]), 'interface port mismatch')
        names = d['input_names']
        require(type(names) is list and len(names) == len(p.args) and all(logical_id(n) for n in names)
                and len(set(names)) == len(names), 'invalid input names')
        require(type(d['input_bounds']) is list and len(d['input_bounds']) == len(names), 'invalid input contract count')
        _, records = _bounds_for_args(p, ctx, profile, dict(enumerate(d['input_bounds'])))
        require(_same_json(records, d['input_bounds']), 'invalid canonical input bounds')
        require(_same_json(d['raw_refs'], _blob_manifest(p, 'rns.raw_ref'))
                and _same_json(d['pt_refs'], _blob_manifest(p, 'rns.pt_ref'))
                and _same_json(d['required_evks'], _evk_manifest(p)), 'blob/EVK manifest mismatch')
        _host_manifest(d['host_pipeline'])
        num = d['numerical']
        if any(op.name == 'rns.mod_raise' for op in p.ops):
            require(isinstance(num, dict) and num.get('conditional_conclusion') == 'Unknown',
                    'no certified numerical transfer for bootstrap carry removal')
        require(_fields(num, ('conclusion', 'diagnostic', 'conditional_conclusion'))
                and num['conclusion'] in ('Proven Safe', 'Unknown') and num['conditional_conclusion'] in ('Proven Safe', 'Unknown')
                and (bool(d['imports']) or num['conditional_conclusion'] == num['conclusion'])
                and (num['conditional_conclusion'] != 'Proven Safe' or all(i['call_site_proven'] for i in d['imports'].values()))
                and ((num['diagnostic'] is None) == (num['conclusion'] == 'Proven Safe'))
                and (num['diagnostic'] is None or (type(num['diagnostic']) is str and
                     re.fullmatch(r'%[0-9]+: [A-Za-z0-9 ._-]+', num['diagnostic'])))
                and (not d['imports'] or num['conclusion'] == 'Unknown'), 'invalid numerical summary')
        h = stage1_root_digest(control_artifacts={'program.rns.mlir': mlir, 'interface.json': canonical_json(d)},
                               blob_refs=[dict(sha256=a['sha256'], shape=a['shape'], dtype=a['dtype'], size=a['byte_len'])
                                          for a in d['raw_refs']])
    except (ValueError, OSError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        raise Stage1Error(f'Gate 1B: {exc}') from exc
    return VerifiedArtifact(p, ctx, d, root, h)


def _host_manifest(host):
    if host in ((), []):
        return
    require(_fields(host, ('name', 'inputs', 'ops', 'returns')) and logical_id(host['name'])
            and type(host['inputs']) in (list, tuple) and all(map(logical_id, host['inputs']))
            and len(set(host['inputs'])) == len(host['inputs']) and type(host['ops']) in (list, tuple),
            'invalid host pipeline declaration')
    kinds = ['input'] * len(host['inputs'])

    def operands(seq, *, host_only=False):
        require(type(seq) in (list, tuple), 'invalid host pipeline operands')
        for x in seq:
            require((_fields(x, ('value',)) and _integer(x['value'], 0, len(kinds))
                     and (not host_only or kinds[x['value']] != 'fhe_call'))
                    or (_fields(x, ('literal',)) and logical_data(x['literal'])), 'invalid host pipeline operand')

    for op in host['ops']:
        require(_fields(op, ('op', 'callee', 'operands', 'results'), ('side_effect',))
                and logical_id(op['callee']) and op['op'] in ('fhe_call', 'ext_call'), 'invalid host pipeline operation')
        ext = op['op'] == 'ext_call'
        require((op.get('side_effect') in ('none', 'io')) if ext else 'side_effect' not in op,
                'invalid host pipeline side-effect declaration')
        operands(op['operands'], host_only=ext)
        ids = op['results']
        require(type(ids) in (list, tuple) and all(type(i) is int for i in ids)
                and list(ids) == list(range(len(kinds), len(kinds)+len(ids))), 'invalid host pipeline result IDs')
        kinds.extend([op['op']]*len(ids))
    operands(host['returns'])


@dataclass(frozen=True)
class PrimeCatalog:
    """Audited, ordered candidates (smallest preferred); never generate primes on demand."""
    candidates: tuple[CryptoContext, ...]

    def __post_init__(self):
        require(type(self.candidates) is tuple and self.candidates and all(type(c) is CryptoContext for c in self.candidates)
                and len({c.N for c in self.candidates}) == 1, 'invalid prime catalog')


def compile_stage1(source, root, *, context, profile=Profile(), input_bounds=None, recipes=DEFAULT_RECIPES,
                   custom_calls=DEFAULT_CUSTOM_CALLS, allow_research=False, host_pipeline=None, cache_dir=None,
                   racy_window_ns=2_000_000_000, hefra_build_id='python-stage1-v1', extensions=None,
                   bootstrap_profile=None):
    """Trace and compile a DSL function or an SSA Program into an absent directory.

    ``context`` is an explicit CryptoContext or ordered PrimeCatalog. Test
    fixtures must opt into the test-only security profile in their context.
    A local cache can reuse the verified disk artifact without rereading raws.
    """
    require(type(allow_research) is bool, 'research authorization must be boolean')
    p = source if isinstance(source, Program) else source.trace()
    names = tuple(f'arg{i}' for i in range(len(p.args))) if isinstance(source, Program) else source.input_names
    bounds = {} if isinstance(source, Program) else dict(source.input_bounds)
    if input_bounds is not None:
        bounds.update(input_bounds)
    bounds = {names.index(k) if type(k) is str and k in names else k: v for k, v in bounds.items()}
    host = () if host_pipeline is None else host_pipeline if isinstance(host_pipeline, dict) else host_pipeline.trace()
    _host_manifest(host)
    contexts = context.candidates if isinstance(context, PrimeCatalog) else (context,)
    require(all(type(c) is CryptoContext and (isinstance(source, Program) or c.N == 1 << source.logN) for c in contexts),
            'Stage 1 source ring degree and catalog must agree')
    first = contexts[0]
    require(bootstrap_profile is None or len(contexts) == 1, 'bootstrap requires an explicit fixed context')
    expanded = fhe_expand_and_inline(p, first, recipes=recipes, custom_calls=custom_calls,
                                     bootstrap_profile=bootstrap_profile)
    root = Path(root)
    require(not root.exists() and not root.is_symlink(), 'artifact destination already exists')
    cache_dir = None if cache_dir is None else Path(cache_dir)

    root.parent.mkdir(parents=True, exist_ok=True)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        require(cache_dir.stat().st_dev == root.parent.stat().st_dev,
                'cache and artifact must share a filesystem for zero-read publication')
    with tempfile.TemporaryDirectory(prefix='.hefra-s1-', dir=root.parent) as temporary:
        work = Path(temporary) if cache_dir is None else cache_dir
        index = StatIndex(work / 'stat_index.json', racy_window_ns=racy_window_ns)
        staged = ContentStore(work / 'raw')
        frozen_ops, normalized_ops, weights = [], [], []
        for op in expanded.program.ops:
            if op.name != 'fhe.const_raw':
                frozen_ops.append(op)
                normalized_ops.append(op)
                continue
            t, a = op.results[0].type, op.attrs
            if 'data' in a:
                h = sha256(a['data']).hexdigest()
            else:
                h = index.digest(a['path'], store=staged, expected_size=_raw_size(t, first))
            require(a.get('sha256', h) == h, 'raw file content does not match declared digest')
            weights.append(dict(sha256=h, shape=t.shape, dtype=t.dtype))
            frozen_ops.append(replace(op, attrs=dict(a, sha256=h)))
            normalized_ops.append(replace(op, attrs=dict(raw_id=a['raw_id'], sha256=h)))
        frozen = replace(expanded, program=replace(expanded.program, ops=tuple(frozen_ops)))
        normalized = replace(expanded.program, ops=tuple(normalized_ops))
        recipe_ids = [a.recipe.fingerprint() | {'recipe_id': f'{a.recipe.fn}:{a.recipe.profile}:{a.inp.id}:{a.out.id}'}
                      for a in expanded.anchors]
        calls = {o.attrs['callee'] for o in expanded.program.ops if o.name == 'fhe.custom_call'}
        contract_ids = [custom_calls.resolve(c).fingerprint(allow_research) for c in sorted(calls)]
        for i, ctx in enumerate(contexts):
            ctx.security_check()
            _, records = _bounds_for_args(p, ctx, profile, bounds)
            cached = None
            if cache_dir is not None:
                key = stage1_key(source_ir=print_mlir(normalized), raw_weights=weights,
                                 input_contract={'names': names, 'bounds': records}, output_budget={'E_max': profile.E_max},
                                 orchestration_contract=host if host else {},
                                 parameter_catalog={'ordered_candidates': [c.to_dict() for c in contexts], 'selected': ctx.context_id},
                                 basis_at_level=ctx.basis_at_level, security_policy={'profile': ctx.security_profile},
                                 rel_tol=profile.rel_tol, rn64_version='v1', planning_version='v1', analysis_version='v1',
                                 encoder_convention=_ENCODER, nonlinear_recipes=recipe_ids, custom_calls=contract_ids,
                                 passes=[{'name': name, 'options': profile.manifest() if name == 'fhe-level-and-scale-plan' else {}}
                                         for name in ('fhe-expand-and-inline', 'fhe-level-and-scale-plan', 'verify-fhe-crypto-contract',
                                                      'convert-fhe-to-rns', 'rns-collect-raw-blobs', 'serialize-stage1-artifact', 'verify-rns-artifact')],
                                 extensions={} if extensions is None else extensions, hefra_build_id=hefra_build_id)
                cached = cache_dir / 'stage1' / key
                if cached.exists():
                    artifact = verify_rns_artifact(cached, allow_research=allow_research)
                    require(artifact.context == ctx, 'cached artifact context mismatch')
                    return _publish_cached(artifact, root, allow_research, hit=True)
            try:
                planned = fhe_level_and_scale_plan(frozen, ctx, profile, custom_calls=custom_calls)
            except Stage1Error as exc:
                if i + 1 < len(contexts) and str(exc).startswith('UNSAT:'):
                    continue
                raise
            analysis = verify_fhe_crypto_contract(planned, ctx, profile, input_bounds=bounds, custom_calls=custom_calls,
                                                  allow_research=allow_research, bootstrap_profile=bootstrap_profile)
            lowered = convert_fhe_to_rns(planned, ctx, analysis, custom_calls=custom_calls, allow_research=allow_research)
            dest = root if cached is None else cached
            try:
                artifact = serialize_stage1_artifact(lowered, dest, context=ctx, profile=profile, analysis=analysis,
                                                     input_records=records, input_names=names, host_pipeline=host,
                                                     staged=staged, allow_research=allow_research)
            except OSError:
                if cached is None or not cached.is_dir():
                    raise
                artifact = verify_rns_artifact(cached, allow_research=allow_research)
            return artifact if cached is None else _publish_cached(artifact, root, allow_research, hit=False)


def _publish_cached(artifact, root, allow_research, *, hit):
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.s1-copy-', dir=root.parent) as tmp:
        dest = Path(tmp) / 'artifact'
        dest.mkdir()
        for name in ('interface.json', 'program.rns.mlir'):
            shutil.copyfile(artifact.root / name, dest / name)
        for directory, refs in (('raw_blobs', 'raw_refs'), ('pt_blobs', 'pt_refs')):
            if directory == 'pt_blobs' and not artifact.interface[refs]:
                continue
            (dest / directory).mkdir()
            source = ContentStore(artifact.root / directory)
            target = ContentStore(dest / directory)
            for item in artifact.interface[refs]:
                h, size = item['sha256'], item['byte_len']
                if not target.path(h).exists():
                    # Immutable store entries are safe to hard-link on the same
                    # filesystem. A cross-device caller can place its cache on
                    # the destination volume to retain the zero-read guarantee.
                    os.link(source.validate(h, size), target.path(h))
        dest.rename(root)
    return replace(verify_rns_artifact(root, allow_research=allow_research), cache_hit=hit)

