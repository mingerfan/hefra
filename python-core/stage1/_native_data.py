"""IR-independent catalog and planning policy data.

Isolated from the reference compiler during the S1 migration: importing the
reference passes for their dataclasses would also import the legacy SSA model.
"""
from dataclasses import asdict, dataclass
from functools import cached_property
from hashlib import sha256
import math
import re
import struct

from ..cache import canonical_json
from ._native_contracts import logical_data, logical_id


class Stage1Error(ValueError):
    pass


class PlanningUnsat(Stage1Error):
    """A well-formed candidate cannot realize the requested arithmetic."""


def feasible(condition, message):
    if not condition:
        raise PlanningUnsat('UNSAT: ' + message)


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
        feasible(type(level) is int and 0 < level < len(self.basis_at_level), 'rescale requires level > 0')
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


def _fields(d, required=(), optional=()):
    return type(d) is dict and set(required) <= d.keys() <= set(required) | set(optional)


def _integer(value, low, high):
    return type(value) is int and low <= value < high


def _real_sequence(xs, n=None):
    return type(xs) in (tuple, list) and (n is None or len(xs) == n) and all(
        type(x) in (int, float) and -float.fromhex('0x1.fffffffffffffp+1023') <= x <= float.fromhex('0x1.fffffffffffffp+1023') for x in xs)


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


def catalog_candidates(catalog):
    """Import catalog *data* by its canonical schema, independent of its producer."""
    values = getattr(catalog, 'candidates', (catalog,))
    require(isinstance(values, tuple) and values, 'expected an ordered CKKS catalog')
    contexts = []
    for c in values:
        if not isinstance(c, CryptoContext):
            require(hasattr(c, 'to_dict'), 'expected a CKKS context')
            c = CryptoContext.from_dict(c.to_dict())
        contexts.append(c)
    require(len({c.N for c in contexts}) == 1, 'incompatible catalog ring degrees')
    return tuple(contexts)


@dataclass(frozen=True)
class PrimeCatalog:
    """Audited, ordered candidates (smallest preferred); never generate primes on demand."""
    candidates: tuple[CryptoContext, ...]

    def __post_init__(self):
        require(type(self.candidates) is tuple and self.candidates and all(type(c) is CryptoContext for c in self.candidates)
                and len({c.N for c in self.candidates}) == 1, 'invalid prime catalog')
