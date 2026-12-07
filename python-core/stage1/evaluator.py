"""Exact, hardware-independent execution of the Stage 1 RNS artifact.

Ciphertexts and evaluation keys are supplied by the caller. Opaque imports
can only call explicitly registered Python code.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from math import isfinite, isqrt, prod
from operator import add, index, mul, neg, sub
from pathlib import Path
from struct import Struct, pack
from types import MappingProxyType

from .ir import RnsCT, RnsEVK, RnsPoly, RnsPT, Tensor

__all__ = ["Ciphertext", "EvaluationKey", "Evaluator", "Plaintext", "Poly", "encode_coeff",
           "evaluate_artifact"]


@dataclass(frozen=True)
class Poly:
    """Limb-major polynomial: each row has N canonical integer residues."""

    basis: tuple[int, ...]
    limbs: tuple[tuple[int, ...], ...]
    domain: str
    ctx: object

    @property
    def N(self):
        return len(self.limbs[0])

    @property
    def signature(self):
        return self.basis, self.N, self.domain, self.ctx


@dataclass(frozen=True)
class Ciphertext:
    components: tuple[Poly, ...]
    scale: float
    keyset: object

    @property
    def ctx(self):
        return self.components[0].ctx

    @property
    def basis(self):
        return self.components[0].basis

    @property
    def domain(self):
        return self.components[0].domain

    @property
    def ncomp(self):
        return len(self.components)


@dataclass(frozen=True)
class Plaintext:
    poly: Poly
    scale: float

    @property
    def ctx(self):
        return self.poly.ctx

    @property
    def basis(self):
        return self.poly.basis

    @property
    def domain(self):
        return self.poly.domain

    @property
    def limbs(self):
        return self.poly.limbs

    @property
    def N(self):
        return self.poly.N

    @property
    def signature(self):
        return self.poly.signature


@dataclass(frozen=True)
class EvaluationKey:
    """An ordered-basis view of EVK rows, keyed by original digit ID."""

    ctx: object
    keyset: object
    kind: str
    galois_elt: int | None
    src: str
    dst: str
    basis: tuple[int, ...]
    active_digits: tuple[int, ...]
    rows: Mapping


def _scale_bits(scale):
    scale = float(scale)
    if not isfinite(scale) or scale <= 0:
        raise ValueError("expected a positive finite binary64 scale")
    return pack(">d", scale)


@lru_cache(maxsize=64)
def _cos_bounds(n, unit):
    """Outward integer bounds on unit*cos(pi*k/N), for 0 <= k <= N/2."""
    # Exact half-angle bounds, as in the CKKS test oracle. The interval
    # arithmetic is integer-only; no platform libm error enters the encoder.
    if n == 2:
        return ((unit, unit), (0, 0))
    prev = _cos_bounds(n // 2, unit)
    bounds = [(unit, unit)]
    for k in range(1, n // 2):
        if k % 2 == 0:
            bounds.append(prev[k // 2])
        else:
            if k <= n // 4:
                lo, hi = prev[k]
            else:
                lo, hi = prev[n // 2 - k]
                lo, hi = -hi, -lo
            bounds.append((isqrt(unit * (unit + lo) // 2),
                           1 + isqrt(unit * (unit + hi) // 2)))
    return tuple(bounds + [(0, 0)])


def encode_coeff(slots, scale, *, N=None):
    """Inverse canonical embedding, scaled and rounded once to even integers.

    The slot inputs are binary64 real/imaginary pairs; missing slots are zero
    if N is supplied. Exact ties are detected in the cyclotomic basis rather
    than guessed from a floating-point approximation.
    """
    values = tuple(map(complex, slots))
    n = 2 * len(values) if N is None else index(N)
    if n < 2 or n & (n - 1) or len(values) > n // 2:
        raise ValueError("encoding requires a power-of-two N >= 2 and at most N/2 slots")
    _scale_bits(scale)
    factor = Fraction(float(scale)) / n
    if any(not isfinite(z.real) or not isfinite(z.imag) for z in values):
        raise ValueError("encoding requires finite slot values")
    weights = [(Fraction(z.real) * factor, Fraction(z.imag) * factor) for z in values]
    den = max((w.denominator for pair in weights for w in pair), default=1)
    terms = [(pow(5, i, 2 * n), int(re * den), int(im * den))
             for i, (re, im) in enumerate(weights) if re or im]
    coeffs = []
    for j in range(n):
        # With z = exp(pi*i/N), the numerator is the sum of the slot and
        # conjugate-slot contributions, reduced in Q[z]/(z**N + 1).
        polynomial = [0] * n
        for e, re, im in terms:
            k = e * j
            for exponent, weight in ((-k, re), (k, re), (n // 2 - k, im), (n // 2 + k, -im)):
                sign, power = divmod(exponent % (2 * n), n)
                polynomial[power] += -weight if sign else weight
        # The numerator is real, so opposite powers pair up. The cyclotomic
        # basis is independent over Q, hence a surviving pair rules out a tie.
        pairs = [(k, 2 * polynomial[k]) for k in range(1, n // 2) if polynomial[k]]
        if not pairs:
            coeffs.append(round(Fraction(polynomial[0], den)))
            continue
        unit = 1 << 80
        while True:
            bounds = _cos_bounds(n, unit)
            low = high = polynomial[0] * unit
            for k, weight in pairs:
                lo, hi = bounds[k]
                if weight < 0:
                    lo, hi = hi, lo
                low += weight * lo
                high += weight * hi
            lower, upper = (round(Fraction(x, unit * den)) for x in (low, high))
            if lower == upper:
                coeffs.append(lower)
                break
            unit *= unit
    return coeffs


@lru_cache(maxsize=32)
def _bit_reverse(n):
    width = n.bit_length() - 1
    return tuple(int(f"{i:0{width}b}"[::-1], 2) for i in range(n))


@lru_cache(maxsize=128)
def _psi(m, n):
    g = 2
    while pow(g, (m - 1) // 2, m) != m - 1:
        g += 1
    return pow(g, (m - 1) // (2 * n), m)


def _transform(poly, *, inverse):
    # Twist the coefficient vector and run an ordinary cyclic radix-2 DFT.
    # The butterfly reads bit-reversed input and produces natural order;
    # forward exposes bit-reversed NTT order, inverse detwists and divides by N.
    n = poly.N
    rev = _bit_reverse(n)
    rows = []
    for m, row in zip(poly.basis, poly.limbs):
        psi = _psi(m, n)
        if inverse:
            psi = pow(psi, -1, m)
            a = list(row)
        else:
            a = [row[j] * pow(psi, j, m) % m for j in rev]
        width = 2
        while width <= n:
            w_step = pow(psi, 2 * n // width, m)
            half = width // 2
            for start in range(0, n, width):
                w = 1
                for j in range(start, start + half):
                    k = j + half
                    u, v = a[j], a[k] * w
                    a[j], a[k] = (u + v) % m, (u - v) % m
                    w = w * w_step % m
            width *= 2
        inv_n = pow(n, -1, m) if inverse else None
        rows.append(tuple(x * inv_n * pow(psi, j, m) % m for j, x in enumerate(a))
                    if inverse else tuple(a[j] for j in rev))
    return replace(poly, limbs=tuple(rows), domain="coeff" if inverse else "ntt")


def _project(poly, basis):
    rows = dict(zip(poly.basis, poly.limbs))
    return replace(poly, basis=basis, limbs=tuple(rows[m] for m in basis))


def _from_coeffs(coeffs, basis, ctx):
    return Poly(basis, tuple(tuple(c % m for c in coeffs) for m in basis), "coeff", ctx)


@lru_cache(maxsize=128)
def _crt_weights(basis):
    modulus = prod(basis)
    weights = tuple((modulus // m) * pow(modulus // m, -1, m) for m in basis)
    return modulus, weights


def _centered_crt(poly, basis):
    if not basis:
        return (0,) * poly.N
    modulus, weights = _crt_weights(basis)
    rows = _project(poly, basis).limbs
    half = modulus // 2
    return tuple((sum(x * w for x, w in zip(column, weights)) + half) % modulus - half
                 for column in zip(*rows))


def _centered_divide(poly, dst, dropped):
    """Divide by the product of the dropped limbs, rounding once in Z."""
    t = _centered_crt(poly, dropped)
    d = prod(dropped)
    rows = []
    for m, row in zip(dst, _project(poly, dst).limbs):
        inv = pow(d, -1, m)
        rows.append(tuple((x - r) * inv % m for x, r in zip(row, t)))
    return replace(poly, basis=dst, limbs=tuple(rows))


def _automorphism(poly, g):
    n = poly.N
    rows = []
    if poly.domain == "ntt":
        rev = _bit_reverse(n)
        source = tuple(rev[((2 * j + 1) * g % (2 * n)) // 2] for j in rev)
        rows = [tuple(row[j] for j in source) for row in poly.limbs]
    else:
        target = tuple(divmod(i * g % (2 * n), n) for i in range(n))
        for m, row in zip(poly.basis, poly.limbs):
            out = [0] * n
            for (sign, j), x in zip(target, row):
                out[j] = -x % m if sign else x
            rows.append(tuple(out))
    return replace(poly, limbs=tuple(rows))


def _madd(a, b, c):
    return a * b + c


_POINTWISE = {"poly_add": add, "poly_sub": sub, "poly_neg": neg, "poly_mul": mul, "poly_madd": _madd}


def _pointwise(fn, *polys):
    a = polys[0]
    return replace(a, limbs=tuple(tuple(fn(*xs) % m for xs in zip(*rows))
                                  for m, rows in zip(a.basis, zip(*(p.limbs for p in polys)))))


# Tensors are immutable, flattened in row-major order inside the evaluator.
# Interleaved complex entries denote one complex slot each, not two real slots.
_FORMATS = {
    "f16": "e", "f32": "f", "f64": "d", "complex<f32>": "ff", "complex<f64>": "dd",
    # Interpret signless accumulation words as unsigned, as in ncclSum.
    "i32": "I", "i64": "Q", "si32": "i", "si64": "q", "ui32": "I", "ui64": "Q",
}


def _tensor_struct(dtype):
    try:
        return Struct("<" + _FORMATS[dtype])
    except KeyError:
        raise ValueError(f"unsupported tensor dtype {dtype!r}") from None


def _unpack_tensor(data, shape, fmt):
    if len(data) != prod(shape) * fmt.size:
        raise ValueError("tensor payload byte length does not match type")
    return tuple(x[0] if len(x) == 1 else complex(*x) for x in fmt.iter_unpack(data))


def _flatten(value, shape):
    if not shape:
        return (value,)
    values = tuple(value)
    if len(values) == prod(shape) and all(not hasattr(x, "__iter__") for x in values):
        return values
    if len(values) != shape[0]:
        raise ValueError("tensor input shape mismatch")
    if len(shape) == 1:
        return values
    return tuple(x for row in values for x in _flatten(row, shape[1:]))


def _tensor(value, ty):
    shape, fmt = tuple(ty.shape), _tensor_struct(ty.dtype)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return _unpack_tensor(bytes(value), shape, fmt)
    values = _flatten(value, shape)
    if fmt.format in ("<ff", "<dd"):
        values = (complex(x) for x in values)
        return tuple(complex(*fmt.unpack(fmt.pack(x.real, x.imag))) for x in values)
    convert = float if fmt.format in ("<e", "<f", "<d") else index
    return tuple(fmt.unpack(fmt.pack(convert(x)))[0] for x in values)


def _context_math(ctx):
    return (ctx.N, tuple(ctx.working_prime_universe), tuple(ctx.ordered_P),
            tuple(map(tuple, ctx.basis_at_level)), tuple(map(tuple, ctx.digit_partition)))


class Evaluator:
    """Execute the result of Gate 1B (use :func:`evaluate_artifact` for a path).

    Inputs are either positional or mapped by argument SSA ID. Results are
    always a tuple in program return order. Tensors may be row-major sequences
    (flat or nested) or little-endian bytes. RNS inputs are structurally typed;
    CTs use ``components, scale, keyset``, and EVKs use ``ctx, keyset, kind,
    galois_elt, src, dst, rows`` with rows indexed by original digit ID. All
    values sharing an IR keyset symbol must have the same runtime keyset.

    ``evks`` maps the artifact's key names to runtime EVKs. A research provider
    is a Python callable ``provider(operands, params)`` returning a tuple of
    results (or the sole result itself). Register it under ``(callee, digest)``,
    or under ``callee`` with a matching ``contract_sha256`` on the callable.
    """

    def __init__(self, verified, *, evks=None, providers=None, allow_research=False):
        self.program = verified.program
        self.context = verified.context
        self.interface = verified.interface
        self.root = Path(verified.root)
        self.evks = {} if evks is None else evks
        self.providers = {} if providers is None else providers
        self.allow_research = allow_research

    def evaluate(self, inputs):
        return _Execution(self).run(inputs)


class _Execution:
    def __init__(self, evaluator):
        self.evaluator = evaluator
        self.ctx = evaluator.context
        self.math = _context_math(self.ctx)
        self.keysets = {}
        self.external_ctx = self.ctx

    def _check_context(self, ctx):
        if ctx is not self.ctx and _context_math(ctx) != self.math:
            raise ValueError("runtime value has a different mathematical context")

    def _bind(self, symbol, keyset, ctx):
        self._check_context(ctx)
        bound, _ = self.keysets.setdefault(symbol, (keyset, ctx))
        if bound != keyset:
            raise ValueError(f"runtime keyset mismatch for {symbol!r}")
        if self.external_ctx is self.ctx:
            self.external_ctx = ctx

    def _poly(self, value, basis, domain):
        self._check_context(value.ctx)
        if tuple(value.basis) != basis or value.domain != domain:
            raise ValueError(f"expected polynomial on {basis!r} in {domain} domain")
        rows = tuple(tuple(map(index, row)) for row in value.limbs)
        if len(rows) != len(basis) or any(len(row) != self.ctx.N or any(not 0 <= x < m for x in row)
                                          for m, row in zip(basis, rows)):
            raise ValueError("expected N canonical residues for each limb")
        return Poly(basis, rows, domain, self.ctx)

    def _evk(self, value, ty):
        self._bind(ty.keyset, value.keyset, value.ctx)
        if (value.kind, value.galois_elt, value.src, value.dst) != (ty.kind, ty.galois_elt, ty.src, ty.dst):
            raise ValueError("evaluation key kind, Galois element or direction mismatch")
        basis, ids = tuple(ty.basis), tuple(ty.active_digits)
        extended = tuple(self.ctx.working_prime_universe) + tuple(self.ctx.ordered_P)
        if tuple(getattr(value, "basis", basis)) not in (basis, extended):
            raise ValueError("evaluation key has an incompatible ordered basis")
        rows = {}
        for digit in ids:
            try:
                b, a = value.rows[digit]
            except (IndexError, KeyError):
                raise ValueError(f"evaluation key missing digit {digit}") from None
            parts = []
            for part in (b, a):
                part_basis = tuple(part.basis)
                if part_basis not in (basis, extended):
                    raise ValueError("evaluation key row has an incompatible ordered basis")
                parts.append(_project(self._poly(part, part_basis, "ntt"), basis))
            rows[digit] = tuple(parts)
        return EvaluationKey(self.ctx, value.keyset, ty.kind, ty.galois_elt, ty.src, ty.dst,
                             basis, ids, MappingProxyType(rows))

    def _normalize(self, value, ty):
        try:
            if isinstance(ty, RnsCT):
                components = tuple(value.components)
                if len(components) != ty.ncomp:
                    raise ValueError("ciphertext component count mismatch")
                self._bind(ty.keyset, value.keyset, getattr(value, "ctx", components[0].ctx))
                basis = tuple(ty.basis)
                if (tuple(getattr(value, "basis", basis)) != basis
                        or getattr(value, "domain", ty.domain) != ty.domain):
                    raise ValueError("ciphertext basis or domain mismatch")
                if _scale_bits(value.scale) != _scale_bits(ty.scale):
                    raise ValueError("ciphertext scale must match bit-for-bit")
                return Ciphertext(tuple(self._poly(p, basis, ty.domain) for p in components),
                                  float(ty.scale), value.keyset)
            if isinstance(ty, RnsPT):
                if _scale_bits(value.scale) != _scale_bits(ty.scale):
                    raise ValueError("plaintext scale must match bit-for-bit")
                poly = self._poly(getattr(value, "poly", value), tuple(ty.basis), ty.domain)
                return Plaintext(poly, float(ty.scale))
            if isinstance(ty, RnsPoly):
                return self._poly(value, tuple(ty.basis), ty.domain)
            if isinstance(ty, RnsEVK):
                return self._evk(value, ty)
            if isinstance(ty, Tensor):
                return _tensor(value, ty)
        except AttributeError as exc:
            raise ValueError(f"runtime value does not implement {type(ty).__name__}: {exc}") from exc
        raise ValueError(f"unsupported runtime type {ty!r}")

    def _export(self, value, ty):
        # Preserve the caller's context class as well as its actual keyset,
        # so structural consumers (including the oracle's decrypt) can use
        # a returned ciphertext without importing this module's IR types.
        if isinstance(ty, RnsCT):
            _, ctx = self.keysets[ty.keyset]
            return replace(value, components=tuple(replace(p, ctx=ctx) for p in value.components))
        if isinstance(ty, RnsEVK):
            _, ctx = self.keysets[ty.keyset]
            rows = {j: tuple(replace(p, ctx=ctx) for p in row) for j, row in value.rows.items()}
            return replace(value, ctx=ctx, rows=MappingProxyType(rows))
        if isinstance(ty, RnsPT):
            return replace(value, poly=replace(value.poly, ctx=self.external_ctx))
        if isinstance(ty, RnsPoly):
            return replace(value, ctx=self.external_ctx)
        return value

    def _blob(self, directory, attrs):
        digest = attrs["sha256"]
        data = (self.evaluator.root / directory / f"{digest}.bin").read_bytes()
        # The structural gate need not read payload contents. We already read
        # this payload to execute it, so check its actual content identity.
        if len(data) != attrs["byte_len"] or sha256(data).hexdigest() != digest:
            raise ValueError(f"{directory} payload length or SHA-256 mismatch: {digest}")
        return data

    def _opaque_call(self, op, args, operand_types):
        if not self.evaluator.allow_research:
            raise ValueError("rns.opaque_call requires research authorization")
        callee, digest = op.attrs["callee"], op.attrs["contract_sha256"]
        providers = self.evaluator.providers
        provider = providers.get((callee, digest))
        if provider is None:
            candidate = providers.get(callee)
            if getattr(candidate, "contract_sha256", None) == digest:
                provider = candidate
        if not callable(provider):
            raise ValueError(f"missing research provider for {callee!r} with contract {digest}")
        result = provider(tuple(self._export(value, ty) for value, ty in zip(args, operand_types)),
                          deepcopy(op.attrs.get("params", {})))
        if len(op.results) == 1 and not isinstance(result, (tuple, list)):
            result = (result,)
        if not isinstance(result, (tuple, list)) or len(result) != len(op.results):
            raise ValueError(f"research provider for {callee!r} returned the wrong number of results")
        return tuple(self._normalize(x, result.type) for x, result in zip(result, op.results))

    def _execute(self, op, args, operand_types):
        name = op.name.removeprefix("rns.")
        attrs = op.attrs
        ty = op.results[0].type if op.results else None
        if name in _POINTWISE:
            return (_pointwise(_POINTWISE[name], *args),)
        if name in ("ntt", "intt"):
            return (_transform(args[0], inverse=name == "intt"),)
        if name == "drop_limbs":
            return (_project(args[0], tuple(ty.basis)),)
        if name in ("rescale_basis", "rescale_last"):
            src, dst = args[0].basis, tuple(ty.basis)
            if not set(dst) <= set(src):
                raise ValueError("rational rescale with new limbs is not enabled")
            dropped = tuple(m for m in src if m not in dst)
            if len(dropped) not in (1, 2) or (name == "rescale_last" and dropped != src[-1:]):
                raise ValueError(f"unsupported {name} basis transition")
            return (_centered_divide(args[0], dst, dropped),)
        if name == "mod_raise":
            coeffs = _centered_crt(args[0], args[0].basis)
            return (_from_coeffs(coeffs, tuple(ty.basis), self.ctx),)
        if name == "mod_up":
            digit = self.ctx.active_digits(args[0].basis)[attrs["digit_idx"]]
            coeffs = _centered_crt(args[0], tuple(digit))
            return (_from_coeffs(coeffs, tuple(ty.basis), self.ctx),)
        if name == "key_switch_inner":
            evk = args[-1]
            basis = tuple(ty.basis)
            zero = Poly(basis, ((0,) * self.ctx.N,) * len(basis), "ntt", self.ctx)
            u0 = u1 = zero
            for j, digit in zip(attrs["active_digit_ids"], args[:-1], strict=True):
                b, a = evk.rows[j]
                u0, u1 = _pointwise(_madd, digit, b, u0), _pointwise(_madd, digit, a, u1)
            return u0, u1
        if name == "mod_down":
            return (_centered_divide(args[0], tuple(ty.basis), tuple(self.ctx.ordered_P)),)
        if name == "automorphism":
            return (_automorphism(args[0], attrs["galois_elt"]),)
        if name == "mod_reduce":
            basis, n = tuple(ty.basis), self.ctx.N
            flat = args[0]
            if len(flat) != n * len(basis) or any(x < 0 for x in flat):
                raise ValueError("mod_reduce expects a nonnegative limb-major accumulator")
            rows = tuple(tuple(index(x) % m for x in flat[i * n:(i + 1) * n])
                         for i, m in enumerate(basis))
            return (Poly(basis, rows, ty.domain, self.ctx),)
        if name == "ct_pack":
            keyset, _ = self.keysets.setdefault(ty.keyset, (ty.keyset, self.external_ctx))
            return (Ciphertext(args, float(ty.scale), keyset),)
        if name == "ct_unpack":
            return args[0].components
        if name == "pt_unpack":
            return (args[0].poly,)
        if name == "raw_ref":
            data = self._blob("raw_blobs", attrs)
            return (_unpack_tensor(data, tuple(ty.shape), _tensor_struct(ty.dtype)),)
        if name == "encode_ckks":
            coeffs = encode_coeff(args[0], ty.scale, N=self.ctx.N)
            poly = _from_coeffs(coeffs, tuple(ty.basis), self.ctx)
            return (Plaintext(_transform(poly, inverse=False), float(ty.scale)),)
        if name == "pt_ref":
            data = self._blob("pt_blobs", attrs)
            basis, n = tuple(ty.basis), self.ctx.N
            # External PTs are canonical little-endian residues, in IR basis
            # and domain order. Byte length disambiguates 32- and 64-bit words.
            count = len(basis) * n
            if len(data) not in (4 * count, 8 * count):
                raise ValueError("pre-encoded plaintext has an incompatible byte length")
            flat = _unpack_tensor(data, (count,), Struct("<I" if len(data) == 4 * count else "<Q"))
            poly = Poly(basis, tuple(flat[i:i + n] for i in range(0, count, n)), ty.domain, self.ctx)
            return (Plaintext(self._poly(poly, basis, ty.domain), float(ty.scale)),)
        if name == "opaque_call":
            return self._opaque_call(op, args, operand_types)
        raise ValueError(f"unsupported evaluator op {op.name!r}")

    def run(self, inputs):
        program = self.evaluator.program
        names = tuple(arg.id for arg in program.args)
        if isinstance(inputs, Mapping):
            if set(inputs) != set(names):
                raise ValueError("input SSA IDs do not match program arguments")
            inputs = tuple(inputs[name] for name in names)
        else:
            inputs = tuple(inputs)
        if len(inputs) != len(names):
            raise ValueError("input count does not match program arguments")
        env = {arg: self._normalize(value, arg.type) for arg, value in zip(program.args, inputs)}
        # Bind EVK identities before executing any pack or provider, independent
        # of where the EVK reference happens to occur in the SSA graph.
        for op in program.ops:
            if op.name == "rns.evk_ref":
                name = op.attrs["key_name"]
                try:
                    key = self.evaluator.evks[name]
                except KeyError:
                    raise ValueError(f"missing evaluation key {name!r}") from None
                result, = op.results
                env[result] = self._normalize(key, result.type)
        for op in program.ops:
            if op.name != "rns.evk_ref":
                args = tuple(env[x] for x in op.operands)
                results = self._execute(op, args, tuple(x.type for x in op.operands))
                env.update(zip(op.results, results, strict=True))
        return tuple(self._export(env[value], value.type) for value in program.returns)


def evaluate_artifact(root, inputs, *, evks=None, providers=None, allow_research=False):
    """Reload through Gate 1B, then execute in Python (see :class:`Evaluator`)."""
    from .passes import verify_rns_artifact

    verified = verify_rns_artifact(root, allow_research=allow_research)
    return Evaluator(verified, evks=evks, providers=providers, allow_research=allow_research).evaluate(inputs)
