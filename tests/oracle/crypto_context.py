"""Mathematical context and binary64 conventions, independent of the backend."""

import json
import math
import struct
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def positive_scale(scale) -> float:
    scale = float(scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be a positive finite binary64")
    return scale


def scale_bits(scale) -> str:
    return struct.pack(">d", positive_scale(scale)).hex()


def rn64_div_ints(num: int, den: int) -> float:
    # CPython int true division rounds the exact quotient, not each operand.
    try:
        return num / den
    except OverflowError:
        return math.inf if (num < 0) == (den < 0) else -math.inf


def check_degree(n: int):
    if n < 2 or n & (n - 1):
        raise ValueError("N must be a power of two >= 2")


def _is_prime(m: int) -> bool:
    """Deterministic Miller–Rabin for m < 2**64."""
    d = m - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for base in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if base % m == 0:
            continue
        x = pow(base, d, m)
        if x != 1 and all(pow(x, 1 << r, m) != m - 1 for r in range(s)):
            return False
    return True


@dataclass(frozen=True)
class CryptoContext:
    """Prime values serve as stable IDs; storage width is not part of the context."""

    N: int
    working_prime_universe: tuple[int, ...]
    ordered_P: tuple[int, ...]
    basis_at_level: tuple[tuple[int, ...], ...]
    digit_partition: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        check_degree(self.N)
        for field in ("working_prime_universe", "ordered_P"):
            object.__setattr__(self, field, tuple(getattr(self, field)))
        for field in ("basis_at_level", "digit_partition"):
            object.__setattr__(self, field, tuple(map(tuple, getattr(self, field))))
        primes = self.extended_basis
        if len(set(primes)) != len(primes) or any(
            not (2 < m < 2**60 and m % (2 * self.N) == 1 and _is_prime(m)) for m in primes
        ):
            raise ValueError("expected distinct primes < 2**60 congruent to 1 modulo 2N")
        levels, digits = self.basis_at_level, self.digit_partition
        universe = set(self.working_prime_universe)
        if (not levels or not 1 <= len(levels[0]) <= 3 or
                any(not b or len(b) != len(set(b)) for b in levels) or
                set().union(*levels) != universe or len(set(levels)) != len(levels)):
            raise ValueError("invalid basis_at_level")
        flat = tuple(m for digit in digits for m in digit)
        if any(not digit for digit in digits) or len(flat) != len(universe) or set(flat) != universe:
            raise ValueError("digits must partition the working prime universe")

    @property
    def extended_basis(self):
        return self.working_prime_universe + self.ordered_P

    def active_digits(self, basis):
        active = set(basis)
        return {j: intersection for j, digit in enumerate(self.digit_partition)
                if (intersection := tuple(m for m in digit if m in active))}

    def to_dict(self):
        return {
            "scheme": "CKKS", "ring": {"N": self.N, "polynomial": "X^N+1"},
            "working_prime_universe": self.working_prime_universe, "ordered_P": self.ordered_P,
            "basis_at_level": self.basis_at_level, "digit_partition": self.digit_partition,
            "ntt_convention": "least-quadratic-nonresidue/negacyclic/bit-reversed",
            "arith_convention": "canonical", "slot_map": "pow5", "rotation_order": "switch-first",
            "encoder_convention": "canonical-embedding/binary64/nearest-even/RN64-v1",
            "ks_gadget": "hybrid-crt-idempotent", "security_profile": "test-only-ternary",
            "default_input_bound": 1,
        }

    @cached_property
    def context_id(self) -> str:
        return sha256(canonical_json(self.to_dict())).hexdigest()
