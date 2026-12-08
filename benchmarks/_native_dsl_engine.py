"""Trace the leveled B1–B3 model callables directly into the native CKKS DSL."""
from hashlib import sha256
from operator import index
from time import perf_counter

import numpy as np

from hefra.dsl.native import fhe, fhe_func
from hefra.stage1._native_data import _is_prime
from hefra.stage1.native import CryptoContext, Profile, compile_stage1

from .resnet20_staged.poly_act import eval_poly


class NativeDslEngine:
    """One engine per trace: neither raw SSA handles nor counts cross traces."""

    def __init__(self, slots):
        self.slots = slots
        self.rotation_count = self.plaintext_count = 0
        self.rotation_steps = set()
        self._raw_cache = {}

    add = align_add = staticmethod(fhe.add)
    sub = staticmethod(fhe.sub)
    rescale = staticmethod(fhe.rescale_next)
    mod_drop = staticmethod(fhe.mod_drop)

    def mul(self, a, b):
        return fhe.relin(fhe.mul(a, b))

    def square(self, a):
        return fhe.relin(fhe.square(a))

    def _raw_const(self, vec):
        a = np.asarray(vec, dtype='<f8')
        if a.shape != (self.slots,):
            raise ValueError(f'expected a vector of {self.slots} slots, got {a.shape}')
        data = a.tobytes(order='C')
        digest = sha256(data).hexdigest()
        if digest not in self._raw_cache:
            self._raw_cache[digest] = fhe.const_raw(f'pt_{digest[:16]}', data=data, shape=a.shape)
        return self._raw_cache[digest]

    def mul_plain(self, a, vec):
        self.plaintext_count += 1
        return fhe.mul_plain(a, self._raw_const(vec))

    def add_plain(self, a, vec):
        self.plaintext_count += 1
        return fhe.add_plain(a, self._raw_const(vec))

    def rotate(self, a, step):
        half = self.slots // 2
        step = (index(step) + half) % self.slots - half
        if not step:
            raise ValueError('identity rotation does not require an EVK')
        self.rotation_count += 1
        self.rotation_steps.add(step)
        return fhe.rotate(a, step)

    def poly_act(self, a, coeffs):
        return eval_poly(self, a, coeffs)


def _ntt_primes(N, bits, count):
    """Take distinct primes of exactly `bits` bits, largest first."""
    primes = []
    for q in range((1 << bits) - 2*N + 1, 1 << (bits-1), -2*N):
        if len(primes) == count:
            break
        if _is_prime(q):
            primes.append(q)
    if len(primes) != count:
        raise ValueError(f'insufficient {bits}-bit NTT primes for N={N}')
    return tuple(primes)


def make_benchmark_context(N, depth, catalog='single', *, security_profile=None):
    """Build nested prefix bases and a fixed digit partition; audit Q ∪ P."""
    if type(N) is not int or N < 2 or N & (N-1):
        raise ValueError('N must be a power of two >= 2')
    if type(depth) is not int or depth < 0:
        raise ValueError('depth must be a nonnegative integer')
    if catalog == 'single':
        large = _ntt_primes(N, 55, 3)
        base, p = large[:1], large[1:]
        q = _ntt_primes(N, 45, depth)
        drop, scale_bits = 1, 45
    elif catalog == 'dual':
        working = _ntt_primes(N, 27, 3 + 2*depth)
        base, q = working[:3], working[3:]
        p = _ntt_primes(N, 29, 4)
        drop, scale_bits = 2, 54
    else:
        raise ValueError(f'unknown benchmark catalog {catalog!r}')
    if security_profile is None:
        security_profile = '128-bit-ternary' if N >= 1024 else 'test-only-ternary'
    levels = tuple(base + q[:drop*i] for i in range(depth + 1))
    digits = (base,) + tuple(q[i:i+2*drop] for i in range(0, len(q), 2*drop))
    ctx = CryptoContext(N, base + q, p, levels, digits, catalog, security_profile)
    ctx.security_check()
    return ctx, Profile(bottom_scale=float(2**scale_bits), drift_band=2.0)


def trace_benchmark_callable(fn, slots, *, name='benchmark', input_bound=2.0):
    """Return an FheFunction and stats populated on each invocation of its trace()."""
    if type(slots) is not int or slots < 1 or slots & (slots-1):
        raise ValueError('slots must be a positive power of two')
    stats = {}

    @fhe_func(scheme='ckks', logN=slots.bit_length(), input_bounds={'x': (-input_bound, input_bound)})
    def model(x: fhe.Ciphertext):
        engine = NativeDslEngine(slots)
        results = fn(engine, x)
        stats.update(rotation_count=engine.rotation_count, plaintext_count=engine.plaintext_count,
                     rotation_steps=engine.rotation_steps, unique_raw_blobs=len(engine._raw_cache))
        return results

    model.__name__ = name
    return model, stats


def compile_benchmark_stage1(fn, out_dir, *, slots, depth, catalog='single', name='benchmark',
                             input_bound=2.0, cache_dir=None):
    start = perf_counter()
    ctx, profile = make_benchmark_context(2*slots, depth, catalog)
    model, stats = trace_benchmark_callable(fn, slots, name=name, input_bound=input_bound)
    artifact = compile_stage1(model, out_dir, context=ctx, profile=profile, cache_dir=cache_dir)
    stats['compile_s'] = perf_counter() - start
    return artifact, ctx, profile, stats
