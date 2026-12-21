"""Offline full-slot bootstrap PTs, using the installed CPU RNS runtime."""
from collections import OrderedDict
import ctypes as ct
from itertools import groupby, islice
from math import prod
from numbers import Complex
from operator import index
from threading import Lock
from types import SimpleNamespace

import numpy as np

from .._native.ffi import _Handle, _P, _U32, _U64, _runtime
from ._native_data import Stage1Error, positive, require


# HefraBindingFormat, HefraRnsOp and HefraStatusCode (runtime ABI v1).
_CANONICAL_U64_LE = 2
_COEFF_TO_NTT = 15
_ONLINE_ENCODE = 16
_OUT_OF_MEMORY = 2
_UNSUPPORTED = 6


class _Call(ct.Structure):
    # HefraRnsCall v1 (hefra_rt/rns_kernels.h).
    _fields_ = [(k, _U32) for k in ('abi', 'size', 'op', 'arg', 'count')] + [
        (k, ct.c_void_p) for k in ('indices', 'a', 'b', 'c', 'out', 'out1')] + [('scale', ct.c_double)]


def _bindings():
    if ct.sizeof(_Call) != 80 or _Call.indices.offset != 24:
        raise RuntimeError('unsupported CPU RNS encoder ABI')
    lib = _runtime()  # checks runtime ABI and little-endian host
    # [] creates private function objects. Do not change the ctypes prototypes
    # on the shared library used by the Stage 2 coefficient encoder.
    create, run, destroy = (lib['hefra_rns_' + k] for k in ('create', 'cpu', 'destroy'))
    create.argtypes, create.restype = [_U32, _U32, _P(_U64), _U32, _P(_Handle)], ct.c_int
    run.argtypes, run.restype = [_Handle, _P(_Call)], ct.c_int
    destroy.argtypes, destroy.restype = [_Handle], None
    return create, run, destroy


def _slot(value):
    require(isinstance(value, Complex) and not isinstance(value, bool), 'invalid CKKS slot')
    return complex(value)


def _components(values, count):
    """Take a bounded snapshot, including from strided arrays or single-pass iterators."""
    try:
        if isinstance(values, Complex):
            z = _slot(values)
            re, im = np.full(count, z.real), np.full(count, z.imag)
        else:
            if isinstance(values, np.ndarray) and values.dtype.kind in 'ifuc':
                slots = np.asarray(values)
            else:
                require(not isinstance(values, (str, bytes, bytearray)), 'expected numeric CKKS slots')
                slots = np.fromiter(map(_slot, islice(values, count+1)), dtype=np.complex128)
            require(slots.shape == (count,), f'expected exactly {count} CKKS slots')
            re = np.array(slots.real, dtype=np.float64, copy=True)
            im = np.array(slots.imag, dtype=np.float64, copy=True)
    except (TypeError, OverflowError) as exc:
        raise Stage1Error('invalid CKKS slots') from exc
    require(np.isfinite(re).all() and np.isfinite(im).all(), 'expected finite CKKS slots')
    return re, im


class WideEncoder:
    """Context-managed, bounded cache of CPU plans, never of encoded PTs.

    Each Q34 plan at N=65536 holds 34 MiB of NTT tables plus the FFT roots
    and permutation. Keep the last two ordered bases, not the entire ladder.
    """
    def __init__(self, ctx):
        self._n, self._levels = ctx.N, ctx.basis_at_level
        self._p = ctx.ordered_P
        require(type(self._n) is int and 2 <= self._n <= 65536 and not self._n & (self._n-1),
                'invalid wide bootstrap ring degree')
        self._create, self._run, self._destroy = _bindings()
        self._plans = None
        self._lock = Lock()  # ctypes releases the GIL; destruction must not race a call

    def __enter__(self):
        with self._lock:
            require(self._plans is None, 'wide encoder already open')
            self._plans = OrderedDict()
        return self

    def __exit__(self, *exc):
        with self._lock:
            for handle in self._plans.values():
                self._destroy(handle)
            self._plans = None

    def _plan(self, primes):
        plans = self._plans
        require(plans is not None, 'wide encoder must be used in a with block')
        if primes in plans:
            plans.move_to_end(primes)
            return plans[primes]
        if len(plans) == 2:
            self._destroy(plans.popitem(last=False)[1])
        handle = _Handle()
        basis = (_U64 * len(primes))(*primes)
        rc = self._create(self._n, len(primes), basis, _CANONICAL_U64_LE, ct.byref(handle))
        if rc == _OUT_OF_MEMORY:
            raise MemoryError('cannot allocate CPU RNS tables')
        require(not rc and handle, f'cannot initialize CPU RNS encoder ({rc})')
        plans[primes] = handle
        return handle

    def encode(self, primes, scale, values) -> bytes:
        """Replicate a scalar or encode exactly N/2 pow5 slots to [limb][N] LE u64 NTT."""
        try:
            primes = tuple(map(index, primes))
        except TypeError as exc:
            raise Stage1Error('invalid bootstrap plaintext basis') from exc
        require(0 < len(primes) < 2**32 and all(2 < q < 2**60 for q in primes) and primes in self._levels,
                'expected an ordered working basis at a catalog level')
        return self._encode(primes, scale, values)

    def _encode_qp(self, scale, values, working_level):
        """Internal only: use ONE certified signed polynomial for Q and P.

        Check every NTT row independently from the returned i64 coefficients.
        Never accept an arbitrary Q plaintext as a joint centered lift.
        """
        require(type(working_level) is int and 0 <= working_level < len(self._levels), 'invalid QP working level')
        q = self._levels[working_level]
        require(self._p and prod(q) >= 1 << 64, 'insufficient QP plaintext capacity')
        return self._encode(q + self._p, scale, values, joint=True)

    def _encode(self, primes, scale, values, *, joint=False, coefficients=False, replay=False):
        scale = positive(float(scale) if isinstance(scale, (np.integer, np.floating)) else scale)
        re, im = _components(values, self._n//2)
        # ONLINE_ENCODE certifies nearest-even rounding of the exact binary64
        # embedding, including DC and N/2 ties. A float max(abs(z))*scale
        # test would wrongly reject cancellations, INT64_MIN and near-boundary
        # products. Only request the signed coefficients if i64 alone does
        # not already imply the Stage 1 centered-capacity check.
        modulus = prod(primes)
        coeff = np.empty(self._n, dtype=np.int64) if coefficients or joint or replay or modulus < 1 << 64 else None
        out = np.empty((len(primes), self._n), dtype=np.uint64)
        call = _Call(abi=1, size=ct.sizeof(_Call), op=_ONLINE_ENCODE, scale=scale,
                     a=re.ctypes.data, b=im.ctypes.data, out=out.ctypes.data,
                     out1=None if coeff is None else coeff.ctypes.data)
        with self._lock:
            rc = self._run(self._plan(primes), ct.byref(call))
        if rc == _OUT_OF_MEMORY:
            raise MemoryError('cannot allocate CPU RNS encoding scratch')
        if rc == _UNSUPPORTED:
            raise Stage1Error('cannot certify CKKS rounding to signed i64')
        require(not rc, f'CPU ONLINE_ENCODE failed ({rc}); expected representable signed i64 coefficients')
        if coefficients:
            return coeff.tobytes()
        if coeff is not None:
            # Widen to Python int before negation (abs(INT64_MIN) overflows).
            require(2*max(int(coeff.max()), -int(coeff.min())) < modulus,
                    'bootstrap plaintext exceeds centered capacity')
        if joint:
            # Each approved five-butterfly layer has gain at most one.
            # A factor two covers binary64 twiddle and rounding error.
            require(max(int(coeff.max()), -int(coeff.min())) <= 2*scale, 'QP PT coefficient bound')
        if joint or replay:
            replay = np.empty_like(out)
            call = _Call(abi=1, size=ct.sizeof(_Call), op=_COEFF_TO_NTT,
                         a=coeff.ctypes.data, out=replay.ctypes.data)
            with self._lock:
                rc = self._run(self._plan(primes), ct.byref(call))
            require(not rc and np.array_equal(out, replay), 'not a single bounded QP PT')
        return out.tobytes()


def reference_encodings(tasks, read):
    """Serial oracle for shadow mode; never used by native workers."""
    from ._native_s2c_first import _constant
    for (n, q, p), group in groupby(tasks, key=lambda t: (t.n, t.q, t.p)):
        # The caller authorized these ordered bases; reuse the original
        # public Q and joint QP paths at the single selected level.
        with WideEncoder(SimpleNamespace(N=n, basis_at_level=(q,), ordered_P=p)) as encoder:
            for t in group:
                raw = read(t.data)
                primes = t.q + t.p
                if t.kind == 'scalar':
                    z = complex(np.frombuffer(raw, dtype='<c16')[0])
                    require(np.isfinite(z), 'expected finite CKKS slots')
                    data = _constant(primes, n, t.scale, z)
                elif t.kind == 'coeff':
                    slots = np.frombuffer(raw.ljust(n*4, b'\0'), dtype='<f8')
                    yield encoder._encode(primes, t.scale, slots, coefficients=True)
                    continue
                else:
                    slots = np.frombuffer(raw, dtype='<c16' if t.complex_slots else '<f8')
                    if p:
                        data = encoder._encode_qp(t.scale, slots, 0)
                    elif t.replay:
                        data = encoder._encode(q, t.scale, slots, replay=True)
                    else:
                        data = encoder.encode(q, t.scale, slots)
                rows = np.frombuffer(data, dtype='<u8').reshape(len(primes), n)
                require(all(int(row.max()) < q for row, q in zip(rows, primes, strict=True)),
                        'noncanonical NTT residue')
                yield data if t.word_bytes == 8 else rows.astype('<u4').tobytes()
