"""Native, deterministic CKKS fixtures for the B1/B2/B3 benchmarks.

The seeded ternary keys and RLWE samples are for measurement, not security.
The driver may decrypt benchmark data; evaluator ops never migrate ciphertexts
to the host except for the explicit staged transport.
An engine is single-flight (independent limb kernels run on worker threads).
"""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait
import ctypes as C
from ctypes.util import find_library
from dataclasses import dataclass, replace
from enum import IntEnum
from fractions import Fraction
from functools import cache
from math import isfinite, isqrt, prod
from operator import index
import os
from pathlib import Path
from struct import pack
from time import perf_counter

import numpy as np


BACKENDS = ("cpu", "cuda", "cuda_multi_p2p", "cuda_multi_staged")
_LIBRARY = "libhefra_runtime.so"


def default_catalog_for_backend(backend: str) -> str:
    """Default to 64-bit single primes on CPU and 32-bit Route B dual primes on GPU."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}")
    return "single" if backend == "cpu" else "dual"


def runtime_library_candidates():
    """Local build discovery, with no dependency on build tooling."""
    root = Path(__file__).resolve().parents[1]
    for directory, pattern in ((root / "build", f"rt_*/{_LIBRARY}"),
                               (Path("/tmp/hfcm"), f"*/{_LIBRARY}")):
        yield from sorted(directory.glob(pattern))


def find_runtime_library(lib_path=None):
    explicit = lib_path if lib_path is not None else os.environ.get("HEFRA_RUNTIME_LIB")
    if explicit is not None:
        return str(Path(explicit).expanduser().resolve(strict=True))
    return str(next(runtime_library_candidates(), find_library("hefra_runtime") or _LIBRARY))


def _degree(n):
    n = index(n)
    if not 2 <= n <= 65536 or n & (n - 1):
        raise ValueError("N must be a power of two in [2, 65536]")
    return n


def _scale(value):
    value = float(value)
    if not isfinite(value) or value <= 0:
        raise ValueError("expected a positive finite binary64 scale")
    return value


def _prime(q):
    # Deterministic Miller–Rabin on uint64; candidates are always odd and > 2.
    d = q - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % q:
            x = pow(a, d, q)
            if x != 1 and all(pow(x, 1 << j, q) != q - 1 for j in range(s)):
                return False
    return True


@dataclass(frozen=True)
class PrimeCatalog:
    N: int
    name: str
    basis_at_level: tuple[tuple[int, ...], ...]  # level zero is the bottom basis
    ordered_P: tuple[int, ...]
    digit_partition: tuple[tuple[int, ...], ...]

    @property
    def working_prime_universe(self):
        return self.basis_at_level[-1]

    @property
    def extended_basis(self):
        return self.working_prime_universe + self.ordered_P


@cache
def generate_prime_catalog(N, L, catalog="single", *, num_special=None):
    """Descending deterministic 1 mod 2N primes; each digit spans <=2 drops."""
    n, L = _degree(N), index(L)
    if L < 0 or catalog not in ("single", "dual"):
        raise ValueError("expected nonnegative depth and a single or dual catalog")
    dual = catalog == "dual"
    k = (5 if dual else 2) if num_special is None else index(num_special)
    if k < 1:
        raise ValueError("Hybrid KeySwitch requires at least one special prime")
    used = set()
    cursors = {}

    def take(bits, count, *, allow_short=False):
        step = 2 * n
        q = cursors.get(bits, (1 << bits) - step + 1)
        result = []
        while len(result) < count:
            if q < 1 << (bits - 1):
                if allow_short:
                    break
                raise ValueError(f"exhausted {bits}-bit NTT primes for N={n}")
            if q not in used and _prime(q):
                result.append(q)
                used.add(q)
            q -= step
        cursors[bits] = q
        return tuple(result)

    base = take(29, 3) if dual else take(50, 1)
    width = 2 if dual else 1
    p = take(29 if dual else 55, k)
    q = take(28 if dual else 45, width * L, allow_short=dual)
    if dual and len(q) < width * L:
        q += take(27, width * L - len(q), allow_short=True)
        q += take(29, width * L - len(q))
    return PrimeCatalog(n, catalog, tuple(base + q[:width*i] for i in range(L + 1)), p,
                        (base,) + tuple(q[i:i + 2*width] for i in range(0, len(q), 2*width)))


@cache
def _embedding(n):
    e = 1
    indices = []
    for _ in range(n // 2):
        indices.append(e // 2)
        e = 5 * e % (2 * n)
    # Compute angles in extended precision, not from the binary64 np.pi.
    twist = np.exp((1j * np.arccos(np.longdouble(-1)) / n) * np.arange(n, dtype=np.longdouble))
    return np.array(indices), twist


def _slots(slots, n):
    z = np.asarray(slots, dtype=np.complex128)
    if z.ndim != 1 or len(z) > n // 2 or not np.all(np.isfinite(z)):
        raise ValueError("expected at most N/2 finite slots")
    return np.pad(z, (0, n // 2 - len(z))) if len(z) != n // 2 else z


def _fold(j, n):
    j %= 2*n
    j = min(j, 2*n - j)
    return (-1, n - j) if j > n // 2 else (1, j)


@cache
def _cos_intervals(n, unit):
    if n == 2:
        return ((unit, unit), (0, 0))
    prev = _cos_intervals(n // 2, unit)
    out = [(unit, unit)]
    for j in range(1, n // 2):
        if j % 2:
            sign, k = _fold(j, n // 2)
            lo, hi = prev[k] if sign > 0 else (-prev[k][1], -prev[k][0])
            out.append((isqrt(unit * (unit + lo) // 2), isqrt(unit * (unit + hi) // 2) + 1))
        else:
            out.append(prev[j // 2])
    return tuple(out + [(0, 0)])


def _refine(z, scale, n, indices):
    """Rare ambiguous rounding cells: enclose only the requested coefficients."""
    weights = [Fraction(float(v)) * Fraction(scale) * 2 / n
               for v in np.ascontiguousarray(z).view(np.float64)]
    den = max(w.denominator for w in weights)
    weights = [int(w * den) for w in weights]
    exponents = (2 * _embedding(n)[0] + 1).tolist()
    for j in indices:
        j = int(j)
        terms = [0] * (n // 2 + 1)
        for i, e in enumerate(exponents):
            for k, w in ((e*j, weights[2*i]), (n//2 - e*j, weights[2*i + 1])):
                if w:
                    sign, k = _fold(k, n)
                    terms[k] += sign*w
        irrational = [(k, w) for k, w in enumerate(terms[1:-1], 1) if w]
        if not irrational:
            yield round(Fraction(terms[0], den))
            continue
        unit = 1 << 96
        while True:
            bounds = _cos_intervals(n, unit)
            lo = hi = terms[0] * unit
            for k, w in irrational:
                l, h = bounds[k] if w > 0 else bounds[k][::-1]
                lo, hi = lo + w*l, hi + w*h
            rounded = round(Fraction(lo, den*unit))
            if rounded == round(Fraction(hi, den*unit)):
                yield rounded
                break
            unit *= unit


def encode_coeff_fast(slots, scale, N, *, _certify=None):
    """FFT embedding with exact binary64 inputs and nearest-even rounding.

    Refine half-integer neighborhoods (including exact ties) rather than
    trusting np.rint on the FFT approximation. The usual path is O(N log N).
    """
    n, scale = _degree(N), _scale(scale)
    z = _slots(slots, n)
    if np.all(z == z[0]) and not z[0].imag:
        coeff = np.zeros(n, dtype=np.int64)
        coeff[0] = round(Fraction(float(z[0].real)) * Fraction(scale))
        return coeff
    idx, twist = _embedding(n)
    values = np.empty(n, dtype=np.clongdouble)
    values[idx], values[n - 1 - idx] = z, z.conj()
    # Keep the FFT inputs in range even on NumPy releases where np.fft
    # converts long double to double. The exponent adjustment is dyadic.
    _, exp = np.frexp(max(np.max(np.abs(values.real)), np.max(np.abs(values.imag))))
    if -500 <= exp <= 500:
        exp = 0  # common path already has ample exponent headroom
    else:
        np.ldexp(values.real, -exp, out=values.real)
        np.ldexp(values.imag, -exp, out=values.imag)
    freq = np.fft.fft(values)
    # Roundoff is additive per butterfly along each path; bound it by the
    # input l1 mean times O(log N) unit roundoffs, including untwist/scaling.
    eps = np.finfo(freq.real.dtype).eps
    norm = np.mean(np.abs(values.real) + np.abs(values.imag))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        adjusted_scale = np.ldexp(np.longdouble(scale), exp)
        error = (32 * n.bit_length() * eps) * norm * adjusted_scale
        approx = (freq * twist.conj()).real / n * adjusted_scale
        rounded = np.rint(approx)
        ambiguous = (0.5 - np.abs(approx - rounded) <= error) | ~np.isfinite(approx)
    bound = np.longdouble(2)**63
    if np.any(ambiguous) and _certify is not None:
        return _certify(z, scale)
    if np.any(((rounded < -bound) | (rounded >= bound)) & ~ambiguous):
        raise OverflowError("encoded coefficient outside int64")
    out = np.where(ambiguous, 0, rounded).astype(np.int64)
    pending = np.flatnonzero(ambiguous)
    if pending.size:
        out[pending] = np.fromiter(_refine(z, scale, n, pending), dtype=np.int64, count=pending.size)
    return out


def decode_coeff_fast(coeffs, scale, N):
    n, scale = _degree(N), _scale(scale)
    c = np.asarray(coeffs, dtype=np.longdouble)
    if c.shape != (n,):
        raise ValueError("expected N coefficients")
    idx, twist = _embedding(n)
    return (np.fft.ifft(c / scale * twist)[idx] * n).astype(np.complex128)


class _Op(IntEnum):
    ADD = 1
    SUB = 2
    NEG = 3
    MUL = 4
    MADD = 5
    NTT = 6
    INTT = 7
    RESCALE_LAST = 8
    MOD_UP = 9
    KEY_SWITCH_INNER = 10
    MOD_DOWN = 11
    AUTOMORPHISM_NTT = 13
    COEFF_TO_NTT = 15
    ONLINE_ENCODE = 16


_P, _U, _I, _Z = C.c_void_p, C.c_uint32, C.c_int, C.c_size_t


class _Call(C.Structure):
    _fields_ = ([(name, _U) for name in ("version", "size", "op", "arg", "count")] +
                [(name, _P) for name in ("indices", "a", "b", "c", "out", "out1")] +
                [("scale", C.c_double)])


class _Metrics(C.Structure):
    _fields_ = [(name, C.c_uint64) for name in
                ("op_count", "elapsed_ns", "h2d_bytes", "d2h_bytes", "live_device_bytes", "peak_device_bytes")]


assert C.sizeof(_Call) == 80 and C.sizeof(_Metrics) == 48


class RuntimeBridgeError(RuntimeError):
    pass


class BackendUnavailable(RuntimeBridgeError):
    """Requested CUDA capability or transport is unavailable (no fallback)."""


def _bind(lib, name, restype, *args):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = restype, args
    return fn


class _Cuda:
    H2D, D2H, D2D = 1, 2, 3

    def __init__(self, runtime, *, peer=False):
        # dlsym on the Hefra handle sees its linked cudart: avoid mixing
        # CUDA runtime majors when multiple toolkits are installed.
        lib = runtime
        if not hasattr(lib, "cudaGetDeviceCount"):
            try:
                lib = C.CDLL(os.environ.get("HEFRA_CUDART_LIB") or find_library("cudart") or "libcudart.so")
            except OSError as exc:
                raise BackendUnavailable(f"cannot load libcudart: {exc}") from exc
        self.error_string = _bind(lib, "cudaGetErrorString", C.c_char_p, _I)
        for name, args in {
            "GetDeviceCount": (C.POINTER(_I),), "SetDevice": (_I,),
            "Malloc": (C.POINTER(_P), _Z), "Free": (_P,),
            "MallocHost": (C.POINTER(_P), _Z), "FreeHost": (_P,),
            "Memcpy": (_P, _P, _Z, _I), "Memset": (_P, _I, _Z),
            **({"DeviceCanAccessPeer": (C.POINTER(_I), _I, _I),
                "DeviceEnablePeerAccess": (_I, _U), "GetLastError": (),
                "MemcpyPeer": (_P, _I, _P, _I, _Z), "DeviceSynchronize": ()} if peer else {}),
        }.items():
            setattr(self, name, _bind(lib, f"cuda{name}", _I, *args))

    def call(self, name, *args, allowed=()):
        status = getattr(self, name)(*args)
        if status and status not in allowed:
            msg = self.error_string(status).decode()
            raise RuntimeBridgeError(f"cuda{name}: {msg} ({status})")
        return status

    def count(self):
        n = _I()
        status = self.call("GetDeviceCount", C.byref(n), allowed=(35, 100))  # insufficient driver/no device
        return 0 if status else n.value

    def enable_peers(self, ranks):
        pairs = [(i, j) for i in ranks for j in ranks if i != j]
        for i, j in pairs:
            can = _I()
            self.call("DeviceCanAccessPeer", C.byref(can), i, j)
            if not can.value:
                raise BackendUnavailable(f"CUDA peer access unavailable: GPU {i} -> GPU {j}")
        for i, j in pairs:
            self.call("SetDevice", i)
            try:
                if self.call("DeviceEnablePeerAccess", j, 0, allowed=(704,)):  # already enabled
                    self.GetLastError()
            except RuntimeBridgeError as exc:
                raise BackendUnavailable(str(exc)) from exc


class _Buffer:
    """An owned buffer or a contiguous non-owning view retaining its root."""

    def __init__(self, runtime, rank, nbytes, ptr, owner=None):
        self.runtime, self.rank, self.nbytes, self.ptr = runtime, rank, nbytes, ptr
        self.owner = owner

    def view(self, offset, size):
        assert 0 <= offset and 0 < size and offset + size <= self.nbytes
        return _Buffer(self.runtime, self.rank, size, self.ptr + offset, self)

    def __del__(self):
        if self.owner is None and self.rank >= 0:
            self.runtime.free(self.ptr)


class _Runtime:
    def __init__(self, spec, backend, num_gpus, lib_path):
        self.n = spec.N
        self.dtype = np.dtype("<u4" if spec.name == "dual" else "<u8")
        self.word = self.dtype.itemsize
        self.limb = self.n * self.word
        self.backend = backend
        self.contexts, self.allocations = {}, {}
        self.closed = False
        self.pool = self.cuda = None
        self.live = self.peak = self.h2d = self.d2h = self.p2p = 0
        self.pinned = None
        self.lib = lib = C.CDLL(find_runtime_library(lib_path))
        if _bind(lib, "hefra_runtime_abi_version", _U)() != 1:
            raise RuntimeBridgeError("unsupported Hefra runtime ABI")
        self.create_cpu = _bind(lib, "hefra_rns_create", _I, _U, _U, _P, _U, C.POINTER(_P))
        self.destroy_cpu = _bind(lib, "hefra_rns_destroy", None, _P)
        self.run_cpu = _bind(lib, "hefra_rns_cpu", _I, _P, C.POINTER(_Call))
        if backend == "cpu":
            if num_gpus not in (None, 0):
                raise ValueError("CPU backend requires zero GPUs")
            self.ranks = (-1,)
            return
        multi = backend.startswith("cuda_multi_")
        num = index(num_gpus) if num_gpus is not None else (2 if multi else 1)
        if num not in (range(2, 5) if multi else (1,)):
            raise ValueError("expected 2..4 GPUs for multi-CUDA or 1 for single-CUDA")
        peer = backend == "cuda_multi_p2p"
        self.cuda = _Cuda(lib, peer=peer)
        if self.cuda.count() < num:
            raise BackendUnavailable(f"{backend} requires {num} visible CUDA devices")
        self.create_gpu = _bind(lib, "hefra_rns_cuda_create", _I, _P, _I, C.POINTER(_P))
        self.destroy_gpu = _bind(lib, "hefra_rns_cuda_destroy", None, _P)
        self.run_gpu = _bind(lib, "hefra_rns_cuda", _I, _P, C.POINTER(_Call), _P)
        self.gpu_metrics = _bind(lib, "hefra_rns_cuda_metrics", _I, _P, C.POINTER(_Metrics))
        self.ranks = tuple(range(num))
        # Probe the actual RNS implementation on every selected GPU first.
        for rank in self.ranks:
            self.context(rank, spec.basis_at_level[0][:1])
        if peer:
            self.cuda.enable_peers(self.ranks)
        if multi:
            self.pool = ThreadPoolExecutor(num, thread_name_prefix="hefra-rns")

    def _snapshot(self, ptr):
        metrics = _Metrics()
        _check(self.gpu_metrics(ptr, C.byref(metrics)), "CUDA metrics")
        return metrics

    def context(self, rank, basis):
        key = rank, basis
        if key not in self.contexts:
            ptr = _P()
            if rank < 0:
                qs = np.asarray(basis, dtype=np.uint64)
                _check(self.create_cpu(self.n, len(qs), qs.ctypes.data, self.word // 4, C.byref(ptr)),
                       "CPU RNS context creation")
            else:
                cpu = self.context(-1, basis)
                rc = self.create_gpu(cpu, rank, C.byref(ptr))
                if rc == 6:
                    raise BackendUnavailable(f"runtime has no RNS kernels for GPU {rank} (UNSUPPORTED)")
                _check(rc, f"GPU {rank} RNS context creation")
                m = self._snapshot(ptr)
                self.peak = max(self.peak, self.live + m.peak_device_bytes)
                self.live += m.live_device_bytes
            self.contexts[key] = ptr
        return self.contexts[key]

    def alloc(self, rank, size):
        if self.closed:
            raise RuntimeBridgeError("runtime is closed")
        if rank < 0:
            arr = np.empty(size, dtype=np.uint8)
            return _Buffer(self, rank, size, arr.ctypes.data, arr)
        ptr = _P()
        self.cuda.call("SetDevice", rank)
        self.cuda.call("Malloc", C.byref(ptr), size)
        self.allocations[ptr.value] = (rank, size)
        self.live += size
        self.peak = max(self.peak, self.live)
        return _Buffer(self, rank, size, ptr.value)

    def free(self, ptr):
        if ptr in self.allocations:
            rank, size = self.allocations.pop(ptr)
            self.cuda.call("SetDevice", rank)
            self.cuda.call("Free", ptr)
            self.live -= size

    def host(self, arr):
        arr = np.require(arr, requirements=("C", "A"))
        return _Buffer(self, -1, arr.nbytes, arr.ctypes.data, arr)

    def upload(self, arr, rank):
        src = self.host(arr)
        if rank < 0:
            return src
        dst = self.alloc(rank, src.nbytes)
        self.copy(dst, src)
        return dst

    def download(self, src, dtype):
        result = np.empty(src.nbytes // np.dtype(dtype).itemsize, dtype=dtype)
        self.copy(self.host(result), src)
        return result

    def staging(self, size):
        if self.pinned is None or self.pinned.nbytes < size:
            if self.pinned is not None:
                self.cuda.call("FreeHost", self.pinned.ptr)
                self.pinned = None
            ptr = _P()
            self.cuda.call("MallocHost", C.byref(ptr), size)
            self.pinned = _Buffer(self, -1, size, ptr.value)
        return self.pinned.view(0, size)

    def copy(self, dst, src):
        size = dst.nbytes
        assert src.nbytes == size
        i, j = dst.rank, src.rank
        if i == j == -1:
            C.memmove(dst.ptr, src.ptr, size)
        elif i >= 0 and j >= 0 and i != j:
            if self.backend == "cuda_multi_p2p":
                self.cuda.call("SetDevice", i)
                self.cuda.call("MemcpyPeer", dst.ptr, i, src.ptr, j, size)
                self.p2p += size
                # cudaMemcpyPeer is asynchronous with respect to the host.
                self.cuda.call("DeviceSynchronize")
            elif self.backend == "cuda_multi_staged":
                stage = self.staging(size)
                self.copy(stage, src)
                self.copy(dst, stage)
            else:
                raise RuntimeBridgeError("cross-device copy without an admitted transport")
        else:
            self.cuda.call("SetDevice", max(i, j))
            kind = self.cuda.H2D if j < 0 else self.cuda.D2H if i < 0 else self.cuda.D2D
            self.cuda.call("Memcpy", dst.ptr, src.ptr, size, kind)
            if j < 0:
                self.h2d += size
            elif i < 0:
                self.d2h += size

    def zero(self, buf):
        if buf.rank < 0:
            C.memset(buf.ptr, 0, buf.nbytes)
        else:
            self.cuda.call("SetDevice", buf.rank)
            self.cuda.call("Memset", buf.ptr, 0, buf.nbytes)

    def _dispatch(self, rank, ctx, call):
        if rank < 0:
            rc = self.run_cpu(ctx, C.byref(call))
        else:
            self.cuda.call("SetDevice", rank)
            rc = self.run_gpu(ctx, C.byref(call), None)
        _check(rc, f"{_Op(call.op).name} on rank {rank}")

    def kernel(self, op, rank, basis, a, b=None, c=None, *, out=None, out1=None,
               arg=0, count=0, indices=(), scale=0):
        size = len(basis) * self.limb
        if op == _Op.RESCALE_LAST:
            size -= self.limb
        elif op == _Op.MOD_DOWN:
            size -= arg * self.limb
        out = out if out is not None else self.alloc(rank, size)
        ids = (_U * len(indices))(*indices) if indices else None
        call = self.descriptor(op, a, b, c, out, out1, arg, count, ids, scale)
        ctx = self.context(rank, basis)
        # Scratch-using native calls are intentionally serial. The ABI's
        # implementation allocates these exact temporary spans (rns_cuda.cu).
        # Thus their lifetimes never overlap a different native scratch peak.
        scratch = 0
        if op in (_Op.MOD_UP, _Op.MOD_DOWN, _Op.RESCALE_LAST):
            nc = count if op == _Op.MOD_UP else (arg if op == _Op.MOD_DOWN else 1)
            scratch = nc*self.limb + self.n + (4*nc if op == _Op.MOD_UP else 0)
        elif op == _Op.ONLINE_ENCODE:
            scratch = 36*self.n + 12 + (0 if out1 else 8*self.n)
        self._dispatch(rank, ctx, call)
        if rank >= 0:
            self.peak = max(self.peak, self.live + scratch)
        return out

    @staticmethod
    def descriptor(op, a, b, c, out, out1=None, arg=0, count=0, ids=None, scale=0):
        return _Call(1, C.sizeof(_Call), op, arg, count, C.addressof(ids) if ids else None,
                     a.ptr, b.ptr if b else None, c.ptr if c else None, out.ptr,
                     out1.ptr if out1 else None, scale)

    def pointwise(self, op, bases, a, b=None, c=None, arg=0):
        """Scratch-free native calls on disjoint (possibly empty) working shards."""
        jobs, result = [], []
        for i, (rank, basis) in enumerate(zip(self.ranks, bases, strict=True)):
            if not basis:
                result.append(None)
                continue
            out = self.alloc(rank, len(basis)*self.limb)
            result.append(out)
            jobs.append((rank, self.context(rank, basis), self.descriptor(
                op, a[i], b[i] if b else None, c[i] if c else None, out, arg=arg)))
        self.run_jobs(jobs)
        return tuple(result)

    def run_jobs(self, jobs):
        if self.pool and len(jobs) > 1:
            futures = [self.pool.submit(self._dispatch, *job) for job in jobs]
            # Drain all calls even if one raises; descriptors do not own buffers.
            wait(futures)
            for f in futures:
                f.result()
        else:
            for job in jobs:
                self._dispatch(*job)

    def transfer_totals(self):
        m = [self._snapshot(ptr) for (rank, _), ptr in self.contexts.items() if rank >= 0]
        return (self.h2d + sum(x.h2d_bytes for x in m), self.d2h + sum(x.d2h_bytes for x in m))

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.pool:
            self.pool.shutdown()
        self.h2d, self.d2h = self.transfer_totals()
        for ptr in tuple(self.allocations):
            self.free(ptr)
        for (rank, _), ptr in reversed(tuple(self.contexts.items())):
            (self.destroy_cpu if rank < 0 else self.destroy_gpu)(ptr)
        self.contexts.clear()
        if self.pinned is not None:
            self.cuda.call("FreeHost", self.pinned.ptr)
            self.pinned = None


def _check(rc, operation):
    if rc:
        names = ("OK", "INVALID_ARGUMENT", "OUT_OF_MEMORY", "NOT_FOUND", "DEVICE_ERROR",
                 "VERIFICATION_FAILED", "UNSUPPORTED", "INTERNAL")
        raise RuntimeBridgeError(f"{operation}: {names[rc] if 0 <= rc < len(names) else rc}")


@dataclass(frozen=True, eq=False)
class RuntimeCiphertext:
    """Opaque immutable NTT handle; each component is a tuple of local shards."""
    _owner: object
    components: tuple
    level: int
    basis: tuple[int, ...]
    scale: float


class RuntimeFheEngine:
    """B1/B2/B3 FheEngine: products relinearize but do not rescale implicitly.

    Levels count *remaining* rescale steps; benchmark mod_drop takes a depth
    counted from the top instead. Evaluation keys stream on first use per
    (Galois element, basis), with a bounded device/host cache. Timed evaluation
    includes any streaming misses. Use as a context manager to release device
    allocations even on failure.
    """

    def __init__(self, slots, depth, *, backend="cpu", catalog=None, num_gpus=None,
                 lib_path=None, rotations=(), seed=0):
        start = perf_counter()
        if backend not in BACKENDS:
            raise ValueError(f"unknown backend {backend!r}")
        if catalog is None:
            catalog = default_catalog_for_backend(backend)
        self.slots = index(slots)
        self.N = _degree(2 * self.slots)
        self.depth = index(depth)
        self.spec = generate_prime_catalog(self.N, self.depth, catalog)
        self.backend, self.catalog = backend, catalog
        self.rotation_count = self.plaintext_count = 0
        self.rotation_steps = set()
        self._galois = {step % self.slots: pow(5, step % self.slots, 2*self.N) for step in rotations}
        self.steady_exec_ms = 0.0
        self._owner = object()
        self._seed = index(seed)
        self._nonce = 0
        self._secret = np.random.default_rng(self._seed).integers(-1, 2, self.N, dtype=np.int64)
        self._pt_cache, self._evk_cache = OrderedDict(), OrderedDict()
        self._evk_bytes = 0
        self._secret_ntt = {}
        self._crt = {}
        self._rt = _Runtime.__new__(_Runtime)
        try:
            self._rt.__init__(self.spec, backend, num_gpus, lib_path)
            self.num_gpus = 0 if backend == "cpu" else len(self._rt.ranks)
            self._top = self.spec.working_prime_universe
            self._P = self.spec.ordered_P
            self._ord = {q: i for i, q in enumerate(self.spec.extended_basis)}
            self._p_prod = prod(self._P)
            self._divisors = tuple(float(prod(b[len(a):])) for a, b in zip(
                self.spec.basis_at_level, self.spec.basis_at_level[1:]))
            self.input_scale = self._divisors[-1] if self.depth else float(2**40)
            for rank, basis in zip(self._rt.ranks, self.shards(self._top), strict=True):
                if basis:
                    self._rt.context(rank, basis)
            self._secret_poly(-1, self._top)
        except BaseException:
            self.close()
            raise
        self.cold_start_ms = (perf_counter() - start) * 1e3

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._pt_cache.clear()
        self._evk_cache.clear()
        self._evk_bytes = 0
        self._secret_ntt.clear()
        self._rt.close()

    def __del__(self):
        if hasattr(self, "_rt"):
            self.close()

    def metrics(self):
        h2d, d2h = self._rt.transfer_totals()
        return dict(h2d_bytes=h2d, d2h_bytes=d2h, p2p_bytes=self._rt.p2p,
                    peak_vram_bytes=self._rt.peak, cold_start_ms=self.cold_start_ms,
                    steady_exec_ms=self.steady_exec_ms)

    def _level(self, level):
        level = self.depth if level is None else index(level)
        if not 0 <= level <= self.depth:
            raise ValueError("invalid level")
        return level, self.spec.basis_at_level[level]

    def shards(self, basis):
        """Fixed round-robin limb ownership across prefixes, including split dual pairs."""
        return tuple(basis[r::len(self._rt.ranks)] for r in range(len(self._rt.ranks)))

    def _limb(self, buf, i):
        w = self._rt.limb
        return buf.view(i*w, w)

    def _matrix(self, buf, limbs):
        return self._rt.download(buf, self._rt.dtype).reshape(limbs, self.N)

    def _from_host(self, basis, host):
        ranks = self._rt.ranks
        return tuple(self._rt.upload(host[i::len(ranks)], r) if i < len(basis) else None
                     for i, r in enumerate(ranks))

    def _host_matrix(self, basis, parts):
        out = np.empty((len(basis), self.N), dtype=self._rt.dtype)
        for i, part in enumerate(parts):
            if part is not None:
                sub = out[i::len(parts)]
                sub[:] = self._matrix(part, len(sub))
        return out

    def _ct(self, components, level, scale):
        return RuntimeCiphertext(self._owner, tuple(components), level, self.spec.basis_at_level[level], _scale(scale))

    def _validate(self, ct):
        if self._rt.closed:
            raise RuntimeBridgeError("runtime is closed")
        if not isinstance(ct, RuntimeCiphertext) or ct._owner is not self._owner:
            raise ValueError("ciphertext belongs to a different engine")

    def import_ciphertext(self, components, scale, *, level=None):
        """Upload canonical, limb-major NTT residues from a trusted fixture."""
        level, basis = self._level(level)

        def checked(c):
            arr = np.asarray(c)
            if (arr.shape != (len(basis), self.N) or arr.dtype.kind not in "iu" or
                    np.any(arr < 0) or np.any(arr.astype(np.uint64, copy=False) >=
                                             np.asarray(basis, dtype=np.uint64)[:, None])):
                raise ValueError("invalid canonical NTT residues")
            return self._from_host(basis, arr.astype(self._rt.dtype, copy=True))

        if len(components) not in (2, 3):
            raise ValueError("expected two or three NTT components")
        return self._ct(map(checked, components), level, scale)

    def export_ciphertext(self, ct):
        """Download a snapshot for testing/host I/O, never used by evaluator ops."""
        self._validate(ct)
        return tuple(self._host_matrix(ct.basis, c) for c in ct.components)

    def _coeff_ntt(self, rank, basis, coeff):
        return self._rt.kernel(_Op.COEFF_TO_NTT, rank, basis, self._rt.upload(coeff, rank))

    def _secret_poly(self, rank, basis):
        key = rank, basis
        if key not in self._secret_ntt:
            self._secret_ntt[key] = self._coeff_ntt(rank, basis, self._secret)
        return self._secret_ntt[key]

    def _online_local(self, rank, basis, slots, scale):
        rt = self._rt
        re, im = rt.upload(slots.real, rank), rt.upload(slots.imag, rank) if np.any(slots.imag) else None
        coeff = rt.alloc(rank, self.N*8)
        out = rt.kernel(_Op.ONLINE_ENCODE, rank, basis, re, im, out1=coeff, scale=scale)
        return out, coeff

    def _encode_coeff(self, slots, scale):
        # The runtime certificate resolves any near-half FFT coefficients in
        # a batch (fixed-point FFT and exact enclosure only when necessary).
        def certify(z, s):
            _, coeff = self._online_local(-1, self._top[:1], z, s)
            return self._rt.download(coeff, np.int64)
        return encode_coeff_fast(slots, scale, self.N, _certify=certify)

    def encode_online(self, slots, scale, *, level=None):
        """Exact native ONLINE_ENCODE: return (int64 coefficients, canonical NTT)."""
        _, basis = self._level(level)
        z, scale = _slots(slots, self.N), _scale(scale)
        parts, coeff = [], None
        for rank, local in zip(self._rt.ranks, self.shards(basis), strict=True):
            if local:
                out, cs = self._online_local(rank, local, z, scale)
                parts.append(out)
                if coeff is None:
                    coeff = self._rt.download(cs, np.int64)
            else:
                parts.append(None)
        return coeff, self._host_matrix(basis, parts)

    def encode_coeff_ntt(self, coeff, *, level=None):
        """The coeff_gpu contract (or CPU equivalent); returned array is host-side."""
        _, basis = self._level(level)
        coeff = np.asarray(coeff)
        if coeff.shape != (self.N,) or coeff.dtype != np.int64:
            raise ValueError("expected int64[N] coefficients")
        return self._host_matrix(basis, self._encode_shards(basis, coeff))

    def _encode_shards(self, basis, coeff):
        rt = self._rt
        bases = self.shards(basis)
        inputs = tuple(rt.upload(coeff, rank) if local else None for rank, local in zip(rt.ranks, bases, strict=True))
        return rt.pointwise(_Op.COEFF_TO_NTT, bases, inputs)

    def _plain(self, basis, vec, scale):
        z = _slots(vec, self.N)
        key = basis, pack("<d", scale), z.tobytes()
        cache = self._pt_cache
        if key not in cache:
            # Keep cache bounded even at N=65536 with large bases. Most masks
            # are one-use; the fast coefficient path handles them directly.
            while len(cache) >= min(16, max(1, (32 << 20) // (len(basis) * self._rt.limb))):
                cache.popitem(last=False)
            cache[key] = self._encode_shards(basis, self._encode_coeff(z, scale))
        cache.move_to_end(key)
        return cache[key]

    def _random_poly(self, basis, rng):
        return np.stack([rng.integers(q, size=self.N, dtype=self._rt.dtype) for q in basis])

    def encrypt(self, slots, scale=None, *, level=None):
        """Seeded host encoding/encryption followed by one upload per shard."""
        level, basis = self._level(level)
        scale = self.input_scale if scale is None else _scale(scale)
        rng = np.random.default_rng((self._seed, 1, self._nonce))
        self._nonce += 1
        rt = self._rt
        a = self._random_poly(basis, rng)
        coeff = self._encode_coeff(slots, scale)
        noise = rng.integers(-1, 2, self.N, dtype=np.int64)
        if int(coeff.min()) > -(1 << 63) and int(coeff.max()) < (1 << 63) - 1:
            msg = self._coeff_ntt(-1, basis, coeff + noise)
        else:  # Add noise modulo the basis, not in int64 at the endpoints.
            msg = rt.kernel(_Op.ADD, -1, basis, self._coeff_ntt(-1, basis, coeff),
                            self._coeff_ntt(-1, basis, noise))
        prod_as = rt.kernel(_Op.MUL, -1, basis, rt.host(a), self._secret_poly(-1, basis))
        b = rt.kernel(_Op.SUB, -1, basis, msg, prod_as)
        return self._ct((self._from_host(basis, self._matrix(b, len(basis))), self._from_host(basis, a)),
                        level, scale)

    def decrypt(self, ct):
        """Host RLWE decryption and centered CRT, then FFT decoding."""
        self._validate(ct)
        rt, basis = self._rt, ct.basis
        cs = [rt.host(c) for c in self.export_ciphertext(ct)]
        secret = self._secret_poly(-1, basis)
        acc = cs[-1]
        for c in reversed(cs[:-1]):
            acc = rt.kernel(_Op.MADD, -1, basis, acc, secret, c)
        coeff = self._matrix(rt.kernel(_Op.INTT, -1, basis, acc), len(basis))
        if len(basis) == 1:
            q = basis[0]
            x = coeff[0].astype(np.int64)
            x[x > q//2] -= q
        else:
            if basis not in self._crt:
                q = prod(basis)
                self._crt[basis] = q, [q//p * pow(q//p, -1, p) for p in basis]
            q, weights = self._crt[basis]
            # NumPy object arithmetic keeps the CRT exact before converting
            # to extended precision for the slot transform.
            x = sum(row.astype(object)*w for row, w in zip(coeff, weights, strict=True)) % q
            x[x > q//2] -= q
        return decode_coeff_fast(x, ct.scale, self.N)

    def _poly(self, op, basis, a, b=None, c=None, *, arg=0):
        return self._rt.pointwise(op, self.shards(basis), a, b, c, arg=arg)

    def _match(self, a, b, *, scale=False):
        self._validate(a)
        self._validate(b)
        if (a.level != b.level or len(a.components) != len(b.components) or
                (scale and a.scale != b.scale)):
            raise ValueError("operand levels, components or scales do not match")

    def _linear(self, op, a, b):
        self._match(a, b, scale=True)
        return replace(a, components=tuple(self._poly(op, a.basis, x, y)
                                           for x, y in zip(a.components, b.components, strict=True)))

    def add(self, a, b):
        return self._linear(_Op.ADD, a, b)

    def sub(self, a, b):
        return self._linear(_Op.SUB, a, b)

    def add_plain(self, a, vec):
        self._validate(a)
        self.plaintext_count += 1
        c0, *rest = a.components
        return replace(a, components=(self._poly(_Op.ADD, a.basis, c0, self._plain(a.basis, vec, a.scale)), *rest))

    def mul_plain(self, a, vec, *, scale=None):
        self._validate(a)
        self.plaintext_count += 1
        if scale is None:
            # Solve the scale for the following rescale, as in the planner.
            scale = (self._divisors[a.level-1] * self.input_scale / a.scale
                     if a.level else self.input_scale)
        scale = _scale(scale)
        p = self._plain(a.basis, vec, scale)
        return self._ct((self._poly(_Op.MUL, a.basis, c, p) for c in a.components), a.level, a.scale*scale)

    def tensor_product(self, a, b):
        self._match(a, b)
        a0, a1 = a.components
        b0, b1 = b.components
        basis = a.basis
        c0 = self._poly(_Op.MUL, basis, a0, b0)
        cross = self._poly(_Op.MUL, basis, a0, b1)
        c1 = (self._poly(_Op.ADD, basis, cross, cross) if a is b else
              self._poly(_Op.MADD, basis, a1, b0, cross))
        c2 = self._poly(_Op.MUL, basis, a1, b1)
        return self._ct((c0, c1, c2), a.level, a.scale*b.scale)

    def relin(self, a):
        self._validate(a)
        c0, c1, c2 = a.components
        u0, u1 = self._switch(a.basis, c2, 0)
        return replace(a, components=tuple(self._poly(_Op.ADD, a.basis, c, u) for c, u in ((c0, u0), (c1, u1))))

    def mul(self, a, b):
        return self.relin(self.tensor_product(a, b))

    def square(self, a):
        return self.mul(a, a)

    def rotate(self, a, step):
        self._validate(a)
        step = index(step)
        self.rotation_steps.add(step)
        self.rotation_count += 1
        step_id = step % self.slots
        if step_id not in self._galois:
            self._galois[step_id] = pow(5, step_id, 2*self.N)
        g = self._galois[step_id]
        if g == 1:
            return a
        c0, c1 = a.components
        u0, u1 = self._switch(a.basis, c1, g)
        return replace(a, components=tuple(self._poly(_Op.AUTOMORPHISM_NTT, a.basis, c, arg=g)
                                           for c in (self._poly(_Op.ADD, a.basis, c0, u0), u1)))

    def _rescale_last(self, coeff, basis):
        rt, w = self._rt, self._rt.limb
        g = len(rt.ranks)
        if g == 1:
            return (rt.kernel(_Op.RESCALE_LAST, rt.ranks[0], basis, coeff[0]),)
        owner = (len(basis)-1) % g
        top = self._limb(coeff[owner], (len(basis)-1)//g)
        if self.backend == "cuda_multi_staged":
            stage = rt.staging(w)
            rt.copy(stage, top)  # one pinned D2H, followed by one H2D per recipient
            top = stage
        result = []
        for i, (rank, local) in enumerate(zip(rt.ranks, self.shards(basis[:-1]), strict=True)):
            work = coeff[i] if i == owner else rt.alloc(rank, (1 + len(local))*w)
            if i != owner:
                if local:
                    rt.copy(work.view(0, len(local)*w), coeff[i])
                rt.copy(self._limb(work, len(local)), top)
            result.append(rt.kernel(_Op.RESCALE_LAST, rank, local + basis[-1:], work) if local else None)
        return tuple(result)

    def rescale(self, a):
        self._validate(a)
        if a.level == 0:
            raise ValueError("cannot rescale at the bottom level")
        level = a.level - 1
        target = self.spec.basis_at_level[level]
        result = []
        for c in a.components:
            basis = a.basis
            cs = self._poly(_Op.INTT, basis, c)
            while len(basis) > len(target):
                cs = self._rescale_last(cs, basis)
                basis = basis[:-1]
            result.append(self._poly(_Op.NTT, target, cs))
        return self._ct(result, level, a.scale / self._divisors[level])

    def mod_drop(self, a, target_level):
        self._validate(a)
        level, basis = self._level(self.depth - index(target_level))
        if level > a.level:
            raise ValueError("mod_drop cannot add limbs")
        if level == a.level:
            return a
        sizes = tuple(len(q)*self._rt.limb for q in self.shards(basis))
        return self._ct((tuple(c.view(0, size) if size else None for c, size in zip(cs, sizes, strict=True))
                         for cs in a.components), level, a.scale)

    def align_add(self, a, b, *, rel_tol=8 * 2**-52):
        self._validate(a)
        self._validate(b)
        if a.level < b.level:
            a, b = b, a

        def close(x, y):
            return abs(x.scale - y.scale) <= rel_tol * max(x.scale, y.scale)

        if a.level > b.level:
            if close(a, b):
                a = self.mod_drop(a, self.depth - b.level)
            else:
                a = self.mod_drop(a, self.depth - b.level - 1)
                scale = self._divisors[b.level] * b.scale / a.scale
                a = self.rescale(self.mul_plain(a, np.ones(self.slots), scale=scale))
        if not close(a, b):
            raise ValueError("cannot align unequal same-level scales without another rescale")
        target = max(a.scale, b.scale)
        return self.add(replace(a, scale=target), replace(b, scale=target))

    def poly_act(self, a, coeffs):
        # The same odd/even Paterson–Stockmeyer recipe as the packed models.
        if len(coeffs) not in (4, 8) or any(coeffs[3::2]):
            raise ValueError("expected a degree-3 or degree-7 odd/even recipe")
        c0, c1, c2 = coeffs[:3]

        def scale(x, c):
            return self.rescale(self.mul_plain(x, np.full(self.slots, c)))

        u = self.rescale(self.square(a))
        result = self.align_add(scale(a, c1), scale(u, c2))
        if len(coeffs) == 8:
            u2 = self.rescale(self.square(u))
            high = self.add_plain(scale(u, coeffs[6]), np.full(self.slots, coeffs[4]))
            result = self.align_add(result, self.rescale(self.mul(high, u2)))
        return self.add_plain(result, np.full(self.slots, c0)) if c0 else result

    def _active(self, basis):
        hi = len(basis)
        return tuple((j, ids) for j, digit in enumerate(self.spec.digit_partition)
                     if (ids := tuple(self._ord[q] for q in digit if self._ord[q] < hi)))

    def _eval_key(self, rank, ext, digits, g):
        """Build the compact active rows on their consuming device.

        Independent streams per (key, digit, prime) make all prefixes and
        transports projections of the *same* full EVK. Off-digit limbs still
        contain the full noisy RLWE sample, not the zero gadget message.
        """
        rt = self._rt
        nbytes = len(ext)*rt.limb
        secret = self._secret_poly(rank, ext)
        if g:
            src = secret
            dst = rt.kernel(_Op.AUTOMORPHISM_NTT, rank, ext, secret, arg=pow(g, -1, 2*self.N))
        else:
            src = rt.kernel(_Op.MUL, rank, ext, secret, secret)
            dst = secret
        neg = rt.kernel(_Op.NEG, rank, ext, dst)
        gadget = rt.upload(np.broadcast_to(np.array([self._p_prod % q for q in ext], dtype=rt.dtype)[:, None],
                                           (len(ext), self.N)), rank)
        msg = rt.kernel(_Op.MUL, rank, ext, src, gadget)
        bs, aa = (rt.alloc(rank, len(digits)*nbytes) for _ in range(2))
        for i, (d, ids) in enumerate(digits):
            b, a = bs.view(i*nbytes, nbytes), aa.view(i*nbytes, nbytes)
            rows = np.stack([np.random.default_rng((self._seed, 2, g, d, self._ord[q])).integers(
                q, size=self.N, dtype=rt.dtype) for q in ext])
            rt.copy(a, rt.host(rows))
            err = np.random.default_rng((self._seed, 3, g, d)).integers(-1, 2, self.N, dtype=np.int64)
            e = self._coeff_ntt(rank, ext, err)
            # Digits are contiguous, including a prefix-truncated final digit.
            off, size = ids[0]*rt.limb, len(ids)*rt.limb
            piece = e.view(off, size)
            plus = rt.kernel(_Op.ADD, rank, tuple(ext[k] for k in ids), piece, msg.view(off, size))
            rt.copy(piece, plus)
            rt.kernel(_Op.MADD, rank, ext, a, neg, e, out=b)
        return bs, aa

    def _keys(self, basis, ext, groups, g):
        key = basis, g
        cache = self._evk_cache
        if key not in cache:
            size = 2 * sum(map(len, groups)) * len(ext) * self._rt.limb
            while cache and self._evk_bytes + size > 512 << 20:
                _, (old_size, _) = cache.popitem(last=False)
                self._evk_bytes -= old_size
            keys = tuple(self._eval_key(rank, ext, digits, g) if digits else None
                         for rank, digits in zip(self._rt.ranks, groups, strict=True))
            cache[key] = size, keys
            self._evk_bytes += size
        cache.move_to_end(key)
        return cache[key][1]

    def _digit_partials(self, basis, ext, groups, keys, coeff):
        rt, w, g = self._rt, self._rt.limb, len(self._rt.ranks)
        span = len(ext)*w
        partials, work, inner = [], [], []
        for rank, digits, key in zip(rt.ranks, groups, keys, strict=True):
            u0, u1 = rt.alloc(rank, span), rt.alloc(rank, span)
            partials.append((u0, u1))
            if not digits:
                rt.zero(u0)
                rt.zero(u1)
                continue
            ctx = rt.context(rank, ext)
            data, lift = rt.alloc(rank, len(digits)*span), rt.alloc(rank, span)
            gathered = coeff[0] if g == 1 else rt.alloc(rank, len(basis)*w)
            work.append((rank, digits, ctx, data, lift, gathered))
            inner.append((rank, ctx, rt.descriptor(_Op.KEY_SWITCH_INNER, data, *key, u0, u1,
                                                   count=len(digits))))
        # Lift one digit per rank at a time; each rank can then NTT that
        # digit independently into its own contiguous inner-product rows.
        for j in range(max(map(len, groups))):
            ntts = []
            for rank, digits, ctx, data, lift, gathered in work:
                if j >= len(digits):
                    continue
                _, ids = digits[j]
                if g > 1:
                    for k in ids:
                        rt.copy(self._limb(gathered, k), self._limb(coeff[k % g], k//g))
                rt.kernel(_Op.MOD_UP, rank, ext, gathered, out=lift, count=len(ids), indices=ids)
                ntts.append((rank, ctx, rt.descriptor(_Op.NTT, lift, None, None, data.view(j*span, span))))
            rt.run_jobs(ntts)
        rt.run_jobs(inner)
        return tuple(partials)

    def _reduce(self, partials, basis, ext, locals_):
        rt, w, g = self._rt, self._rt.limb, len(partials)
        if g == 1:
            return partials
        result = [[] for _ in partials]
        for part in zip(*partials, strict=True):
            if self.backend == "cuda_multi_staged":
                # One pinned download per rank, sum full canonical limbs
                # exactly (2q < 2**word), then upload each Q slice + all P.
                stage = rt.staging(len(ext)*w)
                arr = np.frombuffer((C.c_ubyte * stage.nbytes).from_address(stage.ptr), rt.dtype).reshape(-1, self.N)
                acc = np.zeros_like(arr)
                qs = np.array(ext, dtype=rt.dtype)[:, None]
                for src in part:
                    rt.copy(stage, src)
                    np.add(acc, arr, out=acc)
                    np.subtract(acc, qs, out=acc, where=acc >= qs)
                for i, (rank, local) in enumerate(zip(rt.ranks, locals_, strict=True)):
                    k = len(local) - len(self._P)
                    arr[:k] = acc[i:len(basis):g]
                    arr[k:len(local)] = acc[len(basis):]
                    dst = rt.alloc(rank, len(local)*w)
                    rt.copy(dst, stage.view(0, dst.nbytes))
                    result[i].append(dst)
            else:
                for i, (rank, local) in enumerate(zip(rt.ranks, locals_, strict=True)):
                    acc = None
                    for src in part:
                        buf = rt.alloc(rank, len(local)*w)
                        k = len(local) - len(self._P)
                        for j, p in enumerate(range(i, len(basis), g)):
                            rt.copy(self._limb(buf, j), self._limb(src, p))
                        size = len(self._P)*w
                        rt.copy(buf.view(k*w, size), src.view(len(basis)*w, size))
                        acc = buf if acc is None else rt.kernel(_Op.ADD, rank, local, acc, buf)
                    result[i].append(acc)
        return tuple(tuple(row) for row in result)

    def _switch(self, basis, poly, galois):
        rt = self._rt
        g = len(rt.ranks)
        ext = basis + self._P
        active = self._active(basis)
        groups = tuple(tuple(d for d in active if d[0] % g == i) for i in range(g))
        keys = self._keys(basis, ext, groups, galois)
        coeff = self._poly(_Op.INTT, basis, poly)
        partials = self._digit_partials(basis, ext, groups, keys, coeff)
        locals_ = tuple(q + self._P for q in self.shards(basis))
        reduced = self._reduce(partials, basis, ext, locals_)
        del partials, coeff
        results = []
        for component in zip(*reduced, strict=True):
            cs = rt.pointwise(_Op.INTT, locals_, component)
            down = tuple(rt.kernel(_Op.MOD_DOWN, rank, local, part, arg=len(self._P))
                         if len(local) > len(self._P) else None
                         for rank, local, part in zip(rt.ranks, locals_, cs, strict=True))
            results.append(self._poly(_Op.NTT, basis, down))
        return tuple(results)


class RuntimeStageEngine(RuntimeFheEngine):
    """P02 interactive host refresh. No compiler/evaluator refresh primitive."""

    def refresh_stage(self, ct, stage_name):
        return self.encrypt(self.decrypt(ct))


def add_runtime_arguments(parser):
    parser.add_argument("--backend", choices=("plain", *BACKENDS), default="plain")
    parser.add_argument("--catalog", choices=("single", "dual"), default=None,
                        help="prime catalog (default: single on cpu, dual on cuda*)")
    parser.add_argument("--num-gpus", type=int, help="multi-GPU rank count (default: 2)")
    parser.add_argument("--lib-path", help="path to libhefra_runtime.so")


def runtime_metric_fields(engine):
    metrics = engine.metrics()
    catalog = "u32" if engine.catalog == "dual" else "u64"
    return (f"catalog={catalog} num_gpus={engine.num_gpus} " + " ".join(
        f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items()))
