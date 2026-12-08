"""Deterministic CKKS benchmark fixtures. Public seeds are NOT production keys.

With an explicit runtime path this module is standalone (including under -IS).
When loading a copy via spec_from_file_location, register the module in
sys.modules before exec_module so process-pool workers can unpickle its name.
"""
from array import array
import cmath
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
from functools import lru_cache
from hashlib import sha256, shake_256
import json
from math import isfinite, pi, prod
import multiprocessing as mp
from operator import index, mul
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from weakref import finalize


# Public native interface: runtime/include/hefra_rt/rns_kernels.h. Use private
# ctypes function objects, not mutable argtypes shared with the slab encoder.
class _Call(ct.Structure):
    _fields_ = ([(k, ct.c_uint32) for k in ('abi', 'size', 'op', 'arg', 'count')]
                + [(k, ct.c_void_p) for k in ('indices', 'a', 'b', 'c', 'out', 'out1')]
                + [('scale', ct.c_double)])


ADD, SUB, MUL, MADD, INTT = 1, 2, 4, 5, 7
AUTOMORPHISM_NTT, MOD_REDUCE, COEFF_TO_NTT, ONLINE_ENCODE = 13, 14, 15, 16
_FORMATS = {'canonical_u32_le': (1, 'I'), 'canonical_u64_le': (2, 'Q')}


class _Runtime:
    def __init__(self, path):
        if path is None:
            from hefra._single_track_runtime import _runtime
            lib = _runtime()
        else:
            lib = ct.CDLL(str(path))
        self.path = str(Path(lib._name).resolve(strict=True))
        u, ptr = ct.c_uint32, ct.c_void_p
        self.create, self.run, self.destroy = (lib['hefra_rns_' + k] for k in ('create', 'cpu', 'destroy'))
        self.create.argtypes, self.create.restype = [u, u, ct.POINTER(ct.c_uint64), u, ct.POINTER(ptr)], ct.c_int
        self.run.argtypes, self.run.restype = [ptr, ct.POINTER(_Call)], ct.c_int
        self.destroy.argtypes, self.destroy.restype = [ptr], None


class _Basis:
    def __init__(self, runtime, n, primes, fmt, code):
        self.handle = ct.c_void_p()
        if runtime.create(n, len(primes), (ct.c_uint64 * len(primes))(*primes), fmt, ct.byref(self.handle)):
            raise ValueError('invalid CPU RNS context: N, prime basis, or residue format')
        self.close = finalize(self, runtime.destroy, self.handle)
        self.run = runtime.run
        self.n, self.primes, self.code = n, primes, code
        self.size = n * len(primes)
        self.s_ntt = None

    def op(self, op, a, b=None, c=None, *, arg=0, scale=0.):
        # Private interface: every input is a live, correctly sized typed
        # array. Native calls are synchronous; never alias a write with a read.
        out = array(self.code, [0]) * self.size
        call = _Call(abi=1, size=ct.sizeof(_Call), op=op, arg=arg, scale=scale,
                     a=a.buffer_info()[0], b=None if b is None else b.buffer_info()[0],
                     c=None if c is None else c.buffer_info()[0], out=out.buffer_info()[0])
        if rc := self.run(self.handle, ct.byref(call)):
            raise ValueError(f'CPU RNS op {op} failed ({rc})')
        return out


def context_spec_dict(ctx):
    """JSON-safe public parameters only (not a native context, handle, or key)."""
    get = ctx.__getitem__ if isinstance(ctx, dict) else lambda k: getattr(ctx, k)
    return {'N': index(get('N')),
            **{k: list(map(index, get(k))) for k in ('working_prime_universe', 'ordered_P')},
            **{k: [list(map(index, row)) for row in get(k)] for k in ('basis_at_level', 'digit_partition')}}


_TERNARY = bytes((i % 3 - 1) & 255 for i in range(256))


def _ternary(label, n):
    raw = shake_256(label.encode('ascii')).digest(n).translate(_TERNARY)
    return array('q', array('b', raw))


def _uniform(basis, label):
    # Each limb gets its own stream of little-endian u64s. Reject the partial
    # final interval BEFORE native mod reduction (no modulo bias). Benchmark
    # primes nearly divide 2**64, so most entire blocks pass without a copy
    # through a Python loop.
    wide = array('Q')
    for q in basis.primes:
        limit = (1 << 64) // q * q
        left, block = basis.n, 0
        while left:
            data = shake_256(f'{label}:a:{q}:{block}'.encode('ascii')).digest(8 * left)
            words = memoryview(data).cast('Q')
            if max(words) < limit:
                wide.frombytes(data)
                break
            accepted = array('Q', (x for x in words if x < limit))
            wide.extend(accepted)
            left -= len(accepted)
            block += 1
    return basis.op(MOD_REDUCE, wide)


def _rlwe(basis, msg, dst, label):
    a = _uniform(basis, label)
    e = basis.op(COEFF_TO_NTT, _ternary(label + ':e', basis.n))
    b = basis.op(SUB, basis.op(ADD, msg, e), basis.op(MUL, a, dst))
    return b, a


@lru_cache(maxsize=64)
def _crt_params(primes):
    modulus = prod(primes)
    weights = tuple((modulus // p) * pow(modulus // p, -1, p) for p in primes)
    return modulus, weights


def _centered(coeff, primes, n):
    if len(primes) == 1:
        q, = primes
        residues = coeff
    else:
        q, weights = _crt_params(primes)
        view = memoryview(coeff)
        columns = zip(*(view[i:i+n] for i in range(0, len(coeff), n)))
        residues = (sum(map(mul, weights, col)) % q for col in columns)
    half = q // 2
    return (v - q if v > half else v for v in residues)


@lru_cache(maxsize=4)
def _twists(n):
    return tuple(cmath.exp(1j * pi * k / n) for k in range(n))


def _decode(coeff, primes, n, scale):
    if not isfinite(scale) or scale <= 0:
        raise ValueError('scale must be finite and positive')
    num, den = scale.as_integer_ratio()
    roots = _twists(n)
    # Evaluate at exp(i*pi*(2j+1)/N): twist, then unnormalized inverse FFT.
    a = [(v * den / num) * w for v, w in zip(_centered(coeff, primes, n), roots)]
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    half = 1
    while half < n:
        twiddles = roots[::n // half]
        for start in range(0, n, 2 * half):
            for k, w in enumerate(twiddles, start):
                x, y = a[k], w * a[k+half]
                a[k], a[k+half] = x + y, x - y
        half *= 2
    slots, e = [], 1
    for _ in range(n // 2):
        slots.append(a[(e-1) // 2])
        e = 5 * e % (2 * n)
    return slots


class CkksClient:
    def __init__(self, ctx_spec, residue_format, *, seed=0, runtime_lib=None):
        if (sys.byteorder != 'little' or ct.sizeof(_Call) != 80 or _Call.indices.offset != 24
                or tuple(array(c).itemsize for c in 'IQqd') != (4, 8, 8, 8)):
            raise RuntimeError('unsupported host for CPU RNS ABI v1')
        if residue_format not in _FORMATS:
            raise ValueError(f'unsupported residue format {residue_format!r}')
        self._fmt, self._code = _FORMATS[residue_format]
        self.residue_format, self.seed = residue_format, index(seed)
        self._spec = spec = context_spec_dict(ctx_spec)
        self.N = spec['N']
        self._q = tuple(spec['working_prime_universe'])
        self._p = tuple(spec['ordered_P'])
        self._extended = self._q + self._p
        self._digits = tuple(map(tuple, spec['digit_partition']))
        flat = [q for digit in self._digits for q in digit]
        if (not 2 <= self.N <= 1 << 31 or self.N & (self.N - 1) or not self._q
                or len(set(self._extended)) != len(self._extended)
                or any(not 2 < p < (1 << (30 if self._fmt == 1 else 60)) for p in self._extended)
                or not all(self._digits) or sorted(flat) != sorted(self._q)):
            raise ValueError('invalid degree, modulus universe, or digit partition')
        self.sk = tuple(_ternary(f'hefra:ckks:sk:v1:{self.seed}:{self.N}', self.N))
        self._path = None if runtime_lib is None else str(Path(runtime_lib).resolve(strict=True))
        self._rt = None
        self._bases = {}
        self._scaled_sources = {}

    def _runtime(self):
        if self._rt is None:
            self._rt = _Runtime(self._path)
        return self._rt

    def _basis(self, primes):
        if primes not in self._bases:
            basis = _Basis(self._runtime(), self.N, primes, self._fmt, self._code)
            basis.s_ntt = basis.op(COEFF_TO_NTT, array('q', self.sk))
            self._bases[primes] = basis
        return self._bases[primes]

    def _working(self, primes):
        primes = tuple(map(index, primes))
        if not primes or len(set(primes)) != len(primes) or not set(primes) <= set(self._q):
            raise ValueError('expected distinct primes in the working basis')
        return self._basis(primes)

    def close(self):
        """Release cached native tables (also released when the client dies)."""
        for basis in self._bases.values():
            basis.close()
        self._bases.clear()
        self._scaled_sources.clear()

    def encrypt(self, slots, basis, scale, *, nonce=0):
        basis = self._working(basis)
        count = self.N // 2
        if len(slots) > count:
            raise ValueError('too many CKKS slots')
        re = array('d', [0.]) * count
        im = None
        for i, value in enumerate(map(complex, slots)):
            re[i] = value.real
            if value.imag:
                if im is None:
                    im = array('d', [0.]) * count
                im[i] = value.imag
        msg = basis.op(ONLINE_ENCODE, re, im, scale=float(scale))
        label = f'hefra:ckks:enc:v1:{self.seed}:{self.N}:{index(nonce)}'
        b, a = _rlwe(basis, msg, basis.s_ntt, label)
        b.extend(a)
        return b

    def decrypt(self, flat_words, basis, scale, *, ncomp=2):
        basis = self._working(basis)
        words = array(self._code, flat_words)
        ncomp = index(ncomp)
        if ncomp < 1 or len(words) != ncomp * basis.size:
            raise ValueError('unexpected ciphertext length or component count')
        view = memoryview(words)
        for i in range(ncomp):
            for j, q in enumerate(basis.primes):
                start = i * basis.size + j * self.N
                if max(view[start:start + self.N]) >= q:
                    raise ValueError('noncanonical ciphertext residue')
        acc = words[-basis.size:]
        for i in reversed(range(ncomp - 1)):
            acc = basis.op(MADD, acc, basis.s_ntt, words[i*basis.size:(i+1)*basis.size])
        return _decode(basis.op(INTT, acc), basis.primes, self.N, float(scale))

    def _check_key(self, kind, g):
        if not (kind == 'relin' and g is None or type(g) is int and 0 < g < 2*self.N and
                (kind == 'rot' and g % 4 == 1 or kind == 'conj' and g == 2*self.N-1)):
            raise ValueError(f'invalid EVK kind / Galois element: {(kind, g)!r}')

    def _evk_chunks(self, kind, g):
        self._check_key(kind, g)
        basis = self._basis(self._extended)
        s = basis.s_ntt
        relin = kind == 'relin'
        if relin not in self._scaled_sources:
            p = prod(self._p)
            factors = array(self._code)
            for q in self._extended:
                factors.extend(array(self._code, [p % q]) * self.N)
            src = basis.op(MUL, s, s) if relin else s
            self._scaled_sources[relin] = basis.op(MUL, src, factors)
        scaled = memoryview(self._scaled_sources[relin])
        dst = s if relin else basis.op(AUTOMORPHISM_NTT, s, arg=pow(g, -1, 2*self.N))
        for d, digit in enumerate(self._digits):
            msg = array(self._code, [0]) * basis.size
            msg_view = memoryview(msg)
            for q in digit:
                off = self._extended.index(q) * self.N
                msg_view[off:off+self.N] = scaled[off:off+self.N]
            label = f'hefra:ckks:evk:v1:{self.seed}:{self.N}:{kind}:{g}:{d}'
            b, a = map(memoryview, _rlwe(basis, msg, dst, label))
            for off in range(0, basis.size, self.N):
                yield b[off:off+self.N]
                yield a[off:off+self.N]

    def evk_blob(self, kind, galois_elt=None):
        """Full v0 key: [original digit][Q || P limb][b,a][coefficient]."""
        return b''.join(self._evk_chunks(kind, galois_elt))

    def provision_evks(self, evk_records, evk_dir, *, expected_digests=None, workers=None):
        """Verify warm content-addressed files, or derive/publish them atomically."""
        root = Path(evk_dir).resolve()
        index_dir = root / '.index'
        index_dir.mkdir(parents=True, exist_ok=True)
        size = 2 * self.N * len(self._digits) * len(self._extended) * array(self._code).itemsize
        namespace = json.dumps([1, self._spec, self.residue_format, self.seed], sort_keys=True)
        names, ids, pending = {}, {}, []
        for record in evk_records:
            name, kind, g = record['key_name'], record['kind'], record.get('galois_elt')
            self._check_key(kind, g)
            if name in names:
                if names[name] != (kind, g):
                    raise ValueError(f'conflicting EVK records for {name!r}')
                continue  # the Stage 1 manifest may reference one key at many levels
            names[name] = kind, g
            spec_id = sha256(f'{namespace}:{kind}:{g}'.encode()).hexdigest()
            pointer = index_dir / spec_id  # one short index entry per spec; concurrent writers never lose siblings
            if expected_digests is not None:
                digest = expected_digests.get(name)
                if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
                    raise ValueError(f'missing or invalid expected EVK digest for {name!r}')
            else:
                try:
                    entry = pointer.read_bytes().strip()
                    digest = entry.decode('ascii') if re.fullmatch(b'[0-9a-f]{64}', entry) else None
                except FileNotFoundError:
                    digest = None
            if digest and _valid_file(root / (digest + '.bin'), size, digest):
                ids[name] = digest
                if expected_digests is not None:
                    _index(pointer, digest)  # e.g. a bundled key first seen via a pinned digest
            else:
                pending.append((name, kind, g, digest if expected_digests is not None else None, pointer))

        limit = min(16, os.cpu_count() or 4) if workers is None else index(workers)
        if len(pending) >= 4 and limit > 1:
            with ProcessPoolExecutor(max_workers=min(limit, len(pending)), mp_context=mp.get_context('spawn'),
                                     initializer=_init_worker,
                                     initargs=(self._spec, self.residue_format, self.seed, self._runtime().path)) as pool:
                ids.update(pool.map(_store_worker, pending))
        else:
            ids.update(_store(self, task) for task in pending)
        return ids, {('evk', d): str(root / (d + '.bin')) for d in ids.values()}


def _valid_file(path, size, digest):
    try:
        with path.open('rb') as f:
            if os.fstat(f.fileno()).st_size != size:
                return False
            h = sha256()
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                h.update(chunk)
            return h.hexdigest() == digest
    except FileNotFoundError:
        return False


def _index(pointer, digest):
    f = NamedTemporaryFile(dir=pointer.parent, delete=False)
    temp = Path(f.name)
    try:
        with f:
            f.write((digest + '\n').encode('ascii'))
        os.replace(temp, pointer)
    finally:
        temp.unlink(missing_ok=True)


def _store(client, task):
    name, kind, g, expected, pointer = task
    root = pointer.parent.parent
    h = sha256()
    f = NamedTemporaryFile(dir=root, delete=False)
    temp = Path(f.name)
    try:
        with f:
            for chunk in client._evk_chunks(kind, g):
                h.update(chunk)
                f.write(chunk)
        digest = h.hexdigest()
        if expected is not None and digest != expected:
            raise ValueError(f'EVK digest mismatch for {name!r}: generated {digest}, expected {expected}')
        os.replace(temp, root / (digest + '.bin'))
        _index(pointer, digest)
    finally:
        temp.unlink(missing_ok=True)
    return name, digest


_worker_client = None


def _init_worker(spec, fmt, seed, runtime_path):
    global _worker_client
    _worker_client = CkksClient(spec, fmt, seed=seed, runtime_lib=runtime_path)


def _store_worker(task):
    # No multi-MB result (or live native pointer) crosses the IPC boundary.
    return _store(_worker_client, task)
