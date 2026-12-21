"""Deterministic CKKS benchmark fixtures. Public seeds are NOT production keys.

With an explicit runtime path this module is standalone (including under -IS).
When loading a copy via spec_from_file_location, register the module in
sys.modules before exec_module so process-pool workers can unpickle its name.
"""
from array import array
import cmath
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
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
import stat
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import NamedTuple, Optional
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
            from hefra._native.ffi import _runtime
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


def _sparse_weight(keyset, n):
    match = type(keyset) is str and re.fullmatch(r'boot_sparse_h(2|4|8|16|32|48|64)', keyset)
    if not match or (h := int(match[1])) > n or (h < 32 and n >= 1024):
        raise ValueError(f'invalid sparse EVK keyset {keyset!r} for N={n}')
    return h


def _sparse(label, n, h):
    # N is a power of two. Reject repeats, assigning an independent sign to
    # each accepted index; positions and signs never consume the same tape.
    signs = shake_256(f'{label}:signs'.encode('ascii')).digest(h)
    coeff = [0] * n
    used = block = 0
    while used < h:
        raw = shake_256(f'{label}:support:{block}'.encode('ascii')).digest(4*h)
        for word in memoryview(raw).cast('I'):
            i = word & (n - 1)
            if not coeff[i]:
                coeff[i] = 2 * (signs[used] & 1) - 1
                used += 1
                if used == h:
                    break
        block += 1
    return tuple(coeff)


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


class _Storage(NamedTuple):
    q: tuple
    p: tuple
    partition: tuple  # entire global Q partition
    ids: tuple  # retained original row IDs, never renumbered by the projection
    context_id: Optional[str] = None
    scheme_id: Optional[str] = None
    changed: bool = False


class _Key(NamedTuple):
    kind: str
    g: Optional[int]
    storage: _Storage
    # All legacy keyset aliases use the original main-secret fixture.
    src: str = 'ks0'
    dst: str = 'ks0'


def _ints(values):
    if type(values) is not list or not values or not all(type(x) is int for x in values):
        raise ValueError('expected a nonempty integer list in EVK record')
    return tuple(values)


def _digest(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _active_ids(partition, work):
    return tuple(i for i, row in enumerate(partition) if any(q in work for q in row))


@contextmanager
def _evk_destination(out_dir):
    """All-or-nothing publication, never merge untrusted files into an existing cache."""
    dest = Path(out_dir)
    if dest.is_symlink() or (dest.exists() and (not dest.is_dir() or any(dest.iterdir()))):
        raise ValueError('EVK destination must be absent or an empty directory')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix='.evk-') as tmp:
        root = Path(tmp) / 'publish'
        root.mkdir(mode=0o700)
        yield root
        root.rename(dest)


def _evk_input(path, size=None):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError('expected a regular EVK file')
    f = os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb')
    st = os.fstat(f.fileno())
    if not stat.S_ISREG(st.st_mode) or (size is not None and st.st_size != size):
        f.close()
        raise ValueError('EVK file length or type mismatch')
    return f


def _evk_copy(src, out, size, expected, shard):
    key = sha256()
    while size:
        chunk = src.read(min(size, 1 << 20))
        if not chunk:
            raise ValueError('truncated EVK payload')
        key.update(chunk)
        shard.update(chunk)
        out.write(chunk)
        size -= len(chunk)
    if key.hexdigest() != expected:
        raise ValueError('EVK key digest mismatch')


def _evk_index(shards):
    return json.dumps(dict(version=1, shards=shards), sort_keys=True, separators=(',', ':')).encode('ascii')


def pack_evk_mounts(mounts, out_dir, *, shard_bytes=256 << 20):
    """Pack only explicitly approved ('evk', SHA-256) mounts, never the client cache.

    Returns the distribution directory. No logical bindings, seeds, generation
    index, source paths or secrets travel with the keys. Shards do not split keys.
    """
    if not isinstance(mounts, Mapping) or type(shard_bytes) is not int or shard_bytes <= 0:
        raise ValueError('expected EVK mounts and a positive shard size')
    sources = {}
    for identity, path in mounts.items():
        if (type(identity) is not tuple or len(identity) != 2 or identity[0] != 'evk'
                or not _digest(identity[1])):
            raise ValueError('expected only (evk, SHA-256) mounts')
        sources[identity[1]] = Path(path)
    shards = []
    for digest, path in sorted(sources.items()):
        st = path.lstat()
        if not stat.S_ISREG(st.st_mode) or not st.st_size:
            raise ValueError('expected a nonempty regular EVK file')
        if not shards or shards[-1]['byte_len'] + st.st_size > shard_bytes:
            shards.append(dict(name=f'shard-{len(shards):03d}.pack', byte_len=0, keys=[]))
        shards[-1]['keys'].append(dict(sha256=digest, size=st.st_size))
        shards[-1]['byte_len'] += st.st_size

    def write(record):
        shard = sha256()
        with (root / record['name']).open('xb') as out:
            for key in record['keys']:
                h, n = key['sha256'], key['size']
                with _evk_input(sources[h], n) as src:
                    _evk_copy(src, out, n, h, shard)
                    if src.read(1):
                        raise ValueError('EVK length changed during packing')
            os.fchmod(out.fileno(), 0o444)
        return dict(record, sha256=shard.hexdigest())

    with _evk_destination(out_dir) as root, ThreadPoolExecutor(max_workers=4) as pool:
        with (root / 'evk.pack').open('xb') as out:
            out.write(_evk_index(list(pool.map(write, shards))))
            os.fchmod(out.fileno(), 0o444)
    return Path(out_dir)


def unpack_evk_mounts(pack_dir, out_dir):
    """Verify and extract read-only EVKs. A digest is NOT publisher authorization.

    Only use the returned content-ID mapping with an independently trusted plan
    or pinned keyset. Never populate the generation cache's name/spec index.
    """
    source = Path(pack_dir)
    if not stat.S_ISDIR(source.lstat().st_mode):
        raise ValueError('expected a regular EVK pack directory')
    with _evk_input(source / 'evk.pack') as f:
        raw = f.read()
    index = json.loads(raw)
    if (type(index) is not dict or type(index.get('shards')) is not list
            or raw != _evk_index(index['shards'])):
        raise ValueError('invalid EVK pack index')
    shards = index['shards']
    paths, mounts = {'evk.pack'}, {}
    for i, record in enumerate(shards):
        if (type(record) is not dict or record.keys() != {'name', 'byte_len', 'sha256', 'keys'}
                or record['name'] != f'shard-{i:03d}.pack' or not _digest(record['sha256'])
                or type(record['byte_len']) is not int or type(record['keys']) is not list or not record['keys']):
            raise ValueError('invalid EVK shard record')
        paths.add(record['name'])
        size = 0
        for item in record['keys']:
            if (type(item) is not dict or item.keys() != {'sha256', 'size'} or not _digest(item['sha256'])
                    or type(item['size']) is not int or item['size'] <= 0 or ('evk', item['sha256']) in mounts):
                raise ValueError('invalid or duplicate EVK key record')
            size += item['size']
            mounts['evk', item['sha256']] = str(Path(out_dir) / (item['sha256'] + '.bin'))
        if size != record['byte_len']:
            raise ValueError('invalid EVK shard length')
    if set(os.listdir(source)) != paths:
        raise ValueError('unexpected or missing EVK pack files')

    def extract(record):
        shard = sha256()
        with _evk_input(source / record['name'], record['byte_len']) as src:
            for item in record['keys']:
                h = item['sha256']
                with (root / (h + '.bin')).open('xb') as out:
                    _evk_copy(src, out, item['size'], h, shard)
                    os.fchmod(out.fileno(), 0o444)
            if src.read(1) or shard.hexdigest() != record['sha256']:
                raise ValueError('EVK shard length or digest mismatch')

    with _evk_destination(out_dir) as root, ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(extract, shards):
            pass
    return mounts


pack_evks = pack_evk_mounts
unpack_evks = unpack_evk_mounts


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
        # A standalone deployment may carry only the public arithmetic fields.
        # Gate 1B, not this reduced spec, checks the full context binding.
        self._context_id = (ctx_spec.get('context_id') if isinstance(ctx_spec, dict)
                            else getattr(ctx_spec, 'context_id', None))
        self.N = spec['N']
        self._q = tuple(spec['working_prime_universe'])
        self._p = tuple(spec['ordered_P'])
        self._extended = self._q + self._p
        self._digits = tuple(map(tuple, spec['digit_partition']))
        flat = [q for digit in self._digits for q in digit]
        if (not 2 <= self.N <= 1 << 31 or self.N & (self.N - 1) or not self._q
                or len(set(self._extended)) != len(self._extended)
                or any(not 2 < p < (1 << (32 if self._fmt == 1 else 60)) for p in self._extended)
                or not all(self._digits) or sorted(flat) != sorted(self._q)):
            raise ValueError('invalid degree, modulus universe, or digit partition')
        self._full = _Storage(self._q, self._p, self._digits, tuple(range(len(self._digits))))
        self.sk = tuple(_ternary(f'hefra:ckks:sk:v1:{self.seed}:{self.N}', self.N))
        self._path = None if runtime_lib is None else str(Path(runtime_lib).resolve(strict=True))
        self._rt = None
        self._bases = {}
        self._scaled_sources = {}
        self._sparse_secrets = {}

    def secret_coefficients(self, keyset='ks0'):
        """Offline diagnostics only: the immutable signed benchmark secret."""
        if keyset == 'ks0':
            return self.sk
        h = _sparse_weight(keyset, self.N)
        if keyset not in self._sparse_secrets:
            label = f'hefra:ckks:sk:sparse:v1:{self.seed}:{self.N}:{keyset}'
            self._sparse_secrets[keyset] = _sparse(label, self.N, h)
        return self._sparse_secrets[keyset]

    def _secret_ntt(self, basis, keyset):
        if keyset == 'ks0':
            return basis.s_ntt
        return basis.op(COEFF_TO_NTT, array('q', self.secret_coefficients(keyset)))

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

    def _decrypt_coeff(self, flat_words, basis, ncomp, keyset):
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
        s = self._secret_ntt(basis, keyset)
        acc = words[-basis.size:]
        for i in reversed(range(ncomp - 1)):
            acc = basis.op(MADD, acc, s, words[i*basis.size:(i+1)*basis.size])
        return basis.op(INTT, acc)

    def decrypt(self, flat_words, basis, scale, *, ncomp=2):
        basis = self._working(basis)
        coeff = self._decrypt_coeff(flat_words, basis, ncomp, 'ks0')
        return _decode(coeff, basis.primes, self.N, float(scale))

    def phase(self, flat_words, basis, *, keyset='ks0'):
        """Exact centered coefficients of c0 + c1*s; no scaling or slot decoding."""
        basis = self._working(basis)
        coeff = self._decrypt_coeff(flat_words, basis, 2, keyset)
        return list(_centered(coeff, basis.primes, self.N))

    def _check_key(self, kind, g):
        if not (kind == 'relin' and g is None or type(g) is int and 0 < g < 2*self.N and
                (kind == 'rot' and g % 4 == 1 or kind == 'conj' and g == 2*self.N-1)):
            raise ValueError(f'invalid EVK kind / Galois element: {(kind, g)!r}')

    def _storage(self, raw):
        fields = {'version', 'context_id', 'scheme_id', 'storage_Q', 'ordered_P', 'digit_partition', 'digit_ids'}
        if (type(raw) is not dict or raw.keys() != fields or type(raw['version']) is not int or raw['version'] != 1
                or not _digest(raw['context_id']) or not _digest(raw['scheme_id'])
                or type(raw['digit_partition']) is not list or not raw['digit_partition']):
            raise ValueError('invalid EVK storage v1 schema')
        q, p, ids = map(_ints, (raw['storage_Q'], raw['ordered_P'], raw['digit_ids']))
        partition = tuple(map(_ints, raw['digit_partition']))
        changed = p != self._p or partition != self._digits
        width = len(partition[0])
        # Only the fixed scheme may have irregular original rows. A .wW
        # suffix always means consecutive width-W chunks of the global Q.
        if (q != tuple(m for m in self._q if m in q) or p != self._p[:len(p)]
                or (changed and partition != tuple(self._q[i:i+width] for i in range(0, len(self._q), width)))
                or ids != _active_ids(partition, q)):
            raise ValueError('invalid EVK storage basis, partition or original digit IDs')
        # Scheme identity includes the entire working universe, never the file's Q subset.
        scheme = dict(context_id=raw['context_id'], storage_Q=self._q, ordered_P=p,
                      digit_partition=partition, gadget='hybrid-crt-idempotent')
        scheme_id = sha256(json.dumps(scheme, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if raw['scheme_id'] != scheme_id:
            raise ValueError('EVK scheme digest mismatch')
        return _Storage(q, p, partition, ids, raw['context_id'], scheme_id, changed)

    def _cross_key(self, record, storage):
        src, dst = record['src'], record['dst']
        inbound = src == 'ks0'
        if (record['galois_elt'] is not None or record['keyset'] != src
                or (not inbound and dst != 'ks0')):
            raise ValueError('invalid cross EVK direction, keyset or Galois element')
        _sparse_weight(dst if inbound else src, self.N)
        levels = self._spec['basis_at_level']
        if (len(self._q) <= 2 or len(self._p) <= 2 or not levels
                or tuple(levels[0]) != self._q[:2] or tuple(levels[-1]) != self._q):
            raise ValueError('cross EVK requires a Q2 bottom, full top and more than two P primes')
        name = f'{src}.cross.{dst}'
        if inbound:
            # _storage already requires global contiguous rows for a changed
            # scheme. Never generate a wider inbound key, even as a cache file.
            if (storage.q != self._q[:2] or storage.p != self._p[:2]
                    or storage.partition[0] != self._q[:2] or storage.ids != (0,)):
                raise ValueError('inbound cross EVK requires Q2/P2/w2')
            name += '.p2.w2'
        elif storage.changed or storage.q != self._q:
            raise ValueError('outbound cross EVK requires fixed full Q and P')
        if record['key_name'] != name:
            raise ValueError('cross EVK name mismatch')
        return _Key('cross', None, storage, src, dst)

    def _check_site(self, record, key):
        storage = key.storage
        if key.kind == 'cross':
            src, dst = key.src, key.dst
        else:
            src, dst = ('s^2', 's') if key.kind == 'relin' else ('s', 'inv_sigma_s')
        if (record['ctx'] != 'ctx0' or (record['src'], record['dst'], record['dir']) != (src, dst, src+'->'+dst)):
            raise ValueError('EVK context or direction mismatch')
        basis = _ints(record['basis'])
        work = basis[:-len(storage.p)]
        if (not storage.p or work != tuple(q for q in storage.q if q in work)
                or list(work) not in self._spec['basis_at_level'] or basis != work + storage.p
                or (key.kind == 'cross' and work != storage.q)
                or _ints(record['active_digits']) != _active_ids(storage.partition, work)):
            raise ValueError('EVK working level, P or active digit mismatch')
        if storage.changed or key.kind == 'cross':
            # Test the digit as actually used at this site, not the union of
            # several sites or the inactive portion of a global digit.
            p = prod(storage.p)
            if any(prod(q for q in row if q in work) >= p for row in storage.partition):
                raise ValueError('EVK P product must exceed every active digit product')
        return work

    def _keys(self, records, expected_digests):
        """Validate every reference before deduplication or any cache lookup."""
        if expected_digests is not None and not isinstance(expected_digests, Mapping):
            raise ValueError('expected a mapping of EVK digests')
        keys, uses = {}, {}
        context_id = self._context_id
        site = {'ctx', 'keyset', 'basis', 'active_digits', 'src', 'dst', 'dir'}
        fields = site | {'key_name', 'kind', 'galois_elt', 'storage', 'expected_sha256', 'byte_length'}
        for r in records:
            if type(r) is not dict or not {'key_name', 'kind'} <= r.keys() <= fields:
                raise ValueError('invalid EVK record')
            name, kind, g = r['key_name'], r['kind'], r.get('galois_elt')
            if type(name) is not str:
                raise ValueError('invalid EVK logical name')
            # Legacy packs can have just a name, kind and Galois element.
            # Cross keys always need both an explicit layout and a full site.
            has_site = 'storage' in r or not site.isdisjoint(r)
            if kind == 'cross' and 'storage' not in r:
                raise ValueError('cross EVK requires storage')
            if has_site and (not site <= r.keys() or 'galois_elt' not in r):
                raise ValueError('incomplete EVK site record')
            storage = self._storage(r['storage']) if 'storage' in r else self._full
            if storage.context_id is not None:
                if context_id is not None and context_id != storage.context_id:
                    raise ValueError('EVK context ID mismatch')
                context_id = storage.context_id
            if kind == 'cross':
                key = self._cross_key(r, storage)
            else:
                self._check_key(kind, g)
                if storage.context_id is not None and kind == 'rot' and g == 1:
                    raise ValueError('identity rotation does not require an EVK')
                suffix = f'.{kind}' + ('' if g is None else f'.{g}')
                if storage.changed:
                    suffix += f'.p{len(storage.p)}.w{len(storage.partition[0])}'
                keyset = r.get('keyset', name[:-len(suffix)])
                if (type(keyset) is not str or not re.fullmatch('[A-Za-z_][A-Za-z0-9_.@-]*', keyset)
                        or keyset.startswith('boot_sparse_') or name != keyset + suffix):
                    raise ValueError('EVK keyset or logical name mismatch')
                key = _Key(kind, g, storage)
            if has_site:
                work = self._check_site(r, key)
                uses.setdefault(name, set()).update(work)
            size = 2 * self.N * len(storage.ids) * (len(storage.q) + len(storage.p)) * array(self._code).itemsize
            if 'byte_length' in r and (type(r['byte_length']) is not int or r['byte_length'] != size):
                raise ValueError('EVK byte length mismatch')
            pin = r.get('expected_sha256') if expected_digests is None else expected_digests.get(name)
            if ((expected_digests is not None or 'expected_sha256' in r) and not _digest(pin)
                    or r.get('expected_sha256', pin) != pin):
                raise ValueError(f'missing or invalid expected EVK digest for {name!r}')
            entry = key, size, pin
            if keys.setdefault(name, entry) != entry:
                raise ValueError(f'conflicting EVK records for {name!r}')
        for name, (key, _, _) in keys.items():
            if key.storage.context_id is not None and set(key.storage.q) != uses[name]:
                raise ValueError(f'EVK storage Q must exactly cover all uses of {name!r}')
        return keys

    def _evk_chunks(self, key, name):
        kind, g, storage, src, dst = key
        basis = self._basis(storage.q + storage.p)
        relin = kind == 'relin'
        source = src, relin, basis.primes
        if source not in self._scaled_sources:
            p = prod(storage.p)
            factors = array(self._code)
            for q in basis.primes:
                factors.extend(array(self._code, [p % q]) * self.N)
            s = self._secret_ntt(basis, src)
            self._scaled_sources[source] = basis.op(MUL, basis.op(MUL, s, s) if relin else s, factors)
        scaled = memoryview(self._scaled_sources[source])
        target = self._secret_ntt(basis, dst)
        if g is not None:
            target = basis.op(AUTOMORPHISM_NTT, target, arg=pow(g, -1, 2*self.N))
        # Both cross directions need their own tapes, even on a fixed exit.
        # Ordinary layout-only projections retain the v0 random tape.
        if kind == 'cross':
            label = (f'hefra:ckks:evk:cross:v1:{self.seed}:{self.N}:{storage.context_id}:'
                     f'{src}:{dst}:{storage.scheme_id}:{name}')
        elif storage.changed:
            label = f'hefra:ckks:evk:v2:{self.seed}:{self.N}:{storage.scheme_id}:{name}'
        else:
            label = f'hefra:ckks:evk:v1:{self.seed}:{self.N}:{kind}:{g}'
        for d in storage.ids:
            msg = array(self._code, [0]) * basis.size
            msg_view = memoryview(msg)
            for j, q in enumerate(storage.q):
                if q in storage.partition[d]:
                    off = j * self.N
                    msg_view[off:off+self.N] = scaled[off:off+self.N]
            b, a = map(memoryview, _rlwe(basis, msg, target, f'{label}:{d}'))
            for off in range(0, basis.size, self.N):
                yield b[off:off+self.N]
                yield a[off:off+self.N]

    def evk_blob(self, kind, galois_elt=None):
        """Full v0 key: [original digit][Q || P limb][b,a][coefficient]."""
        self._check_key(kind, galois_elt)
        return b''.join(self._evk_chunks(_Key(kind, galois_elt, self._full), None))

    def provision_evks(self, evk_records, evk_dir, *, expected_digests=None, workers=None):
        """Verify warm files, or derive/publish them atomically.

        Pass every Stage 1 use of a compact key: storage_Q covers exactly
        their ordered union. Records without storage select the full v0 key;
        cross-keyset references always require explicit storage.
        """
        keys = self._keys(evk_records, expected_digests)
        root = Path(evk_dir).resolve()
        index_dir = root / '.index'
        index_dir.mkdir(parents=True, exist_ok=True)
        namespace = json.dumps([1, self._spec, self.residue_format, self.seed], sort_keys=True)
        ids, pending = {}, []
        for name, (key, size, pin) in keys.items():
            storage = key.storage
            # Preserve the legacy index. The compact index binds both the
            # cryptographic scheme and the physical axes, even for equal sizes.
            compact = storage.context_id is not None
            spec = (json.dumps([namespace, 'storage-v1', name, storage]) if compact
                    else f'{namespace}:{key.kind}:{key.g}')
            pointer = index_dir / sha256(spec.encode()).hexdigest()
            # Preserve v0's bundled-file fast path. A compact pin alone is
            # not a spec binding; a cold index must be established by generation.
            bundled = pin is not None and not compact
            digest = pin if bundled else _read_index(pointer, compact)
            if digest and pin in (None, digest) and _valid_file(root / (digest + '.bin'), size, digest):
                ids[name] = digest
                if bundled:
                    _index(pointer, digest, compact=False)
            else:
                pending.append((name, key, pin, pointer))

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


def _index_entry(pointer, digest, compact):
    # Catch accidentally swapped compact entries, even at identical extents.
    # Like the surrounding cache, this checksum is not a publisher signature.
    if compact:
        digest += ' ' + sha256(f'{pointer.name}:{digest}'.encode()).hexdigest()
    return digest.encode('ascii')


def _read_index(pointer, compact):
    try:
        entry = pointer.read_bytes().strip()
    except FileNotFoundError:
        return None
    if re.fullmatch(b'[0-9a-f]{64}', entry[:64]):
        digest = entry[:64].decode('ascii')
        if entry == _index_entry(pointer, digest, compact):
            return digest
    return None


def _index(pointer, digest, compact):
    f = NamedTemporaryFile(dir=pointer.parent, delete=False)
    temp = Path(f.name)
    try:
        with f:
            f.write(_index_entry(pointer, digest, compact) + b'\n')
        os.replace(temp, pointer)
    finally:
        temp.unlink(missing_ok=True)


def _store(client, task):
    name, key, expected, pointer = task
    root = pointer.parent.parent
    h = sha256()
    f = NamedTemporaryFile(dir=root, delete=False)
    temp = Path(f.name)
    try:
        with f:
            for chunk in client._evk_chunks(key, name):
                h.update(chunk)
                f.write(chunk)
        digest = h.hexdigest()
        if expected is not None and digest != expected:
            raise ValueError(f'EVK digest mismatch for {name!r}: generated {digest}, expected {expected}')
        os.replace(temp, root / (digest + '.bin'))
        _index(pointer, digest, compact=key.storage.context_id is not None)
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
