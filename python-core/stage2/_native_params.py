"""Plan immutable parameter loads from verified native RNS SSA.

Immutable data lives at ``<store>/<scope>/<key>.bin``; PARAM_INDEX and the
ordered ``manifest.json`` contain no payloads or Stage 1 paths. The runtime
mounts a regular file of exactly ``byte_length`` bytes. CUDA EVK slots may
be smaller: transfer spans gather the required rows from that same file.

All keys, including EVKs, are the SHA-256 of the actual file. Distinct typed
parameters may reference the same immutable file. Stage 1 does
not possess evaluation keys: the caller supplies an independently provisioned
keyset catalog {logical key_name: content SHA-256}. A key is mounted ONCE,
not once per use/level. The EVK file order is [stored digit][stored Q||P
limb][component=b,a][N]. Without explicit storage metadata it is the full
v0 layout. Device projections never change the mounted source identity.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import ctypes as ct
import errno
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import tempfile
from weakref import finalize

from ..cache import ContentStore, canonical_json
from ..mlir import inspect_type
from ..stage1._native_data import scale_bits
from ._native_math import require
from ._native_wire import parameter_entry, parameter_identity, slot_size


_ROUTES = ('raw', 'coeff', 'pt', 'auto')
SLAB_MAX_BYTES = 64 << 20
_CUDA_SPOOL_BYTES = 32 << 20  # Host-side catalogue threshold, independent of device slot capacity.


@lru_cache(maxsize=64)
def _zero_digest(length):
    # Never trust a file length as an allocation size. Only called for
    # validated compact slots or encoder results of known ring dimensions.
    block = bytes(min(length, 65536))
    digest = sha256()
    while length:
        digest.update(block[:length])
        length -= min(length, len(block))
    return digest.hexdigest()


def _align64(n):
    return (n + 63) & ~63


@dataclass(frozen=True, slots=True)
class _EvkSource:
    basis: tuple  # physical column -> prime value
    digits: tuple  # physical row -> original digit ID
    special: tuple
    partition: tuple

    def check_use(self, basis, active):
        require(self.special and tuple(basis[-len(self.special):]) == self.special,
                'KeySwitch requires the stored ordered P suffix')
        work = tuple(basis[:-len(self.special)])
        qs = set(work)
        require(work and work == tuple(q for q in self.basis[:-len(self.special)] if q in qs),
                'EVK storage does not cover the ordered working basis')
        require(tuple(active) == tuple(d for d, row in enumerate(self.partition) if qs.intersection(row)),
                'invalid original EVK digits for working basis')


def _evk_source(ctx, storage):
    """Resolve explicit Stage 1 coordinates, never infer a layout from the file size or use level."""
    q, p = ctx.working_prime_universe, ctx.ordered_P
    if storage is None:
        return _EvkSource(q + p, tuple(range(len(ctx.digit_partition))), p, ctx.digit_partition)

    fields = {'version', 'context_id', 'scheme_id', 'storage_Q', 'ordered_P', 'digit_partition', 'digit_ids'}
    require(isinstance(storage, dict) and set(storage) == fields and type(storage['version']) is int and
            storage['version'] == 1 and storage['context_id'] == ctx.context_id, 'invalid EVK storage metadata')
    scheme = storage['scheme_id']
    require(isinstance(scheme, str) and len(scheme) == 64 and all(c in '0123456789abcdef' for c in scheme),
            'invalid EVK storage scheme_id')

    def coords(row):
        require(isinstance(row, (list, tuple)) and row and all(type(x) is int for x in row),
                'invalid EVK storage coordinates')
        return tuple(row)

    work, special, digits = (coords(storage[k]) for k in ('storage_Q', 'ordered_P', 'digit_ids'))
    require(work == tuple(x for x in q if x in work) and special == p[:len(special)], 'invalid EVK storage basis')
    require(isinstance(storage['digit_partition'], (list, tuple)), 'invalid EVK storage partition')
    partition = tuple(map(coords, storage['digit_partition']))
    flat = tuple(x for row in partition for x in row)
    require(len(flat) == len(q) and set(flat) == set(q), 'invalid EVK storage partition')
    require(digits == tuple(i for i, row in enumerate(partition) if any(x in work for x in row)),
            'invalid EVK storage digit IDs')
    return _EvkSource(work + special, digits, special, partition)


@dataclass(frozen=True, slots=True)
class EvkLayout:
    basis: tuple  # compact row -> prime, including this key's P
    digits: tuple  # local digit -> original digit ID
    spans: tuple  # (source byte offset, length, destination byte offset)
    size: int


def project_evk(ctx, width, ranks, uses, storage=None):
    """Union live KS coordinates per digit owner, not per kernel ordinal.

    For nested Q bases this is the highest level actually used by each
    rank. Keep catalog order even for sparse bases and digit partitions.
    The target basis is NOT striped: each owner computes a full partial.
    """
    source = _evk_source(ctx, storage)
    needed = [(set(), set()) for _ in range(ranks)]
    for basis, active in uses:
        source.check_use(basis, active)
        for d in active:
            primes, digits = needed[d % ranks]
            primes.update(basis)
            digits.add(d)
    layouts = []
    pair = 2 * ctx.N * width  # [b,a][N]
    for primes, digits in needed:
        basis = tuple(q for q in source.basis if q in primes)
        spans, size = [], 0
        for row, d in enumerate(source.digits):
            if d not in digits:
                continue
            for j, q in enumerate(source.basis):
                if q not in primes:
                    continue
                src = (row * len(source.basis) + j) * pair
                if spans and spans[-1][0] + spans[-1][1] == src:
                    start, n, dst = spans[-1]
                    spans[-1] = (start, n + pair, dst)
                else:
                    spans.append((src, pair, size))
                size += pair
        layouts.append(EvkLayout(basis, tuple(sorted(digits)), tuple(spans), size))
    return tuple(layouts)


def _rank_layout(record, ranks, row_bytes):
    """Offsets within one item, and its actual extent (no trailing item padding)."""
    if record['scope'] == 'evk':
        return [(0, layout.size) for layout in record['_layouts']], slot_size(record)
    size = record['byte_length']
    if record['scope'] != 'pt':
        return [(0, size)] * ranks, size
    limbs = len(record['descriptor']['ordered_prime_ids'])
    if not limbs or limbs * row_bytes != size:
        raise ValueError('plaintext length does not match its RNS basis')
    slices, end = [], 0
    for rank in range(ranks):
        length = len(range(rank, limbs, ranks)) * row_bytes
        if length:
            start = _align64(end)
            slices.append((start, length))
            end = start + length
        else:
            slices.append((0, 0))
    return slices, end


@dataclass(frozen=True)
class _NarrowPT:
    """Replayable u64 source, not a cached array. Never reduce bad residues."""
    path: Path
    digest: str
    basis: tuple
    n: int

    def read(self):
        import numpy as np
        h = sha256()
        out = np.empty((len(self.basis), self.n), dtype='<u4')
        with self.path.open('rb') as src:
            for q, row in zip(self.basis, out, strict=True):
                data = src.read(8*self.n)
                if len(data) != 8*self.n:
                    raise ValueError('pt_ref: truncated u64 source')
                h.update(data)
                words = np.frombuffer(data, dtype='<u8')
                if words.max() >= q:
                    raise ValueError('pt_ref: noncanonical u64 residue')
                row[:] = words
            if src.read(1) or h.hexdigest() != self.digest:
                raise ValueError('pt_ref: immutable u64 source length or digest mismatch')
        return out.tobytes()


def _verified_bytes(record, source):
    size = record['byte_length']
    if isinstance(source, _NarrowPT):
        data = source.read()
    elif isinstance(source, Path):
        with source.open('rb') as f:
            data = f.read(size + 1)
    else:
        data = source
    if not isinstance(data, bytes) or len(data) != size or sha256(data).hexdigest() != record['key']:
        raise ValueError(f"{record['scope']}: immutable parameter payload length or digest mismatch")
    return data


class _EncodeCall(ct.Structure):
    # HefraRnsCall, runtime/include/hefra_rt/rns_kernels.h
    _fields_ = [(k, ct.c_uint32) for k in ('abi', 'size', 'op', 'arg', 'count')] + [
        (k, ct.c_void_p) for k in ('indices', 'a', 'b', 'c', 'out', 'out1')] + [('scale', ct.c_double)]


class _CoeffEncoder:
    """Use the existing certified CPU encoder for large offline slab catalogs.

    ONLINE_ENCODE optionally returns its exact i64 coefficients before the
    NTT. A single scratch modulus suffices; coefficients are independent of
    the requested working level. No GPU context or compiler-host probing.
    """
    def __init__(self, n, q, width):
        from .._native.ffi import _runtime
        lib = _runtime()
        ptr, u32 = ct.c_void_p, ct.c_uint32
        if ct.sizeof(_EncodeCall) != 80 or _EncodeCall.indices.offset != 24:
            raise RuntimeError('unsupported RNS encoder ABI')
        lib.hefra_rns_create.argtypes = [u32, u32, ct.POINTER(ct.c_uint64), u32, ct.POINTER(ptr)]
        lib.hefra_rns_create.restype = ct.c_int
        lib.hefra_rns_cpu.argtypes, lib.hefra_rns_cpu.restype = [ptr, ct.POINTER(_EncodeCall)], ct.c_int
        lib.hefra_rns_destroy.argtypes, lib.hefra_rns_destroy.restype = [ptr], None
        self.context = ptr()
        if lib.hefra_rns_create(n, 1, ct.byref(ct.c_uint64(q)), 1 if width == 4 else 2, ct.byref(self.context)):
            raise ValueError('cannot initialize the certified coefficient encoder')
        finalize(self, lib.hefra_rns_destroy, self.context)
        self.encode = lib.hefra_rns_cpu
        self.slots = (ct.c_double * (n // 2))()
        self.ntt = (ct.c_uint64 * n)()
        self.coeff = (ct.c_int64 * n)()

    def __call__(self, data, scale):
        length = ct.sizeof(self.slots)
        if not 0 < len(data) <= length or len(data) % 8:
            raise ValueError('invalid compact f64 slot length')
        ct.memmove(self.slots, data, len(data))
        ct.memset(ct.addressof(self.slots) + len(data), 0, length - len(data))
        call = _EncodeCall(abi=1, size=80, op=16, a=ct.addressof(self.slots), out=ct.addressof(self.ntt),
                           out1=ct.addressof(self.coeff), scale=scale)
        if rc := self.encode(self.context, ct.byref(call)):
            raise ValueError(f'coefficient encoder failed ({rc}); cannot certify i64 plaintext')
        return bytes(self.coeff)


class ParamPlanner:
    def __init__(self, artifact, word_bytes, encode_route, param_store_dir, *, evk_content_ids=None, slot_bytes=None,
                 prefer_coeff=False):
        if type(word_bytes) is not int or word_bytes not in (4, 8):
            raise ValueError('word_bytes must be 4 or 8')
        self.artifact = artifact
        self.ctx = artifact.context
        self.word_bytes = word_bytes
        self._keyset = dict(evk_content_ids or {})
        self._capacity = slot_bytes
        self._prefer_coeff = prefer_coeff
        self._payloads = {}
        self._coeff_encoder = None
        self._finalized = False
        if slot_bytes is not None and (type(slot_bytes) is not int or slot_bytes <= 0):
            raise ValueError('slot byte capacity must be positive')
        self._directory = Path(param_store_dir) if param_store_dir is not None else None
        if self._directory is not None and self._directory.resolve().is_relative_to(artifact.root.resolve()):
            raise ValueError('parameter store must be outside the immutable Stage 1 artifact')
        self._prime_ids = {q: i for i, q in enumerate((*self.ctx.working_prime_universe, *self.ctx.ordered_P))}
        self._evk_storage = {}
        for ref in getattr(artifact, 'manifest', {}).get('evks', ()):
            name, storage = ref['key_name'], ref.get('storage')
            require('storage' not in ref or isinstance(storage, dict), f'{name}: invalid EVK storage metadata')
            require(self._evk_storage.setdefault(name, storage) == storage, f'{name}: conflicting EVK storage layouts')
        # Optional per-raw_id overrides; an unlisted constant takes the exact,
        # offline baseline. This also wins auto with no calibrated alternatives.
        self._route = dict(encode_route) if isinstance(encode_route, Mapping) else encode_route
        routes = self._route.values() if isinstance(self._route, dict) else (self._route,)
        if any(route not in _ROUTES for route in routes):
            raise ValueError('encode route must be raw, coeff, pt or auto')
        self.parameters = []
        self._indices = {}
        self._sources = {}
        self._narrowed = {}
        self._slab_tmp = None
        self._encodes = {}
        self._qp = {}

    def _spool(self):
        if self._slab_tmp is None:
            if self._directory is not None:
                self._directory.mkdir(parents=True, exist_ok=True)
            self._slab_tmp = tempfile.TemporaryDirectory(dir=self._directory, prefix='.pt-')
        return ContentStore(Path(self._slab_tmp.name), durable=False)

    def stage_qp_plaintexts(self):
        """Consume once into a private spool; never reopen a checked Stage 1 PT."""
        import numpy as np
        from ..stage1 import consume_qp_plaintexts
        # Use the verified static ports, not the expanded call count or a
        # prefix guessed from byte_len. P retains its global prime IDs.
        special = self.ctx.ordered_P
        bases = {work + special for work in self.ctx.basis_at_level}
        pending = {r['pt_id']: (tuple(r['port']['basis']), r['port']['scale_bits'], r['sha256'])
                   for r in self.artifact.manifest['pt_blobs'] if tuple(r['port']['basis']) in bases}
        require(special and pending and not self._qp, 'expected unstaged C2S QP plaintexts')
        store = self._spool()
        for name, data in consume_qp_plaintexts(self.artifact):
            require(name in pending, 'unexpected or repeated C2S QP plaintext')
            basis, scale, digest = pending.pop(name)
            require(max(basis) < 1 << (8*self.word_bytes), 'QP basis exceeds target residue width')
            rows = np.frombuffer(data, dtype='<u8').reshape(len(basis), self.ctx.N)
            require(all(int(row.max()) < q for row, q in zip(rows, basis, strict=True)),
                    'noncanonical C2S QP residue')
            packed = data if self.word_bytes == 8 else rows.astype('<u4').tobytes()
            key = store.put_bytes(packed, expected_sha256=digest if self.word_bytes == 8 else None)
            self._qp[name] = (basis, scale, digest, key, store.path(key))
        require(not pending, 'missing C2S QP plaintext')

    def bind_evks(self, content_ids):
        if not isinstance(content_ids, Mapping) or self._keyset or self._finalized or self.parameters:
            raise ValueError('expected a content ID mapping before parameter linking')
        self._keyset = dict(content_ids)

    def _add(self, scope, key, size, descriptor, source=None, evk=None):
        if self._finalized:
            raise ValueError('parameter planning is already finalized')
        # Only `descriptor` enters the PARAM_INDEX typed fields. Full keys
        # additionally carry off-wire information for the mount provider.
        rec = dict(scope=scope, key=key, byte_length=size, descriptor=descriptor)
        if evk is not None:
            rec.update(evk=evk, level=descriptor['level'])
        ident = parameter_identity(parameter_entry(rec, size))
        if ident in self._indices:
            idx = self._indices[ident]
            if rec != self.parameters[idx]:
                raise ValueError(f'{scope}/{key}: conflicting off-wire parameter metadata')
            return idx
        idx = self._indices[ident] = len(self.parameters)
        self.parameters.append(rec)
        if source is not None:
            self._sources[idx] = self._payloads.setdefault((scope, key, size), source)
        return idx

    def _rns(self, basis, *, special=()):
        if special:
            # The source covers the highest frozen use, not necessarily the
            # highest one left after simplification. IDs stay catalog-global.
            work = set(basis[:-len(special)])
            level = max(i for i, b in enumerate(self.ctx.basis_at_level) if work.issuperset(b))
        else:
            level = self.ctx.basis_at_level.index(tuple(basis))
        return dict(residue_format=f'canonical_u{8*self.word_bytes}_le', level=level,
                    ordered_prime_ids=[self._prime_ids[q] for q in basis])

    def _encoding(self, scale):
        # Wire names cannot contain '/'. This name denotes the frozen CKKS
        # convention from CryptoContext; context_id also binds its full text.
        crypto = self.artifact.manifest['crypto_context']
        return dict(context_id=self.ctx.context_id, encoder_convention=crypto['encoder_convention'].replace('/', '.'),
                    slot_order=crypto['slot_map'], scale_bits=scale_bits(scale))

    def _reference(self, op, scope):
        key, length = op.attributes['sha256'].value, op.attributes['byte_len'].value
        return key, length, ContentStore(self.artifact.root / scope).validate(key, length)

    def external(self, op):
        """Return a stable slot index for an rns.pt_ref or an rns.evk_ref."""
        op = op.operation
        if op.name not in ('rns.pt_ref', 'rns.evk_ref'):
            raise ValueError(f'not an external PT/EVK reference: {op.name}')
        ty = inspect_type(op.results[0].type)
        basis = list(ty['basis'])
        row_bytes = self.ctx.N * self.word_bytes
        if op.name == 'rns.pt_ref':
            size = len(basis) * row_bytes
            special = self.ctx.ordered_P
            qp = special and tuple(basis[-len(special):]) == special
            if qp or (self._qp and op.attributes['pt_id'].value in self._qp):
                name = op.attributes['pt_id'].value
                require(name in self._qp, 'unverified C2S QP plaintext')
                expected, scale, digest, key, path = self._qp[name]
                require(tuple(basis) == expected and scale_bits(ty['scale']) == scale and
                        digest == op.attributes['sha256'].value and
                        op.attributes['byte_len'].value == 8*len(basis)*self.ctx.N, 'C2S QP handle changed')
                descriptor = self._encoding(ty['scale']) | self._rns(basis, special=special)
                return self._add('pt', key, size, descriptor, path)
            key, length, path = self._reference(op, 'pt')
            descriptor = self._encoding(ty['scale']) | self._rns(basis)
            if self.word_bytes == 4 and length == 2*size:
                if not basis or max(basis) >= 1 << 32:
                    raise ValueError('pt_ref: basis is not representable in u32')
                source = _NarrowPT(path, key, tuple(basis), self.ctx.N)
                if source not in self._narrowed:
                    self._narrowed[source] = sha256(source.read()).hexdigest()
                return self._add('pt', self._narrowed[source], size, descriptor, source)
            if length != size:
                raise ValueError('pt_ref byte length does not match the selected residue format')
            return self._add('pt', key, length, descriptor, path)

        name = op.attributes['key_name'].value
        require(name in self._evk_storage, f'{name}: missing EVK reference in Stage 1 manifest')
        storage = self._evk_storage[name]
        source = _evk_source(self.ctx, storage)
        source.check_use(basis, ty['active_digits'])
        basis, digits = list(source.basis), list(source.digits)
        evk = dict(key_name=name, keyset=ty['keyset'], kind=ty['evk_kind'], galois_elt=ty['galois_elt'],
                   src=ty['src'], dst=ty['dst'], active_digits=digits, basis=basis)
        gadget = 'hybrid-crt-idempotent'
        if storage is not None:
            # Equal coordinates need not imply equal digit partitions. Bind
            # the verified scheme in an existing typed wire identity field.
            gadget += '.v1.' + storage['scheme_id']
            evk['storage'] = storage
        key = self._keyset.get(name)
        if not isinstance(key, str) or len(key) != 64 or any(c not in '0123456789abcdef' for c in key):
            raise ValueError(f'{name}: supply the immutable EVK content SHA-256 in evk_content_ids')
        if ty['evk_kind'] == 'cross':
            direction = 'cross'
            keyset = sha256(canonical_json(['hefra:wire-cross:v1', ty['src'], ty['dst']])).hexdigest()
        else:
            direction = {('s^2', 's'): 's2-to-s', ('s', 'inv_sigma_s'): 's-to-inv_sigma_s'}[ty['src'], ty['dst']]
            keyset = ty['keyset']
        # Stage 1 logical names may contain '@' or exceed the wire's 255-char
        # name limit. Bind such keysets by digest instead of sanitizing them
        # lossily. The exact logical identity is still present in evk and key.
        if '@' in keyset or len(keyset) > 255:
            keyset = sha256(canonical_json(['hefra:wire-keyset:v1', keyset])).hexdigest()
        desc = dict(context_id=self.ctx.context_id, keyset_id=keyset, gadget=gadget,
                    evk_direction=direction, digit_ids=digits) | self._rns(basis, special=source.special)
        return self._add('evk', key, 2 * len(digits) * len(basis) * row_bytes, desc, evk=evk)

    def encode(self, op):
        """Assign a mount only for encodes still live after RNS simplification."""
        record = self._constant(op)
        return record[0], self._add(*record)

    def encodes_zero(self, op):
        """Check the chosen representation exactly, without reading raw-route data."""
        _, key, length, _, _ = self._constant(op)
        return key == _zero_digest(length)

    def _constant(self, op):
        op = op.operation
        if op.name != 'rns.encode_ckks':
            raise ValueError(f'not an rns.encode_ckks: {op.name}')
        raw = getattr(op.operands[0].owner, 'operation', None)
        if raw is None or raw.name != 'rns.raw_ref':
            raise ValueError('constant encoding requires a direct rns.raw_ref operand')
        requested = (self._route.get(raw.attributes['raw_id'].value, 'auto')
                     if isinstance(self._route, dict) else self._route)
        key, length, path = self._reference(raw, 'raw')
        pt = inspect_type(op.results[0].type)
        if requested == 'auto':
            # Prefer offline cryptographic work. Under a slot budget choose the
            # cheapest legal cut, never materializing all three representations.
            sizes = dict(pt=len(pt['basis'])*self.ctx.N*self.word_bytes, coeff=8*self.ctx.N, raw=length)
            # Large weight sets may opt into compact coefficient slabs. An
            # explicit route is never overridden by this heuristic.
            order = ('coeff', 'pt', 'raw') if self._prefer_coeff else ('pt', 'coeff', 'raw')
            route = next((r for r in order if self._capacity is None or sizes[r] <= self._capacity), None)
            if route is None:
                raise ValueError('no encoding route fits slot byte capacity')
        else:
            route = requested
        if route == 'raw':
            # No read, round-trip, or padding here: compact f64 is itself the
            # operand. The encoder kernel zero-extends absent slots.
            return route, key, length, dict(dtype='f64_le', shape=[length // 8]), path

        from ._native_kernels import encode_constant
        scale, basis = pt['scale'], tuple(pt['basis'])
        desc = self._encoding(scale)
        if route == 'pt':
            desc.update(self._rns(basis))
        # Coefficients do not depend on which level will receive mod-q/NTT.
        cache_key = route, key, desc['scale_bits'], basis if route == 'pt' else None
        if cache_key not in self._encodes:
            raw_bytes = path.read_bytes()
            if len(raw_bytes) != length or sha256(raw_bytes).hexdigest() != key:
                raise ValueError('immutable raw payload differs from Stage 1 digest')
            if route == 'coeff' and self._prefer_coeff and self.ctx.N >= 1024:
                if self._coeff_encoder is None:
                    self._coeff_encoder = _CoeffEncoder(self.ctx.N, basis[0], self.word_bytes)
                data = self._coeff_encoder(raw_bytes, scale)
            else:
                data = encode_constant(raw_bytes, scale, basis, self.ctx, self.word_bytes, route)
            expected = self.ctx.N * (8 if route == 'coeff' else len(basis)*self.word_bytes)
            if type(data) is not bytes or len(data) != expected:
                raise ValueError('constant encoder produced an invalid parameter blob')
            digest = sha256(data).hexdigest()
            payload = self._payloads.setdefault((route, digest, expected), data)
            self._encodes[cache_key] = route, digest, expected, desc, payload
        return self._encodes[cache_key]

    def check_capacity(self, extent):
        if self._capacity is not None and extent > self._capacity:
            raise ValueError('parameter does not fit slot byte capacity')

    def finalize_cuda(self, first_use, rank_count, pack_slabs):
        """Replace logical parameters with whole-slot mounts in first-use order.

        Offsets in the returned per-logical-ordinal slice table are relative to
        the start of the loaded slot. EVKs retain their full typed descriptor
        but each rank sees only its projected rows.
        """
        if self._finalized:
            raise ValueError('parameter planning is already finalized')
        if type(rank_count) is not int or not 1 <= rank_count <= 64:
            raise ValueError('expected 1..64 CUDA ranks')
        limit = min(SLAB_MAX_BYTES, self._capacity or SLAB_MAX_BYTES)
        row_bytes = self.ctx.N * self.word_bytes
        rank_slices, packed, aliases = {}, {}, {}
        groups = []  # first-use ordered mounts, each with its logical items
        open_slab, slab_end = None, 0
        for i in first_use:
            if type(i) is not int or not 0 <= i < len(self.parameters):
                raise ValueError(f'invalid logical parameter ordinal: {i!r}')
            if i in rank_slices:
                continue
            rec = self.parameters[i]
            spans, extent = _rank_layout(rec, rank_count, row_bytes)
            self.check_capacity(extent)
            if pack_slabs and rec['scope'] != 'evk':
                # A slab contains untyped bytes. Reuse the slice, not the
                # logical parameter, when the physical rank layout agrees.
                key = rec['scope'], rec['key'], tuple(spans)
                first = packed.setdefault(key, i)
                if first != i:
                    rank_slices[i] = rank_slices[first]
                    aliases[i] = first
                    continue
                if extent > limit:
                    raise ValueError('plaintext exceeds CUDA slab capacity')
                start = _align64(slab_end)
                if open_slab is None or start + extent > limit:
                    open_slab, start = [], 0
                    groups.append(open_slab)
                open_slab.append(i)
                slab_end = start + extent
            else:
                groups.append([i])
                start = 0
            rank_slices[i] = [(start + off, length) for off, length in spans]

        def mount_size(items):
            return max(off + length for off, length in rank_slices[items[-1]])

        # Decide before materializing the first mount. Count actual packed
        # extents (including alignment), not logical aliases or external EVKs.
        # Many small same-width slabs can also add up to a multi-GiB library.
        spool = bool(self._narrowed) or sum(
            mount_size(items) for items in groups if self.parameters[items[0]]['scope'] != 'evk'
        ) >= _CUDA_SPOOL_BYTES

        parameters, sources, indices, index_map = [], {}, {}, {}
        for items in groups:
            first = items[0]
            rec = self.parameters[first]
            scope = rec['scope']
            if scope == 'evk':
                source = None  # independently provisioned; never read or pack it
            elif not pack_slabs and (rank_count == 1 or scope != 'pt'):
                source = _verified_bytes(rec, self._sources[first])
            else:
                # Typed PT metadata describes canonical limb order, so even an
                # unpacked rank-grouped PT must be mounted as untyped bytes.
                size = mount_size(items)
                slab = bytearray(size)
                for i in items:
                    item = self.parameters[i]
                    data = memoryview(_verified_bytes(item, self._sources[i]))
                    spans = rank_slices[i]
                    if item['scope'] == 'pt' and rank_count > 1:
                        for rank, (dst, length) in enumerate(spans):
                            for j in range(length // row_bytes):
                                src = (rank + j * rank_count) * row_bytes
                                slab[dst:dst + row_bytes] = data[src:src + row_bytes]
                                dst += row_bytes
                    else:
                        dst, length = spans[0]
                        slab[dst:dst + length] = data
                source = bytes(slab)
                rec = dict(scope='raw', key=sha256(source).hexdigest(), byte_length=size, descriptor={})

            ident = parameter_identity(parameter_entry(rec, slot_size(rec)))
            if ident in indices:
                ordinal = indices[ident]
                if parameters[ordinal] != rec:
                    raise ValueError(f'{ident}: conflicting parameter mount descriptors')
            else:
                ordinal = indices[ident] = len(parameters)
                parameters.append(rec)
                # Pure planning still verifies and hashes the payload above,
                # but needs neither retained bytes nor a temporary store.
                if source is not None and self._directory is not None:
                    if spool:
                        tmp = self._spool()
                        tmp.put_bytes(source, expected_size=rec['byte_length'], verified_sha256=rec['key'])
                        source = tmp.path(rec['key'])
                    sources[ordinal] = source
            for i in items:
                index_map[i] = ordinal

        index_map.update((i, index_map[first]) for i, first in aliases.items())
        self._payloads.clear()
        self.parameters, self._sources, self._indices = parameters, sources, indices
        self._encodes.clear()
        self._finalized = True
        return index_map, rank_slices

    def publish(self):
        """Publish immutable blobs first, then atomically replace the manifest.

        EVKs are mount requirements only. For a planning-only invocation with
        no directory, nothing is written. All published paths survive removal
        of the original Stage 1 artifact (never symlink into its directory).
        """
        if self._directory is None:
            if self._slab_tmp is not None:
                self._slab_tmp.cleanup()
                self._slab_tmp = None
            return
        self._directory.mkdir(parents=True, exist_ok=True)
        synced_scopes = set()
        for i, source in self._sources.items():
            rec = self.parameters[i]
            scope = rec['scope']
            store = ContentStore(self._directory / scope, durable=False)
            synced_scopes.add(scope)
            key, nbytes = rec['key'], rec['byte_length']
            dest = store.path(key)
            if dest.exists() or dest.is_symlink():
                store.validate(key, nbytes)
                if isinstance(source, _NarrowPT) or self._slab_tmp is not None:
                    _verified_bytes(rec, dest)
            elif isinstance(source, _NarrowPT):
                store.put_bytes(_verified_bytes(rec, source), expected_size=nbytes, verified_sha256=key)
            elif isinstance(source, Path):
                store.directory.mkdir(exist_ok=True)
                try:
                    # The verified Stage 1 content store is immutable. A link
                    # onto its inode avoids reading multi-GB weights a second time.
                    os.link(source, dest, follow_symlinks=False)
                except FileExistsError:
                    pass  # A concurrent publisher won. Validate its file below.
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    with source.open('rb') as src:
                        store.put(src, expected_sha256=key, expected_size=nbytes)
                store.validate(key, nbytes)
            else:
                store.put_bytes(source, expected_sha256=key, expected_size=nbytes)
            if self._slab_tmp is not None:
                self._sources[i] = dest

        for scope in sorted(synced_scopes):
            ContentStore(self._directory / scope).sync()

        if self._slab_tmp is not None:
            self._slab_tmp.cleanup()
            self._slab_tmp = None
        manifest = dict(version=1, context_id=self.ctx.context_id, word_bytes=self.word_bytes,
                        parameters=[{k: v for k, v in p.items() if k != '_layouts'} for p in self.parameters])
        with tempfile.NamedTemporaryFile(dir=self._directory, prefix='.manifest-', delete=False) as f:
            tmp = Path(f.name)
            try:
                f.write(canonical_json(manifest))
                f.flush()
                os.fsync(f.fileno())
                f.close()
                os.replace(tmp, self._directory / 'manifest.json')
            finally:
                tmp.unlink(missing_ok=True)
