"""Plan whole-slot parameter loads from verified native RNS SSA.

Immutable data lives at ``<store>/<scope>/<key>.bin``; PARAM_INDEX and the
ordered ``manifest.json`` contain no payloads or Stage 1 paths. The runtime
mounts a regular file of exactly ``byte_length`` bytes. Every slot is a
single span (src=dst=0), not a slice into an unprojected source object.

All keys, including EVKs, are the SHA-256 of the actual file. Stage 1 does
not possess evaluation keys: the caller supplies an independently provisioned
keyset catalog {logical key_name: content SHA-256}. A key is mounted ONCE,
not once per use/level. The full physical layout is the v0 EVK coordinate
order [original digit][Q||P limb][component=b,a][N]. Each key-switch kernel
projects its ordered active digit and limb coordinates at compile time.
"""
from collections.abc import Mapping
import errno
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import tempfile

from ..cache import ContentStore, canonical_json
from ..mlir import inspect_type
from ..stage1._native_data import scale_bits


_ROUTES = ('raw', 'coeff', 'pt', 'auto')


class ParamPlanner:
    def __init__(self, artifact, word_bytes, encode_route, param_store_dir, *, evk_content_ids=None, slot_bytes=None):
        if type(word_bytes) is not int or word_bytes not in (4, 8):
            raise ValueError('word_bytes must be 4 or 8')
        self.artifact = artifact
        self.ctx = artifact.context
        self.word_bytes = word_bytes
        self._keyset = dict(evk_content_ids or {})
        self._capacity = slot_bytes
        if slot_bytes is not None and (type(slot_bytes) is not int or slot_bytes <= 0):
            raise ValueError('slot byte capacity must be positive')
        self._directory = Path(param_store_dir) if param_store_dir is not None else None
        if self._directory is not None and self._directory.resolve().is_relative_to(artifact.root.resolve()):
            raise ValueError('parameter store must be outside the immutable Stage 1 artifact')
        self._prime_ids = {q: i for i, q in enumerate((*self.ctx.working_prime_universe, *self.ctx.ordered_P))}
        # Optional per-raw_id overrides; an unlisted constant takes the exact,
        # offline baseline. This also wins auto with no calibrated alternatives.
        self._route = dict(encode_route) if isinstance(encode_route, Mapping) else encode_route
        routes = self._route.values() if isinstance(self._route, dict) else (self._route,)
        if any(route not in _ROUTES for route in routes):
            raise ValueError('encode route must be raw, coeff, pt or auto')
        self.parameters = []
        self._indices = {}
        self._sources = {}
        self._encodes = {}

    def _add(self, scope, key, size, descriptor, source=None, evk=None):
        ident = (scope, key)
        # Only `descriptor` enters the PARAM_INDEX typed fields. Full keys
        # additionally carry off-wire information for the mount provider.
        rec = dict(scope=scope, key=key, byte_length=size, descriptor=descriptor)
        if evk is not None:
            rec.update(evk=evk, level=descriptor['level'])
        if ident in self._indices:
            idx = self._indices[ident]
            # ParamStore permits only one typed descriptor per (scope, ID).
            if rec != self.parameters[idx]:
                raise ValueError(f'{scope}/{key}: conflicting parameter mount descriptors')
            return idx
        idx = self._indices[ident] = len(self.parameters)
        self.parameters.append(rec)
        if source is not None:
            self._sources[idx] = source
        return idx

    def _rns(self, basis, *, extended=False):
        work = tuple(basis)
        if extended:
            p = self.ctx.ordered_P
            if not p or work[-len(p):] != p:
                raise ValueError('EVK requires an ordered working basis followed by P')
            work = work[:-len(p)]
        return dict(residue_format=f'canonical_u{8*self.word_bytes}_le',
                    level=self.ctx.basis_at_level.index(work), ordered_prime_ids=[self._prime_ids[q] for q in basis])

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
            key, length, path = self._reference(op, 'pt')
            if length != len(basis) * row_bytes:
                raise ValueError('pt_ref byte length does not match the selected residue format')
            return self._add('pt', key, length, self._encoding(ty['scale']) | self._rns(basis), path)

        name = op.attributes['key_name'].value
        basis = [*self.ctx.working_prime_universe, *self.ctx.ordered_P]
        digits = list(range(len(self.ctx.digit_partition)))
        evk = dict(key_name=name, keyset=ty['keyset'], kind=ty['evk_kind'], galois_elt=ty['galois_elt'],
                   src=ty['src'], dst=ty['dst'], active_digits=digits, basis=basis)
        key = self._keyset.get(name)
        if not isinstance(key, str) or len(key) != 64 or any(c not in '0123456789abcdef' for c in key):
            raise ValueError(f'{name}: supply the immutable EVK content SHA-256 in evk_content_ids')
        direction = {('s^2', 's'): 's2-to-s', ('s', 'inv_sigma_s'): 's-to-inv_sigma_s'}[ty['src'], ty['dst']]
        # Stage 1 logical names may contain '@' or exceed the wire's 255-char
        # name limit. Bind such keysets by digest instead of sanitizing them
        # lossily. The exact logical identity is still present in evk and key.
        keyset = ty['keyset']
        if '@' in keyset or len(keyset) > 255:
            keyset = sha256(canonical_json(['hefra:wire-keyset:v1', keyset])).hexdigest()
        desc = dict(context_id=self.ctx.context_id, keyset_id=keyset, gadget='hybrid-crt-idempotent',
                    evk_direction=direction, digit_ids=digits) | self._rns(basis, extended=True)
        return self._add('evk', key, 2 * len(digits) * len(basis) * row_bytes, desc, evk=evk)

    def encode(self, op):
        """Plan one constant encode; return (actual route, parameter slot)."""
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
            route = next((r for r, n in sizes.items() if self._capacity is None or n <= self._capacity), None)
            if route is None:
                raise ValueError('no encoding route fits slot byte capacity')
        else:
            route = requested
        if route == 'raw':
            # No read, round-trip, or padding here: compact f64 is itself the
            # operand. The encoder kernel zero-extends absent slots.
            return route, self._add(route, key, length, dict(dtype='f64_le', shape=[length // 8]), path)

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
            data = encode_constant(raw_bytes, scale, basis, self.ctx, self.word_bytes, route)
            expected = self.ctx.N * (8 if route == 'coeff' else len(basis)*self.word_bytes)
            if type(data) is not bytes or len(data) != expected:
                raise ValueError('constant encoder produced an invalid parameter blob')
            digest = sha256(data).hexdigest()
            self._encodes[cache_key] = self._add(route, digest, len(data), desc, data)
        return route, self._encodes[cache_key]

    def publish(self):
        """Publish immutable blobs first, then atomically replace the manifest.

        EVKs are mount requirements only. For a planning-only invocation with
        no directory, nothing is written. All published paths survive removal
        of the original Stage 1 artifact (never symlink into its directory).
        """
        if self._directory is None:
            return
        self._directory.mkdir(parents=True, exist_ok=True)
        for i, source in self._sources.items():
            rec = self.parameters[i]
            store = ContentStore(self._directory / rec['scope'])
            key, nbytes = rec['key'], rec['byte_length']
            dest = store.path(key)
            if dest.exists() or dest.is_symlink():
                store.validate(key, nbytes)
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
                store.put(BytesIO(source), expected_sha256=key, expected_size=nbytes)

        manifest = dict(version=1, context_id=self.ctx.context_id, word_bytes=self.word_bytes,
                        parameters=self.parameters)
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
