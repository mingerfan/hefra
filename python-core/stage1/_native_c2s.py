"""Fixed C2S specializations and the checked QP plaintext boundary.

The two hashes per layer pin the ordered c128 literals and the independently
certified u64 NTT encodings. Never learn either root from a proposal or disk.
The offline reproducer is benchmarks/ckks_bootstrap/q43_c2s_roots.py.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from itertools import batched
from threading import BoundedSemaphore
import math
import re

from ..cache import ContentStore, blob_reader, canonical_json
from ..mlir import ir
from ._native_contracts import _basis_attr
from ._native_data import Stage1Error, require, scale_bits
from ._native_keyswitch_scheme import KeySwitchScheme
from ._native_mlir import attr, unpack
from ._native_s2c_first import Q43, REAL_DROPS, REAL_EXIT, SIGNED512, SMALL, _angle_scale
from .nonlinear import digest


REGION_BINDING = 'hefra.region_binding'
PREFIX = '__hefra_region_'
POLICY = 'c2s.double-hybrid-c1-final-pair.v1'
BABY = 8
_ROOTS = {
    SMALL: (
        ('b47852eaa40bd62fa1993599c93db49e6872f41fc7bc37df0d18626430c25d2a',
         'fb59dba714e754e4bddea89e0f360bcbed84c0a2a4aa41595edea7b34f2d2dd5'),),
    SIGNED512: (
        ('5a8539062c1464a99b060a2f4e446ae34262f5baebd0bac75ad5d3f1f5307b46',
         'b70f0fd544a7d1986bdd2aee9bb72dd7c3359ae018b6b4638c30e9cd14e832bf'),
        ('ccf0cae815572a0a893e0701256301d3ae7ba52c224177d8e29855aebd34ff23',
         'b4574b204e1c51c00d9a40fc9f65e9f29e98bed1c8138b3df4f7a1dc1e583acf'),
        ('9db40b2c86cfad389563e70fe5b3dd44491daafccd761e2dbbd32e213731de09',
         'fb572e013995fe688f2f0f3fd01857bd40c03da9c98c0d1c1c2823e158f26b55')),
    Q43[0]: (
        ('5818bb04c3f1d0ae26b75b66934bf744969eb7df1d9e39543d2daa97c7da4a19',
         '0140c09629631e1b7cee1e1619553fbcde8ef8dcfd2d2297847df3c01f17d018'),
        ('e50dc80a1847ab193b85da451c230a0c2af018863afba9dc1f8e56c4de5c77d8',
         '377569fdd6519d601f227b126b1403a3228a0f6993a56e0330a1bb851eb8454c'),
        ('29b4b6424796f9cdc1c0c5f8240db03a027c360d8c29a393891ec048b940022f',
         'cbc6c97d13aa984d12e8a124c54cd92dbad851c465d50f95ba3862a9e0e57936')),
}


def _scales(ctx, entry):
    require(ctx.context_id in _ROOTS and abs(math.log2(entry)-40) <= 1, 'unsupported C2S context or scale')
    s = entry
    for level, target in zip((3, 2, 1), (2.**49, 2.**60, math.prod(ctx.basis_at_level[0])/32), strict=True):
        d = ctx.divisor(level)
        s = s * (d * target / s) / d
    for level, target in zip((39, 38, 37), (2.**67, 2.**80, _angle_scale(ctx, REAL_DROPS, REAL_EXIT)), strict=True):
        d = ctx.divisor(level)
        p = d*target/s
        yield s, p, s*p
        s = s*p/d


@dataclass(frozen=True)
class Layer:
    index: int
    stride: int
    slots: int
    scales: tuple
    roots: tuple

    @property
    def level(self):
        return 39-self.index

    @property
    def region_id(self):
        return f'c2s.l{self.index}'

    @property
    def count(self):
        return 63 if self.index else 32

    @property
    def buckets(self):
        # Preserve sorted *cyclic* PT ordinals. Negative offsets occur last.
        groups = {}
        for i, offset in enumerate((*range(32), *range(-31, 0)) if self.index else range(32)):
            g, b = divmod(offset, BABY)
            groups.setdefault(g, []).append((b, i))
        return groups

    @property
    def rotations(self):
        # (role, signed step, logical source). Source zero means the input
        # CT. Bucket IDs are local positive ordinals, not signed offsets.
        return (tuple(('baby', b*self.stride, 0) for b in range(1, BABY)) +
                tuple(('giant', g*BABY*self.stride, j) for j, g in enumerate(self.buckets) if g))

    @property
    def by_galois(self):
        return {pow(5, step % self.slots, 4*self.slots): (role, step, src)
                for role, step, src in self.rotations}

    @property
    def anchors(self):
        return tuple((src, g) for g, (_, _, src) in self.by_galois.items())

    @property
    def extent(self):
        return 2*self.count-1 + len(self.rotations)

    def terms(self, source):
        return Counter((source, ((g*BABY+b)*self.stride) % self.slots, i, (g*BABY*self.stride) % self.slots)
                       for g, items in self.buckets.items() for b, i in items)

    def qp(self, ctx):
        return ctx.basis_at_level[self.level] + ctx.ordered_P

    def pt_type(self, ctx):
        basis = _basis_attr(self.qp(ctx))
        return ir.Type.parse(f'!rns.pt<ctx=@ctx0, basis={basis}, domain=ntt, scale={self.scales[1]:.17e}:f64>')

    def control(self, ctx, implementation_sha256, witness_sha256):
        s, p, y = self.scales
        raw, encoded = self.roots
        fields = dict(context_id=ctx.context_id, region_id=self.region_id, policy=POLICY, working_level=self.level,
                      input_scale_bits=scale_bits(s), output_scale_bits=scale_bits(y),
                      reference_sha256=digest(sorted(self.terms('input').elements())),
                      witness_sites_sha256=digest(self.anchors), ks_scheme=KeySwitchScheme.fixed(ctx).scheme_id,
                      implementation_sha256=implementation_sha256,
                      plaintexts=dict(recipe='pow5-inverse5/pre-rotated/i64-rne/qp-ntt-u64le@1', count=self.count,
                                      scale_bits=scale_bits(p), literals_sha256=raw, payloads_sha256=encoded))
        # The FHE bytecode fingerprint is cache evidence only. Equivalent
        # signed-step spellings have the same independently verified anchors.
        return dict(fields, definition_id=PREFIX+digest(fields), witness_sha256=witness_sha256)

    def pt_id(self, i, h):
        return f'c2s{self.index}_{i:02d}_{h}'


def layers(ctx, count, entry=2.**40):
    require(ctx.context_id in _ROOTS and count in (1, 3) and count <= len(_ROOTS[ctx.context_id]),
            'unsupported C2S Region specialization')
    strides = {64: (1,), 512: (8, 2, 1), 65536: (1024, 32, 1)}[ctx.N]
    approved = tuple(_scales(ctx, 2.**40))
    actual = tuple(_scales(ctx, entry))
    require(actual == approved, 'unapproved C2S layer scale chain')
    return tuple(Layer(i, strides[i], ctx.N//2, actual[i], _ROOTS[ctx.context_id][i]) for i in range(count))


def checked_layers(ctx, regions):
    definitions = regions['definitions']
    require(type(definitions) is list and canonical_json(regions) == canonical_json(dict(version=1, definitions=definitions)),
            'invalid C2S Region inventory')
    specs = layers(ctx, len(definitions))
    for spec, record in zip(specs, definitions, strict=True):
        impl, witness = record['implementation_sha256'], record['witness_sha256']
        require(all(type(h) is str and re.fullmatch('[0-9a-f]{64}', h) for h in (impl, witness)) and
                canonical_json(record) == canonical_json(spec.control(ctx, impl, witness)), 'invalid C2S Region control')
    return specs


def bind_qp(ctx, spec, literals, staged):
    """The extension never receives a path, store, payload or a writable ref."""
    from .._native.offline import offline_backend
    from ._native_offline import stage_templates, template_task
    source, target = spec.roots
    require(staged is not None and len(literals) == spec.count and
            all(type(z) is bytes and len(z) == ctx.N*8 for z in literals) and
            digest([sha256(z).hexdigest() for z in literals]) == source, 'C2S PT literal provenance')
    ty = spec.pt_type(ctx)
    if offline_backend() == 'python':
        import numpy as np
        from ._native_wide_encoding import WideEncoder
        handles = []
        with WideEncoder(ctx) as encoder:
            for z in literals:
                data = encoder._encode_qp(spec.scales[1], np.frombuffer(z, dtype='<c16'), spec.level)
                handles.append((staged.put_bytes(data), len(data)))
        require(digest([h for h, _ in handles]) == target, 'noncanonical C2S QP PT derivation')
    else:
        q = ctx.basis_at_level[spec.level]
        tasks = [template_task(ctx, q, spec.scales[1], z, joint=True) for z in literals]
        handles = stage_templates(ctx, staged, tasks, recipe=(POLICY, spec.region_id, spec.stride, spec.roots),
                                  expected=target)
    refs = []
    for i, (h, size) in enumerate(handles):
        fields = dict(pt_id=attr(spec.pt_id(i, h)), sha256=attr(h), byte_len=attr(size))
        refs.append(ir.Operation.create('rns.pt_ref', results=[ty], attributes=fields).result)
    return refs


def _handles(ctx, spec, entries):
    entries = list(entries)
    require(len(entries) == spec.count and all(size == 8*ctx.N*len(spec.qp(ctx)) and type(h) is str and
            len(h) == 64 and name == spec.pt_id(i, h) for i, (name, h, size, _) in enumerate(entries)) and
            digest([h for _, h, _, _ in entries]) == spec.roots[1], 'C2S QP PT binding mismatch')
    return [v for _, _, _, v in entries]


def resolve_refs(ctx, spec, refs):
    ty = spec.pt_type(ctx)
    require(all(v.type == ty for v in refs), 'C2S QP PT type/scale')

    def handle(v):
        fields = v.owner.attributes
        return unpack(fields['pt_id']), unpack(fields['sha256']), unpack(fields['byte_len']), v
    return _handles(ctx, spec, map(handle, refs))


def qp_prefetch_workers(limits, largest):
    # The consumer concurrently narrows and spools completed snapshots. Leave
    # it at least half the jobs and three quarters of the working-set budget.
    if largest < 1 << 20:
        return 0
    readers = min(8, limits.jobs // 2, limits.memory_bytes // (4 * largest))
    return readers if readers >= 2 else 0


def consume_qp_plaintexts(artifact):
    """Snapshot controls first; stream checked immutable bytes once per definition."""
    ctx, m = artifact.context, artifact.manifest
    require('regions' in m, 'missing C2S QP PT derivation')
    from ._cpp_stage1 import _limits, qp_handles
    handles = qp_handles(ctx, checked_layers(ctx, m['regions']), m['pt_blobs'])
    store = ContentStore(artifact.root/'pt')
    limits = _limits()
    workers = qp_prefetch_workers(limits, max((size for _, _, size in handles), default=0))
    reads = BoundedSemaphore(limits.io_depth)

    def snapshot(handle, read):
        name, h, size = handle
        with reads:
            data = read(ranges.get(h) or store.validate(h, size), size)
        require(len(data) == size and sha256(data).hexdigest() == h, 'noncanonical C2S QP PT payload')
        return name, data

    def prefetch(handle):
        with blob_reader() as read:
            return snapshot(handle, read)

    try:
        ranges = store.packed_ranges()
        if not workers:
            with blob_reader() as read:
                for handle in handles:
                    yield snapshot(handle, read)
        else:
            # Executor.map eagerly submits its input on Python 3.12. Never
            # let a slow first item retain the complete catalogue in futures.
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='hefra-qp-read') as pool:
                for chunk in batched(handles, workers):
                    yield from pool.map(prefetch, chunk)
    except Stage1Error:
        raise
    except (OSError, ValueError) as exc:
        raise Stage1Error(f'cannot read C2S QP PT: {exc}') from exc


def verify_qp_store(artifact):
    if 'regions' in artifact.manifest:
        for _ in consume_qp_plaintexts(artifact):
            pass
