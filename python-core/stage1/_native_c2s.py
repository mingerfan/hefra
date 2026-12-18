"""L0 C2S0 specification, independent of a candidate or its implementation.

Only the two fixed catalogues below. The roots pin *ordered* tables, not
extension-provided summaries. A light reopen needs neither NumPy FFTs nor
payload reads. A consumer must validate bytes before handing them on.
"""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import math

from ..cache import ContentStore, canonical_json
from ..mlir import ir
from ._native_contracts import _basis_attr
from ._native_data import Stage1Error, require, scale_bits
from ._native_mlir import attr, unpack
from ._native_s2c_first import Q43, SMALL
from .nonlinear import digest


# SHA256(canonical_json([sha256(row) for row in diagonal order])). First
# little-endian c128 pre-rotated literals, then certified u64 Q||P NTT rows.
# See the recipe in B4.6.6-6cd-region-design; never learn these from a file.
_ROOTS = {
    SMALL: ('b47852eaa40bd62fa1993599c93db49e6872f41fc7bc37df0d18626430c25d2a',
            'fb59dba714e754e4bddea89e0f360bcbed84c0a2a4aa41595edea7b34f2d2dd5'),
    Q43[0]: ('0ed043b1b846ec753c839e9e361643573871d58bb88666643bff3c937b74da33',
             '0140c09629631e1b7cee1e1619553fbcde8ef8dcfd2d2297847df3c01f17d018'),
}
POLICY = 'c2s0.double-hybrid-c1-final-pair.v1'
COUNT, BABY = 32, 8
ROTATIONS = BABY-1 + COUNT//BABY-1
REFERENCE_OPS = COUNT + (COUNT-1) + ROTATIONS  # products + adds + switches


def scales(ctx):
    require(ctx.context_id in _ROOTS, 'unsupported C2S Region context')
    s = 2.**40
    for level, target in zip((3, 2, 1), (2.**49, 2.**60, math.prod(ctx.basis_at_level[0])/32), strict=True):
        d = ctx.divisor(level)
        s = s * (d * target / s) / d
    p = ctx.divisor(len(ctx.basis_at_level)-1)*2.**67/s
    return s, p, s*p


def terms(ctx, source):
    """Independent fixed expansion of serial babies and giant Horner."""
    stride = ctx.N//64
    return Counter((source, i*stride, i, (i//BABY)*BABY*stride) for i in range(COUNT))


def steps(ctx):
    return tuple(i*(ctx.N//64) for i in (*range(1, BABY), *range(BABY, COUNT, BABY)))


def anchors(ctx):
    # Logical CT sources in the witness: SSE exit or one particular bucket.
    # These are NOT ct_pack ordinals. No physical Q CT exists for a bucket.
    return tuple((step//(BABY*(ctx.N//64)), pow(5, step, 2*ctx.N)) for step in steps(ctx))


def control(ctx, symbol):
    s, p, y = scales(ctx)
    raw, encoded = _ROOTS[ctx.context_id]
    return dict(policy=POLICY, scope=symbol+'.c2s0', input_scale_bits=scale_bits(s), output_scale_bits=scale_bits(y),
                reference_sha256=digest(sorted(terms(ctx, 'sse.exit').elements())),
                witness_sites_sha256=digest(anchors(ctx)),
                plaintexts=dict(recipe='pow5-inverse5/pre-rotated/i64-rne/qp-ntt-u64le@1', count=COUNT,
                                scale_bits=scale_bits(p), literals_sha256=raw, payloads_sha256=encoded))


def pt_type(ctx):
    basis = _basis_attr(ctx.basis_at_level[-1]+ctx.ordered_P)
    return ir.Type.parse(f'!rns.pt<ctx=@ctx0, basis={basis}, domain=ntt, scale={scales(ctx)[1]:.17e}:f64>')


def _id(i, h):
    return f'c2s0_{i:02d}_{h}'


def bind_qp(ctx, literals, staged):
    """The extension never receives a path, store, payload or a writable ref."""
    import numpy as np
    from ._native_wide_encoding import WideEncoder
    _, scale, _ = scales(ctx)
    source, target = _ROOTS[ctx.context_id]
    require(staged is not None and len(literals) == COUNT and
            all(type(z) is bytes and len(z) == ctx.N*8 for z in literals) and
            digest([sha256(z).hexdigest() for z in literals]) == source, 'C2S PT literal provenance')
    ty = pt_type(ctx)
    refs, hashes = [], []
    with WideEncoder(ctx) as encoder:
        for i, z in enumerate(literals):
            data = encoder._encode_qp(scale, np.frombuffer(z, dtype='<c16'))
            h = staged.put(BytesIO(data))
            hashes.append(h)
            fields = dict(pt_id=attr(_id(i, h)), sha256=attr(h), byte_len=attr(len(data)))
            refs.append(ir.Operation.create('rns.pt_ref', results=[ty], attributes=fields).result)
    require(digest(hashes) == target, 'noncanonical C2S QP PT derivation')
    return refs


def _handles(ctx, entries):
    """Resolve PT identities from approved handles, not arithmetic use order."""
    result = {}
    for name, h, size, value in entries:
        require(size == 8*ctx.N*len(ctx.working_prime_universe+ctx.ordered_P) and
                type(h) is str and len(h) == 64 and name not in result, 'invalid C2S QP PT handle')
        result[name] = h, value
    ordered = sorted(result.items())
    require(len(ordered) == COUNT and all(name == _id(i, h) for i, (name, (h, _)) in enumerate(ordered)) and
            digest([h for _, (h, _) in ordered]) == _ROOTS[ctx.context_id][1], 'C2S QP PT binding mismatch')
    return [v for _, (_, v) in ordered]


def resolve_refs(ctx, refs):
    ty = pt_type(ctx)
    require(all(v.type == ty for v in refs), 'C2S QP PT type/scale')

    def handle(v):
        fields = v.owner.attributes
        return unpack(fields['pt_id']), unpack(fields['sha256']), unpack(fields['byte_len']), v
    return _handles(ctx, map(handle, refs))


def consume_qp_plaintexts(artifact):
    """Streaming data boundary; consume only the checked immutable snapshot.

    The approved digest vector is part of the fixed L0 recipe, not supplied
    by the artifact. Check even a same-size file already in a staging cache.
    """
    ctx, m = artifact.context, artifact.manifest
    plans = m.get('bootstrap', {}).get('plans', ())
    require(len(plans) == 1 and canonical_json(plans[0].get('region')) ==
            canonical_json(control(ctx, plans[0]['site_id'])), 'missing C2S QP PT derivation')
    qp = ctx.working_prime_universe+ctx.ordered_P
    expected = dict(kind='rns.pt', basis=qp, domain='ntt', ctx='ctx0', scale_bits=scale_bits(scales(ctx)[1]))
    # Snapshot immutable handle fields before yielding control to a reader.
    entries = []
    for r in m['pt_blobs']:
        if tuple(r['port']['basis']) == qp:
            require(canonical_json(r['port']) == canonical_json(expected), 'C2S QP PT consumption port')
            handle = r['pt_id'], r['sha256'], r['byte_len']
            entries.append((*handle, handle))
    store = ContentStore(artifact.root/'pt')
    for name, h, size in _handles(ctx, entries):
        try:
            data = store.validate(h, size).read_bytes()
        except (OSError, ValueError) as exc:
            raise Stage1Error(f'cannot read C2S QP PT: {exc}') from exc
        require(len(data) == size and sha256(data).hexdigest() == h, 'noncanonical C2S QP PT payload')
        yield name, data


def verify_qp_store(artifact):
    if any('region' in p for p in artifact.manifest.get('bootstrap', {}).get('plans', ())):
        for _ in consume_qp_plaintexts(artifact):
            pass
