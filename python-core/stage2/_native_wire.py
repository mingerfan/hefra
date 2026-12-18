"""Bundle wire helpers, independent of the MLIR emitter."""

from ..cache import canonical_json


PLAN_INDEX, PLAN, CODE, IMPORTS, DISPATCH_TABLE, EXEC, ELF, PARAM_INDEX = 1, 2, 3, 4, 5, 6, 7, 9
RESIDUES = {'canonical_u32_le': 1, 'canonical_u64_le': 2}  # HefraBindingFormat
FENCE_SLOTS = 512  # HEFRA_SESSION_FENCE_SLOTS in hefra_rt/runtime.h, including slot zero


# HEFRA_FEATURE_OPAQUE_CALL_RESEARCH in hefra_rt/bundle.h. This policy is
# independent of the residue format (Route B is bit 0).
OPAQUE_CALL_RESEARCH = 1 << 2


def features(residue_format, *, research=False):
    if residue_format not in RESIDUES:
        raise ValueError(f'unsupported residue format: {residue_format!r}')
    if type(research) is not bool:
        raise ValueError('research opt-in must be a boolean')
    return int(residue_format == 'canonical_u32_le') | (OPAQUE_CALL_RESEARCH if research else 0)


def uint(n, bits):
    if type(n) is not int or not 0 <= n < (1 << bits):
        raise ValueError(f'expected u{bits}, got {n!r}')
    return n


def slot_size(p, rank=None):
    """Bytes actually loaded on a rank, or the shared slot capacity required."""
    layouts = p.get('_layouts')
    if layouts is None:
        return p['byte_length']
    return max(x.size for x in layouts) if rank is None else layouts[rank].size


def load_spans(p, rank):
    return p['_layouts'][rank].spans if '_layouts' in p else ((0, p['byte_length'], 0),)


def parameter_entry(p, capacity):
    """Describe the complete source independently of its device projection."""
    size = uint(p['byte_length'], 64)
    if not 0 < slot_size(p) <= uint(capacity, 64) or not size:
        raise ValueError('parameter byte_length exceeds slot capacity or is empty')
    desc = dict(p.get('descriptor', {}))
    if {'byte_length', 'content_id', 'slot_bytes', 'scope', 'spans', 'rank_spans'}.intersection(desc):
        raise ValueError('typed descriptor cannot override parameter identity or load span')
    if 'shape' in desc:
        desc['shape'] = [str(uint(n, 64)) for n in desc['shape']]
    def spans(rank):
        return [dict(src_byte_offset=str(src), dst_byte_offset=str(dst), byte_length=str(n))
                for src, n, dst in load_spans(p, rank)]

    ranks = len(p.get('_layouts', ()))
    if ranks > 1:
        desc['rank_spans'] = [spans(r) for r in range(ranks)]
    else:
        desc['spans'] = spans(0)
    return dict(desc, scope=p['scope'], content_id=p['key'], byte_length=str(size), slot_bytes=str(capacity))


def parameter_identity(entry):
    """Identity of a typed, immutable PARAM_INDEX entry, not a transfer.

    Use the canonical wire representation (including exact scale bits). The
    ordered catalog supplies compact ordinals; no second digest on the wire.
    """
    return canonical_json({k: v for k, v in entry.items() if k not in ('slot_bytes', 'spans', 'rank_spans')})


def binding_format(entry, residue_format):
    scope = entry['scope']
    if scope in ('evk', 'pt'):
        return RESIDUES[residue_format]
    if scope == 'coeff':
        return 3
    if scope == 'raw':
        return {None: 0, 'f64_le': 4, 'f32_le': 5}[entry.get('dtype')]
    raise ValueError(f'unsupported parameter scope: {scope!r}')
