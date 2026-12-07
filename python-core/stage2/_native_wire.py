"""Single-CPU bundle section IDs (kind == ID); independent of the MLIR emitter."""

from ..cache import canonical_json


PLAN_INDEX, PLAN, CODE, IMPORTS, DISPATCH_TABLE, EXEC, ELF, PARAM_INDEX = 1, 2, 3, 4, 5, 6, 7, 9
RESIDUES = {'canonical_u32_le': 1, 'canonical_u64_le': 2}  # HefraBindingFormat


def features(residue_format):
    if residue_format not in RESIDUES:
        raise ValueError(f'unsupported residue format: {residue_format!r}')
    # The M0 u32 profile opts in to Route B; never enable research features.
    return int(residue_format == 'canonical_u32_le')


def uint(n, bits):
    if type(n) is not int or not 0 <= n < (1 << bits):
        raise ValueError(f'expected u{bits}, got {n!r}')
    return n


def parameter_entry(p, capacity):
    """Full-blob descriptor; logical EVK projection metadata stays off-wire."""
    size = uint(p['byte_length'], 64)
    if not 0 < size <= uint(capacity, 64):
        raise ValueError('parameter byte_length exceeds slot capacity or is empty')
    desc = dict(p.get('descriptor', {}))
    if {'byte_length', 'content_id', 'slot_bytes', 'scope', 'spans'}.intersection(desc):
        raise ValueError('typed descriptor cannot override parameter identity or load span')
    if 'shape' in desc:
        desc['shape'] = [str(uint(n, 64)) for n in desc['shape']]
    return dict(desc, scope=p['scope'], content_id=p['key'], byte_length=str(size), slot_bytes=str(capacity),
                spans=[dict(src_byte_offset='0', dst_byte_offset='0', byte_length=str(size))])


def binding_format(entry, residue_format):
    scope = entry['scope']
    if scope in ('evk', 'pt'):
        return RESIDUES[residue_format]
    if scope == 'coeff':
        return 3
    if scope == 'raw':
        return {None: 0, 'f64_le': 4, 'f32_le': 5}[entry.get('dtype')]
    raise ValueError(f'unsupported parameter scope: {scope!r}')
