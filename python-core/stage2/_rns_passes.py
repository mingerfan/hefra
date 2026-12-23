"""Research-only boundary on the reopened, simplified v1 RNS program."""
from dataclasses import dataclass
from pathlib import Path

from ..mlir import passmanager
from ..stage1._native_artifact import _function, _scan
from ..stage1._native_bootstrap import BOOTSTRAP_RECIPES
from ..stage1._native_data import _host_manifest


# No opaque calls, key-switch/refresh primitives, casts, or outlined bodies.
_ARITHMETIC = {
    'rns.poly_add', 'rns.poly_sub', 'rns.poly_neg', 'rns.poly_mul', 'rns.poly_madd',
    'rns.ntt', 'rns.intt', 'rns.drop_limbs', 'rns.rescale_basis', 'rns.rescale_last',
    'rns.automorphism', 'rns.mod_reduce', 'rns.ct_pack', 'rns.ct_unpack',
}
_PARAMETERS = {'rns.raw_ref', 'rns.pt_ref', 'rns.encode_ckks', 'rns.pt_unpack'}


def check_scope(artifact, target, out, dump_dir, *, c2s0_only=False, host_pipeline=None,
                host_view_contracts=None, summary=None):
    """Reject unsupported handoffs before expansion, selection or author code."""
    m = artifact.manifest
    if m['version'] != 1:
        raise ValueError('rns_passes require a v1 RNS artifact')
    if target.backend not in ('cpu', 'cuda') or len(target.devices) != 1 or target.replicas:
        raise ValueError('rns_passes require a single CPU or CUDA device without batch replicas')
    if (c2s0_only or 'regions' in m or 'bootstrap' in m or
            any(r['recipe_id'] in BOOTSTRAP_RECIPES for r in m['recipes'])):
        raise ValueError('rns_passes cannot be combined with bootstrap or C2S regions')
    if m['evks'] or 'keyswitch' in m:
        raise ValueError('rns_passes do not support EVKs or KeySwitch')
    if m['imports'] or host_view_contracts is not None or summary:
        raise ValueError('rns_passes do not support imports or external bindings')
    if host_pipeline is not None:
        _host_manifest(host_pipeline)  # only static declarations can be checked before running the author
    for pipeline in (m['host_pipeline'], host_pipeline):
        if pipeline and any(op['op'] != 'fhe_call' for op in pipeline['ops']):
            raise ValueError('rns_passes do not support external host calls')
    if any(port['kind'] != 'rns.ct' for port in m['interface']['outputs']):
        raise ValueError('rns_passes require native ciphertext results')
    root = artifact.root.resolve()
    if any(Path(p).resolve().is_relative_to(root) for p in (out, dump_dir) if p is not None):
        raise ValueError('rns_passes require outputs outside the immutable Stage 1 artifact')


@dataclass(frozen=True)
class _Boundary:
    interface: tuple
    parameters: tuple
    types: frozenset


def _check(artifact, original=None):
    module = artifact.module
    module.operation.verify()
    fn = _function(module)  # exactly one top-level op, a single-block func.func
    block = fn.regions[0].blocks[0]
    ret = block.operations[-1].operation
    if ret.name != 'func.return':
        raise ValueError('rns_passes require a static host return')
    # Snapshot immutable MLIR attributes and types, not live maps, textual
    # signatures, or handles to operations a pipeline may erase.
    attrs = module.operation.attributes
    inputs = tuple(v.type for v in block.arguments)
    interface = (dict(attrs), dict(fn.attributes), inputs, tuple(v.type for v in ret.operands))
    if original is not None and interface != original.interface:
        raise ValueError('rns_passes changed the program interface, context or protected attributes')

    types = set(inputs)
    parameters = []
    # Number only boundary values, never arithmetic intermediates. Rebuild
    # this map from real SSA edges on each side. In particular, swapping two
    # equal-type raw operands must fail even when every descriptor still occurs.
    sources = {v: ('arg', i) for i, v in enumerate(block.arguments)}
    for view in block.operations:
        op = view.operation
        if op.name == 'func.return':
            continue
        if op.regions or (op.name not in _ARITHMETIC and op.name not in _PARAMETERS):
            raise ValueError(f'rns_passes do not support {op.name}')
        types.update(v.type for v in op.results)
        if op.name in _PARAMETERS:
            bindings = tuple(sources.get(v) for v in op.operands)
            if None in bindings or (op.name == 'rns.encode_ckks' and bindings[0][0] != 'rns.raw_ref'):
                raise ValueError(f'rns_passes: invalid parameter source for {op.name}')
            sources[op.result] = (op.name, len(parameters))
            parameters.append((op.name, dict(op.attributes), op.result.type, bindings))
    boundary = _Boundary(interface, tuple(parameters), frozenset(types))
    if original is not None:
        if boundary.parameters != original.parameters:
            raise ValueError('rns_passes changed parameter sources, encodings or SSA bindings')
        if not boundary.types <= original.types:
            raise ValueError('rns_passes introduced a new SSA type')

    # Reuse Gate 1B's derive path (including hefra-verify-rns-artifact) for
    # operation attributes, ordered bases and legal catalogue transitions.
    # Only the compiler's placement is not a portable Stage 1 attribute. It
    # was compared above and stays visible to every author pipeline.
    face = artifact.manifest['interface']
    affinity = attrs['flow.affinity']
    del attrs['flow.affinity']
    try:
        _scan(module, artifact.context, face['input_names'], face['input_bounds'], {}, (), allow_research=False)
    finally:
        attrs['flow.affinity'] = affinity
    return boundary


def run(artifact, pipelines, dump_dir):
    module = artifact.module
    original = _check(artifact)
    if dump_dir is not None:
        dump_dir.mkdir(parents=True, exist_ok=True)
        (dump_dir / 'rns.before.mlir').write_text(str(module) + '\n')
    for pipeline in pipelines:
        text = pipeline.strip()
        if not text.startswith('builtin.module('):
            text = f'builtin.module({text})'
        passmanager.PassManager.parse(text).run(module.operation)
        # This postcondition is also the next pipeline's precondition.
        _check(artifact, original)
    if dump_dir is not None:
        (dump_dir / 'rns.after.mlir').write_text(str(module) + '\n')
