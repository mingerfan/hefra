"""Hand the whole simplified RNS program to trusted research passes."""
from pathlib import Path

from ..mlir import passmanager
from ..stage1._native_artifact import _function
from ..stage1._native_data import _host_manifest


def check_scope(artifact, target, out, dump_dir, *, c2s0_only=False, host_pipeline=None,
                host_view_contracts=None, summary=None):
    """Reject unsupported handoffs before expansion, selection or author code."""
    m = artifact.manifest
    if m['version'] != 1:
        raise ValueError('rns_passes require a v1 RNS artifact')
    if target.backend not in ('cpu', 'cuda') or len(target.devices) != 1 or target.replicas:
        raise ValueError('rns_passes require a single CPU or CUDA device without batch replicas')
    if c2s0_only:
        raise ValueError('rns_passes require the full host, not the c2s0_only measurement ABI')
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


def _interface(module):
    fn = _function(module)
    attrs = module.operation.attributes
    if 'rns.crypto_context' not in attrs or 'flow.affinity' not in attrs:
        raise ValueError('rns_passes changed the context or target')
    return fn.attributes['sym_name'], fn.attributes['function_type'], attrs['rns.crypto_context'], attrs['flow.affinity']


def _finish(module, params):
    # One backwards walk of the static block. All native RNS primitives except
    # opaque calls are pure. Remove whole dead chains *before* collecting keys,
    # without replaying simplification, pre-encoding, or the Stage 1 algorithm.
    block = _function(module).regions[0].blocks[0]
    if block.operations[-1].operation.name != 'func.return':
        raise ValueError('rns_passes require a static host return')
    for view in reversed(list(block.operations)):
        op = view.operation
        if op.name == 'func.return':
            continue
        if not op.name.startswith('rns.') or op.name == 'rns.opaque_call' or op.regions:
            raise ValueError(f'rns_passes must lower {op.name} to native RNS')
        if not any(any(v.uses) for v in op.results):
            op.erase()
        elif op.name == 'rns.evk_ref':
            params.resolve_evk(op)


def run(artifact, pipelines, dump_dir, params):
    module = artifact.module
    interface = _interface(module)
    if dump_dir is not None:
        dump_dir.mkdir(parents=True, exist_ok=True)
        (dump_dir / 'rns.before.mlir').write_text(str(module) + '\n')
    for pipeline in pipelines:
        text = pipeline.strip()
        if not text.startswith('builtin.module('):
            text = f'builtin.module({text})'
        pm = passmanager.PassManager.parse(text)
        pm.enable_verifier(False)  # the author pipelines form one transformation
        pm.run(module.operation)
    module.operation.verify()
    if _interface(module) != interface:
        raise ValueError('rns_passes changed the program interface, context or target')
    _finish(module, params)
    if dump_dir is not None:
        (dump_dir / 'rns.after.mlir').write_text(str(module) + '\n')
