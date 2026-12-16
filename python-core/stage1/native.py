"""CKKS Stage 1 on registered MLIR SSA, with a verified bytecode handoff.

The raw-source table travels alongside the module through expansion and scale
planning; neither raw payloads nor their local filenames are IR attributes.
"""
from dataclasses import replace
from functools import lru_cache
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path
import os
import shutil
import tempfile

from ..cache import ContentStore, StatIndex, stage1_key
from ..dsl.native import FheFunction
from ..mlir import ir, passmanager
from . import __all__ as __all__
from .nonlinear import DEFAULT_RECIPES, Recipe, RecipeRegistry, RecipeStep
from ._native_analysis import _bounds_for_args, verify_fhe_crypto_contract
from ._native_artifact import VerifiedNativeArtifact, serialize_stage1_artifact, verify_rns_artifact
from ._native_contracts import (CustomCall, CustomContract, CustomRegistry, DEFAULT_CUSTOM_CALLS, EVKRequirement,
                                NumericalTransfer, InputRule, OutputRule, RnsTemplate, SelfAddTemplate, TemplateStep, TemplateType)
from ._native_data import (CryptoContext, NumericWarning, PrimeCatalog, Profile, Stage1Error, _ENCODER,
                           _host_manifest, catalog_candidates, require, scale_bits, scale_from_bits)
from ._native_island import has_island
from ._native_mlir import info, unpack
from ._native_planned import serialize_planned_artifact, verify_planned_artifact, verify_stage1_artifact
from ._native_plan import _function, fhe_expand_and_inline, fhe_level_and_scale_plan
from ._native_templates import finish_templates


def _run(module, pipeline):
    """Accept a registered pass name, or a full module-anchored pipeline."""
    require(isinstance(pipeline, str) and pipeline, 'expected an MLIR pass pipeline')
    text = pipeline if pipeline.startswith('builtin.module(') else f'builtin.module({pipeline})'
    with module.context:
        passmanager.PassManager.parse(text).run(module.operation)


def convert_fhe_to_rns(module, context, analysis=None, *, custom_calls=DEFAULT_CUSTOM_CALLS, allow_research=False):
    """Convert frozen native FHE ports, then instantiate any checked RNS templates."""
    with module.context:
        attrs = module.operation.attributes
        if 'hefra.research_opaque' in attrs and unpack(attrs['hefra.research_opaque']):
            require(allow_research is True, 'opaque custom call requires research opt-in')
        # Rational basis hops are valid mathematical FHE/RNS IR, but M0 has
        # execution kernels only for one- and two-prime drops. Never silently
        # publish a projection for a transition which introduces a prime.
        # V2 mixed entries come first; finish_templates proves the island's
        # converted signature and inlines the checked body before Gate 1B.
        fn = module.body.operations[0] if has_island(module) else _function(module, custom_calls)
        for view in fn.regions[0].blocks[0].operations:
            op = view.operation
            if op.name == 'fhe.rescale_next':
                src = set(context.basis_at_level[info(op.operands[0].type)['level']])
                dst = set(context.basis_at_level[info(op.result.type)['level']])
                require(dst < src and len(src - dst) in (1, 2), 'rational/unsupported rescale is not enabled')
        _run(module, 'hefra-convert-fhe-to-rns')
        return finish_templates(module, context, custom_calls)


def _publish(artifact, root, allow_research, hit):
    # Payloads stay immutable and are only ever hard-linked. Copy small controls
    # so edits to a published manifest cannot mutate the cache object.
    with tempfile.TemporaryDirectory(prefix='.publish-', dir=root.parent) as tmp:
        dest = Path(tmp) / 's1'
        dest.mkdir()
        for path in artifact.root.iterdir():
            if path.is_dir():
                (dest/path.name).mkdir()
                for blob in path.iterdir():
                    os.link(blob, dest/path.name/blob.name)
            else:
                shutil.copyfile(path, dest/path.name)
        verified = verify_stage1_artifact(dest, allow_research=allow_research)
        dest.rename(root)
        return replace(verified, root=root, cache_hit=hit)


@lru_cache(maxsize=8)
def _binary_identity(path, stat_key):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def _native_identity():
    from .._native.loader import load_native
    registration = Path(load_native().__file__)
    # Pass names are not implementations. In particular two L2 extensions can
    # register the same name in different build profiles.
    def digest(path):
        st = path.stat()
        return _binary_identity(path, (st.st_ino, st.st_size, st.st_ctime_ns))
    # The C++ pass implementations are in the CAPI DSO, not necessarily
    # in the Python registration module itself.
    capi = next(iter(sorted(registration.parent.glob('libHefraPythonCAPI.so*')))).resolve(strict=True)
    build = sha256((digest(registration) + digest(capi)).encode('ascii')).hexdigest()
    return build, {p.name: digest(p) for p in registration.parent.glob('_hefra_ext_*.so')}


def compile_stage1(source, root, *, context, profile=Profile(), input_bounds=None, recipes=DEFAULT_RECIPES,
                   custom_calls=DEFAULT_CUSTOM_CALLS, allow_research=False, extra_passes=(), cache_dir=None,
                   host_pipeline=None, racy_window_ns=2_000_000_000, preserve_fhe=False, prelower_neg=False):
    """Compile a DSL function, native module, or (module, raw_sources) trace.

    Destination must not already exist. The optional local cache and destination
    must be on the same filesystem for hard-linked publication. The default
    v1 RNS handoff retains stat-only reload. preserve_fhe=True freezes planned
    v2 bytecode before target selection; prelower_neg=True additionally makes
    the first negation a typed, verified native RNS island. V2 reload checks
    raw content and repeats Gate 1A; nonlinear recipes and Route A are not yet
    portable at that boundary.
    """
    require(type(preserve_fhe) is bool and type(prelower_neg) is bool and (preserve_fhe or not prelower_neg),
            'preserve_fhe and prelower_neg must be boolean; prelower_neg requires preserve_fhe=True')
    verify = verify_planned_artifact if preserve_fhe else verify_rns_artifact
    planning_version = ('planned-v2-neg' if prelower_neg else 'planned-v2') if preserve_fhe else 'native-v1'
    root = Path(root)
    require(not root.exists() and not root.is_symlink(), 'artifact destination already exists')
    require(type(allow_research) is bool, 'research authorization must be boolean')
    contexts = catalog_candidates(context)
    first = contexts[0]
    root.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = None if cache_dir is None else Path(cache_dir)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        require(cache_dir.stat().st_dev == root.parent.stat().st_dev, 'cache must share artifact filesystem')
    with tempfile.TemporaryDirectory(prefix='.stage1-', dir=root.parent) as temp:
        work = Path(temp) if cache_dir is None else cache_dir
        index = StatIndex(work/'stat-index.json', racy_window_ns=racy_window_ns)
        store = ContentStore(work/'raw')
        is_dsl = isinstance(source, FheFunction)
        if is_dsl:
            require(1 << source.logN == first.N, 'source ring degree and catalog must agree')
            module, raw = source.trace(stat_index=index, store=store)
        else:
            original, raw = source if isinstance(source, tuple) else (source, {})
            require(isinstance(original, ir.Module), 'expected an @fhe_func or native MLIR trace')
            with original.context:
                # The public pass functions are destructive; compile is not.
                snapshot = BytesIO()
                original.operation.write_bytecode(snapshot)
                module = ir.Module.parse(snapshot.getvalue())
            raw = dict(raw)
        if is_dsl and host_pipeline is None:
            host_pipeline = source.metadata.get('host_pipeline')
        host = host_pipeline if isinstance(host_pipeline, dict) else ([] if host_pipeline is None else
               host_pipeline.trace(module.context, stat_index=index, store=store))
        _host_manifest(host)
        extra_passes = tuple(extra_passes)
        fhe_expand_and_inline(module, first, recipes=recipes, custom_calls=custom_calls, raw_sources=raw)
        with module.context:
            block = _function(module).regions[0].blocks[0]
            names = source.input_names if is_dsl else tuple(f'arg{i}' for i in range(len(block.arguments)))
            bounds = (source.input_bounds if is_dsl else {}) | (input_bounds or {})
            bounds = {names.index(k) if type(k) is str and k in names else k: v for k,v in bounds.items()}
            weights, callees, inline_constants = [], set(), []
            for op in block.operations:
                if op.operation.name == 'fhe.const_raw':
                    a = op.attributes
                    key, digest = unpack(a['raw_id']), unpack(a['sha256'])
                    shape = list(a['shape'])
                    require(key in raw, f'missing raw source {key!r}')
                    if not is_dsl:
                        if type(raw[key]) is bytes:
                            require(sha256(raw[key]).hexdigest() == digest and len(raw[key]) == shape[0]*8,
                                    'raw content mismatch')
                        else:
                            require(index.digest(raw[key], store=store, expected_size=shape[0]*8) == digest,
                                    'raw source changed since trace')
                    if isinstance(raw[key], bytes):
                        inline_constants.append(key)  # analysis knows the inline interval, not a file's range
                    weights.append(dict(sha256=digest, shape=shape, dtype='f64'))
                if op.operation.name == 'fhe.custom_call':
                    callees.add(ir.FlatSymbolRefAttr(op.attributes['callee']).value)
            calls = [custom_calls.resolve(k) for k in sorted(callees)]
            contracts = [dict(fingerprint=c.fingerprint(allow_research), contract=c.contract.manifest()) for c in calls]
            fingerprints = unpack(module.operation.attributes['hefra.recipes'])
            if preserve_fhe:
                require(not fingerprints, 'planned artifacts do not support nonlinear recipes')
                require(all(c.route == 'B' for c in calls), 'planned artifacts do not support Route A templates')
            if cache_dir is not None:
                normalized = module.operation.get_asm(print_generic_op_form=True, enable_debug_info=False)
                build, extensions = _native_identity()
            for i, ctx in enumerate(contexts):
                ctx.security_check()
                inputs = _bounds_for_args(block.arguments, ctx, profile, bounds)
                records = [(dict(real_interval=[b.lo,b.hi]) if b.lo is not None else dict(max_abs_bound=b.hi)) |
                           dict(error=b.error) for b in inputs.values()]
                key, dest = None, root
                if cache_dir is not None:
                    key = stage1_key(source_ir=normalized, raw_weights=weights,
                                     input_contract=dict(names=names, bounds=records, inline_constants=inline_constants),
                                     output_budget=profile.manifest(), orchestration_contract=host,
                                     parameter_catalog=dict(ordered_candidates=[c.to_dict() for c in contexts], selected=ctx.context_id),
                                     basis_at_level=ctx.basis_at_level, security_policy=ctx.security_profile,
                                     rel_tol=profile.rel_tol, rn64_version='1', planning_version=planning_version, analysis_version='native-v1',
                                     encoder_convention=_ENCODER, nonlinear_recipes=fingerprints,
                                     custom_calls=[rec['fingerprint'] for rec in contracts],
                                     passes=[dict(name=p, options={}) for p in extra_passes], extensions=extensions, hefra_build_id=build)
                    dest = cache_dir/'stage1'/key
                    if dest.exists():
                        cached = verify(dest, allow_research=allow_research)
                        require(cached.manifest['cache_key'] == key, 'cached artifact key mismatch')
                        return _publish(cached, root, allow_research, hit=True)
                try:
                    fhe_level_and_scale_plan(module, ctx, profile, custom_calls=custom_calls, raw_sources=raw,
                                             allow_research=allow_research)
                except Stage1Error as exc:
                    if i+1 < len(contexts) and str(exc).startswith('UNSAT:'):
                        continue
                    raise
                break
            for pipeline in extra_passes:
                _run(module, pipeline)
            analysis = verify_fhe_crypto_contract(module, ctx, profile, input_bounds=bounds, custom_calls=custom_calls,
                                                  raw_sources=raw, allow_research=allow_research, recipes=recipes)
            if not preserve_fhe:
                convert_fhe_to_rns(module, ctx, analysis, custom_calls=custom_calls, allow_research=allow_research)
            serialize = serialize_planned_artifact if preserve_fhe else serialize_stage1_artifact
            options = dict(prelower_neg=prelower_neg) if preserve_fhe else {}
            try:
                result = serialize(module, dest, context=ctx, profile=profile, analysis=analysis, raw_sources=raw,
                                   staged=store, input_names=names, input_records=records, recipes=fingerprints,
                                   custom_contracts=contracts, host_pipeline=host, allow_research=allow_research,
                                   cache_key=key, **options)
            except OSError:
                if cache_dir is None or not dest.is_dir():
                    raise
                result = verify(dest, allow_research=allow_research)
                require(result.manifest['cache_key'] == key, 'concurrent publication key mismatch')
        return result if cache_dir is None else _publish(result, root, allow_research, hit=False)
