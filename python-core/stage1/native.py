"""CKKS Stage 1 on registered MLIR SSA, with a verified bytecode handoff.

The raw-source table travels alongside the module through expansion and scale
planning; neither raw payloads nor their local filenames are IR attributes.
"""
from dataclasses import asdict, replace
from functools import lru_cache
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path
import os
import shutil
import tempfile

from ..cache import ContentStore, StatIndex, canonical_json, stage1_key
from ..dsl.native import FheFunction
from ..mlir import ir, passmanager
from . import __all__ as __all__
from .nonlinear import DEFAULT_RECIPES, Recipe, RecipeRegistry, RecipeStep
from ._native_analysis import _bounds_for_args, verify_fhe_crypto_contract
from ._native_artifact import VerifiedNativeArtifact, serialize_stage1_artifact, verify_rns_artifact
from ._native_bootstrap import BootstrapProfile
from ._native_bootstrap_plan import BootstrapBindings, BootstrapTrial
from ._native_bootstrap_strategy import proposals
from ._native_contracts import (CustomCall, CustomContract, CustomRegistry, DEFAULT_CUSTOM_CALLS, EVKRequirement,
                                NumericalTransfer, OutputRule, RnsTemplate, SelfAddTemplate, TemplateStep, TemplateType)
from ._native_data import (CryptoContext, NumericWarning, PlanningUnsat, PrimeCatalog, Profile, Stage1Error, _ENCODER,
                           _host_manifest, catalog_candidates, require, scale_bits, scale_from_bits)
from ._native_mlir import info, unpack
from ._native_plan import _function, fhe_expand_and_inline, fhe_level_and_scale_plan
from ._native_templates import finish_templates


def _run(module, pipeline):
    """Accept a registered pass name, or a full module-anchored pipeline."""
    require(isinstance(pipeline, str) and pipeline, 'expected an MLIR pass pipeline')
    text = pipeline if pipeline.startswith('builtin.module(') else f'builtin.module({pipeline})'
    with module.context:
        passmanager.PassManager.parse(text).run(module.operation)


def convert_fhe_to_rns(module, context, analysis=None, *, custom_calls=DEFAULT_CUSTOM_CALLS, allow_research=False,
                       bootstrap_profile=None, profile=Profile(), raw_sources=None):
    """Convert frozen native FHE ports, then instantiate any checked RNS templates."""
    with module.context:
        attrs = module.operation.attributes
        if 'hefra.research_opaque' in attrs and unpack(attrs['hefra.research_opaque']):
            require(allow_research is True, 'opaque custom call requires research opt-in')
        # Rational basis hops are valid mathematical FHE/RNS IR, but M0 has
        # execution kernels only for one- and two-prime drops. Never silently
        # publish a projection for a transition which introduces a prime.
        for view in _function(module, custom_calls, bootstrap_profile).regions[0].blocks[0].operations:
            op = view.operation
            if op.name == 'fhe.rescale_next':
                src = set(context.basis_at_level[info(op.operands[0].type)['level']])
                dst = set(context.basis_at_level[info(op.result.type)['level']])
                require(dst < src and len(src - dst) in (1, 2), 'rational/unsupported rescale is not enabled')
        _run(module, 'hefra-convert-fhe-to-rns')
        return finish_templates(module, context, custom_calls, bootstrap_profile=bootstrap_profile,
                                profile=profile, raw_sources=raw_sources)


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
        verified = verify_rns_artifact(dest, allow_research=allow_research)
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


def _select_bootstrap(module, raw, contexts, candidates, profile, bounds, recipes, calls, allow_research):
    """Trial on the entire program, not just the first matching boundary."""
    source = BytesIO()
    module.operation.write_bytecode(source)
    failures = []
    for ctx in contexts:
        ctx.security_check()
        for proposal in candidates:
            choices = ()
            try:
                contract = proposal.contract(ctx)
                for _ in range(128):
                    scratch = ir.Module.parse(source.getvalue())
                    sources = dict(raw)
                    trial = BootstrapTrial(contract, choices)
                    try:
                        fhe_level_and_scale_plan(scratch, ctx, profile, custom_calls=calls, raw_sources=sources,
                                                 allow_research=allow_research, bootstrap_profile=trial)
                        bindings = BootstrapBindings(tuple(trial.plans))
                        block = _function(scratch, calls, bindings).regions[0].blocks[0]
                        bindings = replace(bindings, input_digest=bindings.origins(block))
                        verify_fhe_crypto_contract(scratch, ctx, profile, input_bounds=bounds, custom_calls=calls,
                                                   raw_sources=sources, allow_research=allow_research, recipes=recipes,
                                                   bootstrap_profile=bindings, warn=False)
                        return ctx, scratch, sources, bindings
                    except PlanningUnsat:
                        choices = trial.next_choices()
                        if choices is None:
                            raise
                raise Stage1Error('bootstrap automatic target search limit reached; specify target_level')
            except PlanningUnsat as exc:
                failures.append(f'{ctx.context_id[:12]} / {proposal.strategy}: {exc}')
    raise PlanningUnsat('UNSAT: no feasible bootstrap plan: ' + '; '.join(failures))


def compile_stage1(source, root, *, context, profile=Profile(), input_bounds=None, recipes=DEFAULT_RECIPES,
                   custom_calls=DEFAULT_CUSTOM_CALLS, allow_research=False, extra_passes=(), cache_dir=None,
                   host_pipeline=None, racy_window_ns=2_000_000_000, bootstrap_profile=None, bootstrap_passes=None):
    """Compile a DSL function, native module, or (module, raw_sources) trace.

    Destination must not already exist. The optional local cache and destination
    must be on the same filesystem for zero-payload-read publication.
    Bootstrap requires either a test-only BootstrapProfile or an ordered
    bootstrap_passes candidate list. External strategies require allow_research.
    """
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
        with module.context, ir.Location.unknown():
            block = _function(module).regions[0].blocks[0]
            names = source.input_names if is_dsl else tuple(f'arg{i}' for i in range(len(block.arguments)))
            bounds = (source.input_bounds if is_dsl else {}) | (input_bounds or {})
            bounds = {names.index(k) if type(k) is str and k in names else k: v for k,v in bounds.items()}
            weights, callees, inline_constants = [], set(), []
            boot_count = 0
            for op in block.operations:
                name = op.operation.name
                if name == 'fhe.const_raw':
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
                elif name == 'fhe.custom_call':
                    callees.add(ir.FlatSymbolRefAttr(op.attributes['callee']).value)
                elif name == 'fhe.bootstrap':
                    boot_count += 1
            calls = [custom_calls.resolve(k) for k in sorted(callees)]
            contracts = [dict(fingerprint=c.fingerprint(allow_research), contract=c.contract.manifest()) for c in calls]
            fingerprints = unpack(module.operation.attributes['hefra.recipes'])
            if cache_dir is not None or boot_count:
                build, extensions = _native_identity()
            if cache_dir is not None:
                normalized = module.operation.get_asm(print_generic_op_form=True, enable_debug_info=False)
            implementation = sha256(canonical_json([build, extensions])).hexdigest() if boot_count else None
            candidates = proposals(bootstrap_profile, bootstrap_passes, boot_count, first.N, allow_research, implementation)
            bindings, plans, search = None, [], contexts
            passes = [dict(name=p, options={}) for p in extra_passes]
            if boot_count:
                ctx, module, raw, bindings = _select_bootstrap(module, raw, contexts, candidates, profile, bounds,
                                                              recipes, custom_calls, allow_research)
                # The original block belongs to the discarded source module.
                block = _function(module, custom_calls, bindings).regions[0].blocks[0]
                search = (ctx,)
                plans = [p.manifest() for p in bindings.plans]
                fingerprints.extend(p.contract.profile.fingerprint() for p in bindings.plans)
                passes.insert(0, dict(name='bootstrap-search-v1', options=dict(
                    candidates=[asdict(c) for c in candidates], plans=plans)))
            for i, ctx in enumerate(search):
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
                                     rel_tol=profile.rel_tol, rn64_version='1', planning_version='native-v1', analysis_version='native-v1',
                                     encoder_convention=_ENCODER, nonlinear_recipes=fingerprints,
                                     custom_calls=[rec['fingerprint'] for rec in contracts],
                                     passes=passes, extensions=extensions, hefra_build_id=build)
                    dest = cache_dir/'stage1'/key
                    if dest.exists():
                        cached = verify_rns_artifact(dest, allow_research=allow_research)
                        require(cached.manifest['cache_key'] == key and
                                canonical_json(cached.manifest.get('bootstrap', {}).get('plans', [])) == canonical_json(plans),
                                'cached artifact key mismatch')
                        return _publish(cached, root, allow_research, hit=True)
                if bindings is not None:
                    break
                try:
                    fhe_level_and_scale_plan(module, ctx, profile, custom_calls=custom_calls, raw_sources=raw,
                                             allow_research=allow_research)
                except PlanningUnsat:
                    if i+1 < len(search):
                        continue
                    raise
                break
            for pipeline in extra_passes:
                _run(module, pipeline)
            analysis = verify_fhe_crypto_contract(module, ctx, profile, input_bounds=bounds, custom_calls=custom_calls,
                                                  raw_sources=raw, allow_research=allow_research, recipes=recipes,
                                                  bootstrap_profile=bindings)
            convert_fhe_to_rns(module, ctx, analysis, custom_calls=custom_calls, allow_research=allow_research,
                               bootstrap_profile=bindings, profile=profile, raw_sources=raw)
            try:
                result = serialize_stage1_artifact(module, dest, context=ctx, profile=profile, analysis=analysis,
                                                   raw_sources=raw, staged=store, input_names=names, input_records=records,
                                                   recipes=fingerprints, custom_contracts=contracts, host_pipeline=host,
                                                   allow_research=allow_research, cache_key=key, bootstrap_plans=plans)
            except OSError:
                if cache_dir is None or not dest.is_dir():
                    raise
                result = verify_rns_artifact(dest, allow_research=allow_research)
                require(result.manifest['cache_key'] == key, 'concurrent publication key mismatch')
        return result if cache_dir is None else _publish(result, root, allow_research, hit=False)
