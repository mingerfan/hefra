"""CKKS Stage 1 on registered MLIR SSA, with a verified bytecode handoff.

The raw-source table travels alongside the module through expansion and scale
planning; neither raw payloads nor their local filenames are IR attributes.
"""
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, replace
import errno
from functools import lru_cache
from hashlib import file_digest, sha256
from io import BytesIO
from itertools import product
from pathlib import Path
import os
import shutil
import tempfile

from ..cache import ContentStore, PackWriter, StatIndex, canonical_json, stage1_key
from ..dsl.native import FheFunction, _snapshot_raw
from ..mlir import inspect_scope, ir, passmanager
from . import __all__ as __all__
from . import _gate_reuse, _range_refinement as ranges
from ._range_refinement import RangeRefinement
from .nonlinear import DEFAULT_RECIPES, Recipe, RecipeRegistry, RecipeStep
from ._native_analysis import _bounds_for_args, _hard_gate, verify_fhe_crypto_contract
from ._native_artifact import (VerifiedNativeArtifact, _collect, _pack_threshold, _pack_writer, _stores,
                               _use_pack, serialize_stage1_artifact, verify_rns_artifact)
from ._native_bootstrap import BootstrapProfile
from ._native_bootstrap_plan import BootstrapBindings, BootstrapTrial
from ._native_bootstrap_strategy import BootstrapProposal, C2S_BASE, proposals
from ._native_c2s import consume_qp_plaintexts, verify_qp_store
from ._native_contracts import (CustomCall, CustomContract, CustomRegistry, DEFAULT_CUSTOM_CALLS, EVKRequirement,
                                InputRule, NumericalTransfer, OutputRule, RnsTemplate, SelfAddTemplate, TemplateStep, TemplateType)
from ._native_data import (CryptoContext, NumericWarning, PlanningUnsat, PrimeCatalog, Profile, Stage1Error, _ENCODER,
                           _host_manifest, catalog_candidates, feasible, require, scale_bits, scale_from_bits)
from ._native_island import has_island
from ._native_keyswitch_plan import plan_keyswitches, source_anchors
from ._native_keyswitch_strategy import candidates as keyswitch_candidates
from ._native_mlir import info, unpack
from ._native_planned import serialize_planned_artifact, verify_planned_artifact, verify_stage1_artifact
from ._native_plan import _function, _materialize, fhe_expand_and_inline, fhe_level_and_scale_plan
from ._planning import AuthorPipeline, Planning
from ._native_templates import finish_templates
from ._raw_store import StoredRaw, read_literal


def _run(module, pipeline):
    """Accept a registered pass name, or a full module-anchored pipeline."""
    require(isinstance(pipeline, str) and pipeline, 'expected an MLIR pass pipeline')
    text = pipeline if pipeline.startswith('builtin.module(') else f'builtin.module({pipeline})'
    with module.context:
        passmanager.PassManager.parse(text).run(module.operation)


def convert_fhe_to_rns(module, context, analysis=None, *, custom_calls=DEFAULT_CUSTOM_CALLS, allow_research=False,
                       bootstrap_profile=None, profile=Profile(), raw_sources=None, keyswitches=None, staged=None):
    """Convert frozen native FHE ports, then instantiate any checked RNS templates."""
    with module.context:
        attrs = module.operation.attributes
        if 'hefra.research_opaque' in attrs and unpack(attrs['hefra.research_opaque']):
            require(allow_research is True, 'opaque custom call requires research opt-in')
        # Rational basis hops are valid mathematical FHE/RNS IR, but M0 has
        # execution kernels only for one- and two-prime drops. Never silently
        # publish a projection for a transition which introduces a prime.
        fn = module.body.operations[0] if has_island(module) else _function(module, custom_calls, bootstrap_profile)
        block = fn.regions[0].blocks[0]
        for view in block.operations:
            op = view.operation
            if op.name == 'fhe.rescale_next':
                src = set(context.basis_at_level[info(op.operands[0].type)['level']])
                dst = set(context.basis_at_level[info(op.result.type)['level']])
                require(dst < src and len(src - dst) in (1, 2), 'rational/unsupported rescale is not enabled')
        actual = plan_keyswitches(module, context, custom_calls, bootstrap_profile, profile,
                                  replay=keyswitches, allow_research=allow_research)
        if keyswitches is None:  # Direct low-level conversion, without compile_stage1.
            keyswitches = actual
        require(actual == keyswitches, 'KeySwitch plan mismatch before conversion')
        keyswitches.annotate(module, block, context)
        _run(module, 'hefra-convert-fhe-to-rns')
        keyswitches.converted(module)
        return finish_templates(module, context, custom_calls, keyswitches=keyswitches, bootstrap_profile=bootstrap_profile,
                                profile=profile, raw_sources=raw_sources, staged=staged)


def _publish(artifact, root, allow_research, hit, *, stored_constants):
    # Layout is not in the cache key. Honor an explicit change even on a
    # hit, without modifying the cached artifact or its shared CAS.
    repack = 'HEFRA_PACK_THRESHOLD' in os.environ and any(
        _use_pack(scope, {r['sha256']: r for r in refs}) != (artifact.root/scope/'pack-index.json').exists()
        for scope, _, refs in _stores(artifact.manifest))
    if hit:
        verify_qp_store(artifact)  # freshly serialized candidates already checked their staged bytes
    with tempfile.TemporaryDirectory(prefix='.publish-', dir=root.parent) as tmp:
        dest = Path(tmp) / 's1'
        dest.mkdir()
        if repack:
            _collect(dest, artifact.manifest, {}, ContentStore(artifact.root/'raw', durable=False),
                     ContentStore(artifact.root/'pt', durable=False))
        for path in artifact.root.iterdir():
            if path.is_dir():
                if repack:
                    continue
                (dest/path.name).mkdir()
                for blob in path.iterdir():
                    os.link(blob, dest/path.name/blob.name, follow_symlinks=False)
            else:
                shutil.copyfile(path, dest/path.name)
        verified = verify_stage1_artifact(dest, allow_research=allow_research)
        # Gate 1B is metadata-only. Authenticate the file witnesses on the
        # actual links about to be published, including a concurrent hit.
        if stored_constants and verified.manifest['version'] == 1:
            store = ContentStore(dest/'raw')
            checked = set()
            for ref in verified.manifest['raw_blobs']:
                witness = stored_constants.get(ref['raw_id'])
                if witness is None:
                    continue
                require(witness == (ref['sha256'], ref['byte_len']), 'constant content mismatch')
                if witness not in checked:
                    read_literal(store, *witness)
                    checked.add(witness)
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


def _check_cached(artifact, key, storage, switches, plans, regions=None):
    # Old artifacts can be valid in isolation but are not valid hits for a
    # compiler that froze a different (or additional) plan, even in a race.
    m = artifact.manifest
    require(m['cache_key'] == key and m.get('evk_storage', 'full') == storage and
            canonical_json(m.get('keyswitch')) == canonical_json(switches) and
            canonical_json(m.get('regions')) == canonical_json(regions) and
            canonical_json(m.get('bootstrap', {}).get('plans', [])) == canonical_json(plans),
            'cached artifact key mismatch')


def _snapshot(module):
    source = BytesIO()
    module.operation.write_bytecode(source)
    return source.getvalue()


def _input_records(arguments, ctx, profile, bounds):
    inputs = _bounds_for_args(arguments, ctx, profile, bounds)
    return [(dict(real_interval=[b.lo, b.hi]) if b.lo is not None else dict(max_abs_bound=b.hi)) |
            dict(error=b.error) for b in inputs.values()]


def _select_plan(module, raw, contexts, candidates, profile, bounds, recipes, calls, allow_research,
                 ks_passes, implementation, preserve_fhe, *, has_opaque=False, region_candidates=(None,), reuse=None,
                 planning=None, author=None, raw_store=None, hints=(), range_edges=None):
    """Try entire graphs. Even a late KeySwitch failure must discard this trial's SSA and constants."""
    snapshot = None
    if (len(contexts) > 1 or len(candidates) > 1 or len(region_candidates) > 1 or
            (author is None and candidates[0] is not None)):
        snapshot = _snapshot(module)
    failures = []
    for index, ctx in enumerate(contexts):
        ctx.security_check()
        if author is not None:
            # Already expanded and checked: one entry block and no declarations.
            args = module.body.operations[0].regions[0].blocks[0].arguments
            records = _input_records(args, ctx, profile, bounds)
        for proposal, region in product(candidates, region_candidates):
            choices = ()
            try:
                contract = proposal.contract(ctx) if proposal else None
                trial_graph = snapshot
                if author is not None:
                    prepared = ir.Module.parse(snapshot) if snapshot is not None else module
                    contract, automatic = author.run(prepared, ctx, profile, records, contract)
                    # Only target search needs a second snapshot. Never rerun
                    # author placement or carry SSA handles into a retry.
                    trial_graph = _snapshot(prepared) if automatic and planning.boot == 'assist' else None
                if contract and contract.lift:
                    feasible(not has_opaque, 'SSE cannot be combined with opaque imports')
                for _ in range(128):
                    if author is not None and not choices:
                        scratch = prepared
                    else:
                        scratch = ir.Module.parse(trial_graph) if trial_graph is not None else module
                    sources = dict(raw)
                    trial = BootstrapTrial(contract, choices) if contract else None
                    try:
                        if hints:
                            edges = ranges.unpin(_function(scratch).regions[0].blocks[0], range_edges)
                            _materialize(scratch, ctx, profile, calls, sources, allow_research, trial, planning, edges)
                        elif planning is None:
                            fhe_level_and_scale_plan(scratch, ctx, profile, custom_calls=calls, raw_sources=sources,
                                                     allow_research=allow_research, bootstrap_profile=trial)
                        else:
                            _materialize(scratch, ctx, profile, calls, sources, allow_research, trial, planning)
                        if not trial:
                            # Drift and other port constraints are candidate-specific,
                            # including when v2 defers all physical switch choices.
                            _hard_gate(scratch, ctx, profile, calls, allow_research, recipes, raw_sources=sources,
                                       raw_store=raw_store)
                        if preserve_fhe:
                            # V2 freezes the logical FHE graph. Only after target
                            # selection is the set of native KS sites known.
                            return ctx, scratch, sources, None, None
                        bindings = None
                        if trial:
                            bindings = BootstrapBindings(tuple(trial.plans))
                            if region is not None:
                                from ._native_c2s_plan import propose
                                try:
                                    bindings = propose(scratch, bindings, ctx, region)
                                except Stage1Error:
                                    raise
                                except Exception as exc:
                                    raise Stage1Error(f'invalid C2S proposal: {exc}') from exc
                            block = _function(scratch, calls, bindings).regions[0].blocks[0]
                            bindings = replace(bindings, input_digest=bindings.origins(block))
                        switches = plan_keyswitches(scratch, ctx, calls, bindings, profile, passes=ks_passes,
                                                   implementation=implementation, allow_research=allow_research)
                        if trial:
                            with _gate_reuse.gate(reuse, scratch, capture=True):
                                verify_fhe_crypto_contract(scratch, ctx, profile, input_bounds=bounds, custom_calls=calls,
                                                           raw_sources=sources, allow_research=allow_research, recipes=recipes,
                                                           bootstrap_profile=bindings, keyswitches=switches, warn=False,
                                                           raw_store=raw_store,
                                                           range_refinements=ranges.rebind(hints, edges) if hints else None)
                            if region is not None:
                                from ._native_c2s_plan import implement
                                bindings, switches = implement(scratch, bindings, ctx, switches, region)
                        if hints:
                            # Only the winning trial can publish live SSA handles.
                            range_edges.clear()
                            range_edges.update(edges)
                        return ctx, scratch, sources, bindings, switches
                    except PlanningUnsat:
                        reuse = None  # candidate fallback takes the full final path
                        choices = trial.next_choices() if trial else None
                        if choices is None:
                            raise
                raise Stage1Error('bootstrap automatic target search limit reached; specify target_level')
            except PlanningUnsat as exc:
                reuse = None
                if proposal is None:
                    if index+1 == len(contexts):
                        raise
                    continue
                failures.append(f'{ctx.context_id[:12]} / {proposal.strategy}: {exc}')
    raise PlanningUnsat('UNSAT: no feasible bootstrap plan: ' + '; '.join(failures))


def compile_stage1(source, root, *, context, profile=Profile(), input_bounds=None, recipes=DEFAULT_RECIPES,
                   custom_calls=DEFAULT_CUSTOM_CALLS, allow_research=False, extra_passes=(), cache_dir=None,
                   host_pipeline=None, racy_window_ns=2_000_000_000, bootstrap_profile=None, bootstrap_passes=None,
                   keyswitch_passes=None, evk_storage=None, preserve_fhe=False, prelower_neg=False,
                   region_candidates=None, planning=None, range_refinements=None):
    """Compile a DSL function, native module, or (module, raw_sources) trace.

    planning=Planning(...) runs registered application-planning pipelines
    before scale completion, once per candidate (not per automatic target).
    Nonempty pipelines require allow_research=True and trusted native code.
    They are distinct from bootstrap_passes (decomposition) and extra_passes
    (post-plan). Without a pipeline strict scale also disables DSL management.

    Destination must not already exist. The optional local cache and destination
    must be on the same filesystem for zero-copy publication. The physical
    layout does not affect the cache key. HEFRA_PACK_THRESHOLD sets a distinct
    blob count (0 forces packing, off disables it); by default use 64, keeping
    PT catalogues under 64 MiB loose for legacy per-key readers. Stage 1
    HEFRA_PACK_SHARD_MIB accepts 64..128 (default 128).
    Bootstrap requires either a test-only BootstrapProfile or an ordered
    bootstrap_passes candidate list. External strategies require allow_research.
    HEFRA_E1_REUSE=0 disables reuse of the winning native trial's numerical
    report. The final Gate 1A still checks the graph and bindings on a miss.
    The default is the original fixed KeySwitch with full EVKs. Select
    evk_storage='compact' for lossless source projection, or give an ordered
    keyswitch_passes list (compact by default) to plan a scheme at each site.
    A research SSE template pins both cross-key sites and requires compact
    storage even with the default same-key strategy.

    region_candidates is an ordered research-only list of C2S proposals
    (first layer or all three, shared by compatible real K17 refreshes).
    Without bootstrap_passes it uses the unmodified L0 real K17 reference.
    No post-planning passes, custom calls or v2 islands on this path.

    preserve_fhe=True freezes v2 planned FHE before target selection. It
    supports prelower_neg=True for a verified negation island, but not Route A,
    nonlinear recipes, native bootstrap or preselected KeySwitch schemes.

    range_refinements is an optional sequence of RangeRefinement declarations.
    Use parameter and fhe.range_anchor names for a DSL function, or source
    SSA values for a module. Only the planned edges are checked at Gate 1A.
    """
    is_dsl = isinstance(source, FheFunction)
    hints = ranges.checked(range_refinements, dsl=is_dsl)
    range_edges = {} if hints else None
    require(type(preserve_fhe) is bool and type(prelower_neg) is bool and (preserve_fhe or not prelower_neg),
            'preserve_fhe and prelower_neg must be boolean; prelower_neg requires preserve_fhe=True')
    if preserve_fhe:
        require(not hints, 'planned artifacts do not support range refinements')
        require(bootstrap_profile is None and bootstrap_passes is None and keyswitch_passes is None
                and evk_storage in (None, 'full'),
                'planned artifacts do not support bootstrap, KeySwitch passes or compact EVKs')
    verify = verify_planned_artifact if preserve_fhe else verify_rns_artifact
    planning_version = ('planned-v2-neg' if prelower_neg else 'planned-v2') if preserve_fhe else 'native-v1'
    root = Path(root)
    require(not root.exists() and not root.is_symlink(), 'artifact destination already exists')
    require(type(allow_research) is bool, 'research authorization must be boolean')
    require(planning is None or type(planning) is Planning, 'expected a Planning policy')
    author = inferred = None
    if planning is not None and planning.passes:
        require(allow_research, 'planning passes require research opt-in')
        inferred = set()
    ks_passes, storage = keyswitch_candidates(keyswitch_passes, evk_storage, allow_research)
    contexts = catalog_candidates(context)
    first = contexts[0]
    root.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = None if cache_dir is None else Path(cache_dir)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        require(cache_dir.stat().st_dev == root.parent.stat().st_dev, 'cache must share artifact filesystem')
    with inspect_scope(), tempfile.TemporaryDirectory(prefix='.stage1-', dir=root.parent) as temp, ExitStack() as stack:
        private = cache_dir is None
        work = Path(temp) if private else cache_dir
        # A private trace has no future stat hits. Do not rewrite a growing
        # on-disk StatIndex per file or create a CAS inode per literal.
        index = StatIndex(work/'stat-index.json', racy_window_ns=racy_window_ns)
        if private:  # validate the public racy_window_ns option, but never persist this memo
            index = None

        def staging(scope):
            if private and _pack_threshold() is not None:
                return stack.enter_context(_pack_writer(work / scope))
            return ContentStore(work / scope, durable=not private)

        store, pt_store = staging('raw'), staging('pt')
        if is_dsl:
            require(1 << source.logN == first.N, 'source ring degree and catalog must agree')
            from ._native_offline import _limits
            # Only this trace owns a persistent source table. Host functions
            # and all later planning/collection use the ordinary writer.
            with store._stage_raw(_limits()) if isinstance(store, PackWriter) else nullcontext():
                if hints:
                    module, raw = source.trace(stat_index=index, store=store, manual=planning is not None and planning.manual,
                                               _inferred=inferred, _range_edges=range_edges)
                elif planning is None:
                    module, raw = source.trace(stat_index=index, store=store)
                else:
                    module, raw = source.trace(stat_index=index, store=store, manual=planning.manual, _inferred=inferred)
        else:
            original, raw = source if isinstance(source, tuple) else (source, {})
            require(isinstance(original, ir.Module), 'expected an @fhe_func or native MLIR trace')
            with original.context:
                # The public pass functions are destructive; compile is not.
                snapshot = BytesIO()
                original.operation.write_bytecode(snapshot)
                module = ir.Module.parse(snapshot.getvalue())
                if hints:
                    before = _function(original).regions[0].blocks[0]
                    after = _function(module).regions[0].blocks[0]
                    range_edges.update(zip(ranges.values(before), ranges.values(after), strict=True))
            raw = dict(raw)
        if hints:
            range_edges = {k: range_edges[k] for h in hints for k in (h.input, h.output) if k in range_edges}
        if is_dsl and host_pipeline is None:
            host_pipeline = source.metadata.get('host_pipeline')
        host = host_pipeline if isinstance(host_pipeline, dict) else ([] if host_pipeline is None else
               host_pipeline.trace(module.context, stat_index=index, store=store))
        _host_manifest(host)
        extra_passes = tuple(extra_passes)
        if region_candidates is not None:
            require(type(region_candidates) in (list, tuple) and region_candidates and
                    all(c is not None for c in region_candidates) and allow_research and not preserve_fhe and
                    bootstrap_profile is None and not extra_passes and len(contexts) == 1,
                    'C2S requires research opt-in, one context and no extra_passes or planned artifacts')
        fhe_expand_and_inline(module, first, recipes=recipes, custom_calls=custom_calls, raw_sources=raw,
                              _manual=planning is not None and planning.manual, _inferred=inferred, _range_edges=range_edges)
        with module.context, ir.Location.unknown():
            fn = _function(module)
            block = fn.regions[0].blocks[0]
            if inferred is not None:
                author = AuthorPipeline(module, fn, planning)
            names = source.input_names if is_dsl else tuple(f'arg{i}' for i in range(len(block.arguments)))
            bounds = (source.input_bounds if is_dsl else {}) | (input_bounds or {})
            bounds = {names.index(k) if type(k) is str and k in names else k: v for k,v in bounds.items()}
            weights, callees, inline_constants, stored_constants = [], set(), [], {}
            boot_count = 0
            for op in block.operations:
                name = op.operation.name
                if author is not None:
                    author.capture(op.operation, inferred)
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
                            actual = (_snapshot_raw(raw[key], shape[0]*8, store) if private else
                                      index.digest(raw[key], store=store, expected_size=shape[0]*8))
                            require(actual == digest, 'raw source changed since trace')
                    if type(raw[key]) is bytes:
                        inline_constants.append(key)
                    else:
                        stored_constants[key] = StoredRaw(digest, shape[0]*8)
                    weights.append(dict(sha256=digest, shape=shape, dtype='f64'))
                elif name == 'fhe.custom_call':
                    callees.add(ir.FlatSymbolRefAttr(op.attributes['callee']).value)
                elif name == 'fhe.bootstrap':
                    boot_count += 1
            inferred = None  # release trace-only handles before author rewrites
            # No author path is needed after staging. A sealed pack may still
            # be linked directly when planning adds no further literals.
            raw.update(stored_constants)
            raw_store = None
            if stored_constants and not preserve_fhe:
                if isinstance(store, PackWriter):
                    store.close()
                raw_store = store
            # A placement pass may create the first site. Only prepare templates
            # when supplied, not for every graph with a planning pipeline.
            need_boot = boot_count or (author is not None and (bootstrap_profile is not None or bool(bootstrap_passes)))
            calls = [custom_calls.resolve(k) for k in sorted(callees)]
            contracts = [dict(fingerprint=c.fingerprint(allow_research), contract=c.contract.manifest()) for c in calls]
            fingerprints = unpack(module.operation.attributes['hefra.recipes'])
            if preserve_fhe:
                require(not boot_count, 'unverified bootstrap: planned artifacts do not support bootstrap')
                require(not fingerprints, 'planned artifacts do not support nonlinear recipes')
                require(all(c.route == 'B' for c in calls), 'planned artifacts do not support Route A templates')
            if cache_dir is not None or need_boot or ks_passes:
                build, extensions = _native_identity()
            if cache_dir is not None:
                normalized = module.operation.get_asm(print_generic_op_form=True, enable_debug_info=False)
                if hints:
                    source_ranges = ranges.control(block, hints, range_edges)
            if hints:
                range_edges = ranges.pin(block, range_edges)
            implementation = sha256(canonical_json([build, extensions])).hexdigest() if need_boot or ks_passes else None
            if region_candidates is not None:
                require(boot_count and not calls, 'C2S requires refreshes and no custom calls')
            if region_candidates is not None and bootstrap_passes is None:
                template = {64: 's2c_n64_real_k17', 512: 's2c_signed512'}.get(first.N, 's2c_q43_real_k17')
                candidates = (BootstrapProposal(C2S_BASE, template, 1., implementation, input_level=3),)
            else:
                candidates = proposals(bootstrap_profile, bootstrap_passes, need_boot, first.N, allow_research, implementation)
            reuse = _gate_reuse.Trial() if need_boot and not calls and not extra_passes else None
            ctx, module, raw, bindings, switches = _select_plan(module, raw, contexts, candidates, profile, bounds,
                                                                recipes, custom_calls, allow_research,
                                                                ks_passes, implementation, preserve_fhe,
                                                                has_opaque=any(c.route == 'B' for c in calls),
                                                                region_candidates=region_candidates or (None,), reuse=reuse,
                                                                planning=planning, author=author, raw_store=raw_store,
                                                                hints=hints, range_edges=range_edges)
            if bindings and any(p.contract.lift for p in bindings.plans):
                require(evk_storage != 'full', 'SSE requires compact EVK storage')
                storage = 'compact'
            # Planning replaces the original function, possibly the entire module.
            block = _function(module, custom_calls, bindings).regions[0].blocks[0]
            plans = []
            regions = bindings.region_manifest() if bindings else None
            passes = [dict(name=p, options={}) for p in extra_passes]
            if bindings:
                plans = [p.manifest() for p in bindings.plans]
                fingerprints.extend(p.contract.profile.fingerprint() for p in bindings.plans)
                passes.insert(0, dict(name='bootstrap-search-v1', options=dict(
                    candidates=[asdict(c) for c in candidates], plans=plans)))
                if regions:
                    planning_version = 'native-v1-explicit-regions-1'
                    passes.append(dict(name='c2s-double-explicit-v1', options=regions))
            records = _input_records(block.arguments, ctx, profile, bounds)
            if extra_passes:
                if switches is not None:
                    anchors = source_anchors(block, ctx)
                if hints:
                    pins = ranges.pin(block, range_edges)
                for pipeline in extra_passes:
                    _run(module, pipeline)
                if hints:
                    block = _function(module, custom_calls, bindings).regions[0].blocks[0]
                    range_edges = ranges.unpin(block, pins)
                if switches is not None:
                    block = _function(module, custom_calls, bindings).regions[0].blocks[0]
                    require(anchors == source_anchors(block, ctx), 'KeySwitch or private call input SSA changed')
                    switches = switches.renumber(plan_keyswitches(module, ctx, custom_calls, bindings, profile,
                                                                  replay=switches, allow_research=allow_research))
            refinements = ranges.rebind(hints, range_edges) if hints else None
            key = None
            if cache_dir is not None:
                if planning is not None:
                    options = asdict(planning)
                    if author is not None:
                        # The pipeline may read candidate-specific information.
                        # Bind the actual result, not just its registered name.
                        result_ir = module.operation.get_asm(print_generic_op_form=True, enable_debug_info=False)
                        options['result_sha256'] = sha256(result_ir.encode()).hexdigest()
                    passes.insert(0, dict(name='application-planning-v1', options=options))
                switch_plan = switches.manifest() if switches is not None else None
                if switches is not None:
                    passes.append(dict(name='keyswitch-search-v2', options=dict(candidates=ks_passes, storage=storage,
                                                                               plan=switch_plan)))
                inputs = dict(names=names, bounds=records, inline_constants=inline_constants)
                if hints:
                    inputs['range_refinements'] = [source_ranges, ranges.control(block, refinements)]
                if raw_store is not None:
                    # Separate these witnesses from historical opaque files,
                    # v2 inline-only replay and in-memory E1 evidence.
                    inputs['stored_constants'] = list(stored_constants)
                key = stage1_key(source_ir=normalized, raw_weights=weights, input_contract=inputs,
                                 output_budget=profile.manifest(), orchestration_contract=host,
                                 parameter_catalog=dict(ordered_candidates=[c.to_dict() for c in contexts], selected=ctx.context_id),
                                 basis_at_level=ctx.basis_at_level, security_policy=ctx.security_profile,
                                 rel_tol=profile.rel_tol, rn64_version='1', planning_version=planning_version, analysis_version='native-v1',
                                 encoder_convention=_ENCODER, nonlinear_recipes=fingerprints,
                                 custom_calls=[rec['fingerprint'] for rec in contracts],
                                 passes=passes, extensions=extensions, hefra_build_id=build)
                dest = cache_dir/'stage1'/key
                if dest.exists():
                    cached = verify(dest, allow_research=allow_research)
                    _check_cached(cached, key, storage, switch_plan, plans, regions)
                    return _publish(cached, root, allow_research, hit=True, stored_constants=stored_constants)
            with _gate_reuse.gate(reuse, module):
                analysis = verify_fhe_crypto_contract(module, ctx, profile, input_bounds=bounds, custom_calls=custom_calls,
                                                      raw_sources=raw, allow_research=allow_research, recipes=recipes,
                                                      bootstrap_profile=bindings, keyswitches=switches, raw_store=raw_store,
                                                      range_refinements=refinements)
            if preserve_fhe:
                serialize = serialize_planned_artifact
                options = dict(prelower_neg=prelower_neg)
            else:
                convert_fhe_to_rns(module, ctx, analysis, custom_calls=custom_calls, allow_research=allow_research,
                                   bootstrap_profile=bindings, profile=profile, raw_sources=raw, keyswitches=switches,
                                   staged=pt_store)
                serialize = serialize_stage1_artifact
                options = dict(bootstrap_plans=plans, keyswitches=switches, evk_storage=storage, staged_pt=pt_store,
                               regions=regions)
            # Serialize privately: another compiler can finish at any point
            # after the cache lookup, even before our serializer starts. Only
            # a conflicting *publication* can turn an I/O error into a hit.
            candidate = Path(temp)/'candidate' if cache_dir is not None else root
            result = serialize(module, candidate, context=ctx, profile=profile, analysis=analysis, raw_sources=raw,
                               staged=store, input_names=names, input_records=records, recipes=fingerprints,
                               custom_contracts=contracts, host_pipeline=host, allow_research=allow_research,
                               cache_key=key, **options)
            if cache_dir is None:
                return result
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                candidate.rename(dest)
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not dest.is_dir():
                    raise
                result = verify(dest, allow_research=allow_research)
                _check_cached(result, key, storage, switch_plan, plans, regions)
                verify_qp_store(result)  # a concurrent publisher supplied these files
            else:
                result = replace(result, root=dest)
        return _publish(result, root, allow_research, hit=False, stored_constants=stored_constants)
