"""Version 2 Stage 1: one portable, planned SSA program, before target selection.

V1 intentionally keeps its stat-only RNS reload gate. V2 replays Gate 1A,
including the original inline-literal witnesses, so it checks blob contents.
Neither a manifest digest nor a private symbol is a numerical proof.
"""
from dataclasses import replace
from pathlib import Path
import stat
import tempfile

from ..cache import ContentStore, canonical_json, stage1_root_digest
from ..mlir import create_context, ir
from ._native_analysis import _PRIMITIVES, _literal_values, verify_fhe_crypto_contract
from ._native_artifact import (VerifiedNativeArtifact, _BINDING, _INDEX, _MANIFEST, _RESEARCH,
                               _check_files, _check_inputs, _check_metadata, _collect, _contracts, _control,
                               _digest, _function, _index, _json, _port, _same, _sha, verify_rns_artifact)
from ._native_contracts import CustomCall, CustomRegistry, logical_data, logical_id
from ._native_data import Profile, Stage1Error, require, scale_bits
from ._native_island import has_island, make_neg_island, recover_neg
from ._native_mlir import attr, crypto_attr, info, unpack
from ._native_plan import _SOURCE_ATTRS
from ._native_templates import _logical_evk
from ._raw_store import StoredRaw, read_literal


_PROGRAM = 'program.mlirbc'
_CONTEXT = 'fhe.crypto_context'
_KEYS = {'fhe.rotate': 'rot', 'fhe.conjugate': 'conj', 'fhe.relin': 'relin'}


def _planned_port(ty, ctx):
    if isinstance(ty, ir.RankedTensorType):
        port = _port(ty, ctx)
        require(port['dtype'] == 'f64', 'expected a raw slot tensor')
        return port
    port = info(ty)
    require(port and port['kind'] in ('fhe.ct', 'fhe.pt') and port['ctx'] == 'ctx0'
            and ('keyset' not in port or logical_id(port['keyset']))
            and type(port['level']) is int and 0 <= port['level'] < len(ctx.basis_at_level), 'invalid planned port')
    require(not port.get('keyset', '').startswith('boot_sparse_'), 'unbound sparse keyset')
    port.update(domain='ntt', basis=ctx.basis_at_level[port['level']], scale_bits=scale_bits(port.pop('scale')))
    return port


def _scan(module, ctx, names, bounds, contracts, analysis, inline_ids):
    """Only called on the actual Gate 1A graph (a proven island is recovered first)."""
    a = module.operation.attributes
    require(set(a) <= {_CONTEXT, _BINDING, _RESEARCH} and a[_CONTEXT] == crypto_attr(ctx),
            'unexpected planned module attributes or crypto context')
    require((_RESEARCH not in a and not contracts) or (contracts and a.get(_RESEARCH) == attr(True)),
            'planned research authorization mismatch')
    fn = _function(module)
    name = unpack(fn.attributes['sym_name'])
    require(logical_id(name) and set(fn.attributes) == {'sym_name', 'function_type'}, 'invalid function metadata')
    block = fn.regions[0].blocks[0]
    *ops, ret = [view.operation for view in block.operations]
    loc = ir.Location.unknown()
    require(module.operation.location == fn.location == ret.location == loc and not ret.attributes
            and all(v.location == loc for v in block.arguments), 'nonportable planned function or locations')
    _check_inputs(names, bounds, len(block.arguments))
    ports, dependencies, raw_ids = {}, {}, {}
    raw, evks, imports = [], [], []

    def port(v):
        if v.type not in ports:
            ports[v.type] = _planned_port(v.type, ctx)
        return ports[v.type]

    inputs = [port(v) for v in block.arguments]
    for op in ops:
        kind = op.name.removeprefix('fhe.')
        attrs = op.attributes
        allowed = _SOURCE_ATTRS.get(kind, set())
        if kind == 'custom_call':
            allowed = allowed | {'contract', 'contract_sha256', 'hefra.custom_route'}
        require(op.name in _PRIMITIVES and op.location == loc and not op.regions and set(attrs) <= allowed,
                f'unexpected planned operation, attributes or location: {op.name}')
        outs = [port(v) for v in op.results]
        dep = set().union(*(dependencies.get(v, ()) for v in op.operands))
        if kind == 'const_raw':
            key, digest = unpack(attrs['raw_id']), unpack(attrs['sha256'])
            shape = list(attrs['shape'])
            require(logical_id(key) and _digest(digest) and shape == outs[0]['shape'], 'invalid planned raw reference')
            rec = dict(raw_id=key, sha256=digest, shape=shape, dtype='f64', byte_len=shape[0]*8,
                       inline=key in inline_ids)
            require(raw_ids.setdefault(key, rec) == rec, 'conflicting raw_id references')
            raw.append(rec)
        elif op.name in _KEYS:
            step = unpack(attrs['step']) if kind == 'rotate' else None
            key = _logical_evk(port(op.operands[0]), _KEYS[op.name], step, ctx)
            if kind != 'rotate' or key['galois_elt'] != 1:
                evks.append(key)
        elif kind == 'custom_call':
            callee = ir.FlatSymbolRefAttr(attrs['callee']).value
            c = contracts[callee]
            params = unpack(attrs['params']) if 'params' in attrs else {}
            require(attrs.get('hefra.custom_route') == attr('B') and type(params) is dict and logical_data(params)
                    and ('params' not in attrs or attrs['params'] == attr(params)), 'invalid planned custom call')
            dep.add(len(imports))
            imports.append(dict(callee=callee, contract_sha256=c.sha256, params=params, approval='pending',
                                call_site_proven=analysis.pending[op.results[0]]))
            evks.extend(_logical_evk(port(op.operands[e.input_index]), e.kind, e.step, ctx) for e in c.required_evks)
        if dep:
            dependencies.update((v, dep) for v in op.results)
    require(set(contracts) == {r['callee'] for r in imports}, 'planned custom declarations do not match the program')
    for i, rec in enumerate(imports):
        rec['dependent_outputs'] = [j for j, v in enumerate(ret.operands) if i in dependencies.get(v, ())]
    face = dict(function=name, inputs=inputs, outputs=[port(v) for v in ret.operands], input_names=names, input_bounds=bounds)
    return dict(interface=face, raw_blobs=raw, pt_blobs=[], evks=evks, imports=imports, research=bool(imports),
                numerical_status=analysis.conclusion, diagnostic=analysis.diagnostic,
                conditional_status=analysis.conditional_conclusion)


def _route_b(records, allow_research):
    contracts = _contracts(records, allow_research)
    require(len(contracts) == len(records), 'planned artifacts do not support Route A templates')
    return contracts


def _raw_sources(store, refs, slots):
    # V2 freezes the set of visible witnesses. Replay those from the artifact
    # store without retaining their bytes. Authenticate opaque blobs too, but
    # never promote them to witnesses when reloading an old artifact.
    sources = {}
    for rec in refs:
        if rec['inline'] is True:
            sources[rec['raw_id']] = StoredRaw(rec['sha256'], rec['byte_len'])
        else:
            size = rec['byte_len']
            require(0 < size <= 8*slots and size % 8 == 0, 'invalid planned raw length')
            _literal_values(read_literal(store, rec['sha256'], size))
    return sources


def verify_planned_artifact(root, *, allow_research=False):
    root = Path(root)
    try:
        require(type(allow_research) is bool, 'research authorization must be boolean')
        require(stat.S_ISDIR(root.lstat().st_mode), 'expected regular artifact directory')
        controls = {name: _control(root, name) for name in (_MANIFEST, _INDEX, _PROGRAM)}
        program = controls[_PROGRAM]
        manifest = _json(controls[_MANIFEST])
        m = manifest.copy()
        require(program.startswith(b'ML\xefR') and m.pop('program_sha256') == _sha(program), 'bytecode digest mismatch')
        ctx = _check_metadata(m, version=2)
        require(not m['recipes'] and m['pt_blobs'] == [], 'unsupported planned recipes or preencoded blobs')
        require(m['stat_index_sha256'] == _sha(controls[_INDEX]) and _same(_json(controls[_INDEX]), _index(m['raw_blobs'])),
                'stat-index/raw reference mismatch')
        contracts = _route_b(m['custom_contracts'], allow_research)
        registry = CustomRegistry(CustomCall(c, 'B') for c in contracts.values())
        _check_files(root, m, program=_PROGRAM)
        store = ContentStore(root/'raw')
        sources = _raw_sources(store, m['raw_blobs'], ctx.N//2)
        with create_context(), ir.Location.unknown():
            module = ir.Module.parse(program)
            module.operation.verify()
            binding = module.operation.attributes.get(_BINDING)
            require(isinstance(binding, ir.StringAttr) and binding.value == _sha(canonical_json(m)),
                    'bytecode/manifest metadata digest mismatch')
            # Keep the original mixed program for conversion. Gate 1A may only
            # see a negation in place of the island after the full body proof.
            planned, islands = module, []
            if has_island(module):
                planned = ir.Module.parse(program)
                islands = recover_neg(planned, ctx)
            require(_same(m['rns_islands'], islands), 'planned RNS island metadata mismatch')
            face = m['interface']
            names, bounds = face['input_names'], face['input_bounds']
            analysis = verify_fhe_crypto_contract(planned, ctx, Profile.from_manifest(m['profile']),
                                                  input_bounds=dict(enumerate(bounds)), custom_calls=registry,
                                                  raw_sources=sources, raw_store=store if sources else None,
                                                  allow_research=allow_research, warn=False)
            derived = _scan(planned, ctx, names, bounds, contracts, analysis, sources)
            require(all(_same(m[k], v) for k, v in derived.items()), 'planned manifest/program metadata mismatch')
            for op in m['host_pipeline']['ops'] if m['host_pipeline'] else ():
                if op['op'] == 'fhe_call':
                    require(op['callee'] == face['function'] and len(op['operands']) == len(names)
                            and len(op['results']) == len(face['outputs']), 'host pipeline entry signature mismatch')
        digest = stage1_root_digest(control_artifacts=controls, blob_refs=[
            dict(sha256=r['sha256'], shape=r['shape'], dtype=r['dtype'], size=r['byte_len']) for r in m['raw_blobs']])
        return VerifiedNativeArtifact(module, root, ctx, manifest, digest, custom_calls=registry)
    except Exception as exc:
        if isinstance(exc, Stage1Error) and str(exc) == 'constant content mismatch':
            raise Stage1Error('planned Gate 1A: planned raw blob digest mismatch') from exc
        raise Stage1Error(f'planned Gate 1A: {exc}') from exc


def verify_stage1_artifact(root, *, allow_research=False):
    """Reopen v1 RNS or v2 planned/mixed bytecode in a fresh registered context."""
    # Each dispatch target independently checks version and its exact file set.
    verify = verify_planned_artifact if (Path(root)/_PROGRAM).exists() else verify_rns_artifact
    return verify(root, allow_research=allow_research)


def serialize_planned_artifact(module, root, *, context, profile, analysis, raw_sources, staged, input_names,
                               input_records, recipes, custom_contracts, host_pipeline, allow_research, cache_key,
                               prelower_neg):
    """Freeze Gate 1A SSA without lowering future selection sites."""
    root = Path(root)
    require(not root.exists() and not root.is_symlink(), 'artifact destination already exists')
    require(not recipes, 'planned artifacts do not support nonlinear recipes')
    contracts = _route_b(custom_contracts, allow_research)
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.s1-', dir=root.parent) as tmp:
        dest = Path(tmp)/'artifact'
        dest.mkdir()
        with module.context, ir.Location.unknown() as loc:
            attrs = module.operation.attributes
            for key in ('hefra.recipe_selectors', 'hefra.recipes'):
                if key in attrs:
                    require(attrs[key] == attr([]), 'unexpected planned nonlinear recipe metadata')
                    del attrs[key]
            fn = _function(module)
            block = fn.regions[0].blocks[0]
            module.operation.location = fn.location = loc
            for v in block.arguments:
                v.set_location(loc)
            for op in block.operations:
                op.operation.location = loc
            inline_ids = {k for k, v in raw_sources.items() if type(v) is bytes}
            derived = _scan(module, context, list(input_names), list(input_records), contracts, analysis, inline_ids)
            islands = make_neg_island(module) if prelower_neg else []
            index = canonical_json(_index(derived['raw_blobs']))
            m = dict(version=2, cache_key=cache_key, context_id=context.context_id, crypto_context=context.to_dict(),
                     profile=profile.manifest(), recipes=[], custom_contracts=custom_contracts, host_pipeline=host_pipeline,
                     rns_islands=islands, stat_index_sha256=_sha(index), **derived)
            _check_metadata(m, version=2)
            attrs[_BINDING] = attr(_sha(canonical_json(m)))
            with (dest/_PROGRAM).open('wb') as f:
                module.operation.write_bytecode(f)
        _collect(dest, m, raw_sources, staged)
        (dest/_INDEX).write_bytes(index)
        (dest/_MANIFEST).write_bytes(canonical_json(dict(m, program_sha256=_sha((dest/_PROGRAM).read_bytes()))))
        artifact = verify_planned_artifact(dest, allow_research=allow_research)
        dest.rename(root)
        return replace(artifact, root=root)
