"""Temporary typed template and bootstrap declarations and their RNS instantiation.

Only Route B passes through fhe.custom_call/rns.opaque_call. A general Route A
site uses a private signature so the native type converter lowers its ports,
then disappears. Never publish this intermediate calling convention.
"""
from ..mlir import ir, passmanager
from ._native_bootstrap import BootstrapSite
from ._native_bootstrap_plan import BootstrapBindings, PLAN_BINDING
from ._native_contracts import RnsTemplate, _basis_attr, logical_data
from ._native_data import CryptoContext, Stage1Error, require
from ._native_mlir import attr, info, unpack
from ._native_island import inline_planned_islands
from ._native_keyswitch_scheme import galois_element
from .nonlinear import digest


_ID = 'hefra.template_id'
_TEMPLATE = 'hefra.template_sha256'
_CONTRACT = 'hefra.contract_sha256'
_PARAMS = 'hefra.template_params'


def emit_template_call(fn, symbol, call, operands, results, params):
    sig = ir.FunctionType.get([v.type for v in operands], results)
    attrs = {'sym_name': attr(symbol), 'sym_visibility': attr('private'), 'function_type': ir.TypeAttr.get(sig),
             _ID: attr(call.contract.semantic_id), _TEMPLATE: attr(call.template.sha256), _CONTRACT: attr(call.contract.sha256)}
    if params is not None:
        attrs[_PARAMS] = params
    ir.Operation.create('func.func', regions=1, attributes=attrs, ip=ir.InsertionPoint(fn))
    return ir.Operation.create('func.call', operands=operands, results=results,
                               attributes={'callee': ir.FlatSymbolRefAttr.get(symbol)}).results


def function_layout(module, custom_calls=None, bootstrap_profile=None):
    """Return the definition and the *only* declarations legal at this stage.

    By default no declarations/calls are legal (source and final artifacts).
    In the intermediate module, bind every private signature to registered
    immutable data and a use; a visibility flag alone is not authorization.
    The caller's MLIR verifier checks symbol resolution and signature equality.
    """
    fn, declarations = None, {}
    for view in module.body.operations:
        op = view.operation
        require(op.name == 'func.func', 'expected a single defined Stage 1 function')
        if len(op.regions[0].blocks):
            require(fn is None and len(op.regions[0].blocks) == 1, 'expected one single-block Stage 1 function')
            fn = op
            continue
        a = op.attributes
        symbol = unpack(a['sym_name'])
        require(symbol not in declarations, 'duplicate private template symbol')
        site = BootstrapSite.from_declaration(a, bootstrap_profile)
        if site is not None:
            declarations[symbol] = op, site
            continue
        required = {'sym_name', 'sym_visibility', 'function_type', _ID, _TEMPLATE, _CONTRACT}
        require(custom_calls is not None and required <= set(a) <= required | {_PARAMS}
                and unpack(a['sym_visibility']) == 'private', 'unexpected Stage 1 function declaration')
        call = custom_calls.resolve(unpack(a[_ID]))
        require(call.route == 'A' and type(call.template) is RnsTemplate and call.template.sha256 == unpack(a[_TEMPLATE])
                and call.contract.sha256 == unpack(a[_CONTRACT]), 'private declaration does not match registered RNS template')
        if _PARAMS in a:
            params = unpack(a[_PARAMS])
            require(type(params) is dict and logical_data(params), 'invalid custom call parameters')
        declarations[symbol] = op, call
    require(fn is not None, 'missing defined Stage 1 function')
    used, boot_sites = set(), []
    for view in fn.regions[0].blocks[0].operations:
        op = view.operation
        if op.name == 'func.call':
            symbol = ir.FlatSymbolRefAttr(op.attributes['callee']).value
            require(symbol in declarations and set(op.attributes) == {'callee'}, 'unexpected Stage 1 func.call')
            used.add(symbol)
            if isinstance(declarations[symbol][1], BootstrapSite):
                boot_sites.append(symbol)
    if type(bootstrap_profile) is BootstrapBindings:
        require(boot_sites == [p.symbol for p in bootstrap_profile.plans], 'bootstrap site order or use mismatch')
    require(used == declarations.keys(), 'unreferenced private template declaration')
    return fn, declarations


def _logical_evk(t, kind, step, context):
    """V2 inventory before target selection; it does not freeze native KS sites."""
    basis = tuple(t['basis'])
    require(t['kind'] in ('fhe.ct', 'rns.ct') and context.ordered_P and basis in context.basis_at_level,
            'invalid custom EVK source')
    g = galois_element(context, kind, step)
    src, dst = ('s^2', 's') if kind == 'relin' else ('s', 'inv_sigma_s')
    key = t['keyset'] + '.' + kind + ('' if g is None else '.' + str(g))
    return dict(ctx=t['ctx'], keyset=t['keyset'], key_name=key, kind=kind, galois_elt=g,
                basis=basis + context.ordered_P, active_digits=list(context.active_digits(basis)),
                src=src, dst=dst, dir=src+'->'+dst)


def _evk_fields(port_type, plan, scheme):
    t = info(port_type)
    fields = plan.lowering(scheme)
    require(t['kind'] == 'rns.ct' and tuple(t['basis']) == fields['active_Q'] and t['keyset'] == fields['keyset'],
            'invalid custom EVK source')
    active = list(fields['active_digit_ids'])
    bp = _basis_attr((*fields['active_Q'], *fields['ordered_P']))
    kind, g, key = plan.requirement.kind, plan.requirement.galois_elt, plan.evk_id
    src, dst = ('s^2', 's') if kind == 'relin' else ('s', 'inv_sigma_s')
    ctx, ks = (ir.FlatSymbolRefAttr.get(t[k]) for k in ('ctx', 'keyset'))
    g_field = '' if g is None else f'galois_elt={g}, '
    ty = ir.Type.parse(f'!rns.evk<ctx={ctx}, keyset={ks}, kind={kind}, {g_field}src="{src}", dst="{dst}", '
                       f'basis={bp}, active_digits={active}>')
    attrs = {'key_name': attr(key), 'kind': attr(kind), 'dir': attr(src+'->'+dst),
             'basis': bp, 'active_digits': ir.DenseI32ArrayAttr.get(active)}
    if g is not None:
        attrs['galois_elt'] = attr(g)
    return ty, attrs


def _evk(operand, plan, scheme, cache):
    ty, attrs = _evk_fields(operand.type, plan, scheme)
    key = plan.evk_id
    # Equal EVK types can still denote different digit partitions.
    if (ty, key) not in cache:
        cache[ty, key] = ir.Operation.create('rns.evk_ref', results=[ty], attributes=attrs).result
    return cache[ty, key]


def _step_attrs(step):
    """Translate logical template attributes into the registered ODS schema."""
    a = dict(step.attrs)
    key = {'drop_limbs': 'target_basis', 'mod_up': 'digit_idx', 'key_switch_inner': 'active_digit_ids',
           'automorphism': 'galois_elt'}.get(step.op)
    require(set(a) == ({key} if key else set()), f'invalid attributes for rns.{step.op}')
    if key is None:
        return {}
    value = a[key]
    if key == 'target_basis':
        require(type(value) is tuple, 'expected ordered target_basis')
        value = _basis_attr(value)
    elif key == 'active_digit_ids':
        require(type(value) is tuple and value and all(0 <= v < 1 << 31 for v in value), 'invalid active_digit_ids')
        value = ir.Attribute.parse(f'dense<{list(value)}> : tensor<{len(value)}xi32>')
    elif key == 'digit_idx':
        require(type(value) is int and 0 <= value < 1 << 31, 'invalid digit_idx')
        value = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), value)
    else:
        require(type(value) is int, 'invalid galois_elt')
        value = attr(value)
    return {key: value}


def _expand(template, inputs, results, keys):
    values = [*inputs, *keys]
    ports = tuple(v.type for v in inputs), results, tuple(v.type for v in keys)
    for step in template.steps:
        op = ir.Operation.create('rns.' + step.op, operands=[values[i] for i in step.operands],
                                 results=[ref.resolve(*ports) for ref in step.results], attributes=_step_attrs(step))
        values.extend(op.results)
    outputs = tuple(values[i] for i in template.returns)
    require(tuple(v.type for v in outputs) == results, 'RNS template result types do not implement the contract')
    return outputs


def finish_templates(module, context, custom_calls, *, keyswitches, bootstrap_profile=None, profile=None,
                     raw_sources=None, staged=None):
    """Inline private calls, append Route B EVKs, and replay Gate 1B."""
    with module.context, ir.Location.unknown():
        module.operation.verify()
        attrs = module.operation.attributes
        require('rns.crypto_context' in attrs and CryptoContext.from_dict(unpack(attrs['rns.crypto_context'])) == context,
                'converted module crypto context mismatch')
        inline_planned_islands(module, context)
        fn, declarations = function_layout(module, custom_calls, bootstrap_profile)
        evks, expanded = {}, []
        custom_keys = (p for p in keyswitches.sites if p.requirement.contract_id is not None)
        block = fn.regions[0].blocks[0]
        for view in list(block.operations):
            op = view.operation
            require(not op.regions and (op.name.startswith('rns.') or op.name in ('func.call', 'func.return')),
                    f'unexpected operation in converted function: {op.name}')
            if op.name == 'rns.evk_ref':
                evks.setdefault((op.result.type, unpack(op.attributes['key_name'])), op.result)
            if op.name not in ('func.call', 'rns.opaque_call'):
                continue
            if op.name == 'func.call':
                symbol = ir.FlatSymbolRefAttr(op.attributes['callee']).value
                _, call = declarations[symbol]
                if isinstance(call, BootstrapSite):
                    call.inline(op, context, profile, raw_sources, keyswitches, staged)
                    expanded.append(call.profile.fingerprint())
                    continue
            else:
                call = custom_calls.resolve(unpack(op.attributes['callee']))
                require(call.route == 'B' and unpack(op.attributes['contract_sha256']) == call.contract.sha256,
                        'opaque call must match a registered Route B contract')
            c = call.contract
            inputs, outputs = tuple(op.operands), tuple(v.type for v in op.results)
            require(all((info(v.type) or {}).get('kind') in ('rns.ct', 'rns.pt') for v in inputs)
                    and outputs == c.infer(tuple(v.type for v in inputs), context), 'converted custom contract port mismatch')
            with op.location, ir.InsertionPoint(op):
                keys = tuple(_evk(inputs[e.input_index], next(custom_keys), keyswitches.scheme, evks)
                             for e in c.required_evks)
                if call.route == 'A':
                    replacements = _expand(call.template, inputs, outputs, keys)
                elif keys:
                    replacements = ir.Operation.create(op.name, operands=[*inputs, *keys], results=outputs,
                                                       attributes=dict(op.attributes.items())).results
                else:
                    continue
                for old, new in zip(op.results, replacements, strict=True):
                    old.replace_all_uses_with(new)
                op.erase()
        require(next(custom_keys, None) is None, 'unused custom KeySwitch plan')
        for decl, _ in declarations.values():
            decl.erase()
        if expanded:
            # Anchor selectors index the original nonlinear recipes. Append
            # only after Gate 1A, using actual expansions, not source counts.
            prior = unpack(attrs['hefra.recipes']) if 'hefra.recipes' in attrs else []
            attrs['hefra.recipes'] = attr(prior + expanded)
            if type(bootstrap_profile) is BootstrapBindings:
                attrs[PLAN_BINDING] = attr(digest([p.manifest() for p in bootstrap_profile.plans]))
        regions = bootstrap_profile.region_manifest() if type(bootstrap_profile) is BootstrapBindings else None
        if regions:
            from ._native_c2s import REGION_BINDING
            from ._native_artifact import _rns_layout
            bound = set()
            for plan in bootstrap_profile.plans:
                for region in plan.regions:
                    if region.symbol not in bound:
                        region.persist(module, context, keyswitches, plan.literals, staged)
                        bound.add(region.symbol)
            attrs[REGION_BINDING] = attr(digest(regions))
            _rns_layout(module, regions)
        else:
            function_layout(module)  # No temporary symbols or calls in public bytecode.
        try:
            passmanager.PassManager.parse('builtin.module(hefra-verify-rns-artifact)').run(module.operation)
        except Exception as exc:
            raise Stage1Error(f'Gate 1B: {exc}') from exc
    return module
