"""Collect actual CKKS switches, including private bodies, before conversion."""
from collections import Counter
from dataclasses import asdict, dataclass, replace
from io import BytesIO
from types import MappingProxyType

from ..mlir import ir
from ._native_bootstrap import BootstrapSite
from ._native_data import require
from ._native_island import has_island, recover_neg
from ._native_keyswitch_scheme import KeySwitchPlan, KeySwitchRequirement, KeySwitchScheme, galois_element, variant
from ._native_keyswitch_strategy import FIXED, Selection, check_site, scheme_table, select
from ._native_mlir import attr, info, unpack

KS_BINDING = 'hefra.keyswitch_plan_sha256'
_MARKER = 'hefra.keyswitch_planned'
_PLAN = 'hefra.keyswitch'
_KINDS = {'fhe.rotate': 'rot', 'fhe.conjugate': 'conj', 'fhe.relin': 'relin'}


def primitive(op, ctx):
    kind = _KINDS.get(op.name)
    if kind is not None:
        g = galois_element(ctx, kind, unpack(op.attributes['step']) if kind == 'rot' else None)
        if g != 1:
            return kind, g


@dataclass(frozen=True)
class KeySwitchBindings:
    scheme: KeySwitchScheme | None
    sites: tuple[KeySwitchPlan, ...]
    inner_sites: tuple[int, ...]
    selection: Selection | None = None

    def __post_init__(self):
        ordinary = {}
        for site in self.sites:
            req = site.requirement
            if req.contract_id is None and req.kind != 'cross':
                ordinary.setdefault(req.scope, []).append(site)
        # Preserve inlined order within each scope, outside the frozen wire data.
        index = {scope: tuple(sites) for scope, sites in ordinary.items()}
        object.__setattr__(self, '_ordinary', MappingProxyType(index))

    def manifest(self):
        if self.sites:
            common = dict(sites=[asdict(p) for p in self.sites], inner_sites=self.inner_sites)
            if self.selection:
                return dict(version=2, strategy=self.selection.strategy,
                            implementation_sha256=self.selection.implementation_sha256,
                            schemes=scheme_table(self.scheme, self.selection), **common)
            return dict(version=1, scheme=asdict(self.scheme), **common)

    def width(self, site):
        return self.selection.choices[site.requirement.site_id][1] if self.selection else 0

    def lowering(self, site):
        if not self.width(site):
            return site.lowering(self.scheme)
        count, width = self.selection.choices[site.requirement.site_id]
        return site.lowering(variant(self.scheme, count, width)) | dict(digit_width=width)

    def renumber(self, actual):
        """Only after checking stable producer anchors across extra_passes."""
        require(len(self.sites) == len(actual.sites), 'KeySwitch count changed after planning')
        sites = tuple(replace(old, requirement=replace(old.requirement, source_value_id=new.requirement.source_value_id))
                      for old, new in zip(self.sites, actual.sites, strict=True))
        require(replace(self, sites=sites) == actual, 'KeySwitch plan changed after planning')
        return actual

    def annotate(self, module, block, ctx, scope=None):
        """Attach temporary, checked inputs to the actual native conversion patterns."""
        sites = iter(self._ordinary.get(scope, ()))
        attrs = module.operation.attributes
        require(_MARKER not in attrs and KS_BINDING not in attrs, 'unexpected KeySwitch module binding')
        attrs[_MARKER] = attr(True)
        for view in block.operations:
            op = view.operation
            require(_PLAN not in op.attributes, 'unexpected KeySwitch operation binding')
            if primitive(op, ctx):
                site = next(sites, None)
                require(site is not None, 'missing KeySwitch plan')
                op.attributes[_PLAN] = attr(self.lowering(site))
        require(next(sites, None) is None, 'unused KeySwitch plan')

    @staticmethod
    def converted(module):
        del module.operation.attributes[_MARKER]


def source_anchors(block, ctx):
    """Track producers across unrelated FHE rewrites without retaining invalid MLIR handles.

    E.g. folding two negations renumbers every subsequent ct_pack but not
    the square feeding a relin. Bootstrap bodies are already immutable.
    """
    values = {v: ('arg', i) for i, v in enumerate(block.arguments)}
    counts, sources = Counter(), []
    for view in block.operations:
        op = view.operation
        if primitive(op, ctx) or op.name in ('func.call', 'fhe.custom_call'):
            sources.append(tuple(values[v] for v in op.operands))
        counts[op.name] += 1
        for i, v in enumerate(op.results):
            values[v] = (op.name, counts[op.name], i)
    return sources


def plan_keyswitches(module, ctx, calls, bootstrap, profile, *, passes=(), implementation=None,
                     replay=None, allow_research=False):
    """Number CT definitions in *inlined* order, independent of MLIR names.

    A direct lift defines one CT; a closed SSE lift defines three.
    A private return aliases its returned SSA value;
    template internals count only ct_pack, not polynomial temporary results.
    No SSA handles escape this walk, including those in frozen bytecode.
    """
    from ._native_templates import function_layout
    if has_island(module):
        # Recover the proven negation (one CT definition) only for numbering.
        # Conversion still has to consume and inline the actual checked RNS body.
        snapshot = BytesIO()
        module.operation.write_bytecode(snapshot)
        module = ir.Module.parse(snapshot.getvalue())
        with ir.Location.unknown():
            recover_neg(module, ctx)
    fn, declarations = function_layout(module, calls, bootstrap)
    requests, inner = [], []
    definitions, multiplicity = {}, Counter()
    count = 0

    def fresh():
        nonlocal count
        count += 1
        return count-1

    def walk(block, scope=None, *, pre=None, incoming=None):
        values = {}

        def sparse(lift, symbol, source):
            fresh()  # switched Q2 CT
            raised = fresh()
            first = len(requests)
            requests.extend(lift.requests(ctx, symbol, first, source, raised))
            inner.extend((first, first+1))

        def define(v):
            if (info(v.type) or {}).get('kind') == 'fhe.ct':
                values[v] = fresh()

        def request(x, kind, g, contract=None, port=None):
            t = info(x.type)
            site = len(requests)
            requests.append(KeySwitchRequirement(site, values[x], kind, t['keyset'], t['keyset'], g,
                                                 ctx.basis_at_level[t['level']], scope, contract, port))
            return site

        cuts = {}
        if pre:
            x, top = (v for v in block.arguments if info(v.type)['kind'] == 'fhe.ct')
            values[x] = incoming
            for region in pre.regions:
                anchors = region.replay(ctx, block)
                record = (ctx.basis_at_level[region.spec.level], anchors)
                require(definitions.setdefault(region.symbol, record) == record, 'conflicting C2S switch definition')
                multiplicity[region.symbol] += 1
                end = region.start + region.spec.extent
                cuts.update(dict.fromkeys(range(region.start, end), end-1))
        else:
            for v in block.arguments:
                define(v)
        for index, view in enumerate(block.operations):
            if pre and index == pre.pre_steps:
                low = block.operations[-1].operands[0]
                sparse(pre.contract.lift, scope, values[low])
                define(top)  # exit CT, after both cross-key sites
            if index in cuts:
                if index == cuts[index]:
                    define(view.operation.result)  # exactly one CT per dynamic call
                continue
            op = view.operation
            key = primitive(op, ctx)
            if key:
                inner.append(request(op.operands[0], *key))
            elif op.name in ('func.call', 'fhe.custom_call'):
                symbol = unpack(op.attributes['callee'])
                call = declarations[symbol][1] if op.name == 'func.call' else calls.resolve(symbol)
                if isinstance(call, BootstrapSite):
                    if call.plan is not None:
                        lift = call.plan.contract.lift
                        if lift:
                            require(info(op.operands[0].type)['keyset'] == 'ks0', 'SSE requires main keyset ks0')
                            if not call.plan.pre_steps:
                                sparse(lift, symbol, values[op.operands[0]])
                        body = ir.Module.parse(call.plan.body)
                    else:  # Low-level profile API without a frozen strategy.
                        body, _ = call.body(ctx, profile, info(op.operands[0].type))
                    prefix = call.plan if call.plan and call.plan.pre_steps else None
                    values[op.result] = walk(body.body.operations[0].regions[0].blocks[0], symbol,
                                             pre=prefix, incoming=values[op.operands[0]])
                    continue
                c = call.contract
                keys = [request(op.operands[e.input_index], e.kind, galois_element(ctx, e.kind, e.step),
                                c.semantic_id, i) for i, e in enumerate(c.required_evks)]
                if call.route == 'A':
                    inputs = len(op.operands)
                    ids = [values.get(v) for v in op.operands] + [None]*len(keys)
                    for step in call.template.steps:
                        if step.op == 'key_switch_inner':
                            slot = step.operands[-1]-inputs
                            require(0 <= slot < len(keys), 'template switch needs a declared EVK')
                            inner.append(keys[slot])
                        ids.extend(fresh() if step.op == 'ct_pack' else None for _ in step.results)
                    for v, i in zip(op.results, call.template.returns, strict=True):
                        values[v] = ids[i]
                    continue
            elif op.name == 'func.return':
                return values.get(op.operands[-1] if pre else op.operands[0])
            for v in op.results:
                define(v)

    walk(fn.regions[0].blocks[0])
    # Physical table order is main, then each unique definition, not the
    # dynamically inlined order. Source IDs here are local witness anchors.
    for symbol, (basis, anchors) in definitions.items():
        for origin, g in anchors:
            site = len(requests)
            requests.append(KeySwitchRequirement(site, origin, 'rot', 'ks0', 'ks0', g, basis, symbol))
            inner.append(site)
    return bind_requests(ctx, requests, inner, passes, implementation, replay, allow_research, multiplicity)


def bind_requests(ctx, requests, inner, passes, implementation, replay, allow_research, multiplicity=None):
    lift = any(r.kind == 'cross' for r in requests)
    if lift:
        require(allow_research is True, 'SSE requires research opt-in')
        if not passes and replay is None:
            passes = (FIXED,)
    scheme = KeySwitchScheme.fixed(ctx) if requests else None
    selection = replay.selection if replay is not None else None
    if passes and requests:
        require(replay is None, 'KeySwitch replay must not run a pass')
        selection = select(ctx.N, scheme, requests, passes, implementation, multiplicity=multiplicity)
    if selection is None:
        require(not lift, 'missing pinned SSE schemes')
        sites = tuple(scheme.bind(r) for r in requests)
    else:
        require(scheme and len(selection.choices) == len(requests), 'KeySwitch count changed after planning')
        selection.validate(scheme, allow_research, include_lift=lift)
        for r, pair in zip(requests, selection.choices, strict=True):
            check_site(selection.strategy, r, pair, scheme)
        sites = tuple(variant(scheme, count, width).bind(r, width)
                      for r, (count, width) in zip(requests, selection.choices, strict=True))
    return KeySwitchBindings(scheme, sites, tuple(inner), selection)
