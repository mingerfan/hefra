"""Independent Gate 1B replay on unsimplified portable RNS, without FHE passes."""
from dataclasses import asdict

from ..cache import canonical_json
from ..mlir import ir
from ._native_contracts import CustomContract
from ._native_data import require
from ._native_keyswitch_scheme import KeySwitchRequirement, KeySwitchScheme, galois_element, variant
from ._native_keyswitch_strategy import Selection, check_site, scheme_table
from ._native_mlir import unpack


def _primitive(ops, pos, source, ports, digits, req, owned=None):
    """Check the exact switch-first convention, including both projected parts.

    Conversion may bypass ct_unpack when the input was a ct_pack. Checking
    just (keyset, component) would accept a sibling CT of the same type.
    """
    def part(v, i):
        owner = v.owner.operation
        if owner.name == 'rns.ct_unpack' and owner.operands[0] == source and owner.results[i] == v:
            return True
        return (isinstance(source, ir.OpResult) and source.owner.operation.name == 'rns.ct_pack'
                and source.owner.operands[i] == v)

    sw = ops[pos]
    inv = digits[sw.operands[0]][0].owner.operation
    relin = req.kind == 'relin'
    require(ports[source]['ncomp'] == (3 if relin else 2) and inv.name == 'rns.intt' and
            part(inv.operands[0], 2 if relin else 1), 'KeySwitch source SSA mismatch')
    if owned is not None:
        # The Double track permits sharing only inside the checked interval.
        for d in sw.operands[:-1]:
            fwd = d.owner.operation
            up = fwd.operands[0].owner.operation
            require(fwd.name == 'rns.ntt' and up.name == 'rns.mod_up' and up not in owned and
                    up.operands[0] == inv.result, 'ambiguous ordinary ModUp ownership')
            owned.add(up)
        owned.add(sw)
    # Before Stage 2 CSE each primitive is a contiguous pair of projections,
    # additions and optional automorphisms, followed by the aggregate port.
    require(pos + (9 if relin else 8 if req.kind == 'cross' else 10) < len(ops), 'truncated KeySwitch projection')

    def take(name, *xs):
        nonlocal pos
        pos += 1
        op = ops[pos]
        require(op.name == 'rns.'+name and tuple(op.operands) == xs, 'KeySwitch projection wiring mismatch')
        if owned is not None and name in ('mod_down', 'automorphism'):
            require(op not in owned, 'ambiguous ordinary KeySwitch ownership')
            owned.add(op)
        return op.result

    u = [take('ntt', take('mod_down', take('intt', y))) for y in sw.results]
    for i in range(2 if relin else 1):
        add = ops[pos+1]
        require(add.name == 'rns.poly_add' and part(add.operands[0], i), 'KeySwitch residual source mismatch')
        u[i] = take('poly_add', add.operands[0], u[i])
    if req.kind in ('rot', 'conj'):
        for i in range(2):
            u[i] = take('automorphism', u[i])
            require(unpack(ops[pos].attributes['galois_elt']) == req.galois_elt, 'KeySwitch Galois mismatch')
    y = take('ct_pack', *u)
    require(ports[y] == dict(ports[source], ncomp=2, keyset=req.destination_keyset), 'KeySwitch changed output port')


def _choices(record, fixed, manifest, allow_research):
    """Reconstruct schemes from the catalogue, not file lengths or policy code."""
    require(type(record) is dict and type(record.get('version')) is int, 'invalid KeySwitch record')
    if record['version'] == 1:
        require(set(record) == {'version', 'scheme', 'sites', 'inner_sites'} and
                canonical_json(record['scheme']) == canonical_json(asdict(fixed)), 'invalid fixed KeySwitch scheme')
        return {fixed.scheme_id: (fixed, 0)}
    require(record['version'] == 2 and set(record) == {'version', 'strategy', 'implementation_sha256', 'schemes',
                                                     'sites', 'inner_sites'} and type(record['schemes']) is list,
            'invalid KeySwitch scheme table')
    pairs = tuple((s['p_count'], s['digit_width']) for s in record['schemes'])
    selection = Selection(record['strategy'], record['implementation_sha256'], pairs)
    selection.validate(fixed, allow_research, include_lift=any(k['kind'] == 'cross' for k in manifest['evks']))
    require(canonical_json(record['schemes']) == canonical_json(scheme_table(fixed, selection)),
            'invalid KeySwitch scheme table or identifier')
    if any(width for _, width in pairs):
        require(manifest.get('evk_storage') == 'compact' and
                manifest['numerical_status'] == manifest['conditional_status'] == 'Unknown',
                'variable KeySwitch requires compact EVKs and uncertified accuracy')
    return {s['scheme_id']: (variant(fixed, p, w), w) for s, (p, w) in zip(record['schemes'], pairs, strict=True)}


def verify_keyswitches(fn, ops, ports, digits, ctx, manifest, scopes, allow_research, checked=None, private_ops=()):
    record = manifest['keyswitch']
    fixed = KeySwitchScheme.fixed(ctx)
    schemes = _choices(record, fixed, manifest, allow_research)
    sites, inner = record['sites'], record['inner_sites']
    require(type(sites) is list and sites and type(inner) is list and
            all(type(i) is int and 0 <= i < len(sites) for i in inner), 'invalid KeySwitch site mapping')
    require({s.get('scheme_id') for s in sites} == schemes.keys(), 'KeySwitch missing or unused scheme')
    contracts = {r['contract']['semantic_id']: (r['fingerprint']['route'], CustomContract.from_manifest(r['contract']))
                 for r in manifest['custom_contracts']}
    cts = [v for v in fn.regions[0].blocks[0].arguments if ports[v]['kind'] == 'rns.ct']
    cts.extend(v for op in ops for v in op.results if ports[v]['kind'] == 'rns.ct')
    expected, opaque, ordered = [], [], []
    owned = set() if checked else None
    if checked:
        # Only main CTs participate in the global source numbering. The
        # private inners follow them in static definition order.
        ops = [*ops, *private_ops]
        scopes.update(checked.scopes)
        require(record['version'] == 2 and inner == list(range(len(sites))), 'invalid C2S static KS mapping')
    for i, site in enumerate(sites):
        require(type(site) is dict and type(site.get('requirement')) is dict, 'invalid KeySwitch record')
        req = KeySwitchRequirement(**site['requirement'])
        j = req.source_value_id
        require(type(j) is int and type(req.site_id) is int and req.site_id == i, 'invalid KeySwitch site or source')
        scheme, width = schemes[site['scheme_id']]
        if checked and req.scope in checked.bases:
            require(req.kind == 'rot' and req.contract_id is None and scheme == fixed and not width,
                    'invalid C2S scheme or site')
            source = None  # compare against actual logical source below, never cts[j]
            t = dict(keyset='ks0', basis=checked.bases[req.scope])
        else:
            require(0 <= j < len(cts), 'invalid KeySwitch site or source')
            source = cts[j]
            t = ports[source]
        check_site(record.get('strategy'), req, (len(scheme.ordered_P), width), fixed)
        require(req.source_keyset == t['keyset'] and req.working_basis == tuple(t['basis']) and
                canonical_json(site) == canonical_json(asdict(scheme.bind(req, width))), 'KeySwitch plan mismatch')
        if req.contract_id is None:
            require(req.contract_port is None, 'unexpected KeySwitch contract port')
            ordered.append(i)
        else:
            require(req.contract_id in contracts and req.scope is None, 'unknown KeySwitch contract')
            route, c = contracts[req.contract_id]
            k = req.contract_port
            require(type(k) is int and 0 <= k < len(c.required_evks), 'invalid KeySwitch contract port')
            e = c.required_evks[k]
            require((req.kind, req.galois_elt) == (e.kind, galois_element(ctx, e.kind, e.step)),
                    'KeySwitch contract direction mismatch')
            if route == 'B':
                opaque.append(i)
                ordered.append(i)
        expected.append((req, source, (site['evk_id'], req.working_basis + scheme.ordered_P)))

    def signature(v):
        t = ports[v]
        return unpack(v.owner.attributes['key_name']), tuple(t['basis'])

    # _scan already verifies the name, direction, ordered P and original rows
    # of every reference. A custom call may share one with another consumer.
    refs = [op.result for op in ops if op.name == 'rns.evk_ref']
    require({signature(v) for v in refs} == {s for _, _, s in expected} and
            (contracts or len(refs) == len(sites)), 'KeySwitch EVK inventory mismatch')
    used, consumed, n = [], 0, 0
    for pos, op in enumerate(ops):
        if op.name == 'rns.key_switch_inner':
            require(n < len(inner), 'unplanned KeySwitch inner product')
            i = inner[n]
            n += 1
            req, source, key = expected[i]
            evk = ports[op.operands[-1]]
            require(key == signature(op.operands[-1]) and req.scope == scopes.get(op) and
                    evk['evk_kind'] == req.kind and evk['keyset'] == req.source_keyset and
                    (req.kind != 'cross' or evk['dst'] == req.destination_keyset), 'KeySwitch site binding mismatch')
            if req.contract_id is None:
                used.append(i)
                if checked and op in checked.switches:
                    require(source is None and checked.switches[op] == (req.source_value_id, req.galois_elt),
                            'C2S Witness logical switch anchor mismatch')
                else:
                    require(source is not None, 'missing ordinary KeySwitch source')
                    _primitive(ops, pos, source, ports, digits, req, owned)
            else:
                require(contracts[req.contract_id][0] == 'A', 'opaque EVK cannot implement a template switch')
        elif op.name == 'rns.opaque_call':
            callee = unpack(op.attributes['callee'])
            c = contracts[callee][1]
            for k, e in enumerate(c.required_evks):
                require(consumed < len(opaque), 'missing opaque KeySwitch plan')
                used.append(opaque[consumed])
                req, source, key = expected[opaque[consumed]]
                consumed += 1
                require((req.contract_id, req.contract_port) == (callee, k) and source == op.operands[e.input_index]
                        and key == signature(op.operands[len(c.inputs)+k]), 'opaque KeySwitch source or key mismatch')
    require(n == len(inner) and used == ordered and consumed == len(opaque), 'KeySwitch count or order mismatch')
    if checked:
        sensitive = {op for op in ops if op.name in ('rns.mod_up', 'rns.mod_down', 'rns.automorphism',
                                                     'rns.key_switch_inner', 'rns.embed_p')}
        require(owned.isdisjoint(checked.operations) and sensitive == owned | (sensitive & checked.operations),
                'unowned or overlapping KeySwitch/CRT operation')
        require(all(len(list(v.uses)) == 1 for v in refs), 'unowned or shared EVK ref')
