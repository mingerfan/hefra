"""B4.7.3: one native Q25 -> Q2 function, including all 18 real refreshes."""
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from time import perf_counter

import numpy as np

from . import capacity, packing, scale_plan as p, segments, simulate as sim


def forward(x, model, *, ops=packing.Slots, visit=lambda name, value: None):
    """Use the same packed graph for the ideal slot control and native DSL."""
    layers, fc, bias = model
    plain = ops is packing.Slots

    def drop(y, level):
        return y if plain else ops.mod_drop(y, level)

    def act(name, y, active):
        visit(name+'.pre', y)
        z = sim.polynomial(y, active) if plain else segments.activation(y, active)
        visit(name, z)
        return z

    def refresh(name, y):
        visit(name, y)
        return y.real if plain else ops.bootstrap(y, target_level=21, real_projection=True)

    def conv(name, y, h):
        layer = layers[name]
        z = packing.pack(layer, h).apply(y, ops=ops)
        return drop(z, 3) if layer.stride == 1 else z

    x = act('stem.act', packing.pack(layers['stem'], 32).apply(x, 25, ops), segments.ACTIVE)
    for name, cin, cout, h in p.blocks():
        active = cout*h*h
        a = conv(name+'.conv1', x, 2*h if cin != cout else h)
        a = act(name+'.act1', refresh(name+'.boot1', a), active)
        b = conv(name+'.conv2', a, h)
        skip = drop(x, 3) if cin == cout else conv(name+'.skip', x, 2*h)
        visit(name+'.conv2', b)
        visit(name+'.skip', skip)
        x = act(name+'.act2', refresh(name+'.boot2', b+skip), active)
    head = capacity.head(fc, bias, False)
    pooled = head.maps[0].apply(x, 8, ops)
    visit('pool', pooled)
    logits = head.maps[1].apply(pooled, 7, ops) + ops.encode(head.bias, scale=p.D)
    y = drop(logits, 0)
    visit('logits', y)
    return y


def graph():
    from hefra.dsl import fhe, fhe_func
    model = sim.weights()

    @fhe_func(logN=16, input_types=[segments.port(25)], input_bounds={'x': [-1., 1.]})
    def resnet20(x):
        return forward(x, model, ops=fhe)

    return resnet20


def fixture(seed):
    model, image = sim.weights(), sim.image(seed)
    x = np.pad(image.ravel(), (0, p.SLOTS-image.size))
    ref = sim.reference(model, image)
    errors = {}

    def check(name, z):
        sim.boundary(z, ref[name].size)
        errors[name] = sim.errors(z, ref[name])
        p.check(errors[name] < 1.e-12, name)

    forward(x, model, visit=check)
    p.check(errors.keys() == ref.keys(), 'missing checkpoint')
    return x, ref['logits'], sim.reference(model, image, relu=True)['logits'], dict(
        image_seed=seed, max_packed_chw=max(errors.values()), ideal_input=sim.norm(x),
        ideal_entries=[sim.norm(z) for name, z in ref.items() if '.boot' in name])


def compile_graph(root):
    from hefra.stage1 import Profile, compile_stage1, verify_rns_artifact
    segments.register()
    ctx = segments.context()
    start = perf_counter()
    a = compile_stage1(graph(), root, context=ctx, profile=Profile(E_max=1.e-8), evk_storage='compact',
                       allow_research=True, bootstrap_passes=[segments.PASS])
    compile_s = perf_counter()-start
    print('Stage 1 compiled', compile_s, a.root_digest, flush=True)
    digest = a.root_digest
    del a
    start = perf_counter()
    a = verify_rns_artifact(root, allow_research=True)
    reload_s = perf_counter()-start
    p.check(a.root_digest == digest, 'Gate 1B reload')
    return a, dict(compile_s=compile_s, reload_s=reload_s, stage1_sha256=digest)


def _ports(block, plans, bounds):
    """Replay the actual planned edges; expand private calls by their frozen schedules."""
    from hefra.mlir import inspect_type
    ops = [v.operation for v in block.operations]
    counts = Counter(op.name for op in ops)
    p.check(counts['fhe.rescale_next'] == 217 and counts['fhe.mod_drop'] == 100 and
            counts['fhe.relin'] == 57 and counts['fhe.square'] == 38 and counts['fhe.mul'] == 19,
            'unexpected application schedule')
    trace = p.Plan()
    trace.activate('ps', replace(trace.edges[0], q=24))
    ps = [(e.q, p.bits(e.scale), 3 if e.op in ('mul', 'square') else 2) for e in trace.edges[1:]]
    packs, entries, encodes = [], [], []
    app, pairs, plain_q = [], [], []
    for op in ops:
        name = op.name.removeprefix('fhe.')
        if name in ('const_raw', 'func.return'):
            continue
        t = inspect_type(op.result.type)
        state = p.PREFIX[t['level']], p.bits(t['scale']), t.get('ncomp')
        if name == 'encode':
            encodes.append(state[:2])
            continue
        a = inspect_type(op.operands[0].type)
        q, s = p.PREFIX[a['level']], a['scale']
        if name == 'func.call':
            plan = plans[len(entries)]
            entries.append(bounds[op.operands[0]].magnitude)
            p.check((q, s, a['ncomp']) == (6, p.D, 2) and state == (24, p.bits(p.D), 2) and
                    entries[-1] <= 1. and bounds[op.result].error == float('inf'), 'refresh boundary')
            schedule = [(p.PREFIX[level], bits, n) for level, bits, n in plan['schedule']]
            cut = plan['pre_steps']
            low = schedule[cut-1]
            p.check(low[0] == 2 and schedule[-1] == state, 'S2C prefix or output')
            # The two cross-key switches and the joint raise are outside
            # the FHE template, but each produces its own RNS ct_pack.
            packs.extend(schedule[:cut] + [low, (43, low[1], 2), (43, low[1], 2)] + schedule[cut:])
            app.append(state)
            continue
        if name in ('add_plain', 'mul_plain'):
            plain_q.append(q)
        if name in ('mul', 'mul_plain', 'square'):
            b = inspect_type(op.operands[-1].type)
            s = float(Fraction(s)*Fraction(b['scale']))
        elif name in ('add', 'add_plain'):
            b = inspect_type(op.operands[1].type)
            p.check((a['level'], s) == (b['level'], b['scale']), 'unaligned addition')
        elif name == 'rescale_next':
            s, q = float(Fraction(s)/Fraction(p.divisor(q))), p.lower(q)
            if q in (13, 11, 9) and s > 2.**42:
                use, = op.result.uses
                p.check(use.owner.name == 'fhe.rescale_next', 'escaping quotient')
                pairs.append(state[1])
        elif name == 'mod_drop':
            q = p.PREFIX[int(op.attributes['target_level'])]
        else:
            p.check(name in ('rotate', 'relin'), name)
        p.check(state == (q, p.bits(s), 3 if name in ('mul', 'square') else 2), 'application RN64')
        packs.append(state)
        app.append(state)
    p.check(len(entries) == 18 and pairs == ['444f740000200000', '444f6ac000200000', '446f67c000200000']*19,
            'expected 57 closed pairs')
    p.check(sum(app[i:i+len(ps)] == ps for i in range(len(app))) == 19, 'PS edge sequence')
    return packs, encodes, dict(ideal_entries=entries, ideal_output=bounds[ops[-1].operands[0]].magnitude,
                                counts=dict(counts), app_ct_edges=len(app), pairs=len(pairs), ps_count=19,
                                app_pt_uses=len(plain_q), app_pt_u32_bytes=capacity.ROW*sum(plain_q))


def gate_report(manifest):
    """Gate 1A's intermediate ideal intervals aren't serialized. Reproduce them."""
    from hefra.cache import canonical_json
    from hefra.stage1 import (Profile, fhe_expand_and_inline, fhe_level_and_scale_plan,
                              verify_fhe_crypto_contract)
    from hefra.stage1._native_bootstrap_plan import BootstrapBindings, BootstrapTrial
    from hefra.stage1._native_bootstrap_strategy import BootstrapProposal
    segments.register()
    plans = manifest['bootstrap']['plans']
    p.check(len(plans) == len({b['site_id'] for b in plans}) == 18, 'refresh count')
    proposal = plans[0]['proposal']
    p.check(proposal['strategy'] == segments.PASS and proposal['template'] == 's2c_q43_real_k17' and
            proposal['input_level'] == 3 and proposal['max_abs_input'] == 1. and
            all(b['proposal'] == proposal and b['real_projection'] and b['target_level'] == 21
                and b['input_scale_bits'] == p.bits(p.D) for b in plans), 'refresh policy')
    ctx, profile, model = segments.context(), Profile(E_max=1.e-8), graph()
    module, raw = model.trace()
    trial = BootstrapTrial(BootstrapProposal(**proposal).contract(ctx), ())
    fhe_expand_and_inline(module, ctx, raw_sources=raw)
    fhe_level_and_scale_plan(module, ctx, profile, raw_sources=raw, allow_research=True, bootstrap_profile=trial)
    with module.context:
        p.check(module.operation.verify(), 'planned MLIR')
        block, = (fn.regions[0].blocks[0] for fn in module.body.operations if len(fn.regions[0].blocks))
        bindings = BootstrapBindings(tuple(trial.plans))
        bindings = replace(bindings, input_digest=bindings.origins(block))
        p.check(canonical_json([b.manifest() for b in bindings.plans]) == canonical_json(plans), 'template replay')
        result = verify_fhe_crypto_contract(module, ctx, profile, raw_sources=raw, allow_research=True,
                                            input_bounds={0: model.input_bounds['x']}, warn=False,
                                            bootstrap_profile=bindings)
        p.check(result.conclusion == result.conditional_conclusion == 'Unknown', 'Gate 1A status')
        return _ports(block, plans, result.bounds)


def audit(a):
    from hefra.mlir import inspect_type
    m = a.manifest
    p.check(a.context.context_id == segments.context().context_id and not m['imports'] and not m['host_pipeline']
            and m['numerical_status'] == m['conditional_status'] == 'Unknown', 'native research status')
    for side, q in [('inputs', 25), ('outputs', 2)]:
        port, = m['interface'][side]
        p.check(tuple(port['basis']) == p.Q[:q] and port['scale_bits'] == p.bits(p.D) and
                port['ncomp'] == 2 and port['keyset'] == 'ks0', side)
    expected, encodes, gate = gate_report(m)
    counts, packs, pts = Counter(), [], []
    with a.module.context:
        p.check(a.module.operation.verify(), 'reloaded MLIR')
        fn, = a.module.body.operations
        for view in fn.regions[0].blocks[0].operations:
            op = view.operation
            counts[op.name] += 1
            if op.name in ('rns.ct_pack', 'rns.encode_ckks'):
                t = inspect_type(op.result.type)
                q = len(t['basis'])
                p.check(q in p.PREFIX and tuple(t['basis']) == p.Q[:q], 'illegal working basis')
                if op.name == 'rns.ct_pack':
                    packs.append((q, p.bits(t['scale']), t['ncomp']))
                else:
                    pts.append((q, p.bits(t['scale'])))
    p.check(counts['rns.mod_raise'] == 36 and not counts['rns.opaque_call'], 'non-native lifts')
    p.check(packs == expected and pts == encodes, 'Gate 1B CT/PT edges differ from planned schedule')
    keys = {e['key_name']: e for e in m['evks']}

    def size(e):
        s = e['storage']
        return 2*capacity.ROW*len(s['digit_ids'])*(len(s['storage_Q'])+len(s['ordered_P']))

    private = {e['sha256']: e['byte_len']//2 for e in m['pt_blobs']}
    p.check(Counter(e['sha256'] for e in m['pt_blobs']) == Counter({k: 18 for k in private}), 'private PT reuse')
    # Gate 1B counts CSE'd encodes, not calls. Confirm that even after
    # rounding there are no further aliases using the certified encoder.
    distinct = set()
    with a.module.context:
        for view in fn.regions[0].blocks[0].operations:
            op = view.operation
            if op.name != 'rns.encode_ckks':
                continue
            raw = op.operands[0].owner.operation
            digest = raw.attributes['sha256'].value
            data = (a.root/'raw'/(digest+'.bin')).read_bytes()
            p.check(sha256(data).hexdigest() == digest, 'raw digest')
            t = inspect_type(op.result.type)
            item = (len(t['basis']), t['scale'], np.frombuffer(data, dtype='<f8'), 'app')
            distinct.add(next(capacity.identities([item])))
    app_bytes = capacity.ROW*sum(q for q, _, _ in distinct)
    return dict(context_id=a.context.context_id, numerical_status=m['numerical_status'],
                conditional_status=m['conditional_status'], input_q=25, output_q=2, scale_bits=p.bits(p.D),
                gate1a=gate, rns_counts=dict(counts), mlir_ops=counts.total()+2,
                ct_pack_sha256=sha256(repr(packs).encode()).hexdigest(),
                switches=dict(Counter(e['kind'] for e in m['evks'])),
                unique_keys=dict(Counter(e['kind'] for e in keys.values())), evk_bytes=sum(map(size, keys.values())),
                raw_count=len(m['raw_blobs']), app_encodes=len(pts), app_pt_unique=len(distinct),
                app_u32_ntt_bytes=app_bytes, private_pt_refs=len(m['pt_blobs']),
                private_pt_unique=len(private), private_u32_ntt_bytes=sum(private.values()),
                pt_uses=gate['app_pt_uses']+len(m['pt_blobs']), pt_unique=len(distinct)+len(private),
                pt_u32_bytes=gate['app_pt_u32_bytes']+18*sum(private.values()),
                pt_unique_u32_bytes=app_bytes+sum(private.values()))
