"""B4.7.2 native DSL, audited Q43 ports and independent CHW fixtures."""
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from math import prod

import numpy as np

from . import packing, scale_plan as p, simulate as sim

CASES = ('relu', 'conv', 'down', 'block')
PASS = 'bench-resnet20-native-real-k17'
ACTIVE = 16*32*32


def context():
    from hefra.stage1 import CryptoContext
    digits = tuple(p.Q[i:i+11] for i in range(0, 43, 11))
    ctx = CryptoContext(p.N, p.Q, p.P, p.BASIS, digits, catalog='rational', security_profile='128-bit-ternary')
    ctx.security_check()
    p.check(prod(p.P) > max(map(prod, digits)), 'HYBRID coverage')
    return ctx


@lru_cache(maxsize=1)
def register():
    from hefra.bench.resnet20_native import register_passes
    register_passes()


def port(q, scale=p.D):
    return f'!fhe.ct<ctx=@ctx0, keyset=@ks0, level={p.PREFIX.index(q)}, ncomp=2, scale={scale:.17e}:f64>'


def pair(x, q, target, y=None):
    from hefra.dsl import fhe
    product = fhe.square(x) if y is None else fhe.mul(x, y)
    unit = p.Q[q-1]*p.Q[q-2] / (p.B*p.B/target)
    lift = fhe.mul_plain(fhe.relin(product), fhe.encode(1., scale=unit))
    return fhe.rescale_next(fhe.rescale_next(lift))


def activation(x, active=ACTIVE):
    from hefra.dsl import fhe
    c = sim.C

    def times(v, w, scale):
        return fhe.rescale_next(fhe.mul_plain(v, fhe.encode(w, scale=scale)))

    x = fhe.mod_drop(times(x, 1., p.divisor(24)/4), 11)
    u = pair(x, 14, p.B)
    v = pair(u, 12, p.B)
    h = fhe.mod_drop(times(u, c[6], p.divisor(12)) + fhe.encode(c[4], scale=p.B), 7)
    high = pair(h, 10, p.D, v)
    linear = fhe.mod_drop(times(x, c[1], 4*p.divisor(14)), 5)
    quadratic = fhe.mod_drop(times(u, c[2], 4*p.divisor(12)), 5)
    return linear + quadratic + high + fhe.encode(np.full(active, c[0]), scale=p.D)


def convolution(x, layer, h):
    from hefra.dsl import fhe
    y = packing.pack(layer, h).apply(x, ops=fhe)
    return fhe.mod_drop(y, 3) if layer.stride == 1 else y


def graph(case):
    from hefra.dsl import fhe, fhe_func
    p.check(case in CASES, 'unsupported case')
    layers = sim.weights()[0]

    def refresh(x):
        return fhe.bootstrap(x, target_level=21, real_projection=True)

    @fhe_func(logN=16, input_types=[port(24 if case == 'relu' else 8)], input_bounds={'x': [-.5, .5]})
    def model(x):
        if case == 'relu':
            return activation(x)
        if case == 'down':
            return convolution(x, layers['s2b0.conv1'], 32)
        y = convolution(x, layers['s1b0.conv1'], 32)
        if case == 'conv':
            return y
        a = activation(refresh(y))
        b = convolution(a, layers['s1b0.conv2'], 32)
        return activation(refresh(b + fhe.mod_drop(x, 3)))

    return model


def fixture(case, *, boundary=False):
    """All references use unpadded CHW windows and Horner, never the packed map."""
    layers = sim.weights()[0]
    if boundary or case == 'relu':
        x = np.random.default_rng(41).uniform(-.5, .5, (16, 32, 32))
        x.ravel()[:6] = [.5, -.5, 0., 0., -.5, .5]
    else:
        x = sim.reference(sim.weights(), sim.image(0))['stem.act']
    data = np.pad(x.ravel(), (0, p.SLOTS-x.size))
    entries = []

    def poly(z):
        return np.polynomial.polynomial.polyval(z, sim.C)

    if case == 'relu':
        ref = poly(x)
    elif case == 'down':
        ref = layers['s2b0.conv1'].chw(x)
    else:
        ref = layers['s1b0.conv1'].chw(x)
        if case == 'block':
            second = layers['s1b0.conv2'].chw(poly(ref)) + x
            entries = [sim.norm(ref), sim.norm(second)]
            ref = poly(second)
    p.check(sim.norm(data) <= .5 and all(v <= 1. for v in entries), 'input or refresh domain')
    return data, ref, entries


def gate_report(case, manifest):
    """Replay the application Gate 1A to expose its bounds, not a new proof.

    The authoritative compile and reload remain compile_stage1 and Gate 1B.
    The compiler does not serialize intermediate Bound objects.
    """
    from hefra.cache import canonical_json
    from hefra.stage1 import (Profile, fhe_expand_and_inline, fhe_level_and_scale_plan,
                              verify_fhe_crypto_contract)
    from hefra.stage1._native_bootstrap_plan import BootstrapBindings, BootstrapTrial
    from hefra.stage1._native_bootstrap_strategy import BootstrapProposal
    ctx = context()
    model = graph(case)
    module, raw = model.trace()
    profile = Profile(E_max=1.e-8)
    trial = bindings = None
    if case == 'block':
        register()
        first, second = manifest['bootstrap']['plans']
        p.check(first['proposal'] == second['proposal'] and first['proposal']['strategy'] == PASS, 'strategy')
        trial = BootstrapTrial(BootstrapProposal(**first['proposal']).contract(ctx), ())
    fhe_expand_and_inline(module, ctx, raw_sources=raw)
    fhe_level_and_scale_plan(module, ctx, profile, raw_sources=raw, allow_research=True, bootstrap_profile=trial)
    with module.context:
        p.check(module.operation.verify(), 'planned MLIR')
        block, = (fn.regions[0].blocks[0] for fn in module.body.operations if len(fn.regions[0].blocks))
        ops = [op.operation for op in block.operations]
        if trial:
            bindings = BootstrapBindings(tuple(trial.plans))
            bindings = replace(bindings, input_digest=bindings.origins(block))
            p.check(canonical_json([b.manifest() for b in bindings.plans]) ==
                    canonical_json(manifest['bootstrap']['plans']), 'template replay')
        analysis = verify_fhe_crypto_contract(module, ctx, profile, raw_sources=raw, allow_research=True,
                                              input_bounds={0: model.input_bounds['x']}, warn=False,
                                              bootstrap_profile=bindings)
        p.check(not any(op.name == 'fhe.reinterpret_scale' for op in ops), 'scale view')
        p.check(analysis.conclusion == analysis.conditional_conclusion == 'Unknown', 'research status')
        calls = [op for op in ops if op.name == 'func.call']
        entries = [analysis.bounds[op.operands[0]].magnitude for op in calls]
        p.check(all(x <= 1. for x in entries) and all(analysis.bounds[op.result].error == float('inf')
                                                   for op in calls), 'refresh transfer')
        if calls:
            add = calls[1].operands[0].owner.operation
            p.check(add.name == 'fhe.add' and any(v.owner.operation.name == 'fhe.mod_drop' and
                    v.owner.operation.operands[0] == block.arguments[0] for v in add.operands), 'identity skip')
        out = analysis.bounds[ops[-1].operands[0]]
        return dict(ideal_entries=entries, ideal_output=out.magnitude, diagnostic=analysis.diagnostic,
                    proof_error_target=profile.E_max)


def audit(a, case):
    from hefra.mlir import inspect_type
    m = a.manifest
    qin, qout = (24 if case == 'relu' else 8), (8 if case in ('relu', 'block') else 6)
    for side, q in [('inputs', qin), ('outputs', qout)]:
        rec, = m['interface'][side]
        p.check(tuple(rec['basis']) == p.Q[:q] and rec['scale_bits'] == p.bits(p.D)
                and rec['ncomp'] == 2 and rec['keyset'] == 'ks0', side)
    p.check(a.context.context_id == context().context_id and not m['imports'] and not m['host_pipeline']
            and m['numerical_status'] == m['conditional_status'] == 'Unknown', 'research status')
    plans = m.get('bootstrap', {}).get('plans', [])
    p.check(len(plans) == len({b['site_id'] for b in plans}) == (2 if case == 'block' else 0), 'refresh sites')
    for b in plans:
        p.check(b['real_projection'] and b['target_level'] == 21 and b['input_scale_bits'] == p.bits(p.D)
                and b['proposal']['template'] == 's2c_q43_real_k17', 'real refresh')
    packs, pts, counts = [], [], Counter()
    with a.module.context:
        p.check(a.module.operation.verify(), 'MLIR verification')
        fn, = a.module.body.operations
        for op in fn.regions[0].blocks[0].operations:
            name = op.operation.name
            counts[name] += 1
            if name in ('rns.ct_pack', 'rns.encode_ckks'):
                t = inspect_type(op.results[0].type)
                if name == 'rns.ct_pack':
                    packs.append((len(t['basis']), t['ncomp'], p.bits(t['scale'])))
                else:
                    pts.append((len(t['basis']), p.bits(t['scale'])))
    p.check(not counts['rns.opaque_call'] and counts['rns.mod_raise'] == 2*len(plans), 'native lifts')
    trace = p.Plan()
    trace.activate('ps', replace(trace.edges[0], q=24))
    want = [(e.q, 3 if e.op in ('mul', 'square') else 2, p.bits(e.scale)) for e in trace.edges[1:]]
    enc = [(e.q, p.bits(e.pt)) for e in trace.edges[1:] if e.pt is not None]
    times = {'relu': 1, 'block': 2}.get(case, 0)
    # Both PS evaluations share the same nine encoded values in the RNS
    # function. The 31 ciphertext ports, including both quotients, do not CSE.
    for seq, expected, n in ((packs, want, times), (pts, enc, int(times > 0))):
        p.check(sum(seq[i:i+len(expected)] == expected for i in range(len(seq))) == n, 'PS bits')
        if case == 'relu':
            p.check(seq == expected, 'unexpected activation edge')
    if case != 'block':
        p.check(not counts['rns.rescale_basis'] and counts['rns.rescale_last'] ==
                {'relu': 20, 'conv': 2, 'down': 4}[case], 'rescale chain')
    return dict(stage1_sha256=a.root_digest, context_id=a.context.context_id, input_q=qin, output_q=qout,
                scale_bits=p.bits(p.D), numerical_status=m['numerical_status'], conditional_status=m['conditional_status'],
                refresh_sites=len(plans), ps_count=times, ps_ports=want if times else [], ps_encodes=enc if times else [],
                rns_counts=dict(counts), switches=dict(Counter(e['kind'] for e in m['evks'])))


def compile_graph(root, case):
    from hefra.stage1 import Profile, compile_stage1, verify_rns_artifact
    options = {}
    if case == 'block':
        register()
        options['bootstrap_passes'] = [PASS]
    # Demand a stricter proof than the default .25, including on isolated
    # arithmetic fragments. Never replace the compiler's numerical verdict.
    a = compile_stage1(graph(case), root, context=context(), profile=Profile(E_max=1.e-8),
                       evk_storage='compact', allow_research=True, **options)
    return verify_rns_artifact(a.root, allow_research=True)
