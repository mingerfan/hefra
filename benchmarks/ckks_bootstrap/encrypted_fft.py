"""Large-ring white-box transform probes and experimental composed circuit.

The standalone C2S and S2C cases are independent. The refresh case is one
SSA graph with no client boundary. None registers a BootstrapProfile.
"""
from array import array
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks import _ckks_client as ckks
from benchmarks._single_track_driver import CPU_BUILTINS
from benchmarks.ckks_bootstrap import evalmod, fft
from benchmarks.ckks_bootstrap.encrypted_evalmod import DEPTH, ENTRY, FMT, K, N, ROUNDS, SCALE
from benchmarks.ckks_bootstrap.parameters import context
from benchmarks.ckks_bootstrap.run import export

WORK = 2.**50
SLOTS = N//2


def evalmod_scale(ctx):
    s = SCALE
    for i in range(DEPTH):
        s = s*s/ctx.divisor(ENTRY-i)
    return s


def grouped(plan, x, weights, halves, inverse, gain, target):
    """One collapsed layer, serial baby table and signed Horner giant steps."""
    from hefra.stage1._native_mlir import info, pt_type
    t = info(x.type)
    stride = halves[0]
    diagonals = fft.collapse(SLOTS, reversed(halves) if inverse else halves, inverse)
    groups, jump = fft.split(diagonals, stride, SLOTS)
    level = t['level']
    scale = (plan.ctx.divisor(level)*target)/t['scale']
    ty = pt_type(level=level, scale=scale)

    def rotate(y, step):
        return plan.emit('rotate', [y], step=step)

    def add(a, b):
        return plan.emit('add', [a, b])

    table = {0: x}
    for b in range(stride, jump, stride):
        table[b] = rotate(table[b-stride], stride)
    blocks = {}
    cyclic = len(groups)*jump == SLOTS
    for g, babies in groups.items():
        acc = None
        for b in babies:
            # The public diagonal is moved *backwards* through the giant.
            pt = weights(ty, np.roll(diagonals[g+b], g)*gain)
            term = plan.emit('mul_plain', [table[b], pt])
            acc = term if acc is None else add(acc, term)
        blocks[g if cyclic or g < SLOTS//2 else g-SLOTS] = acc
    out = blocks[0]
    for sign in (1, -1):
        end = max(sign*k for k in blocks)
        if end:
            acc = blocks[sign*end]
            for i in range(end-jump, -1, -jump):
                acc = rotate(acc, sign*jump)
                if i:
                    acc = add(acc, blocks[sign*i])
            out = add(out, acc)
    return plan.emit('rescale_next', [out])


def periodic(plan, x, weights):
    """Evaluate exp(i*2*pi*K*x) using one complex ciphertext per polynomial."""
    from hefra.stage1._native_mlir import info, pt_type
    c = evalmod.coefficients(2*math.pi*K/(1 << ROUNDS))

    def constant(y, z, op='add_plain'):
        t = info(y.type)
        pt = weights(pt_type(level=t['level'], scale=t['scale']), z)
        return plan.emit(op, [y, pt])

    def square(y):
        return plan.emit('rescale_next', [plan.emit('relin', [plan.emit('square', [y])])])

    powers = {1: plan.emit('add', [x, x])}
    for m in (2, 4, 8, 16, 32):
        powers[m] = constant(square(powers[m//2]), -2.)

    def tree(a):
        if len(a) == 2:
            y = plan.emit('rescale_next', [constant(x, a[1], 'mul_plain')])
            return constant(y, a[0])
        m = len(a)//2
        lo, hi = a[:m].copy(), a[m:].copy()
        lo[1:] -= hi[:0:-1]
        hi[0] *= .5
        left = constant(tree(lo), 1., 'mul_plain')
        right = plan.emit('relin', [plan.emit('mul', [tree(hi), powers[m]])])
        return plan.emit('rescale_next', [plan.emit('add', [left, right])])

    y = tree(c)
    for _ in range(ROUNDS):
        y = square(y)
    return plan.emit('sub', [y, plan.emit('conjugate', [y])])


def circuit(plan, x, weights, case):
    from hefra.stage1._native_mlir import info, pt_type
    # Repeated refresh consumes the real scale after both working drops.
    ratio = plan.ctx.working_prime_universe[0]/(WORK if case == 's2c' else info(x.type)['scale'])
    layers = [tuple(1 << i for i in range(j, j+5)) for j in (0, 5, 10)]
    if case != 's2c':
        # In a composed circuit, the conjugate split doubles both channels.
        last = (2.**18 if case == 'refresh' else 2.**19)/(ratio*K)
        gains = (2.**-12, 2.**-7, last)
        for halves, gain in zip(reversed(layers), gains, strict=True):
            x = grouped(plan, x, weights, halves, True, gain, SCALE)
        if case == 'c2s':
            return x
        # -i at unit scale is exactly the ring monomial -X^(N/2).
        def minus_i(y):
            pt = weights(pt_type(level=info(y.type)['level'], scale=1.), -1j)
            return plan.emit('mul_plain', [y, pt])

        conj = plan.emit('conjugate', [x])
        re = periodic(plan, plan.emit('add', [x, conj]), weights)
        im = periodic(plan, minus_i(plan.emit('sub', [x, conj])), weights)
        x = plan.emit('add', [minus_i(re), im])  # 2*(sin(real) + i*sin(imag))
    gains = (4. if case == 'refresh' else 8., 8., ratio/(128*math.pi))
    for halves, gain, target in zip(layers, gains, (2.**56, 2.**53, WORK), strict=True):
        x = grouped(plan, x, weights, halves, False, gain, target)
    return x


def bind_weights(block, values, work, ctx):
    """Bind verified PT arguments to public NTT constants with no client key.

    The native CPU RNS encoder supports complex input and certifies rounding
    to signed i64. Use it offline; no new encoding operation reaches Stage 2.
    """
    from hefra.mlir import ir
    from hefra.stage1._native_mlir import attr, info
    sources = {}
    rt = ckks._Runtime(None)
    basis = None
    first = len(block.arguments)-len(values)
    assert first in (1, 2)
    try:
        for arg, z in zip(list(block.arguments)[first:], values, strict=True):
            t = info(arg.type)
            primes = tuple(t['basis'])
            if basis is None or basis.primes != primes:
                if basis is not None:
                    basis.close()
                basis = ckks._Basis(rt, ctx.N, primes, *ckks._FORMATS[FMT])
            if not (z.shape == (SLOTS,) and np.isfinite(z).all() and np.max(abs(z))*t['scale'] < 2.**63):
                raise ValueError('invalid or unrepresentable transform diagonal')
            words = basis.op(ckks.ONLINE_ENCODE, array('d', z.real), array('d', z.imag), scale=t['scale'])
            digest = sha256(words).hexdigest()
            key = 'fft_'+digest
            if key not in sources:
                sources[key] = work/key
                sources[key].write_bytes(words)
            attrs = dict(pt_id=attr(key), sha256=attr(digest), byte_len=attr(8*len(words)))
            pt = ir.Operation.create('rns.pt_ref', results=[arg.type], attributes=attrs).result
            arg.replace_all_uses_with(pt)
    finally:
        if basis is not None:
            basis.close()
    for i in reversed(range(first, len(block.arguments))):
        block.erase_argument(i)
    return sources


def fourth_scale(ctx):
    s = WORK
    for level in (2, 1):
        s = s*s/ctx.divisor(level)
    return s


def lower_graph(ctx, case, profile, *, switches=None):
    """Check both real FHE boundaries, before binding the lifts and public PTs."""
    from hefra.mlir import ir
    from hefra.stage1 import DEFAULT_CUSTOM_CALLS, convert_fhe_to_rns, verify_fhe_crypto_contract
    from hefra.stage1._native_mlir import attr, crypto_attr, ct_type, info
    from hefra.stage1._native_plan import _Plan
    if case not in ('c2s', 's2c', 'refresh', 'twice') or ctx != context(N, 'candidate'):
        raise ValueError('unsupported transform case or catalog')
    twice = case == 'twice'
    lift = case != 's2c'
    level, scale = (ENTRY+3, WORK) if lift else (ENTRY-DEPTH, evalmod_scale(ctx))
    with ir.Location.unknown():
        plan = _Plan(ctx, profile, DEFAULT_CUSTOM_CALLS, {})
        module = ir.Module.create()
        module.operation.attributes['fhe.crypto_context'] = crypto_attr(ctx)
        with ir.InsertionPoint(module.body):
            fn = ir.Operation.create('func.func', regions=1, attributes={'sym_name': attr('transform')})
        inputs = [ct_type(level=level, scale=scale)]
        if twice:
            inputs.append(ct_type(level=level, scale=fourth_scale(ctx)))
        block = fn.regions[0].blocks.append(*inputs)
        values = []
        bounds = {i: dict(max_abs_bound=ctx.working_prime_universe[0]/info(ty)['scale']*K*N if lift else 1.,
                          error=profile.E_init) for i, ty in enumerate(inputs)}
        scalars = {}

        def weights(ty, z):
            scalar = np.isscalar(z)
            if scalar:
                key = ty, complex(z)
                if key in scalars:
                    return scalars[key]
                z = np.full(SLOTS, z, dtype=np.complex128)
            values.append(z)
            bounds[len(block.arguments)] = dict(max_abs_bound=float(np.max(abs(z))), error=N/(2*info(ty)['scale']))
            arg = block.add_argument(ty, ir.Location.unknown())
            if scalar:
                scalars[key] = arg
            return arg

        with ir.InsertionPoint(block):
            x = circuit(plan, block.arguments[0], weights, 'refresh' if twice else case)
            outputs = [x]
            if twice:
                for _ in range(2):
                    x = plan.emit('rescale_next', [plan.emit('relin', [plan.emit('square', [x])])])
                assert info(x.type)['scale'] == fourth_scale(ctx) and info(x.type)['level'] == 0
                outputs.extend([x, circuit(plan, block.arguments[1], weights, 'refresh')])
            ir.Operation.create('func.return', operands=outputs)
        fn.attributes['function_type'] = ir.TypeAttr.get(ir.FunctionType.get(
            [a.type for a in block.arguments], [y.type for y in outputs]))
        assert module.operation.verify()
        keys = None
        if switches is not None:
            from hefra.cache import canonical_json
            from hefra.stage1._native_keyswitch_plan import plan_keyswitches
            from hefra.stage1._native_keyswitch_strategy import candidates
            from hefra.stage1.native import _native_identity
            if case != 'refresh':
                raise ValueError('only a single lifted refresh supports the large-ring strategy probe')
            passes, _ = candidates(switches, 'compact', True)
            implementation = sha256(canonical_json(_native_identity())).hexdigest()
            keys = plan_keyswitches(module, ctx, DEFAULT_CUSTOM_CALLS, None, profile, passes=passes,
                                    implementation=implementation, allow_research=True)
        analysis = verify_fhe_crypto_contract(module, ctx, profile, input_bounds=bounds, keyswitches=keys,
                                              allow_research=keys is not None)
        convert_fhe_to_rns(module, ctx, analysis, profile=profile, keyswitches=keys, allow_research=keys is not None)
        assert module.operation.verify()
        return (module, values, analysis) if keys is None else (module, values, analysis, keys)


def compile_probe(work, ctx, case, *, switches=None):
    from hefra.mlir import create_context, ir
    from hefra.stage1 import Profile, scale_from_bits, serialize_stage1_artifact, verify_rns_artifact
    from hefra.stage1._native_bootstrap import _lift
    from hefra.stage1._native_contracts import _basis_attr
    from hefra.stage1._native_mlir import info
    profile = Profile(bottom_scale=WORK, drift_band=9.1)
    lift, twice = case != 's2c', case == 'twice'
    with create_context(), ir.Location.unknown():
        module, values, analysis, *planned = lower_graph(ctx, case, profile, switches=switches)
        fn = module.body.operations[0]
        block = fn.regions[0].blocks[0]
        with ir.InsertionPoint(block.operations[0]):
            sources = bind_weights(block, values, work, ctx)
            if lift:
                # The phase entering this map is the lifted ciphertext, not a
                # new encryption. Only the bottom-level input is exported.
                q0 = _basis_attr(ctx.basis_at_level[0])
                bottom = ir.Type.parse(f'!rns.ct<ctx=@ctx0, keyset=@ks0, basis={q0}, ncomp=2, '
                                       f'domain=ntt, scale={WORK:.17e}:f64>')
                raw = block.add_argument(bottom, ir.Location.unknown())
                top = block.arguments[0]
                raised = _lift(raw, top.type)
                top.replace_all_uses_with(raised)
                block.erase_argument(0)
        if twice:
            # The only source of the second raised argument is the first
            # result's fourth power. No client input or decoded value here.
            top = block.arguments[0]
            fourth = block.operations[-1].operands[1]
            assert info(fourth.type)['scale'] == info(top.type)['scale']
            with ir.InsertionPoint.after(fourth.owner):
                top.replace_all_uses_with(_lift(fourth, top.type))
            block.erase_argument(0)
        fn.attributes['function_type'] = ir.TypeAttr.get(ir.FunctionType.get(
            [block.arguments[0].type], [y.type for y in block.operations[-1].operands]))
        assert module.operation.verify()
        # Gate 1A checked the FHE subgraph, not a numerical certificate
        # for the new boundary (in particular not the integer carries).
        analysis = replace(analysis, conclusion='Unknown', conditional_conclusion='Unknown',
                           diagnostic='%x: experimental circuit accuracy is not certified')
        options = {}
        if planned:
            # The old CT argument #0 is now the first ct_pack (the lift).
            # There is exactly one new CT definition, the bottom-level input.
            # Gate 1B independently checks the sources in the finished graph.
            keys, = planned
            assert not twice and lift and len(block.arguments) == 1 and block.arguments[0] == raw
            assert next(v.operation.result for v in block.operations if v.operation.name == 'rns.ct_pack') == raised
            sites = tuple(replace(s, requirement=replace(s.requirement, source_value_id=s.requirement.source_value_id+1))
                          for s in keys.sites)
            options = dict(keyswitches=replace(keys, sites=sites), evk_storage='compact', allow_research=True)
        serialize_stage1_artifact(module, work/'fft.s1', context=ctx, profile=profile, analysis=analysis, **options,
                                  raw_sources=sources, input_names=['x'], recipes=[], custom_contracts=[],
                                  input_records=[dict(max_abs_bound=1., error=profile.E_init)])
    a = verify_rns_artifact(work/'fft.s1', allow_research=switches is not None)
    m = a.manifest
    assert m['numerical_status'] == m['conditional_status'] == 'Unknown'
    assert not (m['recipes'] or m['raw_blobs'] or m['imports'] or m['research'])
    keys = {('rot', pow(5, k, 2*N)) for k in fft.chain_keys(N)}
    if case in ('refresh', 'twice'):
        keys.update({('conj', 2*N-1), ('relin', None)})
    else:
        assert len(m['pt_blobs']) == 158
    one = 2*38 + 2*(5+31+ROUNDS) + 3
    switches = {'refresh': one, 'twice': 2*one+2}.get(case, 38)
    assert len(m['evks']) == switches and {(e['kind'], e['galois_elt']) for e in m['evks']} == keys
    src, = m['interface']['inputs']
    dst, *other = m['interface']['outputs']
    if twice:
        assert other[1] == dst and tuple(other[0]['basis']) == ctx.basis_at_level[0]
        assert scale_from_bits(other[0]['scale_bits']) == fourth_scale(ctx)
    else:
        assert not other
    assert tuple(src['basis']) == ctx.basis_at_level[0 if lift else ENTRY-DEPTH]
    assert tuple(dst['basis']) == ctx.basis_at_level[ENTRY if case == 'c2s' else 2]
    assert scale_from_bits(src['scale_bits']) == (WORK if lift else evalmod_scale(ctx))
    assert scale_from_bits(dst['scale_bits']) == (SCALE if case == 'c2s' else WORK)
    with a.module.context:
        assert a.module.operation.verify()
        ops = [op.operation.name for op in a.module.body.operations[0].regions[0].blocks[0].operations]
        assert ops.count('rns.mod_raise') == 2*(lift+twice) and ops.count('rns.key_switch_inner') == switches
        assert not {'rns.drop_limbs', 'rns.opaque_call'}.intersection(ops)
    return a


def lifted_phase(client, ctx, x):
    """Client-only reference. Two limbs suffice for the exact ternary phase."""
    low = client._working(ctx.basis_at_level[0])
    wide = client._working(ctx.basis_at_level[1])
    assert math.prod(wide.primes) > (N+1)*low.primes[0]
    parts = []
    for i in (0, 1):
        residues = low.op(ckks.INTT, x[i*N:(i+1)*N])
        signed = array('q', ckks._centered(residues, low.primes, N))
        parts.append(wide.op(ckks.COEFF_TO_NTT, signed))
    phase = wide.op(ckks.INTT, wide.op(ckks.MADD, parts[1], wide.s_ntt, parts[0]))
    return list(ckks._centered(phase, wide.primes, N))


def run(work, cache, case, root=None, targets=(), *, placement=None, switches=None):
    from hefra.hw import NativeHwQuery
    from hefra.stage1 import scale_from_bits
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    ctx = context(N, 'candidate')
    start = perf_counter()
    a = compile_probe(work, ctx, case, switches=switches)
    s1 = perf_counter()-start
    m = a.manifest
    src, = m['interface']['inputs']
    ports = m['interface']['outputs']
    dst = ports[-1]
    client = ckks.CkksClient(ctx, FMT, seed=17)
    try:
        start = perf_counter()
        ids, mounts = client.provision_evks(m['evks'], cache/'evk', workers=1)
        provision = perf_counter()-start
        assert len(ids) == len(mounts) == len({e['key_name'] for e in m['evks']})
        assert switches is not None or len(ids) == (10 if case in ('refresh', 'twice') else 8)
        start = perf_counter()
        store = work/'params'
        # The double graph exceeds the portable 8 GiB CPU plan. Declare a
        # 12 GiB CPU target; leave the compiler's memory checks in force.
        cpu = ['cpu', 'cpu', ['llvm-cpu'], 0, 'unprofiled', [12 << 30, 1, 1, None]]
        target = NativeHwQuery(json.dumps([1, [cpu], [], [], [], [], []]))
        bundle = compile_stage2_cpu(a.root, work/'fft.hefra', residue_format=FMT, evk_content_ids=ids,
                                    hw_query=target, param_store_dir=store, allow_research=switches is not None)
        cpu_compile = perf_counter()-start
        rng = np.random.default_rng(41)
        slots = rng.uniform(-.5, .5, SLOTS)+1j*rng.uniform(-.5, .5, SLOTS)
        q0 = ctx.working_prime_universe[0]
        rev = [int(f'{i:015b}'[::-1], 2) for i in range(SLOTS)]
        if case != 's2c':
            values = slots
        else:
            # Independent inverse canonical embedding, not fft.transform().
            order = (np.fromiter(fft.roots(N), dtype=np.int64)-1)//4
            z = np.empty_like(slots)
            z[order] = slots
            coeff = np.fft.fft(z)/SLOTS * np.exp((-1j*math.pi/N)*np.arange(SLOTS))
            values = coeff[rev]*(2*math.pi*WORK/q0)
        x = client.encrypt(values, src['basis'], scale_from_bits(src['scale_bits']), nonce=81+(case != 's2c'))
        sizes = [2*N*len(p['basis']) for p in ports]
        words, _, stats = run_cpu_bundle(bundle, x, bundle_sha256=sha256(bundle.read_bytes()).digest(),
                                        residue_format=FMT, mounts=mounts, allowlist=CPU_BUILTINS,
                                        param_store_dir=store, output_words=sizes if len(sizes) > 1 else sizes[0])
        assert stats.invocations_completed == 1 and stats.live_allocations == stats.validation_bytes_read == 0
        results = words if isinstance(words, tuple) else (words,)
        decoded = [np.asarray(client.decrypt(v, p['basis'], scale_from_bits(p['scale_bits'])))
                   for v, p in zip(results, ports, strict=True)]
        y = decoded[-1]
        report = dict(case=case, profile='candidate', N=N, level=len(src['basis'])-1,
                      level_out=len(dst['basis'])-1, numerical_status=m['numerical_status'], keys=len(ids),
                      input_limbs=[len(src['basis'])], output_limbs=[len(p['basis']) for p in ports],
                      security_profile=ctx.security_profile, context_id=ctx.context_id,
                      qp_bits=math.prod(ctx.working_prime_universe+ctx.ordered_P).bit_length(),
                      evk_bytes=sum(Path(p).stat().st_size for p in mounts.values()),
                      s1_reload_s=s1, provision_s=provision, cpu_compile_s=cpu_compile,
                      switches=len(m['evks']), cpu_call_ms=stats.invocation_wall_ns/1e6,
                      pt_bytes=sum(p['byte_len'] for p in {p['sha256']: p for p in m['pt_blobs']}.values()))
        if case == 'c2s':
            phase = lifted_phase(client, ctx, x)
            carries = [(v+q0//2)//q0 for v in phase]
            t = np.array([v/q0/K for v in phase])
            expected = (t[:SLOTS]+1j*t[SLOTS:])[rev]
            error = float(np.max(abs(y-expected)))
            report.update(max_carry=max(map(abs, carries)), max_phase_error=error,
                          equivalent_coefficient_error=error*K*q0/WORK)
            assert 0 < report['max_carry'] <= N//2
        else:
            expected = [slots, slots**4, slots**4] if case == 'twice' else [slots]
            errors = [float(np.max(abs(v-t))) for v, t in zip(decoded, expected, strict=True)]
            error = max(errors)
            report.update(max_slot_error=error, output_errors=errors,
                          rms=float(np.sqrt(np.mean(abs(y-expected[-1])**2))))
        if switches is not None:
            from benchmarks.ckks_bootstrap.ks_matrix import describe
            policy = 'compact' if switches == ['hefra-ks-fixed'] else switches[0].split('{')[0].rsplit('-', 1)[-1]
            report.update(profile='keyswitch', keyswitch=describe(a, policy))
        report['max_abs_error'] = error
        print(json.dumps(report, allow_nan=False), flush=True)
        if not error < {'c2s': 1e-11, 's2c': 1e-6, 'refresh': 1e-2, 'twice': 1e-2}[case]:
            raise ValueError('encrypted circuit exceeds the sample tolerance')
        if root:
            fixture = a, report, x, results, ids, mounts
            return [export(root, cache, f'n65536_{case}', t, fixture, placement=placement) for t in targets]
        return []
    finally:
        client.close()
