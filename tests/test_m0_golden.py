"""M0 shipping path: wheel trace -> independent wheel AOT -> mounts-only VM.

Run with HEFRA_TEST_NATIVE=1. Set HEFRA_TEST_WHEEL to an already built
func,arith wheel with both single_track_neg_opt and hefra_host_summary to
reuse it. Only the parent computes oracle residues, creates EVKs and approves
bundle hashes. No golden values are taken from a compiler/interpreter.
"""
from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile

# -I ignores PYTHONPATH. Put the extracted wheel ahead of site-packages and
# verify every loaded Hefra module's origin rather than trusting search order.
if __name__ == '__main__' and len(sys.argv) == 3 and sys.argv[1] in ('stage1', 'stage2', 'serve'):
    sys.path[:0] = [sys.argv[2], str(Path(__file__).resolve().parent)]

ROOT = Path(__file__).resolve().parents[1]
EXT = 'benchmarks/single_track_neg_opt'
FOLD = 'bench-single-track-neg-opt-fold'
SUMMARY = 'ext_hefra_host_summary_l2_stats'
U32, U64 = 'canonical_u32_le', 'canonical_u64_le'
COMPILER = Path('compiler')
STORE = Path('parameters')
ROUTES = ('raw', 'coeff', 'pt')
CASES = {'x4-u32': U32, 'x4-u64': U64, **{'weighted-' + r: U64 for r in ROUTES},
         'activation': U64, 'many': U64, 'unmounted': U64}
WEIGHTS = (.5, -.25, .375, .75)
SLOTS = (-.25, .125, .1875, -.0625)
ROTATIONS = 16
BUILTINS = ('hal.upload', 'hal.download_like', 'hal.download_results', 'hal.copy', 'param.load', 'hal.dispatch',
            'hal.dispatch_c1', 'hal.dispatch_c2', 'hal.dispatch_c3', 'hal.dispatch_c4', 'hal.dispatch_range')
LEGACY = {'hefra.dsl._reference', 'hefra.stage1.ir', 'hefra.stage1.evaluator', 'hefra.stage1.passes',
          'hefra.stage2.ir', 'hefra.stage2.pipeline', 'hefra.stage2.bundle_emit', 'hefra.stage2.sharding',
          'hefra.stage2.encode_plan', 'hefra.stage2.fusion', 'hefra.stage2.scheduler',
          'hefra.codegen', 'hefra.codegen.cpu_codegen', 'hefra.stage1.custom_call', 'hefra.runtime_bridge'}


def _s1(name):
    return COMPILER / name / 'model.s1'


def _catalog(fmt):
    # Tiny N, but real wide prime products and nontrivial original digit IDs.
    if fmt == U32:
        q = (1073741441, 1073740609, 1073739937, 536870849, 536870657, 536870561, 536870497)
        p, sizes = (1073739649, 1073739617, 1073739361), (3, 5, 7)
    else:
        q = (1125899906842273, 1099511627297, 1099511626049)
        p, sizes = (36028797018963841, 36028797018963457), (1, 2, 3)
    return 8, q, p, tuple(q[:s] for s in sizes), tuple(q[i:i+2] for i in range(0, len(q), 2))


def _divisor(levels, level):
    return float(math.prod(set(levels[level]) - set(levels[level - 1])))


def _bottom(name, levels):
    if name.startswith('x4'):
        # Fixed point of two rounded-square/rescales, so x can be dropped
        # without spending an extra level multiplying by an encoding of one.
        return math.cbrt(_divisor(levels, 1) * _divisor(levels, 2)**2)
    return _divisor(levels, 1)


def _models(source):
    from hefra.dsl.native import fhe, fhe_func, host, host_pipeline

    @fhe_func(logN=3, input_bounds={'x': [-.5, .5]})
    def x4(x: fhe.Ciphertext):
        return x**4 + x

    @fhe_func(logN=3, input_bounds={'x': .5})
    def weighted(x: fhe.Ciphertext):
        w = fhe.const_raw('weights', path=source, shape=(4,))
        return fhe.add_plain(fhe.conjugate(fhe.mul_plain(fhe.rotate(x, -1), w)), w)

    @fhe_func(logN=3, input_bounds={'x': [-.25, .25], 'y': [-.25, .25]})
    def activation(x: fhe.Ciphertext, y: fhe.Ciphertext):
        return fhe.relu(-(-x) + (-y))

    @host_pipeline
    def hybrid(x, y, summary):
        return activation(x, y), host.ext_call(SUMMARY, summary, side_effect='io')

    @fhe_func(logN=3, input_bounds={'x': .5})
    def many(x: fhe.Ciphertext):
        total, term = x, x
        for _ in range(ROTATIONS):
            term = fhe.rotate(term, -1)
            total = total + term
        return total

    @host_pipeline
    def ref_stress(x, summary):
        y = many(x)
        for _ in range(90):
            stats = host.ext_call(SUMMARY, summary, side_effect='io')
        return y, stats

    @fhe_func(logN=3, input_bounds={'x': .5})
    def unmounted(x: fhe.Ciphertext):
        return x + x

    return {'x4-u32': x4, 'x4-u64': x4, 'weighted': weighted, 'baseline': activation,
            'activation': activation, 'many': many, 'unmounted': unmounted}, hybrid, ref_stress


def _stage1():
    from hefra.bench.single_track_neg_opt import register_passes
    from hefra.stage1.native import CryptoContext, Profile, compile_stage1

    source = COMPILER / 'external-weights.f64'
    source.parent.mkdir()
    source.write_bytes(struct.pack('<4d', *WEIGHTS))
    models, hybrid, ref_stress = _models(source)
    register_passes()
    for name, model in models.items():
        fmt = CASES.get(name, U64)
        fields = _catalog(fmt)
        ctx = CryptoContext(*fields, 'dual' if fmt == U32 else 'single', 'test-only-ternary')
        compile_stage1(model, _s1(name), context=ctx, profile=Profile(bottom_scale=_bottom(name, fields[3])),
                       host_pipeline=hybrid if name in ('baseline', 'activation') else ref_stress if name == 'many' else None,
                       extra_passes=(FOLD,) if name == 'activation' else ())
    source.unlink()  # Stage 2 gets only the saved handoff.

    from hefra.dsl.native import fhe, fhe_func, host, host_pipeline

    @fhe_func(logN=3, input_bounds={'x': .5})
    def outputs(x: fhe.Ciphertext):
        return x, x + x, x

    @host_pipeline
    def multi_hybrid(x, summary):
        return *outputs(x), host.ext_call(SUMMARY, summary, side_effect='io')

    fields = _catalog(U64)
    ctx = CryptoContext(*fields, 'single', 'test-only-ternary')
    compile_stage1(outputs, _s1('outputs'), context=ctx, profile=Profile(bottom_scale=_bottom('outputs', fields[3])),
                   host_pipeline=multi_hybrid)


def _reload_ops(name):
    from hefra.stage1.native import verify_rns_artifact
    directory = _s1(name)
    assert (directory / 'program.rns.mlirbc').read_bytes().startswith(b'ML\xefR')
    artifact = verify_rns_artifact(directory)
    fn, = artifact.module.body.operations
    names = [op.operation.name for op in fn.regions[0].blocks[0].operations]
    return names, artifact.manifest


def _stage2(keysets):
    from hefra.hw import NativeHwQuery
    from hefra.stage2.native import compile_stage2_cpu

    # Prove the L2 pass changed the *persisted* program used for AOT, not
    # just a pretty-printed source trace or an equivalent final value.
    base, _ = _reload_ops('baseline')
    folded, manifest = _reload_ops('activation')
    assert base.count('rns.poly_neg') == 6 and 'rns.poly_neg' not in folded
    assert folded.count('rns.poly_sub') == base.count('rns.poly_sub') + 2
    assert len(manifest['recipes']) == 1
    assert manifest['host_pipeline']['ops'][-1]['callee'] == SUMMARY
    for name, fmt in CASES.items():
        weighted = name.startswith('weighted-')
        program = 'weighted' if weighted else name
        route = name.split('-')[-1] if weighted else 'auto'
        if name.startswith('x4'):
            names, _ = _reload_ops(name)
            yes, no = ('basis', 'last') if fmt == U32 else ('last', 'basis')
            assert f'rns.rescale_{yes}' in names and f'rns.rescale_{no}' not in names
        path = Path(name + '.hefra')
        result = compile_stage2_cpu(_s1(program), path, residue_format=fmt, encode_route=route,
                                    param_store_dir=None if name == 'unmounted' else STORE / name,
                                    evk_content_ids=keysets[name], num_slots=1 if name.startswith('x4') else None)
        assert isinstance(result, Path) and result.samefile(path)

    # Reopen the explicit multi-return host pipeline from a separate process.
    from hefra.ext.hefra_host_summary import register_ext_funcs
    from hefra.stage2 import run_cpu_bundle
    register_ext_funcs()
    multi = compile_stage2_cpu(_s1('outputs'), COMPILER/'outputs.hefra')
    fields = _catalog(U64)
    x = list(range(2 * fields[0] * len(fields[1])))
    results, summary, _ = run_cpu_bundle(multi, x, summary=[-7.25, 3., .75], allowlist=(*BUILTINS, SUMMARY),
                                         bundle_sha256=sha256(multi.read_bytes()).digest(), residue_format=U64)
    assert results == (x, [2*k for k in x], x) and summary == [3., -3.5, 7.25]

    case = unittest.TestCase()
    bad = Path('invalid.hefra')
    # Eight individually canonical Q32 residues can overflow an unwidened
    # u32 reduction. No silent multi-rank -> single-CPU fallback.
    ranks = [[f'g{i}', 'cuda', ['cuda-sm80'], 0, 'gpu', [1 << 30, 1, 1, 49152]] for i in range(8)]
    mesh = NativeHwQuery(json.dumps([1, ranks, [], [], [], [], []]))
    for name, kwargs, msg in [
            ('x4-u64', {'residue_format': U32}, r'(?i)32|width|prime|modul'),
            ('weighted', {'encode_route': 'bogus'}, r'(?i)route|encod'),
            ('weighted', {'slot_bytes': 1, 'evk_content_ids': keysets['weighted-pt']},  r'(?i)slot|size|capacity|fit'),
            ('x4-u64', {}, 'EVK content SHA-256'),
            ('x4-u32', {'residue_format': U32, 'hw_query': mesh}, r'(?i)overflow|widen'),
    ]:
        with case.assertRaisesRegex(ValueError, msg):
            compile_stage2_cpu(_s1(name), bad, **({'residue_format': U64} | kwargs),
                               param_store_dir=COMPILER / 'rejected')
        assert not bad.exists()
    from hefra.stage2._native_schedule import prefetch
    # Both versions feed the same dispatch, which cannot release the first
    # version before acquiring the second. One slot would deadlock.
    with case.assertRaisesRegex(ValueError, 'cyclic parameter slot'):
        prefetch([(0, 1)], 1)
    events = prefetch([(0,), (0,), (1,)], 1)
    assert all(events.index(('dispatch', reader)) < events.index(('load', 1)) for reader in (0, 1))
    assert set(prefetch([(0, 1)], 2)[:2]) == {('load', 0), ('load', 1)}
    # Native placement legality is separate from costs. Never implicitly
    # forward missing directed links or silently simulate a multi-rank plan.
    from hefra.stage1.native import verify_rns_artifact
    from hefra.stage2._native_hw import select_cpu
    checked = verify_rns_artifact(_s1('activation'))
    cpu = ['host', 'cpu', ['llvm-cpu'], 0, 'host', [1 << 30, 1, 1, None]]
    dual = NativeHwQuery(json.dumps([1, [cpu, *ranks[:2]], [], [['mesh', ['g0', 'g1'], 'nvlink']], [], [], []]))
    assert select_cpu(dual, checked.context, 8, device='host') == ('host', 1 << 30)
    with case.assertRaisesRegex(ValueError, 'missing directed link'):
        select_cpu(dual, checked.context, 8, collective_domain='mesh')
    with case.assertRaisesRegex(ValueError, 'unknown collective domain'):
        select_cpu(dual, checked.context, 8, collective_domain='absent')
    # The overflow proof must include P even if every working prime is tiny.
    small_q = replace(checked.context, working_prime_universe=(97,), basis_at_level=((97,),),
                      digit_partition=((97,),), ordered_P=(1073739649,))
    with case.assertRaisesRegex(ValueError, 'u32 collective overflow'):
        select_cpu(mesh, small_q, 4)
    with case.assertRaisesRegex(ValueError, 'single CPU target'):
        select_cpu(mesh, replace(small_q, ordered_P=(193,)), 4)
    # Offline PT can reduce a coefficient modulo q even if that same exact
    # coefficient cannot go through a signed i64 transfer slot.
    from hefra.stage2._native_math import encode_constant
    slots = struct.pack('<4d', *([1.] * 4))
    args = (slots, float(2**63), (97,), small_q, 4)
    with case.assertRaisesRegex(ValueError, 'exceeds signed i64'):
        encode_constant(*args, 'coeff')
    assert encode_constant(*args, 'pt') == struct.pack('<8I', *([2**63 % 97] * 8))
    # Budget includes the actual arena, not merely the parameter slots.
    tiny = NativeHwQuery(json.dumps([1, [[*cpu[:-1], [1, 1, 1, None]]], [], [], [], [], []]))
    with case.assertRaisesRegex(ValueError, 'memory capacity'):
        compile_stage2_cpu(_s1('unmounted'), bad, hw_query=tiny)
    assert not bad.exists()
    q = checked.context.working_prime_universe
    rational = replace(checked.context, basis_at_level=(q[:1], q[1:]), catalog='rational')
    with case.assertRaisesRegex(ValueError, 'nested'):
        select_cpu(None, rational, 8)
    # Reload must bind the *exact* bytecode, not simply accept another valid
    # MLIR module (even a function with the same input/output ABI).
    path = _s1('activation') / 'program.rns.mlirbc'
    path.write_bytes((_s1('baseline') / path.name).read_bytes())
    with case.assertRaisesRegex(ValueError, '(?i)digest|bytecode|manifest'):
        compile_stage2_cpu(checked, bad, residue_format=U64)  # even a VerifiedNativeArtifact is reopened
    assert not bad.exists()


def _flatten(polys):
    return [word for p in polys for limb in p.limbs for word in limb]


def _oracle(name, fmt):
    """Return input/output words and the EVK required at each switch level."""
    from oracle import ckks
    from oracle.crypto_context import CryptoContext

    ctx = CryptoContext(*_catalog(fmt))
    levels = ctx.basis_at_level
    scales = [_bottom(name, levels)]
    for i in (1, 2):
        scales.append(math.sqrt(_divisor(levels, i) * scales[-1]))
    sk = ckks.keygen(ctx, 17)
    complex_slots = (-.25+.0625j, .125j, -.1875j, .0625-.125j)
    slots = complex_slots if name.startswith('weighted') or name == 'many' else SLOTS
    x = ckks.encrypt(slots, levels[2], scales[2], sk, ctx, 23)
    inputs = [x]

    def times_plain(z, weights):
        i = levels.index(z.basis)
        s = (_divisor(levels, i)*scales[i-1])/z.scale
        p = ckks.encode_pt(weights, z.basis, s, ctx=ctx)
        return ckks.rescale_next(ckks.mul_plain(z, p, s))

    def add_at_bottom(a, b):
        if a.basis != b.basis:
            a = ckks.mod_drop(a, b.basis)
        s = max(a.scale, b.scale)
        assert abs(a.scale-b.scale) <= 8*2**-52*s
        return ckks.add(replace(a, scale=s), replace(b, scale=s))

    if name.startswith('x4'):
        rk = ckks.evk_gen_relin(sk, ctx, 31)
        z = x
        for _ in range(2):
            z = ckks.rescale_next(ckks.relin(ckks.mul(z, z), rk))
        out, evks = add_at_bottom(x, z), {2: rk, 1: rk}
    elif name.startswith('weighted'):
        rot, conj = ckks.evk_gen_rot(-1, sk, ctx, 37), ckks.evk_gen_conj(sk, ctx, 41)
        out = ckks.conjugate(times_plain(ckks.rotate(x, -1, rot), WEIGHTS), conj)
        pt = ckks.encode_pt(WEIGHTS, out.basis, out.scale, ctx=ctx)
        c0, c1 = out.components
        from oracle.rns_math import poly_add
        out = replace(out, components=(poly_add(c0, pt), c1))
        evks = {2: rot, 1: conj}
    elif name == 'activation':
        y = ckks.encrypt(tuple(reversed(SLOTS)), levels[2], scales[2], sk, ctx, 29)
        inputs.append(y)
        z, rk = ckks.sub(x, y), ckks.evk_gen_relin(sk, ctx, 31)
        # Default ReLU composite on [-1,1]: x/2 + x²/2; two independent
        # plaintext multiplies in the recipe, with their own rounded rescale.
        sq = ckks.rescale_next(ckks.relin(ckks.mul(z, z), rk))
        out = add_at_bottom(times_plain(z, (.5,)*4), times_plain(sq, (.5,)*4))
        evks = {2: rk}
    elif name == 'unmounted':
        out, evks = ckks.add(x, x), {}
    else:
        assert name == 'many'
        rot = ckks.evk_gen_rot(-1, sk, ctx, 37)
        out = term = x
        for _ in range(ROTATIONS):
            term = ckks.rotate(term, -1, rot)
            out = ckks.add(out, term)
        evks = {2: rot}
    return [_flatten(z.components) for z in inputs], _flatten(out.components), evks


def _evk_blob(key, fmt):
    # Independent full-key mount, shared unmodified across every level.
    words = [x for b, a in key.rows for pair in zip(b.limbs, a.limbs, strict=True) for limb in pair for x in limb]
    return struct.pack(f"<{len(words)}{'I' if fmt == U32 else 'Q'}", *words)


def _bundle_contract(path, fmt):
    """Read only the public HFR0 control records. Never import the HVM0 codec."""
    data = path.read_bytes()
    magic, major, minor, size, toc, count = struct.unpack_from('<4sHHQQI', data)
    assert (magic, major, minor, size) == (b'HFR0', 1, 0, len(data))
    sections = {}
    for i in range(count):
        kind, ident, off, n = struct.unpack_from('<IIQQ', data, toc + 64*i)
        sections[ident] = (kind, data[off:off+n])

    def section(ident, kind):
        actual, payload = sections[ident]
        assert actual == kind
        return payload

    plan, = [json.loads(p) for k, p in sections.values() if k == 2]
    assert plan['resources']['device_kind'] == 'cpu' and plan['residue_format'] == fmt
    assert bool(int(plan['feature_bits']) & 1) == (fmt == U32)  # Route B opt-in
    code = section(plan['vm_code_id'], 3)
    assert code.startswith(b'HVM1') and max(code[9:11]) <= 64
    imports = section(plan['imports_id'], 4)
    assert imports[:4] == b'HIM1' and 0 < imports[4] < 10
    assert b'hal.dispatch' in imports and b'hal.dispatch.' not in imports
    table = section(plan['dispatch_table_id'], 5)
    magic, version, flags, nsites = struct.unpack_from('<4sIII', table)
    assert (magic, version, flags) == (b'HDS1', 1, 0)
    if nsites > 80:
        # This function also materializes 90 distinct extension ref results;
        # explicit RELEASE + linear scan must fit it in only a handful of regs.
        assert nsites > 200 and max(code[9:11]) <= 4 and b'hal.dispatch_range' in imports
        # Last non-workspace binding is a fresh SSA result (RW, arena).
        # Its length per site alone lower-bounds naive, never-reused storage.
        pos, naive = 24, 0
        for _ in range(nsites):
            *_, nb, reserved = struct.unpack_from('<14I', table, pos)
            pos += 56
            bindings = [struct.unpack_from('<IIQQQQII', table, pos+i*48) for i in range(nb)]
            pos += nb*48
            pos += 1 + table[pos]
            result = bindings[-2] if bindings[-1][0] == 1 else bindings[-1]
            assert reserved == 0 and result[0] == 0
            naive += result[3]
        assert pos == len(table) and int(plan['resources']['arena_bytes']) < naive
    eid, = plan['exec_meta_ids']
    exe = json.loads(section(eid, 6))
    assert 'cpu_launch_id' not in exe and section(exe['image_id'], 7).startswith(b'\x7fELF')
    assert sum(k == 7 for k, _ in sections.values()) == 1
    with tempfile.NamedTemporaryFile() as pic:
        pic.write(section(exe['image_id'], 7))
        pic.flush()
        dynamic = subprocess.check_output(['readelf', '-dW', pic.name], text=True)
        assert all(any('['+lib+']' in line for lib in ('libm.so.6', 'libc.so.6'))
                   for line in dynamic.splitlines() if '(NEEDED)' in line)
        assert 'RUNPATH' not in dynamic and 'RPATH' not in dynamic
    params = json.loads(section(plan['param_index_id'], 9))['entries'] if 'param_index_id' in plan else []
    return nsites, params


def _provision(root, name, fmt):
    path, store = root / (name + '.hefra'), root / STORE / name
    inputs, expected, keys = _oracle(name, fmt)
    nsites, entries = _bundle_contract(path, fmt)
    assert nsites > (80 if name == 'many' else 0)
    catalog = None if name == 'unmounted' else json.loads((store / 'manifest.json').read_text())
    parameters = catalog['parameters'] if catalog else []
    requirements = {(e['scope'], e['content_id']): e for e in entries}
    identities = {(p['scope'], p['key']) for p in parameters}
    assert len(parameters) == len(entries) == len(identities) and requirements.keys() == identities
    scopes = {s for s, k in identities}
    if name.startswith('weighted'):
        assert scopes == {'evk', name.split('-')[1]}, (name, scopes)
    elif name == 'unmounted':
        assert not scopes
    elif name != 'activation':
        assert scopes == {'evk'}
    mounts = []
    by_id = {sha256(_evk_blob(k, fmt)).hexdigest(): k for k in keys.values()}
    used = set()
    for p in parameters:
        scope, key = p['scope'], p['key']
        entry = requirements[scope, key]
        if scope == 'evk':
            level = entry['level']
            evk = by_id[key]
            work = evk.ctx.basis_at_level[level]
            assert entry['digit_ids'] == list(evk.ctx.active_digits(work))
            assert entry['ordered_prime_ids'] == [evk.ctx.extended_basis.index(q) for q in work + evk.ctx.ordered_P]
            assert (p['evk']['kind'], p['evk']['galois_elt']) == (evk.kind, evk.galois_elt)
            dest = store / f'golden-evk-{key}.bin'
            dest.write_bytes(_evk_blob(evk, fmt))
            used.add(key)
        else:
            # Mount Stage 2's real materializations, never oracle substitutes.
            dest = store / scope / f'{key}.bin'
            assert sha256(dest.read_bytes()).hexdigest() == key
        assert dest.stat().st_size == int(entry['byte_length'])
        mounts.append([scope, key, str(dest.relative_to(root))])
    assert used == by_id.keys()
    if name.startswith('x4'):
        assert len(used) == 1  # same full relin mount for both switches
    if name == 'weighted-pt':
        # Same identity, shape, format, file and spans, but an untrusted
        # substitution of ONE ULP in the separately mounted PT catalog.
        pt = next(p for p in parameters if p['scope'] == 'pt')
        bits = int(pt['descriptor']['scale_bits'], 16)
        pt['descriptor']['scale_bits'] = f'{bits ^ 1:016x}'
        stale = store / 'stale'
        stale.mkdir()
        (stale / 'manifest.json').write_text(json.dumps(catalog))
    return dict(inputs=inputs, expected=expected, digest=sha256(path.read_bytes()).hexdigest(),
                nsites=nsites, mounts=mounts)


def _serve(approvals):
    from hefra.stage2.native import run_cpu_bundle
    case = unittest.TestCase()
    assert not COMPILER.exists() and os.environ['PATH'] == ''
    for name, fmt in CASES.items():
        row = approvals[name]
        path = Path(name + '.hefra')
        mounts = {(scope, key): Path(p) for scope, key, p in row['mounts']}
        inputs, want = row['inputs'], row['expected']
        hybrid = name in ('activation', 'many')
        allow = BUILTINS + ((SUMMARY,) if hybrid else ())
        policy = dict(residue_format=fmt, bundle_sha256=bytes.fromhex(row['digest']), allowlist=allow,
                      mounts=mounts)
        if not any(len(x) == len(want) for x in inputs):
            policy['output_words'] = len(want)
        if hybrid:
            policy['summary'] = [-7.25, 3., .75]
            if name == 'activation':
                with case.assertRaisesRegex(RuntimeError, r'hefra_session_open'):
                    run_cpu_bundle(path, *inputs, **policy)  # approved symbol, not yet registered
                from hefra.ext.hefra_host_summary import register_ext_funcs
                register_ext_funcs()
            with case.assertRaisesRegex(RuntimeError, r'hefra_session_open'):
                run_cpu_bundle(path, *inputs, **(policy | {'allowlist': BUILTINS}))

        out, summary, stats = run_cpu_bundle(path, *inputs, **policy)
        case.assertEqual(out, want, name)
        case.assertEqual(summary, [3., -3.5, 7.25] if hybrid else None)
        case.assertEqual(stats.invocations_completed, 1)
        case.assertEqual(stats.dispatch_submissions, row['nsites'])
        case.assertEqual(stats.live_allocations, 0)
        case.assertEqual(stats.validation_bytes_read, 0)
        case.assertGreaterEqual(stats.parameter_loads, len(mounts))
        if mounts:
            case.assertGreaterEqual(stats.file_bytes_read, sum(p.stat().st_size for p in mounts.values()))
        else:
            case.assertEqual((stats.file_bytes_read, stats.parameter_loads), (0, 0))  # deployments=NULL

        if name == 'weighted-pt':
            with case.assertRaisesRegex(RuntimeError, '(?i)manifest|descriptor|parameter'):
                run_cpu_bundle(path, *inputs, **(policy | {'param_store_dir': STORE / name / 'stale'}))
        if name == 'x4-u32':
            with case.assertRaisesRegex((ValueError, RuntimeError), '(?i)format|feature|residue'):
                run_cpu_bundle(path, *inputs, **(policy | {'residue_format': U64}))
        if name == 'x4-u64':
            with case.assertRaisesRegex(ValueError, r'(?i)32|digest|sha256'):
                run_cpu_bundle(path, *inputs, **(policy | {'bundle_sha256': None}))
            with case.assertRaisesRegex(RuntimeError, '(?i)SHA-256|digest|hash'):
                run_cpu_bundle(path, *inputs, **(policy | {'bundle_sha256': bytes(32)}))
            with case.assertRaisesRegex(RuntimeError, r'hefra_session_open'):
                run_cpu_bundle(path, *inputs, **(policy | {'allowlist': ('hal.upload',)}))
            corrupt = bytearray(path.read_bytes())
            corrupt[-1] ^= 1
            tampered = Path('tampered.hefra')
            tampered.write_bytes(corrupt)
            with case.assertRaisesRegex(RuntimeError, '(?i)hash|digest|SHA-256'):
                run_cpu_bundle(tampered, *inputs, **policy)
            short = Path('short-evk.bin')
            short.write_bytes(b'!')
            key = next(iter(mounts))
            incomplete = mounts.copy()
            del incomplete[key]
            with case.assertRaisesRegex((ValueError, RuntimeError), '(?i)missing|mount'):
                run_cpu_bundle(path, *inputs, **(policy | {'mounts': incomplete}))
            with case.assertRaisesRegex((ValueError, RuntimeError), '(?i)size|length|stat|mount|parameter'):
                run_cpu_bundle(path, *inputs, **(policy | {'mounts': mounts | {key: short}}))


def _assert_isolated(site):
    import hefra
    from hefra._native.loader import is_packaged_install
    assert is_packaged_install() and Path(hefra.__file__).resolve().parent == site / 'hefra'
    bad = LEGACY.intersection(sys.modules)
    assert not bad, f'parallel IR/evaluator imported: {sorted(bad)}'
    assert not any(n == 'oracle' or n.startswith('oracle.') for n in sys.modules)
    for name, mod in sys.modules.copy().items():
        if mod is not None and (name == 'hefra' or name.startswith('hefra.')):
            origin = vars(mod).get('__file__')
            assert not origin or Path(origin).resolve().is_relative_to(site), (name, origin)


@unittest.skipUnless(os.environ.get('HEFRA_TEST_NATIVE') == '1', 'requires M0 native wheel')
class M0GoldenTest(unittest.TestCase):
    def test_m0_golden(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            site, root = tmp / 'site', tmp / 'models'
            root.mkdir()
            if 'HEFRA_TEST_WHEEL' in os.environ:
                wheel = Path(os.environ['HEFRA_TEST_WHEEL'])
            else:
                subprocess.run([sys.executable, str(ROOT / 'scripts/build_wheel.py'),
                                '--dialects', 'func,arith', '--passes', 'none', '--extensions',
                                f'{EXT},extensions/hefra_host_summary', '--allow-non-packaged',
                                '--output-dir', str(tmp)], check=True)
                wheel, = tmp.glob('*.whl')
            with zipfile.ZipFile(wheel) as z:
                z.extractall(site)

            def child(stage, payload=None):
                env = os.environ.copy()
                env.pop('PYTHONPATH', None)
                if stage == 'serve':
                    env['PATH'] = ''
                subprocess.run([sys.executable, '-I', str(Path(__file__).resolve()), stage, str(site)],
                               cwd=root, check=True,
                               env=env, text=True, input=json.dumps(payload))

            child('stage1')
            # Bind only trusted key CONTENT IDs at AOT; no compiler child
            # receives an oracle, a secret key or an EVK byte buffer.
            keysets = {}
            for name, fmt in CASES.items():
                _, _, keys = _oracle(name, fmt)
                keysets[name] = {'ks0.' + k.kind + ('' if k.galois_elt is None else '.'+str(k.galois_elt)):
                                 sha256(_evk_blob(k, fmt)).hexdigest() for k in keys.values()}
            child('stage2', keysets)
            shutil.rmtree(root / COMPILER)  # source weights, every model.s1, any compiler sidecars
            self.assertEqual({p.name for p in root.iterdir()}, {name+'.hefra' for name in CASES} | {STORE.name})
            approvals = {name: _provision(root, name, fmt) for name, fmt in CASES.items()}
            for manifest in (root / STORE).glob('*/manifest.json'):
                manifest.unlink()  # mounts-only, no Python plan/metadata sidecar on the success path
            child('serve', approvals)


if __name__ == '__main__' and sys.argv[1:2] in (['stage1'], ['stage2'], ['serve']):
    stage, site = sys.argv[1:]
    _assert_isolated(Path(site))
    if stage == 'serve':
        _serve(json.load(sys.stdin))
        # ctypes DSOs aren't in sys.modules. Check the serving process really
        # used the wheel's one runtime/host registry, not an editable build.
        libs = {line.split(maxsplit=5)[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                if line.endswith('/libhefra_runtime.so')}
        assert libs == {str(Path(site) / 'hefra/_mlir/_mlir_libs/libhefra_runtime.so')}, libs
    else:
        if stage == 'stage1':
            _stage1()
        else:
            _stage2(json.load(sys.stdin))
        assert 'hefra._mlir.ir' in sys.modules
    _assert_isolated(Path(site))
elif __name__ == '__main__':
    unittest.main()
