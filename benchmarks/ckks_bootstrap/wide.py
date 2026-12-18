"""B4.6.1R.4: compare physical u32 and u64 on identical N=65536 primitives.

Always run both CPU plans. Optionally publish CUDA CPU-goldens
without probing a GPU. Public, deterministic benchmark keys only.
"""
import argparse
from array import array
from contextlib import closing
from hashlib import sha256
from itertools import islice
import json
import math
from pathlib import Path
from random import Random
import sys
import tempfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks._ckks_client import COEFF_TO_NTT, INTT, CkksClient
from benchmarks._single_track_driver import CPU_BUILTINS, DEFAULT_CUDA_TARGET, empty_export_dir, finish_pack, publish_wire

N = 65536
SCALE = 2.**45
SEED, SLOT_SEED, NONCE = 17, 41, 43
SCHEMES = ('q34p9', 'q43p11', 'q43p12')
CASES = ('mod_raise', 'rotate', 'conjugate', 'relin', 'rescale_low', 'rescale_high')
WORDS = {'canonical_u32_le': 'I', 'canonical_u64_le': 'Q'}
Q34_BITS = (32,)*12 + (28, 28, 31, 31, 32, 32, 30, 31, 32, 31, 32, 32, 31, 31, 31, 32, 32, 31, 32, 32, 32, 30)
# Prime values only: gpu-api@6157b3f6, bench/bootstrap_agent22/q43_p22.h.
# The original P22 and even its P13 prefix exceed the full Q || P budget.
Q43 = (
    4255252481, 4255645697, 4258922497, 4260364289, 4261675009, 4264427521, 4265476097, 4266393601,
    4215144449, 4216455169, 4216717313, 4217241601, 4221566977, 4222222337, 4224188417, 4224581633,
    4230086657, 4231004161, 4233756673, 4237557761, 4238737409, 270794753, 272760833, 4235591681,
    2135162881, 4272291841, 4272685057, 1040056321, 2135818241, 4273340417, 2142502913, 4274126849,
    4276092929, 2144468993, 2146041857, 2146959361, 4277403649, 4279369729, 2147352577, 4280025089,
    4280156161, 4281204737, 1038745601,
)
P22 = (
    4293918721, 4291952641, 4289462273, 4288806913, 4286709761, 4286054401, 4284874753, 4284088321,
    4283301889, 4271505409, 4271374337, 4269015041, 4253024257, 4252631041, 4252106753, 4251844609,
    4247388161, 4245553153, 4245422081, 4243980289, 4241883137, 4241620993,
)


def _context(q, p, width):
    from hefra.stage1 import CryptoContext
    if max(q + p) >= 1 << 32:
        raise ValueError('not a common u32/u64 basis')
    digits = tuple(q[i:i+width] for i in range(0, len(q), width))
    levels = tuple(q[:j] for j in range(2, len(q)+1) if j not in (3, len(q)-3))
    ctx = CryptoContext(N, q, p, levels, digits, catalog='rational', security_profile='128-bit-ternary')
    ctx.security_check()
    if math.prod(p) <= max(map(math.prod, digits)):
        raise ValueError('P must exceed every key-switch digit')
    return ctx


def context(scheme):
    if scheme == 'q34p9':
        from hefra.stage1._native_data import _is_prime
        bits = Q34_BITS + (32,)*9
        pools = {}
        for b in set(bits):
            candidates = range((1 << b)-2*N+1, 1 << (b-1), -2*N)
            pools[b] = list(islice(filter(_is_prime, candidates), bits.count(b)))
            if len(pools[b]) != bits.count(b):
                raise ValueError(f'not enough {b}-bit NTT primes')
        # Allocate in reverse within each width: P gets the largest primes.
        primes = tuple(pools[b].pop() for b in bits)
        return _context(primes[:34], primes[34:], 9)
    if scheme in ('q43p11', 'q43p12'):
        return _context(Q43, P22[:int(scheme[-2:])], 11)
    raise ValueError('unknown wide scheme')


def _lift(root, ctx):
    """An explicit RNS map of arbitrary ciphertext components, not a bootstrap."""
    from hefra.mlir import create_context, dialect_module, ir
    from hefra.stage1 import Profile, serialize_stage1_artifact
    from hefra.stage1._native_analysis import Analysis
    from hefra.stage1._native_contracts import _basis_attr
    from hefra.stage1._native_mlir import attr

    def ct(basis):
        return ir.Type.parse(f'!rns.ct<ctx=@ctx0, keyset=@ks0, basis={_basis_attr(basis)}, '
                             f'ncomp=2, domain=ntt, scale={SCALE:.17e}:f64>')

    def poly(basis, domain):
        return ir.Type.parse(f'!rns.poly<ctx=@ctx0, basis={_basis_attr(basis)}, domain={domain}>')

    src, dst = ctx.basis_at_level[0], ctx.basis_at_level[-1]
    with create_context(), ir.Location.unknown():
        func, rns = dialect_module('func'), dialect_module('rns')
        module = ir.Module.create()
        module.operation.attributes['rns.crypto_context'] = attr(ctx.to_dict())
        with ir.InsertionPoint(module.body):
            fn = func.FuncOp('lift', ([ct(src)], [ct(dst)]))
            block = fn.add_entry_block()
        with ir.InsertionPoint(block):
            parts = []
            for v in rns.ct_unpack([poly(src, 'ntt')]*2, block.arguments[0]):
                y = rns.mod_raise(poly(dst, 'coeff'), rns.intt(poly(src, 'coeff'), v))
                parts.append(rns.ntt(poly(dst, 'ntt'), y))
            func.ReturnOp([rns.ct_pack(ct(dst), parts)])
        assert module.operation.verify()
        analysis = Analysis('Unknown', '%x: experimental circuit accuracy is not certified', {}, {}, 'Unknown')
        return serialize_stage1_artifact(module, root, context=ctx, profile=Profile(bottom_scale=SCALE),
                                         raw_sources={}, analysis=analysis, input_names=['x'], recipes=[],
                                         input_records=[dict(max_abs_bound=1., error=0.)], custom_contracts=[])


def compile_case(root, ctx, case):
    from hefra.dsl import fhe, fhe_func
    from hefra.mlir import inspect_type
    from hefra.stage1 import Profile, compile_stage1, scale_bits
    if case not in CASES:
        raise ValueError('unknown wide primitive')
    levels = ctx.basis_at_level
    top = len(levels)-1
    start = {'mod_raise': 0, 'rescale_low': 3}.get(case, top)
    rescale = case in ('rescale_high', 'rescale_low')
    drops = tuple(range(start, start-3, -1)) if rescale else ()
    finish = start-3 if rescale else top
    port = f'!fhe.ct<ctx=@ctx0, keyset=@ks0, level={start}, ncomp=2, scale={SCALE:.17e}:f64>'

    @fhe_func(logN=16, input_types={'x': port}, input_bounds={'x': 1.})
    def graph(x):
        if case == 'conjugate':
            return fhe.conjugate(x)
        if case == 'relin':
            return fhe.relin(fhe.square(x))
        x = fhe.rotate(x, 1)
        for level in drops:
            x = fhe.rescale_next(fhe.mul_plain(x, fhe.encode(.125, scale=ctx.divisor(level))))
        return x

    a = (_lift(root, ctx) if case == 'mod_raise' else
         compile_stage1(graph, root, context=ctx, profile=Profile(bottom_scale=SCALE)))
    with a.module.context:
        assert a.module.operation.verify()
        block = a.module.body.operations[0].regions[0].blocks[0]
        ops = [v.operation.name for v in block.operations]
        packs = [inspect_type(v.results[0].type) for v in block.operations if v.operation.name == 'rns.ct_pack']
    m = a.manifest
    assert a.context == ctx and not (m['imports'] or m['research'] or m['recipes'])
    assert m['numerical_status'] == m['conditional_status'] == ('Unknown' if case == 'mod_raise' else 'Verified')
    assert ops.count('rns.mod_raise') == (2 if case == 'mod_raise' else 0)
    assert not {'rns.drop_limbs', 'rns.opaque_call'}.intersection(ops)
    assert ops.count('rns.rescale_last') == (4 if rescale else 0)
    assert ops.count('rns.rescale_basis') == (2 if rescale else 0)
    assert ops.count('rns.key_switch_inner') == len(m['evks']) == int(case != 'mod_raise')
    if m['evks']:
        key, = m['evks']
        expected = {'relin': ('relin', None), 'conjugate': ('conj', 2*N-1)}.get(case, ('rot', 5))
        assert (key['kind'], key['galois_elt']) == expected
        assert tuple(key['basis']) == levels[start] + ctx.ordered_P
        assert key['active_digits'] == list(ctx.active_digits(levels[start]))
    src, = m['interface']['inputs']
    dst, = m['interface']['outputs']
    assert src['ncomp'] == dst['ncomp'] == 2 and src['scale_bits'] == scale_bits(SCALE)
    assert tuple(src['basis']) == levels[start] and tuple(dst['basis']) == levels[finish]
    scale = SCALE*SCALE if case == 'relin' else SCALE
    if rescale:
        # Check the actual packed intermediate scales, not just a final tag.
        expected = [(levels[start], scale)]
        for level in drops:
            divisor = ctx.divisor(level)
            expected.append((levels[level], scale * divisor))
            scale = (scale * divisor) / divisor
            expected.append((levels[level-1], scale))
        assert [(tuple(p['basis']), p['scale']) for p in packs] == expected
    assert dst['scale_bits'] == scale_bits(scale)
    return a


def _coefficients(src):
    # Half the product fits i64 even though the two-prime product does not.
    h = math.prod(src)//2
    rng = Random(SLOT_SEED)
    for sign in (1, -1):
        edges = (0, 1, -1, h, h+1, h-1, -h, -h-1, src[0], -src[1], src[0]//2+1)
        row = array('q', (sign*x for x in edges))
        row.extend(rng.randint(-h, h) for _ in range(N-len(row)))
        yield row


def _lift_input(client, src):
    basis = client._working(src)
    x = array(WORDS[client.residue_format])
    for row in _coefficients(src):
        x.extend(basis.op(COEFF_TO_NTT, row))
    return x


def _check_lift(client, src, dst, y):
    # Oracle for joint centering uses Python integers; the NTT convention is
    # shared with the client. No claim of meaningful decrypted lift slots.
    d = math.prod(src)
    h = d//2
    basis = client._working(dst)
    for i, row in enumerate(_coefficients(src)):
        centered = [(v+h) % d - h for v in row]
        coeff = basis.op(INTT, y[i*basis.size:(i+1)*basis.size])
        for j, q in enumerate(dst):
            assert coeff[j*N:(j+1)*N] == array(y.typecode, (v % q for v in centered)), (i, j)


def _check_slots(case, values, result):
    if case == 'relin':
        expected = [x*x for x in values]
    elif case == 'conjugate':
        expected = [x.conjugate() for x in values]
    else:
        factor = 1 if case == 'rotate' else 1/512
        expected = [x*factor for x in values[1:] + values[:1]]
    errors = [abs(x-y) for x, y in zip(result, expected, strict=True)]
    if not all(e < 1e-5 for e in errors):
        raise ValueError(f'{case}: nonfinite or excessive complex slot error')
    return max(errors)


def _check_files(narrow, wide):
    """Widen bounded blocks, including the unused rows of projected EVKs."""
    import numpy as np
    if not narrow.stat().st_size or narrow.stat().st_size % 4 or wide.stat().st_size != 2*narrow.stat().st_size:
        raise ValueError('wrong physical parameter sizes')
    with narrow.open('rb') as a, wide.open('rb') as b:
        while block := a.read(1 << 20):
            if not np.array_equal(np.frombuffer(block, '<u4'), np.frombuffer(b.read(2*len(block)), '<u8')):
                raise ValueError(f'parameter residues differ: {narrow} vs {wide}')


def _parameters(ctx, case, fmt, store, mounts):
    from hefra.stage1 import scale_bits
    data = json.loads((store/'manifest.json').read_bytes())
    width = array(WORDS[fmt]).itemsize
    assert data['word_bytes'] == width and data['context_id'] == ctx.context_id
    params = {}
    for rec in data['parameters']:
        scope, key, desc = rec['scope'], rec['key'], rec['descriptor']
        assert desc['residue_format'] == fmt and desc['context_id'] == ctx.context_id
        if scope == 'evk':
            limbs = len(ctx.working_prime_universe + ctx.ordered_P)
            assert desc['digit_ids'] == list(range(len(ctx.digit_partition)))
            size = 2*N*width*limbs*len(ctx.digit_partition)
            path = Path(mounts['evk', key])
        else:
            assert scope == 'pt'
            level = desc['level']
            limbs = len(ctx.basis_at_level[level])
            assert desc['scale_bits'] == scale_bits(ctx.divisor(level))
            size = N*width*limbs
            path = store/scope/(key+'.bin')
        assert desc['ordered_prime_ids'] == list(range(limbs))
        assert rec['byte_length'] == path.stat().st_size == size
        params[scope, desc['level']] = path
    assert len(params) == len(data['parameters'])
    assert sum(s == 'evk' for s, _ in params) == (case != 'mod_raise')
    assert sum(s == 'pt' for s, _ in params) == (3 if case.startswith('rescale') else 0)
    return params


def _cuda_sources(params, ranks, fmt):
    """Multi-GPU PTs use rank-major limb order, even before slab packing."""
    for (scope, _), path in params.items():
        if scope == 'evk' or ranks == 1:
            yield scope, path.stem
            continue
        stride = N * array(WORDS[fmt]).itemsize
        data = memoryview(path.read_bytes())
        h = sha256()
        for r in range(ranks):
            for start in range(r*stride, len(data), ranks*stride):
                h.update(data[start:start+stride])
        yield 'raw', h.hexdigest()


def _export(root, cache, target, a, record, ids, mounts, params, x, y):
    from hefra.stage2 import compile_stage2_cuda, _native_runtime as rt
    fmt = record['residue_format']
    folder = root/record['name']
    folder.mkdir()
    store = folder/'params'
    path = compile_stage2_cuda(a.root, folder/'model.hefra', hw_query=target, residue_format=fmt,
                               evk_content_ids=ids, param_store_dir=store, async_queues=True, encode_route='pt',
                               pack_slabs=False, cache_dir=cache/'cubins')
    # _read_plan calls hefra_bundle_verify, reads pinned sections and destroys
    # the handle. No session, driver query or device is needed on this host.
    image = path.read_bytes()
    meta, entries, ordinal, nargs, _ = rt._read_plan(rt._library(), image, fmt, 'cuda', rt.wire.features(fmt))
    res = meta['resources']
    ranks = res.get('logical_ranks', [0])
    assert meta['numerical_status'] == record['plan_numerical_status']
    assert nargs == len(ranks) + (len(ranks) == 1 and record['input_limbs'][0] != record['output_limbs'])
    assert sorted((e['scope'], e['content_id']) for e in entries) == sorted(_cuda_sources(params, len(ranks), fmt))
    if len(ranks) == 1:
        assert _parameters(a.context, record['case'], fmt, store, mounts).keys() == params.keys()
    if entries:
        row = publish_wire(root, path, store, mounts, fmt)
    else:
        # The lift has no PARAM_INDEX and hence no independent catalog.
        assert record['case'] == 'mod_raise' and not res.get('slot_bytes')
        roots = [int(res[k]) for k in ('arena_bytes', 'workspace_bytes', 'persistent_bytes')]
        row = dict(bundle=str(path.relative_to(root)), bundle_sha256=sha256(image).hexdigest(), mounts=[],
                   export_ordinal=ordinal, root_bytes=roots, ranks=len(ranks), logical_ranks=ranks,
                   output_spans=res.get('output_spans', []), target_sm=res['target_sm'],
                   transport={None: 0, 'host_staged': 1, 'p2p': 2}[res.get('transport')])
    assert row['export_ordinal'] == ordinal
    inp, cpu = folder/'input.bin', folder/'cpu.bin'
    inp.write_bytes(x)
    cpu.write_bytes(y)
    # Use M2's generic single-output wire shape. Both fields deliberately name
    # ONE CPU golden; this is not an independent oracle for encrypted results.
    golden = str(cpu.relative_to(root))
    return dict(row, **record, suite='mod_raise', reference='cpu', inputs=[str(inp.relative_to(root))],
                expected=golden, cpu_expected=golden, target=target.stem)


def _execute(work, cache, a, scheme, case, values, fmt, root, target):
    from hefra.stage1 import scale_from_bits
    from hefra.stage2 import compile_stage2_cpu, inspect_bundle, run_cpu_bundle
    m, ctx = a.manifest, a.context
    src, = m['interface']['inputs']
    dst, = m['interface']['outputs']
    work.mkdir()
    store = work/'params'
    with closing(CkksClient(ctx, fmt, seed=SEED)) as client:
        ids, mounts = client.provision_evks(m['evks'], cache/'evk', workers=1)
        path = compile_stage2_cpu(a.root, work/'model.hefra', residue_format=fmt, encode_route='pt',
                                  evk_content_ids=ids, param_store_dir=store)
        plan, = inspect_bundle(path)['plans'].values()
        # v1 has no approval record for feature-bearing plans, including u32.
        status = 'Proven Safe' if m['numerical_status'] == 'Verified' and WORDS[fmt] == 'Q' else 'Unknown'
        assert plan['vm_format'] == 'HVM1' and plan['metadata']['numerical_status'] == status
        params = _parameters(ctx, case, fmt, store, mounts)
        x = (_lift_input(client, src['basis']) if case == 'mod_raise' else
             client.encrypt(values, src['basis'], scale_from_bits(src['scale_bits']), nonce=NONCE))
        count = 2*N*len(dst['basis'])
        words, _, stats = run_cpu_bundle(path, x, bundle_sha256=sha256(path.read_bytes()).digest(),
                                         residue_format=fmt, mounts=mounts, allowlist=CPU_BUILTINS,
                                         output_words=count if len(x) != count else None, param_store_dir=store)
        assert stats.invocations_completed == 1 and stats.live_allocations == stats.validation_bytes_read == 0
        y = array(WORDS[fmt], words)
        del words
        assert x.typecode == y.typecode and len(x) == 2*N*len(src['basis']) and len(y) == count
        if case == 'mod_raise':
            _check_lift(client, src['basis'], dst['basis'], y)
            error = None
        else:
            result = client.decrypt(y, dst['basis'], scale_from_bits(dst['scale_bits']))
            error = _check_slots(case, values, result)
    record = dict(name=f'{scheme}_{case}_{fmt.split("_")[1]}', scheme=scheme, case=case, N=N,
                  context_id=ctx.context_id, stage1_digest=a.root_digest, security_profile=ctx.security_profile,
                  residue_format=fmt,
                  qp_bits=math.prod(ctx.working_prime_universe + ctx.ordered_P).bit_length(),
                  numerical_status=m['numerical_status'], conditional_status=m['conditional_status'],
                  plan_numerical_status=status,
                  input_limbs=[len(src['basis'])], output_limbs=len(dst['basis']),
                  input_scale_bits=src['scale_bits'], output_scale_bits=dst['scale_bits'],
                  input_sha256=sha256(x).hexdigest(), cpu_sha256=sha256(y).hexdigest(), max_abs_error=error,
                  evk_bytes=sum(p.stat().st_size for (s, _), p in params.items() if s == 'evk'),
                  pt_bytes=sum(p.stat().st_size for (s, _), p in params.items() if s == 'pt'))
    if root:
        record = _export(root, cache, target, a, record, ids, mounts, params, x, y)
    return record, x, y, params


def run_pair(work, cache, ctx, scheme, case, values, root=None, target=DEFAULT_CUDA_TARGET):
    a = compile_case(work/'model.s1', ctx, case)
    (left, x, y, narrow), (right, xx, yy, wide) = (
        _execute(work/fmt, cache, a, scheme, case, values, fmt, root, target) for fmt in WORDS)
    assert narrow.keys() == wide.keys()
    for key in narrow:
        _check_files(narrow[key], wide[key])
    assert array('Q', x) == xx and array('Q', y) == yy, (scheme, case, 'ciphertext residues differ')
    assert all(left[k] == right[k] for k in ('input_scale_bits', 'output_scale_bits', 'context_id', 'max_abs_error'))
    print(json.dumps(dict(scheme=scheme, case=case, input_words=len(x), output_words=len(y),
                          evk_words=left['evk_bytes']//4, pt_words=left['pt_bytes']//4,
                          input_scale_bits=left['input_scale_bits'], output_scale_bits=left['output_scale_bits'],
                          max_abs_error=left['max_abs_error'], cpu_equal=True, cuda_offline_verified=bool(root))), flush=True)
    return left, right


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--schemes', choices=SCHEMES, nargs='+', default=SCHEMES)
    parser.add_argument('--cases', choices=CASES, nargs='+', default=CASES)
    parser.add_argument('--export-dir', type=Path, help='empty destination for offline-verified CUDA bundles')
    parser.add_argument('--target', type=Path, help='CUDA device or mesh TOML (default: 1x_a800_pcie)')
    parser.add_argument('--cache-dir', type=Path, help='trusted local EVK and cubin cache')
    args = parser.parse_args(argv)
    if not __debug__:
        parser.error('checks require enabled assertions; do not use -O')
    if args.target and not args.export_dir:
        parser.error('--target requires --export-dir')
    if any(len(set(seq)) != len(seq) for seq in (args.schemes, args.cases)):
        parser.error('duplicate scheme or case')
    root = empty_export_dir(args.export_dir) if args.export_dir else None
    rng = Random(SLOT_SEED)
    values = [complex(rng.uniform(-.5, .5), rng.uniform(-.5, .5)) for _ in range(N//2)]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        cache = args.cache_dir.resolve() if args.cache_dir else Path(tmp)
        if root and cache.is_relative_to(root):
            parser.error('keep the compiler cache outside the export directory')
        for scheme in args.schemes:
            ctx = context(scheme)
            for case in args.cases:
                with tempfile.TemporaryDirectory(dir=tmp) as folder:
                    rows.extend(run_pair(Path(folder), cache, ctx, scheme, case, values, root,
                                         args.target or DEFAULT_CUDA_TARGET))
    if root:
        finish_pack(root, dict(version=1, cases=rows, seed=SEED, slot_seed=SLOT_SEED, nonce=NONCE))


if __name__ == '__main__':
    main()
