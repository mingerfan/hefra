"""6a: isolate the native Q43/P11 first C2S layer, excluding its real rescale.

A = chain, B = direct babies with decomposition CSE suppressed, C = stock
Stage 2 on the very same direct-baby artifact as B. Research fixtures only.
"""
import argparse
from array import array
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import tempfile
from time import perf_counter
from types import FunctionType

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks._ckks_client import CkksClient
from benchmarks._single_track_driver import CPU_BUILTINS, empty_export_dir, finish_pack, publish_wire
from benchmarks.ckks_bootstrap import q34, q34_trace, wide

N, STRIDE = 65536, 1024
BUDGET = 2 << 30
U32 = 'canonical_u32_le'
TOLERANCE = 1e-6


@dataclass
class Fixture:
    row: dict
    x: array
    y: array
    rescaled: array
    ids: dict
    mounts: dict
    files: dict


def reference(x):
    """Unmerged inverse butterflies; no diagonal builder, BSGS or rotations."""
    x = x.copy()
    for j in reversed(range(5)):
        h = STRIDE << j
        w = np.exp(-1j * np.pi/(4*h) * np.array([pow(5, i, 8*h) for i in range(h)]))
        blocks = x.reshape(-1, 2*h)
        a, b = blocks[:, :h].copy(), blocks[:, h:].copy()
        blocks[:, :h], blocks[:, h:] = a + b, (a-b)*w
    return x


def _block(module):
    return module.body.operations[0].regions[0].blocks[0]


def _slice(ctx, mode):
    """Take PT arguments, order, pre-rotations and all RN64 types from the actual template."""
    from hefra.mlir import dialect_module, ir
    from hefra.stage1 import Profile
    from hefra.stage1._native_mlir import info
    from hefra.stage1._native_s2c_first import S2CFirst
    from hefra.stage1._native_sse import SparseLift
    # Same private schedule as BootstrapContract.internal_profile. The extracted
    # model below has its own fixed exit and does not need widened drift.
    port = dict(kind='fhe.ct', level=3, keyset='ks0', ctx='ctx0', ncomp=2, scale=2.**40)
    template, literals = S2CFirst(1., 32, 17).build(
        ctx, Profile(bottom_scale=2.**84, drift_band=44.), port, 21, SparseLift(32))
    old = _block(template)
    _, top = (a for a in old.arguments if info(a.type)['kind'] == 'fhe.ct')
    pts = [a for a in old.arguments if info(a.type)['kind'] == 'fhe.pt']
    table = dict(zip(pts, literals, strict=True))
    ops = [v.operation for v in old.operations if v.operation.name.startswith('fhe.') and
           info(v.operands[0].type)['level'] == 39]
    *layer, tail = ops
    assert tail.name == 'fhe.rescale_next' and layer[-1].result == tail.operands[0]
    assert Counter(o.name for o in layer) == {'fhe.rotate': 10, 'fhe.mul_plain': 32, 'fhe.add': 31}
    assert [int(o.attributes['step']) for o in layer if o.name == 'fhe.rotate'] == [STRIDE]*7 + [8*STRIDE]*3
    assert all(o.name == 'fhe.rotate' and o.operands[0] == (layer[i-1].result if i else top)
               for i, o in enumerate(layer[:7]))
    inputs = [top] + [o.operands[1] for o in layer if o.name == 'fhe.mul_plain']
    assert len(set(inputs)) == 33
    if mode == 'tail':
        layer, inputs = [tail], [tail.operands[0]]
    module = ir.Module.create()
    module.operation.attributes['fhe.crypto_context'] = template.operation.attributes['fhe.crypto_context']
    func = dialect_module('func')
    with ir.InsertionPoint(module.body):
        block = func.FuncOp('c2s_layer0', ([v.type for v in inputs], [layer[-1].result.type])).add_entry_block()
    values = dict(zip(inputs, block.arguments, strict=True))
    with ir.InsertionPoint(block):
        for i, op in enumerate(layer):
            args = [values[v] for v in op.operands]
            attrs = dict(op.attributes.items())
            if mode == 'direct' and i < 7:
                args = [values[top]]
                attrs['step'] = ir.IntegerAttr.get(attrs['step'].type, (i+1)*STRIDE)
            values[op.result] = ir.Operation.create(op.name, operands=args, results=[op.result.type],
                                                     attributes=attrs).result
        func.ReturnOp([values[layer[-1].result]])
    assert module.operation.verify()
    return module, [table[v] for v in inputs[1:]]


def artifact(root, ctx, mode):
    from hefra.cache import ContentStore
    from hefra.mlir import create_context, ir
    from hefra.stage1 import Profile, serialize_stage1_artifact
    from hefra.stage1.native import convert_fhe_to_rns, verify_fhe_crypto_contract, plan_keyswitches, DEFAULT_CUSTOM_CALLS
    from hefra.stage1._native_s2c_first import bind_constants
    with create_context(), ir.Location.unknown():
        module, literals = _slice(ctx, mode)
        profile = Profile(bottom_scale=2.**67)
        ks = plan_keyswitches(module, ctx, DEFAULT_CUSTOM_CALLS, None, profile)
        # The tail is tested only on a region output meeting the sample gate,
        # not under a fresh-ciphertext input error assumption.
        bound = (dict(max_abs_bound=32., error=TOLERANCE) if mode == 'tail' else
                 dict(max_abs_bound=1., error=profile.E_init))
        analysis = verify_fhe_crypto_contract(module, ctx, profile, input_bounds={0: bound}, keyswitches=ks)
        convert_fhe_to_rns(module, ctx, profile=profile, keyswitches=ks)
        fn = module.body.operations[0]
        block = _block(module)
        staged = ContentStore(root.parent/'pt-stage')
        if literals:
            with ir.InsertionPoint.at_block_begin(block):
                bind_constants(list(block.arguments)[1:], literals, ctx, staged)
            for i in range(len(literals), 0, -1):
                block.erase_argument(i)
            fn.attributes['function_type'] = ir.TypeAttr.get(ir.FunctionType.get(
                [block.arguments[0].type], [block.operations[-1].operands[0].type]))
        assert module.operation.verify()
        # This is NOT a verified bootstrap. The public test vector is fresh;
        # numeric analysis of generic PT ports does not certify actual payloads.
        analysis = replace(analysis, conclusion='Unknown', conditional_conclusion='Unknown',
                           diagnostic='%x: isolated research layer precision not certified')
        return serialize_stage1_artifact(module, root, context=ctx, profile=profile, analysis=analysis,
                                         raw_sources={}, staged_pt=staged, input_names=['x'], recipes=[],
                                         input_records=[bound],
                                         custom_contracts=[], keyswitches=ks, evk_storage='compact', allow_research=True)


def _counts(module):
    assert module.operation.verify()
    return Counter(v.operation.name.removeprefix('rns.') for v in _block(module).operations)


def _compile(case, a, bundle, **options):
    """B only: make each c1 INTT distinct for exactly the duration of RNS CSE.

    Use a private function namespace, not a process-wide monkeypatch. Keep
    verification, pack/unpack CSE, zero folding, fusion and scheduling intact.
    No marker in .s1, downstream IR or the wire. Fail if the control stops working.
    """
    from hefra.mlir import ir
    from hefra.stage2 import native
    compile_fn = native.compile_stage2
    if case == 'B':
        def no_hoist(module, params):
            mark = 'bench_ckks_bootstrap.no_hoist'
            sources = {v.operands[0].owner for v in _block(module).operations if v.operation.name == 'rns.mod_up'}
            assert len(sources) == 10 and all(o.name == 'rns.intt' for o in sources)
            for i, op in enumerate(sources):
                op.attributes[mark] = ir.StringAttr.get(str(i))
            native.simplify_rns(module, params)
            for v in _block(module).operations:
                if mark in v.operation.attributes:
                    del v.operation.attributes[mark]
            assert _counts(module)['mod_up'] == 40

        isolated = FunctionType(compile_fn.__code__, dict(compile_fn.__globals__, simplify_rns=no_hoist))
        isolated.__kwdefaults__ = compile_fn.__kwdefaults__
        compile_fn = isolated
    dump = bundle.parent/'ir'
    start = perf_counter()
    compile_fn(a.root, bundle, allow_research=True, ir_dump_dir=dump, **options)
    elapsed = perf_counter()-start
    flow = (dump/'logical.flow.mlir').read_text()
    counts = {op: flow.count('rns.'+op+' ') for op in ('mod_up', 'mod_down', 'ntt', 'intt')}
    up = 16 if case == 'C' else 40
    assert counts == dict(mod_up=up, mod_down=20, ntt=up+20, intt=up//4+20), counts
    return counts, elapsed


def _cpu(work, cache, case, a, fmt, x, tail, ideal):
    from hefra.stage1 import scale_from_bits, scale_bits
    from hefra.stage2 import run_cpu_bundle
    work.mkdir(parents=True)
    ctx, m = a.context, a.manifest
    src, = m['interface']['inputs']
    dst, = m['interface']['outputs']
    assert tuple(src['basis']) == tuple(dst['basis']) == wide.Q43
    assert dst == tail[1]
    assert m['numerical_status'] == m['conditional_status'] == 'Unknown'
    assert not (m['imports'] or m['raw_blobs'] or m['research'])
    assert len(m['pt_blobs']) == 32 and len(m['evks']) == 10
    width = array(wide.WORDS[fmt]).itemsize
    store = work/'params'
    bundle = work/'model.hefra'
    with closing(CkksClient(ctx, fmt, seed=wide.SEED)) as client:
        cipher = client.encrypt(x, src['basis'], scale_from_bits(src['scale_bits']), nonce=wide.NONCE)
        start = perf_counter()
        ids, mounts = client.provision_evks(m['evks'], cache/'evk', workers=1)
        provision = perf_counter()-start
        assert len(ids) == (2 if case == 'A' else 8)
        counts, elapsed = _compile(case, a, bundle, backend='cpu', residue_format=fmt,
                                   param_store_dir=store, evk_content_ids=ids)
        words, _, counters = run_cpu_bundle(bundle, cipher, bundle_sha256=sha256(bundle.read_bytes()).digest(),
                                            allowlist=CPU_BUILTINS, residue_format=fmt, mounts=mounts,
                                            param_store_dir=store, allow_research=True)
        assert counters.invocations_completed == 1 and counters.live_allocations == counters.validation_bytes_read == 0
        y = array(cipher.typecode, words)
        del words
        decoded = client.decrypt(y, dst['basis'], scale_from_bits(dst['scale_bits']))
        error = abs(ideal-decoded)
        assert error.shape == (N//2,) and np.max(error) < TOLERANCE
        # A separate real RNS rescale on the actual region output. Not timed.
        path, _, out = tail
        assert tuple(out['basis']) == wide.Q43[:-1] and out['scale_bits'] == scale_bits(2.**67)
        z, _, stats = run_cpu_bundle(path, y, bundle_sha256=sha256(path.read_bytes()).digest(),
                                     residue_format=fmt, allowlist=CPU_BUILTINS, output_words=2*N*42,
                                     allow_research=True)
        assert stats.invocations_completed == 1 and stats.live_allocations == stats.validation_bytes_read == 0
        z = array(y.typecode, z)
        after = abs(ideal-client.decrypt(z, out['basis'], scale_from_bits(out['scale_bits'])))
        assert np.max(after) < TOLERANCE
    files = {name: Path(mounts['evk', key]) for name, key in ids.items()}
    pt = [p for p in json.loads((store/'manifest.json').read_bytes())['parameters'] if p['scope'] == 'pt']
    assert len(pt) == 32
    for i, p in enumerate(pt):
        assert p['descriptor']['scale_bits'] == scale_bits(ctx.divisor(39) * 2.**67 / scale_from_bits(src['scale_bits']))
        files[i] = store/'pt'/(p['key']+'.bin')
    evk_bytes = sum(Path(p).stat().st_size for p in mounts.values())
    pt_bytes = sum(p['byte_length'] for p in pt)
    assert (evk_bytes, pt_bytes) == (len(ids)*2*4*54*N*width, 32*43*N*width)
    row = dict(case=case, N=N, context_id=ctx.context_id, residue_format=fmt, stage1_digest=a.root_digest,
               numerical_status=m['numerical_status'], conditional_status=m['conditional_status'],
               input_limbs=[43], output_limbs=[43], input_scale_bits=src['scale_bits'],
               output_scale_bits=dst['scale_bits'], pt_scale_bits=pt[0]['descriptor']['scale_bits'],
               tail_scale_bits=out['scale_bits'], evk_bytes=evk_bytes, pt_bytes=pt_bytes, keys=len(ids),
               switches=10, stage1_ops=_counts(a.module), flow_ops=counts, provision_s=provision,
               cpu_compile_s=elapsed, cpu_call_ms=counters.invocation_wall_ns/1e6,
               input_sha256=sha256(cipher).hexdigest(), cpu_sha256=sha256(y).hexdigest(),
               tail_sha256=sha256(z).hexdigest(), max_abs_error=float(error.max()),
               rms=float(np.sqrt(np.mean(error**2))), tail_max_abs_error=float(after.max()))
    assert row['stage1_ops']['mod_up'] == 40 and not row['stage1_ops']['rescale_last']
    print(json.dumps(row, allow_nan=False), flush=True)
    return Fixture(row, cipher, y, z, ids, mounts, files)


def _export(root, work, cache, target, a, fixture):
    row = fixture.row
    case, name = row['case'], row['case']+'_'+target.stem
    folder = work/name
    folder.mkdir()
    bundle, store = folder/'model.hefra', folder/'params'
    counts, elapsed = _compile(case, a, bundle, backend='cuda', hw_query=target, residue_format=U32,
                               evk_content_ids=fixture.ids, param_store_dir=store, cache_dir=cache/'cubins',
                               async_queues=True, parameter_residency='resident', parameter_budget_bytes=BUDGET)
    assert counts == row['flow_ops']
    # Decode actual HVM1 dispatch ranges, HDS1 bindings and versioned buffer
    # dependencies. The bootstrap trace reader defaults to a Q6 public input.
    plan = q34_trace._resident_plan(bundle, 43)
    plan = replace(plan, source=(*plan.source[:2], 2*43*N*4))
    edges, _ = q34_trace._ssa(plan, top=43, aux=11)
    launches = Counter(s.op for s in plan.sites.values())
    assert launches['mod_up'] == counts['mod_up'] and launches['mod_down'] == 20
    assert launches['ntt_rows'] == launches['ntt_cols'] == counts['ntt']
    assert launches['intt_rows'] == launches['intt_cols'] == counts['intt']
    assert launches['key_switch_inner'] == 40 and launches['automorphism_ntt'] == 20
    assert not any(k.startswith('rescale') for k in launches)
    consumers = Counter(edges[i][0] for i, s in plan.sites.items() if s.op == 'key_switch_inner')
    assert Counter(consumers.values()) == ({1: 12, 7: 4} if case == 'C' else {1: 40})
    wire = publish_wire(root, bundle, store, fixture.mounts, U32, case_dir=root/name)
    assert wire['ranks'] == 1 and wire['target_sm'] in (70, 80)
    for label, data in [('input', fixture.x), ('cpu', fixture.y)]:
        (root/name/(label+'.bin')).write_bytes(data)
    return dict(wire, **row, name=name, suite='c2s_layer0', target=target.stem, cuda_compile_s=elapsed,
                hds_launches=launches, digit_fanout=Counter(consumers.values()), parameter_residency='resident',
                placement=dict(parameter_residency='resident', parameter_budget_bytes=BUDGET))


def main():
    from hefra.stage2 import compile_stage2_cpu
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-dir', type=Path)
    parser.add_argument('--targets', type=Path, nargs='+', default=[])
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--report-json', type=Path)
    args = parser.parse_args()
    if (not __debug__ or bool(args.export_dir) != bool(args.targets) or
            len({t.stem for t in args.targets}) != len(args.targets)):
        parser.error('enable assertions and supply --export-dir together with unique --targets')
    root = empty_export_dir(args.export_dir) if args.export_dir else None
    ctx = wide.context('q43p11')
    x = q34.samples(wide.SLOT_SEED)
    ideal = reference(x)
    rows, exports, times = [], [], {}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        cache = args.cache_dir.resolve() if args.cache_dir else work/'cache'
        if root and cache.is_relative_to(root):
            parser.error('keep cache outside export')
        tails = {}
        tail = artifact(work/'tail.s1', ctx, 'tail')
        assert _counts(tail.module)['rescale_last'] == 2
        for fmt in wide.WORDS:
            path = compile_stage2_cpu(tail.root, work/(fmt+'.hefra'), residue_format=fmt, allow_research=True)
            tail_io = tail.manifest['interface']
            tails[fmt] = path, tail_io['inputs'][0], tail_io['outputs'][0]
        direct = None
        for case in 'ABC':
            if case != 'C':
                start = perf_counter()
                a = artifact(work/(case+'.s1'), ctx, 'chain' if case == 'A' else 'direct')
                times[case] = perf_counter()-start
            with tempfile.TemporaryDirectory(dir=work) as folder:
                left, right = (_cpu(Path(folder)/fmt, cache, case, a, fmt, x, tails[fmt], ideal) for fmt in wide.WORDS)
                assert array('Q', left.x) == right.x and array('Q', left.y) == right.y
                assert array('Q', left.rescaled) == right.rescaled
                assert left.files.keys() == right.files.keys()
                for key, path in left.files.items():
                    wide._check_files(path, right.files[key])
                for key in ('input_scale_bits', 'pt_scale_bits', 'output_scale_bits', 'tail_scale_bits',
                            'max_abs_error', 'rms', 'tail_max_abs_error'):
                    assert left.row[key] == right.row[key]
                if case == 'A':
                    common = left.x, left.ids, [left.files[i].stem for i in range(32)]
                else:
                    cipher, base_keys, pts = common
                    assert cipher == left.x and base_keys.items() <= left.ids.items()
                    assert pts == [left.files[i].stem for i in range(32)]
                    if case == 'B':
                        direct = left.y, left.rescaled, left.ids
                    else:
                        assert direct == (left.y, left.rescaled, left.ids)
                rows.extend((left.row, right.row))
                for target in args.targets:
                    exports.append(_export(root, Path(folder), cache, target, a, left))
                del left, right
        assert len({r['stage1_digest'] for r in rows}) == 2
    if root:
        finish_pack(root, dict(version=1, cases=exports))
        for name in ('placement.py', 'verify_c2s_layer0.py'):
            shutil.copyfile(Path(__file__).with_name(name), root/name)
    if args.report_json:
        gpu = [{k: e[k] for k in ('name', 'bundle_sha256', 'target_sm', 'cuda_compile_s', 'hds_launches',
                                   'digit_fanout', 'root_bytes')} for e in exports]
        args.report_json.write_text(json.dumps(dict(stage1_s=times, cpu=rows, cuda=gpu), indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
