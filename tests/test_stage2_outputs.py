"""A return value is a complete ciphertext, not one view per device."""
import ctypes as ct
from hashlib import sha256
import json
import os
import shutil

import pytest

from oracle import ckks
from test_m0_golden import BUILTINS, U32, U64, _flatten
from test_stage1_native import SLOTS, _catalog, _evaluate

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def _example(root, dual=False, *, passthrough=False):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1.native import Profile, compile_stage1
    ctx, oracle = _catalog(dual)
    profile = Profile(bottom_scale=float(2**(58 if dual else 40)))

    @fhe_func(logN=3, input_bounds={'x': .5, 'y': .5})
    def model(x: fhe.Ciphertext, y: fhe.Ciphertext):
        if passthrough:
            return y, x, y
        early = x + y
        z = early * .25
        return early, z, x, z * .5, -y, early

    artifact = compile_stage1(model, root/'stage1', context=ctx, profile=profile)
    sk = ckks.keygen(oracle, 11)
    scale = ctx.ladder(profile.bottom_scale)[-1]
    inputs = [ckks.encrypt(slots, oracle.basis_at_level[-1], scale, sk, oracle, seed)
              for slots, seed in ((SLOTS, 12), (SLOTS[::-1], 13))]
    expected = tuple(_flatten(v.components) for v in _evaluate(artifact, inputs))
    return artifact, [_flatten(x.components) for x in inputs], expected


@pytest.mark.parametrize('dual,passthrough', [(False, False), (True, False), (False, True)])
def test_cpu_complete_results(tmp_path, monkeypatch, dual, passthrough):
    from hefra.stage2 import compile_stage2_cpu, inspect_bundle, run_cpu_bundle
    artifact, inputs, expected = _example(tmp_path, dual, passthrough=passthrough)
    if passthrough:
        monkeypatch.setattr('hefra.stage2.native.simplify_rns', lambda *_: None)
    fmt = U32 if dual else U64
    store = tmp_path/'store'
    path = compile_stage2_cpu(artifact, tmp_path/'results.hefra', residue_format=fmt, param_store_dir=store)
    plan, = inspect_bundle(path)['plans'].values()
    spans = plan['metadata']['resources']['output_spans']
    sizes = tuple(map(len, expected))
    assert [(s['rank'], int(s['byte_length'])) for s in spans] == [(0, n * (4 if dual else 8)) for n in sizes]
    if not passthrough:
        assert len(set(sizes)) == 3 and spans[0] == spans[-1]
    policy = dict(bundle_sha256=sha256(path.read_bytes()).digest(), residue_format=fmt, param_store_dir=store)
    for counts in (None, sizes):
        actual, host, stats = run_cpu_bundle(path, *inputs, output_words=counts, allowlist=BUILTINS, **policy)
        assert host is None and actual == expected
        assert 0 < stats.execution_ns < stats.end_to_end_ns == stats.invocation_wall_ns
        assert stats.live_allocations == stats.validation_bytes_read == 0
        assert stats.invocations_completed == 1
        actual[0][0] ^= 1
        assert actual[-1] == expected[-1]  # repeated return is independently owned
    with pytest.raises(ValueError, match='output_words'):
        run_cpu_bundle(path, *inputs, output_words=sizes[:-1], allowlist=BUILTINS, **policy)
    with pytest.raises(RuntimeError, match='unauthorized'):
        run_cpu_bundle(path, *inputs, allowlist=tuple(op for op in BUILTINS if op != 'hal.download_results'), **policy)


def _repack(path, change_section, transform):
    from hefra._native.ffi import serialize_sections
    from hefra.stage2 import inspect_bundle
    from hefra.stage2._inspect import HEADER, TOC_ENTRY
    data = path.read_bytes()
    rows = inspect_bundle(path)['toc']
    sections = []
    for row in rows:
        payload = data[row['offset']:row['offset']+row['length']]
        if row['kind'] == change_section:
            payload = transform(payload)
        kind, *_ = TOC_ENTRY.unpack_from(data, HEADER.unpack_from(data)[4]+TOC_ENTRY.size*len(sections))
        sections.append((kind, row['id'], payload))
    return serialize_sections(sections)


def test_output_plan_rejects_bad_spans_and_mismatched_views(tmp_path):
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    from hefra.stage2._native_wire import canonical_json
    artifact, inputs, expected = _example(tmp_path, passthrough=True)
    path = compile_stage2_cpu(artifact, tmp_path/'results.hefra')

    def repack(update):
        def rewrite(payload):
            plan = json.loads(payload)
            update(plan['resources']['output_spans'])
            return canonical_json(plan)
        return _repack(path, 'PLAN_META', rewrite)

    for bad in (dict(rank=1), dict(offset='1'), dict(offset=str(2**64 - 8)), dict(byte_length='0')):
        with pytest.raises(RuntimeError):
            repack(lambda spans: spans[0].update(bad))
    with pytest.raises(RuntimeError):
        repack(lambda spans: spans.clear())
    with pytest.raises(RuntimeError):
        repack(lambda spans: spans.extend([spans[0]] * 62))  # 65 outputs
    with pytest.raises(RuntimeError):
        repack(lambda spans: spans[0].update(rank=0, offset=str(int(spans[1]['offset'])+8)))
    image = repack(lambda spans: spans[1].update(byte_length=str(len(expected[1])*8 - 8)))
    path.write_bytes(image)
    with pytest.raises(RuntimeError, match='result view'):
        run_cpu_bundle(path, *inputs, bundle_sha256=sha256(image).digest(), residue_format=U64, allowlist=BUILTINS)


def test_wrong_return_order_quarantines_without_publishing(tmp_path):
    from hefra.stage2 import _native_runtime as rt, compile_stage2_cpu
    artifact, inputs, _ = _example(tmp_path, passthrough=True)
    path = compile_stage2_cpu(artifact, tmp_path/'results.hefra')

    def swap(code):
        # All three views have the same type and length. This RETURN is valid
        # VM code, but it no longer agrees with the ordered download contract.
        assert code[-4] == 16 and code[-3] != code[-2]
        return code[:-3] + bytes((code[-2], code[-3], code[-1]))

    data = _repack(path, 'VM_CODE', swap)
    lib = rt._library()
    args, outputs = (rt._Handle * 2)(), (rt._Handle * 3)()
    with rt._session(lib, data, rt._options(sha256(data).digest(), BUILTINS)) as session:
        try:
            for i, words in enumerate(inputs):
                view = rt._View()
                args[i] = lib.hefra_vm_alloc_host_view(rt._RESIDUES[U64][0], 1, ct.byref(rt._I64(len(words))), ct.byref(view))
                assert args[i]
            call = rt._Args(ref_args=args, num_ref_args=2, ref_rets=outputs, num_ref_rets=3)
            with pytest.raises(RuntimeError, match='out of order'):
                rt._check(lib.hefra_session_invoke(session, 0, ct.byref(call)), 'invoke')
            assert not any(outputs)
            snapshot = rt._inspect(lib, session)
            assert snapshot.quarantined and not snapshot.invocations_completed
            assert 0 < snapshot.execution_ns < snapshot.end_to_end_ns
            rt._check(lib.hefra_session_close(session), 'close')
            assert not rt._inspect(lib, session).live_allocations
        finally:
            for ref in (*args, *outputs):
                if ref:
                    lib.hefra_vm_ref_release(ref)


def test_bounded_output_signature(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1.native import Profile, compile_stage1
    from hefra.stage2 import compile_stage2_cpu, run_cpu_bundle
    ctx, _ = _catalog(False)

    @fhe_func(logN=3, input_bounds={'x': .5})
    def repeat(x: fhe.Ciphertext):
        return (x,) * 64

    artifact = compile_stage1(repeat, tmp_path/'repeat', context=ctx, profile=Profile(bottom_scale=2.**40))
    path = compile_stage2_cpu(artifact, tmp_path/'repeat.hefra')
    x = list(range(2*ctx.N*len(ctx.basis_at_level[-1])))
    results, _, _ = run_cpu_bundle(path, x, bundle_sha256=sha256(path.read_bytes()).digest(),
                                    residue_format=U64, allowlist=BUILTINS)
    assert results == (x,) * 64 and len({id(y) for y in results}) == 64
    with pytest.raises(ValueError, match='register bank'):
        compile_stage2_cpu(artifact, tmp_path/'too-many.hefra', include_host_summary=True)
    assert not (tmp_path/'too-many.hefra').exists()


@pytest.mark.skipif(not shutil.which(os.environ.get('HEFRA_NVCC', 'nvcc')), reason='needs offline nvcc')
@pytest.mark.parametrize('ranks,async_queues', [(1, False), (1, True), (3, True)])
def test_cuda_complete_results(tmp_path, ranks, async_queues):
    from hefra.stage2 import compile_stage2_cuda, inspect_bundle
    from test_stage2_multigpu import _mesh
    from test_stage2_cuda import TARGET, _vm_functions
    artifact, inputs, expected = _example(tmp_path)
    target = TARGET[80] if ranks == 1 else _mesh(ranks, 'p2p')
    path = compile_stage2_cuda(artifact, tmp_path/'results.hefra', hw_query=target, async_queues=async_queues,
                               fuse_pointwise_nvptx=False, ir_dump_dir=tmp_path/'ir')
    data, report = path.read_bytes(), inspect_bundle(path)
    plan, = report['plans'].values()
    meta = plan['metadata']
    spans = meta['resources']['output_spans']
    assert [(s['rank'], int(s['byte_length'])) for s in spans] == [(i % ranks, len(x)*8) for i, x in enumerate(expected)]
    sections = {r['id']: data[r['offset']:r['offset']+r['length']] for r in report['toc']}
    funcs, _ = _vm_functions(sections[meta['vm_code_id']])
    export, = (f for f in funcs if f[0])
    assert export[1] == (0, ranks*len(inputs), 0, len(expected))
    imports = sections[meta['imports_id']]
    assert imports.count(b'hal.download_results') == 1 and b'download_like' not in imports
    if ranks > 1:
        assert 'gather_limbs' in (tmp_path/'ir/scheduled.stream.mlir').read_text()
        assert 'gather_limbs' in (tmp_path/'ir/scheduled.hal.mlir').read_text()
        assert plan['collective_groups'] >= 2 * (len(expected)-1)
