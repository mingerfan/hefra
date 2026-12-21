"""RNS simplification must preserve the original artifact's integer ciphertext."""
from hashlib import sha256
import os
import shutil
import subprocess
import sys

import pytest

from oracle import ckks
from test_m0_golden import BUILTINS, U64, _evk_blob, _flatten
from test_stage1_native import SLOTS, _catalog, _evaluate
from test_stage2_parameter_identity import _collision

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def test_stage2_ssa_view_lifetimes():
    # A normal allocator can mask freed wrappers for many consecutive compilations.
    # Exercise both views used to build a Stream entry, without risking the pytest process.
    script = '''
from hefra.mlir import create_context, ir
from hefra.stage2._native_mlir import _op
from hefra.stage2._native_stream import _function

with create_context(), ir.Location.unknown():
    module = ir.Module.create()
    types = [ir.IntegerType.get_signless(w) for w in (32, 64)]
    with ir.InsertionPoint(module.body):
        fn = _function('pair', types, types)
    block = ir.Block.create_at_start(fn.regions[0], types)
    with ir.InsertionPoint(block):
        pair = _op('builtin.unrealized_conversion_cast', block.arguments, types)
        ret = _op('func.return', pair.results)
    assert module.operation.verify()
    assert tuple(pair.operands) == tuple(block.arguments)
    assert tuple(ret.operands) == tuple(pair.results)
'''
    subprocess.run([sys.executable, '-X', 'faulthandler', '-c', script], check=True,
                   env=dict(os.environ, PYTHONMALLOC='debug'))


def _run(root, artifact, words, expected, *, route='auto', ids=None, mounts=None):
    from hefra.stage2 import compile_stage2_cpu, inspect_bundle, run_cpu_bundle
    store = root/'params'
    path = compile_stage2_cpu(artifact, root/'model.hefra', param_store_dir=store, encode_route=route,
                              evk_content_ids=ids)
    plan, = inspect_bundle(path)['plans'].values()
    out, _, stats = run_cpu_bundle(path, words, bundle_sha256=sha256(path.read_bytes()).digest(),
                                   allowlist=BUILTINS, residue_format=U64,
                                   output_words=None if len(words) == len(expected) else len(expected),
                                   param_store_dir=store, mounts=mounts)
    assert out == expected
    assert stats.validation_bytes_read == stats.live_allocations == 0
    assert stats.dispatch_submissions == plan['dispatch_sites']
    return plan, stats


@pytest.mark.parametrize('route,value,loads', [('auto', 0., 0), ('raw', 0., 0), ('auto', 1.e-16, 0),
                                               ('pt', 1.e-16, 0), ('coeff', 1.e-16, 0), ('raw', 1.e-16, 1)])
def test_zero_product_is_a_complete_ciphertext(tmp_path, route, value, loads):
    # The same compact bytes are encoded at S and 2*S. An explicit raw
    # route sees no offline quantization and must keep the nonzero source.
    args = _collision(tmp_path, value, value)
    assert not any(args[-1])
    plan, stats = _run(tmp_path, *args, route=route)
    assert stats.parameter_loads == loads
    if not loads:
        assert plan['param_index'] is None and not list((tmp_path/'params').glob('*/*.bin'))
        assert stats.dispatch_submissions <= 4  # unpack, zero, basis projection, pack


def test_zero_descriptors_do_not_need_the_optimizer(tmp_path, monkeypatch):
    from hefra.stage2 import native
    monkeypatch.setattr(native, 'simplify_rns', lambda module, planner: None)
    plan, stats = _run(tmp_path, *_collision(tmp_path, 1.e-16, 1.e-16))
    a, b = plan['param_index']['entries']
    assert a['scope'] == b['scope'] == 'pt' and a['scale_bits'] != b['scale_bits']
    assert a['content_id'] == b['content_id'] == sha256(bytes(int(a['byte_length']))).hexdigest()
    assert stats.parameter_loads == 2


def test_rounding_is_per_encode_not_a_float_threshold(tmp_path):
    from hefra.stage1.native import Profile
    ctx, _ = _catalog()
    scale = ctx.ladder(Profile().bottom_scale)[-1]
    # One integer coefficient rounds to 0 at S and to 1 at 2*S.
    value = .375 / scale
    args = _collision(tmp_path, value, value)
    assert any(args[-1])
    plan, stats = _run(tmp_path, *args)
    p, = plan['param_index']['entries']
    assert p['scope'] == 'pt' and stats.parameter_loads == 1


@pytest.mark.parametrize('case', ['rotate', 'add_sub', 'zero_minus', 'relin'])
def test_zero_algebra_drops_dead_keys(tmp_path, case):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1.native import Profile, compile_stage1
    ctx, oracle = _catalog()

    @fhe_func(logN=3, input_bounds={'x': .5})
    def graph(x: fhe.Ciphertext):
        zero = x - x
        if case == 'rotate':
            return fhe.rotate(zero, 1)
        if case == 'add_sub':
            return (zero + x + zero) - zero
        if case == 'zero_minus':
            return zero - x
        return zero * x

    artifact = compile_stage1(graph, tmp_path/'model.s1', context=ctx)
    sk = ckks.keygen(oracle, 17)
    x = ckks.encrypt(SLOTS, oracle.basis_at_level[-1], ctx.ladder(Profile().bottom_scale)[-1], sk, oracle, 23)
    evks = {'ks0.rot.5': ckks.evk_gen_rot(1, sk, oracle, 37), 'ks0.relin': ckks.evk_gen_relin(sk, oracle, 43)}
    expected, = _evaluate(artifact, [x], evks)
    # Only the original integer Oracle gets a key; the compiler and Runtime
    # must not require a digest, key file or slot for a dead KeySwitch.
    plan, stats = _run(tmp_path, artifact, _flatten(x.components), _flatten(expected.components))
    assert plan['param_index'] is None and stats.parameter_loads == 0
    assert stats.dispatch_submissions <= 4


def test_repeated_rotation_and_product_share_work(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.mlir import selected_components
    from hefra.stage1.native import Profile, compile_stage1
    if 'cse' not in selected_components()['passes']:
        pytest.skip('optional upstream CSE pass not selected')
    ctx, oracle = _catalog()
    sk = ckks.keygen(oracle, 17)
    x = ckks.encrypt(SLOTS, oracle.basis_at_level[-1], ctx.ladder(Profile().bottom_scale)[-1], sk, oracle, 23)
    key = ckks.evk_gen_rot(1, sk, oracle, 37)
    data = _evk_blob(key, U64)
    digest = sha256(data).hexdigest()
    blob = tmp_path/'rot.bin'
    blob.write_bytes(data)
    counts = []
    for duplicate in (False, True):
        @fhe_func(logN=3, input_bounds={'x': .5})
        def graph(x: fhe.Ciphertext):
            y = fhe.rotate(x, 1) * .25
            return y + (fhe.rotate(x, 1) * .25 if duplicate else y)

        root = tmp_path/str(duplicate)
        artifact = compile_stage1(graph, root/'model.s1', context=ctx)
        expected, = _evaluate(artifact, [x], {'ks0.rot.5': key})
        _, stats = _run(root, artifact, _flatten(x.components), _flatten(expected.components),
                        ids={'ks0.rot.5': digest}, mounts={('evk', digest): blob})
        counts.append(stats.dispatch_submissions)
    assert counts[0] == counts[1]


@pytest.mark.skipif(not shutil.which(os.environ.get('HEFRA_NVCC', 'nvcc')), reason='needs offline nvcc')
@pytest.mark.parametrize('async_queues', [False, True])
def test_cuda_zero_no_parameter_slots(tmp_path, async_queues):
    from hefra.stage2 import compile_stage2_cuda, inspect_bundle
    from test_m1_gpu_golden import TARGET
    artifact, *_ = _collision(tmp_path, 1.e-16, 1.e-16)
    path = compile_stage2_cuda(artifact, tmp_path/'cuda.hefra', hw_query=TARGET[80], async_queues=async_queues,
                               pack_slabs=async_queues, fuse_pointwise_nvptx=False)
    plan, = inspect_bundle(path)['plans'].values()
    assert plan['param_index'] is None and not plan['metadata']['resources'].get('slot_bytes')
