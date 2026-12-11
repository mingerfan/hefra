"""Hooks for outside planners (Arthas): value names, batch placement, kernel overrides, Stage 2 passes, slot list.

Selection tests run without the native build. HEFRA_TEST_NATIVE=1 with nvcc
(or HEFRA_NVCC) compiles real bundles; nothing here needs a CUDA driver.
"""
import json
import os
import shutil

import pytest

from hefra.hw import HwQuery, load_query
from oracle.crypto_context import CryptoContext as OracleContext
from test_m0_golden import U32, U64, _catalog
from test_stage2_cuda import TARGET
from test_stage2_multigpu import _mesh

NATIVE = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
OFFLINE = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1' or
                             not shutil.which(os.environ.get('HEFRA_NVCC', 'nvcc')),
                             reason='requires HEFRA_TEST_NATIVE=1 and real offline nvcc')
VALUES = {'x': {'role': 'input'}, 'v0': {'role': 'value'}, 'out0': {'role': 'output'}}
BATCH = 'domain = "gpu_mesh"\nkind = "shard"\naxis = "batch"\n'


@pytest.fixture
def select(monkeypatch):
    from hefra.stage2._native_hw import select_target
    monkeypatch.setattr(HwQuery, 'to_native', lambda self: self)
    ctx = OracleContext(*_catalog(U32))
    return lambda query, **kw: select_target(query, ctx, 4, **kw)


def _query(tmp_path, ranks, placement):
    path = tmp_path / 'placement.toml'
    path.write_text('schema_version = 1\n' + placement)
    return load_query(_mesh(ranks, 'p2p'), placement_path=path)


def test_unknown_placement_key_is_rejected(select, tmp_path):
    query = _query(tmp_path, 2, '[placements.y]\ndevice = "gpu0"\n')
    with pytest.raises(ValueError, match='unknown value'):
        select(query, values=VALUES, device='gpu0')
    # Without value names (older callers) the key is not resolved, as before.
    assert select(query, device='gpu0').device == 'gpu0'


@pytest.mark.parametrize('rank_map,replicas', [('[[0, 1], [2], [3]]', ('gpu0', 'gpu1', 'gpu2')),
                                               ('[[0], [], [1]]', ('gpu0', 'gpu2'))])
def test_batch_placement_selects_replicas(select, tmp_path, rank_map, replicas):
    target = select(_query(tmp_path, 3, f'[placements.x]\n{BATCH}rank_map = {rank_map}\n'), values=VALUES)
    assert (target.device, target.devices, target.replicas) == (replicas[0], (replicas[0],), replicas)
    assert (target.domain_id, target.transport) == (None, None)


@pytest.mark.parametrize('placement,match', [
    (f'[placements.v0]\n{BATCH}rank_map = [[0], [1]]\n', 'interface inputs'),
    ('[placements.x]\ndomain = "gpu_mesh"\nkind = "replica"\naxis = "batch"\nrank_map = [[0], [0]]\n', 'shard'),
    (f'[placements.x]\n{BATCH}rank_map = [[0], [1]]\n[placements.v0]\ndevice = "gpu0"\n', 'mixed'),
    ('[placements.x]\ndomain = "gpu_mesh"\nkind = "shard"\naxis = "batch"\nrank_map = [[], []]\n', 'no batch'),
])
def test_batch_placement_rejections(select, tmp_path, placement, match):
    with pytest.raises(ValueError, match=match):
        select(_query(tmp_path, 2, placement), values=VALUES)


def test_value_placement_is_still_rejected_on_a_mesh(select, tmp_path):
    with pytest.raises(ValueError, match='per-value'):
        select(_query(tmp_path, 2, '[placements.v0]\ndevice = "gpu1"\n'), values=VALUES)


def test_slot_list_shape():
    from hefra import slots
    data = json.loads(json.dumps(slots.manifest('abc')))
    ids = [s['id'] for s in data['slots']]
    assert data['schema'] == 'hefra-slots/1' and len(ids) == len(set(ids))
    assert {'kernel_override.rns', 'mlir_pass.stage2_flow', 'placement.batch'} <= set(ids)
    assert all(s['status'] in ('available', 'research', 'proposed') for s in data['slots'])


@NATIVE
def test_slot_hooks_exist():
    from hefra import slots
    assert slots.check_hooks() == []


def _add_model(path, fmt=U64):
    """x + x: one built-in poly_add per component, nothing research."""
    from hefra.dsl.native import fhe, fhe_func
    from hefra.stage1.native import CryptoContext, compile_stage1
    ctx = CryptoContext(*_catalog(fmt), 'dual' if fmt == U32 else 'single', 'test-only-ternary')

    @fhe_func(logN=3, input_bounds={'x': .5})
    def graph(x: fhe.Ciphertext):
        return x + x

    return compile_stage1(graph, path, context=ctx)


@NATIVE
def test_value_table_names_inputs_ops_and_outputs(tmp_path):
    from hefra.stage1.native import verify_rns_artifact
    from hefra.stage2.native import value_table
    _add_model(tmp_path / 'model.s1')
    artifact = verify_rns_artifact(tmp_path / 'model.s1')
    rows = value_table(artifact.module, artifact.manifest)
    names = [r['name'] for r in rows]
    assert names[0] == 'x' and rows[0]['role'] == 'input' and names[-1] == 'out0'
    assert all(r['name'] == (f"v{r['op_index']}" if r['result'] == 0 else f"v{r['op_index']}_{r['result']}")
               for r in rows if r['role'] == 'value')
    assert rows[-1]['alias_of'] in names
    assert value_table(artifact.module, artifact.manifest) == rows  # a function of the artifact alone


def _override(tmp_path, constants=1, entry='arthas_test_add'):
    from _cuda_fixtures import cubin_fixture
    from hefra.stage2.native import KernelOverride
    builtin = json.loads((TARGET[80].parents[1] / 'runtime/cuda/rns_dispatch_kernels.meta.json').read_text())
    kernel, = (k for k in builtin['kernels'] if k['entry_name'] == 'hefra_poly_add_u64')
    kernel = dict(kernel, entry_name=entry, constant_count=constants)
    sidecar = tmp_path / 'add.meta.json'
    sidecar.write_text(json.dumps({'schema_version': 1, 'source': 'add.cu', 'kernels': [kernel]}))
    image = tmp_path / 'add.cubin'
    image.write_bytes(cubin_fixture(80, 7, [(entry, kernel['binding_count'] + constants)]))
    return KernelOverride(image, entry, sidecar)


@OFFLINE
def test_kernel_override_redirects_every_launch(tmp_path):
    from hefra.stage2 import inspect_bundle
    from hefra.stage2.native import compile_stage2_cuda
    _add_model(tmp_path / 'model.s1')
    report = {}
    bundle = compile_stage2_cuda(tmp_path / 'model.s1', tmp_path / 'model.hefra', hw_query=TARGET[80],
                                 allow_research=True, report=report,
                                 kernel_overrides={'hefra_poly_add_u64': _override(tmp_path)})
    assert report['kernel_overrides']['hefra_poly_add_u64'] > 0
    plan, = inspect_bundle(bundle)['plans'].values()
    assert plan['metadata']['numerical_status'] == 'Unknown' and int(plan['metadata']['feature_bits']) & (1 << 2)
    baseline = compile_stage2_cuda(tmp_path / 'model.s1', tmp_path / 'base.hefra', hw_query=TARGET[80])
    assert bundle.read_bytes() != baseline.read_bytes()


@OFFLINE
@pytest.mark.parametrize('case,match', [('abi', 'ABI differs'), ('unused', 'match no launch'),
                                        ('research', 'research'), ('cpu', 'CPU'), ('name', 'static export')])
def test_kernel_override_rejections(tmp_path, case, match):
    from hefra.stage2.native import compile_stage2
    _add_model(tmp_path / 'model.s1')
    item = _override(tmp_path, constants=2 if case == 'abi' else 1)
    name = {'unused': 'hefra_poly_mul_u64', 'name': 'poly_add'}.get(case, 'hefra_poly_add_u64')
    with pytest.raises(ValueError, match=match):
        compile_stage2(tmp_path / 'model.s1', tmp_path / 'x.hefra', hw_query=None if case == 'cpu' else TARGET[80],
                       backend='cpu' if case == 'cpu' else 'cuda', allow_research=case != 'research',
                       kernel_overrides={name: item})
    assert not (tmp_path / 'x.hefra').exists()


@OFFLINE
def test_stage2_extra_passes(tmp_path):
    from hefra.stage2.native import compile_stage2_cuda
    _add_model(tmp_path / 'model.s1')
    report = {}
    passed = compile_stage2_cuda(tmp_path / 'model.s1', tmp_path / 'b.hefra', hw_query=TARGET[80], report=report,
                                 extra_passes=('cse', 'builtin.module(canonicalize)'))
    assert passed.is_file() and report['extra_passes'] == ['cse', 'builtin.module(canonicalize)']
    again = compile_stage2_cuda(tmp_path / 'model.s1', tmp_path / 'c.hefra', hw_query=TARGET[80],
                                extra_passes=('cse', 'builtin.module(canonicalize)'))
    assert again.read_bytes() == passed.read_bytes()  # deterministic with the same passes
    with pytest.raises(ValueError, match='pipeline'):
        compile_stage2_cuda(tmp_path / 'model.s1', tmp_path / 'd.hefra', hw_query=TARGET[80], extra_passes=(1,))
