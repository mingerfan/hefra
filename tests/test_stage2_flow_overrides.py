"""Flow selection independent of the demo and of the RNS hook. Offline images only."""
from collections import Counter
import json

import pytest

from test_m0_golden import U32, U64
from test_stage2_arthas_hooks import BATCH, NATIVE, OFFLINE, _override, _query
from test_stage2_cuda import TARGET, _static_contracts, _wire_contract

pytestmark = NATIVE


def _model(tmp_path, fmt=U64):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Profile, compile_stage1
    from test_stage1_native import _catalog
    dual = fmt == U32
    ctx, _ = _catalog(dual)

    @fhe_func(logN=3, input_bounds={'x': .25, 'y': .25})
    def graph(x: fhe.Ciphertext, y: fhe.Ciphertext):
        return x + y, x - y

    return compile_stage1(graph, tmp_path / 'model.s1', context=ctx, profile=Profile(bottom_scale=2.**(58 if dual else 40)))


def _fixture(tmp_path, fmt=U64, **change):
    # Structural ELF for metadata tests. Never give it to a driver.
    from _cuda_fixtures import cubin_fixture
    from hefra.stage2 import KernelOverride
    contract = _static_contracts()['hefra_poly_add_' + fmt.split('_')[1]]
    kernel = dict(contract, entry_name='my_pair', in_place_pairs=[])
    kernel.update(change)
    meta = tmp_path / 'pair.meta.json'
    meta.write_text(json.dumps(dict(schema_version=1, source='pair.cu', kernels=[kernel])))
    image = tmp_path / 'pair.cubin'
    image.write_bytes(cubin_fixture(80, 7, [('my_pair', kernel['binding_count'] + kernel['constant_count'])]))
    return KernelOverride(image, 'my_pair', meta)


@pytest.mark.parametrize('option,reason', [([], 'flow_overrides'), ({'': None}, 'Flow symbol'),
                                            ({'pointwise': 'a.cubin'}, 'expected a KernelOverride')])
def test_bad_mapping_before_reopen(option, reason):
    from hefra.stage2 import compile_stage2_cuda
    with pytest.raises(ValueError, match=reason):
        compile_stage2_cuda(None, None, allow_research=True, flow_overrides=option)


@pytest.mark.parametrize('kind', ['permission', 'cpu', 'mesh', 'batch'])
def test_standalone_requires_single_cuda_and_permission(tmp_path, kind):
    from hefra.stage2 import compile_stage2
    source = _model(tmp_path)
    target = TARGET[80]
    if kind in ('mesh', 'batch'):
        placement = f'[placements.x]\n{BATCH}rank_map = [[0], [1]]\n' if kind == 'batch' else ''
        target = _query(tmp_path, 2, placement)
    reason = 'allow_research=True' if kind == 'permission' else 'single CUDA device'
    with pytest.raises(ValueError, match=reason):
        compile_stage2(source, tmp_path / 'bad.hefra', hw_query=None if kind == 'cpu' else target,
                       backend='cpu' if kind == 'cpu' else 'cuda', allow_research=1 if kind == 'permission' else True,
                       flow_overrides={'pointwise': _fixture(tmp_path)})
    assert not (tmp_path / 'bad.hefra').exists()


@OFFLINE
@pytest.mark.parametrize('fmt', [U32, U64])
def test_only_the_selected_symbol_changes_backend(tmp_path, fmt):
    from hefra import mlir
    from hefra.stage2 import compile_stage2_cuda, inspect_bundle
    source = _model(tmp_path, fmt)
    item = _fixture(tmp_path, fmt)
    options = dict(hw_query=TARGET[80], residue_format=fmt, async_queues=False, allow_research=True)
    report = {}
    path = compile_stage2_cuda(source, tmp_path / 'mixed.hefra', report=report,
                               flow_overrides={'pointwise': item}, **options)
    assert report['flow_overrides'] == {'pointwise': 2} and 'kernel_overrides' not in report
    plan, = inspect_bundle(path)['plans'].values()
    assert plan['metadata']['numerical_status'] == 'Unknown' and int(plan['metadata']['feature_bits']) & 4
    *_, sites = _wire_contract(path, 80, fmt, expected_images={item.entry: item.image.read_bytes()})
    kernels = Counter(name for name, init, *_ in sites if not init)
    assert kernels[item.entry] == 2 and not kernels['pointwise']
    if mlir.has_nvptx_codegen():
        assert kernels['pointwise_0'] == 2  # the other region still uses the generated image
    else:
        assert kernels['hefra_poly_sub_' + fmt.split('_')[1]] == 2


@OFFLINE
def test_shared_image_counts_and_static_composition(tmp_path):
    from hefra.stage2 import compile_stage2_cuda, inspect_bundle
    source, item = _model(tmp_path), _fixture(tmp_path)
    options = dict(hw_query=TARGET[80], fuse_pointwise_nvptx=False, allow_research=True)
    both = {'pointwise': item, 'pointwise_0': item}
    report = {}
    path = compile_stage2_cuda(source, tmp_path / 'both.hefra', async_queues=True, report=report,
                               flow_overrides=both, **options)
    assert report['flow_overrides'] == dict.fromkeys(both, 2) and 'schedule' in report
    assert sum(row['kind'] == 'CUDA_CUBIN' for row in inspect_bundle(path)['toc']) == 2  # static + shared
    static = _override(tmp_path)
    report = {}
    path = compile_stage2_cuda(source, tmp_path / 'combo.hefra', async_queues=False, report=report,
                               flow_overrides={'pointwise': item}, kernel_overrides={'hefra_poly_sub_u64': static},
                               **options)
    assert report['flow_overrides'] == {'pointwise': 2} and report['kernel_overrides'] == {'hefra_poly_sub_u64': 2}
    *_, sites = _wire_contract(path, 80, U64, expected_images={k.entry: k.image.read_bytes() for k in (item, static)})
    assert [name for name, *_ in sites if name in (item.entry, static.entry)] == [item.entry]*2 + [static.entry]*2


def test_reindexing_is_not_plain_pointwise_arithmetic(tmp_path):
    from hefra import mlir
    from hefra.stage2._kernel_override import link_flow_overrides
    from hefra.stage2._native_cuda_kernels import _Planner
    from test_nvptx_pointwise import PRIMES, _module
    with mlir.create_context():
        module = _module()
        exe = module.body.operations[0].operation
        fn = exe.regions[0].blocks[0].operations[-1]
        inputs, outputs = tuple(fn.type.inputs), tuple(fn.type.results)
        with pytest.raises(ValueError, match='same-type polynomial'):
            link_flow_overrides({'map_ntt': _fixture(tmp_path)}, {0: 'map_ntt'}, [(exe, inputs, outputs)], 80, 8, 2)
        # Equal ports alone are insufficient: even a same-basis automorphism reindexes coefficients.
        text = '''!p = !rns.poly<ctx=@ctx, basis=#rns.basis<ids=[11,22,33]>, domain=ntt>
            module { flow.executable @map { flow.executable_export @entry
              func.func @entry(%x: !p, %y: !p) -> !p {
                %r = rns.automorphism %x {galois_elt=5} : (!p) -> !p
                %s = rns.poly_add %r, %y : (!p, !p) -> !p
                return %s : !p
              } } }'''
        same = mlir.ir.Module.parse(text)
        assert same.operation.verify()
        exe = same.body.operations[0].operation
        kernels = [(exe, inputs, inputs[:1])]
        linked, _ = link_flow_overrides({'map': _fixture(tmp_path)}, {0: 'map'}, kernels, 80, 8, 2)
        qs = [dict(id=i, value=q) for i, q in zip((11, 22, 33), PRIMES[8])]
        planner = _Planner(dict(ring={'N': 256}, working_prime_universe=qs, ordered_P=[]), 8)
        spans = [(0, 2, i * 6144, 6144) for i in range(3)]
        with pytest.raises(ValueError, match='without reindexing'):
            planner.flow(*kernels[0], spans[:2], spans[2:], linked['map'])


@OFFLINE
def test_empty_mapping_is_inert(tmp_path):
    from hefra.stage2 import compile_stage2_cuda
    source = _model(tmp_path)
    options = dict(hw_query=TARGET[80], fuse_pointwise_nvptx=False)
    base, empty = {}, {}
    a = compile_stage2_cuda(source, tmp_path / 'base.hefra', report=base, **options)
    b = compile_stage2_cuda(source, tmp_path / 'empty.hefra', report=empty, flow_overrides={}, **options)
    assert base == empty and 'flow_overrides' not in base and a.read_bytes() == b.read_bytes()


@pytest.mark.parametrize('bad', [dict(in_place_pairs=[[0, 3]]), dict(constant_count=0),
                                 dict(fixed_block_dim=[128, 1, 1]), dict(binding_min_align=[4]*4),
                                 dict(binding_format=[U64]*4)])
def test_incompatible_region_abi_fails_before_publication(tmp_path, bad):
    from hefra.stage2 import compile_stage2_cuda
    with pytest.raises(ValueError, match='override ABI differs.*pointwise Flow'):
        compile_stage2_cuda(_model(tmp_path), tmp_path / 'bad.hefra', hw_query=TARGET[80], allow_research=True,
                            flow_overrides={'pointwise': _fixture(tmp_path, **bad)})
    assert not (tmp_path / 'bad.hefra').exists()
