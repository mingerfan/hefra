"""Offline author-provided CUBIN resolution and single-queue planning (no CUDA or MLIR)."""
from dataclasses import replace
import json

import pytest

from hefra.hw import DeviceLimits
from hefra.stage2 import _external_cuda as ext
from hefra.stage2._native_cuda_kernels import _Planner, plan_cuda_sites
from hefra.stage2._native_hw import Target
from _cuda_fixtures import cubin_fixture


TARGET = Target('gpu', 'cuda', 80, 8, DeviceLimits(4096, 1, 1, 2048), ('gpu',))
FMT = 'canonical_u64_le'
CTX = dict(ring={'N': 16}, working_prime_universe=[786433], ordered_P=[])


def _kernel(tmp_path, **meta):
    k = dict(entry_name='run', binding_count=2, constant_count=1, binding_access=['RO', 'RW'],
             binding_format=[FMT]*2, binding_min_align=[16, 32], fixed_block_dim=[8, 2, 4],
             max_dynamic_shared_bytes=1024, in_place_pairs=[]) | meta
    doc = dict(schema_version=1, source='source.cu', kernels=[k])
    image, sidecar = tmp_path / 'binary.cubin', tmp_path / 'declarations.json'
    image.write_bytes(cubin_fixture(80, 8, [('run', k['binding_count'] + k['constant_count'])]))
    sidecar.write_text(json.dumps(doc))
    return ext.CudaKernel(image, 'run', sidecar, (2, 3, 4), (2**64-1,), 32)


def test_snapshot_and_content_identity(tmp_path, monkeypatch):
    k = _kernel(tmp_path)
    original = k.image.read_bytes()
    old_doc = k.sidecar.read_bytes()
    validate = ext.validate_cuda_sidecar

    def replace_author_files(staged):
        assert staged != k.sidecar
        k.image.write_bytes(b'not ELF')
        k.sidecar.write_bytes(b'not JSON')
        return validate(staged)

    cache = {}
    with monkeypatch.context() as m:
        m.setattr(ext, 'validate_cuda_sidecar', replace_author_files)
        key, linked = ext.resolve_cuda(k, TARGET, FMT, 256, cache)
    assert linked.image == original and linked.byte_length == 256
    assert (linked.geometry.grid, linked.geometry.block, linked.geometry.shared_bytes) == (k.grid, (8, 2, 4), 32)
    assert linked.contract['binding_access'] == [0, 1] and linked.contract['binding_format'] == [2, 2]
    k = replace(k, image=tmp_path/'different-name', sidecar=tmp_path/'copy.json')
    k.image.write_bytes(original)
    k.sidecar.write_bytes(old_doc)
    assert ext.resolve_cuda(k, TARGET, FMT, 256, cache) == (key, linked)
    for call, n in [(replace(k, constants=(0,)), 256), (replace(k, grid=(1, 1, 1)), 256),
                    (replace(k, shared_bytes=0), 256), (k, 128)]:
        new_key, new = ext.resolve_cuda(call, TARGET, FMT, n, cache)
        assert new_key != key and new.image is linked.image
    # A different document can describe the same export in the same ELF. Its
    # exact snapshot is in the specialization key; it isn't physical image identity.
    k.sidecar.write_bytes(old_doc + b'\n')
    assert ext.resolve_cuda(k, TARGET, FMT, 256, cache)[0] != key
    k.image.write_bytes(b'bad')
    with pytest.raises(ValueError, match='ELF'):
        ext.resolve_cuda(k, TARGET, FMT, 256, cache)


@pytest.mark.parametrize('change', [
    dict(binding_count=3, binding_access=['RO', 'RO', 'RW'], binding_format=[FMT]*3, binding_min_align=[8]*3),
    dict(binding_access=['RW', 'RO']), dict(binding_format=['canonical_u32_le', FMT]),
    dict(in_place_pairs=[[0, 1]]), dict(binding_min_align=[64, 128]), dict(binding_min_align=[4, 8]),
    dict(fixed_block_dim=[0, 0, 0]), dict(constant_count=5), dict(max_dynamic_shared_bytes=16),
    dict(max_dynamic_shared_bytes=2049),
])
def test_scoped_sidecar_contract(tmp_path, change):
    k = _kernel(tmp_path, **change)
    with pytest.raises(ValueError):
        ext.resolve_cuda(k, TARGET, FMT, 256, {})


@pytest.mark.parametrize('change', [dict(entry='missing'), dict(grid=(0, 1, 1)), dict(grid=(True, 1, 1)),
                                    dict(grid=(2**31, 1, 1)), dict(grid=(1, 65536, 1)), dict(grid=(1, 1, 65536)),
                                    dict(shared_bytes=-1), dict(constants=(2**64,)), dict(constants=(True,)),
                                    dict(constants=())])
def test_invalid_launch(tmp_path, change):
    k = replace(_kernel(tmp_path), **change)
    with pytest.raises(ValueError):
        ext.resolve_cuda(k, TARGET, FMT, 256, {})


def test_target_length_and_exact_sm(tmp_path):
    k = _kernel(tmp_path)
    for target in [replace(TARGET, sm=70), replace(TARGET, backend='cpu'), replace(TARGET, width=4),
                   replace(TARGET, devices=('gpu', 'gpu1'))]:
        with pytest.raises(ValueError):
            ext.resolve_cuda(k, target, FMT, 256, {})
    for n in (0, -256, 255, 2056, 2**63):
        with pytest.raises(ValueError):
            ext.resolve_cuda(k, TARGET, FMT, n, {})


def test_external_site_order_and_validation(tmp_path):
    k = _kernel(tmp_path)
    cache = {}
    entries = [ext.resolve_cuda(call, TARGET, FMT, 256, cache)[1]
               for call in (k, replace(k, grid=(1, 1, 1), constants=(9,), shared_bytes=0))]
    spans = [(0, 2, i*256, 256) for i in range(3)]

    def site(i, src, dst):
        g = entries[i].geometry
        return i, f'k{i}', g.grid, g.block, g.shared_bytes, [src, dst]

    s = [site(0, spans[0], spans[1]), site(1, spans[1], spans[2]), site(0, spans[2], spans[0])]
    ids = {0: 2, 1: 2}
    plan = plan_cuda_sites(entries, s, CTX, 8, external_images=ids)
    assert plan.init == () and plan.workspace_bytes == plan.persistent_bytes == 0
    for (launch,), (i, _, grid, block, shared, bindings) in zip(plan.groups, s, strict=True):
        assert (launch.image, launch.name, launch.grid, launch.block, launch.shared, launch.constants) == (
            2, 'run', grid, block, shared, entries[i].constants)
        assert (launch.bindings, launch.access, launch.aligns) == (tuple(bindings), (0, 1), (16, 32))
    for bad_span in [spans[0], (0, 2, 128, 256), (1, 2, 0, 256), (0, 1, 256, 256),
                     (0, 2, 264, 256), (0, 2, 256, 128)]:
        with pytest.raises(ValueError):
            plan_cuda_sites(entries, [site(0, spans[0], bad_span)], CTX, 8, external_images=ids)
    with pytest.raises(ValueError, match='geometry'):
        plan_cuda_sites(entries, [(*s[0][:4], 0, s[0][-1])], CTX, 8, external_images=ids)
    for wrong_ids in ({}, {0: 1, 1: -1}, {0: True, 1: 0}):
        with pytest.raises(ValueError, match='mapping'):
            plan_cuda_sites(entries, s, CTX, 8, external_images=wrong_ids)
    planner = _Planner(CTX, 8)
    planner.site_count = planner.site_limit
    with pytest.raises(ValueError, match='site limit'):
        planner.external_site(entries[0], s[0][-1], 2, *s[0][2:5])
