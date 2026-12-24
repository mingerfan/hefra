"""Offline SM80 integration via run_rns_demo_tests.py. Never load the observed images."""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess

import pytest

from _rns_demo_oracle import FIRST, U64, demo_fixture as demo_fixture, files, read_ir, trace
from test_stage2_cuda import _wire_contract

DEMO = Path(__file__).resolve().parents[1] / 'benchmarks/rns_fusion_demo'
MADD = 'hefra_poly_madd_u64'
ENTRY = 'demo_madd_u64'


def build_override(directory):
    from hefra.stage2.native import KernelOverride
    image = directory / 'madd.cubin'
    subprocess.run([os.environ.get('HEFRA_NVCC', 'nvcc'), '-std=c++17', '--cubin', '-arch=sm_80',
                    'madd.cu', '-o', image], cwd=DEMO, check=True)
    return KernelOverride(image, ENTRY, DEMO / 'madd.meta.json')


@pytest.fixture(scope='module')
def override(experiment):
    return build_override(experiment.out)


def publish_matrix(experiment, case, item):
    """Hold the source and schedule fixed. Neither pass counts nor names prove image selection."""
    for author in (False, True):
        base = case + ('/first' if author else '/builtin')
        for redirect in (False, True):
            name = base + ('-override' if redirect else '')
            directory, report = experiment.compile(
                case, 'sm80', name, isolated=True, research=author or redirect, encode_route='coeff',
                allow_research=author or redirect, rns_passes=(FIRST,) if author else (),
                kernel_overrides={MADD: item} if redirect else None)
            with experiment.artifacts[case].module.context:
                if author:
                    assert report['rns_passes'] == [FIRST]
                    assert trace(read_ir(directory, 'rns.before.mlir')) == '--'
                    assert trace(read_ir(directory, 'rns.after.mlir')) == 'R-'
                else:
                    assert 'rns_passes' not in report
                assert trace(read_ir(directory, 'logical.flow.mlir')) == ('RL' if author else 'LL')
            resources, params, imports, sites = _wire_contract(
                directory / 'model.hefra', 80, U64, expected_images={ENTRY: item.image.read_bytes()})
            if not redirect:
                assert 'kernel_overrides' not in report
                assert sum(k == MADD and not init for k, init, *_ in sites) == 2
                assert not any(k == ENTRY for k, *_ in sites)
                expected = [(ENTRY if k == MADD else k, *rest) for k, *rest in sites]
                control = resources, params, imports, files(directory / 'params')
            else:
                # Both FIRST's right-hand product and the built-in left-hand fallback
                # must target the author CUBIN, without rebinding any buffer.
                assert report['kernel_overrides'] == {MADD: 2}
                assert sites == expected
                assert (resources, params, imports, files(directory / 'params')) == control
            experiment.log('dispatch', name=name, launches=[k for k, init, *_ in sites if not init])


def test_both_author_and_fallback_launches_use_the_override(experiment, override):
    publish_matrix(experiment, 'late', override)


@pytest.mark.parametrize('fault,reason', [
    ('permission', 'allow_research=True'), ('no-hit', 'match no launch'), ('abi', 'ABI differs'),
    ('entry', 'does not export'), ('image', 'truncated ELF64'), ('sm', 'CUBIN SM mismatch'),
])
def test_combination_does_not_bypass_audits(experiment, override, tmp_path, fault, reason):
    item = override
    if fault == 'abi':
        meta = json.loads(item.sidecar.read_bytes())
        meta['kernels'][0]['in_place_pairs'].pop()
        item = replace(item, sidecar=tmp_path / 'wrong.meta.json')
        item.sidecar.write_text(json.dumps(meta))
    elif fault == 'entry':
        item = replace(item, entry='not_the_declared_entry')
    elif fault in ('image', 'sm'):
        from _cuda_fixtures import cubin_fixture
        item = replace(item, image=tmp_path / 'wrong.cubin')
        item.image.write_bytes(b'bad' if fault == 'image' else cubin_fixture(70, 7, [(ENTRY, 6)]))
    case = 'early' if fault == 'no-hit' else 'late'
    name = 'rejected/' + fault
    with pytest.raises(ValueError, match=reason):
        experiment.compile(case, 'sm80', name, isolated=True, research=True, encode_route='coeff',
                           rns_passes=(FIRST,), kernel_overrides={MADD: item}, allow_research=fault != 'permission')
    assert not (experiment.out / name / 'model.hefra').exists()
    assert not (experiment.out / name / 'params/manifest.json').exists()
