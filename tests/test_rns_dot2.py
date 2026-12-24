"""Real SM80 region selection with run_rns_demo_tests.py; publish only, never execute."""
from collections import Counter
from dataclasses import replace
import os
from pathlib import Path
import subprocess

import pytest

from _rns_demo_oracle import U64, block, demo_experiment, files, ops, read_ir, trace
from test_stage2_cuda import PERSISTENT, _wire_contract

DEMO = Path(__file__).resolve().parents[1] / 'benchmarks/rns_fusion_demo'
DOT2 = 'bench-rns-fusion-demo-dot2'
NAME = 'bench-rns-fusion-demo-name-dot2'
SYMBOL, ENTRY = 'demo_dot2', 'demo_dot2_u64'
MUL, MADD = 'hefra_poly_mul_u64', 'hefra_poly_madd_u64'


def build_dot2(directory):
    from hefra.stage2 import KernelOverride
    image = directory / 'dot2.cubin'
    subprocess.run([os.environ.get('HEFRA_NVCC', 'nvcc'), '-std=c++17', '--cubin', '-arch=sm_80',
                    'dot2.cu', '-o', image], cwd=DEMO, check=True)
    return KernelOverride(image, ENTRY, DEMO / 'dot2.meta.json')


@pytest.fixture(scope='module')
def experiment(request):
    # Do not collide with the static override matrix when collected together.
    yield from demo_experiment(request, subdir='dot2')


@pytest.fixture(scope='module')
def dot2(experiment):
    return build_dot2(experiment.out)


def check_outline(directory):
    assert trace(read_ir(directory, 'rns.before.mlir')) == '--'
    assert trace(read_ir(directory, 'rns.after.mlir')) == 'RR'
    flow = read_ir(directory, 'logical.flow.mlir')
    host = block(flow)
    exe, = (op for op in ops(flow.body, 'flow.executable') if op.attributes['sym_name'].value == SYMBOL)
    fn, = ops(exe.regions[0].blocks[0], 'func.func')
    body, = fn.regions[0].blocks
    assert len(body.arguments) == 4
    mul, = ops(body, 'rns.poly_mul')
    madd, = ops(body, 'rns.poly_madd')
    assert madd.operands[2] == mul.result
    assert [v.owner.operands[0] for v in (*mul.operands, *tuple(madd.operands)[:2])] == list(body.arguments)
    calls = [call for call in ops(host, 'flow.dispatch') if call.attributes['callee'].value[0] == SYMBOL]
    assert len(calls) == 2
    x, y = ops(host, 'rns.ct_unpack')
    a, b = ops(host, 'rns.pt_unpack')
    for i, call in enumerate(calls):
        assert tuple(call.attributes['callee'].value) == (SYMBOL, 'entry')
        assert [v.owner.operands[0] for v in tuple(call.operands)[7:]] == [x.results[i], a.result, y.results[i], b.result]


def publish_dot2(experiment, case, item):
    from hefra import mlir
    generated = mlir.has_nvptx_codegen()
    variants = ['builtin', 'expanded', *(['nvptx'] if generated else []), 'author']
    params, expected = None, []
    for variant in variants:
        key = case + '/' + variant
        outline, author = variant != 'builtin', variant == 'author'
        directory, report = experiment.compile(
            case, 'sm80', key, research=outline, allow_research=outline, encode_route='coeff',
            async_queues=False, pack_slabs=False, fuse_pointwise_nvptx=variant in ('nvptx', 'author'),
            rns_passes=(DOT2,) if outline else (), extra_passes=(NAME,) if outline else (),
            flow_overrides={SYMBOL: item} if author else None)
        if outline:
            assert report['rns_passes'] == [DOT2] and report['extra_passes'] == [NAME]
            with experiment.artifacts[case].module.context:
                check_outline(directory)
            assert files(directory / 'params') == params
        else:
            params = files(directory / 'params')
        assert report.get('flow_overrides') == ({SYMBOL: 2} if author else None)
        *_, sites = _wire_contract(directory / 'model.hefra', 80, U64, expected_images={ENTRY: item.image.read_bytes()})
        calls = [(name, bindings) for name, init, _, bindings in sites if not init]
        counts = Counter(name for name, _ in calls)
        if variant in ('builtin', 'expanded'):
            assert len(calls) == 19 and counts[MUL] == counts[MADD] == 2 and counts[ENTRY] == counts[SYMBOL] == 0
            if variant == 'expanded':
                pairs = [(name, spans) for name, spans in calls if name in (MUL, MADD)]
                assert [name for name, _ in pairs] == [MUL, MADD]*2
                for (_, left), (_, right) in zip(pairs[::2], pairs[1::2], strict=True):
                    assert left[2] == right[3] and left[3][:3] == right[2][:3]
                    expected.append([*left[:2], *right[:2], left[2], right[-1]])
        else:
            entry = ENTRY if author else SYMBOL
            assert len(calls) == 17 and counts[entry] == 2 and counts[MUL] == counts[MADD] == 0
            for spans, want in zip((s for k, s in calls if k == entry), expected, strict=True):
                assert spans == (want if author else want[:4] + want[-1:])
                assert [s[2] for s in spans] == [192]*4 + ([96] if author else []) + [192]
                assert [s[3] for s in spans] == [0]*(len(spans)-1) + [1]
                if author:
                    assert spans[4][0] == PERSISTENT
        experiment.log('dispatch', name=key, launches=[k for k, _ in calls])
    return variants


@pytest.mark.parametrize('case', ['late', 'late_low'])
def test_same_body_three_implementations(experiment, dot2, case):
    publish_dot2(experiment, case, dot2)


@pytest.mark.parametrize('fault,reason', [
    ('early', 'no pointwise dispatch'), ('unnamed', 'no pointwise dispatch'), ('partial', 'no pointwise dispatch'),
    ('ntt-crt', 'no pointwise dispatch'),
    ('entry', 'does not export'), ('elf', 'truncated ELF64'), ('sm', 'CUBIN SM mismatch'),
    ('arity', 'override ABI differs'), ('removed-static', 'match no launch'),
])
def test_no_fallback_or_partial_publication(experiment, dot2, tmp_path, fault, reason):
    if fault == 'entry':
        dot2 = replace(dot2, entry='missing')
    elif fault in ('elf', 'sm'):
        from _cuda_fixtures import cubin_fixture
        dot2 = replace(dot2, image=tmp_path / 'bad.cubin')
        dot2.image.write_bytes(b'bad' if fault == 'elf' else cubin_fixture(70, 7, [(ENTRY, 7)]))
    options = {}
    if fault in ('arity', 'removed-static'):
        from test_rns_kernel_override import build_override
        item = build_override(tmp_path)
        if fault == 'arity':
            dot2 = item
        else:
            options['kernel_overrides'] = {MADD: item}
    mapping = {'hefra_ntt_crt' if fault == 'ntt-crt' else SYMBOL: dot2}
    if fault == 'partial':
        mapping['missing'] = dot2
    key = 'rejected/dot2-' + fault
    with pytest.raises(ValueError, match=reason):
        experiment.compile('early' if fault == 'early' else 'late', 'sm80', key, isolated=True, research=True,
                           allow_research=True, encode_route='coeff', flow_overrides=mapping, rns_passes=(DOT2,),
                           extra_passes=() if fault == 'unnamed' else (NAME,), **options)
    assert not (experiment.out / key / 'model.hefra').exists()
    assert not (experiment.out / key / 'params/manifest.json').exists()
