"""Test-only RNS fixture and observations. No compiler or demo imports at collection."""
from collections import Counter
from hashlib import sha256
import json
import math
import os
import shutil
import struct

import pytest

from oracle import ckks
from oracle.crypto_context import CryptoContext, scale_bits
from oracle.rns_math import Poly
from test_m0_golden import BUILTINS, U64, _catalog, _flatten

CASES = ('late', 'late_low', 'early')
SCALE = dict(late='426fffffffe21000', late_low='425fffffffe21000', early='426fffffffe21000')
CONTRACT = 'bench-rns-fusion-demo-contract'
FIRST = 'bench-rns-fusion-demo-first'
ISOLATE = dict(multi_mac='off', ntt_rescale='off', ntt_mod_down='off')
A, B = (.25, -.5, .125, .75), (-.125, .5, .25, -.25)
CTX = CryptoContext(*_catalog(U64))
Q = CTX.basis_at_level[2]
MID = math.sqrt(Q[1] * 2.**40)
TOP = math.sqrt(Q[2] * MID)


def inputs(case, trial):
    """Independent of build(), the compiled graph, parameter store and reports."""
    assert case in CASES and trial in (0, 1)
    x = (.125, .25, -.375, -.0625)
    y = (-.3125, .375, .25, .1875)
    if trial:
        x, y = y, x
    sk = ckks.keygen(CTX, 17)
    ct = [ckks.encrypt(v, Q, TOP, sk, CTX, seed + trial) for v, seed in ((x, 23), (y, 29))]
    scale = Q[2] * (MID / (2 if case == 'late_low' else 1)) / TOP
    left, right = (ckks.mul_plain(z, ckks.encode_pt(w, Q, scale, ctx=CTX), scale)
                   for z, w in zip(ct, (A, B), strict=True))
    ref = (ckks.add(ckks.rescale_next(left), ckks.rescale_next(right)) if case == 'early'
           else ckks.rescale_next(ckks.add(left, right)))
    assert scale_bits(ref.scale) == SCALE[case] and ref.basis == Q[:2]
    plain = [i*a + j*b for i, a, j, b in zip(x, A, y, B, strict=True)]
    return [_flatten(z.components) for z in ct], ref, plain, sk


def word_digest(words):
    return sha256(struct.pack('<32Q', *words)).hexdigest()


def slot_error(actual, plain):
    errors = [abs(y - z) for y, z in zip(actual, plain, strict=True)]
    assert len(errors) == 4 and all(math.isfinite(e) and e < 1e-7 for e in errors), ('slot errors', errors)
    return max(errors)


def check_trials(programs, rows):
    """Recheck raw rounds, including nonterminal outputs; compare only within one schedule."""
    expected = {f'{name}/{i}' for name in programs for i in (0, 1)}
    assert programs and rows.keys() == expected, ('incomplete CPU matrix', rows.keys() ^ expected)
    seen, errors = {}, {}
    for key, row in rows.items():
        case, _, trial = key.split('/')
        _, ref, plain, sk = inputs(case, int(trial))
        words = row['words']
        assert len(words) == 32 and all(type(v) is int and 0 <= v < 2**64 for v in words), key
        assert row['live'] == 0, (key, 'leak', row['live'])
        assert row['sha'] == word_digest(words), (key, 'output digest')
        for n, (got, want) in enumerate(zip(words, _flatten(ref.components), strict=True)):
            assert got == want, (key, 'u64 mismatch', n, got, want)
        assert seen.setdefault((case, trial), words) == words, (key, 'different Stage 2 result')
        polys = tuple(Poly(ref.basis, tuple(tuple(words[i:i+8]) for i in (off, off+8)), 'ntt', CTX)
                      for off in (0, 16))
        actual = ckks.Ciphertext(polys, ref.scale, ref.keyset)
        errors[key] = slot_error(ckks.decrypt(actual, sk, CTX), plain)
    return errors


def block(module):
    assert module.operation.verify()
    host, = (v for v in module.body.operations if v.operation.name == 'func.func')
    body, = host.regions[0].blocks
    return body


def ops(body, name):
    return [v.operation for v in body.operations if v.operation.name == name]


def counts(body):
    return [len(ops(body, 'rns.poly_' + op)) for op in ('mul', 'add', 'madd')]


def trace(module):
    """Which CT argument supplies each contracted product? Follow both factors' SSA chains."""
    body = block(module)
    assert len(body.arguments) == 2

    def source(product):
        value, weight = product.operands[0], product.operands[1]
        unpack, pt = value.owner.operation, weight.owner.operation
        assert unpack.name == 'rns.ct_unpack' and pt.name == 'rns.pt_unpack'
        arg = list(body.arguments).index(unpack.operands[0])
        encode = pt.operands[0].owner.operation
        assert encode.name == 'rns.encode_ckks'
        raw = encode.operands[0].owner.operation
        assert raw.name == 'rns.raw_ref'
        assert raw.attributes['sha256'].value == sha256(struct.pack('<4d', *(A, B)[arg])).hexdigest()
        return arg, list(unpack.results).index(value)

    sides = {}
    for add in ops(body, 'rns.poly_add') + ops(body, 'rns.poly_madd'):
        fused = add.name == 'rns.poly_madd'
        left = add if fused else add.operands[0].owner.operation
        right = add.operands[-1].owner.operation
        assert (fused or left.name == 'rns.poly_mul') and right.name == 'rns.poly_mul'
        (arg, i), (other, j) = source(left), source(right)
        assert i == j and i not in sides and {arg, other} == {0, 1}
        assert fused or arg == 0
        sides[i] = 'LR'[arg] if fused else '-'
    assert set(sides) == {0, 1}
    return sides[0] + sides[1]


def early_flow(module, *, isolated=True):
    """Resolve dispatches to their actual private function bodies, not printed names."""
    body = block(module)
    assert not ops(body, 'rns.poly_add')
    executables = {v.attributes['sym_name'].value: v for v in ops(module.body, 'flow.executable')}
    calls, targets = ops(body, 'flow.dispatch'), []
    for call in calls:
        symbol, entry = call.attributes['callee'].value
        fn, = (f for f in ops(executables[symbol].regions[0].blocks[0], 'func.func')
               if f.attributes['sym_name'].value == entry)
        if ops(fn.regions[0].blocks[0], 'rns.poly_add'):
            targets.append((symbol, entry))
    assert len(targets) == 2
    if isolated:
        assert counts(body) == [4, 0, 0] and len(calls) == 2 and targets[0] == targets[1]
        assert len(executables) == 1 and counts(fn.regions[0].blocks[0]) == [0, 1, 0]
        assert list(calls[0].operands)[7:] != list(calls[1].operands)[7:]
    return dict(host_adds=0, dispatches=len(calls), add_calls=targets)


def read_ir(directory, file):
    from hefra.mlir import ir
    module = ir.Module.parse((directory / 'ir' / file).read_text())
    assert module.operation.verify()
    return module


def wire(path, wanted, launches):
    from test_stage2_cuda import _wire_contract
    *_, sites = _wire_contract(path, 80, U64)
    calls = Counter(k for k, init, *_ in sites if not init)
    actual = [calls[f'hefra_poly_{op}_u64'] for op in ('mul', 'add', 'madd')]
    assert actual == wanted and calls.total() == launches, (path, calls, wanted, launches)
    return dict(gpu_ops=actual, launches=calls.total(), calls=calls)


def check_status(metadata, research):
    assert metadata['numerical_status'] == ('Unknown' if research else 'Proven Safe'), 'numerical status'
    assert bool(int(metadata['feature_bits']) & 4) is research, 'research feature bit'
    assert metadata['residue_format'] == U64


def check_flow_report(report, extra=(), research=()):
    for field, expected in [('extra_passes', extra), ('research_passes', research)]:
        if expected:
            assert report[field] == list(expected), (field, report[field], expected)
        else:
            assert field not in report, field


def files(root):
    assert root.is_dir()
    result = {}
    for file in root.rglob('*'):
        assert not file.is_symlink(), file
        if file.is_file():
            result[file.relative_to(root).as_posix()] = sha256(file.read_bytes()).hexdigest()
    assert 'manifest.json' in result
    return result


def identity(directory):
    return dict(bundle=sha256((directory/'model.hefra').read_bytes()).hexdigest(), params=files(directory/'params'))


def distinct(pairs):
    data = dict(pairs)
    assert len(data) == len(pairs), 'duplicate approval key'
    return data


def snapshot(artifact):
    return files(artifact.root), str(artifact.module), json.dumps(artifact.manifest, sort_keys=True), artifact.root_digest


def check_stage1(artifact, case):
    m = artifact.manifest
    assert m['version'] == 1 and not m['evks'] and not m['imports'] and not m['research']
    assert m['numerical_status'] == 'Verified' and artifact.context.N == 8
    assert artifact.context.security_profile == 'test-only-ternary'
    assert sorted(b['sha256'] for b in m['raw_blobs']) == sorted(
        sha256(struct.pack('<4d', *w)).hexdigest() for w in (A, B))
    port = dict(kind='rns.ct', ctx='ctx0', keyset='ks0', ncomp=2, domain='ntt')
    assert m['interface']['inputs'] == [dict(port, basis=list(Q), scale_bits=scale_bits(TOP))] * 2
    assert m['interface']['outputs'] == [dict(port, basis=list(Q[:2]), scale_bits=SCALE[case])]
    body = block(artifact.module)
    assert counts(body) == [4, 2, 0]
    n = len(ops(body, 'rns.rescale_last'))
    assert n == (4 if case == 'early' else 2)
    return dict(scale=SCALE[case], rescale=n, root=artifact.root_digest)


def compiler(backend, *, isolated=False):
    from hefra.stage2 import compile_stage2_cpu, compile_stage2_cuda
    if backend == 'cpu':
        return compile_stage2_cpu, {}
    assert backend == 'sm80'
    if not shutil.which(os.environ.get('HEFRA_NVCC', 'nvcc')):
        pytest.fail('NOT_RUN: SM80 acceptance requires real offline nvcc')
    from test_stage2_cuda import TARGET
    options = dict(async_queues=False, pack_slabs=False, fuse_pointwise_nvptx=False) if isolated else {}
    return compile_stage2_cuda, dict(hw_query=TARGET[80], **options)


class Experiment:
    """One fresh Stage 1 per policy. Registrations and approvals come only from the driver."""
    def __init__(self, options):
        self.options = options
        self.out = options.out
        self.artifacts = {}
        self.pins = None
        if options.pins is not None:
            self.pins = json.loads(options.pins.read_text(), object_pairs_hook=distinct)
            assert self.pins.keys() == {'approved_roots', 'approved_cpu'}
            assert self.pins['approved_roots'].keys() == set(CASES)

    def log(self, event, **fields):
        with (self.out/'observations.jsonl').open('a') as stream:
            print(json.dumps(dict(event=event, **fields), allow_nan=False), file=stream)

    def prepare(self):
        from benchmarks.rns_fusion_demo.model import CASES as cases, PASS, build
        from hefra.stage1 import compile_stage1, verify_rns_artifact
        assert cases == CASES and PASS == CONTRACT
        for case in CASES:
            model, ctx, profile = build(case)
            dest = self.out/case
            dest.mkdir()
            made = compile_stage1(model, dest/'model.s1', context=ctx, profile=profile)
            reopened = verify_rns_artifact(made.root)
            assert made.module.operation.verify() and made.root_digest == reopened.root_digest
            self.log('stage1', case=case, **check_stage1(reopened, case))
            if self.pins is not None:
                assert reopened.root_digest == self.pins['approved_roots'][case], (case, 'unapproved Stage 1')
            self.artifacts[case] = reopened
        assert len({a.root_digest for a in self.artifacts.values()}) == 3

    def compile(self, case, backend, name, *, research, isolated=False, **options):
        from hefra.stage2 import inspect_bundle
        artifact = self.artifacts[case]
        before = snapshot(artifact)
        directory = self.out/name
        directory.mkdir(parents=True)
        run, target = compiler(backend, isolated=isolated)
        if self.pins is not None:
            options['expected_stage1_sha256'] = self.pins['approved_roots'][case]
        report = {}
        try:
            path = run(artifact, directory/'model.hefra', param_store_dir=directory/'params',
                       ir_dump_dir=directory/'ir', report=report, **target, **options)
        finally:
            assert snapshot(artifact) == before, (name, 'modified Stage 1')
        assert path == directory/'model.hefra'
        plan, = inspect_bundle(path)['plans'].values()
        md = plan['metadata']
        check_status(md, research)
        assert md['resources']['device_kind'] == ('cpu' if backend == 'cpu' else 'cuda')
        if backend == 'sm80':
            assert md['resources']['target_sm'] == 80
        self.log('compiled', name=name, root=artifact.root_digest, status=md['numerical_status'],
                 features=md['feature_bits'], **identity(directory))
        return directory, report

    def replay(self, programs):
        from hefra.stage2 import run_cpu_bundle
        observed = dict(roots={case: a.root_digest for case, a in self.artifacts.items()},
                        cpu={name: identity(self.out/name) for name in programs})
        (self.out/'observed.json').write_text(json.dumps(observed, indent=2) + '\n')
        if self.pins is None:
            pytest.fail('NOT_RUN: no CPU authorization; independently review a release and rerun with --pins')
        approved = self.pins['approved_cpu']
        assert approved == observed['cpu'], 'CPU package/parameter approval mismatch'
        rows = {}
        for name, research in programs.items():
            directory = self.out/name
            path = directory/'model.hefra'
            pin = bytes.fromhex(approved[name]['bundle'])
            options = dict(residue_format=U64, allowlist=BUILTINS, output_words=32, param_store_dir=directory/'params')
            for trial in (0, 1):
                xs, *_ = inputs(name.split('/')[0], trial)
                if trial == 0:
                    bad = bytes([pin[0] ^ 1]) + pin[1:]
                    with pytest.raises(RuntimeError, match='bundle SHA-256'):
                        run_cpu_bundle(path, *xs, bundle_sha256=bad, allow_research=research, **options)
                    if research:
                        with pytest.raises(RuntimeError, match='hefra_bundle_verify'):
                            run_cpu_bundle(path, *xs, bundle_sha256=pin, **options)
                result, _, stats = run_cpu_bundle(path, *xs, bundle_sha256=pin, allow_research=research, **options)
                key = f'{name}/{trial}'
                row = rows[key] = dict(words=list(result), live=stats.live_allocations)
                self.log('cpu', key=key, **row)
                row['sha'] = word_digest(row['words'])
        errors = check_trials(programs, rows)
        for key, error in errors.items():
            self.log('verified', key=key, sha=rows[key]['sha'], max_error=error)


@pytest.fixture(name='experiment', scope='session')
def demo_fixture(request):
    yield from demo_experiment(request)


def demo_experiment(request, *, subdir=None):
    options = getattr(request.config, 'rns_demo', None)
    if options is None:
        pytest.skip('dedicated profile only: tests/run_rns_demo_tests.py --allow-research')
    assert options.allow_research is True
    run = Experiment(options)
    if subdir:
        run.out = run.out / subdir
        run.out.mkdir()
    run.prepare()
    original = {case: snapshot(a) for case, a in run.artifacts.items()}
    yield run
    from hefra.stage1 import verify_rns_artifact
    for case, a in run.artifacts.items():
        assert snapshot(a) == original[case]
        reopened = verify_rns_artifact(a.root)
        assert reopened.root_digest == a.root_digest and reopened.module.operation.verify()
