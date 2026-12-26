"""Gate 1A file witnesses, independent of any model or frontend."""
from dataclasses import replace
import errno
import json
import math
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile
import time

import pytest

from hefra.cache import ContentStore, PackWriter
from test_s2c_real import _ctx
from test_stage1_b47_gates import B, D, _ct, _plan, _small

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


@pytest.fixture(autouse=True)
def no_gate_fallback(monkeypatch):
    _check_native(monkeypatch)


def _check_native(patch):
    from hefra.stage1 import _cpp_stage1 as cpp
    analyze = cpp.analyze

    def checked(*args, **kwargs):
        result = analyze(*args, **kwargs)
        assert result is not None, 'unexpected Gate 1A fallback to Python'
        return result

    patch.setattr(cpp, 'analyze', checked)


def _report(a):
    # Compare separate traces by definition order, including signed zero and
    # infinity. MLIR handles themselves are only comparable within one trace.
    from hefra.stage1._cpp_stage1 import _bits
    assert not a.pending
    return (a.conclusion, a.conditional_conclusion, a.diagnostic,
            [(_bits(b.lo), _bits(b.hi), _bits(b.error), b.coeffs) for b in a.bounds.values()])


def _polynomial(ctx, source):
    from hefra.dsl import fhe, fhe_func
    s = ctx.divisor(5)

    @fhe_func(logN=16, input_types=[_ct(5, s)])
    def graph(x):
        square = fhe.rescale_next(fhe.relin(fhe.square(x)))
        y = fhe.sub(fhe.mod_drop(x, 4), square)
        one = fhe.encode(fhe.const_raw('one', **source), scale=D*ctx.divisor(4)/s)
        return fhe.bootstrap(fhe.rescale_next(fhe.mul_plain(y, one)), target_level=21, real_projection=True)

    return graph


def _entry(module, analysis):
    block, = (fn.regions[0].blocks[0] for fn in module.body.operations if len(fn.regions[0].blocks))
    call, = (op for op in block.operations if op.operation.name == 'func.call')
    b = analysis.bounds[call.operands[0]]
    assert (b.lo, b.hi, b.magnitude) == (-.5625, .75, .75)
    assert analysis.conclusion == analysis.conditional_conclusion == 'Unknown'
    assert 'bootstrap accuracy is not certified' in analysis.diagnostic
    return _report(analysis)


def _rejection(invoke, upper):
    from hefra.stage1 import PlanningUnsat
    with pytest.raises(PlanningUnsat) as err:
        invoke()
    text = str(err.value)
    expected = 'interval=[-2.25, 1.5], max_abs=2.25' if upper == 1.5 else 'interval=[-4, 2], max_abs=4'
    assert 'UNSAT: bootstrap input outside reference domain at site 0, input %' in text
    assert text.endswith(expected + '. Required max_abs <= 1 (max_abs_input). '
                         'A conservative upper bound above the limit does not prove an actual input is out of domain.')
    return text


def test_q43p11_independent_store_and_bare_path(tmp_path):
    from hefra.stage1 import PlanningUnsat, Profile, verify_fhe_crypto_contract
    from hefra.stage1._native_bootstrap_plan import BootstrapBindings, BootstrapTrial
    from hefra.stage1._native_bootstrap_strategy import BootstrapProposal, C2S_BASE
    ctx, profile = _ctx(), Profile(drift_band=12., E_max=1.e-8)
    data = struct.pack('<d', 1.)*(ctx.N//2)
    path = tmp_path/'one'
    path.write_bytes(data)
    store = ContentStore(tmp_path/'raw')
    store.put_bytes(data)
    proposal = BootstrapProposal(C2S_BASE, 's2c_q43_real_k17', 1., '0'*64, input_level=3)
    trial = BootstrapTrial(proposal.contract(ctx), ())
    m, raw = _plan(_polynomial(ctx, dict(path=path)), ctx, profile=profile, bootstrap_profile=trial,
                   allow_research=True)
    block, = (fn.regions[0].blocks[0] for fn in m.body.operations if len(fn.regions[0].blocks))
    bindings = BootstrapBindings(tuple(trial.plans))
    bindings = replace(bindings, input_digest=bindings.origins(block))

    def verify(upper, sources=raw, storage=None):
        return verify_fhe_crypto_contract(m, ctx, profile, input_bounds={0: [0., upper]},
                                          raw_sources=sources, raw_store=storage, bootstrap_profile=bindings,
                                          allow_research=True, warn=False)

    with pytest.raises(PlanningUnsat, match=r'unknown/unbounded.*fhe.const_raw.*no inline data') as bare:
        verify(.75)
    print('bare path:', bare.value)
    path.unlink()  # the Gate must never reopen the author path
    inline = {'one': data}
    assert _entry(m, verify(.75, inline)) == _entry(m, verify(.75, raw, store)) == _entry(m, verify(.75, None, store))
    for upper in (1.5, 2.):
        assert _rejection(lambda: verify(upper, inline), upper) == _rejection(lambda: verify(upper, raw, store), upper)


@pytest.mark.parametrize('upper', [.75, 1.5, 2.])
def test_q43p11_compile_path_matches_data(tmp_path, upper):
    # The registered Q43 strategy requires a fresh native extension profile.
    subprocess.run([sys.executable, str(Path(__file__).resolve()), 'q43', str(tmp_path), str(upper)], check=True)


def _compile_q43(tmp_path, monkeypatch, upper):
    from hefra._build.build import build_native
    build_native(extensions='benchmarks/ckks_bootstrap')
    from hefra.bench.ckks_bootstrap import register_passes
    from hefra.stage1 import NumericWarning, Profile, native
    register_passes()
    _check_native(monkeypatch)
    ctx = _ctx()
    data = struct.pack('<d', 1.)*(ctx.N//2)
    path = tmp_path/'one'
    path.write_bytes(data)
    original, reports = native.verify_fhe_crypto_contract, []

    def observe(m, *args, **options):
        result = original(m, *args, **options)
        reports.append((options.get('warn', True), _entry(m, result)))
        return result

    monkeypatch.setattr(native, 'verify_fhe_crypto_contract', observe)
    results = []
    for source in (dict(path=path), dict(data=data)):
        reports.clear()
        # Release the multi-GiB Q43 plaintext pack before the second compile.
        with tempfile.TemporaryDirectory(dir=tmp_path) as work:
            root = Path(work)/'model.s1'

            def build():
                return native.compile_stage1(_polynomial(ctx, source), root, context=ctx, allow_research=True,
                                             profile=Profile(drift_band=12., E_max=1.e-8),
                                             input_bounds={0: [0., upper]},
                                             bootstrap_passes=['bench-ckks-bootstrap-s2c-real{k=17}'])

            if upper == .75:
                with pytest.warns(NumericWarning, match='bootstrap accuracy is not certified'):
                    art = build()
                assert art.manifest['numerical_status'] == art.manifest['conditional_status'] == 'Unknown'
                assert art.manifest['bootstrap']['plans'][0]['proposal']['template'] == 's2c_q43_real_k17'
                assert [warn for warn, _ in reports] == [False, True]
                assert reports[0][1] == reports[1][1]
                results.append(reports[1][1])
                print(next(iter(source)), upper, 'trial + final interval=[-0.5625, 0.75] max_abs=0.75 Unknown')
            else:
                results.append(_rejection(build, upper))
                assert not root.exists()
                print(next(iter(source)), upper, results[-1])
    assert results[0] == results[1]


def _signed():
    return replace(_ctx(), N=512, security_profile='test-only-ternary')


def _weight(path=None, *, data=None):
    from hefra.dsl import fhe, fhe_func

    @fhe_func(logN=9, input_types=[_ct(3, D)], input_bounds={'x': [0., .25]})
    def graph(x):
        return x + fhe.const_raw('w', path=path, data=data)

    return graph


@pytest.mark.parametrize('packed', [False, True])
@pytest.mark.parametrize('fault', ['digest', 'short', 'long', 'symlink', 'missing', 'fifo'])
def test_store_rejects_damaged_blob(tmp_path, packed, fault):
    from hefra._native.compiler_abi import CompilerNativeError
    from hefra.stage1 import Stage1Error, _cpp_stage1 as cpp, verify_fhe_crypto_contract
    ctx, path = _signed(), tmp_path/'w'
    data = struct.pack('<d', .125)*256
    path.write_bytes(data)
    m, raw = _plan(_weight(path), ctx)
    store = ContentStore(tmp_path/'raw')
    if packed:
        with PackWriter(store.directory) as writer:
            writer.put_bytes(b'prefix')
            h = writer.put_bytes(data)
    else:
        h = store.put_bytes(data)
    file, offset, size = store.open_range(h, len(data))
    original = file.read_bytes()
    file.unlink()
    if fault == 'digest':
        file.write_bytes(original[:offset] + bytes(size))
    elif fault == 'short':
        file.write_bytes(original[:-1])
    elif fault == 'long':
        file.write_bytes(original + b'!')
    elif fault == 'symlink':
        target = tmp_path/'alias'
        target.write_bytes(original)
        file.symlink_to(target)
    elif fault == 'fifo':
        os.mkfifo(file)
    with pytest.raises(Stage1Error, match='^constant content mismatch$') as rejected:
        verify_fhe_crypto_contract(m, ctx, raw_sources=raw, raw_store=store)
    if cpp.backend() != 'python':
        assert isinstance(rejected.value.__cause__, CompilerNativeError)


def test_later_missing_blob_does_not_hide_earlier_nonfinite(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Stage1Error, verify_fhe_crypto_contract
    ctx, store = _signed(), ContentStore(tmp_path/'raw')

    @fhe_func(logN=9, input_types=[_ct(3, D)])
    def graph(x):
        a = fhe.const_raw('bad', data=struct.pack('<d', math.nan)*256)
        b = fhe.const_raw('missing', data=bytes(2048))
        return x + a + b

    m, raw = _plan(graph, ctx)
    store.put_bytes(raw['bad'])
    with pytest.raises(Stage1Error, match='^nonfinite inline raw value$'):
        verify_fhe_crypto_contract(m, ctx, raw_store=store)


@pytest.mark.parametrize('bad', [math.inf, -math.inf, math.nan])
def test_nonfinite_with_correct_digest(tmp_path, bad):
    from hefra.stage1 import Stage1Error, compile_stage1, verify_fhe_crypto_contract
    ctx, path = _signed(), tmp_path/'nonfinite'
    data = bytes(255*8) + struct.pack('<d', bad)
    path.write_bytes(data)
    graph = _weight(path)
    store = ContentStore(tmp_path/'raw')
    store.put_bytes(data)
    m, raw = _plan(graph, ctx)
    for sources, storage in ((raw, store), ({'w': data}, None)):
        with pytest.raises(Stage1Error, match='^nonfinite inline raw value$'):
            verify_fhe_crypto_contract(m, ctx, raw_sources=sources, raw_store=storage)
    with pytest.raises(Stage1Error, match='^nonfinite inline raw value$'):
        compile_stage1(graph, tmp_path/'bad', context=ctx)
    assert not (tmp_path/'bad').exists()


def test_raw_store_requires_sealed_pack_or_content_store(tmp_path):
    from hefra.stage1 import Stage1Error, verify_fhe_crypto_contract
    ctx, path = _signed(), tmp_path/'w'
    path.write_bytes(struct.pack('<d', .125)*256)
    m, raw = _plan(_weight(path), ctx)
    with PackWriter(tmp_path/'pack') as writer:
        writer.put_bytes(path.read_bytes())
        for wrong in (writer, path, {}, object()):
            with pytest.raises(Stage1Error, match='sealed'):
                verify_fhe_crypto_contract(m, ctx, raw_store=wrong, raw_sources=raw)
    a = verify_fhe_crypto_contract(m, ctx, raw_store=writer, raw_sources=raw)
    assert a.conclusion == 'Verified'
    with pytest.raises(Stage1Error, match='constant content mismatch'):
        verify_fhe_crypto_contract(m, ctx, raw_sources={'w': bytes(2048)}, raw_store=writer)


def test_one_raw_id_cannot_name_two_valid_store_entries(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Stage1Error, verify_fhe_crypto_contract
    ctx, store = _signed(), ContentStore(tmp_path/'raw')

    @fhe_func(logN=9, input_types=[_ct(3, D)])
    def graph(x):
        a = fhe.const_raw('a', data=struct.pack('<d', .125)*256)
        b = fhe.const_raw('b', data=struct.pack('<d', .25)*256)
        return x + a + b

    m, raw = _plan(graph, ctx)
    for data in raw.values():
        store.put_bytes(data)
    a, b = (op for op in m.body.operations[0].regions[0].blocks[0].operations
            if op.operation.name == 'fhe.const_raw')
    b.attributes['raw_id'] = a.attributes['raw_id']
    with pytest.raises(Stage1Error, match='constant content mismatch'):
        verify_fhe_crypto_contract(m, ctx, raw_store=store)


@pytest.mark.parametrize('trace,cache', [(False, False), (False, True), (True, False), (True, True)])
def test_compile_uses_snapshot_even_after_source_changes(tmp_path, monkeypatch, trace, cache):
    from hefra.stage1 import native
    data, path = struct.pack('<d', .125)*256, tmp_path/'w'
    path.write_bytes(data)
    graph = _weight(path)
    source = graph.trace() if trace else graph
    select = native._select_plan

    def mutate(*args, **kwargs):
        path.write_bytes(bytes(len(data)))
        return select(*args, **kwargs)

    monkeypatch.setattr(native, '_select_plan', mutate)
    a = native.compile_stage1(source, tmp_path/'a', context=_signed(), cache_dir=tmp_path/'cache' if cache else None)
    ref, = a.manifest['raw_blobs']
    assert a.manifest['numerical_status'] == 'Verified'
    assert ContentStore(a.root/'raw').read_bytes(ref['sha256'], ref['byte_len']) == data != path.read_bytes()


@pytest.mark.parametrize('packed', [False, True])
def test_disjoint_masks_tighten_and_share_shard(tmp_path, monkeypatch, packed):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import native, _cpp_stage1 as cpp
    ctx = _signed()
    masks = [struct.pack('<dd', .5, 0.)*128, struct.pack('<dd', 0., .5)*128]
    paths = [tmp_path/'a', tmp_path/'b']
    for path, mask in zip(paths, masks, strict=True):
        path.write_bytes(mask)

    def graph(file):
        @fhe_func(logN=9, input_types=[_ct(3, D)], input_bounds={'x': [0., .25]})
        def masked(x):
            for i in range(2):
                source = dict(path=paths[i]) if file else dict(data=masks[i])
                x = x + fhe.const_raw(f'm{i}', **source)
            return x
        return masked

    monkeypatch.setenv('HEFRA_PACK_THRESHOLD', '0' if packed else 'off')
    verify, run, results, files = native.verify_fhe_crypto_contract, cpp.run, [], []

    def record(phase, module, control, sources=()):
        if control.startswith(b'HFA1'):
            files.extend(s for s in sources if type(s) is tuple)
        return run(phase, module, control, sources)

    def observe(module, *args, **options):
        result = verify(module, *args, **options)
        out = module.body.operations[0].regions[0].blocks[0].operations[-1].operands[0]
        # Scalar addition alone gives [0, 1.25].
        assert .49 < result.bounds[out].lo <= .5 and .75 <= result.bounds[out].hi < .76
        results.append(_report(result))
        return result

    monkeypatch.setattr(cpp, 'run', record)
    monkeypatch.setattr(native, 'verify_fhe_crypto_contract', observe)
    for file in (True, False):
        native.compile_stage1(graph(file), tmp_path/str(file), context=ctx)
    assert len(results) == 2 and results[0] == results[1]
    if cpp.backend() != 'python':
        assert len(files) == 2 and len({fd for fd, _, _ in files}) == (1 if packed else 2)
        assert [offset for _, offset, _ in files] == [0, len(masks[0]) if packed else 0]


@pytest.mark.parametrize('valid', [True, False])
def test_closed_rescale_pair_uses_exact_file_witness(tmp_path, valid):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import PlanningUnsat, compile_stage1, verify_fhe_crypto_contract
    ctx, path = _small(), tmp_path/'one'
    q = ctx.working_prime_universe
    data = struct.pack('<4d', 1., 1., 1. if valid else math.nextafter(1., 2.), 1.)
    path.write_bytes(data)
    store = ContentStore(tmp_path/'raw')
    store.put_bytes(data)

    @fhe_func(logN=3, input_types=[_ct(4, B)], input_bounds={'x': [-.5, .5]})
    def graph(x):
        unit = fhe.encode(fhe.const_raw('one', path=path), scale=q[-1]*q[-2]/B)
        lift = fhe.mul_plain(fhe.relin(fhe.square(x)), unit)
        return fhe.rescale_next(fhe.rescale_next(lift))

    m, raw = _plan(graph, ctx)
    with pytest.raises(PlanningUnsat, match='drift band'):
        verify_fhe_crypto_contract(m, ctx, raw_sources=raw)
    if valid:
        a = verify_fhe_crypto_contract(m, ctx, raw_sources=raw, raw_store=store)
        b = verify_fhe_crypto_contract(m, ctx, raw_sources={'one': data})
        assert _report(a) == _report(b)
        assert compile_stage1(graph, tmp_path/'out', context=ctx).manifest['numerical_status'] == 'Verified'
    else:
        with pytest.raises(PlanningUnsat, match='drift band'):
            verify_fhe_crypto_contract(m, ctx, raw_sources=raw, raw_store=store)
        with pytest.raises(PlanningUnsat, match='drift band'):
            compile_stage1(graph, tmp_path/'out', context=ctx)


def test_loose_store_bounded_fds_and_borrowed_cursors(tmp_path, monkeypatch):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import _cpp_stage1 as cpp, verify_fhe_crypto_contract
    ctx, store = _signed(), ContentStore(tmp_path/'loose', durable=False)

    @fhe_func(logN=9, input_types=[_ct(3, D)])
    def graph(x):
        for i in range(96):
            data = struct.pack('<dd', (i+1)/256., -.125)*128
            x = x + fhe.const_raw(f'w{i}', data=data)
        return x

    m, raw = _plan(graph, ctx)
    for data in raw.values():
        store.put_bytes(data)
    expected = verify_fhe_crypto_contract(m, ctx, raw_sources=raw)
    run, observed = cpp.run, []

    def inspect(phase, module, control, sources):
        assert all(type(span) is tuple for span in sources)
        before = {fd: os.lseek(fd, 0, os.SEEK_CUR) for fd, _, _ in sources}
        observed.append(len(before))
        report = run(phase, module, control, sources)
        assert all(os.lseek(fd, 0, os.SEEK_CUR) == off for fd, off in before.items())
        return report

    monkeypatch.setattr(cpp, 'run', inspect)
    old = resource.getrlimit(resource.RLIMIT_NOFILE)
    limit = max(32, len(os.listdir('/proc/self/fd')) + 16)
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (limit, old[1]))
        for _ in range(3):
            assert cpp.same_analysis(expected, verify_fhe_crypto_contract(m, ctx, raw_store=store))
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, old)
    if cpp.backend() != 'python':
        assert len(observed) == 3 and max(observed) <= limit//4 + 1 < len(raw)
        print('loose files:', len(raw), 'RLIMIT_NOFILE:', limit, 'borrowed fds:', observed)


def test_final_gate_reauthenticates_trial_file(tmp_path, monkeypatch):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import BootstrapProfile, Profile, Stage1Error, native
    from test_bootstrap_native import _context
    from test_bootstrap_oracle import SCALE, toy_context
    path = tmp_path/'weight'
    path.write_bytes(struct.pack('<d', .125)*4)

    @fhe_func(logN=3, input_types=[_ct(0, SCALE)], input_bounds={'x': [0., .5]})
    def graph(x):
        return fhe.bootstrap(x + fhe.const_raw('w', path=path), target_level=2)

    original, gates = native.verify_fhe_crypto_contract, []

    def replace_blob(m, *args, **kwargs):
        gates.append(kwargs.get('warn', True))
        if gates[-1]:
            blob, = kwargs['raw_store'].directory.glob('*.bin')
            blob.unlink()
            blob.write_bytes(bytes(32))
        return original(m, *args, **kwargs)

    monkeypatch.setattr(native, 'verify_fhe_crypto_contract', replace_blob)
    with pytest.raises(Stage1Error, match='constant content mismatch'):
        native.compile_stage1(graph, tmp_path/'bad', context=_context(toy_context(8)),
                              profile=Profile(bottom_scale=SCALE), bootstrap_profile=BootstrapProfile(4),
                              cache_dir=tmp_path/'cache')
    assert gates == [False, True] and not (tmp_path/'bad').exists()


def test_cache_separates_snapshot_and_v2_visibility(tmp_path):
    from hefra.stage1 import NumericWarning, compile_stage1, verify_stage1_artifact
    path = tmp_path/'w'
    path.write_bytes(struct.pack('<d', .125)*256)
    options = dict(context=_signed(), cache_dir=tmp_path/'cache', racy_window_ns=0)
    graph = _weight(path)
    a = compile_stage1(graph, tmp_path/'cold', **options)
    b = compile_stage1(graph, tmp_path/'warm', **options)
    assert not a.cache_hit and b.cache_hit and a.root_digest == b.root_digest
    assert a.manifest['numerical_status'] == 'Verified'
    alias = tmp_path/'same-data'
    alias.write_bytes(path.read_bytes())
    assert compile_stage1(_weight(alias), tmp_path/'alias', **options).cache_hit
    inline = compile_stage1(_weight(data=path.read_bytes()), tmp_path/'inline', **options)
    assert not inline.cache_hit and inline.manifest['cache_key'] != a.manifest['cache_key']
    with pytest.warns(NumericWarning, match='Unknown'):
        v2 = compile_stage1(graph, tmp_path/'v2', preserve_fhe=True, **options)
    assert not v2.cache_hit and v2.manifest['cache_key'] != a.manifest['cache_key']
    assert v2.manifest['raw_blobs'][0]['inline'] is False
    assert verify_stage1_artifact(v2.root).manifest['numerical_status'] == 'Unknown'
    path.write_bytes(struct.pack('<d', .25)*256)
    assert not compile_stage1(graph, tmp_path/'changed', **options).cache_hit


@pytest.mark.parametrize('cache', [False, True])
def test_reject_symbolic_source_during_snapshot(tmp_path, cache):
    from hefra.stage1 import compile_stage1
    path = tmp_path/'weight'
    path.write_bytes(bytes(2048))
    alias = tmp_path/'link'
    alias.symlink_to(path)
    with pytest.raises(OSError) as rejected:
        compile_stage1(_weight(alias), tmp_path/'out', context=_signed(), cache_dir=tmp_path/'cache' if cache else None)
    assert rejected.value.errno == errno.ELOOP
    assert not (tmp_path/'out').exists()


@pytest.mark.parametrize('packed', [False, True])
@pytest.mark.parametrize('late', [False, True])
def test_cached_witness_must_still_match(tmp_path, packed, late, monkeypatch):
    from hefra.stage1 import Stage1Error, native
    monkeypatch.setenv('HEFRA_PACK_THRESHOLD', '0' if packed else 'off')
    path, cache = tmp_path/'weight', tmp_path/'cache'
    path.write_bytes(struct.pack('<d', .125)*256)
    graph = _weight(path)
    a = native.compile_stage1(graph, tmp_path/'cold', context=_signed(), cache_dir=cache)
    dest = cache/'stage1'/a.manifest['cache_key']/'raw'
    blob, = dest.glob('*.pack' if packed else '*.bin')
    publish = native._publish

    def replace_payload():
        blob.unlink()
        blob.write_bytes(bytes(2048))

    def raced(*args, **kwargs):
        assert kwargs['hit']
        replace_payload()
        return publish(*args, **kwargs)

    if late:
        monkeypatch.setattr(native, '_publish', raced)
    else:
        replace_payload()
    with pytest.raises(Stage1Error, match='constant content mismatch'):
        native.compile_stage1(graph, tmp_path/'bad', context=_signed(), cache_dir=cache)
    assert not (tmp_path/'bad').exists()


def test_sealed_snapshot_and_late_planner_literals(tmp_path, monkeypatch):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import compile_stage1
    monkeypatch.setenv('HEFRA_PACK_THRESHOLD', '0')
    path = tmp_path/'weight'
    path.write_bytes(struct.pack('<d', .125)*256)

    @fhe_func(logN=9, input_types=[_ct(3, D)], input_bounds={'x': [0., .25]})
    def graph(x):
        y = x + fhe.const_raw('w', path=path)
        return fhe.poly_eval(y, [.25, 1.])

    artifact = compile_stage1(graph, tmp_path/'mixed', context=_signed())
    store = ContentStore(artifact.root/'raw')
    refs = artifact.manifest['raw_blobs']
    assert len(refs) >= 2 and len(store.packed_ranges()) >= 2
    values = {r['raw_id']: store.read_bytes(r['sha256'], r['byte_len']) for r in refs}
    assert values['w'] == path.read_bytes()


def _memory_graph(root, source, count):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import fhe_expand_and_inline, fhe_level_and_scale_plan, verify_fhe_crypto_contract

    @fhe_func(logN=16, input_types=[_ct(3, D)])
    def chain(x):
        for i in range(count):
            path = root/f'w{i}'
            data = dict(path=path) if source == 'path' else dict(data=path.read_bytes())
            x = x + fhe.const_raw(f'w{i}', **data)
        return x

    def kib(field):
        return int(next(s.split()[1] for s in Path('/proc/self/status').read_text().splitlines()
                        if s.startswith(field + ':')))

    ctx = _ctx()
    start = time.perf_counter()
    base = kib('VmRSS')
    with PackWriter(root/('pack-'+source)) as writer:
        module, raw = chain.trace(store=writer)
    fhe_expand_and_inline(module, ctx, raw_sources=raw)
    fhe_level_and_scale_plan(module, ctx, raw_sources=raw)
    gate = time.perf_counter()
    result = verify_fhe_crypto_contract(module, ctx, raw_sources=raw, raw_store=writer if source == 'path' else None)
    finish = time.perf_counter()
    return dict(report=_report(result), base_kib=base, peak_kib=kib('VmHWM'), gate_s=finish-gate,
                total_s=finish-start, retained_bytes=sum(len(x) for x in raw.values() if type(x) is bytes))


def test_live_window_rss_and_reports(tmp_path):
    # Fresh processes so a preceding large compile cannot dominate VmHWM.
    count = 128
    for i in range(count):
        (tmp_path/f'w{i}').write_bytes(struct.pack('<dd', (i+1)/512., -.125)*16384)
    results, reports = {}, []
    for source in ('path', 'data'):
        out = tmp_path/(source+'.json')
        subprocess.run([sys.executable, str(Path(__file__).resolve()), str(out), source, str(count)],
                       env=dict(os.environ, HEFRA_COMPILE_MEMORY_MIB='4'), check=True)
        result = results[source] = json.loads(out.read_text())
        reports.append(result.pop('report'))
        print('32 MiB', source, result)
    assert reports[0] == reports[1] and len(reports[0][3]) >= 3*count
    assert results['path']['retained_bytes'] == 0 and results['data']['retained_bytes'] == count*(256 << 10)
    assert results['path']['peak_kib'] < results['data']['peak_kib']


if __name__ == '__main__':
    with pytest.MonkeyPatch.context() as patch:
        if sys.argv[1] == 'q43':
            _compile_q43(Path(sys.argv[2]), patch, float(sys.argv[3]))
        else:
            _check_native(patch)
            output = Path(sys.argv[1])
            output.write_text(json.dumps(_memory_graph(output.parent, sys.argv[2], int(sys.argv[3]))))
