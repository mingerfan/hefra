"""B4.6.0: native strategy selection, whole-graph rollback and plan replay."""
from hashlib import sha256
import json
import os

import pytest

from test_bootstrap_contract import _model
from test_bootstrap_native import _context
from test_bootstrap_oracle import SCALE, toy_context

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')
DENSE, FFT = 'hefra-bootstrap-dense', 'hefra-bootstrap-radix2'


def _options(*strategies, remaining=2):
    from hefra.stage1 import Profile
    return dict(context=_context(toy_context(8, remaining)), profile=Profile(bottom_scale=SCALE),
                bootstrap_passes=list(strategies))


def _plans(a):
    return a.manifest['bootstrap']['plans']


def test_automatic_target_backtracks_on_real_continuation(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import NumericWarning, PlanningUnsat, compile_stage1, scale_bits

    def program(target):
        @fhe_func(logN=3, input_bounds={'x': .5})
        def graph(x: fhe.Ciphertext):
            y = fhe.bootstrap(x, target_level=target)
            w = y**4
            return y, w, fhe.bootstrap(w, target_level=1)
        return graph

    opts = _options(FFT, DENSE, remaining=3)
    # Three layers survive the isolated refresh, but x^4 would then land at
    # level 1, not the next lift's required level 0. A fixed target must fail.
    with pytest.raises(PlanningUnsat, match='level 0'):
        compile_stage1(program(3), tmp_path/'fixed', **opts)
    with pytest.warns(NumericWarning, match='bootstrap'):
        a = compile_stage1(program(None), tmp_path/'auto', **opts)
    assert not (tmp_path/'fixed').exists()
    first, second = _plans(a)
    assert first['proposal']['strategy'] == second['proposal']['strategy'] == DENSE
    assert (first['target_level'], second['target_level']) == (2, 1)
    y, w, again = a.manifest['interface']['outputs']
    assert first['schedule'][-1] == [2, y['scale_bits'], 2]
    assert second['schedule'][-1] == [1, again['scale_bits'], 2]
    assert second['input_scale_bits'] == w['scale_bits'] != scale_bits(SCALE)
    assert second['constants_sha256'] != first['constants_sha256']
    assert second['site_id'] != first['site_id']
    assert a.manifest['numerical_status'] == a.manifest['conditional_status'] == 'Unknown'


def test_catalog_downstream_exhaustion_and_shared_input(tmp_path):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import NumericWarning, PrimeCatalog, Stage1Error, compile_stage1

    @fhe_func(logN=3)
    def residual(x: fhe.Ciphertext):
        return fhe.bootstrap(x)**4 + x

    short, long = (_context(toy_context(8, i)) for i in (1, 2))
    opts = _options(DENSE)
    opts['context'] = PrimeCatalog((short, long))
    with pytest.raises(Stage1Error, match='level 0'):
        compile_stage1(residual, tmp_path/'conflict', **opts)

    @fhe_func(logN=3)
    def downstream(x: fhe.Ciphertext):
        return fhe.bootstrap(x)**4

    with pytest.warns(NumericWarning):
        a = compile_stage1(downstream, tmp_path/'continue', **opts)
    assert a.context == long and _plans(a)[0]['target_level'] == 2
    # A nonzero contract makes the projection explicit, leaving the other
    # branch at the original level. The first candidate cannot consume it.
    @fhe_func(logN=3, input_types={'x': '!fhe.ct<ctx=@ctx0, keyset=@alice, level=1, ncomp=2>'})
    def shared(x):
        return x, fhe.bootstrap(x), fhe.bootstrap(x, target_level=1)

    other = DENSE+'{input-level=1}'
    with pytest.warns(NumericWarning):
        a = compile_stage1(shared, tmp_path/'shared', **_options(DENSE, other))
    assert [p['proposal']['input_level'] for p in _plans(a)] == [1, 1]
    assert [len(v['basis']) for v in a.manifest['interface']['outputs']] == [2, 3, 2]
    assert all(k['keyset'] == 'alice' for k in a.manifest['evks'])


@pytest.mark.parametrize('source', ['direct', 'negate', 'offset'])
def test_nonzero_entry_projection_accepts_unpacked_and_forwarded_components(tmp_path, source):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import NumericWarning, Stage1Error, compile_stage1, verify_rns_artifact
    from hefra.stage1._native_artifact import _bootstrap_record
    from test_keyswitch_plan import _rebind
    from test_stage1_native import _ops

    @fhe_func(logN=3, input_bounds={'x': .5},
              input_types={'x': '!fhe.ct<ctx=@ctx0, keyset=@ks0, level=1, ncomp=2>'})
    def graph(x):
        if source == 'offset':  # add_plain replaces c0 but reuses the input c1.
            x = x + .125
        elif source == 'negate':
            x = -x
        return fhe.bootstrap(x)

    with pytest.warns(NumericWarning):
        a = compile_stage1(graph, tmp_path/'entry', **_options(DENSE+'{input-level=1}'))
    assert verify_rns_artifact(a.root).root_digest == a.root_digest
    with a.module.context:
        first, second = [v.operation for v in _ops(a.module, 'rns.drop_limbs')[:2]]
        expected = dict(direct='rns.ct_unpack', negate='rns.poly_neg', offset='rns.poly_add')
        assert first.operands[0].owner.operation.name == expected[source]
        second.operands[0] = first.operands[0]
        a.manifest['bootstrap'] = _bootstrap_record(a.module.body.operations[0].operation, _plans(a))
        _rebind(a, a.manifest)
    with pytest.raises(Stage1Error, match='pre-raise projection mismatch'):
        verify_rns_artifact(a.root)


def test_missing_auxiliary_before_first_site_can_retry(tmp_path):
    from dataclasses import replace
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import NumericWarning, PrimeCatalog, compile_stage1

    @fhe_func(logN=3, input_types={'x': '!fhe.ct<ctx=@ctx0, keyset=@ks0, level=0, ncomp=2>'})
    def graph(x):
        return fhe.bootstrap(fhe.rotate(x, 1))

    options = _options(DENSE)
    valid = options['context']
    options['context'] = PrimeCatalog((replace(valid, ordered_P=()), valid))
    with pytest.warns(NumericWarning):
        a = compile_stage1(graph, tmp_path/'rotate', **options)
    assert a.context == valid


def test_cache_binds_options_order_and_real_domain(tmp_path):
    from hefra.stage1 import NumericWarning, compile_stage1
    tighter = DENSE+'{max-abs-input=0.25}'
    def run(name, *passes):
        return compile_stage1(_model(target=None), tmp_path/name, **_options(*passes), cache_dir=tmp_path/'cache')
    with pytest.warns(NumericWarning):
        a = run('a', tighter, DENSE)  # candidate 0 fails during outer bound analysis
        b = run('b', DENSE, tighter)
        c = run('c', DENSE+'{max-abs-input=0.75}', tighter)
    hit = run('hit', tighter, DENSE)
    assert hit.cache_hit and hit.root_digest == a.root_digest
    assert len({x.manifest['cache_key'] for x in (a, b, c)}) == 3
    assert _plans(a) == _plans(b) and _plans(c) != _plans(b)
    assert _plans(a)[0]['proposal']['strategy'] == DENSE


def test_staged_plaintexts_use_a_separate_immutable_pool(tmp_path, monkeypatch):
    from io import BytesIO
    from hefra.stage1 import native, NumericWarning
    convert = native.convert_fhe_to_rns

    def stage_toy_constants(*args, **kwargs):
        # Exercise the same streaming handoff as bind_constants with N=8
        # payloads. No inline fallback remains available to the serializer.
        result = convert(*args, **kwargs)
        sources = kwargs['raw_sources']
        for name in list(sources):
            if name.startswith('planner_pt_'):
                h = kwargs['staged'].put(BytesIO(sources.pop(name)))
                assert name == 'planner_pt_'+h
        return result

    monkeypatch.setattr(native, 'convert_fhe_to_rns', stage_toy_constants)
    cache = tmp_path/'cache'
    with pytest.warns(NumericWarning):
        a = native.compile_stage1(_model(), tmp_path/'a', cache_dir=cache, **_options(DENSE))
    assert a.manifest['pt_blobs'] and not list((cache/'raw').glob('*.bin'))
    for ref in a.manifest['pt_blobs']:
        name = ref['sha256']+'.bin'
        assert (cache/'pt'/name).samefile(a.root/'pt'/name)


@pytest.mark.parametrize('race', [False, True], ids=['hit', 'concurrent-publisher'])
def test_cache_rejects_valid_but_different_frozen_plan(tmp_path, monkeypatch, race):
    from contextlib import nullcontext
    from hefra.stage1 import native, NumericWarning, Stage1Error
    # Force a key collision. Both artifacts are internally valid, with
    # identical storage and switch choices but different bootstrap contracts.
    cache, key = tmp_path/'cache', 'a'*64
    monkeypatch.setattr(native, 'stage1_key', lambda **kwargs: key)
    with pytest.warns(NumericWarning):
        native.compile_stage1(_model(), tmp_path/'a', cache_dir=cache, **_options(DENSE))
    if race:
        dest = cache/'stage1'/key
        winner = dest.rename(tmp_path/'winner')
        serialize = native.serialize_stage1_artifact

        def publish_first(*args, **kwargs):
            winner.rename(dest)
            return serialize(*args, **kwargs)
        monkeypatch.setattr(native, 'serialize_stage1_artifact', publish_first)
    with pytest.warns(NumericWarning) if race else nullcontext():
        with pytest.raises(Stage1Error, match='cached artifact key mismatch'):
            native.compile_stage1(_model(), tmp_path/'bad', cache_dir=cache, **_options(DENSE+'{max-abs-input=0.75}'))
    assert not (tmp_path/'bad').exists()


def test_unsafe_or_malformed_strategy_does_not_fall_back(tmp_path):
    from hefra.stage1 import BootstrapProfile, Stage1Error, compile_stage1
    base = _options(DENSE)
    for update, msg in ((dict(bootstrap_profile=BootstrapProfile(4)), 'mutually exclusive'),
                        (dict(bootstrap_passes=DENSE), 'ordered'),
                        (dict(bootstrap_passes=[]), 'unverified'),
                        (dict(bootstrap_passes=[lambda: None]), 'one registered'),
                        (dict(bootstrap_passes=[DENSE+',cse']), 'one registered'),
                        (dict(bootstrap_passes=[DENSE, 'cse']), 'research opt-in'),
                        (dict(bootstrap_passes=['cse', DENSE], allow_research=True), 'isolated bootstrap proposal'),
                        (dict(bootstrap_passes=[DENSE+'{max-abs-input=1.5}', DENSE]), 'invalid bootstrap proposal'),
                        (dict(bootstrap_passes=[DENSE+'{verified=true}', DENSE]), 'failed during propose')):
        with pytest.raises(Stage1Error, match=msg):
            compile_stage1(_model(), tmp_path/'bad', **(base | update))
        assert not (tmp_path/'bad').exists()


def test_typed_but_wrong_decomposition_is_a_hard_failure(tmp_path, monkeypatch):
    from hefra.mlir import ir
    from hefra.stage1 import Stage1Error, compile_stage1
    from hefra.stage1._native_bootstrap_strategy import BootstrapContract
    def change_rotation(self, module):
        b = module.body.operations[0].regions[0].blocks[0]
        rotate = next(v.operation for v in b.operations if v.operation.name == 'fhe.rotate')
        rotate.attributes['step'] = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 2)
        assert module.operation.verify()
    monkeypatch.setattr(BootstrapContract, 'rewrite', change_rotation)
    with pytest.raises(Stage1Error, match='ideal template expression'):
        compile_stage1(_model(), tmp_path/'bad', **_options(DENSE, DENSE))
    assert not (tmp_path/'bad').exists()


def test_post_planning_pass_cannot_redirect_a_site(tmp_path, monkeypatch):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import Stage1Error, compile_stage1, native

    @fhe_func(logN=3)
    def two(x: fhe.Ciphertext, y: fhe.Ciphertext):
        return fhe.bootstrap(x), fhe.bootstrap(y)

    def redirect(module, pipeline):
        assert pipeline == 'redirect'
        b = module.body.operations[-1].regions[0].blocks[0]
        b.operations[0].operation.operands[0] = b.arguments[1]
        assert module.operation.verify()

    monkeypatch.setattr(native, '_run', redirect)
    with pytest.raises(Stage1Error, match='input SSA changed'):
        compile_stage1(two, tmp_path/'redirect', **_options(DENSE), extra_passes=['redirect'])
    assert not (tmp_path/'redirect').exists()


@pytest.mark.parametrize('n', [8, 16])
def test_named_dense_equals_legacy_expansion(tmp_path, n):
    from hefra.dsl import fhe, fhe_func
    from hefra.stage1 import BootstrapProfile, NumericWarning, Profile, compile_stage1

    @fhe_func(logN=n.bit_length()-1)
    def refresh(x: fhe.Ciphertext):
        return fhe.bootstrap(x)

    opts = dict(context=_context(toy_context(n)), profile=Profile(bottom_scale=SCALE))
    with pytest.warns(NumericWarning):
        named = compile_stage1(refresh, tmp_path/'named', **opts, bootstrap_passes=[DENSE])
        legacy = compile_stage1(refresh, tmp_path/'legacy', **opts, bootstrap_profile=BootstrapProfile(n//2))
    for key in ('interface', 'recipes', 'pt_blobs', 'evks'):
        assert named.manifest[key] == legacy.manifest[key]
    assert named.manifest['bootstrap']['expansion_sha256'] == legacy.manifest['bootstrap']['expansion_sha256']


def test_rebound_artifact_checks_actual_schedule_and_keys(tmp_path):
    from hefra.cache import canonical_json
    from hefra.mlir import ir
    from hefra.stage1 import NumericWarning, Stage1Error, compile_stage1, verify_rns_artifact
    root = tmp_path/'s1'
    with pytest.warns(NumericWarning):
        artifact = compile_stage1(_model(), root, **_options(DENSE))
    # Recompute both outer hashes, so the test reaches the independent RNS
    # plan replay rather than just the generic metadata binding check.
    program = root/'program.rns.mlirbc'
    for field in ('schedule', 'key_requirements', 'input_scale_bits', 'target_level', 'constants_sha256', 'missing'):
        m = json.loads(canonical_json(artifact.manifest))
        del m['program_sha256']
        p, = m['bootstrap']['plans']
        if field == 'missing':
            del m['bootstrap']
        elif field == 'constants_sha256':
            p[field] = '0'*64
        elif field == 'schedule':
            p[field][1][1] = '4000000000000000'
        elif field == 'key_requirements':
            p[field].pop()
        else:
            p[field] = '4000000000000000' if field == 'input_scale_bits' else 1
        with artifact.module.context, program.open('wb') as stream:
            artifact.module.operation.attributes['hefra.handoff_sha256'] = ir.StringAttr.get(sha256(canonical_json(m)).hexdigest())
            artifact.module.operation.write_bytecode(stream)
        m['program_sha256'] = sha256(program.read_bytes()).hexdigest()
        (root/'manifest.json').write_bytes(canonical_json(m))
        with pytest.raises(Stage1Error, match='bootstrap'):
            verify_rns_artifact(root)
