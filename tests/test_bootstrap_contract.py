"""B4 reference domain, recipe authorization, cache and exact complex PTs."""
from dataclasses import replace
import os

import pytest

from oracle import ckks
from test_bootstrap_native import _context
from test_bootstrap_oracle import SCALE, toy_context

pytestmark = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def _model(target=2, level=0):
    from hefra.dsl import fhe, fhe_func
    port = f'!fhe.ct<ctx=@ctx0, keyset=@alice, level={level}, ncomp=2>'

    @fhe_func(logN=3, input_types={'x': port}, input_bounds={'x': .5})
    def refresh(x):
        return fhe.bootstrap(x, target_level=target)

    return refresh


def test_complex_coefficients_single_rounding():
    from hefra.stage1._native_analysis import _small_coeffs
    for n in (8, 16):
        # Exact half ties in both real and imaginary halves, compact packing,
        # and nonsymmetric diagonals where separately rounding real/imag fails.
        for slots, scale in (([.5-1.5j]*(n//2), 1.), ([-1.5+2.5j]*(n//2), 1.),
                             ([1j, -.25+.5j], SCALE), ([complex(j/7, (j-3)/5) for j in range(n//2)], SCALE+1)):
            assert _small_coeffs(slots, scale, n) == tuple(ckks.encode_coeff(slots, scale, N=n))


def test_reference_profile_is_closed():
    from hefra.stage1 import BootstrapProfile, Stage1Error
    for changes in ({'slots': 2}, {'slots': 16}, {'evalmod_degree': 8}, {'double_angle': 0},
                    {'max_abs_input': 1.5}, {'max_abs_input': float('nan')}):
        with pytest.raises(Stage1Error):
            BootstrapProfile(**({'slots': 4} | changes))
    assert (BootstrapProfile(4).depth, BootstrapProfile(8).depth) == (18, 19)


def test_reject_incompatible_refresh_before_publication(tmp_path):
    from hefra.stage1 import BootstrapProfile, Profile, Stage1Error, compile_stage1
    ctx = _context(toy_context(8))
    options = dict(context=ctx, profile=Profile(bottom_scale=SCALE), bootstrap_profile=BootstrapProfile(4))
    for graph, override, msg in (
        (_model(), dict(bootstrap_profile=None), 'unverified bootstrap'),
        (_model(), dict(bootstrap_profile=True), 'BootstrapProfile'),
        (_model(), dict(bootstrap_profile=BootstrapProfile(8)), 'full packing'),
        (_model(), dict(bootstrap_profile=BootstrapProfile(4, max_abs_input=.25)), 'outside reference domain'),
        (_model(level=1), {}, 'level 0'),
        (_model(target=3), {}, 'working depth'),
        (_model(target=0), {}, 'target_level'),
        (_model(), dict(context=replace(ctx, ordered_P=())), 'auxiliary P'),
        (_model(), dict(context=replace(ctx, ordered_P=ctx.ordered_P[:1])), 'auxiliary P'),
        (_model(), dict(context=replace(ctx, catalog='rational')), 'single-prime'),
        (_model(), dict(context=replace(ctx, security_profile='128-bit-ternary')), '128-bit security'),
        (_model(), dict(profile=Profile(bottom_scale=SCALE*4)), 'headroom'),
        (_model(), dict(profile=Profile()), 'working scale'),
        (_model(), dict(profile=Profile(bottom_scale=SCALE, b_min=50)), 'b_min'),
        (_model(), dict(profile=Profile(bottom_scale=SCALE, drift_band=0)), 'outside drift band'),
    ):
        with pytest.raises(Stage1Error, match=msg):
            compile_stage1(graph, tmp_path/'bad.s1', **(options | override))
        assert not (tmp_path/'bad.s1').exists()


def test_gate_replays_private_signature():
    from hefra.mlir import ir
    from hefra.stage1 import (BootstrapProfile, Profile, Stage1Error, fhe_expand_and_inline,
                              fhe_level_and_scale_plan, verify_fhe_crypto_contract)
    ctx = _context(toy_context(8))
    profile, bp = Profile(bottom_scale=SCALE), BootstrapProfile(4)
    module, _ = _model().trace()
    with module.context:
        op = module.body.operations[0].regions[0].blocks[0].operations[0]
        op.attributes['verified'] = ir.BoolAttr.get(True)
        with pytest.raises(Stage1Error, match='unexpected source attributes'):
            fhe_expand_and_inline(module, ctx)
        del op.attributes['verified']
    fhe_expand_and_inline(module, ctx)
    fhe_level_and_scale_plan(module, ctx, profile, bootstrap_profile=bp)
    for wrong in (None, replace(bp, max_abs_input=.75)):
        with pytest.raises(Stage1Error, match='unverified bootstrap declaration'):
            verify_fhe_crypto_contract(module, ctx, profile, bootstrap_profile=wrong)
    with module.context:
        decl, _ = module.body.operations
        decl.attributes['hefra.bootstrap_target'] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), 1)
    with pytest.raises(Stage1Error, match='planned signature mismatch'):
        verify_fhe_crypto_contract(module, ctx, profile, bootstrap_profile=bp)


def test_catalog_recipe_cache_and_status(tmp_path):
    from hefra.cache import canonical_json
    from hefra.stage1 import (BootstrapProfile, NumericWarning, PrimeCatalog, Profile, Stage1Error,
                              compile_stage1, verify_rns_artifact)
    short, ctx = (_context(toy_context(8, remaining=k)) for k in (1, 2))
    options = dict(context=PrimeCatalog((short, ctx)), profile=Profile(bottom_scale=SCALE), cache_dir=tmp_path/'cache')
    bp = BootstrapProfile(4)
    with pytest.warns(NumericWarning, match='bootstrap'):
        first = compile_stage1(_model(), tmp_path/'one', bootstrap_profile=bp, **options)
    assert first.context == ctx and not first.cache_hit
    hit = compile_stage1(_model(), tmp_path/'two', bootstrap_profile=bp, **options)
    assert hit.cache_hit and hit.root_digest == first.root_digest
    assert all(key['keyset'] == 'alice' for key in hit.manifest['evks'])
    assert hit.manifest['interface']['outputs'][0]['keyset'] == 'alice'
    with pytest.warns(NumericWarning, match='bootstrap'):
        other = compile_stage1(_model(), tmp_path/'three', bootstrap_profile=replace(bp, max_abs_input=.75), **options)
    assert not other.cache_hit and first.manifest['cache_key'] != other.manifest['cache_key']
    assert first.manifest['recipes'] != other.manifest['recipes']
    # Even unchanged arithmetic and an edited manifest cannot certify this recipe.
    fake = dict(hit.manifest, numerical_status='Verified', conditional_status='Verified', diagnostic=None)
    (hit.root/'manifest.json').write_bytes(canonical_json(fake))
    with pytest.raises(Stage1Error, match='cannot certify'):
        verify_rns_artifact(hit.root)
