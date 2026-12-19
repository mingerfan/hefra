"""Tests for Stage 2 bit-exact fusion policy validation and CLI parsing."""
import pytest

from hefra.cli import main as cli_main
from hefra.stage2._native_fusion import (
    DEFAULT_FUSION_POLICY,
    LEGACY_FUSION_POLICY,
    FusionPolicy,
    parse_fusion_args,
    resolve_fusions,
)


def test_default_and_legacy_policy():
    p = resolve_fusions(None, backend='cuda', ranks=1, parameter_residency='resident')
    assert p == DEFAULT_FUSION_POLICY
    assert p.cancel_ntt == 'auto'
    assert p.madd == 'auto'
    assert p.pt_view == 'auto'
    assert p.effective_madd(ranks=1) is True
    assert p.effective_madd(ranks=2) is True

    legacy = resolve_fusions(LEGACY_FUSION_POLICY, backend='cuda', ranks=1, parameter_residency='resident')
    assert legacy == LEGACY_FUSION_POLICY
    assert legacy.cancel_ntt == 'off'
    assert legacy.madd is None
    assert legacy.pt_view == 'off'
    assert legacy.effective_madd(ranks=1) is False
    assert legacy.effective_madd(ranks=2) is True


def test_explicit_modes_and_cache_key():
    p = resolve_fusions(
        {'cancel_ntt': 'on', 'madd': 'static', 'pt_view': 'resident'},
        backend='cuda', ranks=1, parameter_residency='resident',
    )
    assert p == FusionPolicy(cancel_ntt='on', madd='static', pt_view='resident')
    assert p.effective_madd(ranks=1) is True
    assert p.effective_madd(ranks=4) is True
    assert p.cache_key() == (('cancel_ntt', 'on'), ('madd', 'static'), ('pt_view', 'resident'))

    p_off = resolve_fusions({'madd': 'off'}, backend='cuda', ranks=4, parameter_residency='resident')
    assert p_off.effective_madd(ranks=4) is False


def test_parse_cli_args_and_rejections():
    assert parse_fusion_args(None) is None
    assert parse_fusion_args(['cancel_ntt=on', 'madd=static', 'pt_view=arena']) == {
        'cancel_ntt': 'on',
        'madd': 'static',
        'pt_view': 'arena',
    }
    with pytest.raises(ValueError, match='NAME=MODE'):
        parse_fusion_args(['cancel_ntt'])
    with pytest.raises(ValueError, match='unknown Stage 2 fusion pass'):
        parse_fusion_args(['bogus=on'])
    with pytest.raises(ValueError, match='duplicate Stage 2 fusion pass'):
        parse_fusion_args(['cancel_ntt=on', 'cancel_ntt=auto'])
    with pytest.raises(ValueError, match='invalid mode'):
        parse_fusion_args(['cancel_ntt=resident'])


def test_target_compatibility_rejections():
    with pytest.raises(ValueError, match='requires a CUDA backend'):
        resolve_fusions({'pt_view': 'resident'}, backend='cpu', ranks=1)
    with pytest.raises(ValueError, match='streaming'):
        resolve_fusions({'pt_view': 'resident'}, backend='cuda', ranks=1, parameter_residency='streaming')
    with pytest.raises(TypeError, match='stage2_fusions'):
        resolve_fusions(123, backend='cuda', ranks=1)


def test_cli_rejects_stage2_fusion_with_stage1_only(tmp_path):
    dummy = tmp_path / 'model.py'
    dummy.write_text('pass\n')
    with pytest.raises(SystemExit) as exc:
        cli_main(['compile', str(dummy), '--stage1-only', '--stage2-fusion', 'cancel_ntt=on'])
    assert exc.value.code == 2
