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
    assert p.ks_digits == 'auto'
    assert p.multi_mac == 'auto'
    assert p.ntt_mod_down == p.ntt_rescale == 'auto'
    assert p.ntt_crt
    assert (p.ks_width, p.mac_width) == (4, 8)
    assert p.effective_madd(ranks=1) is True
    assert p.effective_madd(ranks=2) is True

    cpu_default = resolve_fusions(None, backend='cpu', ranks=1)
    assert cpu_default.ks_digits == cpu_default.multi_mac == 'off'
    assert cpu_default.ntt_mod_down == cpu_default.ntt_rescale == 'off'
    assert not cpu_default.ntt_crt
    mgpu_default = resolve_fusions(None, backend='cuda', ranks=2, parameter_residency='resident')
    assert mgpu_default.ks_digits == mgpu_default.multi_mac == 'off'
    assert mgpu_default.ntt_mod_down == mgpu_default.ntt_rescale == 'off'
    assert not mgpu_default.ntt_crt

    legacy = resolve_fusions(LEGACY_FUSION_POLICY, backend='cuda', ranks=1, parameter_residency='resident')
    assert legacy == LEGACY_FUSION_POLICY
    assert legacy.cancel_ntt == 'off'
    assert legacy.madd is None
    assert legacy.pt_view == 'off'
    assert legacy.ks_digits == legacy.multi_mac == legacy.ntt_mod_down == legacy.ntt_rescale == 'off'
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
    assert p.cache_key() == (('cancel_ntt', 'on'), ('ks_digits', 'auto'), ('madd', 'static'),
                             ('multi_mac', 'auto'), ('ntt_mod_down', 'auto'), ('ntt_rescale', 'auto'),
                             ('pt_view', 'resident'))

    p_off = resolve_fusions({'madd': 'off'}, backend='cuda', ranks=4, parameter_residency='resident')
    assert p_off.effective_madd(ranks=4) is False


@pytest.mark.parametrize('ks,width', [('auto', 4), ('all', 4), ('2', 2), ('3', 3), ('4', 4)])
@pytest.mark.parametrize('mac,k', [('auto', 8), ('4', 4), ('8', 8)])
def test_static_fusions_single_cuda_only(ks, width, mac, k):
    cli = [f'ks_digits={ks}', f'multi_mac={mac}']
    p = FusionPolicy(ks_digits=ks, multi_mac=mac)
    fallback = FusionPolicy(ks_digits='off', multi_mac='off', ntt_mod_down='off', ntt_rescale='off')
    for spec in [p, cli, parse_fusion_args(cli)]:
        assert resolve_fusions(spec, backend='cuda', ranks=1) == p
        for backend, ranks in [('cuda', 2), ('cpu', 1)]:
            assert resolve_fusions(spec, backend=backend, ranks=ranks) == fallback
    assert (p.ks_width, p.mac_width) == (width, k)
    assert dict(p.cache_key()) == p.to_dict()


@pytest.mark.parametrize('down', ['off', 'auto', 'plain', 'add'])
@pytest.mark.parametrize('rescale', ['off', 'auto', 'last'])
def test_ntt_crt_static_modes(down, rescale):
    p = FusionPolicy(ntt_mod_down=down, ntt_rescale=rescale)
    cli = [f'ntt_mod_down={down}', f'ntt_rescale={rescale}']
    fallback = FusionPolicy(ks_digits='off', multi_mac='off', ntt_mod_down='off', ntt_rescale='off')
    for spec in [p, cli, parse_fusion_args(cli)]:
        assert resolve_fusions(spec, backend='cuda', ranks=1) == p
        for backend, ranks in [('cuda', 2), ('cpu', 1)]:
            assert resolve_fusions(spec, backend=backend, ranks=ranks) == fallback
    assert p.ntt_crt == (down != 'off' or rescale != 'off')


@pytest.mark.parametrize('key,mode', [('ks_digits', '8'), ('ks_digits', '1'), ('multi_mac', '2'), ('multi_mac', 'all'),
                                      ('ntt_mod_down', 'last'), ('ntt_rescale', 'plain'), ('ntt_rescale', 'add')])
def test_invalid_modes_rejected_even_on_fallback(key, mode):
    for spec in [[f'{key}={mode}'], {key: mode}, FusionPolicy(**{key: mode})]:
        with pytest.raises(ValueError, match='invalid mode'):
            resolve_fusions(spec, backend='cuda', ranks=2)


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
