"""Unified Stage 2 bit-exact fusion policy, validation and CLI parsing."""
from collections.abc import Mapping
from dataclasses import dataclass, replace

_ALLOWED = {
    'cancel_ntt': ('off', 'auto', 'on'),
    'madd': ('off', 'auto', 'static'),
    'pt_view': ('off', 'auto', 'arena', 'resident'),
    'ks_digits': ('off', 'auto', '2', '3', '4', 'all'),
    'multi_mac': ('off', 'auto', '4', '8'),
    'ntt_mod_down': ('off', 'auto', 'plain', 'add'),
    'ntt_rescale': ('off', 'auto', 'last'),
    'basis_conv': ('off', 'auto', 'on'),
}


def basis_conv_auto(sm, n, width, prime_bits, d, limbs):
    """Measured static-image profile, not a legality or architecture fallback."""
    return (sm, n, width, prime_bits, d) == (70, 65536, 4, 32, 11) and 24 <= limbs <= 54


@dataclass(frozen=True, slots=True)
class FusionPolicy:
    """Validated Stage 2 fusion policy.

    By default, the bit-exact Step 7b, Step 7c, and Step 7d.2 passes are enabled
    via ``'auto'``:
    - ``cancel_ntt='auto'``: cancel exact ``rns.ntt -> rns.intt`` round-trips;
    - ``madd='auto'``: contract single-use ``rns.poly_mul + rns.poly_add``;
    - ``pt_view='auto'``: forward canonical read-only PT views from arena and
      proven-resident CUDA slots (falling back to ``pt_unpack`` for streaming,
      multi-rank, non-canonical, or black-box ``flow.buffer_call`` escapes);
    - ``ks_digits='auto'``: single-GPU multi-digit KeySwitch (up to four);
    - ``multi_mac='auto'``: single-GPU static MAC4/MAC8 fusion (falling back
      when simultaneous residency cannot be proven);
    - ``ntt_mod_down='auto'``: single-GPU suffix-only inverse NTT ModDown with
      legal trailing add fusion (use ``'plain'`` to skip trailing add);
    - ``ntt_rescale='auto'``: single-GPU suffix-only inverse NTT isolated
      RescaleLast with legal trailing add fusion;
    - ``basis_conv='off'``: ``'on'`` combines Garner and ModUp for 2..12
      selected radices on a single CUDA device. ``'auto'`` only selects the
      measured SM70, N=65536, full-width u32 image, D=11, L=24..54 profile
      (including the coefficient projection inside suffix NTT-CRT).

    Numeric modes cap each dispatch width. Single-GPU static CUDA fusions
    (``ks_digits``, ``multi_mac``, ``ntt_mod_down``, ``ntt_rescale``, ``basis_conv``) resolve
    to ``'off'`` on CPU or multi-rank targets. Pass explicit ``'off'`` for any
    pass to disable it. ``madd=None`` preserves the legacy multi-GPU-only
    contraction behavior for callers that construct ``LEGACY_FUSION_POLICY``
    directly.
    """

    cancel_ntt: str = 'auto'
    madd: str | None = 'auto'
    pt_view: str = 'auto'
    ks_digits: str = 'auto'
    multi_mac: str = 'auto'
    ntt_mod_down: str = 'auto'
    ntt_rescale: str = 'auto'
    basis_conv: str = 'off'

    @property
    def ntt_crt(self) -> bool:
        return self.ntt_mod_down != 'off' or self.ntt_rescale != 'off'

    @property
    def ks_width(self) -> int:
        return {'off': 1, 'auto': 4, 'all': 4, '2': 2, '3': 3, '4': 4}[self.ks_digits]

    @property
    def mac_width(self) -> int:
        return {'off': 0, 'auto': 8, '4': 4, '8': 8}[self.multi_mac]

    def effective_madd(self, *, ranks: int) -> bool:
        if self.madd is None:
            return ranks > 1
        return self.madd != 'off'

    def to_dict(self) -> dict[str, str | None]:
        return {
            'cancel_ntt': self.cancel_ntt,
            'madd': self.madd,
            'pt_view': self.pt_view,
            'ks_digits': self.ks_digits,
            'multi_mac': self.multi_mac,
            'ntt_mod_down': self.ntt_mod_down,
            'ntt_rescale': self.ntt_rescale,
            # Preserve both the legacy dictionary and its sorted cache key.
            **({'basis_conv': self.basis_conv} if self.basis_conv != 'off' else {}),
        }

    def cache_key(self) -> tuple[tuple[str, str | None], ...]:
        # Do not reuse plans from the old auto == on policy. The target,
        # residue format and verified graph are separate plan-key fields.
        key = self.to_dict()
        if self.basis_conv == 'auto':
            key['basis_conv_selector'] = 'sm70-n65536-u32b32-d11-l24-54-v1'
        return tuple(sorted(key.items()))


DEFAULT_FUSION_POLICY = FusionPolicy()
LEGACY_FUSION_POLICY = FusionPolicy(
    cancel_ntt='off', madd=None, pt_view='off',
    ks_digits='off', multi_mac='off', ntt_mod_down='off', ntt_rescale='off',
)


def parse_fusion_args(items) -> dict[str, str] | None:
    """Parse repeatable CLI ``NAME=MODE`` entries, rejecting duplicates or typos."""
    if not items:
        return None
    parsed: dict[str, str] = {}
    for raw in items:
        if not isinstance(raw, str) or '=' not in raw:
            raise ValueError(f'expected --stage2-fusion NAME=MODE, got {raw!r}')
        name, mode = raw.split('=', 1)
        name, mode = name.strip(), mode.strip()
        if name not in _ALLOWED:
            raise ValueError(f'unknown Stage 2 fusion pass {name!r}; expected one of {sorted(_ALLOWED)}')
        if name in parsed:
            raise ValueError(f'duplicate Stage 2 fusion pass {name!r}')
        if mode not in _ALLOWED[name]:
            raise ValueError(f'invalid mode {mode!r} for Stage 2 fusion {name!r}; expected one of {_ALLOWED[name]}')
        parsed[name] = mode
    return parsed


def resolve_fusions(spec, *, backend: str, ranks: int, parameter_residency: str | None = None,
                    fuse_pointwise_nvptx: bool = False) -> FusionPolicy:
    """Validate and resolve a Stage 2 fusion specification for a concrete target."""
    del fuse_pointwise_nvptx  # Reserved for downstream NVPTX/static interaction checks.
    if spec is None:
        policy = DEFAULT_FUSION_POLICY
    else:
        if isinstance(spec, FusionPolicy):
            raw = spec.to_dict()
        elif isinstance(spec, Mapping):
            raw = dict(spec)
        elif isinstance(spec, (list, tuple)):
            raw = parse_fusion_args(spec) or {}
        else:
            raise TypeError('stage2_fusions must be None, FusionPolicy, a mapping, or a sequence of NAME=MODE strings')
        for k, v in raw.items():
            if not isinstance(k, str) or k not in _ALLOWED:
                raise ValueError(f'unknown Stage 2 fusion pass {k!r}; expected one of {sorted(_ALLOWED)}')
            if k == 'madd' and v is None and isinstance(spec, FusionPolicy):
                continue
            if not isinstance(v, str) or v not in _ALLOWED[k]:
                raise ValueError(f'invalid mode {v!r} for Stage 2 fusion {k!r}; expected one of {_ALLOWED[k]}')
        policy = FusionPolicy(**raw)
    if policy.pt_view == 'resident':
        if backend != 'cuda':
            raise ValueError("stage2_fusions['pt_view']='resident' requires a CUDA backend")
        if parameter_residency == 'streaming':
            raise ValueError("stage2_fusions['pt_view']='resident' is incompatible with parameter_residency='streaming'")
    if policy.pt_view == 'arena' and backend not in ('cuda', 'cpu'):
        raise ValueError(f'unsupported backend {backend!r} for pt_view')
    if ranks < 1:
        raise ValueError('ranks must be positive')
    if backend != 'cuda' or ranks != 1:
        policy = replace(policy, ks_digits='off', multi_mac='off', ntt_mod_down='off', ntt_rescale='off',
                         basis_conv='off')
    return policy
