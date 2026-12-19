"""Unified Stage 2 bit-exact fusion policy, validation and CLI parsing."""
from collections.abc import Mapping
from dataclasses import dataclass

_ALLOWED = {
    'cancel_ntt': ('off', 'auto', 'on'),
    'madd': ('off', 'auto', 'static'),
    'pt_view': ('off', 'auto', 'arena', 'resident'),
}


@dataclass(frozen=True, slots=True)
class FusionPolicy:
    """Validated Stage 2 fusion policy.

    By default, the bit-exact Step 7b passes are enabled via ``'auto'``:
    - ``cancel_ntt='auto'``: cancel exact ``rns.ntt -> rns.intt`` round-trips;
    - ``madd='auto'``: contract single-use ``rns.poly_mul + rns.poly_add``;
    - ``pt_view='auto'``: forward canonical read-only PT views from arena and
      proven-resident CUDA slots (falling back to ``pt_unpack`` for streaming,
      multi-rank, non-canonical, or black-box ``flow.buffer_call`` escapes).

    Pass explicit ``'off'`` for any pass to disable it. ``madd=None`` preserves
    the legacy multi-GPU-only contraction behavior for callers that construct
    ``LEGACY_FUSION_POLICY`` directly.
    """

    cancel_ntt: str = 'auto'
    madd: str | None = 'auto'
    pt_view: str = 'auto'

    def effective_madd(self, *, ranks: int) -> bool:
        if self.madd is None:
            return ranks > 1
        return self.madd != 'off'

    def to_dict(self) -> dict[str, str | None]:
        return {
            'cancel_ntt': self.cancel_ntt,
            'madd': self.madd,
            'pt_view': self.pt_view,
        }

    def cache_key(self) -> tuple[tuple[str, str | None], ...]:
        return tuple(sorted(self.to_dict().items()))


DEFAULT_FUSION_POLICY = FusionPolicy()
LEGACY_FUSION_POLICY = FusionPolicy(cancel_ntt='off', madd=None, pt_view='off')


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
        return DEFAULT_FUSION_POLICY
    if isinstance(spec, FusionPolicy):
        policy = spec
    elif isinstance(spec, Mapping):
        raw = {}
        for k, v in spec.items():
            if not isinstance(k, str) or k not in _ALLOWED:
                raise ValueError(f'unknown Stage 2 fusion pass {k!r}; expected one of {sorted(_ALLOWED)}')
            if not isinstance(v, str) or v not in _ALLOWED[k]:
                raise ValueError(f'invalid mode {v!r} for Stage 2 fusion {k!r}; expected one of {_ALLOWED[k]}')
            raw[k] = v
        policy = FusionPolicy(
            cancel_ntt=raw.get('cancel_ntt', DEFAULT_FUSION_POLICY.cancel_ntt),
            madd=raw.get('madd', DEFAULT_FUSION_POLICY.madd),
            pt_view=raw.get('pt_view', DEFAULT_FUSION_POLICY.pt_view),
        )
    elif isinstance(spec, (list, tuple)):
        raw = parse_fusion_args(spec) or {}
        policy = FusionPolicy(
            cancel_ntt=raw.get('cancel_ntt', DEFAULT_FUSION_POLICY.cancel_ntt),
            madd=raw.get('madd', DEFAULT_FUSION_POLICY.madd),
            pt_view=raw.get('pt_view', DEFAULT_FUSION_POLICY.pt_view),
        )
    else:
        raise TypeError('stage2_fusions must be None, FusionPolicy, a mapping, or a sequence of NAME=MODE strings')
    if policy.pt_view == 'resident':
        if backend != 'cuda':
            raise ValueError("stage2_fusions['pt_view']='resident' requires a CUDA backend")
        if parameter_residency == 'streaming':
            raise ValueError("stage2_fusions['pt_view']='resident' is incompatible with parameter_residency='streaming'")
    if policy.pt_view == 'arena' and backend not in ('cuda', 'cpu'):
        raise ValueError(f'unsupported backend {backend!r} for pt_view')
    if ranks < 1:
        raise ValueError('ranks must be positive')
    return policy
