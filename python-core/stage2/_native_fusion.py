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

    ``madd=None`` preserves the historical default: multi-GPU contracts
    single-use ``poly_mul + poly_add`` while single-GPU does not. Explicit
    ``'off'`` disables contraction everywhere; ``'auto'`` and ``'static'``
    enable it on single-device targets as well.
    """

    cancel_ntt: str = 'off'
    madd: str | None = None
    pt_view: str = 'off'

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


LEGACY_FUSION_POLICY = FusionPolicy()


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
        return LEGACY_FUSION_POLICY
    if isinstance(spec, FusionPolicy):
        raw = {k: v for k, v in spec.to_dict().items() if v is not None}
    elif isinstance(spec, Mapping):
        raw = {}
        for k, v in spec.items():
            if not isinstance(k, str) or k not in _ALLOWED:
                raise ValueError(f'unknown Stage 2 fusion pass {k!r}; expected one of {sorted(_ALLOWED)}')
            if not isinstance(v, str) or v not in _ALLOWED[k]:
                raise ValueError(f'invalid mode {v!r} for Stage 2 fusion {k!r}; expected one of {_ALLOWED[k]}')
            raw[k] = v
    elif isinstance(spec, (list, tuple)):
        raw = parse_fusion_args(spec) or {}
    else:
        raise TypeError('stage2_fusions must be None, FusionPolicy, a mapping, or a sequence of NAME=MODE strings')

    policy = FusionPolicy(
        cancel_ntt=raw.get('cancel_ntt', 'off'),
        madd=raw.get('madd', None),
        pt_view=raw.get('pt_view', 'off'),
    )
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
