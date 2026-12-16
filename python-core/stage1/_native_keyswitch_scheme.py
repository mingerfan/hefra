"""Immutable logical requests and the fixed-v1 HYBRID compatibility adapter."""
from dataclasses import asdict, dataclass
from functools import cached_property

from ._native_data import feasible, require
from .nonlinear import digest


@dataclass(frozen=True)
class KeySwitchRequirement:
    site_id: int
    source_value_id: int
    kind: str
    source_keyset: str
    destination_keyset: str
    galois_elt: int | None
    working_basis: tuple[int, ...]
    # A private bootstrap symbol, or None in the enclosing function.
    scope: str | None = None
    # Custom contracts request key operands, not necessarily one inner product.
    contract_id: str | None = None
    contract_port: int | None = None

    def __post_init__(self):
        object.__setattr__(self, 'working_basis', tuple(self.working_basis))
        require((self.kind == 'relin' and self.galois_elt is None) or
                (self.kind in ('rot', 'conj') and type(self.galois_elt) is int), 'invalid KeySwitch direction')


@dataclass(frozen=True)
class KeySwitchScheme:
    context_id: str
    storage_Q: tuple[int, ...]
    ordered_P: tuple[int, ...]
    digit_partition: tuple[tuple[int, ...], ...]
    gadget: str

    @classmethod
    def fixed(cls, ctx):
        ctx.security_check()
        feasible(ctx.ordered_P, 'fixed KeySwitch requires auxiliary basis P')
        return cls(ctx.context_id, ctx.working_prime_universe, ctx.ordered_P, ctx.digit_partition,
                   ctx.to_dict()['ks_gadget'])

    @cached_property
    def scheme_id(self):
        return digest(asdict(self))

    def bind(self, req):
        require(req.source_keyset == req.destination_keyset, 'fixed KeySwitch cannot change keyset')
        active = tuple(i for i, row in enumerate(self.digit_partition) if any(q in req.working_basis for q in row))
        name = f'{req.source_keyset}.{req.kind}'
        if req.galois_elt is not None:
            name += f'.{req.galois_elt}'
        return KeySwitchPlan(req, self.scheme_id, active, name)


@dataclass(frozen=True)
class KeySwitchPlan:
    requirement: KeySwitchRequirement
    scheme_id: str
    active_digit_ids: tuple[int, ...]
    evk_id: str

    def lowering(self, scheme):
        require(self.scheme_id == scheme.scheme_id, 'KeySwitch scheme binding mismatch')
        req = self.requirement
        return dict(active_Q=req.working_basis, ordered_P=scheme.ordered_P, active_digit_ids=self.active_digit_ids,
                    keyset=req.source_keyset, evk_id=self.evk_id)


def galois_element(ctx, kind, step=None):
    if kind == 'rot':
        require(ctx.N >= 4, 'rotate requires N >= 4')
        return pow(5, step % (ctx.N//2), 2*ctx.N)
    if kind == 'conj':
        return 2*ctx.N-1
    require(kind == 'relin', 'unknown KeySwitch kind')
    return None
