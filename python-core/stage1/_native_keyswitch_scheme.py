"""Logical HYBRID schemes and physical source coverage are separate identities."""
from dataclasses import asdict, dataclass, replace
from functools import cached_property, lru_cache
from math import prod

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
        require((self.kind in ('relin', 'cross') and self.galois_elt is None) or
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

    def active(self, work):
        return {i: active for i, row in enumerate(self.digit_partition)
                if (active := tuple(q for q in row if q in work))}

    def bind(self, req, width=0):
        cross = req.kind == 'cross'
        require((req.source_keyset != req.destination_keyset) == cross, 'fixed KeySwitch cannot change keyset')
        active = self.active(req.working_basis)
        name = f'{req.source_keyset}.{req.kind}'
        if cross:
            name += '.' + req.destination_keyset
        if req.galois_elt is not None:
            name += f'.{req.galois_elt}'
        if width or cross:
            require(req.contract_id is None and active and prod(self.ordered_P) > max(map(prod, active.values())),
                    'invalid KeySwitch digit product or custom scheme')
        if width:
            name += f'.p{len(self.ordered_P)}.w{width}'
        return KeySwitchPlan(req, self.scheme_id, tuple(active), name)

    def storage(self, work):
        # storage_Q in scheme_id is the full logical universe (the frozen v1
        # convention). This smaller, physical coverage never changes sampling.
        q = tuple(p for p in self.storage_Q if p in work)
        require(q and set(q) == set(work), 'invalid KeySwitch storage basis')
        return dict(version=1, context_id=self.context_id, scheme_id=self.scheme_id, storage_Q=q,
                    ordered_P=self.ordered_P, digit_partition=self.digit_partition, digit_ids=tuple(self.active(q)))


@lru_cache(maxsize=512, typed=True)
def variant(fixed, count, width):
    """A prefix of the approved auxiliary pool and a GLOBAL digit partition."""
    q = fixed.storage_Q
    require(type(count) is type(width) is int and 0 < count <= len(fixed.ordered_P) and 0 <= width <= len(q),
            'invalid KeySwitch scheme dimensions')
    if not width:
        require(count == len(fixed.ordered_P), 'invalid fixed KeySwitch P')
        return fixed
    scheme = replace(fixed, ordered_P=fixed.ordered_P[:count],
                     digit_partition=tuple(q[i:i+width] for i in range(0, len(q), width)))
    require(scheme != fixed, 'fixed KeySwitch scheme must use its canonical identity')
    return scheme


@dataclass(frozen=True)
class KeySwitchPlan:
    requirement: KeySwitchRequirement
    scheme_id: str
    active_digit_ids: tuple[int, ...]
    evk_id: str

    def lowering(self, scheme):
        require(self.scheme_id == scheme.scheme_id, 'KeySwitch scheme binding mismatch')
        req = self.requirement
        fields = dict(active_Q=req.working_basis, ordered_P=scheme.ordered_P, active_digit_ids=self.active_digit_ids,
                      keyset=req.source_keyset, evk_id=self.evk_id)
        if req.kind == 'cross':
            fields['destination_keyset'] = req.destination_keyset
        return fields


def galois_element(ctx, kind, step=None):
    if kind == 'rot':
        require(ctx.N >= 4, 'rotate requires N >= 4')
        return pow(5, step % (ctx.N//2), 2*ctx.N)
    if kind == 'conj':
        return 2*ctx.N-1
    require(kind == 'relin', 'unknown KeySwitch kind')
    return None
