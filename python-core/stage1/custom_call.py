"""Versioned custom-call contracts and a checked componentwise RNS template."""
from dataclasses import asdict, dataclass, replace
from types import MappingProxyType
import math
import re

from .ir import FheCT, FhePT, RnsCT, RnsPoly, RnsPT
from .nonlinear import digest


_ID = re.compile(r'[A-Za-z_][A-Za-z0-9_.@-]*\Z')


def logical_id(value):
    return (type(value) is str and _ID.fullmatch(value) is not None
            and re.search(r'\.(py|cubin|so|dll|bin|cpp)$', value.lower()) is None)


def logical_data(value):
    """Only inert logical parameters, not file names, code or device settings."""
    if type(value) is dict:
        return all(logical_id(k) and not re.search(
            r'(^|[_.-])(device|gpu[0-9]*|cuda|cpu|sm[0-9]*|path|file|binding_format|residue_format|binary|kernel|layout)([_.-]|$)',
            k.lower()) and logical_data(v) for k, v in value.items())
    if type(value) in (list, tuple):
        return all(map(logical_data, value))
    if type(value) is str:
        return logical_id(value)
    return type(value) is bool or (type(value) is int and -(1 << 63) <= value < 1 << 63) or (
        type(value) is float and math.isfinite(value))


@dataclass(frozen=True)
class EVKRequirement:
    input_index: int
    kind: str
    step: int | None = None

    def __post_init__(self):
        if (type(self.input_index) is not int or self.input_index < 0 or self.kind not in ('relin', 'rot', 'conj')
                or not (type(self.step) is int and -(1 << 31) <= self.step < 1 << 31
                        if self.kind == 'rot' else self.step is None)):
            raise ValueError('invalid EVK requirement')


@dataclass(frozen=True)
class OutputRule:
    input_index: int = 0
    levels: int = 0
    level_rule: str = 'preserve'  # preserve, rescale, or project
    ncomp: int = 2

    def __post_init__(self):
        if (type(self.input_index) is not int or self.input_index < 0 or type(self.levels) is not int
                or self.levels < 0 or self.level_rule not in ('preserve', 'rescale', 'project')
                or (self.level_rule == 'preserve') != (self.levels == 0) or self.ncomp not in (2, 3)):
            raise ValueError('invalid custom call output rule')


@dataclass(frozen=True)
class NumericalTransfer:
    """Certified componentwise repeated addition, including input error amplification.

    No user callback can turn an unknown analysis state into a proof. The transfer
    describes an implementation that adds the value to itself ``doublings`` times.
    """
    doublings: int
    evidence: str = 'canonical componentwise integer self-add'

    def __post_init__(self):
        if type(self.doublings) is not int or not 0 <= self.doublings <= 1023 or self.evidence != 'canonical componentwise integer self-add':
            raise ValueError('invalid numerical transfer')


@dataclass(frozen=True)
class CustomContract:
    semantic_id: str
    inputs: tuple[str, ...] = ('ct2',)
    outputs: tuple[OutputRule, ...] = (OutputRule(),)
    required_evks: tuple[EVKRequirement, ...] = ()
    numerical_transfer: NumericalTransfer | None = None

    def __post_init__(self):
        if (not logical_id(self.semantic_id) or type(self.inputs) is not tuple or not self.inputs
                or any(i not in ('ct2', 'ct3', 'pt') for i in self.inputs) or type(self.outputs) is not tuple
                or not self.outputs or any(type(r) is not OutputRule or r.input_index >= len(self.inputs)
                                          or self.inputs[r.input_index] == 'pt' for r in self.outputs)
                or type(self.required_evks) is not tuple
                or any(type(e) is not EVKRequirement or e.input_index >= len(self.inputs)
                       or self.inputs[e.input_index] == 'pt' for e in self.required_evks)
                or len(set(self.required_evks)) != len(self.required_evks)):
            raise ValueError('invalid #fhe.custom_contract')
        if self.numerical_transfer is not None and (type(self.numerical_transfer) is not NumericalTransfer
                or self.inputs not in (('ct2',), ('ct3',)) or self.required_evks
                or self.outputs != (OutputRule(ncomp=int(self.inputs[0][-1])),)):
            raise ValueError('numerical transfer does not match custom contract')

    def manifest(self):
        return asdict(self)

    @classmethod
    def from_manifest(cls, data):
        if type(data) is not dict or set(data) != {'semantic_id', 'inputs', 'outputs', 'required_evks', 'numerical_transfer'}:
            raise ValueError('invalid #fhe.custom_contract manifest')
        t = data['numerical_transfer']
        return cls(data['semantic_id'], tuple(data['inputs']), tuple(OutputRule(**r) for r in data['outputs']),
                   tuple(EVKRequirement(**e) for e in data['required_evks']),
                   None if t is None else NumericalTransfer(**t))

    @property
    def sha256(self):
        return digest(self.manifest())

    def infer(self, operands, context):
        """Replay frozen logical level/basis, binary64 scale, and component rules."""
        from .passes import positive

        kinds = tuple(f'ct{t.ncomp}' if isinstance(t, (FheCT, RnsCT)) else
                      'pt' if isinstance(t, (FhePT, RnsPT)) else None for t in operands)
        if kinds != self.inputs:
            raise ValueError(f'{self.semantic_id}: custom contract input kinds mismatch')
        results = []
        for rule in self.outputs:
            t = operands[rule.input_index]
            rns = isinstance(t, RnsCT)
            if rns and any(x.domain != 'ntt' for x in operands):
                raise ValueError('custom call requires NTT operands')
            ls = context.basis_at_level
            src = ls.index(t.basis) if rns else t.level
            dst, scale = src - rule.levels, t.scale
            if dst < 0:
                raise ValueError('UNSAT: custom contract exhausts the level chain')
            if rule.level_rule == 'project' and not set(ls[dst]) < set(ls[src]):
                raise ValueError('custom contract projection needs a strict subset')
            if rule.level_rule == 'rescale':
                for level in range(src, dst, -1):
                    scale = positive(scale / context.divisor(level))
            results.append(RnsCT(t.ctx, t.keyset, ls[dst], rule.ncomp, t.domain, scale) if rns else
                           FheCT(t.ctx, t.keyset, dst, rule.ncomp, scale))
        return tuple(results)


@dataclass(frozen=True)
class SelfAddTemplate:
    doublings: int

    def __post_init__(self):
        NumericalTransfer(self.doublings)

    @property
    def sha256(self):
        # Version the generated standard IR, not any external binary.
        return digest({'template': 'rns-self-add-v1', 'doublings': self.doublings})


@dataclass(frozen=True)
class TemplateType:
    """Refer to a frozen input, output, or EVK port, or its polynomial type."""
    port: str
    index: int
    domain: str | None = None

    def __post_init__(self):
        if self.port not in ('input', 'output', 'evk') or type(self.index) is not int or self.index < 0 or self.domain not in (None, 'coeff', 'ntt'):
            raise ValueError('invalid custom template type reference')

    def resolve(self, operands, results, evks):
        ports = {'input': operands, 'output': results, 'evk': evks}[self.port]
        if self.index >= len(ports):
            raise ValueError('custom template type refers to a missing port')
        t = ports[self.index]
        return t if self.domain is None else RnsPoly(t.ctx, t.basis, self.domain)


_TEMPLATE_OPS = frozenset({'poly_add', 'poly_sub', 'poly_neg', 'poly_mul', 'poly_madd', 'ntt', 'intt', 'drop_limbs',
                          'rescale_basis', 'rescale_last', 'mod_up', 'key_switch_inner', 'mod_down', 'automorphism',
                          'ct_pack', 'ct_unpack', 'pt_unpack'})


@dataclass(frozen=True)
class TemplateStep:
    op: str
    operands: tuple[int, ...]
    results: tuple[TemplateType, ...]
    attrs: tuple[tuple[str, object], ...] = ()

    def __post_init__(self):
        if (self.op not in _TEMPLATE_OPS or type(self.operands) is not tuple or type(self.results) is not tuple
                or not self.results or not all(type(x) is TemplateType for x in self.results)
                or type(self.attrs) is not tuple or any(type(pair) is not tuple or len(pair) != 2 for pair in self.attrs)):
            raise ValueError('invalid standard RNS template step')
        keys = set()
        for k, v in self.attrs:
            if (not logical_id(k) or k in keys or not logical_data(v)
                    or not (type(v) in (int, float, bool, str) or type(v) is tuple and all(type(x) is int for x in v))):
                raise ValueError('template attributes must be immutable and inert')
            keys.add(k)


@dataclass(frozen=True)
class RnsTemplate:
    """Declarative Route A template; no callback or foreign/dynamic op is allowed.

    SSA indices start with logical inputs followed by the required EVKs. Gate 1B
    checks the instantiated op signatures using the actual frozen context.
    """
    steps: tuple[TemplateStep, ...]
    returns: tuple[int, ...]

    def __post_init__(self):
        if type(self.steps) is not tuple or not all(type(x) is TemplateStep for x in self.steps) or type(self.returns) is not tuple:
            raise ValueError('invalid standard RNS template')

    def check_indices(self, arity, outputs):
        for step in self.steps:
            if any(type(i) is not int or not 0 <= i < arity for i in step.operands):
                raise ValueError('RNS template must be isolated static SSA')
            arity += len(step.results)
        if len(self.returns) != outputs or any(type(i) is not int or not 0 <= i < arity for i in self.returns):
            raise ValueError('invalid RNS template return indices')

    @property
    def sha256(self):
        return digest({'template': 'rns-template-v1', 'contents': asdict(self)})

    def expand(self, builder, operands, results, evks):
        values = [*operands, *evks]
        types = tuple(v.type for v in operands), results, tuple(v.type for v in evks)
        for step in self.steps:
            values.extend(builder.emit('rns.' + step.op, (values[i] for i in step.operands),
                                       (t.resolve(*types) for t in step.results), dict(step.attrs)))
        out = tuple(values[i] for i in self.returns)
        if tuple(v.type for v in out) != results:
            raise ValueError('RNS template result types do not implement the contract')
        return out


@dataclass(frozen=True)
class CustomCall:
    contract: CustomContract
    route: str = 'A'
    template: SelfAddTemplate | RnsTemplate | None = None

    def __post_init__(self):
        if type(self.contract) is not CustomContract or self.route not in ('A', 'B'):
            raise ValueError('invalid custom call registration')
        c = self.contract
        if self.route == 'A':
            if type(self.template) is RnsTemplate:
                if c.numerical_transfer is not None:
                    raise ValueError('only the audited SelfAddTemplate can certify this numerical transfer')
                self.template.check_indices(len(c.inputs) + len(c.required_evks), len(c.outputs))
            elif (type(self.template) is not SelfAddTemplate or c.inputs not in (('ct2',), ('ct3',))
                    or c.outputs != (OutputRule(ncomp=int(c.inputs[0][-1])),) or c.required_evks
                    or (c.numerical_transfer and c.numerical_transfer.doublings != self.template.doublings)):
                raise ValueError('Route A template does not implement the declared contract')
        elif self.template is not None:
            raise ValueError('Route B registration identifies only a logical import, not its provider')

    def fingerprint(self, allow_research):
        c = self.contract
        result = dict(semantic_id=c.semantic_id, route=self.route, contract_sha256=c.sha256,
                      numerical_transfer_sha256=None if c.numerical_transfer is None else digest(asdict(c.numerical_transfer)),
                      authorization_policy={'allow_research': allow_research})
        if self.route == 'A':
            result['rns_template_sha256'] = self.template.sha256
        else:
            result['logical_import'] = c.semantic_id
        return result


class CustomRegistry:
    def __init__(self, calls=()):
        entries = {}
        for call in calls:
            key = call.contract.semantic_id
            if key in entries and entries[key] != call:
                raise ValueError(f'conflicting custom contract: {key}')
            entries[key] = call
        self._entries = MappingProxyType(entries)

    def resolve(self, name):
        if not logical_id(name) or name not in self._entries:
            raise ValueError(f'unregistered custom contract: {name!r}')
        return self._entries[name]


DEFAULT_CUSTOM_CALLS = CustomRegistry()
