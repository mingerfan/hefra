"""V1 fixed-template proposals and the isolated native strategy boundary."""
from dataclasses import asdict, dataclass, replace
import re

from ..mlir import ir, passmanager
from ._native_bootstrap import BootstrapProfile
from ._native_data import Stage1Error, feasible, require
from ._native_mlir import attr, unpack
from ._native_sse import SparseLift
from ._native_s2c_first import ENTRY, EXIT, Q34, Q43, SIGNED512, SMALL, S2CFirst

C2S_BASE = 'hefra-c2s-reference'
from .nonlinear import digest

_PHASE = 'hefra.bootstrap_phase'
_PROPOSAL = 'hefra.bootstrap_proposal'
_BUILTINS = ('hefra-bootstrap-dense', 'hefra-bootstrap-radix2')
# Deliberately not the MLIR pipeline grammar. One pass, scalar logical options.
_PASS = re.compile(r'([a-z][a-z0-9-]*)(?:\{[a-z][a-z0-9-]*=[\w.+-]+(?: +[a-z][a-z0-9-]*=[\w.+-]+)*\})?', re.ASCII)


def check_strategy(text, allow_research):
    match = type(text) is str and _PASS.fullmatch(text)
    require(match, 'expected one registered bootstrap strategy pass with scalar options')
    require(match[1] in _BUILTINS or allow_research is True, 'external bootstrap strategy requires research opt-in')
    return match[1]


def _run(text, module, phase):
    attrs = module.operation.attributes
    attrs[_PHASE] = attr(phase)
    try:
        passmanager.PassManager.parse(f'builtin.module({text})').run(module.operation)
        module.operation.verify()
    except Exception as exc:
        raise Stage1Error(f'bootstrap strategy {text} failed during {phase}: {exc}') from exc
    require(attrs.get(_PHASE) == attr(phase), 'bootstrap strategy changed its phase')
    del attrs[_PHASE]


@dataclass(frozen=True)
class BootstrapProposal:
    strategy: str
    template: str
    max_abs_input: float
    implementation_sha256: str
    input_level: int = 0
    version: int = 1
    legacy: bool = False

    def __post_init__(self):
        name = check_strategy(self.strategy, True)
        require(type(self.implementation_sha256) is str and re.fullmatch('[0-9a-f]{64}', self.implementation_sha256) and
                type(self.version) is int and self.version == 1 and type(self.legacy) is bool and
                self.template in ('dense', 'radix2', 'sse_dense', 'sse_radix2', 's2c_q34', 's2c_q34_r128',
                                  's2c_q43_real_k12', 's2c_q43_real_k17', 's2c_n64_real_k17', 's2c_signed512') and
                (self.template not in ('s2c_n64_real_k17', 's2c_signed512') or self.strategy == C2S_BASE) and
                type(self.max_abs_input) in (int, float) and
                0 < self.max_abs_input <= 1 and type(self.input_level) is int and 0 <= self.input_level < 2**31 and
                (name not in _BUILTINS or name == 'hefra-bootstrap-'+self.template) and
                (not self.legacy or self.strategy in _BUILTINS and not self.input_level),
                'invalid bootstrap proposal')

    @classmethod
    def parse(cls, text, a, implementation):
        require(isinstance(a, ir.DictAttr), 'missing bootstrap proposal')
        fields = unpack(a)
        require({'version', 'template', 'max_abs_input'} <= fields.keys() <=
                {'version', 'template', 'max_abs_input', 'input_level'} and
                type(fields['max_abs_input']) is float and a == attr(fields), 'invalid bootstrap proposal')
        return cls(text, implementation_sha256=implementation, **fields)

    def contract(self, ctx):
        if self.template in ('s2c_n64_real_k17', 's2c_signed512'):
            signed = self.template == 's2c_signed512'
            feasible(ctx.context_id == (SIGNED512 if signed else SMALL), 'C2S fixture requires the test-only catalogue')
            require(self.input_level == ENTRY, 'C2S fixture requires Q6')
            recipe = S2CFirst(self.max_abs_input, 32, real_k=17, fixture64=not signed, signed512=signed)
            return BootstrapContract(self, recipe, recipe.exit_level, SparseLift(32))
        if self.template in ('s2c_q43_real_k12', 's2c_q43_real_k17'):
            require(self.input_level == ENTRY, 'real S2C-first proposal needs input_level=3 (Q6)')
            feasible(ctx.context_id in Q43, 'real S2C-first requires the Q43/P11 or Q43/P12 catalogue')
            recipe = S2CFirst(self.max_abs_input, 32, real_k=12 if self.template.endswith('k12') else 17)
            return BootstrapContract(self, recipe, recipe.exit_level, SparseLift(32))
        if self.template in ('s2c_q34', 's2c_q34_r128'):
            require(self.input_level == ENTRY, 'S2C-first proposal needs input_level=3 (Q6)')
            feasible(ctx.context_id == Q34, 'S2C-first requires the Q34/P9 full-slot catalogue')
            recipe = S2CFirst(self.max_abs_input, 512 if self.template == 's2c_q34' else 128)
            return BootstrapContract(self, recipe, EXIT, SparseLift(32))
        transform = self.template.removeprefix('sse_')
        sizes = (8, 16) if transform == 'dense' else (8, 16, 1024, 4096)
        feasible(ctx.N in sizes, 'unsupported full-slot bootstrap size for this template')
        lift = None
        if transform != self.template:
            lift = SparseLift(min(32, ctx.N//2))
            lift.check(ctx)
        bp = BootstrapProfile(ctx.N//2, transform=transform, max_abs_input=self.max_abs_input)
        maximum = len(ctx.basis_at_level)-1-bp.depth
        feasible(self.input_level < len(ctx.basis_at_level), 'bootstrap input level outside catalogue')
        feasible(maximum >= 1, 'bootstrap target_level exceeds available working depth')
        return BootstrapContract(self, bp, maximum, lift)


@dataclass(frozen=True)
class BootstrapContract:
    proposal: BootstrapProposal
    profile: BootstrapProfile | S2CFirst
    max_target: int
    lift: SparseLift | None = None

    @property
    def pre_transform(self):
        return isinstance(self.profile, S2CFirst)

    @property
    def real_projection(self):
        return self.pre_transform and self.profile.real_projection

    def internal_profile(self, numeric):
        if self.pre_transform:
            # Private schedule only, including partial products between the
            # three real tail drops. The outer Profile still checks the exit.
            return replace(numeric, bottom_scale=2.**84, drift_band=44.)
        if self.proposal.legacy or self.profile.transform == 'dense':
            return numeric
        # Only the isolated transform has a second steady scale. Check the
        # application-facing result again against the original Profile.
        return replace(numeric, drift_band=max(numeric.drift_band, 8.1))

    def rewrite(self, module):
        if not self.proposal.legacy and self.proposal.strategy != C2S_BASE:
            _run(self.proposal.strategy, module, 'rewrite')

    def fingerprint(self, recipe=None):
        return digest([asdict(self.proposal), recipe or self.profile.fingerprint(), self.max_target])


def proposals(profile, passes, count, n, allow_research, implementation):
    require(profile is None or type(profile) is BootstrapProfile, 'expected an immutable BootstrapProfile')
    require(profile is None or passes is None, 'bootstrap_profile and bootstrap_passes are mutually exclusive')
    require(passes is None or type(passes) in (tuple, list), 'expected an ordered bootstrap_passes list')
    if not count:
        return (None,)
    require(profile is not None or passes, 'unverified bootstrap: supply a BootstrapProfile or bootstrap_passes')
    if profile is not None:
        require(profile.slots*2 == n, 'bootstrap reference profile requires full packing')
        return (BootstrapProposal('hefra-bootstrap-'+profile.transform, profile.transform, profile.max_abs_input,
                                  implementation, legacy=True),)
    result = []
    for text in passes:
        check_strategy(text, allow_research)
        module = ir.Module.create()
        _run(text, module, 'propose')
        attrs = module.operation.attributes
        require(not list(module.body.operations) and set(attrs) == {_PROPOSAL}, 'expected isolated bootstrap proposal')
        result.append(BootstrapProposal.parse(text, attrs[_PROPOSAL], implementation))
    return tuple(result)
