"""One optional, pre-materialization MLIR pipeline per Stage 1 candidate.

The compiler owns the contracts. The author's result is ordinary FHE SSA,
not a second plan language. Native code must be trusted; this is not a sandbox
or a proof that two different arithmetic programs compute the same function.
"""
from dataclasses import asdict, dataclass

from ..mlir import ir, passmanager
from ._native_data import PlanningUnsat, require
from ._native_mlir import attr, info, unpack
from ._native_templates import function_layout


@dataclass(frozen=True)
class Planning:
    """Ordered module pipelines, then independent Scale and Boot completion.

    'assist' fills gaps; 'strict' only derives consequences of the given
    operations. Boot assistance searches exits, never invents placements.
    Omitting planning from compile_stage1 retains the original compiler.
    """
    passes: tuple[str, ...] = ()
    scale: str = 'assist'
    boot: str = 'assist'

    def __post_init__(self):
        require(type(self.passes) in (list, tuple) and all(type(p) is str and p.strip() for p in self.passes),
                'planning passes must be a list or tuple of nonempty MLIR pipeline strings')
        object.__setattr__(self, 'passes', tuple(self.passes))
        for k in ('scale', 'boot'):
            v = getattr(self, k)
            require(type(v) is str and v in ('assist', 'strict'), f"planning {k} must be 'assist' or 'strict'")

    @property
    def manual(self):
        return self.scale == 'strict' and not self.passes


_VIEW = 'hefra.planning'
_PIN = 'hefra.pin'
_INFERRED = 'hefra.inferred'
_DECLINE = 'hefra.decline'
SEAL = 'hefra.seal'
_MANAGEMENT = {'fhe.mod_drop', 'fhe.rescale_next', 'fhe.relin', 'fhe.reinterpret_scale', 'fhe.bootstrap'}
_RESOURCES = {'fhe.const_raw', 'fhe.custom_call'}


def _port(ty, *, output=False):
    t = info(ty)
    if not t or t['kind'] not in ('fhe.ct', 'fhe.pt'):
        return ty
    # A planned return may acquire a different level, scale or component
    # count (e.g. refreshing a fixed input). The defining explicit operations
    # are pinned separately; input commitments must never be relaxed.
    fields = ('kind', 'ctx', 'keyset')
    if not output:
        fields += ('ncomp', 'level', 'scale')
    return {k: t[k] for k in fields if t.get(k) is not None}


def _matches(port, ty):
    if type(port) is not dict:
        return ty == port
    t = info(ty)
    return t is not None and all(t.get(k) == value for k, value in port.items())


def _ports(fn):
    f = ir.FunctionType(ir.TypeAttr(fn.attributes['function_type']).value)
    return list(f.inputs), list(f.results)


class AuthorPipeline:
    """Capture source commitments in the existing inventory walk, not per pass."""

    def __init__(self, module, fn, planning):
        self.planning = planning
        self.attrs = dict(module.operation.attributes.items())
        require(not self.attrs.keys() & {_VIEW, _DECLINE}, 'reserved planning metadata on source')
        self.name = fn.attributes['sym_name']
        inputs, outputs = _ports(fn)
        self.inputs = [_port(t) for t in inputs]
        self.outputs = [_port(t, output=True) for t in outputs]
        self.pins = []

    def capture(self, op, inferred):
        if op in inferred:
            op.attributes[_INFERRED] = ir.UnitAttr.get()
            return
        if op.name not in _RESOURCES and op.name not in _MANAGEMENT and op.name != 'fhe.encode':
            return
        attrs = dict(op.attributes.items())
        ports = [_port(v.type) for v in op.results]
        if op.name == 'fhe.encode' and not attrs and not {'level', 'scale'}.intersection(ports[0]):
            return  # unconstrained encode may be split by consumer
        op.attributes[_PIN] = attr(len(self.pins))
        self.pins.append((op.name, attrs, ports))

    def _check(self, module):
        fn = function_layout(module)[0]
        inputs, outputs = _ports(fn)
        require(fn.attributes['sym_name'] == self.name and len(inputs) == len(self.inputs) and
                len(outputs) == len(self.outputs) and
                all(_matches(p, t) for p, t in zip(self.inputs + self.outputs, inputs + outputs, strict=True)),
                'planning pass changed a fixed entry port')
        remaining = set(range(len(self.pins)))
        boots = automatic = 0
        for view in fn.regions[0].blocks[0].operations:
            op = view.operation
            a = op.attributes
            if _INFERRED in a:
                del a[_INFERRED]
            if self.planning.scale == 'strict' and SEAL in a:
                del a[SEAL]  # all uses are already sealed
            if _PIN in a:
                i = unpack(a[_PIN])
                del a[_PIN]
                require(type(i) is int and i in remaining, 'invalid or duplicate planning source pin')
                remaining.remove(i)
                name, attrs, ports = self.pins[i]
                require(op.name == name and all(k in a and a[k] == v for k, v in attrs.items()) and
                        len(ports) == len(op.results) and
                        all(_matches(p, v.type) for p, v in zip(ports, op.results, strict=True)),
                        f'planning pass changed a fixed {name} decision')
                if name == 'fhe.bootstrap' and 'real_projection' not in attrs:
                    require('real_projection' not in a or unpack(a['real_projection']) is False,
                            'bootstrap projection changed')
            else:
                require(op.name not in _RESOURCES, 'planning pass introduced a new raw source or custom call')
                if op.name == 'fhe.bootstrap':
                    require('real_projection' not in a or unpack(a['real_projection']) is False,
                            'planning cannot introduce a real projection')
            if op.name == 'fhe.bootstrap':
                boots += 1
                automatic += 'target_level' not in a and info(op.result.type)['level'] is None
        require(not remaining, 'planning pass removed an explicit source decision or resource')
        return boots, automatic

    def run(self, module, ctx, profile, bounds, contract):
        spec = dict(version=1, scale=self.planning.scale, boot_mode=self.planning.boot,
                    context=ctx.to_dict(), profile={k: float(v) for k, v in asdict(profile).items()},
                    ladder=ctx.ladder(profile.bottom_scale),
                    divisors=[1., *(ctx.divisor(i) for i in range(1, len(ctx.basis_at_level)))],
                    inputs=bounds)
        if contract is not None:
            spec['boot'] = dict(input_level=contract.proposal.input_level, max_target=contract.max_target,
                                strategy=contract.proposal.strategy, real_projection=contract.real_projection,
                                max_abs_input=float(contract.profile.max_abs_input))
        a = module.operation.attributes
        a[_VIEW] = attr(spec)
        for pipeline in self.planning.passes:
            text = pipeline if pipeline.startswith('builtin.module(') else f'builtin.module({pipeline})'
            pm = passmanager.PassManager.parse(text)
            # The entire author pipeline is one transformation. Check its
            # result once before handing the block back to the materializer.
            pm.enable_verifier(False)
            pm.run(module.operation)
            if _DECLINE in a:
                break
        module.operation.verify()
        if _VIEW in a:
            del a[_VIEW]
        reason = None
        if _DECLINE in a:
            reason = unpack(a[_DECLINE])
            del a[_DECLINE]
            require(type(reason) is str and reason.strip(), 'expected a nonempty hefra.decline reason')
        require(dict(a.items()) == self.attrs, 'planning pass changed module contracts')
        boots, automatic = self._check(module)
        if reason is not None:
            raise PlanningUnsat(f'planning candidate declined: {reason}')
        require(not boots or contract is not None, 'planning inserted bootstrap without a decomposition strategy')
        return (contract if boots else None), bool(automatic)
