"""One compilation's native Gate 1A trial → final numeric handoff.

A HAB1 report is immutable and contains no MLIR handles or authorizations.
The final gate still builds its own request and runs the native hard gate.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from io import BytesIO
import os

from .._native.inspect_cache import active_scope
from ..cache import canonical_json
from ..mlir import ir
from ._native_bootstrap import _PROFILE
from ._native_contracts import DEFAULT_CUSTOM_CALLS
from ._native_data import CryptoContext, Profile, Stage1Error, require
from .nonlinear import DEFAULT_RECIPES


@dataclass(frozen=True)
class _Result:
    module: ir.Module
    evidence: tuple
    report: bytes


@dataclass
class Trial:
    result: _Result | None = None


@contextmanager
def gate(trial, module, *, capture=False):
    # Only these two calls in compile_stage1 participate. No cache argument on
    # the public verifier, no inherited state in nested compilations or tasks.
    scope = active_scope()
    if trial is None or scope is None or os.environ.get('HEFRA_E1_REUSE') == '0':
        yield
        return
    saved = trial.result
    trial.result = None  # consume once; release handles before conversion
    if not capture and (saved is None or saved.module is not module):
        yield
        return
    scope.pt_refs[prepare] = module, trial, None if capture else saved
    try:
        yield
    except BaseException:
        trial.result = None  # discard even on shadow mismatch or PlanningUnsat
        raise
    finally:
        del scope.pt_refs[prepare]


def _bindings(ctx, bootstrap, switches, capture):
    # Region.replay has checked each record against its actual witness and
    # Layer.control. Re-derive the pending name, rather than dropping scopes.
    scopes, definitions = {}, []
    for r in bootstrap.definitions():
        pending = r.spec.control(ctx, None, r.record['witness_sha256'])
        if capture and (r.implementation is not None or r.record != pending):
            return None
        scopes[r.symbol] = pending['definition_id']
        definitions.append(r.record | dict(definition_id=pending['definition_id'], implementation_sha256=None))
    if len(set(scopes.values())) != len(scopes):
        return None
    # Keep full schedules, origins, call order/multiplicity, and every site,
    # scheme and choice. Only implementation-dependent names may differ.
    plans = [(replace(p, regions=()).manifest(), asdict(p.contract),
              [(scopes[r.symbol], r.start, r.indices) for r in p.regions]) for p in bootstrap.plans]
    ks = asdict(switches)
    for site in ks['sites']:
        req = site['requirement']
        req['scope'] = scopes.get(req['scope'], req['scope'])
    return canonical_json([bootstrap.input_digest, plans, definitions, ks])


def _implementations(ctx, bootstrap, switches):
    from ._native_c2s_plan import _signature
    for r in bootstrap.definitions():
        try:
            shell, _ = r._ports(ctx, switches)
            impl = ir.Module.parse(r.implementation)
            impl.operation.verify()
            require(_signature(impl) == _signature(shell) and r._check(ctx, impl) == r.record['implementation_sha256'],
                    'C2S frozen implementation mismatch')
        except Exception as exc:
            raise Stage1Error(f'C2S frozen implementation mismatch: {exc}') from exc


def prepare(module, block, context, profile, allow_research, bootstrap, switches, control, sources, input_bounds,
            custom_calls, recipes):
    """Return a trial report sink or a matching immutable numeric report, never both."""
    scope = active_scope()
    entry = scope.pt_refs.get(prepare) if scope is not None else None
    if (entry is None or entry[0] is not module or type(context) is not CryptoContext or
            type(profile) is not Profile or switches is None or type(input_bounds) is not dict or
            custom_calls is not DEFAULT_CUSTOM_CALLS or recipes is not DEFAULT_RECIPES):
        return None, None
    _, trial, saved = entry
    bindings = _bindings(context, bootstrap, switches, saved is None)
    if bindings is None:
        return None, None
    # Bytecode covers all operands/uses, returns, order, types and attributes;
    # additionally retain the live block, arguments and defining operations.
    # _layout independently authenticates the private _PROFILE digests.
    body = BytesIO()
    block.owner.operation.write_bytecode(body)
    functions = tuple((op.operation, tuple((k, v) for k, v in op.attributes.items() if k != _PROFILE))
                      for op in module.body.operations)
    # Full HFA1 control includes the planned range endpoint IDs and every
    # partition. Keep it verbatim even when the final hard gate reuses HAB1.
    evidence = (control, sources, bindings,
                canonical_json([context.to_dict(), profile.manifest(), allow_research, sorted(input_bounds.items())]),
                body.getvalue(), tuple(module.operation.attributes.items()), functions,
                block, tuple(block.arguments), tuple(v.operation for v in block.operations))
    if saved is None:
        def store(report):
            trial.result = _Result(module, evidence, bytes(report))
        return store, None
    try:
        if saved.evidence != evidence:
            return None, None
    except RuntimeError:  # invalidated MLIR handle
        return None, None
    _implementations(context, bootstrap, switches)
    return None, saved.report
