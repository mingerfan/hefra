"""Stage 2 entry points. Reference-only planners are imported on demand."""
from importlib import import_module

_MODULES = {
    'bundle_emit': ('inspect_bundle', 'lower_to_hal', 'lower_to_vm', 'read_bundle', 'write_bundle'),
    'encode_plan': ('OnlineContract', 'plan_plain_encoding'),
    'fusion': ('fuse_pointwise',),
    'ir': ('CompileError', 'RnsOp', 'RnsProgram', 'Tensor'),
    'scheduler': ('schedule',),
    'sharding': ('Evk', 'KernelProvider', 'inject_topology', 'lower_to_flow'),
}
_EXPORTS = {name: mod for mod, names in _MODULES.items() for name in names}
__all__ = sorted((*_EXPORTS, 'compile_plan'))


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module('.' + _EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


def compile_plan(program, query, *, sharding=None, encoding=None, scheduling=None):
    """Reference planner. Native CPU AOT lives in :mod:`hefra.stage2.native`."""
    from .encode_plan import plan_plain_encoding
    from .fusion import fuse_pointwise
    from .scheduler import schedule
    from .sharding import lower_to_flow

    flow = lower_to_flow(program, query, **(sharding or {}))
    flow = fuse_pointwise(flow)
    flow = plan_plain_encoding(flow, query, program, **(encoding or {}))
    return schedule(flow, query, **(scheduling or {}))
