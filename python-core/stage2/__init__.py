"""AOT compilation, read-only bundle inspection and native CPU serving."""
from ._inspect import inspect_bundle

__all__ = ['compile_stage2_cpu', 'inspect_bundle', 'run_cpu_bundle']


def __getattr__(name):
    if name in ('compile_stage2_cpu', 'run_cpu_bundle'):
        from . import native
        return getattr(native, name)
    raise AttributeError(name)
