"""Offline AOT compilation and standalone single-device bundle execution."""
from ._inspect import inspect_bundle

__all__ = ['compile_stage2', 'compile_stage2_cpu', 'compile_stage2_cuda', 'inspect_bundle',
           'run_cpu_bundle', 'run_cuda_bundle']


def __getattr__(name):
    if name in ('run_cpu_bundle', 'run_cuda_bundle'):
        from . import _native_runtime
        return getattr(_native_runtime, name)
    if name in ('compile_stage2', 'compile_stage2_cpu', 'compile_stage2_cuda'):
        from . import native
        return getattr(native, name)
    raise AttributeError(name)
