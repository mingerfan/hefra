"""Offline AOT compilation and standalone CPU and CUDA bundle execution."""
from ._inspect import inspect_bundle

__all__ = ['compile_stage2', 'compile_stage2_cpu', 'compile_stage2_cuda', 'inspect_bundle',
           'run_cpu_bundle', 'run_cuda_bundle', 'run_multigpu_bundle', 'CUDA_ASYNC_BUILTINS', 'MULTIGPU_BUILTINS',
           'KernelCall', 'CpuKernel', 'CudaKernel', 'KernelOverride', 'SyncHostFunction', 'ckks', 'NATIVE']


def __getattr__(name):
    if name in ('run_cpu_bundle', 'run_cuda_bundle', 'run_multigpu_bundle', 'CUDA_ASYNC_BUILTINS', 'MULTIGPU_BUILTINS'):
        from . import _native_runtime
        return getattr(_native_runtime, name)
    if name in ('compile_stage2', 'compile_stage2_cpu', 'compile_stage2_cuda', 'KernelCall', 'CpuKernel', 'CudaKernel',
                'KernelOverride', 'SyncHostFunction', 'ckks', 'NATIVE'):
        from . import native
        return getattr(native, name)
    raise AttributeError(name)
