"""Private compiler ABI v1. Importing this module never loads a backend.

Batch results are (report: bytes, module_bytecode: bytes | None, requests: bytes).
Physical begin additionally returns the opaque plan before the batch result.
Use CompileLimits and contiguous byte control tables. Pass a single buffer
or a list/tuple of buffers or borrowed (fd, offset, size) ranges. Keep the
module and file ranges stable until return. Exact bytes can be borrowed;
other buffers are snapshotted against the working memory budget before native
execution. Only UNSUPPORTED indicates a missing implementation; diagnostics
and invalid inputs are never cache misses.
"""

from enum import IntEnum, IntFlag
import os
from typing import NoReturn


class CompilerStatus(IntEnum):
    OK = 0
    UNSUPPORTED = 1
    INVALID_ARGUMENT = 2
    DIAGNOSTIC = 3
    MEMORY_LIMIT = 4
    INTERNAL_ERROR = 5


class CompilerCapability(IntFlag):
    STAGE1_ANALYZE = 1 << 0
    STAGE1_PLAN = 1 << 1
    STAGE1_GATE1B = 1 << 2
    OFFLINE_ENCODE = 1 << 3
    PHYSICAL_PLAN = 1 << 4
    SUBPROGRAM = 1 << 5
    MULTITHREAD = 1 << 6


class CompilerNativeError(RuntimeError):
    def __init__(self, status: CompilerStatus, diagnostic: str):
        self.status = CompilerStatus(status)
        self.diagnostic = diagnostic
        super().__init__(f'{self.status.name}: {diagnostic}')


class CompilerUnsupportedError(CompilerNativeError):
    """The requested native track has not implemented this operation."""


def _raise_native_error(status: int, diagnostic: str) -> NoReturn:
    code = CompilerStatus(status)
    error = CompilerUnsupportedError if code == CompilerStatus.UNSUPPORTED else CompilerNativeError
    raise error(code, diagnostic)


def compiler_backend() -> str:
    backend = os.environ.get('HEFRA_COMPILER_BACKEND', 'python')
    if backend not in ('python', 'shadow', 'native'):
        raise ValueError('HEFRA_COMPILER_BACKEND must be python, shadow or native')
    return backend


def compiler_capabilities() -> CompilerCapability:
    from .loader import load_native

    return CompilerCapability(load_native()._compiler_capabilities_v1())
