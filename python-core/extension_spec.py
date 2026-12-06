"""Typed local declarations for auto-discovered Hefra C++/Python extensions."""

from dataclasses import dataclass
from pathlib import PurePosixPath
import re

from .component_spec import DialectSpec, PassSpec


def _check_pattern(value: str, pattern: str, field: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError(f"Invalid extension {field}: {value!r}")


def _check_relative_path(value: str, suffix: str, field: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Invalid extension {field}: {value!r}")
    if "\\" in value or "\n" in value or "\r" in value:
        raise ValueError(f"Extension {field} must use relative POSIX paths: {value!r}")
    path = PurePosixPath(value)
    raw_parts = value.split("/")
    if not path.parts or path.is_absolute() or any(part in ("", ".", "..") for part in raw_parts):
        raise ValueError(f"Extension {field} must stay inside its directory: {value!r}")
    if not value.endswith(suffix):
        raise ValueError(f"Extension {field} must end with {suffix!r}: {value!r}")
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", part) for part in path.parts):
        raise ValueError(f"Invalid characters in extension {field}: {value!r}")


def _check_tuple(value: object, field: str) -> tuple:
    if not isinstance(value, tuple):
        raise ValueError(f"ExtensionSpec.{field} must be a tuple, got {type(value).__name__}")
    return value


def validate_derived_from(value: object) -> str:
    """Validate repository-relative POSIX provenance strings."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Invalid extension derived_from: {value!r}")
    raw_derived = value.strip()
    if (
        raw_derived != value
        or "\\" in raw_derived
        or "\n" in raw_derived
        or "\r" in raw_derived
        or ":" in raw_derived
    ):
        raise ValueError(
            f"Extension derived_from must be a clean repository-relative POSIX path: {value!r}"
        )
    derived_path = PurePosixPath(raw_derived)
    if (
        not derived_path.parts
        or derived_path.is_absolute()
        or any(part in ("", ".", "..") for part in raw_derived.split("/"))
    ):
        raise ValueError(
            f"Extension derived_from must be repository-relative without '..': {value!r}"
        )
    return raw_derived


@dataclass(frozen=True)
class ExtensionSpec:
    """Declarative metadata for a self-contained extension directory.

    When ``sources`` is ``None``, all public ``*.cpp`` files under the extension
    directory are discovered automatically. When ``python_sources`` is ``None``,
    hoisted extensions under ``extensions/`` automatically expose public ``*.py``
    files (excluding ``hefra_ext.py``), while ``benchmarks/`` and ``examples/``
    expose only explicitly listed Python modules.
    """

    sources: tuple[str, ...] | None = None
    python_sources: tuple[str, ...] | None = None
    mlir_targets: tuple[str, ...] = ()
    dialects: tuple[DialectSpec, ...] = ()
    passes: tuple[PassSpec, ...] = ()
    pass_prefix: str | None = None
    derived_from: str | None = None
    registration_kinds: tuple[str, ...] = ("passes",)
    cuda_kernels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        kinds = _check_tuple(self.registration_kinds, "registration_kinds")
        if any(kind not in ("passes", "host_funcs") for kind in kinds) or len(kinds) != len(set(kinds)):
            raise ValueError("ExtensionSpec.registration_kinds must contain unique 'passes' or 'host_funcs' entries")
        for path in _check_tuple(self.cuda_kernels, "cuda_kernels"):
            _check_relative_path(path, ".cu", "cuda_kernel")
        if len(set(self.cuda_kernels)) != len(self.cuda_kernels):
            raise ValueError("ExtensionSpec.cuda_kernels contains duplicate paths")
        if self.sources is not None:
            for item in _check_tuple(self.sources, "sources"):
                _check_relative_path(item, ".cpp", "source")
        if self.python_sources is not None:
            for item in _check_tuple(self.python_sources, "python_sources"):
                _check_relative_path(item, ".py", "python_source")
                filename = PurePosixPath(item).name
                if filename == "hefra_ext.py":
                    raise ValueError("ExtensionSpec.python_sources must not include 'hefra_ext.py'")
                if filename == "__init__.py":
                    raise ValueError(
                        "ExtensionSpec.python_sources must not include '__init__.py'; "
                        "Hefra generates package __init__.py files automatically"
                    )
        for target in _check_tuple(self.mlir_targets, "mlir_targets"):
            _check_pattern(target, r"[A-Za-z0-9_][A-Za-z0-9_.:+-]*", "CMake target")
        for dialect in _check_tuple(self.dialects, "dialects"):
            if not isinstance(dialect, DialectSpec):
                raise ValueError(
                    f"ExtensionSpec.dialects entries must be DialectSpec, got {type(dialect).__name__}"
                )
        for pass_spec in _check_tuple(self.passes, "passes"):
            if not isinstance(pass_spec, PassSpec):
                raise ValueError(
                    f"ExtensionSpec.passes entries must be PassSpec, got {type(pass_spec).__name__}"
                )
        if self.pass_prefix is not None:
            _check_pattern(self.pass_prefix, r"[A-Za-z][A-Za-z0-9_.-]*", "pass_prefix")
        if self.derived_from is not None:
            validate_derived_from(self.derived_from)
