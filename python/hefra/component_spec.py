"""Typed entry-point descriptions, not a replacement for upstream CMake dependencies."""

from dataclasses import dataclass
from pathlib import PurePosixPath
import re


def _identifier(value: str, pattern: str, field: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError(f"Invalid component {field}: {value!r}")


def _target(value: str) -> None:
    _identifier(value, r"[A-Za-z0-9_][A-Za-z0-9_.:+-]*", "CMake target")


def _entry(name: str, target: str, header: str, symbol: str) -> None:
    _identifier(name, r"[A-Za-z_][A-Za-z0-9_.-]*", "name")
    _target(target)
    _identifier(header, r"[A-Za-z0-9_./-]+\.h", "header")
    if PurePosixPath(header).is_absolute() or ".." in PurePosixPath(header).parts:
        raise ValueError(f"Component header must be an include-relative path: {header!r}")
    _identifier(symbol, r"[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*", "C++ symbol")


@dataclass(frozen=True)
class CoreSpec:
    targets: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.targets, tuple) or not self.targets:
            raise ValueError("CoreSpec.targets must be a nonempty tuple of upstream targets")
        for target in self.targets:
            _target(target)


@dataclass(frozen=True)
class DialectSpec:
    name: str
    target: str
    header: str
    cpp_type: str

    def __post_init__(self) -> None:
        _entry(self.name, self.target, self.header, self.cpp_type)


@dataclass(frozen=True)
class PassSpec:
    name: str
    target: str
    header: str
    factory: str

    def __post_init__(self) -> None:
        _entry(self.name, self.target, self.header, self.factory)
