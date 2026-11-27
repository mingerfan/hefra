"""Guarded dialect imports; this is not the full upstream ODS Python API."""

from .. import require_dialect
from ..components import read_manifest

__all__ = list(read_manifest()["dialects"])


def __getattr__(name: str):
    if name.startswith("__"):
        raise AttributeError(name)
    dialect = require_dialect(name)
    globals()[name] = dialect
    return dialect
