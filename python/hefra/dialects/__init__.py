"""Guarded dialect imports; this is not the full upstream ODS Python API."""

from .. import require_dialect


def __getattr__(name: str):
    if name == "__all__":
        from ..build import selected_components

        return list(selected_components()["dialects"])
    if name.startswith("__"):
        raise AttributeError(name)
    dialect = require_dialect(name)
    globals()[name] = dialect
    return dialect
