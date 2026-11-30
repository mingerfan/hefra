"""Guarded descriptors for the selected dialects, not upstream ODS modules.

Names outside the active profile raise ``hefra.UnsupportedComponentError``.
Use ``hefra.mlir.create_context()`` for the selected dialects in an official
MLIR context.
"""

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
