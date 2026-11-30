"""Hefra's package metadata; use :mod:`hefra.mlir` for the official bindings.

Importing Hefra alone does not build or load the selected MLIR profile.
"""

from .components import UnsupportedComponentError
from .extensions import UnsupportedExtensionError

__all__ = ["UnsupportedComponentError", "UnsupportedExtensionError"]
__version__ = "0.4.0"


def __getattr__(name: str):
    if name == "mlir_version":
        from .build import load_native

        return load_native().mlir_version
    raise AttributeError(name)
