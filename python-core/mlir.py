"""Official MLIR bindings from Hefra's selected build profile.

Importing this module bootstraps the profile via :func:`hefra.build.load_native`,
which registers the selected upstream passes with MLIR's process-wide pass
registry. Use :func:`create_context` rather than a bare ``ir.Context()`` to make
the profile's dialects available. ``ir`` and ``passmanager`` are the vendored
upstream modules, not Hefra wrappers.
"""

from importlib import import_module

from .build import load_native, selected_components
from .components import require

_registration = load_native()
from ._mlir import ir, passmanager, rewrite

inspect_type = _registration.inspect_type
inspect_attr = _registration.inspect_attr

__all__ = ["ir", "passmanager", "rewrite", "create_context", "dialect_module", "inspect_type", "inspect_attr"]


def create_context() -> ir.Context:
    """Create an official MLIR context with the selected dialect registry."""
    registration = load_native()  # Keep the active profile's build checks.
    registry = ir.DialectRegistry()
    registration.register_dialects(registry)
    context = ir.Context()
    context.append_dialect_registry(registry)
    # Operation constructors that infer result types need the dialect loaded,
    # not merely available in the registry (parsing can load it on demand).
    context.load_all_available_dialects()
    return context


def dialect_module(name: str):
    """Return generated operation wrappers for a Hefra or selected upstream dialect."""
    if name not in {"fhe", "rns", "flow", "stream", "hal", "vm"}:
        require("dialects", [name], selected_components())
    load_native()
    return import_module(f"._mlir.dialects.{name}", __package__)
