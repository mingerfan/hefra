"""Phase-1 bridge from arranger slot-level lowering to hefra.dsl.native."""

from __future__ import annotations

from importlib import import_module

_LAZY_EXPORTS = {
    "HefraBackend": (".backend", "HefraBackend"),
    "HefraCipher": (".backend", "HefraCipher"),
    "HefraOp": (".backend", "HefraOp"),
    "normalize_rotation_step": (".backend", "normalize_rotation_step"),
    "ExportBundle": (".exporter", "ExportBundle"),
    "export_callable": (".exporter", "export_callable"),
    "export_ptdsl_program": (".exporter", "export_ptdsl_program"),
    "SimFheModule": (".sim_hefra", "SimFheModule"),
    "evaluate_exported_module": (".sim_hefra", "evaluate_exported_module"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        mod_name, attr = _LAZY_EXPORTS[name]
        mod = import_module(mod_name, __name__)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
