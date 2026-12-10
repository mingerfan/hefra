"""Hefra's package metadata; use :mod:`hefra.mlir` for the official bindings.

Importing Hefra alone does not build or load the selected MLIR profile.
"""

import builtins as _builtins
from importlib.abc import Loader as _Loader, MetaPathFinder as _MetaPathFinder
from importlib.machinery import ModuleSpec as _ModuleSpec
import sys as _sys

from ._native.errors import UnsupportedComponentError, UnsupportedExtensionError
from .layers import LayerSpec, _RESERVED_HEFRA_PACKAGES

__all__ = ["LayerSpec", "UnsupportedComponentError", "UnsupportedExtensionError"]
__version__ = "0.4.0"


class _HefraLayerLoader(_Loader):
    def __init__(self, package: str, directory: str) -> None:
        self._package = package
        self._directory = directory

    def create_module(self, spec: _ModuleSpec):
        return None

    def exec_module(self, module) -> None:
        from ._native.loader import extension_package_dir

        pkg_dir = extension_package_dir(self._package)
        module.__doc__ = f"Auto-discovered Hefra extensions for '{self._directory}/'."
        module.__package__ = module.__name__
        module.__path__ = [_builtins.str(pkg_dir)] if pkg_dir is not None else []


class _HefraLayerFinder(_MetaPathFinder):
    _hefra_layer_finder = True

    def find_spec(self, fullname: str, path=None, target=None) -> _ModuleSpec | None:
        if not fullname.startswith("hefra."):
            return None
        package = fullname[6:]
        if not package or "." in package or package.startswith("_") or package in _RESERVED_HEFRA_PACKAGES:
            return None
        from ._native.loader import extension_layer_directory

        directory = extension_layer_directory(package)
        if directory is None:
            return None
        return _ModuleSpec(fullname, _HefraLayerLoader(package, directory), is_package=True)


def _install_layer_finder() -> None:
    _sys.meta_path[:] = [
        finder for finder in _sys.meta_path
        if not _builtins.getattr(finder, "_hefra_layer_finder", False)
    ]
    _sys.meta_path.insert(0, _HefraLayerFinder())


_install_layer_finder()


def __getattr__(name: str):
    if name == "mlir_version":
        from ._native.loader import load_native

        return load_native().mlir_version
    raise _builtins.AttributeError(name)
