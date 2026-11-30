"""Text and component helpers; use :mod:`hefra.mlir` for the official bindings.

Importing Hefra alone does not build or load the selected MLIR profile.
"""

from dataclasses import dataclass

from .components import UnsupportedComponentError, require

__all__ = ["build_hello_ir", "require_dialect", "run_passes", "UnsupportedComponentError"]
__version__ = "0.4.0"


@dataclass(frozen=True)
class Dialect:
    """A selected dialect's name, not an upstream Python dialect module."""

    name: str


def require_dialect(name: str) -> Dialect:
    """Return a descriptor for a selected dialect after checking the profile."""
    from .build import load_native, selected_components

    require("dialects", [name], selected_components())
    load_native()
    return Dialect(name)


def build_hello_ir() -> str:
    """Build and verify an empty MLIR module with a greeting attribute."""
    from .mlir import create_context, ir

    with create_context():
        module = ir.Module.create(loc=ir.Location.unknown())
        module.operation.attributes["hefra.message"] = ir.StringAttr.get("Hello, world!")
        try:
            module.operation.verify()
        except ir.MLIRError as error:
            raise RuntimeError(str(error)) from error
        return str(module)


def run_passes(ir: str, passes: list[str] | tuple[str, ...] = ()) -> str:
    """Parse a module, run selected named passes in order, and return IR text.

    Pass names are checked before bootstrapping. For structured IR and full
    pipeline syntax, use :mod:`hefra.mlir` instead.
    """
    if not isinstance(ir, str):
        raise TypeError("ir must be MLIR source text")
    if not isinstance(passes, (list, tuple)) or not all(isinstance(name, str) for name in passes):
        raise TypeError("passes must be a list or tuple of pass names")
    names = list(passes)
    from .build import selected_components

    require("passes", names, selected_components())
    if "\0" in ir:
        raise ValueError("ir must not contain NUL characters")

    from .mlir import create_context, ir as mlir_ir, passmanager

    with create_context():
        try:
            module = mlir_ir.Module.parse(ir)
        except mlir_ir.MLIRError as error:
            raise ValueError(str(error)) from error
        try:
            manager = passmanager.PassManager.parse(f"builtin.module({','.join(names)})")
            manager.run(module.operation)
            module.operation.verify()
        except (ValueError, mlir_ir.MLIRError) as error:
            raise RuntimeError(str(error)) from error
        return str(module)


def __getattr__(name: str):
    if name == "mlir_version":
        from .build import load_native

        return load_native().mlir_version
    raise AttributeError(name)
