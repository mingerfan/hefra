"""Small MLIR API with build checks before the first native import."""

from dataclasses import dataclass

from .components import UnsupportedComponentError, require

__all__ = ["build_hello_ir", "require_dialect", "run_passes", "UnsupportedComponentError"]
__version__ = "0.3.0"


@dataclass(frozen=True)
class Dialect:
    name: str


def require_dialect(name: str) -> Dialect:
    require("dialects", [name])  # Reject unsupported requests before any build.
    from .build import load_native
    load_native()
    return Dialect(name)


def build_hello_ir() -> str:
    from .build import load_native
    return load_native().build_hello_ir()


def run_passes(ir: str, passes: list[str] | tuple[str, ...] = ()) -> str:
    if not isinstance(ir, str):
        raise TypeError("ir must be MLIR source text")
    if not isinstance(passes, (list, tuple)) or not all(isinstance(name, str) for name in passes):
        raise TypeError("passes must be a list or tuple of pass names")
    names = list(passes)
    require("passes", names)  # Validate the entire request before running any pass.
    from .build import load_native
    return load_native().run_passes(ir, names)


def __getattr__(name: str):
    if name == "mlir_version":
        from .build import load_native
        return load_native().mlir_version
    raise AttributeError(name)
