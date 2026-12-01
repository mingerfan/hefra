"""Core upstream MLIR targets linked by Hefra's registration library and Python runtime."""

from hefra.component_spec import CoreSpec

COMPONENTS = (
    CoreSpec(targets=("MLIRIR", "MLIRParser", "MLIRPass")),
)
