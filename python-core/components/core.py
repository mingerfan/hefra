"""Direct targets used by Hefra's IR parser and pass runner."""

from hefra.component_spec import CoreSpec

COMPONENTS = (
    CoreSpec(targets=("MLIRIR", "MLIRParser", "MLIRPass")),
)
