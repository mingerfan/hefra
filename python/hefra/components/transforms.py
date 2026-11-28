from hefra.component_spec import PassSpec

COMPONENTS = (
    PassSpec(
        name="canonicalize",
        target="MLIRTransforms",
        header="mlir/Transforms/Passes.h",
        factory="mlir::createCanonicalizerPass",
    ),
    PassSpec(
        name="cse",
        target="MLIRTransforms",
        header="mlir/Transforms/Passes.h",
        factory="mlir::createCSEPass",
    ),
)
