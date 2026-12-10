from hefra.component_spec import DialectSpec

COMPONENTS = (
    DialectSpec(
        name="arith",
        target="MLIRArithDialect",
        header="mlir/Dialect/Arith/IR/Arith.h",
        cpp_type="mlir::arith::ArithDialect",
    ),
)
