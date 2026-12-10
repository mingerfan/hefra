from hefra.component_spec import DialectSpec

COMPONENTS = (
    DialectSpec(
        name="func",
        target="MLIRFuncDialect",
        header="mlir/Dialect/Func/IR/FuncOps.h",
        cpp_type="mlir::func::FuncDialect",
    ),
)
