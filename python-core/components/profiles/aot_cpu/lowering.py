"""Upstream entries needed for offline native lowering; no ExecutionEngine."""

from hefra.component_spec import CoreSpec, DialectSpec, PassSpec

COMPONENTS = (
    CoreSpec(("MLIRLLVMToLLVMIRTranslation", "MLIRBuiltinToLLVMIRTranslation", "LLVMTarget")),
    DialectSpec("linalg", "MLIRLinalgDialect", "mlir/Dialect/Linalg/IR/Linalg.h", "mlir::linalg::LinalgDialect"),
    DialectSpec("scf", "MLIRSCFDialect", "mlir/Dialect/SCF/IR/SCF.h", "mlir::scf::SCFDialect"),
    DialectSpec("memref", "MLIRMemRefDialect", "mlir/Dialect/MemRef/IR/MemRef.h", "mlir::memref::MemRefDialect"),
    DialectSpec("vector", "MLIRVectorDialect", "mlir/Dialect/Vector/IR/VectorOps.h", "mlir::vector::VectorDialect"),
    DialectSpec("llvm", "MLIRLLVMDialect", "mlir/Dialect/LLVMIR/LLVMDialect.h", "mlir::LLVM::LLVMDialect"),
    PassSpec("convert-linalg-to-loops", "MLIRLinalgTransforms", "mlir/Dialect/Linalg/Passes.h", "mlir::createConvertLinalgToLoopsPass"),
    PassSpec("convert-scf-to-cf", "MLIRSCFToControlFlow", "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h", "mlir::createSCFToControlFlowPass"),
    PassSpec("convert-cf-to-llvm", "MLIRControlFlowToLLVM", "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h", "mlir::createConvertControlFlowToLLVMPass"),
    PassSpec("convert-arith-to-llvm", "MLIRArithToLLVM", "mlir/Conversion/ArithToLLVM/ArithToLLVM.h", "mlir::createArithToLLVMConversionPass"),
    PassSpec("convert-func-to-llvm", "MLIRFuncToLLVM", "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h", "mlir::createConvertFuncToLLVMPass"),
    PassSpec("finalize-memref-to-llvm", "MLIRMemRefToLLVM", "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h", "mlir::createFinalizeMemRefToLLVMConversionPass"),
    PassSpec("convert-vector-to-llvm", "MLIRVectorToLLVMPass", "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVMPass.h", "mlir::createConvertVectorToLLVMPass"),
)
