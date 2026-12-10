"""Device IR and NVPTX code generation (no CUDA runtime dependency)."""

from hefra.component_spec import CoreSpec, DialectSpec, PassSpec

COMPONENTS = (
    CoreSpec(("MLIRNVVMToLLVMIRTranslation", "LLVMNVPTXCodeGen")),
    DialectSpec("gpu", "MLIRGPUDialect", "mlir/Dialect/GPU/IR/GPUDialect.h", "mlir::gpu::GPUDialect"),
    DialectSpec("nvvm", "MLIRNVVMDialect", "mlir/Dialect/LLVMIR/NVVMDialect.h", "mlir::NVVM::NVVMDialect"),
    PassSpec("convert-gpu-to-nvvm", "MLIRGPUToNVVMTransforms", "mlir/Conversion/GPUToNVVM/GPUToNVVMPass.h", "mlir::createConvertGpuOpsToNVVMOps"),
)
