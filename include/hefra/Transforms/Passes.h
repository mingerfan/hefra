#pragma once

#include "llvm/Support/Error.h"

#include <memory>

namespace mlir {
class Pass;
}

namespace hefra {

std::unique_ptr<mlir::Pass> createVerifyFheCryptoContractPass();
std::unique_ptr<mlir::Pass> createConvertFheToRnsPass();
/// Internal conversion postcondition; not registered as a pipeline option.
std::unique_ptr<mlir::Pass> createVerifyConvertedRnsPass();
/// The registered Gate 1B always verifies the full portable layout.
std::unique_ptr<mlir::Pass> createVerifyRnsArtifactPass();
std::unique_ptr<mlir::Pass> createFlowFusePointwisePass();

// Stage 2 fusion hooks currently validate options without rewriting IR.
std::unique_ptr<mlir::Pass> createCancelInversePass();
std::unique_ptr<mlir::Pass> createContractMaddPass();
std::unique_ptr<mlir::Pass> createOutlineNttCrtPass();
std::unique_ptr<mlir::Pass> createOutlineMacPass();

/// Register native L0 and selected upstream passes once per process.
llvm::Error registerPasses();

} // namespace hefra
