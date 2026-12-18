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

/// Register native L0 and selected upstream passes once per process.
llvm::Error registerPasses();

} // namespace hefra
