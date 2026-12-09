#include "hefra/Transforms/Passes.h"

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSet.h"

#include "PassRegistration.inc"

using namespace mlir;

namespace hefra {

llvm::Error registerPasses() {
  static const std::string registrationError = []() -> std::string {
    auto passes = llvm::to_vector(generated::upstreamPasses);
    passes.append({{"hefra-verify-fhe-crypto-contract",
                    createVerifyFheCryptoContractPass},
                   {"convert-fhe-to-rns", createConvertFheToRnsPass},
                   {"hefra-verify-rns-artifact", createVerifyRnsArtifactPass},
                   {"hefra-flow-fuse-pointwise", createFlowFusePointwisePass}});
    llvm::StringSet<> seen;
    for (const auto &entry : passes) {
      if (entry.create()->getArgument() != entry.name)
        return std::string("Pass registration mismatch: ") + entry.name;
      if (!seen.insert(entry.name).second || PassInfo::lookup(entry.name) ||
          PassPipelineInfo::lookup(entry.name))
        return std::string("Pass registration conflict: ") + entry.name;
    }
    // Accept the hefra-prefixed pipeline spelling without registering the
    // same Pass TypeID twice. Existing pipelines keep convert-fhe-to-rns.
    constexpr StringLiteral lower = "hefra-convert-fhe-to-rns";
    if (!seen.insert(lower).second || PassInfo::lookup(lower) ||
        PassPipelineInfo::lookup(lower))
      return std::string("Pass registration conflict: ") + lower.str();
    for (const auto &entry : passes)
      mlir::registerPass(entry.create);
    PassPipelineRegistration<>(
        lower, "Lower CKKS arithmetic to RNS SSA",
        [](OpPassManager &pm) { pm.addPass(createConvertFheToRnsPass()); });
    return {};
  }();
  if (!registrationError.empty())
    return llvm::createStringError(std::make_error_code(std::errc::io_error),
                                   registrationError);
  return llvm::Error::success();
}

} // namespace hefra
