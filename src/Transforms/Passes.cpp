#include "hefra/Transforms/Passes.h"

#include "PassRegistration.inc"
#include "mlir/Pass/PassRegistry.h"

#include <string>
#include <system_error>

namespace hefra {

llvm::Error registerPasses() {
  // Validate the generated table before changing the global registry.
  // Function-local static initialization is thread-safe and idempotent.
  static const std::string registrationError = []() -> std::string {
    for (const auto &entry : generated::upstreamPasses) {
      if (entry.create()->getArgument() != entry.name)
        return std::string("Pass registration mismatch: ") + entry.name;
      if (mlir::PassInfo::lookup(entry.name) != nullptr)
        return std::string("Pass registration conflict: ") + entry.name;
    }
    for (const auto &entry : generated::upstreamPasses)
      mlir::registerPass(entry.create);
    return {};
  }();
  if (!registrationError.empty())
    return llvm::createStringError(std::make_error_code(std::errc::io_error),
                                   registrationError);
  return llvm::Error::success();
}

bool isConfiguredPass(llvm::StringRef name) {
  for (const auto &entry : generated::upstreamPasses)
    if (name == entry.name)
      return true;
  return false;
}

} // namespace hefra
