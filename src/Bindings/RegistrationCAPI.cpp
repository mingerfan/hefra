#include "RegistrationCAPI.h"

#include "hefra/Dialect/Registration.h"
#include "hefra/Transforms/Passes.h"
#include "mlir/CAPI/IR.h"
#include "llvm/Config/llvm-config.h"

#include <string>

void hefraRegisterDialects(MlirDialectRegistry registry) {
  hefra::registerDialects(*unwrap(registry));
}

const char *hefraRegisterPasses() {
  static const std::string error = llvm::toString(hefra::registerPasses());
  return error.empty() ? nullptr : error.c_str();
}

const char *hefraMLIRVersion() { return LLVM_VERSION_STRING; }
