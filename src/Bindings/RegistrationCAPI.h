#pragma once

#include "mlir-c/IR.h"

extern "C" {
MLIR_CAPI_EXPORTED void hefraRegisterDialects(MlirDialectRegistry registry);
// Returns a static error message, or nullptr on success.
MLIR_CAPI_EXPORTED const char *hefraRegisterPasses();
MLIR_CAPI_EXPORTED const char *hefraMLIRVersion();
}
