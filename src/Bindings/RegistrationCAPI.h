#pragma once

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif
MLIR_CAPI_EXPORTED void hefraRegisterDialects(MlirDialectRegistry registry);
// Returns a static error message, or nullptr on success.
MLIR_CAPI_EXPORTED const char *hefraRegisterPasses();
MLIR_CAPI_EXPORTED const char *hefraMLIRVersion();

// Return a builtin DictionaryAttr owned by the input's MLIR context, or a
// null attribute for unsupported/null inputs. Optional fields use UnitAttr.
MLIR_CAPI_EXPORTED MlirAttribute hefraInspectType(MlirType type);
MLIR_CAPI_EXPORTED MlirAttribute hefraInspectAttr(MlirAttribute attr);
#ifdef __cplusplus
}
#endif
