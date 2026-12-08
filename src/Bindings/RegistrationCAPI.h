#pragma once

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif
MLIR_CAPI_EXPORTED void hefraRegisterDialects(MlirDialectRegistry registry);
// Returns a static error message, or nullptr on success.
MLIR_CAPI_EXPORTED const char *hefraRegisterPasses();
MLIR_CAPI_EXPORTED const char *hefraMLIRVersion();

MLIR_CAPI_EXPORTED int hefraHasNvptxCodegen(void);
// count == -1 selects all entries. On success, emit PTX and return an array
// of [entry name, binding count] pairs owned by module's context. On failure,
// emit the error instead and return a null attribute. No cross-DSO allocation.
MLIR_CAPI_EXPORTED MlirAttribute hefraCompileFlowPointwisePtx(
    MlirModule module, int sm, int wordBytes, intptr_t count,
    const MlirStringRef *entries, MlirStringCallback emit, void *userData);

// Return a builtin DictionaryAttr owned by the input's MLIR context, or a
// null attribute for unsupported/null inputs. Optional fields use UnitAttr.
MLIR_CAPI_EXPORTED MlirAttribute hefraInspectType(MlirType type);
MLIR_CAPI_EXPORTED MlirAttribute hefraInspectAttr(MlirAttribute attr);
#ifdef __cplusplus
}
#endif
