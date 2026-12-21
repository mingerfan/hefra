#pragma once

#include "hefra/Compiler/BatchABI.h"

#ifdef __cplusplus
extern "C" {
#endif
MLIR_CAPI_EXPORTED uint64_t hefraCompilerCapabilitiesV1(void);

// All calls with result** require a non-null out parameter. Release every
// non-null result, including diagnostics on failure. A boundary failure
// (e.g. allocation failure) may return only the status and a null result.
MLIR_CAPI_EXPORTED HefraCompilerStatus hefraCompilerRunV1(
    const HefraCompilerRequestV1 *request, HefraCompilerResultHandle **result);
// Returns OK for a valid view; view->status is the original call status.
MLIR_CAPI_EXPORTED HefraCompilerStatus hefraCompilerResultViewV1(
    const HefraCompilerResultHandle *result, HefraCompilerResultViewV1 *view);
MLIR_CAPI_EXPORTED void hefraCompilerReleaseV1(HefraCompilerResultHandle *result);

// Begin publishes an owned plan only on success. Sequential use only:
// begin -> [bind] -> finish -> release. Release is also valid at any earlier
// point. Bind failure and finish consume the plan's state, not its handle.
MLIR_CAPI_EXPORTED HefraCompilerStatus hefraPhysicalBeginV1(
    const HefraCompilerRequestV1 *request, HefraPhysicalPlanHandle **plan,
    HefraCompilerResultHandle **result);
MLIR_CAPI_EXPORTED HefraCompilerStatus hefraPhysicalBindV1(
    HefraPhysicalPlanHandle *plan, MlirStringRef layouts,
    HefraCompilerResultHandle **result);
MLIR_CAPI_EXPORTED HefraCompilerStatus hefraPhysicalFinishV1(
    HefraPhysicalPlanHandle *plan, MlirStringRef images, MlirStringRef mounts,
    HefraCompilerResultHandle **result);
MLIR_CAPI_EXPORTED void hefraPhysicalReleaseV1(HefraPhysicalPlanHandle *plan);
#ifdef __cplusplus
}
#endif
