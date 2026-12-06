#ifndef HEFRA_DIALECT_HAL_HALDIALECT_H
#define HEFRA_DIALECT_HAL_HALDIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "hal/Dialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "hal/Types.h.inc"
#define GET_OP_CLASSES
#include "hal/Ops.h.inc"

#endif // HEFRA_DIALECT_HAL_HALDIALECT_H
