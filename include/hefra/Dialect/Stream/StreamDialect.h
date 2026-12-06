#ifndef HEFRA_DIALECT_STREAM_STREAMDIALECT_H
#define HEFRA_DIALECT_STREAM_STREAMDIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "stream/Dialect.h.inc"

#define GET_TYPEDEF_CLASSES
#include "stream/Types.h.inc"

#define GET_OP_CLASSES
#include "stream/Ops.h.inc"

#endif // HEFRA_DIALECT_STREAM_STREAMDIALECT_H
