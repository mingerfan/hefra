#ifndef HEFRA_DIALECT_FHE_FHEDIALECT_H
#define HEFRA_DIALECT_FHE_FHEDIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "fhe/Dialect.h.inc"

#define GET_TYPEDEF_CLASSES
#include "fhe/Types.h.inc"

#define GET_ATTRDEF_CLASSES
#include "fhe/Attrs.h.inc"

#define GET_OP_CLASSES
#include "fhe/Ops.h.inc"

#endif // HEFRA_DIALECT_FHE_FHEDIALECT_H
