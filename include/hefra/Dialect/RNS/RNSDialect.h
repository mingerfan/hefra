#ifndef HEFRA_DIALECT_RNS_RNSDIALECT_H
#define HEFRA_DIALECT_RNS_RNSDIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "rns/Dialect.h.inc"

#define GET_ATTRDEF_CLASSES
#include "rns/Attrs.h.inc"
#define GET_TYPEDEF_CLASSES
#include "rns/Types.h.inc"
#define GET_OP_CLASSES
#include "rns/Ops.h.inc"

#endif // HEFRA_DIALECT_RNS_RNSDIALECT_H
