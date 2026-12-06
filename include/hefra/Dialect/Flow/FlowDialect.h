#ifndef HEFRA_DIALECT_FLOW_FLOWDIALECT_H
#define HEFRA_DIALECT_FLOW_FLOWDIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "flow/Dialect.h.inc"

#define GET_ATTRDEF_CLASSES
#include "flow/Attrs.h.inc"

#define GET_OP_CLASSES
#include "flow/Ops.h.inc"

#endif // HEFRA_DIALECT_FLOW_FLOWDIALECT_H
