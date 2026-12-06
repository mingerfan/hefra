#ifndef HEFRA_DIALECT_VM_VMDIALECT_H
#define HEFRA_DIALECT_VM_VMDIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "vm/Dialect.h.inc"

#define GET_TYPEDEF_CLASSES
#include "vm/Types.h.inc"

#define GET_OP_CLASSES
#include "vm/Ops.h.inc"

#endif // HEFRA_DIALECT_VM_VMDIALECT_H
