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

namespace hefra::rns {
/// Match ordered stable prime IDs, not limb counts or just the top level.
bool isWorkingBasis(mlir::DictionaryAttr spec, BasisAttr basis);
bool isFullQPBasis(mlir::DictionaryAttr spec, BasisAttr work, BasisAttr full);
} // namespace hefra::rns

#endif // HEFRA_DIALECT_RNS_RNSDIALECT_H
