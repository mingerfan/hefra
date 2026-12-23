#pragma once

// Header-only conveniences for native application-planning passes. These
// operate on the current candidate only. No registry or side channel.
#include "mlir-c/IR.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <string>

// Existing HefraPythonCAPI inspector. No generated ODS headers are needed by
// extensions. Optional fields in its result use UnitAttr for 'not yet set'.
extern "C" MLIR_CAPI_EXPORTED MlirAttribute hefraInspectType(MlirType type);

namespace hefra::planning {

static inline mlir::DictionaryAttr view(mlir::ModuleOp module) {
  return module->getAttrOfType<mlir::DictionaryAttr>("hefra.planning");
}

static inline mlir::DictionaryAttr inspect(mlir::Type type) {
  auto record = hefraInspectType({type.getAsOpaquePointer()});
  return mlir::dyn_cast_or_null<mlir::DictionaryAttr>(
      mlir::Attribute::getFromOpaquePointer(record.ptr));
}

// Omit keyset for a PT. Omit level/scale on deterministically inferred ports.
// Extensions using portType link MLIRAsmParser via their ExtensionSpec.
static inline mlir::Type portType(mlir::StringAttr ctx, mlir::StringAttr keyset,
                                  int level = -1, mlir::FloatAttr scale = {},
                                  unsigned ncomp = 2) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << (keyset ? "!fhe.ct<ctx=" : "!fhe.pt<ctx=")
     << mlir::FlatSymbolRefAttr::get(ctx);
  if (keyset)
    os << ", keyset=" << mlir::FlatSymbolRefAttr::get(keyset)
       << ", ncomp=" << ncomp;
  if (level >= 0)
    os << ", level=" << level;
  if (scale)
    os << ", scale=" << scale;
  os << '>';
  return mlir::parseType(text, ctx.getContext());
}

static inline bool inferred(mlir::Operation *op) {
  return op->hasAttr("hefra.inferred");
}

// Express an intentional absence of implicit management on a single use.
static inline void seal(mlir::OpOperand &use) {
  auto *op = use.getOwner();
  llvm::SmallVector<int32_t> indices;
  if (auto old = op->getAttrOfType<mlir::DenseI32ArrayAttr>("hefra.seal"))
    llvm::append_range(indices, old.asArrayRef());
  auto index = static_cast<int32_t>(use.getOperandNumber());
  if (!llvm::is_contained(indices, index)) {
    indices.push_back(index);
    op->setAttr("hefra.seal",
                mlir::DenseI32ArrayAttr::get(op->getContext(), indices));
  }
}

// A well-formed but unsuitable candidate is not an MLIR pass failure.
static inline void decline(mlir::ModuleOp module, llvm::StringRef reason) {
  module->setAttr("hefra.decline",
                  mlir::StringAttr::get(module.getContext(), reason));
}

} // namespace hefra::planning
