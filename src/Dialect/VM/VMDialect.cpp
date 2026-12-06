#include "hefra/Dialect/VM/VMDialect.h"
#include "hefra/ExtFunc.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/Interfaces/FunctionImplementation.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

#include <optional>

using namespace mlir;

#include "vm/Dialect.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "vm/Types.cpp.inc"
#define GET_OP_CLASSES
#include "vm/Ops.cpp.inc"

namespace hefra::vm {
void VMDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "vm/Types.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "vm/Ops.cpp.inc"
      >();
}

LogicalResult RefType::verify(function_ref<InFlightDiagnostic()> error,
                              uint32_t typeId) {
  // NULL describes a value, not a concrete type of slot.
  if (typeId < HEFRA_REF_DEVICE || typeId > HEFRA_REF_HOST_VIEW)
    return error() << "expected a v0 reference object type ID in ["
                   << HEFRA_REF_DEVICE << ", " << HEFRA_REF_HOST_VIEW << "]";
  return success();
}

namespace {
bool isSlot(Type type) {
  return type.isSignlessInteger(64) || isa<RefType>(type);
}

bool isBuiltinHostFunction(StringRef name) {
  return name.starts_with("hal.") || name.starts_with("param.");
}

LogicalResult verifySignature(Operation *op, FunctionType signature) {
  if (!llvm::all_of(signature.getInputs(), isSlot) ||
      !llvm::all_of(signature.getResults(), isSlot))
    return op->emitOpError(
        "signature contains a non-VM slot (expected i64 or !vm.ref)");
  return success();
}

template <class TargetOp, class Call>
LogicalResult verifyCall(Call call, SymbolTableCollection &tables) {
  auto target =
      tables.lookupNearestSymbolFrom<TargetOp>(call, call.getCalleeAttr());
  if (!target)
    return call.emitOpError("expected ")
           << call.getCalleeAttr() << " to name a "
           << TargetOp::getOperationName();
  FunctionType type = target.getFunctionType();
  if (call->getOperandTypes() != type.getInputs() ||
      call->getResultTypes() != type.getResults())
    return call.emitOpError("arguments and results must match ")
           << call.getCalleeAttr() << ": " << type;
  return success();
}

std::optional<int64_t> constantI64(Value v) {
  if (auto op = v.getDefiningOp<ConstI64Op>())
    return op.getValueAttr().getInt();
  return std::nullopt;
}

template <class AccessOp> LogicalResult verifyListAccess(AccessOp op) {
  auto i = constantI64(op.getIndex());
  if (i && *i < 0)
    return op->emitOpError("list index must be nonnegative");
  // A list arriving from a call or block argument has an erased element type.
  // Its element ID and bounds must be checked by the runtime on every access.
  if (auto alloc = op.getList().template getDefiningOp<ListAllocOp>()) {
    if (op.getValue().getType() != alloc.getElementType())
      return op->emitOpError(
          "access type does not match the allocated element type");
    auto n = constantI64(alloc.getSize());
    if (i && n && *i >= *n)
      return op->emitOpError("list index outside the allocated size");
  }
  return success();
}

// Checks which inspect definitions run after individual instructions have
// verified.
LogicalResult verifyCode(Operation *owner, Region &body) {
  if (body.empty())
    return owner->emitOpError("requires a nonempty body");
  for (Block &block : body) {
    if (!llvm::all_of(block.getArgumentTypes(), isSlot))
      return owner->emitOpError("block arguments must be VM slots");
    for (Operation &inst : block) {
      if (!inst.isRegistered() || inst.getDialect() != owner->getDialect() ||
          inst.getNumRegions())
        return inst.emitOpError("is not a VM instruction");
      if (auto alloc = dyn_cast<ListAllocOp>(inst)) {
        if (auto n = constantI64(alloc.getSize()); n && *n < 0)
          return alloc.emitOpError("list size must be nonnegative");
      } else if (auto get = dyn_cast<ListGetOp>(inst)) {
        if (failed(verifyListAccess(get)))
          return failure();
      } else if (auto set = dyn_cast<ListSetOp>(inst)) {
        if (failed(verifyListAccess(set)))
          return failure();
      }
    }
  }
  return success();
}
} // namespace

LogicalResult ModuleOp::verifyRegions() {
  bool sawInitializer = false;
  llvm::SmallDenseSet<Attribute> exports;
  for (Operation &op : getBody().front()) {
    if (isa<InitializerOp>(op)) {
      if (sawInitializer)
        return emitOpError("allows at most one initializer");
      sawInitializer = true;
    } else if (auto exp = dyn_cast<ExportOp>(op)) {
      if (!exports.insert(exp.getEntryAttr()).second)
        return exp.emitOpError("duplicate export of ") << exp.getEntryAttr();
    } else if (!isa<RodataOp, GlobalI64Op, GlobalRefOp, FuncOp, ImportOp>(op)) {
      return op.emitOpError("is not a VM module declaration");
    }
  }
  return success();
}

ParseResult FuncOp::parse(OpAsmParser &parser, OperationState &state) {
  auto buildType = [](Builder &builder, ArrayRef<Type> inputs,
                      ArrayRef<Type> results,
                      function_interface_impl::VariadicFlag, std::string &) {
    return builder.getFunctionType(inputs, results);
  };
  return function_interface_impl::parseFunctionOp(
      parser, state, /*allowVariadic=*/false,
      getFunctionTypeAttrName(state.name), buildType,
      getArgAttrsAttrName(state.name), getResAttrsAttrName(state.name));
}
void FuncOp::print(OpAsmPrinter &p) {
  function_interface_impl::printFunctionOp(
      p, *this, /*isVariadic=*/false, getFunctionTypeAttrName(),
      getArgAttrsAttrName(), getResAttrsAttrName());
}

LogicalResult FuncOp::verify() {
  auto name = getSymName();
  if (isBuiltinHostFunction(name) || name.starts_with("ext_") ||
      name.starts_with("bench_"))
    return emitOpError("host functions must be declared with vm.import");
  return verifySignature(*this, getFunctionType());
}
LogicalResult FuncOp::verifyRegions() { return verifyCode(*this, getBody()); }
LogicalResult InitializerOp::verifyRegions() {
  if (!getBody().empty() && getBody().front().getNumArguments())
    return emitOpError("initializer cannot take arguments");
  return verifyCode(*this, getBody());
}
LogicalResult ImportOp::verify() {
  if (getSymName().empty() || getSymName().contains('\0'))
    return emitOpError(
        "expected a nonempty host function name with no embedded NUL");
  FunctionType type = getFunctionType();
  if (failed(verifySignature(*this, type)))
    return failure();
  if (!isBuiltinHostFunction(getSymName())) {
    auto isUserSlot = [](Type t) {
      auto ref = dyn_cast<RefType>(t);
      return !ref || ref.getTypeId() == HEFRA_REF_HOST_VIEW;
    };
    if (!llvm::all_of(type.getInputs(), isUserSlot) ||
        !llvm::all_of(type.getResults(), isUserSlot))
      return emitOpError(
          "user host calls may only exchange i64 and HOST_VIEW slots");
  }
  return success();
}
LogicalResult ExportOp::verifySymbolUses(SymbolTableCollection &tables) {
  if (!tables.lookupNearestSymbolFrom<FuncOp>(*this, getEntryAttr()))
    return emitOpError("expected ") << getEntryAttr() << " to name a vm.func";
  return success();
}
LogicalResult CallOp::verifySymbolUses(SymbolTableCollection &tables) {
  return verifyCall<FuncOp>(*this, tables);
}
LogicalResult CallImportOp::verifySymbolUses(SymbolTableCollection &tables) {
  return verifyCall<ImportOp>(*this, tables);
}
LogicalResult ReturnOp::verify() {
  if (auto func = dyn_cast<FuncOp>((*this)->getParentOp())) {
    if (getValues().getTypes() != func.getResultTypes())
      return emitOpError("values must match enclosing function result types");
  } else if (!getValues().empty()) {
    return emitOpError("initializer must return no values");
  }
  return success();
}

OpFoldResult ConstI64Op::fold(FoldAdaptor) { return getValueAttr(); }
LogicalResult CmpI64Op::verify() {
  if (!llvm::is_contained({"eq", "ne", "slt", "sle", "ult", "ule"},
                          getPredicate()))
    return emitOpError(
        "expected comparison predicate eq, ne, slt, sle, ult or ule");
  return success();
}
SuccessorOperands BrOp::getSuccessorOperands(unsigned) {
  return SuccessorOperands(getDestOperandsMutable());
}
SuccessorOperands CondBrOp::getSuccessorOperands(unsigned index) {
  return SuccessorOperands(index == 0 ? getTrueOperandsMutable()
                                      : getFalseOperandsMutable());
}
LogicalResult CondBrOp::verify() {
  // The generic form can supply a malformed size even for the fixed segment.
  if (getProperties().operandSegmentSizes[0] != 1)
    return emitOpError("expected exactly one public i64 condition");
  return success();
}
LogicalResult FailOp::verify() {
  if (getStatus() == HEFRA_STATUS_OK || getStatus() > HEFRA_STATUS_INTERNAL)
    return emitOpError("expected a non-OK HefraStatusCode");
  return success();
}
} // namespace hefra::vm
