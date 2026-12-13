#include "hefra/Dialect/HAL/HALDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/TypeSwitch.h"

#include <limits>

using namespace mlir;

#include "hal/Dialect.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "hal/Types.cpp.inc"
#define GET_OP_CLASSES
#include "hal/Ops.cpp.inc"

namespace hefra::hal {
void HALDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "hal/Types.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "hal/Ops.cpp.inc"
      >();
}

LogicalResult CommandBufferCreateOp::verify() {
  // Check the one-shot protocol when the handle stays in straight-line HAL
  // code. Escaping handles and path-dependent uses need the runtime check.
  SmallVector<Operation *> uses;
  for (Operation *use : getCommandBuffer().getUsers()) {
    if (use->getBlock() != (*this)->getBlock() ||
        !isa<CommandBufferDispatchOp, CommandBufferCopyOp, CommandBufferFillOp,
             CommandBufferFinalizeOp, DeviceQueueExecuteOp>(use))
      return success();
    uses.push_back(use);
  }
  llvm::sort(uses,
             [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
  bool finalized = false, submitted = false;
  for (Operation *use : uses) {
    if (isa<DeviceQueueExecuteOp>(use)) {
      if (!finalized || submitted)
        return use->emitOpError(
            "requires a finalized, unsubmitted command buffer");
      submitted = true;
    } else if (finalized) {
      return use->emitOpError("cannot record or finalize after finalization");
    } else {
      finalized = isa<CommandBufferFinalizeOp>(use);
    }
  }
  return success();
}

LogicalResult CommandBufferDispatchOp::verify() {
  auto sizes = getProperties().getOperandSegmentSizes();
  if (!llvm::all_of(sizes.take_front(9), [](int32_t n) { return n == 1; }))
    return emitOpError(
        "requires a command buffer, executable, grid[3], block[3] and smem");
  for (auto [i, v] : llvm::enumerate(getOperands().slice(2, 7))) {
    APInt c;
    if (matchPattern(v, m_ConstantInt(&c)) &&
        (!c.isIntN(32) || (i != 6 && c.isZero())))
      return emitOpError(
          "grid/block dimensions must be positive u32 and smem must fit u32");
  }
  return success();
}

LogicalResult DeviceQueueParamLoadOp::verify() {
  if (!llvm::is_contained({"raw", "coeff", "pt", "evk"}, getScope()) ||
      getKey().empty() || getSpans().empty())
    return emitOpError(
        "expected a parameter scope, key and nonempty span list");
  SmallVector<std::pair<int64_t, int64_t>> writes;
  for (auto attr : getSpans()) {
    auto span = cast<ArrayAttr>(attr);
    auto src = cast<IntegerAttr>(span[0]).getInt();
    auto len = cast<IntegerAttr>(span[1]).getInt();
    auto dst = cast<IntegerAttr>(span[2]).getInt();
    if (src < 0 || dst < 0 || len <= 0 ||
        std::max(src, dst) > std::numeric_limits<int64_t>::max() - len)
      return emitOpError("invalid parameter byte range");
    writes.emplace_back(dst, dst + len);
  }
  llvm::sort(writes);
  for (size_t i = 1; i < writes.size(); ++i)
    if (writes[i].first < writes[i - 1].second)
      return emitOpError("overlapping destination spans");
  return success();
}

LogicalResult ChannelCollectiveGroupOp::verify() {
  auto n = getSignals().size();
  if (!n || getProperties().getOperandSegmentSizes()[0] != 1 ||
      getSends().size() != n || getRecvs().size() != n ||
      getWaits().size() != n)
    return emitOpError("expected one send, receive, wait and signal per rank");
  if (!llvm::is_contained({"all_gather", "gather_limbs", "broadcast", "p2p", "all_reduce_mod",
                           "reduce_scatter_mod"},
                          getOp()) ||
      getElemFormat().empty())
    return emitOpError(
        "requires a known collective operation and an element format");
  return success();
}
} // namespace hefra::hal
