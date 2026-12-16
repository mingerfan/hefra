#include "hefra/Dialect/HAL/HALDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/TypeSwitch.h"

#include <limits>
#include <optional>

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

namespace {
// A common device SSA value proves equal ownership, even if it is an argument.
// For opaque buffers keep the root itself as the key: two views of the same
// argument cannot be a cross-device transfer. Different keys alone prove
// nothing; only distinct device_get symbols prove different devices.
Value ownerKey(Value handle) {
  llvm::SmallPtrSet<Operation *, 4> seen;
  while (auto span = handle.getDefiningOp<BufferSubspanOp>()) {
    // Producers in other blocks may not have been verified yet.
    if (span->getNumOperands() != 3 || !seen.insert(span).second)
      break;
    handle = span.getSource();
  }
  Operation *def = handle.getDefiningOp();
  if (isa_and_nonnull<AllocatorAllocateOp, CommandBufferCreateOp>(def) &&
      def->getNumOperands())
    return def->getOperand(0);
  return handle;
}

FlatSymbolRefAttr deviceId(Value key) {
  auto device = key.getDefiningOp<DeviceGetOp>();
  return device ? device->getAttrOfType<FlatSymbolRefAttr>("device_id")
                : nullptr;
}

std::optional<int64_t> constantBytes(Value value) {
  APInt bytes;
  if (matchPattern(value, m_ConstantInt(&bytes)) && bytes.isSignedIntN(64))
    return bytes.getSExtValue();
  return std::nullopt;
}

std::optional<int64_t> knownLength(Value buffer) {
  // Do not fall back to the allocation size for a dynamically sized subspan.
  if (auto span = buffer.getDefiningOp<BufferSubspanOp>();
      span && span->getNumOperands() == 3)
    return constantBytes(span.getLength());
  if (auto alloc = buffer.getDefiningOp<AllocatorAllocateOp>();
      alloc && alloc->getNumOperands() == 2)
    return constantBytes(alloc.getLength());
  return std::nullopt;
}

bool canFitTransfer(Value buffer, int64_t bytes) {
  auto span = buffer.getDefiningOp<BufferSubspanOp>();
  if (!span || span->getNumOperands() != 3)
    return true;
  // Use the most permissive bounds for dynamic values. Only reject a range
  // when no legal offset or capacity could accommodate the transfer.
  auto offset = constantBytes(span.getOffset()).value_or(0);
  auto limit = knownLength(span.getSource())
                   .value_or(std::numeric_limits<int64_t>::max());
  return offset >= 0 && offset <= limit && bytes <= limit - offset;
}
} // namespace

LogicalResult CommandBufferCopyOp::verify() {
  auto local = deviceId(ownerKey(getCommandBuffer()));
  for (Value buffer : {getSrc(), getDst()}) {
    auto owner = deviceId(ownerKey(buffer));
    if (!owner)
      continue;
    if (local && owner != local)
      return emitOpError("copy must be local to the command buffer device");
    local = owner;
  }
  return success();
}

LogicalResult DeviceQueueTransferOp::verify() {
  if (getRoute() != "p2p" && getRoute() != "host_staged")
    return emitOpError("route must be p2p or host_staged");
  auto src = ownerKey(getSrc()), dst = ownerKey(getDst());
  auto srcId = deviceId(src);
  if (src == dst || (srcId && srcId == deviceId(dst)))
    return emitOpError("requires distinct source and destination devices");
  auto srcLen = knownLength(getSrc()), dstLen = knownLength(getDst());
  if ((srcLen && *srcLen <= 0) || (dstLen && *dstLen <= 0))
    return emitOpError("transfer ranges must have positive byte lengths");
  if (srcLen && dstLen && srcLen != dstLen)
    return emitOpError("transfer ranges must have equal byte lengths");
  int64_t bytes = srcLen.value_or(dstLen.value_or(1));
  if (!canFitTransfer(getSrc(), bytes) || !canFitTransfer(getDst(), bytes))
    return emitOpError("transfer subspan exceeds its source buffer");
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
