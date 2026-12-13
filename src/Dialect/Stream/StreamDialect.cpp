#include "hefra/Dialect/Stream/StreamDialect.h"

#include "hefra/Dialect/Flow/FlowDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"

#include <limits>
#include <optional>

using namespace mlir;

#include "stream/Dialect.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "stream/Types.cpp.inc"
#define GET_OP_CLASSES
#include "stream/Ops.cpp.inc"

namespace hefra::stream {

void StreamDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "stream/Types.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "stream/Ops.cpp.inc"
      >();
}

LogicalResult ResourceType::verify(function_ref<InFlightDiagnostic()> emitError,
                                   StringRef kind) {
  if (kind != "external" && kind != "persistent" && kind != "slot" &&
      kind != "transient")
    return emitError()
           << "expected external, persistent, slot, or transient; got " << kind;
  return success();
}

namespace {
// Offsets and lengths in the IR are nonnegative signed i64 byte counts.
constexpr uint64_t maxExtent = std::numeric_limits<int64_t>::max();

bool fits(uint64_t offset, uint64_t length, uint64_t extent) {
  return offset <= extent && length <= extent - offset;
}

// Look through the explicit block-argument mapping of a cmd_execute. A function
// argument may have no statically known allocation metadata (checked
// downstream).
Value getCapturedValue(Value value) {
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    auto exec = dyn_cast_or_null<CmdExecuteOp>(arg.getOwner()->getParentOp());
    if (exec && arg.getArgNumber() < exec.getCaptures().size())
      return exec.getCaptures()[arg.getArgNumber()];
  }
  return value;
}

struct ResourceRange {
  StringRef owner;
  uint64_t id;
  uint64_t offset;
  uint64_t length;
};

std::optional<ResourceRange> getRange(Value value) {
  Operation *def = getCapturedValue(value).getDefiningOp();
  if (!isa_and_nonnull<ResourceAllocOp, ResourcePackOp, ResourceSubviewOp>(def))
    return std::nullopt;
  // A malformed producer in another block may not have been verified yet.
  auto owner = def->getAttrOfType<FlatSymbolRefAttr>("owner_device");
  auto id = def->getAttrOfType<IntegerAttr>("alloc_id");
  auto offset = def->getAttrOfType<IntegerAttr>("checked_abs_offset");
  auto length = def->getAttrOfType<IntegerAttr>("length");
  if (!owner || !id || !offset || !length)
    return std::nullopt;
  return ResourceRange{owner.getValue(), id.getValue().getLimitedValue(),
                       offset.getValue().getLimitedValue(),
                       length.getValue().getLimitedValue()};
}

// Views of the same opaque argument are still local to the same device, even
// if the argument itself has no owner metadata against which to check them.
Value resourceRoot(Value resource) {
  llvm::SmallPtrSet<Operation *, 4> seen;
  while (auto view = resource.getDefiningOp<ResourceSubviewOp>()) {
    if (view->getNumOperands() != 1 || !seen.insert(view).second)
      break;
    resource = view.getSource();
  }
  return resource;
}

StringRef affinityDevice(Attribute affinity) {
  return cast<flow::DeviceAffinityAttr>(affinity).getDevice().getValue();
}

LogicalResult verifyAccess(Operation *op, Value buffer, uint64_t offset,
                           uint64_t length, StringRef localDevice = {}) {
  auto range = getRange(buffer);
  if (range && !localDevice.empty() && range->owner != localDevice)
    return op->emitOpError("copy must be local to the cmd_execute device");
  if (!fits(offset, length, range ? range->length : maxExtent))
    return op->emitOpError("byte range overflows or exceeds resource length");
  return success();
}
} // namespace

LogicalResult ResourceAllocOp::verify() {
  if (!fits(getCheckedAbsOffset(), getLength(), maxExtent))
    return emitOpError("allocation byte range overflows i64");
  return success();
}

LogicalResult ResourcePackOp::verify() {
  if (getSlices().empty())
    return emitOpError("requires at least one transient slice");
  if (!fits(getCheckedAbsOffset(), getLength(), maxExtent))
    return emitOpError("arena byte range overflows i64");
  // The slices are pre-pack logical allocations, not necessarily disjoint. An
  // overlap after packing needs a schedule-level happens-before proof, not a
  // comparison of the slices' positions in the block.
  for (Value slice : getSlices())
    if (auto range = getRange(slice))
      if (range->owner != getOwnerDevice() || range->length > getLength())
        return emitOpError(
            "slice belongs to another device or exceeds arena size");
  return success();
}

LogicalResult ResourceSubviewOp::verify() {
  uint64_t offset = getCheckedAbsOffset();
  if (!fits(offset, getLength(), maxExtent))
    return emitOpError("subview byte range overflows i64");
  if (auto parent = getRange(getSource())) {
    if (parent->owner != getOwnerDevice() || parent->id != getAllocId())
      return emitOpError("subview must preserve owner_device and alloc_id");
    if (offset < parent->offset ||
        !fits(offset - parent->offset, getLength(), parent->length))
      return emitOpError("subview lies outside the source byte range");
  }
  return success();
}

LogicalResult ParamLoadOp::verify() {
  StringRef scope = getScope();
  if (scope != "raw" && scope != "coeff" && scope != "pt" && scope != "evk")
    return emitOpError("scope must be raw, coeff, pt, or evk");
  if (getKey().empty() || getSpans().empty())
    return emitOpError("requires a nonempty key and span list");
  auto slot = getRange(getDstSlot());
  SmallVector<std::pair<uint64_t, uint64_t>> writes;
  for (Attribute attr : getSpans()) {
    auto span = cast<ArrayAttr>(attr);
    auto src = cast<IntegerAttr>(span[0]).getInt();
    auto length = cast<IntegerAttr>(span[1]).getInt();
    auto dst = cast<IntegerAttr>(span[2]).getInt();
    if (src < 0 || length <= 0 || dst < 0 || !fits(src, length, maxExtent) ||
        !fits(dst, length, slot ? slot->length : maxExtent))
      return emitOpError("invalid source or destination byte range in spans");
    writes.emplace_back(dst, dst + length);
  }
  llvm::sort(writes);
  for (size_t i = 1; i < writes.size(); ++i)
    if (writes[i].first < writes[i - 1].second)
      return emitOpError("destination spans overlap");
  return success();
}

LogicalResult ResourceTransferOp::verify() {
  if (getRoute() != "p2p" && getRoute() != "host_staged")
    return emitOpError("route must be p2p or host_staged");
  auto srcDevice = affinityDevice(getSrcAffinity());
  auto dstDevice = affinityDevice(getDstAffinity());
  auto src = getRange(getSrc()), dst = getRange(getDst());
  if (srcDevice == dstDevice || (src && dst && src->owner == dst->owner) ||
      resourceRoot(getSrc()) == resourceRoot(getDst()))
    return emitOpError("requires distinct source and destination devices");
  if (src && src->owner != srcDevice)
    return emitOpError("src_affinity must match source owner_device");
  if (dst && dst->owner != dstDevice)
    return emitOpError("dst_affinity must match destination owner_device");
  // The views are the transfer ranges, not capacities for a shorter copy.
  if ((src && !src->length) || (dst && !dst->length))
    return emitOpError("transfer ranges must be nonempty");
  if (src && dst && src->length != dst->length)
    return emitOpError("transfer ranges must have equal byte lengths");
  return success();
}

LogicalResult CmdExecuteOp::verifyRegions() {
  Block &block = getBody().front();
  if (!llvm::equal(getCaptures().getTypes(), block.getArgumentTypes()))
    return emitOpError("block arguments must match the explicit captures");
  for (Operation &cmd : block)
    if (!isa<CmdDispatchOp, CmdCopyOp, CmdFillOp>(cmd))
      return emitOpError(
          "body may only contain cmd_dispatch, cmd_copy or cmd_fill");
  return success();
}

LogicalResult CmdDispatchOp::verify() {
  auto sizes = getProperties().getOperandSegmentSizes();
  if (!llvm::all_of(sizes.take_front(7), [](int32_t n) { return n == 1; }))
    return emitOpError(
        "requires exactly three grid, three block, and one smem operand");
  if (getBindings().size() != getBindingAccess().size() ||
      llvm::any_of(getBindingAccess(),
                   [](int8_t v) { return v != 0 && v != 1; }))
    return emitOpError(
        "binding_access needs one entry (0=RO, 1=RW) per binding");

  // Dynamic dimensions are checked at launch. When constants are visible we
  // can already reject truncation or a zero launch dimension here.
  for (Value v : {getGridX(), getGridY(), getGridZ(), getBlockX(), getBlockY(),
                  getBlockZ()}) {
    APInt dim;
    if (matchPattern(getCapturedValue(v), m_ConstantInt(&dim)) &&
        (dim.isZero() || !dim.isIntN(32)))
      return emitOpError(
          "grid and block dimensions must be positive uint32 values");
  }
  APInt bytes;
  if (matchPattern(getCapturedValue(getDynamicSharedBytes()),
                   m_ConstantInt(&bytes)) &&
      !bytes.isIntN(32))
    return emitOpError("dynamic_shared_bytes must fit uint32");
  return success();
}

LogicalResult CmdCopyOp::verify() {
  auto exec = cast<CmdExecuteOp>((*this)->getParentOp());
  auto device = affinityDevice(exec.getAffinity());
  if (failed(
          verifyAccess(*this, getSrc(), getSrcOffset(), getLength(), device)))
    return failure();
  return verifyAccess(*this, getDst(), getDstOffset(), getLength(), device);
}

LogicalResult CmdFillOp::verify() {
  return verifyAccess(*this, getDst(), getDstOffset(), getLength());
}

LogicalResult CmdCollectiveOp::verify() {
  auto n = getSendBufs().size();
  if (!n || getRecvBufs().size() != n || getAwaitTps().size() != n ||
      getOutTps().size() != n)
    return emitOpError(
        "requires one send, receive, wait and completion per rank");
  StringRef op = getOp();
  if (op != "broadcast" && op != "all_gather" && op != "gather_limbs" && op != "p2p" &&
      op != "all_reduce_mod" && op != "reduce_scatter_mod")
    return emitOpError("unknown collective kind: ") << op;
  return success();
}

} // namespace hefra::stream
