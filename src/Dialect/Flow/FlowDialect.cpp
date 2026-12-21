#include "hefra/Dialect/Flow/FlowDialect.h"
#include "hefra/Dialect/RNS/RNSDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"

#include <limits>
#include <optional>

#include "flow/Dialect.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "flow/Attrs.cpp.inc"
#define GET_OP_CLASSES
#include "flow/Ops.cpp.inc"

using namespace mlir;

namespace hefra::flow {
void FlowDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "flow/Attrs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "flow/Ops.cpp.inc"
      >();
}

namespace {
using EmitError = llvm::function_ref<InFlightDiagnostic()>;

bool oneOf(StringRef value, std::initializer_list<StringRef> choices) {
  return llvm::is_contained(choices, value);
}

// Index lists and spans use the builtin array syntax: [0, 1, ...].
// Don't silently truncate an oversized or negative integer to an index.
std::optional<int64_t> nonnegativeI64(Attribute value) {
  auto i = dyn_cast_if_present<IntegerAttr>(value);
  if (!i || !i.getType().isSignlessInteger(64) || i.getInt() < 0)
    return std::nullopt;
  return i.getInt();
}

bool nonemptyRef(FlatSymbolRefAttr ref) {
  return ref && !ref.getValue().empty();
}

bool stringIn(DictionaryAttr dict, StringRef field,
              std::initializer_list<StringRef> choices) {
  auto value = dict.getAs<StringAttr>(field);
  return value && oneOf(value.getValue(), choices);
}
} // namespace

LogicalResult ExecTargetAttr::verify(EmitError error, StringAttr format,
                                     DictionaryAttr config) {
  if (!format || format.empty())
    return error() << "exec_target requires a nonempty target format";
  StringRef target = format.getValue();
  if (target.consume_front("cuda-sm")) {
    // Feature-qualified CUBINs (e.g. sm90a) are distinct exact formats.
    if (!target.empty() && (target.back() == 'a' || target.back() == 'f'))
      target = target.drop_back();
    unsigned sm;
    if (target.empty() || !llvm::all_of(target, llvm::isDigit) ||
        target.getAsInteger(10, sm) || sm == 0)
      return error() << "expected an exact cuda-sm<positive integer> target";
    if (config && config.contains("sm") &&
        nonnegativeI64(config.get("sm")) != sm)
      return error() << "sm must agree with the exact CUDA target";
  } else if (format.getValue() != "llvm-cpu") {
    return error() << "unsupported v0 executable format " << format;
  } else if (config && config.contains("sm")) {
    return error() << "sm is only valid on CUDA targets";
  }
  if (config) {
    for (StringRef name : {"sm_count", "shared_mem"})
      if (config.contains(name) &&
          nonnegativeI64(config.get(name)).value_or(0) == 0)
        return error() << name << " must be a positive i64";
  }
  return success();
}

LogicalResult DeviceTargetAttr::verify(EmitError error, StringAttr backend,
                                       DictionaryAttr config,
                                       ArrayAttr targets) {
  if (!backend || !oneOf(backend.getValue(), {"cuda", "cpu"}) || !config ||
      !targets || targets.empty())
    return error() << "device_target needs cpu or cuda, a configuration and "
                      "executable targets";
  if (config.contains("node") && !nonnegativeI64(config.get("node")))
    return error() << "node must be a nonnegative i64";
  if (config.contains("profile")) {
    auto profile = config.getAs<StringAttr>("profile");
    if (!profile || profile.empty())
      return error() << "profile must be a nonempty string";
  }
  llvm::DenseSet<StringAttr> formats;
  for (Attribute attr : targets) {
    auto target = dyn_cast<ExecTargetAttr>(attr);
    if (!target || !formats.insert(target.getFormat()).second)
      return error()
             << "expected #flow.exec_target entries with distinct formats";
    if ((backend.getValue() == "cuda") !=
        target.getFormat().getValue().starts_with("cuda-sm"))
      return error() << "executable target does not match device backend";
  }
  return success();
}

LogicalResult DeviceAffinityAttr::verify(EmitError error,
                                         FlatSymbolRefAttr device,
                                         ArrayAttr queues) {
  if (!nonemptyRef(device) || !queues || queues.empty())
    return error() << "device_affinity needs a device and at least one queue";
  llvm::DenseSet<int64_t> seen;
  for (Attribute queue : queues) {
    auto i = nonnegativeI64(queue);
    if (!i || *i > 2 || !seen.insert(*i).second)
      return error() << "expected distinct v0 queue indices in [0, 2]";
  }
  return success();
}

LogicalResult DeviceTopologyAttr::verify(EmitError error, ArrayAttr domains,
                                         ArrayAttr links) {
  if (!domains || !links)
    return error() << "expected domains and links arrays";
  llvm::DenseSet<Attribute> ids;
  for (auto attr : domains) {
    auto dict = dyn_cast<DictionaryAttr>(attr);
    auto id = dict ? dict.getAs<FlatSymbolRefAttr>("id") : nullptr;
    auto members = dict ? dict.getAs<ArrayAttr>("ordered_members") : nullptr;
    if (!nonemptyRef(id) || !ids.insert(id).second || !members ||
        members.empty())
      return error()
             << "a domain needs a unique id and nonempty ordered_members";
    if (dict.contains("transport") &&
        !stringIn(dict, "transport",
                  {"nccl", "nvlink", "p2p", "pcie", "host_staged"}))
      return error() << "unsupported domain transport";
    llvm::DenseSet<Attribute> seen;
    for (auto member : members)
      if (!nonemptyRef(dyn_cast<FlatSymbolRefAttr>(member)) ||
          !seen.insert(member).second)
        return error()
               << "expected distinct device references in ordered_members";
  }
  llvm::DenseSet<std::pair<Attribute, Attribute>> edges;
  for (auto attr : links) {
    auto dict = dyn_cast<DictionaryAttr>(attr);
    auto src = dict ? dict.getAs<FlatSymbolRefAttr>("src") : nullptr;
    auto dst = dict ? dict.getAs<FlatSymbolRefAttr>("dst") : nullptr;
    if (!nonemptyRef(src) || !nonemptyRef(dst) || src == dst ||
        !edges.insert({src, dst}).second)
      return error() << "expected unique directed links with distinct src and "
                        "dst devices";
    auto peer = dict.getAs<BoolAttr>("peer_access");
    auto key = dict.getAs<StringAttr>("profile_key");
    if (!peer || !key || key.empty() ||
        !stringIn(dict, "transport", {"nvlink", "pcie", "host_staged"}))
      return error() << "a link needs transport, peer_access and profile_key";
    if (peer.getValue() && stringIn(dict, "transport", {"host_staged"}))
      return error() << "host_staged links do not support peer access";
  }
  return success();
}

LogicalResult DistLayoutAttr::verify(EmitError error, FlatSymbolRefAttr domain,
                                     StringAttr kind, StringAttr axis,
                                     ArrayAttr rankMap) {
  if (!nonemptyRef(domain) || !kind ||
      !oneOf(kind.getValue(), {"shard", "replica", "partial"}) || !axis ||
      !oneOf(axis.getValue(), {"limb", "digit", "batch"}) || !rankMap ||
      rankMap.empty())
    return error() << "expected a domain, shard/replica/partial kind, "
                      "limb/digit/batch axis and nonempty rank_map";
  const bool shard = kind.getValue() == "shard";
  llvm::DenseSet<int64_t> seen;
  for (auto rank : rankMap) {
    auto row = dyn_cast<ArrayAttr>(rank);
    if (!row)
      return error() << "rank_map must contain an index array per rank";
    if (!shard && rank != rankMap[0])
      return error() << "replicas and partial sums need identical ordered "
                        "coordinates on each rank";
    if (!shard)
      seen.clear();
    for (auto attr : row) {
      auto index = nonnegativeI64(attr);
      if (!index || !seen.insert(*index).second)
        return error() << "rank_map coordinates must be nonnegative, unique "
                          "within each row and disjoint across shards";
    }
  }
  // An empty row is valid: that device remains a member of the domain.
  return success();
}

LogicalResult ExecutableOp::verifyRegions() {
  llvm::DenseSet<Attribute> exports;
  for (Operation &op : getBody().front()) {
    if (auto decl = dyn_cast<ExecutableExportOp>(op)) {
      if (!exports.insert(decl.getEntryAttr()).second)
        return decl.emitOpError("duplicate export");
      continue;
    }
    if (!isa<FunctionOpInterface>(op))
      return emitOpError(
          "expected functions and executable_export declarations in body");
    if (op.walk([&](Operation *nested) {
            return nested->getDialect() == getOperation()->getDialect()
                       ? WalkResult::interrupt()
                       : WalkResult::advance();
          }).wasInterrupted())
      return emitOpError(
          "device functions cannot contain Flow orchestration ops");
  }
  return success();
}

LogicalResult
ExecutableExportOp::verifySymbolUses(SymbolTableCollection &tables) {
  auto fn = tables.lookupNearestSymbolFrom<FunctionOpInterface>(*this,
                                                                getEntryAttr());
  if (!fn || fn.isExternal())
    return emitOpError(
        "entry must name a function definition in the executable");
  return success();
}

namespace {
// Structural constraints in ODS require exactly grid[3], block[3] and smem.
// Check what is statically known. Dynamic values still need launch-time checks.
LogicalResult verifyLaunch(Operation *op) {
  for (auto [i, value] : llvm::enumerate(op->getOperands().take_front(7))) {
    APInt constant;
    if (matchPattern(value, m_ConstantInt(&constant)) &&
        (constant.isNegative() || !constant.isIntN(32) ||
         (i != 6 && constant.isZero())))
      return op->emitOpError(
          i == 6 ? "smem must fit a nonnegative uint32"
                 : "grid and block dimensions must fit a positive uint32");
  }
  return success();
}
} // namespace

LogicalResult DispatchOp::verify() {
  if (getCallee().getNestedReferences().size() != 1)
    return emitOpError("callee must name @executable::@entry");
  return verifyLaunch(*this);
}

LogicalResult DispatchOp::verifySymbolUses(SymbolTableCollection &tables) {
  auto exe = tables.lookupNearestSymbolFrom<ExecutableOp>(
      *this, getCallee().getRootReference());
  if (!exe || getCallee().getNestedReferences().size() != 1)
    return emitOpError("expected a reference to a flow.executable entry");
  auto entry = getCallee().getNestedReferences().front();
  auto fn = tables.lookupSymbolIn<FunctionOpInterface>(exe, entry);
  if (!fn || !llvm::any_of(exe.getOps<ExecutableExportOp>(),
                           [&](ExecutableExportOp decl) {
                             return decl.getEntryAttr() == entry;
                           }))
    return emitOpError("callee is not exported by the executable");
  if (!llvm::equal(getInputs().getTypes(), fn.getArgumentTypes()) ||
      !llvm::equal(getResultTypes(), fn.getResultTypes()))
    return emitOpError(
        "input and result types must match the exported function");
  return success();
}

LogicalResult ExternKernelOp::verify() {
  if (getCallee().empty() || getManifestRef().empty())
    return emitOpError("requires a kernel symbol and nonempty manifest_ref");
  return verifyLaunch(*this);
}

namespace {
bool isResidue(StringRef format) {
  return oneOf(format, {"canonical_u32_le", "canonical_u64_le"});
}

bool matchesFormat(Type elem, StringRef format) {
  if (format == "raw_bytes")
    return elem.isSignlessInteger(8);
  if (format == "f32_le")
    return elem.isF32();
  if (format == "f64_le")
    return elem.isF64();
  if (format == "i64_le")
    return elem.isSignlessInteger(64) || elem.isSignedInteger(64);
  if (!isResidue(format))
    return false;
  unsigned bits = format == "canonical_u32_le" ? 32 : 64;
  return elem.isSignlessInteger(bits) || elem.isUnsignedInteger(bits);
}
} // namespace

LogicalResult ParamRefOp::verify() {
  auto scope = getScope();
  if (!oneOf(scope, {"raw", "coeff", "pt", "evk"}) || getKey().empty())
    return emitOpError("requires a raw/coeff/pt/evk scope and nonempty key");
  if (auto sha = getSha256();
      sha && (sha->size() != 64 || !llvm::all_of(*sha, llvm::isHexDigit)))
    return emitOpError("sha256 must contain 64 hexadecimal digits");
  auto ty = getResult().getType();
  auto elem = ty.getElementType();
  if (scope == "coeff" && !matchesFormat(elem, "i64_le"))
    return emitOpError("coeff parameters need i64 elements");
  if (oneOf(scope, {"pt", "evk"}) && !matchesFormat(elem, "canonical_u32_le") &&
      !matchesFormat(elem, "canonical_u64_le"))
    return emitOpError("pt and evk parameters need u32 or u64 residues");
  if (auto format = getFormat()) {
    if (!matchesFormat(ty.getElementType(), *format) ||
        (scope == "coeff" && *format != "i64_le") ||
        (oneOf(scope, {"pt", "evk"}) && !isResidue(*format)))
      return emitOpError(
          "format does not match the parameter scope or element type");
  }
  if (getSpans().empty())
    return emitOpError("requires a nonempty span list");
  using Interval = std::pair<int64_t, int64_t>;
  SmallVector<Interval> dstIntervals;
  for (auto attr : getSpans()) {
    auto span = dyn_cast<ArrayAttr>(attr);
    if (!span || span.size() != 3)
      return emitOpError("spans must be [offset, length, dst_offset] triples");
    auto src = nonnegativeI64(span[0]), len = nonnegativeI64(span[1]),
         dst = nonnegativeI64(span[2]);
    if (!src || !dst || !len || *len == 0 ||
        std::max(*src, *dst) > std::numeric_limits<int64_t>::max() - *len)
      return emitOpError("span offsets must be nonnegative, lengths positive, "
                         "and endpoints representable as i64");
    dstIntervals.emplace_back(*dst, *dst + *len);
  }
  llvm::sort(dstIntervals);
  int64_t end = 0;
  for (auto [begin, next] : dstIntervals) {
    if (begin != end)
      return emitOpError(
          "destination spans must cover the result without holes or overlaps");
    end = next;
  }
  if (ty.hasStaticShape() && elem.isIntOrFloat()) {
    int64_t bytes = llvm::divideCeil(elem.getIntOrFloatBitWidth(), 8u);
    for (auto dim : ty.getShape())
      if (llvm::MulOverflow(bytes, dim, bytes))
        return emitOpError("result byte size exceeds i64");
    if (end != bytes)
      return emitOpError(
          "spans must initialize exactly the bytes of the result");
  }
  return success();
}

namespace {
DistLayoutAttr layoutOf(TensorType type) {
  auto ranked = dyn_cast<RankedTensorType>(type);
  return ranked ? dyn_cast_if_present<DistLayoutAttr>(ranked.getEncoding())
                : nullptr;
}

llvm::DenseSet<int64_t> coordinates(DistLayoutAttr layout) {
  llvm::DenseSet<int64_t> set;
  for (auto row : layout.getRankMap())
    for (auto i : cast<ArrayAttr>(row))
      set.insert(cast<IntegerAttr>(i).getInt());
  return set;
}

bool sameLogicalType(TensorType a, TensorType b) {
  return a.getElementType() == b.getElementType() &&
         a.hasRank() == b.hasRank() &&
         (!a.hasRank() || a.getShape() == b.getShape());
}
} // namespace

LogicalResult EncodePlainOp::verify() {
  auto scale = getScale();
  if (!scale.isFinite() || scale.isNegative() || scale.isZero())
    return emitOpError("scale must be a finite positive f64");
  auto elem = getResult().getType().getElementType();
  if (!matchesFormat(elem, "canonical_u32_le") &&
      !matchesFormat(elem, "canonical_u64_le"))
    return emitOpError("encoded plaintext needs u32 or u64 residues");
  if (auto param = getRaw().getDefiningOp<ParamRefOp>();
      param && param.getScope() != "raw")
    return emitOpError("input parameter must be in raw scope");
  auto layout = layoutOf(getResult().getType());
  if (layout && getDistLayoutAttr() && layout != getDistLayoutAttr())
    return emitOpError("dist_layout conflicts with result tensor encoding");
  return success();
}

LogicalResult BufferCallOp::verify() {
  if (getBinding().empty() || getSemanticId().empty() ||
      getContractSha256().size() != 64 ||
      !llvm::all_of(getContractSha256(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
      }))
    return emitOpError("requires a binding and a logical contract digest");
  if (getInputs().empty() || getInputs().size() > 256 ||
      getOutputs().empty() || getOutputs().size() > 256)
    return emitOpError("requires 1..256 inputs and 1..256 outputs");
  FlatSymbolRefAttr ctx, keyset;
  auto valid = [&](Type type) {
    FlatSymbolRefAttr id;
    if (auto ct = dyn_cast<rns::CtType>(type)) {
      if (ct.getDomain() != "ntt" || (keyset && keyset != ct.getKeyset()))
        return false;
      keyset = ct.getKeyset();
      id = ct.getCtx();
    } else if (auto pt = dyn_cast<rns::PtType>(type)) {
      if (pt.getDomain() != "ntt")
        return false;
      id = pt.getCtx();
    } else {
      return false;
    }
    if (ctx && ctx != id)
      return false;
    ctx = id;
    return true;
  };
  if (!llvm::all_of(getOperandTypes(), valid) || !llvm::all_of(getResultTypes(), valid))
    return emitOpError("requires NTT CT/PT ports with common context and keyset");
  return success();
}

LogicalResult ExtCallOp::verify() {
  if (getCallee().empty())
    return emitOpError("expected a nonempty host function name");
  if (!oneOf(getSideEffect(), {"none", "io"}))
    return emitOpError("side_effect must be none or io");
  return success();
}

LogicalResult TensorTransferOp::verify() {
  if (!oneOf(getRoute(), {"p2p", "host_staged"}))
    return emitOpError("route must be p2p or host_staged");
  if (getSrcAffinity().getDevice() == getDstAffinity().getDevice())
    return emitOpError("requires distinct source and destination devices");
  // Launch results and previous transfers have explicit placement. A tensor
  // argument, for example, need not have a statically known owner.
  Operation *producer = getInput().getDefiningOp();
  DeviceAffinityAttr owner;
  if (isa_and_nonnull<DispatchOp, ExternKernelOp>(producer))
    owner = producer->getAttrOfType<DeviceAffinityAttr>("affinity");
  else if (isa_and_nonnull<TensorTransferOp>(producer))
    owner = producer->getAttrOfType<DeviceAffinityAttr>("dst_affinity");
  if (owner && owner.getDevice() != getSrcAffinity().getDevice())
    return emitOpError("src_affinity must match the input device");
  return success();
}

namespace {
LogicalResult verifyDist(Operation *op, DistLayoutAttr src, DistLayoutAttr dst,
                         StringRef srcKind, StringRef dstKind) {
  auto in = cast<TensorType>(op->getOperand(0).getType());
  auto out = cast<TensorType>(op->getResult(0).getType());
  if (!sameLogicalType(in, out))
    return op->emitOpError("redistribution cannot change the logical tensor "
                           "shape or element type");
  if ((layoutOf(in) && layoutOf(in) != src) ||
      (layoutOf(out) && layoutOf(out) != dst))
    return op->emitOpError(
        "src_layout/dst_layout must agree with tensor encodings");
  if (src.getKind().getValue() != srcKind ||
      dst.getKind().getValue() != dstKind)
    return op->emitOpError()
           << "expected " << srcKind << " -> " << dstKind << " layouts";
  if (src.getDomain() != dst.getDomain() ||
      src.getRankMap().size() != dst.getRankMap().size())
    return op->emitOpError(
        "source and destination need the same ordered rank domain");
  if (src.getAxis() == dst.getAxis()) {
    if (coordinates(src) != coordinates(dst))
      return op->emitOpError(
          "source and destination must cover the same logical coordinates");
  } else if (!isa<DistReshardOp>(op)) {
    return op->emitOpError("split/gather cannot change axis");
  }
  // Cross-axis reshard (e.g. limb -> digit) needs the Stage 2 context's
  // axis mapping; indices from different coordinate spaces are not comparable.
  return success();
}
} // namespace

LogicalResult DistSplitOp::verify() {
  return verifyDist(*this, getSrcLayout(), getDstLayout(), "replica", "shard");
}
LogicalResult DistGatherOp::verify() {
  return verifyDist(*this, getSrcLayout(), getDstLayout(), "shard", "replica");
}
LogicalResult DistReshardOp::verify() {
  return verifyDist(*this, getSrcLayout(), getDstLayout(), "shard", "shard");
}

LogicalResult CollectiveOp::verify() {
  auto kind = getOp();
  bool reduction = oneOf(kind, {"all_reduce_mod", "reduce_scatter_mod"});
  if (!reduction && !oneOf(kind, {"broadcast", "all_gather", "p2p"}))
    return emitOpError("invalid collective op");
  if (!nonemptyRef(getDomainAttr()))
    return emitOpError("domain must be a nonempty symbol reference");
  if (getSeqIdAttr().getInt() < 0)
    return emitOpError("seq_id must be nonnegative");
  auto in = getInput().getType(), out = getResult().getType();
  if (!matchesFormat(in.getElementType(), getElemFormat()) ||
      !sameLogicalType(in, out))
    return emitOpError("collective must preserve logical tensor type and agree "
                       "with elem_format");
  if (reduction && (!getBasisAttr() || !isResidue(getElemFormat())))
    return emitOpError(
        "modular reductions require a basis and canonical residue format");
  if (auto width = getAccWidth();
      width && (!reduction || (*width != 32 && *width != 64) ||
                *width < in.getElementTypeBitWidth()))
    return emitOpError("acc_width is only for modular reductions and must be "
                       "32 or 64 without narrowing");
  auto src = layoutOf(in), dst = layoutOf(out);
  if ((src && src.getDomain() != getDomainAttr()) ||
      (dst && dst.getDomain() != getDomainAttr()))
    return emitOpError("tensor layout and collective domain must agree");
  if (kind == "all_gather" && ((src && src.getKind().getValue() != "shard") ||
                               (dst && dst.getKind().getValue() != "replica")))
    return emitOpError("all_gather requires shard inputs and replica results");
  if (reduction && src && src.getKind().getValue() != "partial")
    return emitOpError("modular reductions require aligned partial inputs");
  if (reduction && dst &&
      dst.getKind().getValue() !=
          (kind == "all_reduce_mod" ? "replica" : "shard"))
    return emitOpError("expected replica result for all_reduce_mod, shard for "
                       "reduce_scatter_mod");
  if (src && dst &&
      (src.getRankMap().size() != dst.getRankMap().size() ||
       src.getAxis() != dst.getAxis() || coordinates(src) != coordinates(dst)))
    return emitOpError("collective layouts must agree on rank domain, axis and "
                       "logical coverage");
  if (kind == "all_reduce_mod" && src && dst &&
      src.getRankMap()[0] != dst.getRankMap()[0])
    return emitOpError("all_reduce_mod must preserve the ordered coordinates");
  // No ncclSum is authorized here. Its proof requires the Stage 2 context's
  // actual Q *and* P moduli, not just elem_format, IDs or acc_width.
  return success();
}
} // namespace hefra::flow
