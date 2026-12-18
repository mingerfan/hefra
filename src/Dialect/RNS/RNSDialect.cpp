#include "hefra/Dialect/RNS/RNSDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"

#include <limits>

using namespace mlir;

namespace hefra::rns {
namespace {
template <typename T> FailureOr<SmallVector<T>> parseIds(AsmParser &parser) {
  SmallVector<T> ids;
  if (parser.parseCommaSeparatedList(AsmParser::Delimiter::Square, [&] {
        return parser.parseInteger(ids.emplace_back());
      }))
    return failure();
  return ids;
}

template <typename T> void printIds(AsmPrinter &printer, ArrayRef<T> ids) {
  printer << '[';
  llvm::interleaveComma(ids, printer);
  printer << ']';
}

FailureOr<std::string> parseKeywordParam(AsmParser &parser) {
  StringRef word;
  if (parser.parseKeyword(&word))
    return failure();
  return word.str();
}

FailureOr<BasisAttr> parseBasisParam(AsmParser &parser) {
  BasisAttr basis;
  if (parser.parseAttribute(basis))
    return failure();
  return basis;
}

FailureOr<std::optional<int64_t>> parseGaloisElt(AsmParser &parser) {
  int64_t elt;
  if (parser.parseInteger(elt))
    return failure();
  return std::optional<int64_t>(elt);
}
} // namespace
} // namespace hefra::rns

#include "rns/Dialect.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "rns/Attrs.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "rns/Types.cpp.inc"
#define GET_OP_CLASSES
#include "rns/Ops.cpp.inc"

namespace hefra::rns {
void RNSDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "rns/Attrs.cpp.inc"
      >();
  addTypes<
#define GET_TYPEDEF_LIST
#include "rns/Types.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "rns/Ops.cpp.inc"
      >();
}

using EmitError = llvm::function_ref<InFlightDiagnostic()>;

LogicalResult BasisAttr::verify(EmitError err, ArrayRef<int64_t> ids) {
  if (ids.empty())
    return err() << "basis must contain at least one prime ID";
  llvm::SmallDenseSet<int64_t> seen;
  for (int64_t id : ids) {
    if (id < 0 || !seen.insert(id).second)
      return err() << "expected distinct nonnegative prime IDs; invalid ID "
                   << id;
  }
  return success();
}

LogicalResult PolyType::verify(EmitError err, FlatSymbolRefAttr ctx,
                               BasisAttr basis, StringRef domain) {
  if (!ctx || ctx.getValue().empty() || !basis)
    return err() << "expected a context symbol and an ordered basis";
  if (domain != "ntt" && domain != "coeff")
    return err() << "expected domain ntt or coeff";
  return success();
}

static LogicalResult verifyScale(EmitError err, FloatAttr scale) {
  if (!scale || !scale.getType().isF64() || !scale.getValue().isFinite() ||
      scale.getValue().isNegative() || scale.getValue().isZero())
    return err() << "scale must be a positive finite f64";
  return success();
}

LogicalResult PtType::verify(EmitError err, FlatSymbolRefAttr ctx,
                             BasisAttr basis, StringRef domain,
                             FloatAttr scale) {
  if (failed(PolyType::verify(err, ctx, basis, domain)))
    return failure();
  return verifyScale(err, scale);
}

LogicalResult CtType::verify(EmitError err, FlatSymbolRefAttr ctx,
                             FlatSymbolRefAttr keyset, BasisAttr basis,
                             int32_t ncomp, StringRef domain, FloatAttr scale) {
  if (!keyset || keyset.getValue().empty())
    return err() << "expected a keyset symbol";
  if (ncomp != 2 && ncomp != 3)
    return err() << "ncomp must be 2 or 3";
  return PtType::verify(err, ctx, basis, domain, scale);
}

LogicalResult EvkType::verify(EmitError err, FlatSymbolRefAttr ctx,
                              FlatSymbolRefAttr keyset, StringRef kind,
                              std::optional<int64_t> g, StringAttr src,
                              StringAttr dst, BasisAttr basis,
                              ArrayRef<int32_t> activeDigits) {
  if (!ctx || ctx.getValue().empty() || !keyset || keyset.getValue().empty() ||
      !basis || !src || !dst)
    return err() << "expected ctx, keyset, basis and key direction";
  if (activeDigits.empty())
    return err() << "expected at least one active digit";
  int32_t previous = -1;
  for (auto id : activeDigits) {
    if (id <= previous)
      return err() << "active_digits must be nonnegative, distinct and in "
                      "partition order";
    previous = id;
  }
  // B || P has at least one auxiliary prime and each active digit covers at
  // least one distinct working prime. Exact membership needs the context.
  if (activeDigits.size() >= basis.getIds().size())
    return err() << "basis too small for active_digits and the auxiliary basis";
  if (kind == "relin") {
    if (g || src.getValue() != "s^2" || dst.getValue() != "s")
      return err() << "relin requires s^2 -> s and no galois_elt";
  } else if (kind == "rot" || kind == "conj") {
    if (src.getValue() != "s" || dst.getValue() != "inv_sigma_s")
      return err() << "switch-first requires s -> inv_sigma_s";
    if (!g || !(*g & 1))
      return err() << "expected an odd galois_elt";
    if (kind == "rot" && (*g & 3) != 1)
      return err()
             << "rotation galois_elt must be a power of 5 modulo 2N (1 mod 4)";
    if (kind == "conj" && *g != -1 &&
        (*g <= 0 || !llvm::isPowerOf2_64(static_cast<uint64_t>(*g) + 1)))
      return err() << "conjugation galois_elt must be -1 or 2N-1";
  } else if (kind == "cross") {
    if (g || src.getValue() != keyset.getValue() || dst.getValue().empty() ||
        src.getValue() == dst.getValue())
      return err() << "cross requires src equal to keyset, a distinct nonempty "
                      "dst and no galois_elt";
  } else {
    return err() << "expected EVK kind relin, rot, conj or cross";
  }
  return success();
}

static LogicalResult verifyNttProduct(Operation *op, PolyType out) {
  if (out.getDomain() != "ntt")
    return op->emitOpError("requires domain ntt");
  return success();
}
LogicalResult PolyMulOp::verify() {
  return verifyNttProduct(*this, getOut().getType());
}
LogicalResult PolyMaddOp::verify() {
  return verifyNttProduct(*this, getOut().getType());
}

static LogicalResult verifyTransform(Operation *op, PolyType in, PolyType out,
                                     StringRef from, StringRef to) {
  if (in.getCtx() != out.getCtx() || in.getBasis() != out.getBasis())
    return op->emitOpError("must preserve context and ordered basis");
  if (in.getDomain() != from || out.getDomain() != to)
    return op->emitOpError() << "requires " << from << " -> " << to;
  return success();
}
LogicalResult NttOp::verify() {
  return verifyTransform(*this, getInput().getType(), getOut().getType(),
                         "coeff", "ntt");
}
LogicalResult InttOp::verify() {
  return verifyTransform(*this, getInput().getType(), getOut().getType(), "ntt",
                         "coeff");
}

LogicalResult DropLimbsOp::verify() {
  auto in = getInput().getType(), out = getOut().getType();
  if (in.getCtx() != out.getCtx() || in.getDomain() != out.getDomain())
    return emitOpError("must preserve context and domain");
  if (getTargetBasis() != out.getBasis())
    return emitOpError("target_basis must match the ordered result basis");
  for (auto id : out.getBasis().getIds())
    if (!llvm::is_contained(in.getBasis().getIds(), id))
      return emitOpError() << "target_basis contains non-source prime ID "
                           << id;
  return success();
}

static LogicalResult verifyCoeffMap(Operation *op, PolyType in, PolyType out) {
  if (in.getCtx() != out.getCtx() || in.getDomain() != "coeff" ||
      out.getDomain() != "coeff")
    return op->emitOpError(
        "requires coefficient-domain input and output in the same context");
  return success();
}

static bool isProperPrefix(ArrayRef<int64_t> prefix, ArrayRef<int64_t> full) {
  return prefix.size() < full.size() &&
         full.take_front(prefix.size()) == prefix;
}

// A catalogue may use {id, value} records; level rows are always bare IDs.
static int64_t primeId(Attribute entry, bool allowRecords = false) {
  if (allowRecords)
    if (auto record = dyn_cast<DictionaryAttr>(entry))
      entry = record.get("id");
  auto i = dyn_cast_if_present<IntegerAttr>(entry);
  return i && i.getType().isSignlessInteger(64) ? i.getInt() : -1;
}

bool isWorkingBasis(DictionaryAttr spec, BasisAttr basis) {
  if (!spec)
    return false;
  auto levels = spec.getAs<ArrayAttr>("basis_at_level");
  auto p = spec.getAs<ArrayAttr>("ordered_P");
  auto ids = basis.getIds();
  // A malformed level table cannot reclassify a QP plaintext as working Q.
  if (!levels || !p || !llvm::all_of(p, [&](Attribute entry) {
        auto id = primeId(entry, /*allowRecords=*/true);
        return id >= 0 && !llvm::is_contained(ids, id);
      }))
    return false;
  return llvm::any_of(levels, [&](Attribute row) {
    auto level = dyn_cast<ArrayAttr>(row);
    return level && llvm::equal(level, ids, [](Attribute entry, int64_t id) {
             return primeId(entry) == id;
           });
  });
}

bool isFullQPBasis(DictionaryAttr spec, BasisAttr work, BasisAttr full) {
  auto q = work.getIds(), qp = full.getIds();
  return isProperPrefix(q, qp) && isWorkingBasis(spec, work) &&
         llvm::equal(spec.getAs<ArrayAttr>("ordered_P"),
                     qp.drop_front(q.size()), [](Attribute entry, int64_t id) {
                       return primeId(entry, /*allowRecords=*/true) == id;
                     });
}

LogicalResult RescaleBasisOp::verify() {
  auto in = getInput().getType(), out = getOut().getType();
  if (failed(verifyCoeffMap(*this, in, out)))
    return failure();
  // Non-nested transitions are mathematical IR. Capability checks for
  // executing a transition with inserted primes belong to lowering.
  if (llvm::all_of(in.getBasis().getIds(), [&](int64_t id) {
        return llvm::is_contained(out.getBasis().getIds(), id);
      }))
    return emitOpError("rescaling must drop at least one source prime");
  return success();
}
LogicalResult RescaleLastOp::verify() {
  auto in = getInput().getType(), out = getOut().getType();
  if (failed(verifyCoeffMap(*this, in, out)))
    return failure();
  auto src = in.getBasis().getIds(), dst = out.getBasis().getIds();
  if (src.drop_back() != dst)
    return emitOpError("must remove exactly the final prime");
  return success();
}
LogicalResult ModUpOp::verify() {
  auto in = getInput().getType(), out = getOut().getType();
  if (failed(verifyCoeffMap(*this, in, out)))
    return failure();
  if (!isProperPrefix(in.getBasis().getIds(), out.getBasis().getIds()))
    return emitOpError("must extend B to B || P in order");
  return success();
}
LogicalResult EmbedPOp::verify() {
  auto in = getInput().getType(), out = getOut().getType();
  auto work = in.getBasis().getIds(), full = out.getBasis().getIds();
  if (in.getCtx() != out.getCtx() || in.getDomain() != "ntt" ||
      out.getDomain() != "ntt" || !isProperPrefix(work, full))
    return emitOpError("requires same-context NTT B -> B || nonempty P");
  // Standalone dialect fragments have only ordered IDs, like ModDown. When
  // the module carries a catalogue, also require the actual B and full P.
  auto module = (*this)->getParentOfType<ModuleOp>();
  if (!module || !module->hasAttr("rns.crypto_context"))
    return success();
  auto spec = module->getAttrOfType<DictionaryAttr>("rns.crypto_context");
  if (!isFullQPBasis(spec, in.getBasis(), out.getBasis()))
    return emitOpError("expected a working basis and the ordered auxiliary P");
  return success();
}
LogicalResult ModRaiseOp::verify() {
  auto in = getInput().getType(), out = getOut().getType();
  if (failed(verifyCoeffMap(*this, in, out)))
    return failure();
  // Gate 1B also binds the two bases to the artifact's working catalogue.
  if (!isProperPrefix(in.getBasis().getIds(), out.getBasis().getIds()))
    return emitOpError("must strictly extend the ordered working basis");
  return success();
}
LogicalResult ModDownOp::verify() {
  auto in = getInput().getType(), out = getOut().getType();
  if (failed(verifyCoeffMap(*this, in, out)))
    return failure();
  if (!isProperPrefix(out.getBasis().getIds(), in.getBasis().getIds()))
    return emitOpError("must remove the P suffix from B || P");
  return success();
}

LogicalResult KeySwitchInnerOp::verify() {
  auto evk = getEvk().getType();
  auto ids = getActiveDigitIds();
  auto expected = evk.getActiveDigits();
  if (!isa<RankedTensorType>(ids.getType()) || ids.getType().getRank() != 1 ||
      ids.getNumElements() != static_cast<int64_t>(expected.size()) ||
      !llvm::equal(ids.getValues<int32_t>(), expected))
    return emitOpError("active_digit_ids must be a rank-1 i32 tensor matching "
                       "the EVK's original active_digits in order");
  if (getDigits().size() != expected.size())
    return emitOpError("expected one digit operand per active_digit_ids entry");
  auto poly = getU0().getType();
  if (poly.getCtx() != evk.getCtx() || poly.getBasis() != evk.getBasis() ||
      poly.getDomain() != "ntt" || getU1().getType() != poly ||
      !llvm::all_of(getDigits(), [&](Value d) { return d.getType() == poly; }))
    return emitOpError("digits and both results must be NTT polynomials in the "
                       "EVK context and ordered basis");
  return success();
}
LogicalResult AutomorphismOp::verify() {
  if (!(getGaloisElt() & 1))
    return emitOpError("galois_elt must be odd");
  return success();
}
LogicalResult ModReduceOp::verify() {
  if (getBasis() != getOut().getType().getBasis())
    return emitOpError("basis must match the ordered result basis");
  auto shape = getInAcc().getType().getShape();
  if (shape.empty() || llvm::is_contained(shape, 0))
    return emitOpError("expected a nonempty accumulator tensor");
  return success();
}

template <class PackedType>
static bool matchesPoly(PackedType packed, PolyType poly) {
  return packed.getCtx() == poly.getCtx() &&
         packed.getBasis() == poly.getBasis() &&
         packed.getDomain() == poly.getDomain();
}
static LogicalResult verifyCtParts(Operation *op, CtType ct, ValueRange parts) {
  if (parts.size() != static_cast<size_t>(ct.getNcomp()))
    return op->emitOpError("component count must match ncomp");
  for (auto [idx, part] : llvm::enumerate(parts))
    if (!matchesPoly(ct, cast<PolyType>(part.getType())))
      return op->emitOpError()
             << "component " << idx
             << " must match ct context, ordered basis and domain";
  return success();
}
LogicalResult CtPackOp::verify() {
  return verifyCtParts(*this, getCt().getType(), getParts());
}
LogicalResult CtUnpackOp::verify() {
  return verifyCtParts(*this, getCt().getType(), getParts());
}
LogicalResult PtUnpackOp::verify() {
  if (!matchesPoly(getPt().getType(), getOut().getType()))
    return emitOpError("poly must match pt context, ordered basis and domain");
  return success();
}

static bool isSha256(StringRef sha) {
  return sha.size() == 64 && llvm::all_of(sha, [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}
LogicalResult RawRefOp::verify() {
  if ((*this)->hasAttr("basis") || (*this)->hasAttr("scale") ||
      (*this)->hasAttr("level"))
    return emitOpError("raw weights must not carry basis, scale or level");
  if (getRawId().empty() || !isSha256(getSha256()))
    return emitOpError(
        "requires a raw_id and a 64-character lowercase hex sha256");
  auto type = getRaw().getType();
  if (!type.hasStaticShape() || getShape() != type.getShape() ||
      getDtype() != "f64")
    return emitOpError("shape and dtype must describe the static f64 result");
  int64_t slots = type.getDimSize(0);
  if (slots <= 0 || slots > std::numeric_limits<int64_t>::max() / 8 ||
      getByteLenAttr().getInt() != slots * 8)
    return emitOpError(
        "byte_len must equal the positive compact f64 payload size");
  return success();
}
LogicalResult EncodeCkksOp::verify() {
  if (getRaw().getType().getDimSize(0) <= 0)
    return emitOpError("expected a nonempty, statically shaped slot tensor");
  if (getPt().getType().getDomain() != "ntt")
    return emitOpError("encoded pt must have domain ntt");
  return success();
}
LogicalResult PtRefOp::verify() {
  if (getPtId().empty() || !isSha256(getSha256()) ||
      getByteLenAttr().getInt() <= 0)
    return emitOpError("requires a pt_id, a 64-character lowercase hex sha256 "
                       "and positive byte_len");
  return success();
}
LogicalResult EvkRefOp::verify() {
  auto evk = getEvk().getType();
  auto g = getGaloisEltAttr();
  if (getKeyName().empty() || getKind() != evk.getKind() ||
      getBasis() != evk.getBasis() ||
      getActiveDigits() != evk.getActiveDigits() ||
      (g ? std::optional<int64_t>(g.getInt()) : std::nullopt) !=
          evk.getGaloisElt())
    return emitOpError("requires key_name and kind, galois_elt, basis, "
                       "active_digits matching the EVK type");
  if (getDir() !=
      (evk.getSrc().getValue() + "->" + evk.getDst().getValue()).str())
    return emitOpError("dir must match the EVK src->dst direction");
  return success();
}
LogicalResult OpaqueCallOp::verify() {
  // Provider lookup, contract replay and research authorization are Gate 1B
  // checks.
  if (getCallee().empty() || !isSha256(getContractSha256()))
    return emitOpError(
        "requires a callee and a 64-character lowercase hex contract_sha256");
  if (getOutputs().empty())
    return emitOpError("expected at least one encoded result");
  FlatSymbolRefAttr ctx, keyset;
  auto commonContext = [&](auto port) {
    if (!ctx)
      ctx = port.getCtx();
    return port.getCtx() == ctx;
  };
  auto matchesIdentity = [&](Type t) {
    return llvm::TypeSwitch<Type, bool>(t)
        .Case<CtType, EvkType>([&](auto p) {
          if (!keyset)
            keyset = p.getKeyset();
          return commonContext(p) && p.getKeyset() == keyset;
        })
        .Case<PtType>(commonContext)
        .Default(false);
  };
  if (!llvm::all_of(getOperandTypes(), matchesIdentity) ||
      !llvm::all_of(getResultTypes(), matchesIdentity))
    return emitOpError(
        "ports must share one context, and ciphertexts and EVKs one keyset");
  return success();
}
} // namespace hefra::rns
