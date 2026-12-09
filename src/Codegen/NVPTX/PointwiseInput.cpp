#include "Pointwise.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace hefra::nvptx {
namespace {

int64_t integer(Attribute a) {
  auto i = dyn_cast_if_present<IntegerAttr>(a);
  return i && i.getType().isSignlessInteger(64) ? i.getInt() : -1;
}

// Same deterministic Miller-Rabin witnesses as the CPU backend. All wide
// remainders here specialize constants on the host; none enter device IR.
using U128 = unsigned __int128;
bool isPrime(uint64_t q) {
  uint64_t d = q - 1;
  while (!(d & 1))
    d >>= 1;
  for (uint64_t a : {2, 325, 9375, 28178, 450775, 9780504, 1795265022}) {
    if (a % q == 0)
      continue;
    uint64_t x = 1;
    for (uint64_t n = d; n; n >>= 1) {
      if (n & 1)
        x = U128(x) * a % q;
      a = U128(a) * a % q;
    }
    if (x == 1)
      continue;
    for (uint64_t n = d; x != q - 1 && n < (q - 1) / 2; n <<= 1)
      x = U128(x) * x % q;
    if (x != q - 1)
      return false;
  }
  return true;
}

} // namespace

llvm::Expected<Catalog> readCatalog(ModuleOp input, int width) {
  auto spec = input->getAttrOfType<DictionaryAttr>("rns.crypto_context");
  if (!spec)
    return llvm::createStringError("expected rns.crypto_context dictionary");
  auto ring = spec.getAs<DictionaryAttr>("ring");
  auto n = ring ? integer(ring.get("N")) : -1;
  if (n < 2 || !llvm::isPowerOf2_64(n))
    return llvm::createStringError("ring.N must be a power of two >= 2");
  Catalog catalog;
  catalog.n = static_cast<uint64_t>(n);
  DenseSet<uint64_t> moduli;
  for (StringRef key : {"working_prime_universe", "ordered_P"}) {
    auto entries = spec.getAs<ArrayAttr>(key);
    if (!entries || (key == "working_prime_universe" && entries.empty()))
      return llvm::createStringError("invalid prime catalogue: " + key);
    for (Attribute a : entries) {
      auto dict = dyn_cast<DictionaryAttr>(a);
      auto id = integer(dict ? dict.get("id") : a);
      auto q = integer(dict ? dict.get("value") : a);
      int64_t limit = INT64_C(1) << (width == 4 ? 30 : 60);
      if (id < 0 || q <= 2 || q >= limit || !(q & 1) || !isPrime(q) ||
          !catalog.primes.try_emplace(id, q).second || !moduli.insert(q).second)
        return llvm::createStringError(
            "invalid prime, width or duplicate prime ID in " + key);
    }
  }
  return catalog;
}

rns::PolyType unbox(Type t) {
  if (auto box = dyn_cast<RankedTensorType>(t);
      box && box.getRank() == 0 && !box.getEncoding())
    t = box.getElementType();
  return dyn_cast<rns::PolyType>(t);
}

llvm::Expected<func::FuncOp> checkBody(flow::ExecutableOp exe,
                                       const Catalog &catalog, unsigned width) {
  func::FuncOp fn;
  flow::ExecutableExportOp decl;
  for (Operation &op : exe.getBody().front()) {
    if (!fn && isa<func::FuncOp>(op))
      fn = cast<func::FuncOp>(op);
    else if (!decl && isa<flow::ExecutableExportOp>(op))
      decl = cast<flow::ExecutableExportOp>(op);
    else
      return llvm::createStringError(
          "expected one function and one export in @" + exe.getSymName());
  }
  if (!fn || !decl || decl.getEntry() != "entry" ||
      fn.getSymName() != "entry" || !fn.getBody().hasOneBlock() ||
      fn.getNumResults() != 1 || fn.getNumArguments() == 0 ||
      (uint64_t(fn.getNumArguments()) + 1) * 8 > 32764)
    return llvm::createStringError(
        "expected a single-block exported @entry with K inputs and one output");
  auto out = unbox(fn.getResultTypes().front());
  auto valid = [&](Type t) {
    auto p = unbox(t);
    if (!p || !out || p.getCtx() != out.getCtx())
      return false;
    auto ids = p.getBasis().getIds();
    return !ids.empty() && ids.size() <= UINT32_MAX &&
           catalog.n <= UINT64_MAX / ids.size() / width &&
           llvm::all_of(
               ids, [&](int64_t id) { return catalog.primes.contains(id); });
  };
  if (!valid(fn.getResultTypes().front()) ||
      !llvm::all_of(fn.getArgumentTypes(), valid))
    return llvm::createStringError(
        "expected polynomial ports in the crypto context and prime catalogue");
  // Audit even dead instructions. Do not interpret a conversion_cast as a
  // license to reinterpret a basis, domain, shape or memory encoding.
  for (Operation &op : fn.getBody().front()) {
    if (isa<func::ReturnOp>(op))
      continue;
    if (isa<UnrealizedConversionCastOp>(op)) {
      if (op.getNumOperands() != 1 || op.getNumResults() != 1 ||
          op.getOperand(0).getType() == op.getResult(0).getType() ||
          unbox(op.getOperand(0).getType()) != unbox(op.getResult(0).getType()))
        return llvm::createStringError("invalid pointwise tensor cast");
    } else if (!isa<rns::PolyAddOp, rns::PolySubOp, rns::PolyNegOp,
                    rns::PolyMulOp, rns::PolyMaddOp, rns::DropLimbsOp,
                    rns::AutomorphismOp>(op)) {
      return llvm::createStringError("unsupported pointwise operation: " +
                                     op.getName().getStringRef());
    }
    if (!valid(op.getResult(0).getType()))
      return llvm::createStringError(
          "invalid polynomial context or basis in pointwise body");
  }
  return fn;
}

} // namespace hefra::nvptx
