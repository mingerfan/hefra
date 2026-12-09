#include "hefra/Dialect/FHE/FHEDialect.h"

#include "mlir/IR/Diagnostics.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/MathExtras.h"

#include <cstdint>

using namespace mlir;

namespace hefra::fhe {
namespace {
using EmitError = llvm::function_ref<InFlightDiagnostic()>;

bool isRule(Attribute rule) {
  if (auto name = dyn_cast_if_present<StringAttr>(rule))
    return !name.getValue().empty();
  auto dict = dyn_cast_if_present<DictionaryAttr>(rule);
  return dict && !dict.empty();
}
} // namespace

LogicalResult CryptoContextAttr::verify(EmitError emit, DictionaryAttr spec) {
  // Keep the versioned convention/parameter records structured. Auditing the
  // prime catalogue and security profile is a Stage 1 obligation, not an ODS
  // parser side effect. The verifier checks the local shape of the contract.
  if (!spec || !spec.getAs<StringAttr>("scheme") ||
      spec.getAs<StringAttr>("scheme").getValue() != "CKKS")
    return emit() << "expected a CKKS context";
  auto ring = spec.getAs<DictionaryAttr>("ring");
  auto n = ring ? ring.getAs<IntegerAttr>("N") : nullptr;
  if (!n || !n.getType().isSignlessInteger(64) || n.getInt() < 2 ||
      !llvm::isPowerOf2_64(n.getInt()))
    return emit() << "ring.N must be a power of two greater than one";
  auto i64 = [](Attribute a) -> int64_t {
    auto i = dyn_cast_if_present<IntegerAttr>(a);
    return i && i.getType().isSignlessInteger(64) ? i.getInt() : -1;
  };
  llvm::SmallDenseSet<int64_t> working, ids, primes;
  for (StringRef key : {"working_prime_universe", "ordered_P"}) {
    auto entries = spec.getAs<ArrayAttr>(key);
    if (!entries || entries.empty())
      return emit() << "expected a nonempty prime catalogue for " << key;
    for (Attribute entry : entries) {
      // A bare prime is its own stable ID (the compact oracle representation).
      auto record = dyn_cast<DictionaryAttr>(entry);
      auto id = i64(record ? record.get("id") : entry);
      auto m = i64(record ? record.get("value") : entry);
      if (id < 0 || !ids.insert(id).second || m < 3 ||
          m >= (INT64_C(1) << 60) ||
          (m - 1) % (2 * n.getValue().getZExtValue()) ||
          !primes.insert(m).second)
        return emit() << "expected distinct prime IDs and moduli < 2^60 "
                         "congruent to 1 mod 2N";
      if (key == "working_prime_universe")
        working.insert(id);
    }
  }
  for (StringRef key : {"basis_at_level", "digit_partition"}) {
    auto rows = spec.getAs<ArrayAttr>(key);
    if (!rows || rows.empty())
      return emit() << "expected a nonempty array for " << key;
    llvm::SmallDenseSet<int64_t> covered;
    for (Attribute row : rows) {
      auto array = dyn_cast<ArrayAttr>(row);
      if (!array || array.empty())
        return emit() << "expected nonempty ID arrays in " << key;
      llvm::SmallDenseSet<int64_t> seen;
      for (Attribute a : array) {
        auto id = i64(a);
        if (!working.contains(id) || !seen.insert(id).second)
          return emit() << "expected distinct working prime IDs in each " << key
                        << " entry";
        if (!covered.insert(id).second && key == "digit_partition")
          return emit() << "digit blocks must be disjoint";
      }
    }
    if (covered.size() != working.size())
      return emit() << key << " must cover the working prime universe";
  }
  for (StringRef key :
       {"ntt_convention", "arith_convention", "slot_map", "rotation_order",
        "encoder_convention", "ks_gadget", "security_profile"})
    if (!isRule(spec.get(key)))
      return emit() << "expected a convention name or record for " << key;
  Attribute bound = spec.get("default_input_bound");
  if (auto f = dyn_cast_if_present<FloatAttr>(bound)) {
    if (!f.getValue().isFinite() || f.getValue().isNegative())
      return emit() << "default_input_bound must be finite and nonnegative";
  } else if (auto i = dyn_cast_if_present<IntegerAttr>(bound);
             !i || i.getValue().isNegative()) {
    return emit() << "expected a nonnegative default_input_bound";
  }
  return success();
}

LogicalResult RegionContractAttr::verify(EmitError emit, int32_t depthCost,
                                         StringAttr scaleMode) {
  if (depthCost < 0)
    return emit() << "depth_cost must be nonnegative";
  if (!scaleMode || scaleMode.getValue() != "preserve")
    return emit() << "expected scale_mode = \"preserve\"";
  return success();
}

LogicalResult CustomContractAttr::verify(EmitError emit, Attribute levelRule,
                                         Attribute scaleRule,
                                         ArrayAttr requiredEvks,
                                         DictionaryAttr numericalTransfer) {
  if (!isRule(levelRule) || !isRule(scaleRule))
    return emit() << "level_rule and scale_rule must be nonempty rule names or "
                     "dictionaries";
  if (!requiredEvks)
    return emit() << "missing required_evks";
  llvm::SmallDenseSet<Attribute> seen;
  for (Attribute evk : requiredEvks) {
    if (!isRule(evk) && !isa<SymbolRefAttr>(evk))
      return emit()
             << "expected EVK name, symbol or descriptor in required_evks";
    if (!seen.insert(evk).second)
      return emit() << "duplicate entry in required_evks";
  }
  if (numericalTransfer && numericalTransfer.empty())
    return emit() << "numerical_transfer, if provided, must be nonempty";
  return success();
}

} // namespace hefra::fhe
