// Private matching predicates shared by the ordered Stage 2 fusion passes.
#ifndef HEFRA_STAGE2_FUSION_H
#define HEFRA_STAGE2_FUSION_H

#include "hefra/Dialect/Flow/FlowDialect.h"
#include "hefra/Dialect/RNS/RNSDialect.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/STLExtras.h"

namespace hefra::stage2 {
using namespace mlir;

// An absent placement is distinct from both gpu0 and an invalid placement.
inline FailureOr<flow::DeviceAffinityAttr> affinity(Operation *op) {
  for (; op; op = op->getParentOp()) {
    Attribute plain = op->getAttr("affinity");
    Attribute scoped = op->getAttr("flow.affinity");
    if (!plain && !scoped)
      continue;
    auto value = dyn_cast<flow::DeviceAffinityAttr>(plain ? plain : scoped);
    if (!value || (plain && scoped && plain != scoped))
      return failure();
    return value;
  }
  return flow::DeviceAffinityAttr();
}

// Never discard an unknown convention, scale or isolation marker.
inline bool onlyPlacement(Operation *op) {
  return llvm::all_of(op->getAttrs(), [](NamedAttribute attr) {
    StringRef key = attr.getName().getValue();
    return key == "affinity" || key == "flow.affinity";
  });
}

inline bool localEdge(Operation *producer, Operation *consumer,
                      bool allowUnplaced = true) {
  if (producer->getBlock() != consumer->getBlock() ||
      !producer->isBeforeInBlock(consumer) || !onlyPlacement(producer) ||
      !onlyPlacement(consumer))
    return false;
  auto from = affinity(producer), to = affinity(consumer);
  return succeeded(from) && succeeded(to) && *from == *to &&
         (allowUnplaced || *from);
}

inline bool transformTypes(Type coeff, Type ntt) {
  auto src = dyn_cast<rns::PolyType>(coeff), dst = dyn_cast<rns::PolyType>(ntt);
  return src && dst && src.getDomain() == "coeff" && dst.getDomain() == "ntt" &&
         src.getCtx() == dst.getCtx() && src.getBasis() == dst.getBasis();
}

// The adapter consumes this report on the pass root before verification.
// In particular a function pass never writes to its parent module.
inline void reportCounts(Operation *root, ArrayRef<int64_t> counts) {
  root->setAttr("hefra.c3_counts",
                DenseI64ArrayAttr::get(root->getContext(), counts));
}
} // namespace hefra::stage2
#endif
