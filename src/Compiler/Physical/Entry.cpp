#include "Plan.h"
#include "mlir/CAPI/IR.h"
#include "mlir/IR/Verifier.h"

namespace hefra::compiler {
using namespace physical;
namespace {
// Stages are independently callable: neither MLIR module nor Python buffers
// survive begin. CUDA recipes are copied once and bound to a batch of sites;
// HDS consumes the final (post-schedule) immutable records at finish.
class Plan final : public PhysicalPlan {
public:
  explicit Plan(uint64_t budget) : budget(budget) {}
  BatchResult bind(StringRef layouts) override {
    if (kind != "C2C1")
      return invalid("unexpected physical layouts");
    bound = true;
    return expandCuda(schema, layouts, budget);
  }
  BatchResult finish(StringRef images, StringRef mounts) override {
    if (!mounts.empty() || (!images.empty() && kind != "C2D1"))
      return invalid("unexpected physical finish tables");
    if (kind == "C2D1")
      return emitHds(schema, images, budget);
    if (kind == "C2C1" && !bound)
      return invalid("missing CUDA site bindings");
    return {};
  }
  uint64_t budget;
  bool bound = false;
  std::string kind, schema;
};
} // namespace

uint64_t physicalCapabilities() noexcept {
  return HEFRA_COMPILER_CAP_PHYSICAL_PLAN;
}

BatchResult beginPhysical(const BatchInput &input,
                          std::unique_ptr<PhysicalPlan> &plan) {
  if (!input.inputs.empty())
    return invalid("unexpected physical input buffers");
  auto budget = input.limits.memoryBytes;
  if (input.control.size() > budget)
    return exhausted();
  Reader in{input.control};
  auto session = std::make_unique<Plan>(budget);
  auto kind = in.take(4);
  session->kind = kind.str();
  BatchResult result;
  if (kind == "C2A1") {
    result = arena(in, budget);
  } else if (kind == "C2C1" || kind == "C2D1") {
    if (in.data.size() < 8)
      return invalid("truncated physical schema");
    session->schema = in.data.str();
    session->budget -= session->schema.size();
  } else if (kind == "C2L1" || kind == "C2H1" || kind == "C2R1" ||
             kind == "C2S1" || kind == "C2V1") {
    if (mlir::failed(mlir::verify(unwrap(input.module))))
      return invalid("invalid physical input module");
    if (kind == "C2L1")
      result = logical(input, in);
    else if (kind == "C2R1")
      result = resolve(input, in);
    else if (kind == "C2S1")
      result = scheduled(input, in);
    else if (kind == "C2V1")
      result = in.done() ? validateCommands(input)
                         : invalid("unexpected validation payload");
    else
      result = in.done() ? lowerHal(input)
                         : invalid("unexpected HAL control payload");
  } else {
    return invalid("unknown physical table version");
  }
  if (result.status == HEFRA_COMPILER_OK)
    plan = std::move(session);
  return result;
}
} // namespace hefra::compiler
