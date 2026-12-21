#include "hefra/Compiler/Driver.h"
#include "hefra/Compiler/Offline.h"
#include "hefra/Compiler/Physical.h"
#include "hefra/Compiler/Stage1.h"
#include "hefra/Compiler/Subprogram.h"

struct HefraPhysicalPlanHandle {
  std::unique_ptr<hefra::compiler::PhysicalPlan> impl;
  bool bound = false;
};

namespace hefra::compiler {
namespace {
bool validBytes(const void *data, uint64_t size) {
  return size <= PTRDIFF_MAX && (!size || data);
}

bool validBuffer(const HefraCompilerBufferV1 &b, bool output) {
  if (b.abi_version != HEFRA_COMPILER_ABI_VERSION || b.struct_size != sizeof(b))
    return false;
  if (b.kind == HEFRA_COMPILER_BYTES)
    return b.fd == -1 && !b.offset && validBytes(b.data, b.size);
  return b.kind == (output ? HEFRA_COMPILER_WRITE_FD : HEFRA_COMPILER_READ_FD) &&
         !b.data && b.fd >= 0 && b.offset <= INT64_MAX &&
         b.size <= INT64_MAX - b.offset;
}

llvm::Expected<BatchInput> validate(const HefraCompilerRequestV1 *r,
                                    bool physical) {
  if (!r || r->abi_version != HEFRA_COMPILER_ABI_VERSION ||
      r->struct_size != sizeof(*r))
    return llvm::createStringError("invalid compiler request ABI version or size");
  if (r->flags || !validBytes(r->control.data, r->control.length))
    return llvm::createStringError("invalid compiler flags or control span");
  if (physical ? r->phase != HEFRA_COMPILER_PHYSICAL_BEGIN
               : (r->phase < HEFRA_COMPILER_STAGE1_PLAN ||
                  r->phase > HEFRA_COMPILER_SUBPROGRAM))
    return llvm::createStringError("invalid compiler phase for this entry point");
  bool offline = r->phase == HEFRA_COMPILER_OFFLINE_ENCODE;
  if (offline ? r->module.ptr != nullptr : r->module.ptr == nullptr)
    return llvm::createStringError("invalid module for compiler phase");
  auto limits = normalizeLimits(r->limits);
  if (!limits)
    return limits.takeError();
  if (r->buffer_count > HEFRA_COMPILER_MAX_BUFFERS ||
      (r->buffer_count && !r->buffers) || r->output_count > r->buffer_count ||
      (!offline && r->output_count))
    return llvm::createStringError("invalid compiler buffer table or count");
  llvm::ArrayRef<HefraCompilerBufferV1> buffers(r->buffers, r->buffer_count);
  uint32_t split = r->buffer_count - r->output_count;
  for (uint32_t i = 0; i != r->buffer_count; ++i)
    if (!validBuffer(buffers[i], i >= split))
      return llvm::createStringError("invalid compiler buffer %u (ABI, kind or range)", i);
  return BatchInput{static_cast<HefraCompilerPhase>(r->phase), r->module,
                    {r->control.data, r->control.length}, buffers.take_front(split),
                    buffers.drop_front(split), *limits};
}

BatchResult invalid(llvm::StringRef message) {
  return BatchResult::failure(HEFRA_COMPILER_INVALID_ARGUMENT, message);
}
} // namespace

uint64_t capabilitiesV1() noexcept {
  return stage1Capabilities() | offlineCapabilities() | physicalCapabilities() |
         subprogramCapabilities();
}

BatchResult runBatchV1(const HefraCompilerRequestV1 *request) {
  auto input = validate(request, false);
  if (!input)
    return invalid(llvm::toString(input.takeError()));
  switch (input->phase) {
  case HEFRA_COMPILER_STAGE1_PLAN:
  case HEFRA_COMPILER_STAGE1_ANALYZE:
  case HEFRA_COMPILER_STAGE1_EXPAND:
  case HEFRA_COMPILER_STAGE1_DERIVE:
  case HEFRA_COMPILER_STAGE1_REPLAY:
    return runStage1(*input);
  case HEFRA_COMPILER_OFFLINE_ENCODE:
    return runOffline(*input);
  case HEFRA_COMPILER_SUBPROGRAM:
    return runSubprogram(*input);
  default:
    return invalid("invalid compiler batch phase");
  }
}

BatchResult beginPhysicalV1(const HefraCompilerRequestV1 *request,
                            HefraPhysicalPlanHandle **plan) {
  if (!plan)
    return invalid("missing physical plan output");
  auto input = validate(request, true);
  if (!input)
    return invalid(llvm::toString(input.takeError()));
  auto session = std::make_unique<HefraPhysicalPlanHandle>();
  auto result = beginPhysical(*input, session->impl);
  if (result.status == HEFRA_COMPILER_OK) {
    if (!session->impl)
      return BatchResult::failure(HEFRA_COMPILER_INTERNAL_ERROR,
                                  "physical begin did not create a plan");
    *plan = session.release();
  }
  return result;
}

BatchResult bindPhysicalV1(HefraPhysicalPlanHandle *plan, MlirStringRef layouts) {
  if (!plan || !plan->impl)
    return invalid("missing or closed physical plan");
  auto impl = std::move(plan->impl);
  if (plan->bound || !validBytes(layouts.data, layouts.length))
    return invalid("repeated physical bind or invalid layout span");
  auto result = impl->bind({layouts.data, layouts.length});
  if (result.status == HEFRA_COMPILER_OK) {
    plan->bound = true;
    plan->impl = std::move(impl);
  }
  return result;
}

BatchResult finishPhysicalV1(HefraPhysicalPlanHandle *plan, MlirStringRef images,
                             MlirStringRef mounts) {
  if (!plan || !plan->impl)
    return invalid("missing or closed physical plan");
  auto impl = std::move(plan->impl);
  if (!validBytes(images.data, images.length) ||
      !validBytes(mounts.data, mounts.length))
    return invalid("invalid physical image or mount span");
  return impl->finish({images.data, images.length}, {mounts.data, mounts.length});
}

void releasePhysicalV1(HefraPhysicalPlanHandle *plan) noexcept { delete plan; }
} // namespace hefra::compiler
