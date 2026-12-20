#include "CompilerCAPI.h"
#include "hefra/Compiler/Driver.h"

struct HefraCompilerResultHandle {
  hefra::compiler::BatchResult result;
};

namespace {
template <typename Fn>
HefraCompilerStatus call(HefraCompilerResultHandle **out, Fn fn) noexcept {
  if (!out)
    return HEFRA_COMPILER_INVALID_ARGUMENT;
  *out = nullptr;
  try {
    // Allocate before dispatch: begin must never publish a plan and then fail
    // while allocating its result. Moving the owned strings cannot throw.
    auto handle = std::make_unique<HefraCompilerResultHandle>();
    handle->result = fn();
    *out = handle.release();
    return (*out)->result.status;
  } catch (const std::bad_alloc &) {
    return HEFRA_COMPILER_MEMORY_LIMIT;
  } catch (...) {
    return HEFRA_COMPILER_INTERNAL_ERROR;
  }
}

MlirStringRef bytes(const std::string &s) { return {s.data(), s.size()}; }
} // namespace

uint64_t hefraCompilerCapabilitiesV1() {
  return hefra::compiler::capabilitiesV1();
}

HefraCompilerStatus hefraCompilerRunV1(const HefraCompilerRequestV1 *request,
                                       HefraCompilerResultHandle **result) {
  return call(result, [&] { return hefra::compiler::runBatchV1(request); });
}

HefraCompilerStatus hefraCompilerResultViewV1(
    const HefraCompilerResultHandle *result, HefraCompilerResultViewV1 *view) {
  if (!result || !view || view->abi_version != HEFRA_COMPILER_ABI_VERSION ||
      view->struct_size != sizeof(*view))
    return HEFRA_COMPILER_INVALID_ARGUMENT;
  const auto &r = result->result;
  view->status = r.status;
  view->diagnostic = bytes(r.diagnostic);
  view->report = bytes(r.report);
  view->module_bytecode = bytes(r.moduleBytecode);
  view->requests = bytes(r.requests);
  return HEFRA_COMPILER_OK;
}

void hefraCompilerReleaseV1(HefraCompilerResultHandle *result) { delete result; }

HefraCompilerStatus hefraPhysicalBeginV1(const HefraCompilerRequestV1 *request,
                                        HefraPhysicalPlanHandle **plan,
                                        HefraCompilerResultHandle **result) {
  if (plan)
    *plan = nullptr;
  return call(result, [&] { return hefra::compiler::beginPhysicalV1(request, plan); });
}

HefraCompilerStatus hefraPhysicalBindV1(HefraPhysicalPlanHandle *plan,
                                       MlirStringRef layouts,
                                       HefraCompilerResultHandle **result) {
  return call(result, [&] { return hefra::compiler::bindPhysicalV1(plan, layouts); });
}

HefraCompilerStatus hefraPhysicalFinishV1(HefraPhysicalPlanHandle *plan,
                                         MlirStringRef images,
                                         MlirStringRef mounts,
                                         HefraCompilerResultHandle **result) {
  return call(result, [&] {
    return hefra::compiler::finishPhysicalV1(plan, images, mounts);
  });
}

void hefraPhysicalReleaseV1(HefraPhysicalPlanHandle *plan) {
  hefra::compiler::releasePhysicalV1(plan);
}
