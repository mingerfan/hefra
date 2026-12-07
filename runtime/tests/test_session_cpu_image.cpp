// Test fixture: build as a shared library. No runtime linkage or sidecar.
#include "hefra_rt/bundle.h"

namespace {
int32_t run(const HefraCpuDispatchState *ds, const HefraCpuWorkgroupState *wg) {
  if (ds->binding_count != 1 || ds->binding_lengths[0] != 16 || ds->constant_count != 1 ||
      wg->workgroup_id[0] >= 2)
    return HEFRA_STATUS_INVALID_ARGUMENT;
  static_cast<uint64_t *>(ds->binding_ptrs[0])[wg->workgroup_id[0]] = ds->constants[0] + wg->workgroup_id[0];
  return 0;
}
const uint8_t access[]{HEFRA_BINDING_RW}, formats[]{HEFRA_FORMAT_CANONICAL_U64_LE};
const uint32_t alignment[]{8};
const HefraCpuKernelMeta kernel{"write_id", run,       1, 1, access, formats,
                                alignment,  {1, 1, 1}, 0, 0, 0,      nullptr};
#if defined(__aarch64__)
constexpr auto hash = HEFRA_CPU_BASELINE_AARCH64;
#else
constexpr auto hash = HEFRA_CPU_BASELINE_X86_64;
#endif
const HefraCpuExportTable table{1, sizeof(table), hash, 1, 0, &kernel};
} // namespace
extern "C" __attribute__((visibility("default"))) const HefraCpuExportTable *hefra_cpu_executable_query_v1() {
  return &table;
}
