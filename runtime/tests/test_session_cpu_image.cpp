// Test fixture: build as a shared library. No runtime linkage or sidecar.
#include "hefra_rt/bundle.h"

#include <cstring>

namespace {
int32_t run(const HefraCpuDispatchState *ds, const HefraCpuWorkgroupState *wg) {
  if (ds->binding_count != 1 || ds->binding_lengths[0] != 16 || ds->constant_count != 1 ||
      wg->workgroup_id[0] >= 2)
    return HEFRA_STATUS_INVALID_ARGUMENT;
  static_cast<uint64_t *>(ds->binding_ptrs[0])[wg->workgroup_id[0]] = ds->constants[0] + wg->workgroup_id[0];
  return 0;
}
// The large schedule needs no readback import: each site encodes the exact
// expected accumulator in its destination span length, including the last.
int32_t advance(const HefraCpuDispatchState *ds, const HefraCpuWorkgroupState *) {
  if (ds->workgroup_count[0] != 1 || ds->workgroup_count[1] != 1 || ds->workgroup_count[2] != 1 ||
      ds->constant_count || ds->binding_count != 2 || ds->binding_lengths[0] < 8 || ds->binding_lengths[1] != 8)
    return HEFRA_STATUS_INVALID_ARGUMENT;
  auto &counter = *static_cast<uint64_t *>(ds->binding_ptrs[0]);
  uint64_t addend;
  std::memcpy(&addend, ds->binding_ptrs[1], sizeof(addend)); // RO raw bytes
  counter += 1 + addend;
  return counter == ds->binding_lengths[0] / 8 ? 0 : HEFRA_STATUS_DEVICE_ERROR;
}
const uint8_t access[]{HEFRA_BINDING_RW, HEFRA_BINDING_RO};
const uint8_t formats[]{HEFRA_FORMAT_CANONICAL_U64_LE, HEFRA_FORMAT_RAW_BYTES};
const uint32_t alignment[]{8, 8};
const HefraCpuKernelMeta kernels[]{
    {"write_id", run, 1, 1, access, formats, alignment, {1, 1, 1}, 0, 0, 0, nullptr},
    {"advance", advance, 2, 0, access, formats, alignment, {1, 1, 1}, 0, 0, 0, nullptr},
};
#if defined(__aarch64__)
constexpr auto hash = HEFRA_CPU_BASELINE_AARCH64;
#else
constexpr auto hash = HEFRA_CPU_BASELINE_X86_64;
#endif
const HefraCpuExportTable table{1, sizeof(table), hash, 2, 0, kernels};
} // namespace
extern "C" __attribute__((visibility("default"))) const HefraCpuExportTable *hefra_cpu_executable_query_v1() {
  return &table;
}
