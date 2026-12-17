// Test fixture: build as a shared library. No runtime linkage or sidecar.
#include "hefra_rt/bundle.h"

#include <cstdlib>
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

// A separate HOST_ELF test reuses this fixture's bytes, with no CPU dispatch.
void butterfly(const HefraHostCallContext *base, const HefraHostCallArgs *args, void *data, HefraStatus *st) {
  *st = {HEFRA_STATUS_INVALID_ARGUMENT, "bad butterfly contract"};
  if (data || base->abi_version != 3 || base->struct_size != sizeof(HefraBufferCallContextV3) ||
      args->num_i64_args || args->num_i64_rets || args->num_ref_args != 2 || args->num_ref_rets) return;
  auto &ctx = *reinterpret_cast<const HefraBufferCallContextV3 *>(base);
  if (ctx.dtype != HEFRA_DTYPE_U32 || ctx.ring_degree != 2 || ctx.rank_count != 1 || ctx.input_count != 2 ||
      ctx.output_count != 2 || ctx.params_size != 11 || std::strcmp(ctx.params, R"({"op":"bf"})")) return;
  uint32_t *ptr[2][2];
  for (uint32_t dir = 0; dir < 2; ++dir) {
    for (uint32_t p = 0; p < 2; ++p) {
      auto &port = (dir ? ctx.outputs : ctx.inputs)[p];
      HefraBufferShard s{};
      if (port.ncomp != 2 || port.basis_count != 2 || port.scale_bits != UINT64_C(0x3ff0000000000000) ||
          port.basis[0] != 4294966769 || port.moduli[1] != 17 ||
          !ctx.get_shard(base, args->ref_args[dir], p, 0, &s) || s.is_writable != dir ||
          s.device_kind != HEFRA_BUFFER_CPU || s.limb_count != 2 || s.span_bytes != 32 ||
          s.component_stride_bytes != 16 || s.limb_stride_bytes != 8 ||
          s.limb_indices[0] != 0 || s.limb_indices[1] != 1) return;
      ptr[dir][p] = static_cast<uint32_t *>(s.data);
    }
  }
  for (unsigned i = 0; i < 8; ++i) {
    uint64_t x = ptr[0][0][i], y = ptr[0][1][i], q = ctx.inputs[0].moduli[(i / 2) % 2];
    ptr[1][0][i] = uint32_t((x + y) % q);
    ptr[1][1][i] = uint32_t((x + q - y) % q);
  }
  *st = {};
}
} // namespace
extern "C" __attribute__((visibility("default"))) const HefraHostExportTable *hefra_host_executable_query_v3() {
  static const HefraRefTypeId lists[]{HEFRA_REF_LIST, HEFRA_REF_LIST};
  static const HefraHostExport op{"butterfly", butterfly, {0, 2, lists, 0, 0, nullptr}, HEFRA_DTYPE_U32, 0};
  static const HefraHostExportTable good{3, sizeof(good), 1, 0, &op}, bad{2, sizeof(bad), 1, 0, &op};
  return std::getenv("HEFRA_TEST_BUFFER_WRONG_VERSION") ? &bad : &good;
}
extern "C" __attribute__((visibility("default"))) const HefraCpuExportTable *hefra_cpu_executable_query_v1() {
  return &table;
}
