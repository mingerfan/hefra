#include "hefra/ExtFunc.h"

#include <math.h>
#include <string.h>

namespace {

constexpr HefraRefTypeId kHostView[] = {HEFRA_REF_HOST_VIEW};

void l2Stats(const HefraHostCallContext* ctx, const HefraHostCallArgs* args,
             void*, HefraStatus* status) noexcept {
  if (!status)
    return;
  *status = {HEFRA_STATUS_INVALID_ARGUMENT, "expected one f64 host vector and one empty ref result"};
  if (!ctx || ctx->abi_version != HEFRA_HOST_CALL_ABI_VERSION ||
      ctx->struct_size < sizeof(*ctx) || !ctx->inspect_host_view ||
      !ctx->alloc_host_view || !args || args->num_i64_args || args->num_i64_rets ||
      args->num_ref_args != 1 || !args->ref_args || !args->ref_args[0] ||
      args->num_ref_rets != 1 || !args->ref_rets || args->ref_rets[0])
    return;

  HefraHostBufferView input{};
  input.struct_size = sizeof(input);
  if (!ctx->inspect_host_view(args->ref_args[0], &input) ||
      input.struct_size < sizeof(input) || input.dtype != HEFRA_DTYPE_F64 ||
      input.rank != 1 || input.shape[0] < 0 ||
      static_cast<uint64_t>(input.shape[0]) > SIZE_MAX / sizeof(double))
    return;
  const size_t count = static_cast<size_t>(input.shape[0]);
  if (input.byte_length != count * sizeof(double) || (count && !input.data))
    return;

  const int64_t shape[] = {3};
  HefraHostBufferView output{};
  output.struct_size = sizeof(output);
  HefraVmRef* ref = ctx->alloc_host_view(ctx->runtime, HEFRA_DTYPE_F64, 1, shape, &output);
  if (!ref) {
    *status = {HEFRA_STATUS_OUT_OF_MEMORY, "could not allocate host stats result"};
    return;
  }

  // The ABI supplies byte storage; it does not promise alignment for double.
  const auto* bytes = static_cast<const unsigned char*>(input.data);
  double sum = 0.0;
  double maxAbs = 0.0;
  for (size_t i = 0; i < count; ++i) {
    double value;
    memcpy(&value, bytes + i * sizeof(value), sizeof(value));
    sum += value;
    maxAbs = fmax(maxAbs, fabs(value));
  }
  const double stats[] = {static_cast<double>(count), sum, maxAbs};
  memcpy(output.data, stats, sizeof(stats));
  args->ref_rets[0] = ref; // Transfer the allocator's +1 reference to the caller.
  *status = {HEFRA_STATUS_OK, {}};
}

} // namespace

HEFRA_REGISTER_EXT_FUNCS(reg) {
  reg.add("ext_hefra_host_summary_l2_stats", &l2Stats,
          HefraHostFnSignature{0, 1, kHostView, 0, 1, kHostView});
}
