/* v3 (CT(Q3), CT(Q3), PT(Q3)) -> (CT(Q3), CT(Q1), PT(Q3)).
 * Two ranks: only the middle result has a missing shard on rank 1. */
#include "hefra/ExtFunc.h"
#include <cuda.h>
#include <stdint.h>
#include <string.h>

static int project(const HefraBufferCallContextV3 *ctx, const HefraHostCallArgs *args,
                   unsigned port, unsigned rank) {
  HefraBufferShard src, dst;
  const unsigned comps = port == 2 ? 1 : 2;
  const unsigned limbs = port == 1 ? 1-rank : 2-rank;
  const unsigned row = 8 * sizeof(uint64_t);
  if (!ctx->get_shard(&ctx->base, args->ref_args[0], port, rank, &src) ||
      !ctx->get_shard(&ctx->base, args->ref_args[1], port, rank, &dst) ||
      ctx->inputs[port].ncomp != comps || ctx->outputs[port].ncomp != comps ||
      src.is_writable || !dst.is_writable || src.limb_count != 2-rank || dst.limb_count != limbs ||
      src.device_kind != HEFRA_BUFFER_CUDA || dst.device_kind != HEFRA_BUFFER_CUDA ||
      !src.context || src.context != dst.context || !src.data) return 0;
  if (!limbs) return !dst.data && !dst.buffer && !dst.span_bytes;
  if (!dst.data || src.limb_stride_bytes != row || dst.limb_stride_bytes != row ||
      src.component_stride_bytes > 2*row || dst.component_stride_bytes > 2*row ||
      src.span_bytes < (comps-1)*src.component_stride_bytes + limbs*row ||
      dst.span_bytes < (comps-1)*dst.component_stride_bytes + limbs*row) return 0;
  for (unsigned i = 0; i < limbs; ++i)
    if (src.limb_indices[i] != dst.limb_indices[i] || dst.limb_indices[i] != 2*i+rank) return 0;
  CUcontext popped;
  if (cuCtxPushCurrent((CUcontext)src.context)) return 0;
  int ok = 1;
  for (unsigned c = 0; c < comps && ok; ++c)
    ok = !cuMemcpyDtoDAsync((uintptr_t)dst.data + c * dst.component_stride_bytes,
                            (uintptr_t)src.data + c * src.component_stride_bytes, limbs*row, NULL);
  if (cuStreamSynchronize(NULL)) ok = 0;
  return !cuCtxPopCurrent(&popped) && popped == src.context && ok;
}

static void run(const HefraHostCallContext *base, const HefraHostCallArgs *args,
                void *user_data, HefraStatus *status) {
  (void)user_data;
  *status = (HefraStatus){HEFRA_STATUS_INVALID_ARGUMENT, "invalid v3 GPU test ports"};
  if (base->abi_version != 3 || base->struct_size != sizeof(HefraBufferCallContextV3)) return;
  const HefraBufferCallContextV3 *ctx = (const HefraBufferCallContextV3 *)base;
  if (ctx->ring_degree != 8 || ctx->dtype != HEFRA_DTYPE_U64 || ctx->rank_count != 2 ||
      ctx->input_count != 3 || ctx->output_count != 3 || strcmp(ctx->params, "{\"op\":\"plain\"}")) return;
  for (unsigned p = 0; p < 3; ++p)
    for (unsigned r = 0; r < 2; ++r)
      if (!project(ctx, args, p, r)) return;
  *status = (HefraStatus){HEFRA_STATUS_OK, ""};
}

static const HefraRefTypeId lists[] = {HEFRA_REF_LIST, HEFRA_REF_LIST};
static const HefraHostExport entry = {"run", run, {0, 2, lists, 0, 0, NULL}, HEFRA_DTYPE_U64, 0};
static const HefraHostExportTable table = {3, sizeof(table), 1, 0, &entry};
__attribute__((visibility("default")))
const HefraHostExportTable *hefra_host_executable_query_v3(void) { return &table; }
