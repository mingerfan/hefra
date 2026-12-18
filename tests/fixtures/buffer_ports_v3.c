/* Small CPU integer oracle. This only exercises data movement on a basis
 * increase: missing rows become zero, NOT a bootstrap or a modulus lift. */
#include "hefra/ExtFunc.h"
#include <stdint.h>
#include <string.h>

static void run(const HefraHostCallContext *base, const HefraHostCallArgs *args,
                void *user_data, HefraStatus *status) {
  (void)user_data;
  *status = (HefraStatus){HEFRA_STATUS_INVALID_ARGUMENT, "invalid test ports"};
  if (base->abi_version != 3 || base->struct_size != sizeof(HefraBufferCallContextV3)) return;
  const HefraBufferCallContextV3 *ctx = (const HefraBufferCallContextV3 *)base;
  if (ctx->ring_degree != 8 || ctx->dtype != HEFRA_DTYPE_U64 || ctx->rank_count != 1) return;
  int pair = !strcmp(ctx->params, "{\"op\":\"pair\"}");
  int neg = !strcmp(ctx->params, "{\"op\":\"neg\"}");
  int pt = !strcmp(ctx->params, "{\"op\":\"plain\"}");
  int copy = !strcmp(ctx->params, "{}");
  if (!((pair && ctx->input_count == 4 && ctx->output_count == 2) ||
        (neg && ctx->input_count == 1 && ctx->output_count == 1) ||
        (pt && ctx->input_count == 3 && ctx->output_count == 3 && ctx->inputs[2].ncomp == 1) ||
        (copy && ctx->input_count == 1))) return;
  HefraBufferShard in[4];
  for (unsigned i = 0; i < ctx->input_count; ++i)
    if (!ctx->get_shard(base, args->ref_args[0], i, 0, &in[i]) || in[i].is_writable ||
        in[i].device_kind != HEFRA_BUFFER_CPU || in[i].limb_count != ctx->inputs[i].basis_count) return;
  for (unsigned i = 0; i < ctx->output_count; ++i) {
    HefraBufferShard out;
    if (!ctx->get_shard(base, args->ref_args[1], i, 0, &out) || !out.is_writable) return;
    unsigned src = pair ? 2*i : pt ? i : 0;
    const HefraBufferPort *a = &ctx->inputs[src], *b = &ctx->outputs[i];
    if (b->ncomp != a->ncomp || b->basis_count != out.limb_count) return;
    for (unsigned c = 0; c < b->ncomp; ++c) {
      for (unsigned j = 0; j < b->basis_count; ++j) {
        uint64_t q = b->moduli[j];
        if (j < a->basis_count && q != a->moduli[j]) return;
        for (unsigned k = 0; k < 8; ++k) {
          unsigned p = (c * a->basis_count + j) * 8 + k;
          uint64_t v = j < a->basis_count ? ((const uint64_t *)in[src].data)[p] : 0;
          if (pair) v = (v + ((const uint64_t *)in[src+1].data)[p]) % q;
          if (neg && v) v = q - v;
          ((uint64_t *)out.data)[(c * b->basis_count + j) * 8 + k] = v;
        }
      }
    }
  }
  *status = (HefraStatus){HEFRA_STATUS_OK, ""};
}

static const HefraRefTypeId lists[] = {HEFRA_REF_LIST, HEFRA_REF_LIST};
static const HefraHostExport entry = {"run", run, {0, 2, lists, 0, 0, NULL}, HEFRA_DTYPE_U64, 0};
static const HefraHostExportTable table = {3, sizeof(table), 1, 0, &entry};
__attribute__((visibility("default")))
const HefraHostExportTable *hefra_host_executable_query_v3(void) { return &table; }
