/* Tiny test author, NOT linked against Hefra. Each invocation gathers only
 * valid rows, runs a cross-limb operation, and scatters to the borrowed dst.
 * Only this DSO (not the VM) initiates these explicit CUDA transfers. */
#include "hefra_rt/runtime.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef TEST_CUDA
#include <cuda.h>
#endif

#ifdef TEST_U32
typedef uint32_t Word;
#define DTYPE HEFRA_DTYPE_U32
#else
typedef uint64_t Word;
#define DTYPE HEFRA_DTYPE_U64
#endif

enum { C = 2, N = 8, MAX_L = 10, MAX_R = 8 };
typedef Word Rows[C][MAX_L][N];

static int transfer(const HefraBufferShard *s, Rows rows, int write, unsigned char uuid[16]) {
  if (!s->limb_count)
    return 1;
  int ok = 1;
#ifdef TEST_CUDA
  CUcontext popped, before, after;
  CUdevice device;
  CUuuid id;
  if (s->device_kind != HEFRA_BUFFER_CUDA || !s->context || cuCtxGetCurrent(&before) ||
      cuCtxPushCurrent((CUcontext)s->context))
    return 0;
  ok = !cuCtxGetDevice(&device) && device == s->device_ordinal && !cuDeviceGetUuid_v2(&id, device);
  if (ok)
    memcpy(uuid, id.bytes, 16);
#else
  (void)uuid;
  if (s->device_kind != HEFRA_BUFFER_CPU || s->context)
    return 0;
#endif
  for (unsigned c = 0; ok && c < C; ++c) {
    for (unsigned i = 0; ok && i < s->limb_count; ++i) {
      size_t offset = c * s->component_stride_bytes + i * s->limb_stride_bytes;
      Word *host = rows[c][s->limb_indices[i]];
      size_t bytes = N * sizeof(Word);
#ifdef TEST_CUDA
      CUdeviceptr addr = (CUdeviceptr)(uintptr_t)s->data + offset;
      ok = !(write ? cuMemcpyHtoD(addr, host, bytes) : cuMemcpyDtoH(host, addr, bytes));
#else
      void *addr = (unsigned char *)s->data + offset;
      memcpy(write ? addr : host, write ? host : addr, bytes);
#endif
    }
  }
#ifdef TEST_CUDA
  /* Pageable HtoD may have only reached staging memory. Finish even on the
   * error path, then always pop the context we pushed. */
  if (write && cuStreamSynchronize(NULL))
    ok = 0;
  if (cuCtxPopCurrent(&popped) || popped != s->context || cuCtxGetCurrent(&after) || after != before)
    ok = 0;
#endif
  return ok;
}

static int shard(const HefraBufferCallContext *ctx, const HefraVmRef *list, unsigned r,
                 unsigned write, HefraBufferShard *s) {
  const unsigned limbs = ctx->basis_count, ranks = ctx->rank_count;
  if (!ctx->get_shard(&ctx->base, list, r, s) || s->logical_rank != r || s->is_writable != write ||
      s->limb_count != (limbs + ranks - 1 - r) / ranks)
    return 0;
  if (!s->limb_count)
    return !s->data && !s->buffer && !s->span_bytes;
  const uint64_t bytes = N * sizeof(Word);
  if (!s->buffer || !s->data || !s->limb_indices || ctx->base.ref_type_of(s->buffer) != HEFRA_REF_BUFFER ||
      s->limb_stride_bytes < bytes || s->limb_stride_bytes > MAX_L * bytes ||
      s->component_stride_bytes > MAX_L * bytes)
    return 0;
  uint64_t extent = (s->limb_count - 1) * s->limb_stride_bytes + bytes;
  if (s->component_stride_bytes < extent || s->component_stride_bytes + extent > s->span_bytes)
    return 0;
  for (unsigned i = 0; i < s->limb_count; ++i)
    if (s->limb_indices[i] != r + ranks * i)
      return 0;
  return 1;
}

static void run(const HefraHostCallContext *base, const HefraHostCallArgs *args, void *unused, HefraStatus *status) {
  (void)unused;
  *status = (HefraStatus){HEFRA_STATUS_INVALID_ARGUMENT, "invalid borrowed buffer call"};
  if (!base || base->abi_version != HEFRA_BUFFER_CALL_ABI_VERSION || base->struct_size < sizeof(HefraBufferCallContext) ||
      !base->ref_type_of || base->ref_retain || base->ref_release || base->alloc_host_view || base->inspect_host_view ||
      !args || args->num_ref_args != 2 || !args->ref_args || args->num_ref_rets || args->num_i64_args || args->num_i64_rets)
    return;
  const HefraBufferCallContext *ctx = (const HefraBufferCallContext *)base;
  const unsigned limbs = ctx->basis_count, ranks = ctx->rank_count;
  if (ctx->ncomp != C || ctx->ring_degree != N || ctx->dtype != DTYPE || !ctx->basis || !ctx->moduli ||
      !limbs || limbs > MAX_L || !ranks || ranks > MAX_R || !ctx->get_shard || args->ref_args[0] == args->ref_args[1])
    return;
  HefraBufferShard src[MAX_R], dst[MAX_R], invalid;
  for (unsigned p = 0; p < 2; ++p) {
    const HefraVmRef *list = args->ref_args[p];
    if (!list || base->ref_type_of(list) != HEFRA_REF_LIST ||
        ctx->get_shard(base, list, ranks, &invalid))
      return;
    for (unsigned r = 0; r < ranks; ++r)
      if (!shard(ctx, list, r, p, p ? &dst[r] : &src[r]))
        return;
  }
  if (ctx->get_shard(base, src[0].buffer, 0, &invalid))
    return;
  Rows in, out;
  unsigned char uuids[MAX_R][16] = {{0}};
  for (unsigned r = 0; r < ranks; ++r) {
    if (src[r].limb_count && (src[r].context != dst[r].context || src[r].data == dst[r].data))
      return;
    if (!transfer(&src[r], in, 0, uuids[r])) {
      snprintf(status->message, sizeof(status->message), "buffer author read/context error on rank %u", r);
      return;
    }
  }
  /* Exactly one line per actual callback, including its complete logical input.
   * Empty ranks have a zero UUID and no rows. */
  const char *path = getenv("HEFRA_TEST_BUFFER_TRACE");
  FILE *trace = path ? fopen(path, "a") : NULL;
  if (!trace)
    return;
  for (unsigned r = 0; r < ranks; ++r) {
    fprintf(trace, "%u:%u:", src[r].logical_rank, src[r].limb_count);
    for (unsigned i = 0; i < 16; ++i)
      fprintf(trace, "%02x", uuids[r][i]);
    fputc(' ', trace);
  }
  for (unsigned c = 0; c < C; ++c)
    for (unsigned j = 0; j < limbs; ++j)
      for (unsigned k = 0; k < N; ++k)
        fprintf(trace, "%" PRIu64 " ", (uint64_t)in[c][j][k]);
  fputc('\n', trace);
  if (fclose(trace))
    return;
  for (unsigned c = 0; c < C; ++c) {
    for (unsigned j = 0; j < limbs; ++j) {
      const uint64_t q = ctx->moduli[j];
      if (ctx->basis[j] != q || !q || q >= (UINT64_C(1) << 60))
        return;
      for (unsigned k = 0; k < N; ++k)
        out[c][j][k] = ((uint64_t)in[c][j][k] + in[c][(j + 1) % limbs][k]) % q;
    }
  }
  for (unsigned r = 0; r < ranks; ++r) {
    unsigned char uuid[16] = {0};
    if (!transfer(&dst[r], out, 1, uuid) || memcmp(uuid, uuids[r], 16)) {
      snprintf(status->message, sizeof(status->message), "buffer author write/context error on rank %u", r);
      return;
    }
  }
  if (getenv("HEFRA_TEST_BUFFER_FAIL")) {
    *status = (HefraStatus){HEFRA_STATUS_INVALID_ARGUMENT, "injected buffer author failure"};
    return;
  }
  *status = (HefraStatus){HEFRA_STATUS_OK, ""};
}

#ifdef TEST_BAD_SIGNATURE
static const HefraRefTypeId lists[] = {HEFRA_REF_LIST, HEFRA_REF_BUFFER};
#else
static const HefraRefTypeId lists[] = {HEFRA_REF_LIST, HEFRA_REF_LIST};
#endif
static const HefraHostExport entry = {
    .entry_name = "run", .fn = run, .signature = {0, 2, lists, 0, 0, NULL}, .dtype = DTYPE};
static const HefraHostExportTable table = {
    .abi_version = HEFRA_BUFFER_CALL_ABI_VERSION, .struct_size = sizeof(table), .export_count = 1, .exports = &entry};
__attribute__((visibility("default")))
const HefraHostExportTable *hefra_host_executable_query_v2(void) { return &table; }
