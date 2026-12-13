/* Test-only author host DSO. No Hefra runtime linkage: the VM supplies the
 * inspection/allocation callbacks. Record each real invocation's entire input
 * to distinguish layout/dependency errors from coincidentally equal outputs. */
#include "hefra_rt/runtime.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EXPORT __attribute__((visibility("default")))

static void run(const HefraHostCallContext *ctx, const HefraHostCallArgs *args, void *unused, HefraStatus *status) {
  (void)unused;
  *status = (HefraStatus){HEFRA_STATUS_INVALID_ARGUMENT, "invalid test callback input"};
  if (!ctx || ctx->abi_version != HEFRA_HOST_CALL_ABI_VERSION || ctx->struct_size < sizeof(*ctx) ||
      args->num_ref_args != 1 || args->num_ref_rets != 1 || args->num_i64_args || args->num_i64_rets ||
      args->ref_rets[0] || ctx->ref_type_of(args->ref_args[0]) != HEFRA_REF_HOST_VIEW)
    return;
  HefraHostBufferView in = {0}, out = {0};
  if (!ctx->inspect_host_view(args->ref_args[0], &in) || in.struct_size != sizeof(in) ||
      in.is_writable || in.rank != 3 || in.shape[0] != 2 || in.shape[2] != 8)
    return;
  /* These are the two fixed catalogs used by test_stage2_sync_host. */
  size_t width;
  if (in.dtype == HEFRA_DTYPE_U32 && in.shape[1] == 7)
    width = 4;
  else if (in.dtype == HEFRA_DTYPE_U64 && (in.shape[1] == 3 || in.shape[1] == 1))
    width = 8;
  else
    return;
  size_t words = (size_t)(in.shape[0] * in.shape[1] * in.shape[2]);
  if (in.byte_length != words * width)
    return;

  const char *path = getenv("HEFRA_TEST_SYNC_TRACE");
  FILE *trace = path ? fopen(path, "ab") : NULL;
  if (!trace)
    return;
  size_t written = fwrite(in.data, width, words, trace);
  if (fclose(trace) || written != words)
    return;

  const char *fault = getenv("HEFRA_TEST_SYNC_FAULT");
  if (fault && !strcmp(fault, "borrowed")) {
    /* Correct +1, wrong provenance. The VM must reject this result. */
    ctx->ref_retain(args->ref_args[0]);
    args->ref_rets[0] = args->ref_args[0];
  } else {
    /* Wrong shape/dtype cases preserve byte length, so scalar span checks
     * alone cannot catch them. Do not write a valid result on these paths. */
    int64_t dims[3] = {in.shape[0], in.shape[1], in.shape[2]};
    uint32_t dtype = in.dtype;
    if (fault && !strcmp(fault, "shape")) {
      dims[0] = in.shape[1];
      dims[1] = in.shape[0];
    } else if (fault && !strcmp(fault, "dtype")) {
      dtype = width == 4 ? HEFRA_DTYPE_I32 : HEFRA_DTYPE_F64;
    }
    args->ref_rets[0] = ctx->alloc_host_view(ctx->runtime, dtype, 3, dims, &out);
    if (!args->ref_rets[0] || !out.is_writable || out.byte_length != in.byte_length)
      return;
    if (!fault) {
      for (size_t i = 0; i < words; ++i) {
        if (width == 4)
          ((uint32_t *)out.data)[i] = ((const uint32_t *)in.data)[i] + 1;
        else
          ((uint64_t *)out.data)[i] = ((const uint64_t *)in.data)[i] + 1;
      }
    }
  }
  status->code = HEFRA_STATUS_OK;
}

static const HefraRefTypeId view = HEFRA_REF_HOST_VIEW;
#ifdef TEST_REGISTERED
/* Only built into the independent registration harness; a normal author
 * image exports just the query below. Nothing is registered by constructors. */
typedef const char *(*RegisterFn)(const char *, HefraHostFn, const HefraHostFnSignature *, void *);
EXPORT const char *test_register(RegisterFn reg, const char *symbol, int wrong_signature) {
  HefraHostFnSignature sig = {(uint32_t)wrong_signature, 1, &view, 0, 1, &view};
  return reg(symbol, run, &sig, NULL);
}
#else
#ifndef EXPORT_DTYPE
#define EXPORT_DTYPE HEFRA_DTYPE_U64
#endif
static const HefraHostExport entry = {
    .entry_name = "run", .fn = run, .signature = {0, 1, &view, 0, 1, &view}, .dtype = EXPORT_DTYPE};
static const HefraHostExportTable table = {
    .abi_version = HEFRA_HOST_CALL_ABI_VERSION, .struct_size = sizeof(table), .export_count = 1, .exports = &entry};
EXPORT const HefraHostExportTable *hefra_host_executable_query_v1(void) { return &table; }
#endif
