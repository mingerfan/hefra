/* Synchronous Route B author image. Stage by logical limb so port strides,
 * offsets, empty ranks and the order of physical GPUs need not agree. */
#include <hefra/ExtFunc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef USE_CUDA
#include <cuda.h>
#endif

#if BITS == 32
typedef uint32_t Word;
#define DTYPE HEFRA_DTYPE_U32
#elif BITS == 64
typedef uint64_t Word;
#define DTYPE HEFRA_DTYPE_U64
#else
#error "BITS must be 32 or 64"
#endif

enum { N = 8, LIMBS = 3, COMPONENTS = 2 };
typedef Word Ciphertext[COMPONENTS][LIMBS][N];

static int same_type(const HefraBufferPort *p, const HefraBufferPort *x) {
  if (p->ncomp != COMPONENTS || p->basis_count != LIMBS || !p->basis || !p->moduli ||
      p->scale_bits != x->scale_bits)
    return 0;
  for (unsigned j = 0; j < LIMBS; ++j) {
    uint64_t q = p->moduli[j];
    if (p->basis[j] != x->basis[j] || q != x->moduli[j] || q <= 2 ||
        q >= (UINT64_C(1) << (BITS == 32 ? 32 : 60)))
      return 0;
  }
  return 1;
}

static int copy_shard(const HefraBufferShard *s, Ciphertext host, int write) {
  const uint64_t row = N * sizeof(Word);
  const uint64_t comp = s->component_stride_bytes, limb = s->limb_stride_bytes;
  /* Bound both stride products before computing a byte offset. */
  if (limb < row || comp < row || s->span_bytes < row || comp > s->span_bytes - row ||
      s->limb_count - 1 > (comp - row) / limb ||
      s->limb_count - 1 > (s->span_bytes - comp - row) / limb)
    return 0;
#ifdef USE_CUDA
  CUcontext popped;
  CUdevice device;
  if (s->device_kind != HEFRA_BUFFER_CUDA || !s->context || cuCtxPushCurrent((CUcontext)s->context))
    return 0;
  int ok = !cuCtxGetDevice(&device) && device == s->device_ordinal;
#else
  int ok = s->device_kind == HEFRA_BUFFER_CPU && !s->context && s->device_ordinal == -1;
#endif
  for (unsigned c = 0; ok && c < COMPONENTS; ++c) {
    for (unsigned i = 0; ok && i < s->limb_count; ++i) {
      Word *words = host[c][s->limb_indices[i]];
      uint64_t off = c * comp + i * limb;
#ifdef USE_CUDA
      CUdeviceptr ptr = (CUdeviceptr)(uintptr_t)s->data + off;
      ok = !(write ? cuMemcpyHtoD(ptr, words, row) : cuMemcpyDtoH(words, ptr, row));
#else
      unsigned char *ptr = (unsigned char *)s->data + off;
      if (write)
        memcpy(ptr, words, row);
      else
        memcpy(words, ptr, row);
#endif
    }
  }
#ifdef USE_CUDA
  /* DtoH is synchronous. Pageable HtoD may only have reached staging memory;
   * finish even a partial batch, then restore the caller's current context. */
  if (write && cuStreamSynchronize(NULL))
    ok = 0;
  if (cuCtxPopCurrent(&popped) || popped != s->context)
    ok = 0;
#endif
  return ok;
}

static int transfer(const HefraBufferCallContextV3 *ctx, const HefraVmRef *list,
                    unsigned port, int write, Ciphertext host) {
  unsigned seen = 0;
  for (uint32_t r = 0; r < ctx->rank_count; ++r) {
    HefraBufferShard s;
    if (!ctx->get_shard(&ctx->base, list, port, r, &s) ||
        s.is_writable != (unsigned)write || s.limb_count > LIMBS)
      return 0;
    if (!s.limb_count) {
      if (s.data || s.buffer || s.span_bytes)
        return 0;
      continue;
    }
    if (!s.buffer || !s.data || !s.limb_indices || ctx->base.ref_type_of(s.buffer) != HEFRA_REF_BUFFER)
      return 0;
    for (unsigned i = 0; i < s.limb_count; ++i) {
      unsigned j = s.limb_indices[i];
      if (j >= LIMBS || (seen & (1u << j)))
        return 0;
      seen |= 1u << j;
    }
    if (!copy_shard(&s, host, write))
      return 0;
  }
  return seen == (1u << LIMBS) - 1;
}

static void run(const HefraHostCallContext *base, const HefraHostCallArgs *args,
                void *unused, HefraStatus *status) {
  (void)unused;
  *status = (HefraStatus){HEFRA_STATUS_INVALID_ARGUMENT, "invalid butterfly ABI or ports"};
  if (!base || base->abi_version != HEFRA_BUFFER_CALL_ABI_VERSION_V3 ||
      base->struct_size != sizeof(HefraBufferCallContextV3) || !base->ref_type_of ||
      !args || args->num_i64_args || args->num_i64_rets || args->num_ref_rets ||
      args->num_ref_args != 2 || !args->ref_args)
    return;
  const HefraBufferCallContextV3 *ctx = (const HefraBufferCallContextV3 *)base;
  if (ctx->input_count != 2 || ctx->output_count != 2 || !ctx->inputs || !ctx->outputs ||
      ctx->ring_degree != N || ctx->dtype != DTYPE || !ctx->rank_count || !ctx->get_shard ||
      !ctx->params || ctx->params_size != sizeof("{\"site\":0}") - 1 ||
      (strcmp(ctx->params, "{\"site\":0}") && strcmp(ctx->params, "{\"site\":1}")))
    return;
  for (unsigned p = 0; p < 2; ++p)
    if (!args->ref_args[p] || base->ref_type_of(args->ref_args[p]) != HEFRA_REF_LIST ||
        !same_type(&ctx->inputs[p], ctx->inputs) || !same_type(&ctx->outputs[p], ctx->inputs))
      return;

  /* Optional benchmark instrumentation: one record per actual callback. */
  const char *trace = getenv("HEFRA_BUTTERFLY_TRACE");
  if (trace) {
    FILE *f = fopen(trace, "a");
    if (!f)
      return;
    int result = fprintf(f, "%s\n", ctx->params);
    if (fclose(f) || result < 0)
      return;
  }

  Ciphertext a, b;  /* private staging; even a repeated input remains read-only */
  *status = (HefraStatus){HEFRA_STATUS_DEVICE_ERROR, "butterfly shard transfer failed"};
  if (!transfer(ctx, args->ref_args[0], 0, 0, a) || !transfer(ctx, args->ref_args[0], 1, 0, b))
    return;
  for (unsigned c = 0; c < COMPONENTS; ++c) {
    for (unsigned j = 0; j < LIMBS; ++j) {
      /* j is the GLOBAL position after staging, not an ID or a local row. */
      uint64_t q = ctx->inputs[0].moduli[j];
      for (unsigned k = 0; k < N; ++k) {
        uint64_t x = a[c][j][k], y = b[c][j][k];
        if (x >= q || y >= q) {
          *status = (HefraStatus){HEFRA_STATUS_INVALID_ARGUMENT, "noncanonical butterfly residue"};
          return;
        }
        a[c][j][k] = (x + y) % q;
        b[c][j][k] = (x + q - y) % q;
      }
    }
  }
  if (!transfer(ctx, args->ref_args[1], 0, 1, a) || !transfer(ctx, args->ref_args[1], 1, 1, b))
    return;
  if (getenv("HEFRA_BUTTERFLY_FAIL")) {
    *status = (HefraStatus){HEFRA_STATUS_INTERNAL, "injected butterfly failure after writes"};
    return;
  }
  *status = (HefraStatus){HEFRA_STATUS_OK, ""};
}

static const HefraRefTypeId lists[] = {HEFRA_REF_LIST, HEFRA_REF_LIST};
static const HefraHostExport entry = {"run", run, {0, 2, lists, 0, 0, NULL}, DTYPE, 0};
static const HefraHostExportTable table = {HEFRA_BUFFER_CALL_ABI_VERSION_V3, sizeof(table), 1, 0, &entry};

__attribute__((visibility("default")))
const HefraHostExportTable *hefra_host_executable_query_v3(void) { return &table; }
