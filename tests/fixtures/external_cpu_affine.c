/* A private test DSO. Both builds export the same ordinal and entry name;
 * only the image bytes distinguish their semantics. Inputs in the test are
 * small residues, so the affine maps need no modulus constants. */
#include "hefra_rt/bundle.h"
#ifdef TEST_GATE_FD
#include <unistd.h>
#endif

static int32_t run(const HefraCpuDispatchState *ds, const HefraCpuWorkgroupState *wg) {
  if (ds->binding_count != 2 || ds->constant_count || wg->local_scratch_bytes ||
      ds->workgroup_count[1] != 1 || ds->workgroup_count[2] != 1 ||
      ds->binding_lengths[0] != ds->binding_lengths[1] || ds->binding_lengths[0] % sizeof(uint64_t))
    return HEFRA_STATUS_INVALID_ARGUMENT;
#ifdef TEST_GATE_FD
  /* Leave the queue worker pending before touching the arena. */
  char token;
  if (write(TEST_GATE_FD, "Q", 1) != 1 || read(TEST_GATE_FD, &token, 1) != 1 || token != 'G')
    return HEFRA_STATUS_DEVICE_ERROR;
#endif
  const uint64_t *input = ds->binding_ptrs[0];
  uint64_t *output = ds->binding_ptrs[1];
  for (size_t i = wg->workgroup_id[0]; i < ds->binding_lengths[0] / sizeof(uint64_t); i += ds->workgroup_count[0])
    output[i] = MULTIPLIER * input[i] + ADDEND;
  return HEFRA_STATUS_OK;
}

#ifndef INPUT_ACCESS
#define INPUT_ACCESS HEFRA_BINDING_RO
#endif
static const uint8_t binding_access[] = {INPUT_ACCESS, HEFRA_BINDING_RW};
static const uint8_t formats[] = {HEFRA_FORMAT_CANONICAL_U64_LE, HEFRA_FORMAT_CANONICAL_U64_LE};
static const uint32_t alignment[] = {8, 8};
static const HefraCpuKernelMeta kernel = {
    .entry_name = "run", .fn = run, .binding_count = 2, .binding_access = binding_access,
    .binding_format = formats, .binding_min_align = alignment, .expected_block_dim = {1, 1, 1}};
#if defined(__x86_64__)
#define CPU_BASELINE HEFRA_CPU_BASELINE_X86_64
#elif defined(__aarch64__)
#define CPU_BASELINE HEFRA_CPU_BASELINE_AARCH64
#else
#error "unsupported CPU target"
#endif
static const HefraCpuExportTable table = {HEFRA_DISPATCH_ABI_VERSION, sizeof(table), CPU_BASELINE, 1, 0, &kernel};

__attribute__((visibility("default"))) const HefraCpuExportTable *hefra_cpu_executable_query_v1(void) {
  return &table;
}
