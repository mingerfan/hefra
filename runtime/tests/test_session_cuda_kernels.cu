#include <stdint.h>

extern "C" __global__ void hefra_test_init_persistent(uint64_t *persistent, uint64_t count, uint64_t seed) {
  uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) persistent[i] = seed + i * 7;
}
extern "C" __global__ void hefra_test_add_persistent_and_param(const uint64_t *in_a, const uint64_t *persistent,
                                                              const uint64_t *param, uint64_t *out, uint64_t count) {
  uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) out[i] = in_a[i] + persistent[i] + param[i];
}
// dispatch_range only accepts zero-constant sites. Feed the result of the
// first add into the second add; lengths cover exactly the scheduled threads.
extern "C" __global__ void hefra_test_copy_result(const uint64_t *in, uint64_t *out) {
  uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  out[i] = in[i];
}
