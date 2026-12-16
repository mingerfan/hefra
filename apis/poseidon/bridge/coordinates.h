#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

namespace poseidon_bridge {
// Permute one full C2 or C3. Strides are in words.
cudaError_t convert(uint32_t *dst, const uint32_t *src, uint64_t dst_stride, uint64_t src_stride,
                    unsigned log_n, unsigned limbs, const uint32_t *root_powers,
                    bool to_poseidon, cudaStream_t stream, unsigned components = 2);
}
