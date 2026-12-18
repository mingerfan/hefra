#include "coordinates.h"

namespace poseidon_bridge {
namespace {
// Both transforms use bit-reversed odd evaluation points. If psi_P = psi_H^a,
// P[j] equals H[rev((a * (2*rev(j)+1) mod 2N) / 2)]. No arithmetic on CT words.
__global__ void permute(uint32_t *dst, const uint32_t *src, uint64_t dst_stride, uint64_t src_stride,
                        unsigned log_n, const uint32_t *powers, bool to_poseidon) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned limb = blockIdx.y, component = blockIdx.z;
    const unsigned odd = 2 * (__brev(j) >> (32 - log_n)) + 1;
    const unsigned k = __brev((odd * powers[limb]) >> 1) >> (32 - log_n);
    dst[component * dst_stride + (limb << log_n) + (to_poseidon ? j : k)] =
        src[component * src_stride + (limb << log_n) + (to_poseidon ? k : j)];
}
} // namespace

cudaError_t convert(uint32_t *dst, const uint32_t *src, uint64_t dst_stride, uint64_t src_stride,
                    unsigned log_n, unsigned limbs, const uint32_t *root_powers,
                    bool to_poseidon, cudaStream_t stream, unsigned components) {
    permute<<<dim3((1u << log_n) / 256, limbs, components), 256, 0, stream>>>(
        dst, src, dst_stride, src_stride, log_n, root_powers, to_poseidon);
    return cudaGetLastError();
}
} // namespace poseidon_bridge
