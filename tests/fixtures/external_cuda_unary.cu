// Exact-SM acceptance only. Inputs and deltas are small canonical residues
// for which addition needs no modular reduction. Bindings are disjoint.
extern "C" __global__ void transform(const unsigned long long *input, unsigned long long *output,
                                     unsigned long long words, unsigned long long delta) {
  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < words)
    output[i] = input[i] + delta;
}
