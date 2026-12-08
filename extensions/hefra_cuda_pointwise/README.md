# PolyScaleAdd

For canonical u64 inputs `a,b < q` and `2 < q < 2^60`, this device-only
extension computes `(a[i] * scale + b[i]) % q` without overflowing a word.
The schema-v1 sidecar declares three non-aliasing buffers (RO, RO, RW), then
three u64 constants (`count`, `scale`, `modulus`), in six packed 8-byte slots.
Launch `ceil(count/256)` one-dimensional blocks of 256 threads.

With the `aot-cuda` LLVM profile initialized and `nvcc` on PATH, build offline:

```sh
HEFRA_PROFILE=aot-cuda HEFRA_CUDA_ARCH=80 uv run --locked hefra --build-only --extensions extensions/hefra_cuda_pointwise
```

The audited `PolyScaleAdd.cu.cubin` and `PolyScaleAdd.meta.json` are staged
under `hefra/ext/hefra_cuda_pointwise/_kernels/sm_80/`. The default profile
builds neither artifact and needs no CUDA toolkit. To run the GPU regression,
set `HEFRA_TEST_CUDA_EXT=1` and point `HEFRA_RUNTIME_LIB` to the separate
CUDA-enabled runtime (not the CPU-only runtime shipped with Python).
