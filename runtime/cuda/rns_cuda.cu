#include <cuda.h>
#include <cuda_runtime.h>
#define HEFRA_RNS_IMPLEMENTATION
#define HEFRA_RNS_CERTIFY
#include "hefra_rt/rns_kernels.h"
#include "rns_u32.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <new>
#include <type_traits>
#include <vector>

namespace rns = hefra_rns_detail;

namespace {
using u32 = uint32_t;
using u64 = uint64_t;
using u128 = unsigned __int128;
namespace fft = hefra_cert::fft;
using fft::Complex;
constexpr unsigned threads = 256;
constexpr unsigned max_log_n = 16; // NTT tile limit
unsigned blocks(unsigned n) { return (n + threads - 1) / threads; }

void check(cudaError_t e) {
  if (e == cudaErrorMemoryAllocation)
    throw HEFRA_STATUS_OUT_OF_MEMORY;
  if (e == cudaErrorLaunchOutOfResources)
    throw HEFRA_STATUS_UNSUPPORTED;
  if (e != cudaSuccess)
    throw HEFRA_STATUS_DEVICE_ERROR;
}
void require(bool ok) {
  if (!ok)
    throw HEFRA_STATUS_INVALID_ARGUMENT;
}

template <class F> int boundary(F f) {
  try {
    f();
    return HEFRA_STATUS_OK;
  } catch (HefraStatusCode e) {
    return e;
  } catch (const std::bad_alloc &) {
    return HEFRA_STATUS_OUT_OF_MEMORY;
  } catch (...) {
    return HEFRA_STATUS_INTERNAL;
  }
}

struct DeviceScope {
  int old, device;
  explicit DeviceScope(int d) : device(d) {
    check(cudaGetDevice(&old));
    if (old != device)
      check(cudaSetDevice(device));
  }
  ~DeviceScope() {
    if (old != device)
      cudaSetDevice(old);
  }
};

// Single owner, always destroyed with its device current.
struct Buffer {
  rns::Counters &stats;
  void *p = nullptr;
  size_t bytes = 0;
  explicit Buffer(rns::Counters &stats) : stats(stats) {}
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  ~Buffer() {
    if (p) {
      std::lock_guard<std::mutex> lock(stats.mutex);
      if (cudaFree(p) == cudaSuccess)
        stats.value.live_device_bytes -= bytes;
    }
  }
  template <class T> T *as() const { return static_cast<T *>(p); }
  template <class T> T *alloc(size_t count) {
    if (count > SIZE_MAX / sizeof(T))
      throw HEFRA_STATUS_OUT_OF_MEMORY;
    bytes = count * sizeof(T);
    // Serialize allocation/free accounting (not kernel execution) so peak
    // also captures the true combined lifetimes of calls on other streams.
    std::lock_guard<std::mutex> lock(stats.mutex);
    check(cudaMalloc(&p, bytes));
    auto &v = stats.value;
    v.live_device_bytes += bytes;
    v.peak_device_bytes = std::max(v.peak_device_bytes, v.live_device_bytes);
    return as<T>();
  }
  template <class T> void upload(const std::vector<T> &v) {
    alloc<T>(v.size());
    check(cudaMemcpy(p, v.data(), bytes, cudaMemcpyHostToDevice));
    stats.copy_bytes(bytes, true);
  }
};

template <class T> struct Mod {
  T q, neg_inv, r2, inv_n;
};
template <class T> struct BaseChange {
  T radix, inverse;
}; // both in Montgomery form

template <class T> __device__ __forceinline__ T add(T a, T b, T q) {
  T s = a + b;
  return (s < a || s >= q) ? s - q : s;
}
template <class T> __device__ __forceinline__ T sub(T a, T b, T q) { return a < b ? a - b + q : a - b; }
__device__ __forceinline__ u64 hi(u64 a, u64 b) { return __umul64hi(a, b); }

// REDC(ab) = (ab + kq)/R, k = low(ab)*(-q^-1) mod R. Low halves
// cancel; their carry is 1 iff low(ab) != 0. No floating quotient or
// truncated product: in particular a 60x60 product retains all 120 bits.
template <class T> __device__ __forceinline__ T mont(T a, T b, Mod<T> m) {
  T lo = a * b, h = hi(a, b);
  T v = hi(T(lo * m.neg_inv), m.q) + T(lo != 0);
  T r = h + v;
  return (r < h || r >= m.q) ? r - m.q : r;
}
// Unlike AOT images, this binary accepts arbitrary mixtures of u32 primes.
template <> __device__ __forceinline__ u32 mont(u32 a, u32 b, Mod<u32> m) {
  return hefra_u32::mont<32>(a, b, m.q, m.neg_inv);
}
template <class T> __device__ __forceinline__ T reduce(T x, T q) { return x < q ? x : x % q; }
template <class T> using Product = std::conditional_t<sizeof(T) == 4, u64, u128>;
template <class T> T power(T x, u64 e, T q) {
  T y = 1;
  while (e) {
    if (e & 1)
      y = Product<T>(y) * x % q;
    x = Product<T>(x) * x % q;
    e >>= 1;
  }
  return y;
}
unsigned bit_reverse(unsigned i, unsigned bits) {
  unsigned r = 0;
  while (bits--) {
    r = 2 * r + (i & 1);
    i >>= 1;
  }
  return r;
}
} // namespace

struct HefraCudaRnsContext {
  int device;
  CUcontext owner;
  u32 n, limbs, format, log_n;
  mutable rns::Counters counters; // outlives every Buffer, including on failed create
  Buffer mods{counters}, fwd{counters}, inv{counters}, base{counters}, roots{counters}, slots{counters};
};

namespace {
CUcontext current_context() {
  CUcontext context = nullptr;
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS)
    throw HEFRA_STATUS_DEVICE_ERROR;
  return context;
}

bool accessible(const HefraCudaRnsContext &c, const void *p, size_t bytes, bool host) {
  cudaPointerAttributes attr{};
  const cudaError_t err = cudaPointerGetAttributes(&attr, p);
  if (err == cudaErrorInvalidValue) {
    cudaGetLastError(); // do not poison the next launch's error check
    return false;
  }
  check(err);
  if (host) // metadata: pageable or host-accessible pinned memory, not a device alias
    return attr.type == cudaMemoryTypeUnregistered || (attr.type == cudaMemoryTypeHost && attr.hostPointer == p);
  if (attr.type != cudaMemoryTypeDevice || attr.device != c.device)
    return false;
  const CUdeviceptr addr = reinterpret_cast<CUdeviceptr>(p);
  CUcontext owner = nullptr;
  CUresult rc = cuPointerGetAttribute(&owner, CU_POINTER_ATTRIBUTE_CONTEXT, addr);
  if (rc == CUDA_ERROR_INVALID_VALUE || rc == CUDA_ERROR_NOT_FOUND) return false;
  if (rc != CUDA_SUCCESS) throw HEFRA_STATUS_DEVICE_ERROR;
  if (owner != c.owner) return false;
  CUdeviceptr base = 0;
  size_t capacity = 0;
  rc = cuMemGetAddressRange(&base, &capacity, addr);
  if (rc == CUDA_ERROR_INVALID_VALUE || rc == CUDA_ERROR_NOT_FOUND) return false;
  if (rc != CUDA_SUCCESS) throw HEFRA_STATUS_DEVICE_ERROR;
  return base <= addr && addr - base < capacity && bytes <= capacity - (addr - base);
}

template <class T> void init_tables(HefraCudaRnsContext &c, const HefraRnsContext *cpu) {
  const u32 n = c.n, l = c.limbs;
  const u64 *qs = hefra_rns_primes(cpu);
  const u64 *fw = hefra_rns_twiddles(cpu, 0);
  const u64 *iv = hefra_rns_twiddles(cpu, 1);
  require(qs && fw && iv);
  std::vector<Mod<T>> mods(l);
  std::vector<T> f(size_t(n) * l), v(f.size());
  std::vector<BaseChange<T>> base(size_t(l) * l);
  for (unsigned i = 0; i < l; ++i) {
    T q = qs[i];
    require(q == qs[i] && q > 2 && (q & 1)); // no narrowing of the verified CPU basis
    const u64 r = (Product<T>(1) << (8 * sizeof(T))) % q;
    auto to_mont = [=](u64 x) { return T(Product<T>(x) * r % q); };
    T inv_q = 1;
    for (unsigned bits = 1; bits < 8 * sizeof(T); bits *= 2)
      inv_q *= T(2 - q * inv_q);
    mods[i] = {q, T(0 - inv_q), to_mont(r), to_mont(power<T>(n, q - 2, q))};
    for (unsigned j = 0; j < n; ++j) {
      size_t k = size_t(i) * n + j;
      f[k] = to_mont(fw[k]);
      v[k] = to_mont(iv[k]);
    }
    for (unsigned j = 0; j < l; ++j) {
      u64 b = qs[j] % q;
      base[size_t(i) * l + j] = {to_mont(b), to_mont(power<T>(b, q - 2, q))};
    }
  }
  c.mods.upload(mods);
  c.fwd.upload(f);
  c.inv.upload(v);
  c.base.upload(base);
}

void init_embedding(HefraCudaRnsContext &c) {
  std::vector<Complex> root(c.n);
  fft::build_roots(root.data(), c.n);
  // For g=5^i mod 2N, k=(g-1)/2. A normalized DFT of the completed
  // slots (at k and N-1-k), followed by exp(-i*pi*j/N), has real part
  // (2/N) * sum_i Re[(re_i+i*im_i) * exp(-i*pi*j*g/N)] at index j.
  std::vector<u32> slot(c.n / 2);
  for (u32 i = 0, g = 1; i < c.n / 2; ++i, g = (5 * g) & (2 * c.n - 1))
    slot[i] = bit_reverse(g >> 1, c.log_n);
  c.roots.upload(root);
  c.slots.upload(slot);
}

// Tile shape: consecutive columns from each of `rows` rows in the limb.
// Low stages transform contiguous independent 512-word tiles. High stages
// transform sets of interleaved columns; adjacent lanes still load/store
// adjacent coefficients. No global transposition or per-stage kernel launch.
// Process at most 1024 words per block (8 KiB for u64), keeping enough
// independent blocks even on short bases. All dimensions are powers of two.
template <class T, bool inverse, bool columns>
__global__ void ntt_tile(const T *in, T *out, const T *tw, const Mod<T> *mods, u32 n, u32 row_bits,
                         u32 col_bits, u32 stride_bits, bool normalize) {
  extern __shared__ __align__(8) unsigned char storage[];
  T *tile = reinterpret_cast<T *>(storage);
  const u32 tile_size = 1u << (row_bits + col_bits), col_mask = (1u << col_bits) - 1;
  const u32 first = blockIdx.x << (columns ? col_bits : row_bits);
  const size_t limb = size_t(blockIdx.y) * n;
  Mod<T> m = mods[blockIdx.y];
  for (u32 i = threadIdx.x; i < tile_size; i += blockDim.x) {
    u32 j = columns ? ((i >> col_bits) << stride_bits) + (i & col_mask) : i;
    tile[i] = in[limb + first + j];
  }
  __syncthreads();
  // Butterfly distance is 2^d rows. Each (group,half-row,col) names
  // a disjoint butterfly; (groups + global_group) selects psi^bitrev(...).
  for (u32 stage = 0; stage < row_bits; ++stage) {
    u32 d = inverse ? stage : row_bits - 1 - stage, shift = d + col_bits;
    u32 half = 1u << shift;
    u32 tw_start = (n + (columns ? 0 : first)) >> (d + stride_bits + 1);
    for (u32 b = threadIdx.x; b < tile_size / 2; b += blockDim.x) {
      u32 group = b >> shift, j = b + (group << shift);
      T w = tw[limb + tw_start + group];
      T u = tile[j], v = tile[j + half];
      if (inverse) {
        tile[j] = add(u, v, m.q);
        tile[j + half] = mont(sub(u, v, m.q), w, m);
      } else {
        v = mont(v, w, m);
        tile[j] = add(u, v, m.q);
        tile[j + half] = sub(u, v, m.q);
      }
    }
    __syncthreads();
  }
  for (u32 i = threadIdx.x; i < tile_size; i += blockDim.x) {
    u32 j = columns ? ((i >> col_bits) << stride_bits) + (i & col_mask) : i;
    T x = tile[i];
    out[limb + first + j] = inverse && normalize ? mont(x, m.inv_n, m) : x;
  }
}

template <class T, bool inverse> void ntt(const HefraCudaRnsContext &c, const T *in, T *out, cudaStream_t s) {
  const u32 low_bits = std::min(c.log_n, 9u), high_bits = c.log_n - low_bits;
  const u32 n = c.n, low = 1u << low_bits, high = 1u << high_bits;
  auto tw = (inverse ? c.inv : c.fwd).as<T>();
  auto mods = c.mods.as<Mod<T>>();
  auto contiguous = [&] {
    ntt_tile<T, inverse, false><<<dim3(high, c.limbs), std::min(threads, low / 2), low * sizeof(T), s>>>(
        in, out, tw, mods, n, low_bits, 0, 0, high == 1);
    check(cudaGetLastError());
    in = out;
  };
  auto strided = [&] {
    if (high == 1)
      return;
    u32 col_bits = std::min(5u, 10u - high_bits), words = high << col_bits;
    ntt_tile<T, inverse, true>
        <<<dim3(low >> col_bits, c.limbs), std::min(threads, words / 2), words * sizeof(T), s>>>(
            in, out, tw, mods, n, high_bits, col_bits, low_bits, true);
    check(cudaGetLastError());
    in = out;
  };
  if (inverse) {
    contiguous();
    strided();
  } else {
    strided();
    contiguous();
  }
}

// base[i,j].radix is q_j * R mod q_i. Keep the ordered suffix
// product in Montgomery form until the final canonical multiply.
template <class T>
__global__ void embed_p(const T *a, T *out, const Mod<T> *mods, const BaseChange<T> *base, u32 n, u32 cut) {
  const u32 i = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n) return;
  const size_t k = size_t(i) * n + j;
  if (i >= cut) {
    out[k] = 0;
    return;
  }
  const auto *row = base + size_t(i) * gridDim.y;
  T factor = row[cut].radix;
  for (u32 t = cut + 1; t < gridDim.y; ++t)
    factor = mont(factor, row[t].radix, mods[i]);
  out[k] = mont(a[k], factor, mods[i]);
}

template <class T>
__global__ void elementwise(HefraRnsCall call, const Mod<T> *mods, u32 n, u32 l, u32 bits) {
  u32 j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n)
    return;
  size_t row = size_t(blockIdx.y) * n, k = row + j;
  auto a = static_cast<const T *>(call.a), b = static_cast<const T *>(call.b);
  auto c = static_cast<const T *>(call.c);
  T *out = static_cast<T *>(call.out);
  Mod<T> m = mods[blockIdx.y];
  switch (call.op) {
  case HEFRA_RNS_ADD:
    out[k] = add(a[k], b[k], m.q);
    break;
  case HEFRA_RNS_SUB:
    out[k] = sub(a[k], b[k], m.q);
    break;
  case HEFRA_RNS_NEG:
    out[k] = sub(T(0), a[k], m.q);
    break;
  case HEFRA_RNS_MUL:
  case HEFRA_RNS_MADD: {
    T r = mont(mont(a[k], m.r2, m), b[k], m);
    out[k] = call.op == HEFRA_RNS_MUL ? r : add(r, c[k], m.q);
    break;
  }
  case HEFRA_RNS_KEY_SWITCH_INNER: {
    T x = 0, y = 0;
    for (u32 i = 0; i < call.count; ++i) {
      size_t t = k + size_t(i) * l * n;
      T d = mont(a[t], m.r2, m);
      x = add(x, mont(d, b[t], m), m.q);
      y = add(y, mont(d, c[t], m), m.q);
    }
    out[k] = x;
    static_cast<T *>(call.out1)[k] = y;
    break;
  }
  case HEFRA_RNS_AUTOMORPHISM_COEFF: {
    u32 e = (j * call.arg) & (2 * n - 1);
    out[row + (e & (n - 1))] = e < n ? a[k] : sub(T(0), a[k], m.q);
    break;
  }
  case HEFRA_RNS_AUTOMORPHISM_NTT: {
    u32 e = (2 * (__brev(j) >> (32 - bits)) + 1) * call.arg;
    u32 src = __brev((e & (2 * n - 1)) >> 1) >> (32 - bits);
    out[k] = a[row + src];
    break;
  }
  case HEFRA_RNS_MOD_REDUCE:
    out[k] = static_cast<const u64 *>(call.a)[k] % m.q;
    break;
  case HEFRA_RNS_COEFF_TO_NTT: {
    int64_t x = static_cast<const int64_t *>(call.a)[j];
    u64 mag = x < 0 ? u64(0) - u64(x) : u64(x); // includes INT64_MIN
    T r = mag % m.q;
    out[k] = x < 0 ? sub(T(0), r, m.q) : r;
    break;
  }
  }
}

// For down/rescale the source indices are the implicit contiguous suffix.
struct Selection {
  const u32 *indices;
  u32 first, count;
  __device__ u32 operator[](u32 i) const { return indices ? indices[i] : first + i; }
};
template <class T>
__global__ void garner(const T *in, T *digits, bool *negative, const Mod<T> *mods, const BaseChange<T> *base,
                       u32 n, u32 l, Selection src) {
  u32 j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n)
    return;
  bool neg = false;
  for (u32 i = 0; i < src.count; ++i) {
    u32 idx = src[i];
    Mod<T> m = mods[idx];
    T d = in[size_t(idx) * n + j];
    for (u32 t = 0; t < i; ++t) {
      T prev = reduce(digits[size_t(t) * n + j], m.q);
      d = mont(sub(d, prev, m.q), base[size_t(idx) * l + src[t]].inverse, m);
    }
    digits[size_t(i) * n + j] = d;
    // Digits of floor(product/2) are all (m_i-1)/2. The highest
    // differing digit wins; equality remains on the nonnegative side.
    if (d != m.q / 2)
      neg = d > m.q / 2;
  }
  negative[j] = neg;
}

template <class T>
__global__ void project(const T *in, T *out, const T *digits, const bool *negative, const Mod<T> *mods,
                        const BaseChange<T> *base, u32 n, u32 l, Selection src, bool divide) {
  u32 j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n)
    return;
  Mod<T> m = mods[blockIdx.y];
  size_t k = size_t(blockIdx.y) * n + j;
  // Horner with leading -1 instead of 0 subtracts the *whole* product.
  T x = negative[j] ? m.q - 1 : 0;
  for (u32 i = src.count; i-- > 0;) {
    T d = reduce(digits[size_t(i) * n + j], m.q);
    x = add(mont(x, base[size_t(blockIdx.y) * l + src[i]].radix, m), d, m.q);
  }
  if (divide) {
    x = sub(in[k], x, m.q);
    for (u32 i = 0; i < src.count; ++i)
      x = mont(x, base[size_t(blockIdx.y) * l + src[i]].inverse, m);
  }
  out[k] = x;
}

template <class T> void change_basis(const HefraCudaRnsContext &c, const HefraRnsCall &call, cudaStream_t s) {
  bool divide = call.op != HEFRA_RNS_MOD_UP;
  u32 count = divide ? (call.op == HEFRA_RNS_RESCALE_LAST ? 1u : call.arg) : call.count;
  require(count && (divide ? count < c.limbs : count <= c.limbs));
  Buffer indices(c.counters), digits(c.counters), sign(c.counters);
  Selection src{nullptr, c.limbs - count, count};
  if (!divide) {
    require(call.indices);
    std::vector<bool> used(c.limbs);
    for (u32 i = 0; i < count; ++i) {
      u32 j = call.indices[i];
      require(j < c.limbs && !used[j]);
      used[j] = true;
    }
    src.indices = indices.alloc<u32>(count);
    check(cudaMemcpyAsync(indices.p, call.indices, indices.bytes, cudaMemcpyHostToDevice, s));
    c.counters.copy_bytes(indices.bytes, true);
  }
  T *d = digits.alloc<T>(size_t(c.n) * count);
  bool *neg = sign.alloc<bool>(c.n);
  auto a = static_cast<const T *>(call.a);
  auto mods = c.mods.as<Mod<T>>();
  auto base = c.base.as<BaseChange<T>>();
  garner<<<blocks(c.n), threads, 0, s>>>(a, d, neg, mods, base, c.n, c.limbs, src);
  check(cudaGetLastError());
  project<<<dim3(blocks(c.n), divide ? c.limbs - count : c.limbs), threads, 0, s>>>(
      a, static_cast<T *>(call.out), d, neg, mods, base, c.n, c.limbs, src, divide);
  check(cudaGetLastError());
  check(cudaStreamSynchronize(s)); // before freeing scratch
}

struct CertState {
  u32 max_exp, pending, errors;
};
enum : u32 { invalid = 1, unsupported = 2, internal_error = 4 };
__global__ void scan_slots(const double *re, const double *im, CertState *state, u32 slots) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned e = i < slots ? hefra_cert::exponent(hefra_cert::bits(re[i])) : 0;
  if (im && i < slots)
    e = max(e, hefra_cert::exponent(hefra_cert::bits(im[i])));
  for (unsigned d = 16; d; d >>= 1)
    e = max(e, __shfl_down_sync(~0u, e, d));
  if ((threadIdx.x & 31u) == 0)
    atomicMax(&state->max_exp, e); // 2047 includes every infinity/NaN
}
__global__ void fill_slots(const double *re, const double *im, const u32 *slot, Complex *z,
                           const CertState *state, u32 n) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n / 2)
    return;
  int top = int(state->max_exp) - 1022;
  u32 j = slot[i];
  Complex v{fft::to_fixed(re[i], top), im ? fft::to_fixed(im[i], top) : 0};
  z[j] = v;
  z[n - 1 - j] = {v.x, -v.y};
}

__global__ void fft_stage(Complex *z, const Complex *roots, u32 n, u32 half) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n / 2)
    return;
  u32 t = i & (half - 1), j = 2 * (i - t) + t;
  fft::butterfly(z[j], z[j + half], roots[t * (n / half)]);
}
__global__ void round_coeffs(const Complex *z, const Complex *roots, int64_t *out, CertState *state,
                             u32 *pending, u32 n, u64 scale_bits) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  if (state->max_exp == 2047) {
    if (i == 0)
      atomicOr(&state->errors, invalid);
    return;
  }
  int status = fft::certify(z[i], roots[i], int(state->max_exp) - 1022, scale_bits, out + i);
  if (status == HEFRA_STATUS_INVALID_ARGUMENT)
    atomicOr(&state->errors, invalid);
  else if (status == HEFRA_STATUS_UNSUPPORTED)
    pending[atomicAdd(&state->pending, 1u)] = i;
}

__global__ void refine_coeffs(u32 n, const double *re, const double *im, double scale, int64_t *out,
                              CertState *state, const u32 *pending, u32 count) {
  u32 k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= count)
    return;
  u32 j = pending[k];
  int rc = hefra_cert::slow(n, j, re, im, scale, out + j);
  if (rc != HEFRA_STATUS_OK) {
    u32 error = rc == HEFRA_STATUS_INVALID_ARGUMENT ? invalid : internal_error;
    atomicOr(&state->errors, rc == HEFRA_STATUS_UNSUPPORTED ? unsupported : error);
  }
}

void check_cert(const CertState &state) {
  if (state.errors & invalid)
    throw HEFRA_STATUS_INVALID_ARGUMENT;
  if (state.errors & unsupported)
    throw HEFRA_STATUS_UNSUPPORTED;
  if (state.errors)
    throw HEFRA_STATUS_INTERNAL;
}

template <class T> void dispatch(const HefraCudaRnsContext &c, HefraRnsCall call, cudaStream_t s) {
  auto a = static_cast<const T *>(call.a);
  auto out = static_cast<T *>(call.out);
  auto pointwise = [&] {
    elementwise<<<dim3(blocks(c.n), c.limbs), threads, 0, s>>>(call, c.mods.as<Mod<T>>(), c.n, c.limbs,
                                                               c.log_n);
    check(cudaGetLastError());
  };
  switch (call.op) {
  case HEFRA_RNS_NTT:
    ntt<T, false>(c, a, out, s);
    break;
  case HEFRA_RNS_INTT:
    ntt<T, true>(c, a, out, s);
    break;
  case HEFRA_RNS_KEY_SWITCH_INNER:
    require(call.b && call.c && call.out1 && call.count &&
            call.count <= PTRDIFF_MAX / (size_t(c.n) * c.limbs * sizeof(T)));
    pointwise();
    break;
  case HEFRA_RNS_MADD:
  case HEFRA_RNS_ADD:
  case HEFRA_RNS_SUB:
  case HEFRA_RNS_MUL:
    require(call.b && (call.op != HEFRA_RNS_MADD || call.c));
    pointwise();
    break;
  case HEFRA_RNS_AUTOMORPHISM_COEFF:
  case HEFRA_RNS_AUTOMORPHISM_NTT:
    require(call.arg & 1);
    pointwise();
    break;
  case HEFRA_RNS_MOD_REDUCE:
  case HEFRA_RNS_NEG:
    pointwise();
    break;
  case HEFRA_RNS_EMBED_P:
    embed_p<<<dim3(blocks(c.n), c.limbs), threads, 0, s>>>(
        a, out, c.mods.as<Mod<T>>(), c.base.as<BaseChange<T>>(), c.n, c.limbs - call.arg);
    check(cudaGetLastError());
    break;
  case HEFRA_RNS_RESCALE_LAST:
  case HEFRA_RNS_MOD_DOWN:
  case HEFRA_RNS_MOD_UP:
    change_basis<T>(c, call, s);
    break;
  case HEFRA_RNS_COEFF_TO_NTT:
    pointwise();
    ntt<T, false>(c, out, out, s);
    break;
  case HEFRA_RNS_ONLINE_ENCODE: {
    u64 scale_bits = hefra_cert::bits(call.scale);
    require(hefra_cert::valid_scale(scale_bits));
    Buffer work(c.counters), coeffs(c.counters), flags(c.counters), indices(c.counters);
    Complex *z = work.alloc<Complex>(c.n);
    int64_t *coeff = call.out1 ? static_cast<int64_t *>(call.out1) : coeffs.alloc<int64_t>(c.n);
    const auto *re = static_cast<const double *>(call.a), *im = static_cast<const double *>(call.b);
    CertState *state = flags.alloc<CertState>(1);
    u32 *pending = indices.alloc<u32>(c.n);
    check(cudaMemsetAsync(state, 0, sizeof(CertState), s));
    scan_slots<<<blocks(c.n / 2), threads, 0, s>>>(re, im, state, c.n / 2);
    check(cudaGetLastError());
    fill_slots<<<blocks(c.n / 2), threads, 0, s>>>(re, im, c.slots.as<u32>(), z, state, c.n);
    check(cudaGetLastError());
    for (u32 half = 1; half < c.n; half *= 2) {
      fft_stage<<<blocks(c.n / 2), threads, 0, s>>>(z, c.roots.as<Complex>(), c.n, half);
      check(cudaGetLastError());
    }
    round_coeffs<<<blocks(c.n), threads, 0, s>>>(z, c.roots.as<Complex>(), coeff, state, pending, c.n,
                                                 scale_bits);
    check(cudaGetLastError());
    CertState host;
    auto fetch_state = [&] {
      check(cudaMemcpyAsync(&host, state, sizeof(host), cudaMemcpyDeviceToHost, s));
      c.counters.copy_bytes(sizeof(host), false);
      check(cudaStreamSynchronize(s));
      check_cert(host);
    };
    fetch_state(); // includes a finite check of *all* slots before the slow path
    if (host.pending) {
      refine_coeffs<<<blocks(host.pending), threads, 0, s>>>(c.n, re, im, call.scale, coeff, state, pending,
                                                            host.pending);
      check(cudaGetLastError());
      fetch_state();
    }
    call.op = HEFRA_RNS_COEFF_TO_NTT;
    call.a = coeff;
    pointwise();
    ntt<T, false>(c, out, out, s);
    check(cudaStreamSynchronize(s));
    break;
  }
  default:
    throw HEFRA_STATUS_INVALID_ARGUMENT;
  }
}
} // namespace

extern "C" int hefra_rns_cuda_create(const HefraRnsContext *cpu, int device, HefraCudaRnsContext **out) {
  return boundary([&] {
    require(rns::valid_host_object(out));
    *out = nullptr;
    require(cpu && device >= 0);
    DeviceScope guard(device);
    // Do not silently run a compatible lower-minor SASS image. This library
    // is built with real architectures only; the HAL applies the same exact
    // target rule when loading an external CUBIN.
    int major, minor;
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    cudaFuncAttributes image{};
    auto attr = cudaFuncGetAttributes(&image, scan_slots);
    if (attr == cudaErrorNoKernelImageForDevice || attr == cudaErrorInvalidDeviceFunction)
      throw HEFRA_STATUS_UNSUPPORTED;
    check(attr);
    if (image.binaryVersion != 10 * major + minor) throw HEFRA_STATUS_UNSUPPORTED;
    std::unique_ptr<HefraCudaRnsContext> c(new HefraCudaRnsContext{});
    c->device = device;
    c->n = hefra_rns_degree(cpu);
    c->limbs = hefra_rns_limbs(cpu);
    c->format = hefra_rns_format(cpu);
    require(c->n >= 2 && !(c->n & (c->n - 1)) && c->limbs);
    if (c->n > (1u << max_log_n) || c->limbs > 65535)
      throw HEFRA_STATUS_UNSUPPORTED;
    for (u32 i = c->n; i > 1; i >>= 1)
      ++c->log_n;
    if (c->format == HEFRA_FORMAT_CANONICAL_U32_LE)
      init_tables<u32>(*c, cpu);
    else if (c->format == HEFRA_FORMAT_CANONICAL_U64_LE)
      init_tables<u64>(*c, cpu);
    else
      throw HEFRA_STATUS_INVALID_ARGUMENT;
    init_embedding(*c);
    check(cudaStreamSynchronize(nullptr));
    c->owner = current_context();
    require(c->owner);
    *out = c.release();
  });
}
extern "C" void hefra_rns_cuda_destroy(HefraCudaRnsContext *c) {
  if (c)
    (void)boundary([&] {
      DeviceScope guard(c->device);
      delete c;
    });
}
extern "C" int hefra_rns_cuda_metrics(const HefraCudaRnsContext *c, HefraRnsMetrics *out) {
  return boundary([&] {
    require(c && rns::valid_host_object(out));
    c->counters.snapshot(out);
  });
}
extern "C" int hefra_rns_cuda(HefraCudaRnsContext *c, const HefraRnsCall *call, void *stream) {
  const auto start = rns::Clock::now();
  const int rc = boundary([&] {
    require(c && rns::valid_host_object(call));
    DeviceScope guard(c->device);
    if (!current_context()) // new host thread, runtime primary context not yet current
      check(cudaSetDevice(c->device));
    require(current_context() == c->owner);
    auto s = static_cast<cudaStream_t>(stream);
    if (s) {
      CUcontext owner = nullptr;
      require(cuStreamGetCtx(s, &owner) == CUDA_SUCCESS && owner == c->owner);
    }
    try {
      require(accessible(*c, call, sizeof(*call), true) && call->abi_version == HEFRA_DISPATCH_ABI_VERSION &&
              call->struct_size >= sizeof(*call) &&
              rns::valid_operands(*call, c->n, c->limbs, c->format, [&](const void *p, size_t bytes, bool host) {
                return accessible(*c, p, bytes, host);
              }));
      if (c->format == HEFRA_FORMAT_CANONICAL_U32_LE)
        dispatch<u32>(*c, *call, s);
      else
        dispatch<u64>(*c, *call, s);
    } catch (...) {
      check(cudaStreamSynchronize(s));
      throw;
    }
    check(cudaStreamSynchronize(s));
  });
  if (rc == HEFRA_STATUS_OK)
    c->counters.success(start);
  return rc;
}
