/* S2c static CUDA dispatch ABI (planner contract, v1).
 *
 * Names below are literal with `hefra_` prepended; append `_u32` or `_u64`
 * except for the explicitly unsuffixed entries. (pointers ; u64 constants)
 * lists ALL slots in launch order. Each pointer is one 8-byte device address,
 * already advanced to the beginning of its HDS1 span. No device pointers in
 * descriptors. At most four u64 constants. Blocks are ALWAYS (256,1,1), grid.z=1. Default grid is
 * (ceil(N/256), L, 1), L = number of OUTPUT limbs. Shared bytes always zero
 * except NTT. T = canonical word (4/8 bytes), N = 2^k, 1<=k<=16, and
 * 1<=L<=65535. The basis primes are distinct, 1 mod 2N, and <2^32 (u32)
 * or <2^60 (u64). AOT may specialize the entire u32 image to a verified
 * 30- or 31-bit Q||P bound. Arrays are tightly packed, LE, limb-major; a polynomial
 * span is (#rows)*N*sizeof(T) bytes. Source/EVK spans cover every referenced
 * row; all extents, indices and constants must be proved by the trusted planner.
 * Sidecar specifies exact access, formats, alignments and permitted aliases.
 * Tables, indices and CRT scratch are raw_bytes, not canonical residues.
 *
 * Persistent initialization (init_only, ordered before consumers):
 *   init_mod(M ; N,q)                 grid(1,1), writes ONE Mod=4*T:
 *     [q, -q^-1 mod R, R^2 mod q, R*N^-1 mod q], R=2^wordbits.
 *   init_twiddles(M,F,I ; N,psi)      grid(ceil(N/256),1), F,I each N*T,
 *     psi=root(N,q) per _native_math.py; pow(psi,+/-bitrev_k(j))*R mod q.
 *   init_pairs(M,Ms,P ; D)            grid(1,L); writes Pair=2*T P[L][D].
 *     For q=M[l].q, radix_q=Ms[t].q, P[l][t] holds (radix_q mod q)*R
 *     and inverse(radix_q mod q)*R mod q (both 0 if equal); 1<=D<=64.
 *   init_indices(X ; run0,run1,run2,run3) UNSUFFIXED grid(ceil(count/256),1);
 *     each run packs (length << 32) | first_value. Concatenate runs in order
 *     into count=sum(lengths) u32s. Unused trailing runs have length zero.
 *   init_encode_roots(Root ; N)       UNSUFFIXED grid(ceil(N/256),1);
 *     N complex Q112 fixed-point roots (2 signed i128 each, align 16).
 *   init_slot_map(Map ; N)            UNSUFFIXED grid(ceil((N/2)/256),1);
 *     N/2 u32 destinations of the real slots in bit-reversed FFT storage.
 * Bind output subspans to assemble ordered arrays of records as needed. M[l]
 * always corresponds to the prime of row l. No full NTT/CRT tables in HVM.
 *
 *   poly_{add,sub,mul}(A,B,M,O ; N); poly_madd(A,B,C,M,O ; N) = A*B+C;
 *   poly_mac{4,8}(A0,B0,...,Ak-1,Bk-1,C,M,O ; N,acc) = sum(Ai*Bi) +
 *     (acc ? C : 0). Bind A0 again for unused C. No output aliases.
 *   poly_neg(A,M,O ; N); copy(A,M,O ; N); pt_unpack(A,M,O ; N).
 *   ct_pack(A,B[,C],M,O ; N); ct_unpack(A,M,O0,O1[,O2] ; N). The 3-part
 *     entries have suffix 3 before _u32/_u64. Layout [component][limb][j].
 *   drop_limbs(A,X,M,O ; N)           X[L] u32: source row for output l.
 *   automorphism_{coeff,ntt}(A,M,O ; N,g)   g odd modulo 2N (not inverse).
 *   mod_reduce{32,64}(A,M,O ; N)      raw unsigned accumulator [L][N]
 *     of stated INPUT width; entry suffix still names output width.
 *   coeff_to_ntt(C,M,O ; N)           signed i64 C[N] -> canonical COEFF.
 *     Must follow with forward NTT (coeff_to_ntt is the conversion stage).
 *
 *   {ntt,intt}_{rows,cols}(A,Tw,M,O ; N)   Tw[L][N]=F or I. Let a=min(k,9),
 *     b=k-a, c=min(5,10-b). rows: grid=(2^b,L), shared=(2^a)*sizeof(T).
 *     cols (only if b>0): grid=(2^(a-c),L), shared=(2^(b+c))*sizeof(T).
 *     Forward order: cols then rows. Inverse: rows then cols. Skip cols
 *     when b==0. Each pass supports exact in-place; inverse normalizes once.
 *
 * Centered CRT, two ordered calls, 1<=D<=64 selected distinct source rows in
 * digit-partition order (ModUp) or removed source order (Down/Rescale).
 *   garner(A,X,Ms,Ps,W ; N,D)         grid(ceil(N/256),1), X[D] u32 source
 *     row indices, Ms[D] in selected order, Ps[D][D] where Ps[i][t] is
 *     the ordered radix pair for Ms[i],Ms[t]; W raw T[D+1][N], last row sign 0/1.
 *   embed_p(A,M,P,O ; N,D)           A[L-D][N], M[L], P[L-D][D] pairs
 *     with trailing D primes. Multiply prefix by their product, zero tail.
 *   mod_up(W,M,P,O ; N,D)             P[L][D]: radix pairs for M[l],Ms[t].
 *   {mod_down,rescale_last,rescale_basis}(A,Xkeep,W,M,P,O ; N,D)
 *   mod_down_add(A,Xkeep,W,M,P,B,Down,O ; N,D)  write Down=mod_down and
 *     O=Down+B (canonical B[L][N]); preserve both logical results.
 *     Xkeep[L] u32 maps destination rows to source rows; rescale_last D=1.
 *   ntt_crt_center(U,M,C ; N,p)       D=1: project centered U[1][N] mod p
 *     onto M[L] as C[L][N]. For D>1 use garner and mod_up instead.
 *   ntt_crt_correct(K,R,M,P,O ; N,D)  K,R,O are NTT polynomials [L][N].
 *   ntt_crt_correct_add(K,R,M,P,Z,O ; N,D)  additionally add NTT Z[L][N].
 *     R=NTT(C); divide K-R by each radix via P[L][D]. Only O is written.
 *   key_switch_inner(digit,EVK,X,M,Bout,Aout ; N,full_limbs,original_digit,acc)
 *   key_switch_inner_d{2,3,4}(d0,...,d{D-1},EVK,X,M,Bout,Aout ; N,full_limbs,packed,acc)
 *     One call per ordered chunk, acc=0 first, 1 thereafter (RW accumulators).
 *     packed holds D little-endian 16-bit digit positions in the mounted EVK,
 *     canonical [digit][full_limbs][2][N] in b,a order. X[L] u32 maps the
 *     projected output rows to columns of that same EVK.
 *
 * OnlineEncode of compact real slots, ZERO extended to N/2, exact binary64
 * scale bits, single certified nearest-even rounding. UNSUFFIXED phases:
 *   raw_prepare(raw,pad,top ; N,slots)  grid(1,1), raw=f64[slots], pad=f64[N/2],
 *     top=raw u32[1] (max biased exponent). 1<=slots<=N/2. pad is workspace.
 *   raw_embed(pad,top,Map,Z ; N)            grid(ceil((N/2)/256),1), Z=32*N bytes
 *     align 16. pow5 slot order incl. conjugates; bit-reversed FFT input.
 *   raw_fft(Root,Z ; N,half)            grid(ceil((N/2)/256),1), Z is RW;
 *     half=1,2,...,N/2 in successive launches. Root from init_encode_roots.
 *   online_encode(Z,Root,pad,top,C ; N,scale_bits) grid(ceil(N/256),1);
 *     C=i64[N]. Follow with coeff_to_ntt then forward NTT. Invalid inputs,
 *     unrepresentable or uncertified coefficients fail the launch (trap),
 *     never silently produce approximate residues. No host roundtrips.
 */

/* Offline build / audit (sm=70 or 80):
 *   nvcc --cubin -O3 -arch=sm_$sm rns_dispatch_kernels.cu -o kernels.cubin
 * Audit the result with the sibling rns_dispatch_kernels.meta.json. Tested
 * with stock Linux x86_64 nvcc 11.8.89 and 12.9.86 for both real SMs.
 *
 * Known toolkit incompatibility: 12.2.91/.128/.140 ptxas writes sh_link=5
 * in .nv.info.<entry> while .symtab is section 3. audit_cuda_cubin correctly
 * rejects this. Even a single entry with no helpers exhibits it; inlining,
 * -lineinfo, -G and separate device linking did not fix the links on .140.
 * Build offline with 11.8 instead, or (tested on both SMs) compile 12.2 PTX
 * and assemble with a separate 12.9 ptxas before the same unmodified audit:
 *   nvcc-12.2 --ptx -O3 -arch=compute_$sm rns_dispatch_kernels.cu -o kernels.ptx
 *   ptxas-12.9 -O3 -arch=sm_$sm kernels.ptx -o kernels.cubin
 * This is a toolchain choice, not a fix for standalone 12.2 cubin generation.
 */
#include <cuda_runtime.h>
#define HEFRA_RNS_CERTIFY
#include "../include/hefra_rt/rns_kernels.h"
#include "rns_u32.h"

#ifndef HEFRA_U32_BITS
#define HEFRA_U32_BITS 32
#endif
static_assert(HEFRA_U32_BITS >= 30 && HEFRA_U32_BITS <= 32, "invalid u32 profile");

namespace {
using u32 = uint32_t;
using u64 = uint64_t;
using R = const void *;
using W = void *;
#define DEVICE __device__ __forceinline__
#define ENTRY extern "C" __global__ __launch_bounds__(256)

template <class T> DEVICE const T *ro(R p) { return static_cast<const T *>(p); }
template <class T> DEVICE T *rw(W p) { return static_cast<T *>(p); }
DEVICE u32 coord() { return blockIdx.x * blockDim.x + threadIdx.x; }
DEVICE u32 log2n(u32 n) { return 31 - __clz(n); }
DEVICE u32 reverse(u32 j, u32 bits) { return __brev(j) >> (32 - bits); }
DEVICE void require(bool ok) { if (!ok) asm volatile("trap;"); }

template <class T> struct Mod { T q, neg_inv, r2, inv_n; };
template <class T> struct Pair { T radix, inverse; };
static_assert(sizeof(Mod<u64>) == 32 && sizeof(Mod<u32>) == 16 &&
              sizeof(Pair<u64>) == 16 && sizeof(Pair<u32>) == 8, "persistent record layout");

template <class T> DEVICE T add(T a, T b, T q) {
  T s = a + b;
  return ((sizeof(T) == 4 && HEFRA_U32_BITS == 32 && s < a) || s >= q) ? s - q : s;
}
template <class T> DEVICE T sub(T a, T b, T q) { return a < b ? a - b + q : a - b; }
// For u64 the verified q < 2^60 leaves room for the high-half sum.
DEVICE u64 mont(u64 a, u64 b, Mod<u64> m) {
  u64 lo = a * b, k = lo * m.neg_inv;
  u64 r = __umul64hi(a, b) + __umul64hi(k, m.q) + (lo != 0);
  return r >= m.q ? r - m.q : r;
}
DEVICE u32 mont(u32 a, u32 b, Mod<u32> m) {
  return hefra_u32::mont<HEFRA_U32_BITS>(a, b, m.q, m.neg_inv);
}
template <class T> DEVICE T pow_mont(T x, u64 e, Mod<T> m) {
  T y = mont(T(1), m.r2, m);
  while (e) {
    if (e & 1) y = mont(y, x, m);
    x = mont(x, x, m);
    e >>= 1;
  }
  return y;
}
template <class T> DEVICE T canonical(R p, u64 k, T q) {
  T x = ro<T>(p)[k];
  require(x < q);
  return x;
}
template <class T> DEVICE void init_mod(W out, u64 n, u64 modulus) {
  if (threadIdx.x) return;
  require(modulus < (u64(1) << (sizeof(T) == 4 ? HEFRA_U32_BITS : 60)));
  T q = T(modulus), inv = 1, r2 = 1;
  for (unsigned i = 1; i < sizeof(T)*8; i *= 2) inv *= T(2 - q*inv);
  for (unsigned i = 0; i < sizeof(T)*16; ++i) r2 = add(r2, r2, q);
  Mod<T> m = {q, T(0 - inv), r2, 0};
  m.inv_n = pow_mont(mont(T(n), r2, m), q-2, m);
  *rw<Mod<T>>(out) = m;
}
template <class T> DEVICE void init_twiddles(R mods, W f, W iv, u32 n, T psi) {
  u32 j = coord();
  if (j >= n) return;
  Mod<T> m = *ro<Mod<T>>(mods);
  u32 exp = reverse(j, log2n(n));
  T root = mont(psi, m.r2, m);
  rw<T>(f)[j] = pow_mont(root, exp, m);
  rw<T>(iv)[j] = pow_mont(root, (2*n-exp) & (2*n-1), m);
}
template <class T> DEVICE void init_pairs(R mods, R radices, W out, u64 count) {
  u32 t = threadIdx.x, l = blockIdx.y;
  if (t >= count) return;
  Mod<T> m = ro<Mod<T>>(mods)[l];
  T radix = mont(T(ro<Mod<T>>(radices)[t].q % m.q), m.r2, m);
  rw<Pair<T>>(out)[l*count+t] = {radix, pow_mont(radix, m.q-2, m)};
}

template <class T> DEVICE void embed_p(R a, R mods, R pairs, W out, u64 n, u64 d) {
  const u32 i = blockIdx.y, j = coord();
  if (j >= n) return;
  require(d && d < gridDim.y);
  const u64 k = i*n + j;
  if (i >= gridDim.y - d) {
    rw<T>(out)[k] = 0;
    return;
  }
  const Mod<T> m = ro<Mod<T>>(mods)[i];
  const auto *row = ro<Pair<T>>(pairs) + i*d;
  T factor = row[0].radix;
  for (u64 t = 1; t < d; ++t) factor = mont(factor, row[t].radix, m);
  rw<T>(out)[k] = mont(canonical(a, k, m.q), factor, m);
}

template <class T> DEVICE T mul(T x, T y, Mod<T> m) {
  return mont(mont(x, m.r2, m), y, m);
}

enum class Op { copy, neg, add, sub, mul, madd };
template <class T, Op op> DEVICE void arithmetic(R a, R b, R c, R mods, W out, u64 n) {
  u32 j = coord();
  if (j >= n) return;
  u64 k = blockIdx.y*n + j;
  Mod<T> m = ro<Mod<T>>(mods)[blockIdx.y];
  T x = canonical(a, k, m.q), y = b ? canonical(b, k, m.q) : 0;
  switch (op) {
  case Op::copy: break;
  case Op::neg: x = sub(T(0), x, m.q); break;
  case Op::add: x = add(x, y, m.q); break;
  case Op::sub: x = sub(x, y, m.q); break;
  case Op::mul: case Op::madd:
    x = mul(x, y, m);
    if (op == Op::madd) x = add(x, canonical(c, k, m.q), m.q);
    break;
  }
  rw<T>(out)[k] = x;
}
template <class T, int K>
DEVICE void poly_mac(const R *pairs, R c, R mods, W out, u64 n, bool accumulate) {
  u32 j = coord();
  if (j >= n) return;
  u64 k = blockIdx.y*n+j;
  Mod<T> m = ro<Mod<T>>(mods)[blockIdx.y];
  T sum = accumulate ? canonical(c, k, m.q) : 0;
  #pragma unroll
  for (int t = 0; t < K; ++t) {
    T prod = mul(canonical(pairs[2*t], k, m.q), canonical(pairs[2*t+1], k, m.q), m);
    sum = add(sum, prod, m.q);
  }
  rw<T>(out)[k] = sum;
}
template <class T> DEVICE void pack_ct(R a, R b, R c, R mods, W out, u64 n) {
  u32 j = coord();
  if (j >= n) return;
  T q = ro<Mod<T>>(mods)[blockIdx.y].q;
  u64 off = blockIdx.y*n+j, stride = gridDim.y*n;
  rw<T>(out)[off] = canonical(a,off,q);
  rw<T>(out)[stride+off] = canonical(b,off,q);
  if (c) rw<T>(out)[2*stride+off] = canonical(c,off,q);
}
template <class T> DEVICE void unpack_ct(R x, R mods, W a, W b, W c, u64 n) {
  u32 j = coord();
  if (j >= n) return;
  T q = ro<Mod<T>>(mods)[blockIdx.y].q;
  u64 off = blockIdx.y*n+j, stride = gridDim.y*n;
  rw<T>(a)[off] = canonical(x,off,q);
  rw<T>(b)[off] = canonical(x,stride+off,q);
  if (c) rw<T>(c)[off] = canonical(x,2*stride+off,q);
}
template <class T> DEVICE void drop(R a, R indices, R mods, W out, u64 n) {
  u32 j = coord(), l = blockIdx.y;
  if (j < n) rw<T>(out)[l*n+j] = canonical(a, ro<u32>(indices)[l]*n+j, ro<Mod<T>>(mods)[l].q);
}
template <class T, bool ntt> DEVICE void automorphism(R a, R mods, W out, u64 n, u32 g) {
  u32 j = coord();
  if (j >= n) return;
  T q = ro<Mod<T>>(mods)[blockIdx.y].q;
  u64 row = blockIdx.y*n;
  if (ntt) {
    u32 bits = log2n(n), e = ((2*reverse(j,bits)+1)*g) & (2*n-1);
    rw<T>(out)[row+j] = canonical(a, row+reverse(e/2,bits), q);
  } else {
    u32 e = (j*g) & (2*n-1);
    T x = canonical(a, row+j, q);
    rw<T>(out)[row+(e & (n-1))] = e < n ? x : sub(T(0),x,q);
  }
}
template <class T, class U> DEVICE void reduce(R a, R mods, W out, u64 n) {
  u32 j = coord();
  if (j < n) {
    u64 k = blockIdx.y*n+j;
    rw<T>(out)[k] = ro<U>(a)[k] % ro<Mod<T>>(mods)[blockIdx.y].q;
  }
}
template <class T> DEVICE void from_coeff(R coeff, R mods, W out, u64 n) {
  u32 j = coord();
  if (j >= n) return;
  int64_t x = ro<int64_t>(coeff)[j];
  T q = ro<Mod<T>>(mods)[blockIdx.y].q;
  u64 mag = x < 0 ? u64(0) - u64(x) : u64(x); // defined for INT64_MIN
  T r = mag % q;
  rw<T>(out)[blockIdx.y*n+j] = x < 0 ? sub(T(0),r,q) : r;
}

// Same disjoint butterfly tiles as rns_cuda.cu. A whole block loads before
// any store; columns select different coefficient lanes, so exact in-place
// is safe even between blocks. Only the two kernel launches synchronize
// across tiles. Neither the twiddle table nor scratch has a hidden offset.
template <class T, bool inverse, bool columns>
DEVICE void ntt_tile(R a, R tw, R mods, W out, u32 n) {
  extern __shared__ __align__(8) unsigned char storage[];
  T *tile = reinterpret_cast<T *>(storage);
  const u32 bits = log2n(n), low = min(bits, 9u), high = bits-low;
  const u32 rows = columns ? high : low, cols = columns ? min(5u, 10u-high) : 0;
  const u32 stride = columns ? low : 0, size = 1u << (rows+cols);
  const u32 first = blockIdx.x << (columns ? cols : rows), mask = (1u << cols)-1;
  const u64 limb = u64(blockIdx.y)*n;
  Mod<T> m = ro<Mod<T>>(mods)[blockIdx.y];
  for (u32 i = threadIdx.x; i < size; i += blockDim.x) {
    u32 j = ((i >> cols) << stride) + (i & mask);
    tile[i] = canonical(a, limb+first+j, m.q);
  }
  __syncthreads();
  for (u32 s = 0; s < rows; ++s) {
    u32 d = inverse ? s : rows-1-s, shift = d+cols, half = 1u << shift;
    u32 tw_start = (n + (columns ? 0 : first)) >> (d+stride+1);
    for (u32 b = threadIdx.x; b < size/2; b += blockDim.x) {
      u32 group = b >> shift, j = b + (group << shift);
      T w = ro<T>(tw)[limb+tw_start+group], u = tile[j], v = tile[j+half];
      if (sizeof(T) == 4 && HEFRA_U32_BITS == 30) {
        // Forward keeps both outputs below 4q. Inverse maintains [0,2q)
        // so its sum and biased difference are both below 4q. Twiddles
        // are always canonical, including across the two tile launches.
        const T twice = 2*m.q;
        if (inverse) {
          T sum = u + v;
          tile[j] = sum >= twice ? sum - twice : sum;
          tile[j+half] = hefra_u32::mont_lazy(u + twice - v, w, m.q, m.neg_inv);
        } else {
          if (u >= twice) u -= twice;
          v = hefra_u32::mont_lazy(v, w, m.q, m.neg_inv);
          tile[j] = u + v;
          tile[j+half] = u + twice - v;
        }
      } else if (inverse) {
        tile[j] = add(u, v, m.q);
        tile[j+half] = mont(sub(u, v, m.q), w, m);
      } else {
        v = mont(v, w, m);
        tile[j] = add(u, v, m.q);
        tile[j+half] = sub(u, v, m.q);
      }
    }
    __syncthreads();
  }
  for (u32 i = threadIdx.x; i < size; i += blockDim.x) {
    u32 j = ((i >> cols) << stride) + (i & mask);
    T x = tile[i];
    if (sizeof(T) == 4 && HEFRA_U32_BITS == 30) {
      if (!inverse && x >= 2*m.q) x -= 2*m.q;
      if (x >= m.q) x -= m.q;
    }
    rw<T>(out)[limb+first+j] = inverse && (columns || !high) ? mont(x,m.inv_n,m) : x;
  }
}

template <class T> DEVICE void garner(R a, R indices, R mods, R pairs, W work, u64 n, u64 count) {
  u32 j = coord();
  if (j >= n) return;
  const Pair<T> *base = ro<Pair<T>>(pairs);
  T digits[64]; // private mixed-radix expansion; planner proves 1 <= count <= 64
  T *projected_digits = rw<T>(work);
  bool neg = false;
  for (u64 i = 0; i < count; ++i) {
    Mod<T> m = ro<Mod<T>>(mods)[i];
    T d = canonical(a, ro<u32>(indices)[i]*n+j, m.q);
    for (u64 t = 0; t < i; ++t) {
      T prev = digits[t];
      if (prev >= m.q) prev %= m.q;
      d = mont(sub(d, prev, m.q), base[i*count+t].inverse, m);
    }
    digits[i] = d;
    projected_digits[i*n+j] = d;
    // Mixed-radix digits of floor(product/2) are (q_i-1)/2; the
    // highest differing digit decides, with equality non-negative.
    if (d != m.q/2) neg = d > m.q/2;
  }
  projected_digits[count*n+j] = neg;
}

template <class T, bool divide, bool plus>
DEVICE void project(R a, R keep, R work, R mods, R pairs, R b, W down, W out, u64 n, u64 count) {
  u32 j = coord(), l = blockIdx.y;
  if (j >= n) return;
  Mod<T> m = ro<Mod<T>>(mods)[l];
  const T *digits = ro<T>(work);
  const Pair<T> *p = ro<Pair<T>>(pairs) + l*count;
  T x = digits[count*n+j] ? m.q-1 : 0;
  for (u64 i = count; i-- > 0;) {
    T d = digits[i*n+j];
    if (d >= m.q) d %= m.q;
    x = add(mont(x, p[i].radix, m), d, m.q);
  }
  if (divide) {
    x = sub(canonical(a, ro<u32>(keep)[l]*n+j, m.q), x, m.q);
    for (u64 i = 0; i < count; ++i) x = mont(x, p[i].inverse, m);
  }
  u64 k = l*n+j;
  if (plus) {
    rw<T>(down)[k] = x;
    x = add(x, canonical(b, k, m.q), m.q);
  }
  rw<T>(out)[k] = x;
}

template <class T> DEVICE void ntt_crt_center(R u, R mods, W out, u64 n, T p) {
  u32 j = coord(), l = blockIdx.y;
  if (j >= n) return;
  T d = canonical(u, j, p), q = ro<Mod<T>>(mods)[l].q;
  // The half digit itself is positive. Reduce the magnitude before negating:
  // p can exceed q, including by more than a factor of two.
  bool neg = d > (p >> 1);
  T mag = neg ? p - d : d;
  T r = mag >= q ? mag % q : mag;
  rw<T>(out)[l*n+j] = neg && r ? q - r : r;
}

template <class T, bool plus>
DEVICE void ntt_crt_correct(R keep, R correction, R mods, R pairs, R z, W out, u64 n, u64 count) {
  u32 j = coord(), l = blockIdx.y;
  if (j >= n) return;
  u64 k = l*n+j;
  Mod<T> m = ro<Mod<T>>(mods)[l];
  const Pair<T> *p = ro<Pair<T>>(pairs) + l*count;
  T x = sub(canonical(keep, k, m.q), canonical(correction, k, m.q), m.q);
  for (u64 i = 0; i < count; ++i) x = mont(x, p[i].inverse, m);
  if (plus) x = add(x, canonical(z, k, m.q), m.q);
  rw<T>(out)[k] = x;
}

template <class T> DEVICE void key_switch(R digit, R evk, R indices, R mods, W b, W a,
                                           u64 n, u64 full_limbs, u64 orig, bool accumulate) {
  u32 j = coord(), l = blockIdx.y;
  if (j >= n) return;
  Mod<T> m = ro<Mod<T>>(mods)[l];
  u64 k = l*n+j, key = (orig*full_limbs+ro<u32>(indices)[l])*2*n+j;
  T d = mont(canonical(digit,k,m.q), m.r2, m);
  T u = mont(d, canonical(evk,key,m.q), m), v = mont(d, canonical(evk,key+n,m.q), m);
  if (accumulate) { u = add(u,rw<T>(b)[k],m.q); v = add(v,rw<T>(a)[k],m.q); }
  rw<T>(b)[k] = u;
  rw<T>(a)[k] = v;
}

template <class T, int D>
DEVICE void key_switch_multi(const R *digits, R evk, R indices, R mods, W b, W a,
                             u64 n, u64 full_limbs, u64 packed, bool accumulate) {
  u32 j = coord(), l = blockIdx.y;
  if (j >= n) return;
  Mod<T> m = ro<Mod<T>>(mods)[l];
  u64 k = l*n+j, idx = ro<u32>(indices)[l];
  T u = accumulate ? rw<T>(b)[k] : 0, v = accumulate ? rw<T>(a)[k] : 0;
  #pragma unroll
  for (int t = 0; t < D; ++t) {
    u64 orig = (packed >> (16*t)) & 0xffff;
    u64 key = (orig*full_limbs+idx)*2*n+j;
    T d = mont(canonical(digits[t], k, m.q), m.r2, m);
    u = add(u, mont(d, canonical(evk, key, m.q), m), m.q);
    v = add(v, mont(d, canonical(evk, key+n, m.q), m), m.q);
  }
  rw<T>(b)[k] = u;
  rw<T>(a)[k] = v;
}

namespace fft = hefra_cert::fft;
using fft::Complex;
static_assert(sizeof(Complex) == 32 && alignof(Complex) <= 16, "Q112 workspace layout");

// Device counterpart of fft::octant_root. Divide the nonnegative Taylor
// terms by a small integer in base 2^32 (no 128-bit division runtime).
DEVICE fft::I128 div_small(fft::U128 a, u32 d) {
  fft::U128 result = 0;
  u64 r = 0;
  for (int i = 3; i >= 0; --i) {
    r = (r << 32) | u32(a >> (32*i));
    result = (result << 32) | u32(r/d);
    r %= d;
  }
  return fft::I128(result);
}
DEVICE Complex encode_root(u32 i, u32 n) {
  using fft::I128;
  using fft::U128;
  u32 k = i <= n/2 ? i : n-i, bits = log2n(n);
  bool swap = k > n/4;
  if (swap) k = n/2-k;
  constexpr U128 pi = (U128(0x3243f6a8885a3ULL) << 64) | 0x08d313198a2e0370ULL;
  I128 x = I128((pi >> bits)*k + (((u64(pi) & (n-1))*k) >> bits));
  I128 xx = fft::mul(x,x), ct = fft::S, st = x, cs = ct, sn = st;
  for (int j = 1; j < 20; ++j) {
    ct = div_small(fft::mul(ct,xx), (2*j-1)*(2*j));
    st = div_small(fft::mul(st,xx), (2*j)*(2*j+1));
    cs += j & 1 ? -ct : ct;
    sn += j & 1 ? -st : st;
  }
  I128 real = swap ? sn : cs;
  return {i > n/2 ? -real : real, swap ? -cs : -sn};
}
} // namespace

ENTRY void hefra_init_indices(W index, u64 r0, u64 r1, u64 r2, u64 r3) {
  u32 j = coord(), offset = j;
  const u64 runs[] = {r0, r1, r2, r3};
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    u32 len = u32(runs[i] >> 32);
    if (offset < len) {
      rw<u32>(index)[j] = u32(runs[i]) + offset;
      return;
    }
    offset -= len;
  }
}
ENTRY void hefra_init_encode_roots(W root, u64 n) {
  u32 j = coord();
  if (j < n) rw<Complex>(root)[j] = encode_root(j,n);
}
ENTRY void hefra_raw_prepare(R raw, W pad, W top, u64 n, u64 slots) {
  __shared__ u32 warp_exp[8];
  u32 e = 0, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  for (u32 i = threadIdx.x; i < n/2; i += blockDim.x) {
    double v = i < slots ? ro<double>(raw)[i] : 0.0;
    rw<double>(pad)[i] = v;
    e = max(e, hefra_cert::exponent(hefra_cert::bits(v)));
  }
  for (int d = 16; d; d /= 2) e = max(e, __shfl_down_sync(~0u,e,d));
  if (!lane) warp_exp[warp] = e;
  __syncthreads();
  if (!threadIdx.x) {
    for (int i = 1; i < 8; ++i) e = max(e,warp_exp[i]);
    require(e != 2047);
    *rw<u32>(top) = e;
  }
}
ENTRY void hefra_init_slot_map(W map, u64 n) {
  u32 i = coord();
  if (i >= n/2) return;
  u32 g = 1, x = 5, mask = u32(2*n-1);
  for (u32 e = i; e; e >>= 1) {
    if (e & 1) g = (g*x) & mask;
    x = (x*x) & mask;
  }
  rw<u32>(map)[i] = reverse(g/2,log2n(n));
}
ENTRY void hefra_raw_embed(R pad, R top, R map, W z, u64 n) {
  u32 i = coord();
  if (i >= n/2) return;
  u32 j = ro<u32>(map)[i];
  Complex v{fft::to_fixed(ro<double>(pad)[i], int(*ro<u32>(top))-1022), 0};
  rw<Complex>(z)[j] = rw<Complex>(z)[n-1-j] = v;
}
ENTRY void hefra_raw_fft(R root, W z, u64 n, u64 half) {
  u32 i = coord();
  if (i >= n/2) return;
  u32 t = i & (half-1), j = 2*(i-t)+t;
  fft::butterfly(rw<Complex>(z)[j], rw<Complex>(z)[j+half], ro<Complex>(root)[t*(n/half)]);
}
ENTRY void hefra_online_encode(R z, R root, R pad, R top, W coeff, u64 n, u64 scale_bits) {
  u32 i = coord();
  if (i >= n) return;
  require(hefra_cert::valid_scale(scale_bits));
  int64_t *out = rw<int64_t>(coeff)+i;
  int rc = fft::certify(ro<Complex>(z)[i], ro<Complex>(root)[i],
                        int(*ro<u32>(top))-1022, scale_bits, out);
  if (rc == HEFRA_STATUS_UNSUPPORTED) {
    // Includes exact ties. Use padded slots (NOT the compact param span)
    // in the directed/cancellation-aware 128..4096-bit enclosure.
    rc = hefra_cert::slow(n, i, ro<double>(pad), nullptr, __longlong_as_double(scale_bits), out);
  }
  require(rc == HEFRA_STATUS_OK);
}

// Public ELF symbols: only per-word specialization is generated, never
// shape-/plan-dependent source. R/W are both native 8-byte pointer slots.
#define WORD_KERNEL(name, signature, ...) \
  ENTRY void hefra_##name##_u32 signature { using T = u32; __VA_ARGS__; } \
  ENTRY void hefra_##name##_u64 signature { using T = u64; __VA_ARGS__; }

WORD_KERNEL(init_mod, (W m, u64 n, u64 q), init_mod<T>(m,n,q))
WORD_KERNEL(init_twiddles, (R m, W f, W i, u64 n, u64 psi), init_twiddles<T>(m,f,i,n,psi))
WORD_KERNEL(init_pairs, (R m, R ms, W p, u64 d), init_pairs<T>(m,ms,p,d))

WORD_KERNEL(poly_add, (R a, R b, R m, W o, u64 n), arithmetic<T,Op::add>(a,b,nullptr,m,o,n))
WORD_KERNEL(poly_sub, (R a, R b, R m, W o, u64 n), arithmetic<T,Op::sub>(a,b,nullptr,m,o,n))
WORD_KERNEL(poly_mul, (R a, R b, R m, W o, u64 n), arithmetic<T,Op::mul>(a,b,nullptr,m,o,n))
WORD_KERNEL(poly_madd, (R a, R b, R c, R m, W o, u64 n), arithmetic<T,Op::madd>(a,b,c,m,o,n))
WORD_KERNEL(poly_mac4, (R a0, R b0, R a1, R b1, R a2, R b2, R a3, R b3, R c, R m, W o, u64 n, u64 acc),
            const R pairs[] = {a0,b0,a1,b1,a2,b2,a3,b3}; poly_mac<T,4>(pairs,c,m,o,n,acc != 0))
WORD_KERNEL(poly_mac8, (R a0, R b0, R a1, R b1, R a2, R b2, R a3, R b3,
                        R a4, R b4, R a5, R b5, R a6, R b6, R a7, R b7, R c, R m, W o, u64 n, u64 acc),
            const R pairs[] = {a0,b0,a1,b1,a2,b2,a3,b3,a4,b4,a5,b5,a6,b6,a7,b7};
            poly_mac<T,8>(pairs,c,m,o,n,acc != 0))
WORD_KERNEL(poly_neg, (R a, R m, W o, u64 n), arithmetic<T,Op::neg>(a,nullptr,nullptr,m,o,n))
WORD_KERNEL(copy, (R a, R m, W o, u64 n), arithmetic<T,Op::copy>(a,nullptr,nullptr,m,o,n))
WORD_KERNEL(ct_pack, (R a, R b, R m, W o, u64 n), pack_ct<T>(a,b,nullptr,m,o,n))
WORD_KERNEL(ct_pack3, (R a, R b, R c, R m, W o, u64 n), pack_ct<T>(a,b,c,m,o,n))
WORD_KERNEL(ct_unpack, (R x, R m, W a, W b, u64 n), unpack_ct<T>(x,m,a,b,nullptr,n))
WORD_KERNEL(ct_unpack3, (R x, R m, W a, W b, W c, u64 n), unpack_ct<T>(x,m,a,b,c,n))
WORD_KERNEL(pt_unpack, (R a, R m, W o, u64 n), arithmetic<T,Op::copy>(a,nullptr,nullptr,m,o,n))
WORD_KERNEL(drop_limbs, (R a, R x, R m, W o, u64 n), drop<T>(a,x,m,o,n))
WORD_KERNEL(automorphism_coeff, (R a, R m, W o, u64 n, u64 g), automorphism<T,false>(a,m,o,n,g))
WORD_KERNEL(automorphism_ntt, (R a, R m, W o, u64 n, u64 g), automorphism<T,true>(a,m,o,n,g))
WORD_KERNEL(mod_reduce32, (R a, R m, W o, u64 n), reduce<T,u32>(a,m,o,n))
WORD_KERNEL(mod_reduce64, (R a, R m, W o, u64 n), reduce<T,u64>(a,m,o,n))
WORD_KERNEL(coeff_to_ntt, (R c, R m, W o, u64 n), from_coeff<T>(c,m,o,n))

WORD_KERNEL(ntt_rows, (R a, R tw, R m, W o, u64 n), ntt_tile<T,false,false>(a,tw,m,o,n))
WORD_KERNEL(ntt_cols, (R a, R tw, R m, W o, u64 n), ntt_tile<T,false,true>(a,tw,m,o,n))
WORD_KERNEL(intt_rows, (R a, R tw, R m, W o, u64 n), ntt_tile<T,true,false>(a,tw,m,o,n))
WORD_KERNEL(intt_cols, (R a, R tw, R m, W o, u64 n), ntt_tile<T,true,true>(a,tw,m,o,n))

WORD_KERNEL(garner, (R a, R x, R m, R p, W w, u64 n, u64 d), garner<T>(a,x,m,p,w,n,d))
WORD_KERNEL(embed_p, (R a, R m, R p, W o, u64 n, u64 d), embed_p<T>(a,m,p,o,n,d))
WORD_KERNEL(mod_up, (R w, R m, R p, W o, u64 n, u64 d), project<T,false,false>(nullptr,nullptr,w,m,p,nullptr,nullptr,o,n,d))
#define DIVIDE_KERNEL(name) \
  WORD_KERNEL(name, (R a, R x, R w, R m, R p, W o, u64 n, u64 d), project<T,true,false>(a,x,w,m,p,nullptr,nullptr,o,n,d))
DIVIDE_KERNEL(mod_down)
DIVIDE_KERNEL(rescale_last)
DIVIDE_KERNEL(rescale_basis)
WORD_KERNEL(mod_down_add, (R a, R x, R w, R m, R p, R b, W down, W o, u64 n, u64 d),
            project<T,true,true>(a,x,w,m,p,b,down,o,n,d))
WORD_KERNEL(ntt_crt_center, (R u, R m, W c, u64 n, u64 p), ntt_crt_center<T>(u,m,c,n,T(p)))
WORD_KERNEL(ntt_crt_correct, (R k, R r, R m, R p, W o, u64 n, u64 d),
            ntt_crt_correct<T,false>(k,r,m,p,nullptr,o,n,d))
WORD_KERNEL(ntt_crt_correct_add, (R k, R r, R m, R p, R z, W o, u64 n, u64 d),
            ntt_crt_correct<T,true>(k,r,m,p,z,o,n,d))
WORD_KERNEL(key_switch_inner, (R d, R evk, R x, R m, W b, W a, u64 n, u64 full, u64 orig, u64 acc),
            key_switch<T>(d,evk,x,m,b,a,n,full,orig,acc != 0))

WORD_KERNEL(key_switch_inner_d2, (R d0, R d1, R evk, R x, R m, W b, W a, u64 n, u64 full, u64 packed, u64 acc),
            const R ds[] = {d0,d1}; key_switch_multi<T,2>(ds,evk,x,m,b,a,n,full,packed,acc != 0))
WORD_KERNEL(key_switch_inner_d3, (R d0, R d1, R d2, R evk, R x, R m, W b, W a, u64 n, u64 full, u64 packed, u64 acc),
            const R ds[] = {d0,d1,d2}; key_switch_multi<T,3>(ds,evk,x,m,b,a,n,full,packed,acc != 0))
WORD_KERNEL(key_switch_inner_d4, (R d0, R d1, R d2, R d3, R evk, R x, R m, W b, W a, u64 n, u64 full, u64 packed, u64 acc),
            const R ds[] = {d0,d1,d2,d3}; key_switch_multi<T,4>(ds,evk,x,m,b,a,n,full,packed,acc != 0))

#undef DIVIDE_KERNEL
#undef WORD_KERNEL
#undef ENTRY
#undef DEVICE

