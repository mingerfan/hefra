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
 *   basis_conv(A,X,Ms,Ps,M,P,O ; N,D,L) grid(ceil(N/256),1), 2<=D<=12.
 *     Same inputs and output as garner + mod_up, without the W span.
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
DEVICE u64 mont_lazy(u64 a, u64 b, Mod<u64> m) {
  u64 lo = a * b, k = lo * m.neg_inv;
  return __umul64hi(a, b) + __umul64hi(k, m.q) + (lo != 0);
}
DEVICE u64 mont(u64 a, u64 b, Mod<u64> m) {
  u64 r = mont_lazy(a, b, m);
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
// For u32, validate the whole lane once before storing either result.
// A trap after every load would serialize otherwise independent reads.
// All intervening arithmetic is unsigned and inputs never index memory.
template <class T> DEVICE T mac_input(R p, u64 k, T q) {
  if constexpr (sizeof(T) == 4) return ro<T>(p)[k];
  return canonical(p, k, q);
}

template <class T, int K>
DEVICE void poly_mac(const R *pairs, R c, R mods, W out, u64 n, bool accumulate) {
  u32 j = coord();
  if (j >= n) return;
  u64 k = blockIdx.y*n+j;
  Mod<T> m = ro<Mod<T>>(mods)[blockIdx.y];
  T sum = accumulate ? mac_input(c, k, m.q) : 0, largest = sum;
  #pragma unroll
  for (int t = 0; t < K; ++t) {
    T x = mac_input(pairs[2*t], k, m.q), y = mac_input(pairs[2*t+1], k, m.q);
    if constexpr (sizeof(T) == 4) largest = max(largest, max(x, y));
    sum = add(sum, mul(x, y, m), m.q);
  }
  if constexpr (sizeof(T) == 4) require(largest < m.q);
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

// A butterfly lane b owns the indices obtained by inserting a zero/one
// at bit s. At the short-stride endpoint s=cols the next bank cycle
// would collide. Fold it into that vacant bit, without padding. A 128B
// shared transaction spans 32 u32 lanes or 16 u64 lanes.
template <class T> DEVICE u32 bank(u32 i, u32 fold) {
  return i ^ ((i & (128/sizeof(T))) ? fold : 0);
}
DEVICE u32 lower(u32 b, u32 s) { return b + ((b >> s) << s); }

template <class T> struct Vector;
template <> struct Vector<u32> { using Type = uint4; };
template <> struct Vector<u64> { using Type = ulonglong2; };

template <class T, bool store, bool inverse>
DEVICE T boundary_word(T x, Mod<T> m, bool normalize) {
  if (!store) {
    require(x < m.q);
    return x;
  }
  if (sizeof(T) == 4 && HEFRA_U32_BITS == 30) {
    if (!inverse && x >= 2*m.q) x -= 2*m.q;
    if (x >= m.q) x -= m.q;
  }
  return inverse && normalize ? mont(x, m.inv_n, m) : x;
}

// Every column run has at least eight consecutive words. For rows the
// XOR is inside a vector; apply the same involution on load and store.
template <class T, bool store, bool inverse, bool columns>
DEVICE void tile_io(const T *src, T *dst, u32 size, u32 cols, u32 fold, Mod<T> m, bool normalize) {
  using V = typename Vector<T>::Type;
  constexpr u32 width = 16/sizeof(T);
  const u32 mask = (1u << cols)-1;
  const bool aligned = !((uintptr_t(src) | uintptr_t(dst)) & 15);
  const u32 end = aligned ? size & ~(width-1) : 0;
  #pragma unroll 1
  for (u32 i = threadIdx.x*width; i < end; i += 256*width) {
    const u32 j = columns ? ((i >> cols) << 9) + (i & mask) : i;
    const u32 k = columns ? bank<T>(i, fold) : i;
    V v = *reinterpret_cast<const V *>(src+(store ? k : j));
    if (!columns && (i & (128/sizeof(T)))) {
      T t = v.x; v.x = v.y; v.y = t;
      if constexpr (sizeof(T) == 4) { t = v.z; v.z = v.w; v.w = t; }
    }
    v.x = boundary_word<T,store,inverse>(v.x, m, normalize);
    v.y = boundary_word<T,store,inverse>(v.y, m, normalize);
    if constexpr (sizeof(T) == 4) {
      v.z = boundary_word<T,store,inverse>(v.z, m, normalize);
      v.w = boundary_word<T,store,inverse>(v.w, m, normalize);
    }
    *reinterpret_cast<V *>(dst+(store ? j : k)) = v;
  }
  // HCK guarantees only word alignment. Also covers N=2 with u32.
  #pragma unroll 1
  for (u32 i = end+threadIdx.x; i < size; i += 256) {
    const u32 j = columns ? ((i >> cols) << 9) + (i & mask) : i;
    const u32 k = bank<T>(i, fold);
    dst[store ? j : k] = boundary_word<T,store,inverse>(src[store ? k : j], m, normalize);
  }
}

DEVICE u32 mul_hi(u32 a, u32 b) { return __umulhi(a, b); }
DEVICE u64 mul_hi(u64 a, u64 b) { return __umul64hi(a, b); }

template <class T, bool shoup> DEVICE T tw_mul(T x, T w, T factor, Mod<T> m) {
  constexpr bool lazy = sizeof(T) == 4 && HEFRA_U32_BITS == 30;
  if (shoup) {
    // x < R implies 0 <= r < 2q. Never use this single-word subtraction
    // for full-range u32: the quotient may need a carry bit there.
    T r = x*w - mul_hi(x, factor)*m.q;
    return !lazy && r >= m.q ? r-m.q : r;
  }
  if (lazy) return hefra_u32::mont_lazy(x, w, m.q, m.neg_inv);
  return mont(x, w, m);
}

template <class T, bool inverse, bool shoup>
DEVICE void butterfly(T &u, T &v, T w, T factor, Mod<T> m) {
  if (sizeof(T) == 4 && HEFRA_U32_BITS == 30) {
    // Forward keeps both outputs below 4q; inverse maintains [0,2q).
    const T twice = 2*m.q;
    if (inverse) {
      T sum = u + v;
      v = tw_mul<T,shoup>(u + twice - v, w, factor, m);
      u = sum >= twice ? sum - twice : sum;
    } else {
      if (u >= twice) u -= twice;
      v = tw_mul<T,shoup>(v, w, factor, m);
      T sum = u + v;
      v = u + twice - v;
      u = sum;
    }
  } else if (inverse) {
    T sum = add(u, v, m.q);
    v = tw_mul<T,shoup>(sub(u, v, m.q), w, factor, m);
    u = sum;
  } else {
    v = tw_mul<T,shoup>(v, w, factor, m);
    T sum = add(u, v, m.q);
    v = sub(u, v, m.q);
    u = sum;
  }
}

// One warp owns a disjoint group of 64 words (or the whole smaller ring).
// Moving the omitted bit by one exchanges just one register per lane.
template <class T, bool inverse>
DEVICE void warp_layers(T *tile, const T *tw, Mod<T> m, u32 size, u32 cols, u32 fold, u32 base) {
  const u32 top = min(5u, log2n(size)-1), first = inverse ? cols : top, last = inverse ? top : cols;
  const u32 mask = size >= 64 ? ~0u : (1u << (size/2))-1;
  for (u32 b = threadIdx.x; b < size/2; b += 256) {
    u32 i = lower(b, first);
    T u = tile[bank<T>(i, fold)], v = tile[bank<T>(i+(1u << first), fold)];
    __syncwarp(mask); // finish all shared reads before changing ownership
    for (u32 s = first;; inverse ? ++s : --s) {
      T w = tw[(base >> (s+1)) + (b >> s)];
      butterfly<T,inverse,false>(u, v, w, 0, m);
      if (s == last) break;
      u32 step = 1u << (inverse ? s : s-1);
      T other = __shfl_xor_sync(mask, (b & step) ? u : v, step);
      if (b & step) u = other; else v = other;
    }
    i = lower(b, last);
    tile[bank<T>(i, fold)] = u;
    tile[bank<T>(i+(1u << last), fold)] = v;
  }
}

// Same disjoint rows/columns and dynamic shared extent as the original ABI.
// Load the entire tile before any global store, including exact in-place.
template <class T, bool inverse, bool columns, bool full>
DEVICE void ntt_tile_impl(R a, R tw, R mods, W out, u32 n) {
  extern __shared__ __align__(16) unsigned char storage[];
  T *tile = reinterpret_cast<T *>(storage);
  const u32 bits = log2n(n), low = min(bits, 9u), high = bits-low;
  const u32 cols = columns ? min(5u, 10u-high) : 0;
  const u32 depth = full ? (columns ? 10 : 9) : (columns ? high+cols : low);
  const u32 size = 1u << depth;
  const u32 first = blockIdx.x << (columns ? cols : low);
  const u32 fold = (1u << cols) < 128/sizeof(T) ? 1u << cols : 0;
  const u32 limb = blockIdx.y*n, base = columns ? size : n+first;
  const T *roots = ro<T>(tw)+limb;
  const Mod<T> m = ro<Mod<T>>(mods)[blockIdx.y];
  tile_io<T,false,inverse,columns>(ro<T>(a)+limb+first, tile, size, cols, fold, m, false);

  // Long strides use at most 15 distinct roots per tile. Cache this tree
  // prefix across lanes. For W=wR mod q != 0, f=W*(-1/q) mod R is exactly
  // floor(wR/q), and w=hi(f*q)+1. No second persistent Shoup table.
  constexpr bool shoup = sizeof(T) == 8 || HEFRA_U32_BITS < 32;
  const u32 node = (threadIdx.x & 31)+1;
  T root = 0, factor = 0;
  if (node < size/64) {
    root = roots[node + (((base >> depth)-1) << log2n(node))];
    if (shoup) {
      factor = root*m.neg_inv;
      root = mul_hi(factor, m.q)+1;
    }
  }
  __syncthreads();
  if (inverse) warp_layers<T,true>(tile, roots, m, size, cols, fold, base);
  for (u32 level = 6; level < depth; ++level) {
    if (inverse) __syncthreads();
    const u32 s = inverse ? level : depth+5-level, half = 1u << s;
    #pragma unroll 2
    for (u32 b = threadIdx.x; b < size/2; b += 256) {
      const u32 index = (size >> (s+1)) + (b >> s) - 1;
      const T w = __shfl_sync(~0u, root, index);
      const T f = shoup ? __shfl_sync(~0u, factor, index) : 0;
      const u32 i = bank<T>(lower(b, s), fold);
      T u = tile[i], v = tile[i+half];
      butterfly<T,inverse,shoup>(u, v, w, f, m);
      tile[i] = u;
      tile[i+half] = v;
    }
    if (!inverse) __syncthreads();
  }
  if (!inverse) warp_layers<T,false>(tile, roots, m, size, cols, fold, base);
  __syncthreads();
  tile_io<T,true,inverse,columns>(tile, rw<T>(out)+limb+first, size, cols, fold, m, columns || !high);
}

// Compile this variant only for 64K plans. Even an untaken runtime
// branch changes register allocation for the smaller generic transforms.
#if HEFRA_U32_BITS == 32 && defined(HEFRA_NTT_64K)
// For N=65536 each thread can take a row pair or two column pairs
// directly from global memory to registers. Only the transition between
// s=6 and s=5 crosses warps. Within a warp exchange one register per pair
// as in warp_layers, with a different lane permutation on each side.
DEVICE void ntt_exchange(uint2 &x, u32 step) {
  const bool high = threadIdx.x & step;
  const u32 peer = __shfl_xor_sync(~0u, high ? x.x : x.y, step);
  if (high) x.x = peer; else x.y = peer;
}

template <bool inverse, bool high, bool columns, int k = 0>
DEVICE void ntt_64k_layers(uint2 &x, uint2 &y, u32 index, const u32 *roots, Mod<u32> m) {
  // index is half the tile's twiddle base plus the butterfly lane. Fetch
  // later roots first, then perform butterflies as the template unwinds.
  // Scalar temporaries avoid a local-memory array on newer toolchains.
  constexpr int first = high ? 6 : (columns ? 3 : 0), last = high ? 8 : 5;
  constexpr int s = inverse ? last-k : first+k;
  const u32 wx = __ldg(roots+(index >> s));
  const u32 wy = columns ? __ldg(roots+((index+(high ? 256 : 16)) >> s)) : 0;
  if constexpr (k < last-first) {
    ntt_64k_layers<inverse,high,columns,k+1>(x, y, index, roots, m);
    constexpr int bit = inverse ? s-1 : s;
    if constexpr (columns && bit == 4) {
      // Between s=5 and s=4 both bits are local to the four registers.
      u32 tmp = x.y; x.y = y.x; y.x = tmp;
    } else {
      constexpr u32 step = 1u << (bit - (high ? 3 : 0));
      ntt_exchange(x, step);
      if (columns) ntt_exchange(y, step);
    }
  }
  butterfly<u32,inverse,false>(x.x, x.y, wx, 0, m);
  if (columns) butterfly<u32,inverse,false>(y.x, y.y, wy, 0, m);
}

// Fold logical bits 7,8 (and bit 6 for columns) into bank bits 3,4.
// Each side of the transpose now touches 32 distinct banks per warp;
// the XOR is an involution on the existing 512/1024 words, no padding.
template <bool columns> DEVICE u32 ntt_64k_bank(u32 i) {
  return i ^ ((i >> 4) & 24) ^ (columns ? (i >> 2) & 16 : 0);
}

DEVICE u32 ntt_64k_col(u32 i) { return (i >> 3)*512 + (i & 7); }

template <bool inverse, bool columns>
DEVICE void ntt_64k(R a, R tw, R mods, W out) {
  extern __shared__ __align__(16) unsigned char storage[];
  auto *tile = reinterpret_cast<u32 *>(storage);
  const u32 t = threadIdx.x, limb = blockIdx.y << 16;
  const u32 off = limb + (blockIdx.x << (columns ? 3 : 9));
  const u32 *src = ro<u32>(a)+off, *roots = ro<u32>(tw)+limb;
  u32 *dst = rw<u32>(out)+off;
  const Mod<u32> m = ro<Mod<u32>>(mods)[blockIdx.y];
  const u32 base = columns ? 512 : 32768 + (blockIdx.x << 8);

  // High: map lane bits 4,3 to butterfly bits 7,6, keeping eight
  // consecutive words. Low: use natural order, reserving bit 4 for the
  // second column pair. Column runs are 8 words at a pitch of 512.
  const u32 bh = (t & 7) | ((t & 24) << 3) | ((t >> 5) << 3);
  const u32 bl = columns ? lower(t, 4) : t;
  const u32 high = columns ? ntt_64k_col(bh) : bh;
  const u32 low = columns ? ntt_64k_col(lower(bl, 3)) : 2*t;
  const u32 i = lower(bh, 6), j = lower(bl, 5);
  const u32 hi = ntt_64k_bank<columns>(i), hi2 = ntt_64k_bank<columns>(i+64);
  const u32 lo = ntt_64k_bank<columns>(j), lo2 = ntt_64k_bank<columns>(j+16);
  constexpr u32 stride = columns ? 16384 : 256;
  uint2 x, y;
  if (!inverse) {
    x = {src[high], src[high+stride]};
    require(x.x < m.q && x.y < m.q);
    if (columns) {
      y = {src[high+2*stride], src[high+3*stride]};
      require(y.x < m.q && y.y < m.q);
      // s=9 pairs the two register groups before the s=8..6 layers.
      butterfly<u32,false,false>(x.x, y.x, __ldg(roots+1), 0, m);
      butterfly<u32,false,false>(x.y, y.y, __ldg(roots+1), 0, m);
    }
    ntt_64k_layers<false,true,columns>(x, y, base+bh, roots, m);
    tile[hi] = x.x; tile[hi2] = x.y;
    if (columns) { tile[hi+512] = y.x; tile[hi2+512] = y.y; }
  } else {
    if (columns) {
      x = {src[low], src[low+512]};
      y = {src[low+2048], src[low+2560]};
      require(y.x < m.q && y.y < m.q);
    } else {
      x = *reinterpret_cast<const uint2 *>(src+low);
    }
    require(x.x < m.q && x.y < m.q);
    ntt_64k_layers<true,false,columns>(x, y, base+bl, roots, m);
    tile[lo] = x.x; tile[lo+32] = x.y;
    if (columns) { tile[lo2] = y.x; tile[lo2+32] = y.y; }
  }
  __syncthreads(); // all input words read, including exact in-place
  if (!inverse) {
    x = {tile[lo], tile[lo+32]};
    if (columns) y = {tile[lo2], tile[lo2+32]};
    ntt_64k_layers<false,false,columns>(x, y, base+bl, roots, m);
    if (columns) {
      dst[low] = x.x; dst[low+512] = x.y;
      dst[low+2048] = y.x; dst[low+2560] = y.y;
    } else {
      *reinterpret_cast<uint2 *>(dst+low) = x;
    }
  } else {
    x = {tile[hi], tile[hi2]};
    if (columns) y = {tile[hi+512], tile[hi2+512]};
    ntt_64k_layers<true,true,columns>(x, y, base+bh, roots, m);
    if (columns) {
      butterfly<u32,true,false>(x.x, y.x, __ldg(roots+1), 0, m);
      butterfly<u32,true,false>(x.y, y.y, __ldg(roots+1), 0, m);
      x = {mont(x.x, m.inv_n, m), mont(x.y, m.inv_n, m)};
      dst[high+2*stride] = mont(y.x, m.inv_n, m);
      dst[high+3*stride] = mont(y.y, m.inv_n, m);
    }
    dst[high] = x.x; dst[high+stride] = x.y;
  }
}
#endif

// Constant tile extents let ptxas unroll the hot path and schedule the
// two independent column butterflies per thread together.
template <class T, bool inverse, bool columns>
DEVICE void ntt_tile(R a, R tw, R mods, W out, u32 n) {
#if HEFRA_U32_BITS == 32 && defined(HEFRA_NTT_64K)
  if constexpr (sizeof(T) == 4) {
    // Only the short-stride row endpoint uses a uint2 transfer. HCK
    // guarantees word alignment, so retain the scalar fallback there.
    if (n == 65536 && (columns || !(uintptr_t(inverse ? a : out) & 7))) {
      ntt_64k<inverse,columns>(a, tw, mods, out);
      return;
    }
  }
#endif
  if (n >= (columns ? 16384 : 512))
    ntt_tile_impl<T,inverse,columns,true>(a, tw, mods, out, n);
  else
    ntt_tile_impl<T,inverse,columns,false>(a, tw, mods, out, n);
}

// A mixed-radix digit can exceed the destination q many times. REDC still
// returns a canonical residue for *any* x < R times a multiplier < q:
// x*w < R*q. Apply it to the unsigned magnitude, then restore the sign.
template <class T> DEVICE T solve_digit(T x, T digit, T inverse, Mod<T> m) {
  T y = mont(x < digit ? digit-x : x-digit, inverse, m);
  return x < digit && y ? m.q-y : y;
}

// Keep a word, not a canonical residue, between Horner steps. For 30/60
// bits lazy REDC plus a source digit fits in a word. For 31 bits reduce
// the product once. For 32 bits a carry implies q <= product+digit < q+R,
// so a single wrapping subtraction restores the word bound.
template <class T> DEVICE T horner(T x, T digit, T radix, Mod<T> m) {
  if constexpr (sizeof(T) == 8) return mont_lazy(x, radix, m) + digit;
  if (HEFRA_U32_BITS == 30) return hefra_u32::mont_lazy(x, radix, m.q, m.neg_inv) + digit;
  T s = mont(x, radix, m) + digit;
  return HEFRA_U32_BITS == 32 && s < digit ? s-m.q : s;
}

// Reduce only the final word. Derive floor(R/q) from the existing Mod
// record (the Shoup identity with w=1). The quotient is at most one low.
template <class T> DEVICE T reduce_word(T x, Mod<T> m) {
  T mu = mont(T(1), m.r2, m)*m.neg_inv;
  T r = x - mul_hi(x, mu)*m.q;
  return r >= m.q ? r-m.q : r;
}

template <class T> DEVICE void garner(R a, R indices, R mods, R pairs, W work, u64 n, u64 count) {
  u32 j = coord();
  if (j >= n) return;
  const Pair<T> *base = ro<Pair<T>>(pairs);
  // The fallback already materializes every digit. Reuse this thread's
  // coalesced column instead of a second, dynamically indexed stack copy.
  T *projected_digits = rw<T>(work);
  bool neg = false;
  for (u64 i = 0; i < count; ++i) {
    Mod<T> m = ro<Mod<T>>(mods)[i];
    T d = canonical(a, ro<u32>(indices)[i]*n+j, m.q);
    for (u64 t = 0; t < i; ++t)
      d = solve_digit(d, projected_digits[t*n+j], base[i*count+t].inverse, m);
    projected_digits[i*n+j] = d;
    // Mixed-radix digits of floor(product/2) are (q_i-1)/2; the
    // highest differing digit decides, with equality non-negative.
    if (d != m.q/2) neg = d > m.q/2;
  }
  projected_digits[count*n+j] = neg;
}

constexpr int MAX_REG_GARNER = 12;

template <class T>
DEVICE void basis_conv_impl(R a, R indices, R src, R inverse, R dst, R pairs, W out,
                            u32 n, u32 count, u32 limbs) {
  const u32 j = coord();
  if (j >= n) return;
  require(count >= 2 && count <= MAX_REG_GARNER);
  // All digit subscripts are compile-time constants. Keep the triangular
  // solve outside the output loop, including the joint centering decision.
  T digits[MAX_REG_GARNER] = {};
  bool neg = false;
  for (u32 i = 0; i < count; ++i) {
    const Mod<T> m = ro<Mod<T>>(src)[i];
    T d = canonical(a, u64(ro<u32>(indices)[i])*n+j, m.q);
    #pragma unroll
    for (int t = 0; t < MAX_REG_GARNER; ++t) {
      if (t < i) {
        d = solve_digit(d, digits[t], ro<Pair<T>>(inverse)[i*count+t].inverse, m);
      } else if (i == t) {
        digits[t] = d;
      }
    }
    if (d != m.q/2) neg = d > m.q/2;
  }
  for (u32 l = 0; l < limbs; ++l) {
    const Mod<T> m = ro<Mod<T>>(dst)[l];
    const Pair<T> *row = ro<Pair<T>>(pairs) + l*count;
    T x = neg ? m.q-1 : 0;
    #pragma unroll
    for (int t = MAX_REG_GARNER-1; t >= 0; --t)
      if (t < count) x = horner(x, digits[t], row[t].radix, m);
    rw<T>(out)[l*n+j] = reduce_word(x, m);
  }
}

template <class T>
DEVICE void basis_conv(R a, R indices, R src, R inverse, R dst, R pairs, W out,
                       u32 n, u32 count, u32 limbs) {
#if __CUDA_ARCH__ == 700 && HEFRA_U32_BITS == 32
  // Keep the same checked solve and projection. A constant D removes the
  // per-digit predicates and fixes the row stride in each Horner loop.
  if constexpr (sizeof(T) == 4) {
    if (n == 65536 && count == 11 && limbs >= 24 && limbs <= 54)
      return basis_conv_impl<T>(a, indices, src, inverse, dst, pairs, out, n, 11, limbs);
  }
#endif
  basis_conv_impl<T>(a, indices, src, inverse, dst, pairs, out, n, count, limbs);
}

template <class T, bool divide, bool plus>
DEVICE void project(R a, R keep, R work, R mods, R pairs, R b, W down, W out, u64 n, u64 count) {
  u32 j = coord(), l = blockIdx.y;
  if (j >= n) return;
  Mod<T> m = ro<Mod<T>>(mods)[l];
  const T *digits = ro<T>(work);
  const Pair<T> *p = ro<Pair<T>>(pairs) + l*count;
  T x = digits[count*n+j] ? m.q-1 : 0;
  for (u64 i = count; i-- > 0;) x = horner(x, digits[i*n+j], p[i].radix, m);
  x = reduce_word(x, m);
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
  T largest = 0;
  #pragma unroll
  for (int t = 0; t < D; ++t) {
    u64 orig = (packed >> (16*t)) & 0xffff;
    u64 key = (orig*full_limbs+idx)*2*n+j;
    T x = mac_input(digits[t], k, m.q);
    T d = mont(x, m.r2, m);
    T y = mac_input(evk, key, m.q);
    u = add(u, mont(d, y, m), m.q);
    T z = mac_input(evk, key+n, m.q);
    v = add(v, mont(d, z, m), m.q);
    if constexpr (sizeof(T) == 4) largest = max(largest, max(x, max(y, z)));
  }
  if constexpr (sizeof(T) == 4) require(largest < m.q);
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

// hefra_cert::slow's private 4096-bit arrays would impose a stack frame
// even on the fast FFT path. Only real slots reach this entry. Use the
// same directed integer operations with one reusable workspace per warp,
// serializing only lanes whose fast certificate was inconclusive.
namespace cert {
using namespace hefra_cert::detail;
struct Workspace {
  Word lo[sum_words], hi[sum_words], weights[2][weight_words];
  Word l[trig_words], h[trig_words], trial[trig_words];
  // The radicand/remainder die before either multiplication or rounding.
  static_assert(2*trig_words >= sum_words+2, "certificate product extent");
  Word p[2*trig_words];
};

DEVICE void half_angle(Workspace &s, Word *x, int len, bool minus, bool up) {
  const int prec = 32*(len-1);
  Word *rad = s.p, *rem = s.p+trig_words;
  for (int i = 0; i < len; ++i) rad[i] = rem[i] = 0;
  rad[len-1] = 1;
  accumulate(rad, len, x, len, minus);
  for (int i = 0; i < len; ++i) x[i] = 0;
  for (int d = prec; d >= 0; --d) {
    int pos = 2*d-(prec-1), live = (prec-d+3)/32+1;
    Word pair = (bit(rad,len,pos+1) << 1) | bit(rad,len,pos);
    shift_in(rem, rem, live, 2, pair);
    shift_in(s.trial, x, live, 2, 1);
    bool take = compare(rem, s.trial, live) >= 0;
    if (take) accumulate(rem, live, s.trial, live, true);
    shift_in(x, x, live, 1, take);
  }
  if (up && used(rem, len)) {
    s.trial[0] = 1;
    accumulate(x, len, s.trial, 1, false);
  }
}

DEVICE void enclose(Workspace &s, Word n, Word m, Word odd, const double *re, int len) {
  const Word stride = max(1u, m/8), mask = 2*m-1;
  Word step = 5;
  for (Word i = 1; i < stride; i *= 2) step = step*step & mask;
  for (int i = 0; i < weight_words+len; ++i) s.lo[i] = s.hi[i] = 0;
  for (Word b = 0; b < stride; ++b, odd = 5*odd & mask) {
    for (int i = 0; i < weight_words; ++i) s.weights[0][i] = s.weights[1][i] = 0;
    bool sign;
    Word k = fold(odd, m, sign), t = odd;
    for (Word i = b; i < n/2; i += stride, t = t*step & mask) {
      Word bin = fold(t, m, sign) != k;
      add_slot(s.weights[bin], re[i], sign);
    }
    #pragma unroll 1
    for (int bin = 0; bin < (m == 4 ? 1 : 2); ++bin) {
      Word *w = s.weights[bin];
      bool neg = take_abs(w, weight_words);
      int nw = used(w, weight_words);
      if (!nw) continue;
      Word *l = s.l, *h = s.h;
      for (int i = 0; i < len; ++i) l[i] = h[i] = 0;
      for (Word d = 2; d != m; d *= 2) {
        fold(bin ? m/2-k : k, d, sign);
        half_angle(s, l, len, sign, sign);
        half_angle(s, h, len, sign, !sign);
        if (sign) { Word *tmp = l; l = h; h = tmp; }
      }
      product(s.p, w, nw, neg ? h : l, len);
      accumulate(s.lo, weight_words+len, s.p, nw+len, neg);
      product(s.p, w, nw, neg ? l : h, len);
      accumulate(s.hi, weight_words+len, s.p, nw+len, neg);
    }
  }
}

DEVICE int round(Workspace &s, Word *a, int len, Wide mant, int shift, int64_t &out) {
  bool neg = take_abs(a, len);
  int na = used(a, len);
  s.trial[0] = Word(mant);
  s.trial[1] = Word(mant >> 32);
  product(s.p, a, na, s.trial, 2);
  int np = used(s.p, na+2), top = np*32-1;
  while (top >= 0 && !bit(s.p, np, top)) --top;
  if (top >= shift+64) return neg ? -1 : 1;
  Wide q = 0;
  for (int i = top; i >= shift; --i) q = (q << 1) | bit(s.p, np, i);
  bool up = bit(s.p, np, shift-1) && ((q & 1) || any_below(s.p, np, shift-1));
  Wide limit = Wide(INT64_MAX)+neg;
  if (q > limit || (q == limit && up)) return neg ? -1 : 1;
  q += up;
  out = q == (Wide(1) << 63) ? INT64_MIN : neg ? -int64_t(q) : int64_t(q);
  return 0;
}

DEVICE void slow_real(Workspace &s, Word n, Word j, const double *re, Wide scale, int64_t *out) {
  Wide mant = hefra_cert::mantissa(scale);
  int shift = 1074-hefra_cert::unit_exp(scale)+log2n(n)-1;
  if (j == n/2) { *out = 0; return; } // imaginary slots are zero
  if (!j) {
    for (int i = 0; i < weight_words; ++i) s.lo[i] = 0;
    for (Word i = 0; i < n/2; ++i) add_slot(s.lo, re[i], false);
    require(!round(s, s.lo, weight_words, mant, shift, *out));
    return;
  }
  Word m = n;
  while (!(j & 1)) { j /= 2; m /= 2; }
  #pragma unroll 1
  for (int prec = 128; prec <= max_precision; prec *= 2) {
    int len = prec/32+1;
    enclose(s, n, m, j, re, len);
    int64_t lo, hi;
    int lr = round(s, s.lo, weight_words+len, mant, shift+prec, lo);
    int hr = round(s, s.hi, weight_words+len, mant, shift+prec, hi);
    if (lr != hr) continue;
    if (lr) break; // interval wholly outside int64
    if (lo == hi) { *out = lo; return; }
  }
  require(false); // overflow or precision budget exhausted
}
} // namespace cert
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
extern "C" __global__ __launch_bounds__(256, 4)
void hefra_online_encode(R z, R root, R pad, R top, W coeff, u64 n, u64 scale_bits) {
  u32 i = coord();
  if (i >= n) return;
  require(hefra_cert::valid_scale(scale_bits));
  int64_t *out = rw<int64_t>(coeff)+i;
  int rc = fft::certify(ro<Complex>(z)[i], ro<Complex>(root)[i],
                        int(*ro<u32>(top))-1022, scale_bits, out);
  require(rc == HEFRA_STATUS_OK || rc == HEFRA_STATUS_UNSUPPORTED);
  __shared__ cert::Workspace scratch[8];
  const u32 mask = n >= 32 ? ~0u : (1u << n)-1;
  u32 pending = __ballot_sync(mask, rc == HEFRA_STATUS_UNSUPPORTED);
  while (pending) {
    if ((threadIdx.x & 31) == __ffs(pending)-1)
      cert::slow_real(scratch[threadIdx.x/32], n, i, ro<double>(pad), scale_bits, out);
    __syncwarp(mask);
    pending &= pending-1;
  }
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
WORD_KERNEL(basis_conv, (R a, R x, R ms, R ps, R m, R p, W o, u64 n, u64 d, u64 l),
            basis_conv<T>(a,x,ms,ps,m,p,o,n,d,l))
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

