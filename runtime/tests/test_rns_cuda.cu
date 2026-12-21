#include "hefra_rt/rns_kernels.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <random>
#include <vector>

namespace {
using u32 = uint32_t;
using u64 = uint64_t;

#define CHECK(x)                                                                                             \
  do {                                                                                                       \
    if (!(x)) {                                                                                              \
      std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #x);                                            \
      std::abort();                                                                                          \
    }                                                                                                        \
  } while (0)
void cu(cudaError_t e) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
    std::abort();
  }
}

struct Pair {
  void *h = nullptr;
  void *d = nullptr;
  size_t bytes = 0;
};
template <class T> struct Array {
  std::vector<T> h;
  T *d = nullptr;
  explicit Array(size_t length) : h(length) { cu(cudaMalloc(&d, bytes())); }
  Array(const Array &) = delete;
  ~Array() { cu(cudaFree(d)); }
  size_t bytes() const { return h.size() * sizeof(T); }
  void upload(cudaStream_t s) { cu(cudaMemcpyAsync(d, h.data(), bytes(), cudaMemcpyHostToDevice, s)); }
  operator Pair() { return {h.data(), d, bytes()}; }
};

HefraRnsCall op(u32 opcode, u32 arg = 0) {
  HefraRnsCall c{};
  c.abi_version = HEFRA_DISPATCH_ABI_VERSION;
  c.struct_size = sizeof(c);
  c.op = opcode;
  c.arg = arg;
  return c;
}

// checkDevice compares device bytes to expected values in the host outputs.
// run is an additional differential check for the large randomized inputs.
struct Fixture {
  HefraRnsContext *cpu = nullptr;
  HefraCudaRnsContext *gpu = nullptr;
  cudaStream_t stream;
  u32 n;
  Fixture(int device, u32 n, u32 fmt, const std::vector<u64> &primes) : n(n) {
    cu(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK(hefra_rns_create(n, primes.size(), primes.data(), fmt, &cpu) == HEFRA_STATUS_OK);
    // Context creation must not inherit the application's host rounding mode
    // when deriving the embedding roots (or change it permanently).
    int old = std::fegetround();
    CHECK(std::fesetround(FE_UPWARD) == 0);
    CHECK(hefra_rns_cuda_create(cpu, device, &gpu) == HEFRA_STATUS_OK);
    CHECK(std::fegetround() == FE_UPWARD);
    CHECK(std::fesetround(old) == 0);
  }
  ~Fixture() {
    hefra_rns_cuda_destroy(gpu);
    hefra_rns_destroy(cpu);
    cu(cudaStreamDestroy(stream));
  }
  void run(HefraRnsCall c, Pair a, Pair out, Pair b = {}, Pair key = {}, Pair out1 = {},
           int expected = HEFRA_STATUS_OK) {
    auto ref = c;
    ref.a = a.h;
    ref.b = b.h;
    ref.c = key.h;
    ref.out = out.h;
    ref.out1 = out1.h;
    for (Pair p : {out, out1})
      if (p.h)
        std::memset(p.h, 0xa5, p.bytes);
    CHECK(hefra_rns_cpu(cpu, &ref) == expected);
    checkDevice(c, a, out, b, key, out1, expected);
  }
  void checkDevice(HefraRnsCall c, Pair a, Pair out, Pair b = {}, Pair key = {}, Pair out1 = {},
                   int expected = HEFRA_STATUS_OK) {
    c.a = a.d;
    c.b = b.d;
    c.c = key.d;
    c.out = out.d;
    c.out1 = out1.d;
    for (Pair p : {out, out1})
      if (p.d)
        cu(cudaMemsetAsync(p.d, 0x5a, p.bytes, stream));
    const int status = hefra_rns_cuda(gpu, &c, stream);
    if (status != expected) {
      std::fprintf(stderr, "op %u N=%u: status GPU=%d expected=%d\n", c.op, n, status, expected);
      std::abort();
    }
    if (expected != HEFRA_STATUS_OK)
      return;
    cu(cudaStreamQuery(stream)); // API is synchronous even on non-default streams
    for (Pair p : {out, out1})
      if (p.h) {
        std::vector<unsigned char> got(p.bytes);
        cu(cudaMemcpy(got.data(), p.d, p.bytes, cudaMemcpyDeviceToHost));
        auto host = static_cast<unsigned char *>(p.h);
        for (size_t i = 0; i < p.bytes; ++i)
          if (got[i] != host[i]) {
            std::fprintf(stderr, "op %u N=%u output %d byte %zu: expected=%02x GPU=%02x\n", c.op, n, p.h == out1.h,
                         i, host[i], got[i]);
            std::abort();
          }
      }
  }
};

// Inspect only runtime-owned traffic/storage. Fixture and test transfers,
// and even slices sharing a caller allocation, must never enter the totals.
void directBoundary(int device, int devices) {
  constexpr u32 n = 4, l = 2, span = n * l;
  constexpr auto invalid = HEFRA_STATUS_INVALID_ARGUMENT;
  Fixture f(device, n, HEFRA_FORMAT_CANONICAL_U32_LE, {41, 17});
  auto cpuStats = [&] {
    HefraRnsMetrics m{};
    CHECK(hefra_rns_cpu_metrics(f.cpu, &m) == HEFRA_STATUS_OK);
    return m;
  };
  auto gpuStats = [&] {
    HefraRnsMetrics m{};
    CHECK(hefra_rns_cuda_metrics(f.gpu, &m) == HEFRA_STATUS_OK);
    return m;
  };
  HefraRnsMetrics m{};
  CHECK(hefra_rns_cpu_metrics(nullptr, &m) == invalid && hefra_rns_cpu_metrics(f.cpu, nullptr) == invalid);
  CHECK(hefra_rns_cuda_metrics(nullptr, &m) == invalid && hefra_rns_cuda_metrics(f.gpu, nullptr) == invalid);
  // Mod descriptors, forward/inverse, base-change pairs, embedding roots and slots.
  constexpr size_t resident = (4 * l + 2 * span + 2 * l * l) * sizeof(u32) + 32 * n + (n / 2) * sizeof(u32);
  m = gpuStats();
  CHECK(m.op_count == 0 && m.elapsed_ns == 0 && m.h2d_bytes == resident && m.d2h_bytes == 0);
  CHECK(m.live_device_bytes == resident && m.peak_device_bytes == resident);
  CHECK(cpuStats().op_count == 0);

  Array<u32> arena(2 * span + 2), row(n);
  arena.upload(f.stream);
  row.upload(f.stream);
  cu(cudaStreamSynchronize(f.stream)); // CPU case below can now modify arena.h
  // Both interfaces: permit RO/RO overlap and adjacent spans in one
  // allocation, reject actual write overlap (not just identical pointers).
  for (bool gpu : {false, true}) {
    auto run = [&](HefraRnsCall &c) {
      return gpu ? hefra_rns_cuda(f.gpu, &c, f.stream) : hefra_rns_cpu(f.cpu, &c);
    };
    u32 *base = gpu ? arena.d : arena.h.data();
    auto c = op(HEFRA_RNS_ADD);
    c.a = c.b = base + 1;
    c.out = base + 1 + span;
    CHECK(run(c) == HEFRA_STATUS_OK);
    c.out = base + span;
    CHECK(run(c) == invalid);
    c.out = base + 1;
    CHECK(run(c) == invalid);
    c.out = base + 1 + span;
    c.b = reinterpret_cast<char *>(base) + 1;
    CHECK(run(c) == invalid);
    c.b = reinterpret_cast<const void *>(UINTPTR_MAX - 3); // aligned, address end wraps
    CHECK(run(c) == invalid);
    c.op = HEFRA_RNS_KEY_SWITCH_INNER;
    c.count = 1;
    c.b = c.c = c.a;
    c.out1 = base + 2 + span; // both outputs fit, but overlap
    CHECK(run(c) == invalid);
  }
  m = cpuStats();
  CHECK(m.op_count == 1 && m.elapsed_ns > 0 && !m.live_device_bytes && !m.peak_device_bytes &&
        !m.h2d_bytes && !m.d2h_bytes);
  const auto afterAdd = gpuStats();
  CHECK(afterAdd.op_count == 1 && afterAdd.elapsed_ns > 0 && afterAdd.peak_device_bytes == resident);

  auto run = [&](HefraRnsCall &c) { return hefra_rns_cuda(f.gpu, &c, f.stream); };
  auto c = op(HEFRA_RNS_NEG);
  c.a = row.d;
  c.out = arena.d;
  CHECK(run(c) == invalid); // right device/type/alignment, too few bytes
  c.a = arena.d + arena.h.size() - span + 1;
  CHECK(run(c) == invalid); // allocation is large; tail from operand is not
  c.a = arena.h.data();
  CHECK(run(c) == invalid);
  c.a = arena.d;
  c.out = row.d;
  CHECK(run(c) == invalid); // short write
  c.op = HEFRA_RNS_RESCALE_LAST;
  CHECK(run(c) == HEFRA_STATUS_OK); // this write takes only one row
  c.op = HEFRA_RNS_MOD_REDUCE;
  c.a = arena.d + 2 + span; // aligned for u64 but tail only holds span u32s
  c.out = arena.d;
  CHECK(run(c) == invalid);
  c.a = arena.d + 1; // enough room, aligned for u32 but not for i64
  c.op = HEFRA_RNS_COEFF_TO_NTT;
  c.out = arena.d + 2 + span;
  CHECK(run(c) == invalid);
  c.out = arena.d;
  u32 *managed = nullptr;
  cu(cudaMallocManaged(&managed, span * sizeof(u32)));
  c.op = HEFRA_RNS_NEG;
  c.a = managed;
  CHECK(run(c) == invalid);
  cu(cudaFree(managed));
  if (devices > 1) {
    cu(cudaSetDevice((device + 1) % devices));
    Array<u32> peer(span);
    c.a = peer.d;
    CHECK(run(c) == invalid);
    // Fixture switched to its own device for validation and restored ours.
  }
  cu(cudaSetDevice(device));

  c = op(HEFRA_RNS_EMBED_P, 1);
  c.a = row.d + 1;
  c.out = arena.d;
  CHECK(run(c) == invalid); // short prefix
  c.a = arena.d;
  c.out = row.d;
  CHECK(run(c) == invalid); // tail must also fit
  c.out = arena.d + n - 1;
  CHECK(run(c) == invalid); // last input word overlaps
  c.out = arena.d + n;
  c.count = 1;
  CHECK(run(c) == invalid);

  // All three key-switch inputs have a digit dimension, unlike its outputs.
  Array<u32> digits(2 * span);
  c = op(HEFRA_RNS_KEY_SWITCH_INNER);
  c.count = 2;
  c.a = c.b = digits.d;
  c.c = digits.d + 1;
  c.out = arena.d;
  c.out1 = arena.d + span;
  CHECK(run(c) == invalid);
  c = op(HEFRA_RNS_MOD_UP);
  c.count = 1;
  c.a = row.d;
  c.out = arena.d;
  c.indices = row.d;
  CHECK(run(c) == invalid); // indices, unlike data operands, must be host readable
  u32 idx = 1;
  c.indices = &idx;
  CHECK(run(c) == invalid); // selected limb 1 requires two contiguous rows
  idx = 0;
  CHECK(run(c) == HEFRA_STATUS_OK);
  m = gpuStats();
  CHECK(m.op_count == 3 && m.elapsed_ns > afterAdd.elapsed_ns);
  CHECK(m.h2d_bytes == resident + sizeof(idx) && !m.d2h_bytes && m.live_device_bytes == resident);
  CHECK(m.peak_device_bytes == resident + n * sizeof(u32) + n * sizeof(bool) + sizeof(idx));

  // Optional coefficient output belongs to the caller; only a missing one
  // needs a temporary allocation. Zero slots certify without a second fetch.
  Array<double> re(n / 2);
  Array<int64_t> coeff(n);
  re.upload(f.stream);
  c = op(HEFRA_RNS_ONLINE_ENCODE);
  c.scale = 1;
  c.a = re.d;
  c.out = arena.d;
  c.out1 = coeff.d + 1;
  CHECK(run(c) == invalid); // coefficient output needs n i64, not n narrow words
  c.out1 = coeff.d;
  c.b = re.d + 1;
  CHECK(run(c) == invalid); // optional imaginary input needs n/2 f64, just like real
  c.b = nullptr;
  constexpr size_t state = 3 * sizeof(u32), scratch = 32 * n + n * sizeof(u32) + state;
  CHECK(run(c) == HEFRA_STATUS_OK);
  CHECK(gpuStats().peak_device_bytes == resident + scratch);
  c.out1 = nullptr;
  CHECK(run(c) == HEFRA_STATUS_OK);
  const auto beforeFailure = gpuStats();
  re.h[0] = std::numeric_limits<double>::infinity();
  re.upload(f.stream);
  CHECK(run(c) == invalid); // still copied cert state and unwound all scratch
  m = gpuStats();
  CHECK(m.op_count == 5 && m.elapsed_ns == beforeFailure.elapsed_ns);
  CHECK(m.h2d_bytes == resident + sizeof(idx) && m.d2h_bytes == 3 * state);
  CHECK(m.live_device_bytes == resident && m.peak_device_bytes == resident + scratch + n * sizeof(int64_t));
}

// Generated using oracle.ckks.encode_coeff and oracle.rns_math.ntt(Poly.from_coeffs(...)).
// Check both products of the actual GPU call; neither goes through hefra_rns_cpu.
template <class T> void degreeFour(int device, u32 format) {
  Fixture f(device, 4, format, {41, 17});
  Array<T> a(8), out(8), down(4);
  a.h = {1, 0, 0, 0, 1, 0, 0, 0}; // constant polynomial 1, not all coefficients 1
  a.upload(f.stream);
  down.h = {0, 0, 0, 0};
  f.checkDevice(op(HEFRA_RNS_RESCALE_LAST), a, down);
  // +/-8 and +/-9 straddle the two centered division boundaries for 17.
  a.h = {8, 9, 33, 32, 8, 9, 9, 8};
  a.upload(f.stream);
  down.h = {0, 1, 0, 40};
  f.checkDevice(op(HEFRA_RNS_RESCALE_LAST), a, down);
  f.checkDevice(op(HEFRA_RNS_MOD_DOWN, 1), a, down);

  // Frozen rns_math vectors for X = [-8,33,-5,9]. Check the transforms
  // separately (a shared ordering bug would pass a mere round trip).
  a.h = {33, 33, 36, 9, 9, 16, 12, 9};
  a.upload(f.stream);
  Array<T> ntt(8);
  ntt.h = {15, 2, 21, 12, 2, 5, 4, 8};
  f.checkDevice(op(HEFRA_RNS_NTT), a, ntt);
  out.h = a.h;
  f.checkDevice(op(HEFRA_RNS_INTT), ntt, out);
  out.h = {33, 8, 36, 32, 9, 1, 12, 8};
  f.checkDevice(op(HEFRA_RNS_AUTOMORPHISM_COEFF, 5), a, out);
  out.h = {2, 15, 12, 21, 5, 2, 8, 4};
  f.checkDevice(op(HEFRA_RNS_AUTOMORPHISM_NTT, 5), ntt, out);
  const u32 limb = 1;
  auto lift = op(HEFRA_RNS_MOD_UP);
  lift.indices = &limb;
  lift.count = 1;
  out.h = {33, 40, 36, 33, 9, 16, 12, 9}; // lift [-8,-1,-5,-8] from qtop
  f.checkDevice(lift, a, out);

  Array<double> re(2), im(2);
  Array<int64_t> coeff(4);
  auto check = [&](std::initializer_list<double> real, std::initializer_list<double> imag, double scale,
                   std::initializer_list<int64_t> cs, std::initializer_list<T> evals) {
    CHECK(real.size() == 2 && (imag.size() == 0 || imag.size() == 2));
    CHECK(cs.size() == 4 && evals.size() == 8);
    re.h = real;
    re.upload(f.stream);
    if (imag.size()) {
      im.h = imag;
      im.upload(f.stream);
    }
    auto enc = op(HEFRA_RNS_ONLINE_ENCODE);
    enc.scale = scale;
    coeff.h = cs;
    out.h = evals;
    f.checkDevice(enc, re, out, imag.size() ? Pair(im) : Pair{}, {}, coeff);
    // Exercise the distinct signed-i64 input path against the same oracle.
    coeff.upload(f.stream);
    f.checkDevice(op(HEFRA_RNS_COEFF_TO_NTT), coeff, out);
  };
  check({32771, 32771}, {}, 0x1p40 + 1, {36032095553880067LL, 0, 0, 0}, {24, 24, 24, 24, 7, 7, 7, 7});
  check({3, 2}, {7, -12}, 1, {2, 7, -2, 6}, {6, 3, 18, 22, 10, 10, 0, 5}); // ties at +/-2.5
  // Pell solutions x with p^2-2*x^2 = +/-1: +/-x/sqrt(2) round off the tie.
  check({4217293152016490., -4217293152016490.}, {}, 1, {0, 2982076586042449LL, 0, -2982076586042449LL},
        {24, 17, 17, 24, 12, 5, 5, 12});
  check({1746860020068409., -1746860020068409.}, {}, 1, {0, 1235216565974041LL, 0, -1235216565974041LL},
        {24, 17, 17, 24, 0, 0, 0, 0});
  // c1 brackets 0.5 within 2^-207. The four dyadic slot components
  // encode the lower and upper truncations of sqrt(2) in 52-bit chunks.
  for (int up : {0, 1}) {
    const double last = up ? 0x1.512775099da30p-156 : 0x1.512775099da2ep-156;
    check({0x1.6a09e667f3bccp+0, -0x1.21165f626cdd4p-53}, {0x1.2afa7c75bd82cp-105, -last}, 1,
          {1, up, 0, 0}, up ? std::initializer_list<T>{39, 4, 15, 28, 10, 9, 16, 3}
                            : std::initializer_list<T>{1, 1, 1, 1, 1, 1, 1, 1});
  }
  check({0x1p1023, -0x1p1023}, {}, 0x1p-970, {0, 6369051672525773LL, 0, -6369051672525773LL},
        {13, 28, 28, 13, 0, 0, 0, 0});
  // DC is exactly INT64_MAX, not the binary64 number 2^63.
  check({0x1p64, -2}, {}, 1, {INT64_MAX, 6521908912666391107LL, 0, -6521908912666391107LL},
        {15, 40, 40, 15, 9, 7, 7, 9});
  check({-0x1p64, -1}, {}, 1, {INT64_MIN, -6521908912666391106LL, 0, 6521908912666391106LL},
        {8, 17, 17, 8, 1, 15, 15, 1});
  // Subnormal scale, then subnormal slots; DC is exactly 1.5 in both.
  check({0x1p1023, 0x1p1023}, {}, 0x0.cp-1022, {2, 0, 0, 0}, {2, 2, 2, 2, 2, 2, 2, 2});
  check({0x1p-1023, 0x1p-1023}, {}, 0x1.8p1023, {2, 0, 0, 0}, {2, 2, 2, 2, 2, 2, 2, 2});
  re.h = {0x1p64, -0x1p64}; // DC cancels but c1 overflows
  re.upload(f.stream);
  auto enc = op(HEFRA_RNS_ONLINE_ENCODE);
  enc.scale = 1;
  f.checkDevice(enc, re, out, {}, {}, {}, HEFRA_STATUS_INVALID_ARGUMENT);
}

template <class T> void cancellation(int device, u32 format, u32 n) {
  Fixture f(device, n, format, {1073479681, 1071513601});
  Array<double> re(n / 2);
  Array<int64_t> coeff(n);
  Array<T> out(2 * n);
  const u32 step = n / 8;
  for (int sign : {-1, 1}) {
    // Two huge terms cancel. The DC term is exactly 1/2 +/- 2^-402.
    const double slots[] = {0x1p62, 2, -0x1p62, sign * 0x1p-400};
    const int64_t cs[] = {sign > 0, 2130321161396766248LL, 0, 882407917260943721LL,
                          0, -882407917260943721LL, 0, -2130321161396766248LL};
    const u32 evals[] = {122226522, 951253159, 688687282, 384792399, 384792399, 688687282, 951253159,
                         122226522, 357774922, 713738679, 367786985, 703726616, 703726616, 367786985,
                         713738679, 357774922};
    // Repeating the four slots encodes P(X^step) since 5^i mod 16 has
    // period four. Thus the base degree-eight oracle works at full N: the
    // coefficients are strided and each bit-reversed evaluation repeats.
    for (u32 i = 0; i < n / 2; ++i)
      re.h[i] = slots[i % 4];
    re.upload(f.stream);
    for (u32 i = 0; i < n; ++i)
      coeff.h[i] = i % step ? 0 : cs[i / step];
    for (u32 i = 0; i < 2 * n; ++i)
      out.h[i] = evals[i / step] + (sign > 0);
    auto enc = op(HEFRA_RNS_ONLINE_ENCODE);
    enc.scale = 1;
    f.checkDevice(enc, re, out, {}, {}, coeff);
  }
}

// Near-half after cancellation between two *different* irrational weights.
// c1 = (A*cos(pi/8)+W*cos(3*pi/8))/4. A=2^62; four slot components
// represent W on either side of (2-A*cos(pi/8))/cos(3*pi/8). Frozen Python
// oracle results pin both coefficient and NTT bytes independently of CPU.
void mixedCancellation(int device) {
  Fixture f(device, 8, HEFRA_FORMAT_CANONICAL_U32_LE, {1073479681, 1071513601});
  Array<double> re(4), im(4);
  Array<int64_t> coeff(8);
  Array<u32> out(16);
  im.h = {-0x1.1e796990443f3p+9, 0, 0x1.9b47ccbb8892dp-46, 0};
  im.upload(f.stream);
  const u32 evals[2][16] = {
      {807958821, 516408367, 673669354, 14841036, 299671763, 260194343, 428442776, 92721825,
       682357615, 469492709, 526761375, 15539187, 801774214, 488062299, 385618488, 392028010},
      {939909872, 384457316, 708996870, 1052993201, 699125959, 934219828, 1011646950, 582997332,
       771113878, 380736446, 606835852, 1006978311, 214018797, 4304115, 754557494, 23089004}};
  auto enc = op(HEFRA_RNS_ONLINE_ENCODE);
  enc.scale = 1;
  for (int above : {0, 1}) {
    re.h = {0x1p62, 0x1.3504f333f9de6p+63, 0,
            above ? -0x1.62c95b3bc230ap-100 : -0x1.62c95b3bc230bp-100};
    coeff.h = {3936320237380291584LL, above, -1152921504606846975LL, 3012729078657709704LL,
               -143, -3012729078657709968LL, 1152921504606846773LL, -110};
    std::copy_n(evals[above], 16, out.h.begin());
    re.upload(f.stream);
    f.checkDevice(enc, re, out, im, {}, coeff);
  }
}

// Real route-B basis with two kept primes. D/2 +/- 0.5 are distinct
// integers but indistinguishable in binary64. Check the one-shot quotient,
// the intermediate result, and both orders of the two trailing primes.
void pairDrop(int device) {
  constexpr size_t n = 8;
  std::vector<u64> q{536870849, 536870657, 1073741441, 1073740609};
  const int64_t d = q[2] * q[3], h = d / 2;
  const int64_t x[n] = {h, h + 1, -h, -h - 1, 4 * d + h, 4 * d + h + 1, -4 * d - h, -4 * d - h - 1};
  const int64_t want[n] = {0, 1, 0, -1, 4, 5, -4, -5};
  auto residue = [](int64_t v, int64_t m) -> u32 { return (v % m + m) % m; };
  for (int order = 0; order < 2; ++order, std::swap(q[2], q[3])) {
    Fixture full(device, n, HEFRA_FORMAT_CANONICAL_U32_LE, q);
    Fixture sub(device, n, HEFRA_FORMAT_CANONICAL_U32_LE, {q[0], q[1], q[2]});
    Array<u32> input(4 * n), once(3 * n), down(2 * n);
    const int64_t top = q.back();
    for (size_t j = 0; j < n; ++j) {
      const int64_t mag = std::abs(x[j]);
      const int64_t middle = ((mag + top / 2) / top) * (x[j] < 0 ? -1 : 1);
      for (size_t l = 0; l < 4; ++l) {
        input.h[l * n + j] = residue(x[j], q[l]);
        if (l < 3)
          once.h[l * n + j] = residue(middle, q[l]);
        if (l < 2)
          down.h[l * n + j] = residue(want[j], q[l]);
      }
    }
    input.upload(full.stream);
    full.checkDevice(op(HEFRA_RNS_MOD_DOWN, 2), input, down);
    full.checkDevice(op(HEFRA_RNS_RESCALE_LAST), input, once);
    sub.checkDevice(op(HEFRA_RNS_RESCALE_LAST), once, down);
  }
}

template <class T> void suite(int device, u32 n, const std::vector<u64> &q) {
  u32 l = q.size();
  size_t span = size_t(n) * l;
  Fixture f(device, n, sizeof(T) == 4 ? HEFRA_FORMAT_CANONICAL_U32_LE : HEFRA_FORMAT_CANONICAL_U64_LE, q);
  std::mt19937_64 rng(0x74d908a3);
  constexpr u32 digits = 3;
  Array<T> a(span * digits), b(span * digits), c(span * digits), out(span), out1(span);
  for (size_t k = 0; k < span * digits; ++k) {
    u64 m = q[(k / n) % l];
    a.h[k] = rng() % m;
    b.h[k] = rng() % m;
    c.h[k] = rng() % m;
    // The first few coefficients exercise carry, borrow, (m-1)^2 and
    // centered CRT at floor(P/2)-1, floor(P/2), floor(P/2)+1, floor(P/2)+2.
    switch ((k % n) % 23) {
    case 0:
      a.h[k] = b.h[k] = c.h[k] = m - 1;
      break;
    case 1:
      a.h[k] = 0;
      b.h[k] = 1;
      break;
    case 2:
      a.h[k] = m / 2 - 1;
      break;
    case 3:
      a.h[k] = m / 2;
      break;
    case 4:
      a.h[k] = m / 2 + 1;
      break;
    case 5:
      a.h[k] = m / 2 + 2;
      break;
    case 6:
      // For 4267442177, dropping REDC bit 64 gives 1406 instead of 1369.
      a.h[k] = b.h[k] = m - 37;
      break;
    }
  }
  a.upload(f.stream);
  b.upload(f.stream);
  c.upload(f.stream);
  using W = unsigned __int128;
  for (u32 o : {HEFRA_RNS_ADD, HEFRA_RNS_SUB, HEFRA_RNS_NEG, HEFRA_RNS_MUL, HEFRA_RNS_MADD}) {
    for (size_t k = 0; k < span; ++k) {
      const W x = a.h[k], y = b.h[k], m = q[k / n];
      const W v = o == HEFRA_RNS_ADD ? x + y : o == HEFRA_RNS_SUB ? m + x - y
                : o == HEFRA_RNS_NEG ? m - x : o == HEFRA_RNS_MUL ? x * y : x * y + c.h[k];
      out.h[k] = v % m;
    }
    f.checkDevice(op(o), a, out, o == HEFRA_RNS_NEG ? Pair{} : Pair(b),
                  o == HEFRA_RNS_MADD ? Pair(c) : Pair{});
  }
  auto ks = op(HEFRA_RNS_KEY_SWITCH_INNER);
  ks.count = digits;
  for (size_t k = 0; k < span; ++k) {
    W x = 0, y = 0;
    for (u32 d = 0; d < digits; ++d) {
      const size_t i = d * span + k;
      x += W(a.h[i]) * b.h[i];
      y += W(a.h[i]) * c.h[i];
    }
    out.h[k] = x % q[k / n];
    out1.h[k] = y % q[k / n];
  }
  f.checkDevice(ks, a, out, b, c, out1);
  f.run(op(HEFRA_RNS_NTT), a, out);
  f.run(op(HEFRA_RNS_INTT), out, out1);
  CHECK(std::equal(out1.h.begin(), out1.h.end(), a.h.begin()));
  for (u32 g : {5u, 0xfffffffdu}) {
    f.run(op(HEFRA_RNS_AUTOMORPHISM_COEFF, g), a, out);
    f.run(op(HEFRA_RNS_AUTOMORPHISM_NTT, g), a, out);
  }
  // Neither sorted nor contiguous. The source is allocated only through the
  // last selected limb, not the full extent of the destination basis.
  u32 indices[] = {3, 0, 2};
  auto lift = op(HEFRA_RNS_MOD_UP);
  lift.indices = indices;
  lift.count = 3;
  Array<T> src(4 * size_t(n));
  std::copy_n(a.h.begin(), src.h.size(), src.h.begin());
  src.upload(f.stream);
  f.run(lift, src, out);
  for (u32 cut : {1u, 4u}) {
    for (size_t k = 0; k < span; ++k) {
      W x = k < size_t(cut) * n ? src.h[k] : 0;
      for (u32 t = cut; t < l; ++t)
        x = x * q[t] % q[k / n];
      out1.h[k] = x;
    }
    f.checkDevice(op(HEFRA_RNS_EMBED_P, l - cut), src, out1);
  }
  if (n > 4) {
    // Independent target-limb check for P/2 on either side. Compute P mod
    // 2q, never P itself (three wide source primes exceed even 128 bits).
    u64 m = q[1], p = 1;
    for (u32 j : indices)
      p = static_cast<unsigned __int128>(p) * q[j] % (2 * m);
    u64 pos = p / 2;
    CHECK(out.h[n + 3] == pos && out.h[n + 4] == (m - pos) % m);
  }
  Array<T> scaled((l - 1) * size_t(n)), down((l - 3) * size_t(n));
  f.run(op(HEFRA_RNS_RESCALE_LAST), a, scaled);
  f.run(op(HEFRA_RNS_MOD_DOWN, 3), a, down);
  Array<u64> wide(span);
  for (size_t k = 0; k < span; ++k)
    wide.h[k] = k % 17 ? rng() : UINT64_MAX;
  wide.upload(f.stream);
  for (size_t k = 0; k < span; ++k)
    out.h[k] = wide.h[k] % q[k / n];
  f.checkDevice(op(HEFRA_RNS_MOD_REDUCE), wide, out);
  Array<int64_t> coeff(n);
  for (u32 i = 0; i < n; ++i)
    coeff.h[i] = int64_t(rng() >> 1) * (i % 2 ? -1 : 1);
  coeff.h[0] = INT64_MIN;
  coeff.h[1] = INT64_MAX;
  coeff.upload(f.stream);
  f.run(op(HEFRA_RNS_COEFF_TO_NTT), coeff, out);
  Array<double> re(n / 2), im(n / 2);
  for (u32 i = 0; i < n / 2; ++i) {
    re.h[i] = (int(rng() % 4096) - 2048) / 2048.;
    im.h[i] = (int(rng() % 4096) - 2048) / 2048.;
  }
  auto encode = op(HEFRA_RNS_ONLINE_ENCODE);
  encode.scale = std::ldexp(1.0, 55);
  re.upload(f.stream);
  im.upload(f.stream);
  f.run(encode, re, out, im, {},
        coeff);           // includes imaginary data, signed high-magnitude & near-half coefficients
  f.run(encode, re, out); // real only; no optional coefficient output
  encode.scale = 1.0;
  for (double tie : {-1.5, 0.5, 2.5}) {
    std::fill(re.h.begin(), re.h.end(), tie);
    re.upload(f.stream);
    std::fill(coeff.h.begin(), coeff.h.end(), 0);
    coeff.h[0] = tie < 0 ? -2 : tie < 1 ? 0 : 2;
    for (size_t k = 0; k < span; ++k)
      out.h[k] = tie < 0 ? q[k / n] - 2 : coeff.h[0];
    f.checkDevice(encode, re, out, {}, {}, coeff);
  }
  if (n == 64) {
    // Embedding of the real polynomial X^3 at slot i is exp(3*pi*i*g/N),
    // where g = 5^i mod 2N. This checks the convention independently of the
    // CPU FFT (an internally consistent FFT/IFFT round trip could miss it).
    for (u32 i = 0, g = 1; i < n / 2; ++i, g = 5 * g % (2 * n)) {
      double angle = 3.0 * std::acos(-1.0) * g / n;
      re.h[i] = std::cos(angle);
      im.h[i] = std::sin(angle);
    }
    re.upload(f.stream);
    im.upload(f.stream);
    encode.scale = 16.0;
    f.run(encode, re, out, im, {}, coeff);
    for (u32 j = 0; j < n; ++j)
      CHECK(coeff.h[j] == (j == 3 ? 16 : 0));
    encode.scale = 1.0;
    for (double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                       std::ldexp(1.0, 63)}) {
      std::fill(re.h.begin(), re.h.end(), bad);
      re.upload(f.stream);
      f.run(encode, re, out, {}, {}, {}, HEFRA_STATUS_INVALID_ARGUMENT);
    }
    indices[1] = indices[0];
    f.run(lift, src, out, {}, {}, {}, HEFRA_STATUS_INVALID_ARGUMENT);
    f.run(op(HEFRA_RNS_MOD_DOWN, l), a, out, {}, {}, {}, HEFRA_STATUS_INVALID_ARGUMENT);
    f.run(op(HEFRA_RNS_AUTOMORPHISM_NTT, 2), a, out, {}, {}, {}, HEFRA_STATUS_INVALID_ARGUMENT);
  }
}
} // namespace

int main() {
  int devices = 0;
  cudaError_t e = cudaGetDeviceCount(&devices);
  if (e == cudaErrorNoDevice || (e == cudaSuccess && !devices)) {
    std::fprintf(stderr, "no CUDA device\n");
    return 77;
  }
  cu(e);
  // All primes are 1 modulo 131072. Mix 30/31/32-bit primes in both
  // the working and auxiliary rows, including Poseidon's ConvBN q[8].
  const std::vector<u64> narrow{1073479681, 1065484289, 1070727169, 1068236801, 1071513601};
  const std::vector<u64> full{4267442177, 4293918721, 1073479681, 2147352577, 4266393601};
  const std::vector<u64> wide{1152921504598720513ULL, 1125899903827969ULL, 1152921504606584833ULL,
                              288230376147386369ULL, 1152921504595968001ULL};
  for (int device = 0; device < devices; ++device) {
    cu(cudaSetDevice(device));
    directBoundary(device, devices);
    degreeFour<u32>(device, HEFRA_FORMAT_CANONICAL_U32_LE);
    degreeFour<u64>(device, HEFRA_FORMAT_CANONICAL_U64_LE);
    for (u32 n : {8u, 65536u}) {
      cancellation<u32>(device, HEFRA_FORMAT_CANONICAL_U32_LE, n);
      cancellation<u64>(device, HEFRA_FORMAT_CANONICAL_U64_LE, n);
    }
    mixedCancellation(device);
    pairDrop(device);
    for (u32 n : {2u, 64u, 1024u, 65536u}) {
      suite<u32>(device, n, narrow);
      suite<u32>(device, n, full);
      suite<u64>(device, n, wide);
    }
    std::printf("CUDA device %d: RNS oracle and differential tests passed (u32/u64, N through 65536)\n", device);
  }
}
