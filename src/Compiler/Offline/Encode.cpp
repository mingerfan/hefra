#include "Batch.h"
#include "llvm/ADT/APInt.h"
#include "llvm/Support/Endian.h"
#include <algorithm>
#include <cstring>

namespace hefra::compiler::offline {
namespace {
using llvm::APInt;
using llvm::support::endian::read64le;
using U128 = unsigned __int128;

// |binary64 * binary64| < 2^2048. Leave another 64 bits to multiply
// the centered bound by the last prime; no floating product or i64 cast.
constexpr unsigned Bits = 2112;
uint64_t mantissa(uint64_t bits) {
  constexpr uint64_t hidden = uint64_t(1) << 52;
  return (bits & (hidden - 1)) | ((bits >> 52) & 2047 ? hidden : 0);
}
int exponent(uint64_t bits) {
  return std::max(1, int((bits >> 52) & 2047)) - 1075;
}
APInt roundedMagnitude(uint64_t bits, uint64_t scale) {
  APInt product(Bits, mantissa(bits));
  product *= mantissa(scale);
  int e = exponent(bits) + exponent(scale);
  if (e >= 0)
    return product.shl(e);
  if (-e > 106) // product of two 53-bit significands
    return APInt(Bits, 0);
  unsigned shift = -e;
  bool roundUp = product[shift - 1] && (product[shift] || product.countr_zero() < shift - 1);
  return product.lshr(shift) + uint64_t(roundUp);
}

// The two nonzero monomials are at 0 and N/2. In the runtime's bit-reversed
// table, twiddle[1] is psi^(N/2), not psi. Their signs alternate by half.
template <class Word>
const char *scalar(const Task &t, const uint8_t *raw, const HefraRnsContext *ctx, Word *out) {
  uint64_t re = read64le(raw), im = read64le(raw + 8);
  if (((re >> 52) & 2047) == 2047 || ((im >> 52) & 2047) == 2047)
    return "expected finite CKKS slots";
  APInt a = roundedMagnitude(re, t.scaleBits), b = roundedMagnitude(im, t.scaleBits);
  APInt bound = (a.ugt(b) ? a : b).shl(1), modulus(Bits, 1);
  for (uint64_t q : t.primes) {
    modulus *= q;
    if (modulus.ugt(bound))
      break;
  }
  if (modulus.ule(bound))
    return "scalar plaintext exceeds centered capacity";
  const auto *twiddles = hefra_rns_twiddles(ctx, 0);
  for (size_t l = 0; l < t.primes.size(); ++l) {
    uint64_t q = t.primes[l], x = a.urem(q), y = b.urem(q);
    if (re >> 63 && x)
      x = q - x;
    if (im >> 63 && y)
      y = q - y;
    y = U128(y) * twiddles[l * t.n + 1] % q;
    std::fill_n(out + l * t.n, t.n / 2, (x + y) % q);
    std::fill_n(out + l * t.n + t.n / 2, t.n / 2, (x + q - y) % q);
  }
  return nullptr;
}

template <class Word> bool canonical(const Task &t, const Word *out) {
  for (auto q : t.primes) {
    if (*std::max_element(out, out + t.n) >= q)
      return false;
    out += t.n;
  }
  return true;
}

// Saturate once signed i64 implies the strict centered bound automatically.
bool fullCapacity(const Task &t, U128 &modulus) {
  modulus = 1;
  for (size_t i = 0; i < t.qCount; ++i) {
    modulus *= t.primes[i];
    if (modulus >= U128(1) << 64)
      return true;
  }
  return false;
}

const char *online(const Task &t, const uint8_t *raw, size_t length, const HefraRnsContext *ctx,
                   uint8_t *output, HefraCompilerStatus &status) {
  const bool joint = t.qCount != t.primes.size();
  U128 modulus;
  bool full = fullCapacity(t, modulus);
  if (joint && !full)
    return "insufficient QP plaintext capacity";
  // The runtime expects planar, aligned doubles. Compact f64 inputs are
  // zero-extended, never broadcast (distinct from a template monomial).
  std::vector<double> slots(t.flags & Complex ? t.n : t.n / 2);
  double *im = nullptr;
  if (t.flags & Complex) {
    im = slots.data() + t.n / 2;
    for (size_t i = 0; i < t.n / 2; ++i) {
      std::memcpy(&slots[i], raw + 16 * i, 8);
      std::memcpy(im + i, raw + 16 * i + 8, 8);
    }
  } else {
    std::memcpy(slots.data(), raw, length);
  }
  // The optional coefficient result is unnecessary for a full-capacity
  // Q-only basis unless replay was requested. Coeff-only tasks still need
  // a correctly sized disposable NTT row of the selected residue width.
  std::vector<int64_t> coeff;
  std::unique_ptr<uint8_t[]> ntt;
  HefraRnsCall call{};
  call.abi_version = HEFRA_DISPATCH_ABI_VERSION;
  call.struct_size = sizeof(call);
  call.op = HEFRA_RNS_ONLINE_ENCODE;
  call.a = slots.data();
  call.b = im;
  std::memcpy(&call.scale, &t.scaleBits, 8);
  if (t.kind == Coeff) {
    ntt.reset(new uint8_t[t.n * t.width]);
    call.out = ntt.get();
    call.out1 = output;
  } else {
    call.out = output;
    if (!full || joint || (t.flags & Replay)) {
      coeff.resize(t.n);
      call.out1 = coeff.data();
    }
  }
  int rc = hefra_rns_cpu(ctx, &call);
  if (rc == HEFRA_STATUS_OUT_OF_MEMORY) {
    status = HEFRA_COMPILER_MEMORY_LIMIT;
    return "cannot allocate CPU RNS encoding scratch";
  }
  if (rc == HEFRA_STATUS_UNSUPPORTED)
    return "cannot certify CKKS rounding to signed i64";
  if (rc)
    return "CPU ONLINE_ENCODE failed; expected finite CKKS slots and representable signed i64 coefficients";
  if (coeff.empty())
    return nullptr;
  uint64_t peak = 0;
  for (int64_t c : coeff)
    peak = std::max(peak, c < 0 ? 0 - uint64_t(c) : uint64_t(c));
  if (!full && 2 * U128(peak) >= modulus)
    return "bootstrap plaintext exceeds centered capacity";
  // Compare integers, not double(peak), which rounds near the i64 limits.
  if (joint && call.scale < 0x1p62 && peak > uint64_t(2 * call.scale))
    return "QP PT coefficient bound";
  if (joint || (t.flags & Replay)) {
    std::unique_ptr<uint8_t[]> replay(new uint8_t[t.size]);
    call.op = HEFRA_RNS_COEFF_TO_NTT;
    call.a = coeff.data();
    call.b = call.out1 = nullptr;
    call.out = replay.get();
    if (hefra_rns_cpu(ctx, &call) || std::memcmp(output, replay.get(), t.size))
      return "COEFF_TO_NTT replay mismatch";
  }
  return nullptr;
}
} // namespace

const char *Encoder::encode(const Task &t, llvm::ArrayRef<uint8_t> input, HefraCompilerStatus &status) {
  uint32_t format = t.width == 4 ? HEFRA_FORMAT_CANONICAL_U32_LE : HEFRA_FORMAT_CANONICAL_U64_LE;
  if (!plan || hefra_rns_degree(plan.get()) != t.n || hefra_rns_format(plan.get()) != format ||
      hefra_rns_limbs(plan.get()) != t.primes.size() ||
      !std::equal(t.primes.begin(), t.primes.end(), hefra_rns_primes(plan.get()))) {
    plan.reset();
    payload.reset();
    size = 0;
    HefraRnsContext *ctx = nullptr;
    int rc = hefra_rns_create(t.n, t.primes.size(), t.primes.data(), format, &ctx);
    if (rc) {
      status = rc == HEFRA_STATUS_OUT_OF_MEMORY ? HEFRA_COMPILER_MEMORY_LIMIT : HEFRA_COMPILER_INVALID_ARGUMENT;
      return "cannot initialize CPU RNS encoder: invalid basis or insufficient memory";
    }
    plan.reset(ctx);
  }
  if (size != t.size) {
    payload.reset();
    size = 0;
    payload.reset(new uint8_t[t.size]);
    size = t.size;
  }
  auto *raw = input.data();
  auto *out32 = reinterpret_cast<uint32_t *>(payload.get());
  auto *out64 = reinterpret_cast<uint64_t *>(payload.get());
  const char *error = nullptr;
  if (t.kind == Scalar)
    error = t.width == 4 ? scalar(t, raw, plan.get(), out32) : scalar(t, raw, plan.get(), out64);
  else
    error = online(t, raw, input.size(), plan.get(), payload.get(), status);
  if (!error && t.kind != Coeff && !(t.width == 4 ? canonical(t, out32) : canonical(t, out64)))
    return "noncanonical NTT residue";
  return error;
}
} // namespace hefra::compiler::offline
