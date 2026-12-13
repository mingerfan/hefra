#include "hefra_rt/bundle.h"
#include "hefra_rt/channel.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace {
[[noreturn]] void fail(int line, const char *expr, const char *why = "") {
  std::fprintf(stderr, "%s:%d: %s %s\n", __FILE__, line, expr, why);
  std::abort();
}
#define CHECK(expr) do { if (!(expr)) fail(__LINE__, #expr); } while (false)
#define OK(expr) do { const auto s_ = (expr); if (s_.code != HEFRA_STATUS_OK) \
  fail(__LINE__, #expr, s_.message); } while (false)
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
#define CUDA_OK(expr) do { const auto e_ = (expr); if (e_ != cudaSuccess) \
  fail(__LINE__, #expr, cudaGetErrorString(e_)); } while (false)
#endif

static_assert(HEFRA_COLLECTIVE_GATHER_LIMBS == 4);
static_assert(hefra::rt::channel::gather_limb_rows(UINT32_MAX, 2, 0) == 2147483648u);
static_assert(hefra::rt::channel::gather_limb_rows(UINT32_MAX, 2, 1) == 2147483647u);

void check_bytes(const HefraChannelBytes &m, const HefraChannelBytes &expected) {
  CHECK(m.cpu_copy == expected.cpu_copy && m.local_d2d == expected.local_d2d && m.p2p == expected.p2p);
  CHECK(m.d2h == expected.d2h && m.h2d == expected.h2d);
}

template <class T>
void gather(uint32_t backend, uint32_t n, uint32_t limbs, uint32_t root, const int32_t *devices = nullptr) {
  constexpr uint32_t fmt = sizeof(T) == 4 ? HEFRA_FORMAT_CANONICAL_U32_LE : HEFRA_FORMAT_CANONICAL_U64_LE;
  constexpr T canary = std::numeric_limits<T>::max();
  const size_t coeffs = devices ? 65537 : 7; // cross a 256 KiB staging boundary inside each CUDA row
  const size_t payload = limbs * coeffs * sizeof(T);
  std::vector<T> result(limbs * coeffs + 2, canary), expected(result);
  std::vector<std::vector<T>> inputs(n);
  std::vector<HefraChannelRank> ranks(n);
  size_t local = 0;
  for (uint32_t r = 0; r < n; ++r) {
    auto &input = inputs[r];
    for (uint32_t l = r; l < limbs; l += n) {
      for (size_t i = 0; i < coeffs; ++i) {
        T x = static_cast<T>((sizeof(T) == 8 ? UINT64_C(1) << 47 : 0) + 1 + l * coeffs + i);
        input.push_back(x);
        expected[1 + l * coeffs + i] = x;
      }
    }
    if (r == root) local = input.size() * sizeof(T);
    // Some ranks expose the entire padded allocation, others only their valid prefix.
    if (r % 2 && !input.empty()) input.resize((limbs / n + (limbs % n != 0)) * coeffs, canary);
    const uint32_t unused_format = r % 2 ? fmt : 0;
    ranks[r] = {input.empty() ? nullptr : input.data(), r == root ? result.data() + 1 : nullptr,
                input.size() * sizeof(T), r == root ? payload : 0, input.empty() ? unused_format : fmt,
                r == root ? fmt : unused_format, nullptr};
  }
  HefraChannel *h = nullptr;
  OK(hefra_channel_create(backend, n, devices, fmt, &h));
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
  std::vector<void *> sends(n);
  std::vector<cudaEvent_t> ready(n);
  T *out = nullptr;
  if (devices) {
    for (uint32_t r = 0; r < n; ++r) {
      CUDA_OK(cudaSetDevice(devices[r]));
      auto &rank = ranks[r];
      if (rank.send) {
        CUDA_OK(cudaMalloc(&sends[r], rank.send_bytes));
        CUDA_OK(cudaMemcpyAsync(sends[r], rank.send, rank.send_bytes, cudaMemcpyHostToDevice));
        rank.send = sends[r];
      }
      if (r == root) {
        CUDA_OK(cudaMalloc(&out, result.size() * sizeof(T)));
        CUDA_OK(cudaMemsetAsync(out, 0xff, result.size() * sizeof(T)));
        rank.recv = out + 1;
      }
      CUDA_OK(cudaEventCreateWithFlags(&ready[r], cudaEventDisableTiming));
      CUDA_OK(cudaEventRecord(ready[r]));
      rank.ready_event = ready[r];
    }
  }
#endif
  HefraCollective c{0, HEFRA_COLLECTIVE_GATHER_LIMBS, root, n, limbs, coeffs, nullptr, ranks.data()};
  HefraChannelBytes m{};
  OK(hefra_channel_collective(h, &c, &m));
  if (backend == HEFRA_CHANNEL_CPU_SIM) check_bytes(m, {payload, 0, 0, 0, 0});
  if (backend == HEFRA_CHANNEL_P2P) check_bytes(m, {0, local, payload - local, 0, 0});
  if (backend == HEFRA_CHANNEL_HOST_STAGED) check_bytes(m, {0, 0, 0, payload, payload});
  OK(hefra_channel_destroy(&h));
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
  if (devices) {
    CUDA_OK(cudaSetDevice(devices[root]));
    CUDA_OK(cudaMemcpy(result.data(), out, result.size() * sizeof(T), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaFree(out));
    for (uint32_t r = 0; r < n; ++r) {
      CUDA_OK(cudaSetDevice(devices[r]));
      CUDA_OK(cudaEventDestroy(ready[r]));
      if (sends[r]) CUDA_OK(cudaFree(sends[r]));
    }
  }
#endif
  CHECK(result == expected);
}

void invalid_gathers() {
  constexpr uint32_t fmt = HEFRA_FORMAT_CANONICAL_U64_LE;
  HefraChannel *h = nullptr;
  OK(hefra_channel_create(HEFRA_CHANNEL_CPU_SIM, 3, nullptr, fmt, &h));
  uint64_t a[]{11, 12}, b[]{21, 22};
  std::array<uint64_t, 6> out{};
  std::array<HefraChannelRank, 3> ranks{{{a, nullptr, sizeof(a), 0, fmt, 0, nullptr},
                                       {b, out.data(), sizeof(b), 32, fmt, fmt, nullptr}, {}}};
  HefraCollective valid{0, HEFRA_COLLECTIVE_GATHER_LIMBS, 1, 3, 2, 2, nullptr, ranks.data()};
  auto reject = [&](auto mutate) {
    auto r = ranks;
    HefraCollective c = valid;
    c.ranks = r.data();
    mutate(c, r);
    HefraChannelBytes m{1, 2, 3, 4, 5};
    CHECK(hefra_channel_collective(h, &c, &m).code == HEFRA_STATUS_INVALID_ARGUMENT);
    check_bytes(m, {});
    CHECK(std::all_of(out.begin(), out.end(), [](uint64_t x) { return x == 0; }));
  };
  reject([](auto &c, auto &) { c.root = c.rank_count; });
  reject([](auto &c, auto &) { c.limbs = 0; });
  reject([](auto &c, auto &) { c.coeffs = UINT64_MAX; });
  reject([&](auto &c, auto &) { c.moduli = a; });
  reject([](auto &, auto &r) { --r[0].send_bytes; });
  reject([](auto &, auto &r) { --r[1].recv_bytes; });
  reject([](auto &, auto &r) { r[1].send_bytes = UINT64_MAX; });
  reject([](auto &, auto &r) { r[1].recv_format = 0; });
  reject([](auto &, auto &r) { r[0].send_format = HEFRA_FORMAT_CANONICAL_U32_LE; });
  reject([](auto &, auto &r) { r[0].recv_format = HEFRA_FORMAT_CANONICAL_U32_LE; });
  reject([](auto &, auto &r) { r[2].send_format = HEFRA_FORMAT_I64_LE; });
  reject([&](auto &, auto &r) { r[2].send = a; });
  reject([](auto &, auto &r) { r[2].send_bytes = 8; });
  reject([&](auto &, auto &r) { r[0].recv = b; });
  reject([](auto &, auto &r) { r[0].recv_bytes = 8; });
  reject([](auto &, auto &r) { r[2].ready_event = r.data(); });
  reject([](auto &, auto &r) { r[1].recv = r.data(); });
  reject([](auto &, auto &r) { r[1].send = r[1].recv; });
  reject([&](auto &, auto &r) { r[0].send = out.data() + 3; }); // overlaps last word, different rank
  reject([&](auto &, auto &r) { r[1].recv = reinterpret_cast<char *>(out.data()) + 1; });
  OK(hefra_channel_collective(h, &valid, nullptr)); // failures consumed no sequence IDs
  CHECK((out == std::array<uint64_t, 6>{11, 12, 21, 22, 0, 0}));
  CHECK(hefra_channel_collective(h, &valid, nullptr).code == HEFRA_STATUS_INVALID_ARGUMENT); // replay
  OK(hefra_channel_destroy(&h));
}

void hcg1() {
  static constexpr char plan[] =
      R"({"collective_table_id":2,"feature_bits":"0","numerical_status":"Unknown","residue_format":"canonical_u32_le",)"
      R"("resources":{"arena_alignment":64,"arena_bytes":"48","device_kind":"cpu","event_capacity":8,)"
      R"("logical_ranks":[9,6,2],"queue_count":1,"staging_chunk_bytes":"0","staging_chunks":0,"target_sm":0,)"
      R"("transport":"host_staged","workspace_bytes":"16"},"version":1})";
  using Operands = std::array<HefraCollectiveOperand, 3>;
  auto verify = [&](uint32_t limbs, const Operands &ops, bool valid, uint32_t root = 2, uint64_t coeffs = 2) {
    std::vector<uint8_t> bytes{'H', 'C', 'G', '1'};
    auto le = [&](uint64_t x, unsigned n = 4) {
      for (unsigned i = 0; i < n; ++i) bytes.push_back(uint8_t(x >> (8 * i)));
    };
    le(1); le(0); le(1);
    le(4); le(root); le(limbs); le(0); le(coeffs, 8);
    for (auto &o : ops) {
      le(o.send_resource); le(o.recv_resource); le(o.send_offset, 8); le(o.recv_offset, 8);
    }
    HefraBundleSection sections[] = {
        {HEFRA_SECTION_PLAN_META, 1, 1, reinterpret_cast<const uint8_t *>(plan), sizeof(plan) - 1},
        {HEFRA_SECTION_RODATA, 2, 1, bytes.data(), bytes.size()}};
    uint8_t *file = nullptr;
    size_t size = 0;
    auto s = hefra_bundle_serialize(sections, 2, &file, &size);
    if (!valid) {
      CHECK(s.code == HEFRA_STATUS_VERIFICATION_FAILED && !file && !size);
      return;
    }
    OK(s);
    HefraVerifiedBundle *bundle = nullptr;
    OK(hefra_bundle_verify(file, size, 0, &bundle));
    auto *table = hefra::rt::collective_table(*bundle, 1);
    CHECK(table && table->groups.size() == 1 && table->records.size() == 1);
    const auto &g = table->groups.front();
    CHECK(&g == &table->collective(0));
    for (unsigned dst = 0; dst < 3; ++dst) {
      const auto active = (1u << std::min(3u, limbs)) - 1;
      CHECK(table->peer_sources[dst] == (dst == root ? active & ~(1u << dst) : 0));
    }
    CHECK(g.op == HEFRA_COLLECTIVE_GATHER_LIMBS && g.root == root && g.limbs == limbs && g.coeffs == coeffs);
    CHECK(!g.moduli && g.operand_count == 3 && g.operands[root].recv_offset == ops[root].recv_offset);
    hefra_bundle_destroy(bundle);
    hefra_bundle_free(file);
  };
  // Two full workspace inputs. Root 2's single row and canonical output fit
  // exactly in one arena; treating its send as padded would cause overlap.
  Operands ops{{{1, 0, 0, 0}, {1, 0, 0, 0}, {0, 0, 0, 8}}};
  verify(5, ops, true);
  verify(5, ops, false, 3);
  verify(5, ops, false, 2, UINT64_MAX);
  auto reject = [&](uint32_t limbs, auto mutate) {
    auto bad = ops;
    mutate(bad);
    verify(limbs, bad, false);
  };
  reject(5, [](auto &o) { o[0].recv_resource = 1; });
  reject(5, [](auto &o) { o[0].recv_offset = 4; });
  reject(5, [](auto &o) { o[1].send_offset = 4; }); // exceeds workspace
  reject(5, [](auto &o) { o[2].recv_offset = 4; }); // overlaps local input
  reject(5, [](auto &o) { o[2].recv_offset = 12; }); // exceeds arena
  ops[2] = {}; // empty source, but (arena, 0) is a real root destination
  verify(2, ops, true);
  reject(2, [](auto &o) { o[2].send_resource = 1; });
  reject(2, [](auto &o) { o[2].send_offset = 4; });
  ops[1] = {}; // idle non-root has neither send rows nor a required link
  verify(1, ops, true);
}

#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
void cuda_gathers() {
  int devices = 0;
  const auto e = cudaGetDeviceCount(&devices);
  if (e == cudaErrorNoDevice || (e == cudaSuccess && !devices)) return;
  CUDA_OK(e);
  const int32_t mapping[] = {1, 0};
  for (auto backend : {HEFRA_CHANNEL_HOST_STAGED, HEFRA_CHANNEL_P2P}) {
    if (devices < 2) {
      gather<uint32_t>(backend, 1, 3, 0, mapping + 1);
      continue;
    }
    if (backend == HEFRA_CHANNEL_P2P) {
      int a = 0, b = 0;
      CUDA_OK(cudaDeviceCanAccessPeer(&a, 0, 1));
      CUDA_OK(cudaDeviceCanAccessPeer(&b, 1, 0));
      if (!a || !b) continue;
    }
    gather<uint32_t>(backend, 2, 5, 1, mapping);
    gather<uint64_t>(backend, 2, 1, 1, mapping);
  }
}
#endif
} // namespace

int main() {
  // Every possible root, including roots with no input rows, idle ranks and uneven tails.
  for (uint32_t n = 1; n <= 4; ++n)
    for (uint32_t root = 0; root < n; ++root)
      for (uint32_t limbs = 1; limbs <= 2 * n + 1; ++limbs) {
        gather<uint32_t>(HEFRA_CHANNEL_CPU_SIM, n, limbs, root);
        gather<uint64_t>(HEFRA_CHANNEL_CPU_SIM, n, limbs, root);
      }
  invalid_gathers();
  hcg1();
#if defined(HEFRA_ENABLE_CUDA) && HEFRA_ENABLE_CUDA
  cuda_gathers();
#endif
}
