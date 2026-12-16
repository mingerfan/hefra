// Build this fixture as a CPU ELF, offline exact-SM CUBINs, and a standalone
// test driver. Only the images (inside the bundle) are needed at session open.
#include <stdint.h>

#if defined(__CUDACC__)
#define KERNELS(T, bits)                                                                                           \
  extern "C" __global__ void init##bits(T *p, uint64_t n, uint64_t seed) {                                         \
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;                                                            \
    if (i < n) p[i] = seed + i;                                                                                    \
  }                                                                                                                \
  extern "C" __global__ void add##bits(const T *in, const T *p, const T *weight, T *out, uint64_t n) {             \
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;                                                            \
    if (i < n) out[i] = in[i] + p[i] + weight[i];                                                                  \
  }
KERNELS(uint32_t, 32)
KERNELS(uint64_t, 64)

// A blocking collective cannot pass this rendezvous: the VM only submits
// the independent opener AFTER collective_async returns. Bound a regression
// rather than hanging the device; a timeout leaves an unmistakable failure.
extern "C" __global__ void rendezvous(unsigned *gate, unsigned *send, uint64_t open) {
  if (open) {
    atomicExch(gate, 1u);
    return;
  }
  auto start = clock64();
  while (!atomicAdd(gate, 0u)) {
    if (clock64() - start > 1500000000ULL) {
      *send = 1;
      return;
    }
  }
  *send = 42;
}

#elif defined(HEFRA_TEST_CPU_IMAGE)
#include "hefra_rt/bundle.h"
namespace {
template <class T, bool init> int32_t kernel(const HefraCpuDispatchState *d, const HefraCpuWorkgroupState *wg) {
  const unsigned i = wg->workgroup_id[0];
  if (i >= d->constants[0]) return 0;
  auto ptr = [&](unsigned j) { return static_cast<T *>(d->binding_ptrs[j]); };
  if constexpr (init)
    ptr(0)[i] = T(d->constants[1] + i);
  else
    ptr(3)[i] = ptr(0)[i] + ptr(1)[i] + ptr(2)[i];
  return 0;
}
const uint8_t access[]{HEFRA_BINDING_RO, HEFRA_BINDING_RO, HEFRA_BINDING_RO, HEFRA_BINDING_RW};
template <class T> HefraCpuKernelMeta meta(const char *name, bool init) {
  constexpr uint8_t fmt = sizeof(T) == 4 ? HEFRA_FORMAT_CANONICAL_U32_LE : HEFRA_FORMAT_CANONICAL_U64_LE;
  static const uint8_t formats[]{fmt, fmt, fmt, fmt};
  static const uint32_t align[]{sizeof(T), sizeof(T), sizeof(T), sizeof(T)};
  return {name,
          init ? kernel<T, true> : kernel<T, false>,
          init ? 1u : 4u,
          init ? 2u : 1u,
          init ? access + 3 : access,
          formats,
          align,
          {1, 1, 1},
          0,
          0,
          0,
          nullptr};
}
const HefraCpuKernelMeta kernels[]{meta<uint32_t>("init32", true), meta<uint32_t>("add32", false),
                                   meta<uint64_t>("init64", true), meta<uint64_t>("add64", false)};
#if defined(__aarch64__)
constexpr auto profile = HEFRA_CPU_BASELINE_AARCH64;
#else
constexpr auto profile = HEFRA_CPU_BASELINE_X86_64;
#endif
const HefraCpuExportTable exports{1, sizeof(exports), profile, 4, 0, kernels};
} // namespace
extern "C" __attribute__((visibility("default"))) const HefraCpuExportTable *hefra_cpu_executable_query_v1() {
  return &exports;
}

#else // test driver
#include "hefra_rt/bundle.h"
#include "hefra_rt/channel.h"
#include "hefra_rt/vm.h"
#if HEFRA_ENABLE_CUDA
#include <cuda.h>
#endif
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Bytes = std::vector<uint8_t>;
using Digest = std::array<uint8_t, 32>;
using std::to_string;
constexpr unsigned limbs = 2, coeffs = 16, elements = limbs * coeffs;
constexpr uint32_t logical[]{0, 1, 2};
#if defined(__aarch64__)
constexpr auto profile = HEFRA_CPU_BASELINE_AARCH64;
#else
constexpr auto profile = HEFRA_CPU_BASELINE_X86_64;
#endif
void check(bool ok, const std::string &message) {
  if (!ok) throw std::runtime_error(message);
}
void must(HefraStatus s) { check(!s.code, s.message); }
Bytes text(const std::string &s) { return {s.begin(), s.end()}; }
Bytes image(const char *path) {
  std::ifstream f(path, std::ios::binary);
  check(f.good(), std::string("cannot read test image ") + path);
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}
void le(Bytes &b, uint64_t x, unsigned n) {
  for (unsigned i = 0; i < n; ++i) b.push_back(uint8_t(x >> (8 * i)));
}
void set_word(Bytes &b, size_t offset, uint64_t x, unsigned width) {
  for (unsigned i = 0; i < width; ++i) b.at(offset + i) = uint8_t(x >> (8 * i));
}
void fields(Bytes &b, std::initializer_list<uint32_t> xs) {
  for (auto x : xs) le(b, x, 4);
}
void name(Bytes &b, const std::string &s) {
  b.push_back(uint8_t(s.size()));
  b.insert(b.end(), s.begin(), s.end());
}
Digest sha(const Bytes &b) {
  Digest d;
  must(hefra_bundle_sha256(b.data(), b.size(), d.data()));
  return d;
}
std::string hex(const Digest &d) {
  std::string s;
  for (uint8_t x : d) {
    char buf[3];
    std::snprintf(buf, sizeof(buf), "%02x", unsigned(x));
    s += buf;
  }
  return s;
}
std::string quoted(uint64_t x) { return '"' + to_string(x) + '"'; }
HefraBundleSection section(uint32_t kind, uint32_t id, const Bytes &b) { return {kind, id, 8, b.data(), b.size()}; }
HefraStatus encode(const std::vector<HefraBundleSection> &sections, Bytes &file) {
  uint8_t *p;
  size_t n;
  auto s = hefra_bundle_serialize(sections.data(), uint32_t(sections.size()), &p, &n);
  std::unique_ptr<uint8_t, decltype(&hefra_bundle_free)> owner(p, hefra_bundle_free);
  if (!s.code) file.assign(p, p + n);
  return s;
}

// The public serializer refuses to produce malformed metadata. Build a correctly
// hashed HFR0 envelope independently so the negative tests reach bundle_verify
// (rather than accidentally passing on a serializer or checksum error).
HefraStatus verify_wire(const std::vector<HefraBundleSection> &sections) {
  Bytes toc, body;
  const size_t start = 64 * (1 + sections.size());
  for (const auto &s : sections) {
    body.resize((body.size() + 7) & ~size_t(7));
    fields(toc, {s.kind, s.id});
    le(toc, start + body.size(), 8);
    le(toc, s.length, 8);
    fields(toc, {8, 0});
    Digest d;
    must(hefra_bundle_sha256(s.data, s.length, d.data()));
    toc.insert(toc.end(), d.begin(), d.end());
    body.insert(body.end(), s.data, s.data + s.length);
  }
  Bytes file = text("HFR0");
  le(file, 1, 4);
  le(file, start + body.size(), 8);
  le(file, 64, 8);
  fields(file, {uint32_t(sections.size()), 0});
  auto d = sha(toc);
  file.insert(file.end(), d.begin(), d.end());
  file.insert(file.end(), toc.begin(), toc.end());
  file.insert(file.end(), body.begin(), body.end());
  HefraVerifiedBundle *v = nullptr;
  auto st = hefra_bundle_verify(file.data(), file.size(), 0, &v);
  hefra_bundle_destroy(v);
  return st;
}

struct Layout {
  unsigned ranks, width, sm;
  uint32_t transport; // NONE for implicit single rank
  bool indexed = false;
  bool streaming = false; // unique export with repeated 1 MiB file loads
  unsigned param_bytes() const { return streaming ? 1u << 20 : bytes(); }
  bool domain() const { return transport != HEFRA_PLAN_TRANSPORT_NONE; }
  bool probe() const { return transport == HEFRA_PLAN_P2P && width == 4; }
  unsigned base_sites() const { return 4 * ranks + (probe() ? 2 : 0); }
  unsigned bytes() const { return elements * width; }
  unsigned arena() const { return (1 + ranks) * bytes(); }
  unsigned workspace() const { return (2 * ranks + 1) * bytes(); }
  unsigned send(unsigned rank) const { return (rank + 1) * bytes(); }
  unsigned recv(unsigned op, unsigned rank) const {
    // Per-rank workspace: a broadcast, N gathered payloads, then a reduction.
    unsigned start = op == HEFRA_COLLECTIVE_BROADCAST ? 0 : op == HEFRA_COLLECTIVE_ALL_GATHER ? 1 : 1 + ranks;
    return (rank + start) * bytes();
  }
  uint64_t prime(unsigned limb) const {
    if (width == 4) return limb ? 4267442177ULL : 998244353; // second row needs a 33-bit sum
    return limb ? (UINT64_C(1) << 58) - 57 : (UINT64_C(1) << 59) - 55;
  }
  uint64_t seed(unsigned rank) const { return (width == 8 ? UINT64_C(1) << 34 : 0) + 13 * rank + 7; }
  std::string residue() const { return width == 4 ? "canonical_u32_le" : "canonical_u64_le"; }
  uint8_t fmt() const { return width == 4 ? HEFRA_FORMAT_CANONICAL_U32_LE : HEFRA_FORMAT_CANONICAL_U64_LE; }
  uint8_t dtype() const { return width == 4 ? HEFRA_DTYPE_U32 : HEFRA_DTYPE_U64; }
  std::string entry(bool init) const { return std::string(init ? "init" : "add") + to_string(8 * width); }
};
constexpr unsigned nparams = 4;
unsigned ordinal(unsigned rank, unsigned pass) { return (rank + pass) % nparams; }
uint64_t weight(unsigned param, unsigned i) { return (param + 1) * 23 + i * (param + 2); }
struct CloseFile {
  void operator()(FILE *f) const { std::fclose(f); }
};
struct Parameters {
  std::unique_ptr<FILE, CloseFile> files[nparams];
  std::string paths[nparams];
  HefraSessionMount mounts[nparams];
  Bytes index, manifest;
  explicit Parameters(const Layout &l) {
    const std::string n = quoted(l.param_bytes());
    std::string entries;
    for (unsigned j = 0; j < nparams; ++j) {
      Bytes b;
      for (unsigned i = 0; i < elements; ++i) le(b, weight(j, i), l.width);
      b.resize(l.param_bytes());
      files[j].reset(std::tmpfile());
      auto *f = files[j].get();
      check(f && std::fwrite(b.data(), b.size(), 1, f) == 1 && !std::fflush(f), "parameter temp file");
      paths[j] = "/proc/self/fd/" + to_string(fileno(f));
      mounts[j] = {paths[j].c_str(), j, HEFRA_FORMAT_RAW_BYTES};
      if (j) entries += ',';
      entries += "{\"byte_length\":" + n + ",\"content_id\":\"" + hex(sha(b)) +
                 "\",\"scope\":\"raw\",\"slot_bytes\":" + n + ",\"spans\":[{\"byte_length\":" + n +
                 ",\"dst_byte_offset\":\"0\",\"src_byte_offset\":\"0\"}]}";
    }
    index = text("{\"entries\":[" + entries + "],\"feature_bits\":\"0\",\"residue_format\":\"" + l.residue() +
                 "\",\"version\":1}");
    must(encode({section(9, 9, index)}, manifest));
  }
};

// No native structs/padding on the wire. Each site's count controls all its
// binding minima. The second u64 initializer word does not fit in 32 bits.
Bytes hds_header(const Layout &l, unsigned version, unsigned sites) {
  auto b = text("HDS1");
  fields(b, {version, 0, sites});
  le(b, l.sm ? 0 : profile, 8);
  return b;
}
struct Span {
  unsigned resource, offset;
};
void site(Bytes &b, const Layout &l, bool init, unsigned rank, unsigned flags, std::initializer_list<Span> spans,
          std::initializer_list<uint64_t> constants) {
  unsigned base = !l.sm && l.width == 8 ? 2 : 0;
  fields(b, {6, base + !init, rank, 0, elements, 1, 1, 1, 1, 1, 0, init ? 2u : 1u, unsigned(spans.size()), flags});
  for (auto s : spans) {
    fields(b, {s.resource, l.fmt()});
    le(b, s.offset, 8);
    le(b, l.bytes(), 8);
    le(b, 0, 8);
    le(b, l.width, 8);
    fields(b, {0, 0});
  }
  name(b, l.entry(init));
  for (auto c : constants) le(b, c, 8);
}
constexpr unsigned embedded = HEFRA_SITE_FLAG_STATIC_CONSTANTS, init_only = HEFRA_SITE_FLAG_INIT_ONLY;
Bytes schedule(const Layout &l) {
  auto b = hds_header(l, l.indexed ? 4 : 3, l.base_sites());
  // Pass 2 reuses pass 0's descriptors but with newly loaded weights in slot 0.
  if (l.indexed) fields(b, {l.base_sites() - l.ranks, 0});
  for (unsigned pass = 0; pass < (l.indexed ? 2u : 3u); ++pass)
    for (unsigned r = 0; r < l.ranks; ++r) {
      const unsigned dst = l.send(r);
      site(b, l, false, r, embedded,
           {{0, pass % 2 ? dst : 0}, {HEFRA_RESOURCE_PERSISTENT, 0}, {2 + pass % 2, 0}, {0, pass % 2 ? 0 : dst}},
           {elements});
    }
  for (unsigned r = 0; r < l.ranks; ++r)
    site(b, l, true, r, embedded | init_only, {{HEFRA_RESOURCE_PERSISTENT, 0}}, {elements, l.seed(r)});
  if (l.probe()) {
    const unsigned root = l.ranks - 1;
    for (unsigned open : {0u, 1u}) {
      fields(b, {6, 2, root, open ? 2u : 0u, 1, 1, 1, 1, 1, 1, 0, 1, 2, embedded});
      for (unsigned off : {0u, l.send(root)}) {
        fields(b, {0, l.fmt()});
        for (unsigned x : {off, 4u, 4u, 0u}) le(b, x, 8);
        fields(b, {0, 0});
      }
      name(b, "rendezvous");
      le(b, open, 8);
    }
  }
  if (l.indexed) {
    set_word(b, 28, b.size() - 32, 4);
    for (unsigned group : {0, 1, 0, 2})
      for (unsigned r = 0; r < l.ranks; ++r) le(b, group * l.ranks + r, 4);
    if (l.probe()) fields(b, {3 * l.ranks, 3 * l.ranks + 1});
  }
  return b;
}
Bytes hck(const Layout &l) {
  auto b = text("HCK1");
  fields(b, {1, 0, l.sm, 0, l.probe() ? 3u : 2u});
  for (bool init : {true, false}) {
    unsigned n = init ? 1 : 4;
    fields(b, {n, init ? 2u : 1u, 1, 1, 1, 0, 0, 0});
    b.insert(b.end(), n - 1, HEFRA_BINDING_RO);
    b.push_back(HEFRA_BINDING_RW);
    b.insert(b.end(), n, l.fmt());
    for (unsigned j = 0; j < n; ++j) le(b, l.width, 4);
    name(b, l.entry(init));
  }
  if (l.probe()) {
    fields(b, {2, 1, 1, 1, 1, 0, 0, 0});
    b.insert(b.end(), {HEFRA_BINDING_RW, HEFRA_BINDING_RW, l.fmt(), l.fmt()});
    fields(b, {4, 4});
    name(b, "rendezvous");
  }
  return b;
}
Bytes groups(const Layout &l) {
  auto b = text("HCG1");
  fields(b, {1, 0, 3});
  for (unsigned op : {HEFRA_COLLECTIVE_BROADCAST, HEFRA_COLLECTIVE_ALL_GATHER, HEFRA_COLLECTIVE_ALL_REDUCE_MOD}) {
    const unsigned root = op == HEFRA_COLLECTIVE_BROADCAST ? l.ranks - 1 : 0;
    fields(b, {op, root, limbs, 0});
    le(b, coeffs, 8);
    if (op == HEFRA_COLLECTIVE_ALL_REDUCE_MOD)
      for (unsigned i = 0; i < limbs; ++i) le(b, l.prime(i), 8);
    for (unsigned r = 0; r < l.ranks; ++r) {
      fields(b, {0, 1});
      le(b, op == HEFRA_COLLECTIVE_BROADCAST && r != root ? 0 : l.send(r), 8);
      le(b, l.recv(op, r), 8);
    }
  }
  return b;
}

void transfer_record(Bytes &b, unsigned src, unsigned dst, Span from, Span to, uint64_t bytes) {
  fields(b, {5, src, dst, from.resource, to.resource, 0});
  for (uint64_t x : {uint64_t(from.offset), uint64_t(to.offset), bytes}) le(b, x, 8);
}

// Tiny assembler for straight-line calls with immediate i64 arguments. Keep
// the whole async graph in one VM invoke (no implicit drains between edges).
enum Import : uint8_t { Range, Load, Join, Upload, Download, C1, LoadOn, Collective, Copy };
const char *const grants[]{"hal.dispatch_range_async", "param.load_slot_async",  "hal.fence_join",
                           "hal.upload_rank",          "hal.download_like_rank", "hal.dispatch_c1",
                           "param.load_slot_async_on", "hal.collective_async",    "hal.copy_rank"};
unsigned import_count(const Layout &l) { return l.domain() ? std::size(grants) : unsigned(Collective); }
Bytes imports(const Layout &l) {
  auto b = text("HIM1");
  unsigned count = import_count(l);
  b.push_back(count);
  const uint8_t nargs[]{4, 5, 3, 5, 4, 2, 6, 3, 8};
  for (unsigned j = 0; j < count; ++j) {
    name(b, grants[j]);
    uint8_t in = j == Upload || j == Download, out = j == Download;
    b.insert(b.end(), {nargs[j], in, 0, out});
    b.insert(b.end(), in + out, HEFRA_REF_HOST_VIEW);
    for (unsigned i = 0; i < unsigned(in + out); ++i) {
      b.insert(b.end(), {l.dtype(), 1});
      le(b, elements, 8);
    }
  }
  return b;
}
struct Body : Bytes {
  void call(uint8_t fn, std::initializer_list<uint64_t> args, std::initializer_list<unsigned> refs = {}) {
    uint8_t j = 0;
    for (uint64_t x : args) {
      insert(end(), {HEFRA_VM_CONST, j++});
      le(*this, x, 8);
    }
    insert(end(), {HEFRA_VM_CALL_IMPORT, fn});
    for (uint8_t i = 0; i < args.size(); ++i) push_back(i);
    for (unsigned r : refs) push_back(r);
  }
};
// Q == queue_count, a wide i64 that narrows to Q0, and signed -1.
constexpr uint64_t invalid_queues[]{3, UINT64_C(1) << 32, UINT64_MAX};
constexpr unsigned last_fence = HEFRA_SESSION_FENCE_SLOTS - 1;
constexpr unsigned bad_group = 4 + std::size(invalid_queues), after_groups = bad_group + 4;
// A static add32/add64 descriptor occupies 56 + 4*48 + 6 + 8 = 262 bytes.
constexpr unsigned oversized_batch = (64u << 20) / 262 + 1;
unsigned probe_fn(const Layout &l) { return (l.domain() ? after_groups : bad_group) + l.indexed; }
Bytes program(const Layout &l) {
  const unsigned n = l.ranks;
  Body init, run, dynamic, wrong_phase;
  init.call(Range, {3 * n, n, 0, 1});
  if (l.streaming) {
    // Four distinct files, but 128 MiB per invoke. The regular graph below
    // does six loads, starting with a FIFO overwrite on the same copy queue.
    init.call(Load, {1, 0, 0, 0, 1});
    for (unsigned i = 0; i < 128 - 3 * n; ++i) run.call(Load, {i % n, 0, 0, 0, 0});
  }
  // Fan independent per-rank submissions into a fresh join slot. Slot zero
  // is the empty dependency; all other slots can be overwritten after use.
  auto fan = [&](unsigned acc, auto submit) {
    unsigned prev = 0;
    for (unsigned r = 0; r < n; ++r) {
      submit(r, 16 + r);
      unsigned dst = r + 1 == n ? acc : 24 + r;
      run.call(Join, {dst, prev, 16 + r});
      prev = dst;
    }
  };
  fan(1, [&](unsigned r, unsigned sig) { run.call(Upload, {r, 0, 0, 0, sig}, {r}); });
  for (unsigned pass = 0; pass < 3; ++pass) {
    // Exercise the legacy copy queue, then explicit queues 0 and 2. Reuse
    // slot 0 only once its first consumer (fence 4) no longer needs it.
    fan(2, [&](unsigned r, unsigned sig) {
      const unsigned param = ordinal(r, pass);
      if (pass == 0) run.call(Load, {r, param, 0, 0, sig});
      else if (pass == 1) run.call(LoadOn, {r, param, 1, 0, 0, sig});
      else run.call(LoadOn, {r, param, 0, 2, 4, sig});
    });
    run.call(Join, {last_fence, pass ? 3 + pass : 1, 2});
    run.call(Range, {pass * n, n, last_fence, 4 + pass});
  }
  unsigned next_ref = n;
  if (l.domain()) {
    for (unsigned group = 0; group < 3; ++group) run.call(Collective, {group, 6, 7 + group});
    for (unsigned r = 0; r < n; ++r)
      for (unsigned g = 0; g < 3; ++g) {
        const unsigned parts = g == 1 ? n : 1;
        for (unsigned src = 0; src < parts; ++src)
          run.call(Download, {r, 1, l.recv(g + 1, r) + src * l.bytes(), 7 + g}, {r, next_ref++});
      }
  } else
    run.call(Download, {0, 0, l.send(0), 6}, {0, next_ref++});
  dynamic.call(C1, {l.indexed ? 2 * n : 0, elements});
  // Valid prefix followed by an init_only site. Neither may be submitted.
  wrong_phase.call(Range, {3 * n - 1, 2, 0, 1});

  auto b = text("HVM1");
  b.insert(b.end(), {uint8_t(probe_fn(l) + l.probe()), 0, 0, 0});
  Bytes bodies;
  auto func = [&](Body body, bool pub, uint8_t args, uint8_t outs) {
    body.push_back(HEFRA_VM_RETURN);
    for (unsigned i = 0; i < outs; ++i) body.push_back(args + i);
    const uint8_t refs = args + outs;
    b.insert(b.end(), {uint8_t(pub), 8, refs, 0, args, 0, outs});
    b.insert(b.end(), args + outs, HEFRA_REF_HOST_VIEW); // signature
    b.insert(b.end(), refs, HEFRA_REF_HOST_VIEW);        // register types
    le(b, body.size(), 4);
    bodies.insert(bodies.end(), body.begin(), body.end());
  };
  func(init, false, 0, 0);
  func(run, true, n, next_ref - n);
  if (l.streaming) {
    b[4] = 2; // omit negative-test exports: there is one inference entry point
    b.insert(b.end(), bodies.begin(), bodies.end());
    return b;
  }
  func(dynamic, true, 0, 0);
  func(wrong_phase, true, 0, 0);
  for (uint64_t queue : invalid_queues) {
    Body bad_queue;
    bad_queue.call(LoadOn, {0, 0, 0, queue, 0, 1});
    func(bad_queue, true, 0, 0);
  }
  if (l.domain()) {
    for (unsigned i = 0; i < 4; ++i) {
      Body bad;
      if (i == 3) bad.call(Collective, {0, 0, 0}); // accepted, no VM signal, still must drain on error
      bad.call(Collective, {i == 0 ? 3u : 0u, i == 1 ? 512u : 0u, i >= 2 ? 512u : 0u});
      func(bad, true, 0, 0);
    }
  }
  if (l.indexed) {
    Body too_large;
    too_large.call(Range, {l.base_sites(), oversized_batch, 0, 1});
    func(too_large, true, 0, 0);
  }
  if (l.probe()) {
    Body probe;
    probe.call(Range, {4 * n, 1, 0, 63});    // hold broadcast root producer on Q0
    probe.call(Collective, {0, 63, 63});     // in-place fence, including remote readers
    probe.call(Collective, {0, 0, 0});       // discard must not break channel sequencing
    probe.call(Collective, {0, 0, 63});      // same group a third time, still pending
    // Submit dependent work on Q1 *before* Q2 opens the gate. The joined
    // signal must protect both the remote reads of root.send (overwrite it
    // from untouched zeroes) and every local receive (save a snapshot).
    unsigned root = n - 1;
    probe.call(Copy, {root, 1, l.recv(HEFRA_COLLECTIVE_ALL_REDUCE_MOD, root), 0, l.send(root), l.bytes(), 63, 0});
    for (unsigned r = 0; r < n; ++r)
      probe.call(Copy, {r, 1, l.recv(HEFRA_COLLECTIVE_BROADCAST, r), 1,
                        l.recv(HEFRA_COLLECTIVE_ALL_REDUCE_MOD, r), l.bytes(), 63, 16 + r});
    probe.call(Range, {4 * n + 1, 1, 0, 0}); // independent Q2 releases Q0
    for (unsigned r = 0; r < n; ++r)
      probe.call(Download, {r, 1, l.recv(HEFRA_COLLECTIVE_ALL_REDUCE_MOD, r), 16 + r}, {0, r + 1});
    func(probe, true, 1, n);
  }
  b.insert(b.end(), bodies.begin(), bodies.end());
  return b;
}
std::string plan(const Layout &l) {
  std::string domain;
  if (l.domain()) {
    domain = "\"logical_ranks\":[";
    for (unsigned i = 0; i < l.ranks; ++i) domain += (i ? "," : "") + to_string(logical[i]);
    domain += "],";
  }
  const std::string span = quoted(l.bytes()), slot = quoted(l.param_bytes());
  return std::string("{") + (l.domain() ? "\"collective_table_id\":12," : "") +
         R"("dispatch_table_id":10,"exec_meta_ids":[6],"feature_bits":"0","imports_id":4,"numerical_status":"Unknown","param_index_id":9,"residue_format":")" +
         l.residue() + R"(","resources":{"arena_alignment":64,"arena_bytes":)" + quoted(l.arena()) +
         ",\"device_kind\":\"" + (l.sm ? "cuda" : "cpu") + "\",\"event_capacity\":64," + domain +
         "\"persistent_bytes\":" + span + ",\"queue_count\":3,\"slot_bytes\":[" + slot + "," + slot +
         "],\"staging_chunk_bytes\":" + slot + ",\"staging_chunks\":2,\"target_sm\":" + to_string(l.sm) +
         (!l.domain()                     ? ""
          : l.transport == HEFRA_PLAN_P2P ? ",\"transport\":\"p2p\""
                                          : ",\"transport\":\"host_staged\"") +
         ",\"workspace_bytes\":" + quoted(l.workspace()) + "},\"version\":1,\"vm_code_id\":3}";
}
struct Bundle {
  Layout l;
  const Bytes &native;
  Parameters params;
  Bytes hds, hcg;
  std::string json;
  Bundle(Layout l, const Bytes &elf)
      : l(l), native(elf), params(l), hds(schedule(l)), hcg(groups(l)), json(plan(l)) {}
  HefraStatus verify() const { return bundle(nullptr); }
  HefraStatus serialize(Bytes &out) const { return bundle(&out); }
private:
  HefraStatus bundle(Bytes *out) const {
    Bytes index{2, 0, 0, 0}, p = text(json), vm = program(l), im = imports(l), meta = hck(l);
    auto x =
        text(std::string("{") + (l.sm ? "\"cuda_meta_id\":11," : "") +
             "\"feature_bits\":\"0\",\"image_id\":7,\"residue_format\":\"" + l.residue() + "\",\"version\":1}");
    std::vector<HefraBundleSection> sections{section(1, 1, index),
                                             section(2, 2, p),
                                             section(3, 3, vm),
                                             section(4, 4, im),
                                             section(5, 10, hds),
                                             section(6, 6, x),
                                             section(l.sm ? 8 : 7, 7, native),
                                             section(9, 9, params.index)};
    if (l.domain()) sections.push_back(section(5, 12, hcg));
    if (l.sm) sections.push_back(section(5, 11, meta));
    return out ? encode(sections, *out) : verify_wire(sections);
  }
};

void replace(std::string &s, const std::string &from, const std::string &to) {
  s.replace(s.find(from), from.size(), to);
}
void indexed_wire_tests(const Bytes &elf) {
  Bundle b({1, 4, 0, HEFRA_PLAN_TRANSPORT_NONE, true}, elf);
  must(b.verify());
  const auto good = b.hds;
  const size_t ids = good.size() - 4 * 4; // [0, 1, 0, 2]
  auto corrupt = [&](size_t offset, uint32_t value, const char *why) {
    b.hds = good;
    set_word(b.hds, offset, value, 4);
    check(b.verify().code, why); // verify_wire hashes each modified section and the TOC
  };
  corrupt(4, 5, "accepted future indexed HDS1 version");
  corrupt(8, 1, "accepted v4 header flags");
  corrupt(12, 0, "accepted empty v4 schedule");
  corrupt(16, 0, "ignored v4 CPU profile");
  corrupt(24, 0, "accepted empty dictionary");
  corrupt(24, 5, "accepted more descriptors than sites");
  corrupt(28, UINT32_MAX, "overflow in descriptor byte count");
  corrupt(32 + 8, 1, "accepted v4 rank outside domain");
  corrupt(32 + 12, 3, "accepted v4 queue outside plan");
  corrupt(32 + 52, embedded | 4, "ignored unknown v4 descriptor flag");
  corrupt(ids - 16, elements + 1, "ignored v4 static binding minimum");
  corrupt(ids + 8, 3, "accepted out-of-range descriptor ID");
  corrupt(ids + 12, 0, "accepted unreferenced descriptor");
  b.hds = good;
  set_word(b.hds, ids + 4, 2, 4);
  set_word(b.hds, ids + 12, 1, 4);
  check(b.verify().code, "accepted out-of-order first uses [0,2,0,1]");
  b.hds = good;
  b.hds.pop_back();
  check(b.verify().code, "accepted truncated descriptor ID");
  b.hds = good;
  b.hds.push_back(0);
  check(b.verify().code, "accepted trailing v4 bytes");
  // Keep 32+D+4*N exact. A reader must not steal a byte from the first ID
  // to finish the last static constant, or accept padding before the IDs.
  b.hds = good;
  b.hds.erase(b.hds.begin() + ids - 1);
  set_word(b.hds, 28, ids - 32 - 1, 4);
  check(b.verify().code, "read through the end of the descriptor region");
  b.hds = good;
  b.hds.insert(b.hds.begin() + ids, 0);
  set_word(b.hds, 28, ids - 32 + 1, 4);
  check(b.verify().code, "accepted descriptor padding");

  constexpr unsigned max_sites = 1u << 21;
  b.hds = good;
  b.hds.resize(ids + 4 * max_sites, 0);
  set_word(b.hds, 12, max_sites, 4);
  must(b.verify());
  le(b.hds, 0, 4);
  set_word(b.hds, 12, max_sites + 1, 4);
  check(b.verify().code, "accepted v4 schedule over 2^21 sites");
}
void transfer_wire_tests(const Bytes &elf) {
  Bundle b({3, 8, 0, HEFRA_PLAN_HOST_STAGED}, elf);
  const auto legacy = b.hcg;
  auto links = [&](std::array<uint64_t, 3> expected) {
    Bytes file;
    must(b.serialize(file));
    HefraVerifiedBundle *v = nullptr;
    must(hefra_bundle_verify(file.data(), file.size(), 0, &v));
    auto *table = hefra::rt::collective_table(*v, 2);
    for (unsigned dst = 0; dst < 3; ++dst)
      check(table && table->peer_sources[dst] == expected[dst], "wrong directed peer mask");
    hefra_bundle_destroy(v);
  };
  // The three v1 records in isolation: last-rank broadcast, all-gather and reduce.
  for (unsigned i = 0; i < 3; ++i) {
    b.hcg = text("HCG1");
    fields(b.hcg, {1, 0, 1});
    auto start = legacy.begin() + 16 + i * 96;
    b.hcg.insert(b.hcg.end(), start, i == 2 ? legacy.end() : start + 96);
    if (!i) links({4, 4, 0});
    else links({6, 5, 3});
  }
  b.hcg = text("HCG1");
  fields(b.hcg, {2, 0, 1});
  transfer_record(b.hcg, 0, 2, {1, 8}, {0, 16}, 24);
  links({0, 0, 1}); // only destination rank 2 reads rank 0
  const auto good = b.hcg;
  set_word(b.hcg, 12, 3, 4);
  b.hcg.insert(b.hcg.end(), legacy.begin() + 16, legacy.begin() + 16 + 96);
  transfer_record(b.hcg, 0, 2, {1, 8}, {0, 16}, 24);
  links({4, 4, 1}); // union with broadcast, not a clique, repeated link counted once
  auto bad = [&](size_t off, uint64_t value, unsigned width = 4) {
    b.hcg = good;
    set_word(b.hcg, off, value, width);
    check(b.verify().code == HEFRA_STATUS_VERIFICATION_FAILED, "accepted bad transfer at " + to_string(off));
  };
  bad(4, 1); bad(4, 3); bad(8, 1); bad(12, 0); bad(12, 2); bad(16, 6);
  bad(20, 2); bad(20, 3); bad(24, 3); // self, absent source/destination
  bad(28, 2); bad(32, 3); bad(32, HEFRA_RESOURCE_PERSISTENT); // even reserved slots are forbidden
  bad(36, 1);
  bad(40, 4, 8); bad(48, 4, 8); bad(56, 4, 8); bad(56, 0, 8);
  bad(40, b.l.workspace() - 16, 8); bad(48, b.l.arena() - 16, 8);
  bad(40, UINT64_MAX - 7, 8); bad(48, UINT64_MAX - 7, 8); bad(56, UINT64_MAX - 7, 8);
  b.hcg = good;
  b.hcg.pop_back();
  check(b.verify().code, "accepted truncated transfer");
  b.hcg = good;
  b.hcg.push_back(0);
  check(b.verify().code, "accepted trailing transfer bytes");
}
void scatter_wire_tests() {
  const Bytes opaque_cubin{1};
  Bundle b({3, 4, 80, HEFRA_PLAN_P2P}, opaque_cubin);
  auto &h = b.hcg;
  h = text("HCG1");
  fields(h, {2, 0, 1, 6, 2, 3, 0});
  le(h, 8, 8);
  le(h, 5, 8); // ranks 0 and 2 contribute, but only 0 and 1 consume Q
  for (unsigned prime : {17, 19, 23}) le(h, prime, 8);
  for (unsigned r = 0; r < 3; ++r) {
    fields(h, {r == 1 ? 0u : 1u, 0});
    le(h, r == 1 ? 0 : b.l.workspace() - 192, 8);
    le(h, r == 2 ? 0 : b.l.arena() - 128, 8);
  }
  Bytes file;
  must(b.serialize(file));
  HefraVerifiedBundle *v = nullptr;
  must(hefra_bundle_verify(file.data(), file.size(), 0, &v));
  auto *table = hefra::rt::collective_table(*v, 2);
  check(table && table->peer_sources[0] == 4 && table->peer_sources[1] == 5 && !table->peer_sources[2],
        "reduce-scatter lost a contributor or required a link to an idle consumer");
  hefra_bundle_destroy(v);
  const auto good = h;
  auto bad = [&](size_t off, uint64_t value, unsigned width = 4) {
    h = good;
    set_word(h, off, value, width);
    check(b.verify().code, "accepted malformed reduce-scatter at " + to_string(off));
  };
  bad(4, 1); bad(20, 0); bad(20, 3); bad(24, 129); bad(28, 1); bad(32, 65537, 8);
  bad(40, 0, 8); bad(40, 13, 8); bad(48, 18, 8); bad(72, 2);
  bad(80, b.l.workspace() - 188, 8); bad(88, b.l.arena() - 124, 8);
  bad(104, 4, 8); bad(136, 4, 8); // non-canonical unused send / receive
  h = good;
  replace(b.json, "p2p", "host_staged");
  check(b.verify().code, "accepted reduce-scatter with staging");
}
void wire_tests(const Bytes &elf) {
  Bundle one({1, 4, 0, HEFRA_PLAN_TRANSPORT_NONE}, elf);
  auto simple = [&](unsigned version, unsigned rank, unsigned flags, std::initializer_list<uint64_t> constants) {
    one.hds = hds_header(one.l, version, 1);
    site(one.hds, one.l, false, rank, flags, {{0, 0}, {1, 0}, {2, 0}, {0, one.l.bytes()}}, constants);
  };
  auto bad = [&](Bundle &b, const char *why) { check(b.verify().code, why); };
  for (unsigned v : {1, 2}) {
    simple(v, 0, 0, {});
    must(one.verify());
    simple(v, 1, 0, {});
    bad(one, "legacy HDS1 accepted rank");
    simple(v, 0, embedded, {});
    bad(one, "legacy HDS1 ignored static flag");
    simple(v, 0, embedded, {elements});
    bad(one, "legacy HDS1 interpreted v3 constants");
  }
  simple(3, 0, embedded, {elements});
  must(one.verify());
  for (unsigned k = 0; k < 8; ++k) {
    one.hds.pop_back();
    bad(one, "accepted truncated static constant");
  }
  simple(3, 0, embedded, {elements + 1});
  bad(one, "ignored static constant length minimum");
  simple(3, 0, embedded, {UINT64_MAX});
  bad(one, "overflow in static constant length minimum");
  simple(3, 1, embedded, {elements});
  bad(one, "single-device v3 accepted nonzero rank");
  simple(5, 0, 0, {});
  bad(one, "accepted unknown HDS1 version");

  // A valid schedule at the v3 site limit, also above the old 16 MiB cap.
  // Verification is independent of native export linking and submits no work.
  constexpr unsigned max_sites = 262144;
  Bytes record;
  fields(record, {6, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0});
  name(record, "long_schedule");
  one.hds = hds_header(one.l, 3, max_sites);
  one.hds.reserve(24 + max_sites * record.size());
  for (unsigned i = 0; i < max_sites; ++i) one.hds.insert(one.hds.end(), record.begin(), record.end());
  must(one.verify());
  set_word(one.hds, 12, max_sites + 1, 4);
  one.hds.insert(one.hds.end(), record.begin(), record.end());
  bad(one, "v3 site count above 262144");
  // Both counts are legal for v4 positions, but only one for descriptors.
  // At the descriptor limit, 252 bytes/record + 4 bytes/ID fill 64 MiB
  // exactly if the first name is 32 bytes shorter to allow for the header.
  for (unsigned u : {max_sites + 1, max_sites}) {
    if (u == max_sites) {
      record.resize(56);
      name(record, std::string(195, 'a'));
    }
    one.hds = hds_header(one.l, 4, u);
    fields(one.hds, {u, 0});
    one.hds.reserve(32 + u * (record.size() + 4));
    for (unsigned i = 0; i < u; ++i) {
      set_word(record, 16, i + 1, 4); // distinct grid_x
      one.hds.insert(one.hds.end(), record.begin(), record.end());
      if (i == 0 && u == max_sites) {
        one.hds[32 + 56] -= 32;
        one.hds.resize(one.hds.size() - 32);
      }
    }
    const auto bytes = one.hds.size() - 32;
    set_word(one.hds, 28, bytes, 4);
    for (unsigned i = 0; i < u; ++i) le(one.hds, i, 4);
    if (u > max_sites) {
      bad(one, "v4 dictionary above 262144 descriptors");
    } else {
      check(one.hds.size() == 64u << 20, "wrong v4 boundary fixture size");
      must(one.verify());
      ++one.hds[32 + 56];
      one.hds.insert(one.hds.begin() + 32 + 57, 'a');
      set_word(one.hds, 28, bytes + 1, 4);
      bad(one, "v4 table above 64 MiB");
    }
  }
  Bytes{}.swap(one.hds);

  Bundle multi({3, 4, 0, HEFRA_PLAN_HOST_STAGED}, elf);
  replace(multi.json, "[0,1,2]", "[17,5,29]"); // valid non-contiguous logical IDs
  must(multi.verify());
  set_word(multi.hds, 24 + 8, 5, 4);
  bad(multi, "v3 site used logical ID, not ordinal");
  for (unsigned v : {1, 2}) {
    multi.hds = hds_header(multi.l, v, 1);
    site(multi.hds, multi.l, false, 0, 0, {{0, 0}, {1, 0}, {2, 0}, {0, multi.l.bytes()}}, {});
    bad(multi, "legacy HDS1 admitted a rank domain");
  }
  multi.hds = schedule(multi.l);
  const auto good = multi.hcg;
  constexpr size_t header = 16, group = 24, operand = 24, group_bytes = group + 3 * operand;
  auto corrupt = [&](size_t pos, uint64_t x, unsigned width, const char *why) {
    multi.hcg = good;
    set_word(multi.hcg, pos, x, width);
    bad(multi, why);
  };
  const size_t q = header + 2 * group_bytes + group;
  for (uint64_t x : {UINT64_C(1) << 32, (UINT64_C(1) << 32) + 1, UINT64_C(22), UINT64_C(2), UINT64_C(1)})
    corrupt(q + 8, x, 8, "accepted invalid u32 modulus"); // second limb, not just q[0]
  corrupt(header + group + 8, 4, 8, "accepted noncanonical non-root broadcast send offset");
  corrupt(header + group, 1, 4, "accepted noncanonical non-root broadcast send resource");
  // Gather on rank 0: move its output into the arena. Both ends fit the
  // reservation but the gathered range partially overlaps the send span.
  const size_t gather_rank0 = header + group_bytes + group;
  multi.hcg = good;
  set_word(multi.hcg, gather_rank0 + 8, 2 * multi.l.bytes(), 8);
  set_word(multi.hcg, gather_rank0 + 4, 0, 4);
  bad(multi, "accepted overlapping gather");
  multi.hcg = good;
  multi.hcg.pop_back();
  bad(multi, "accepted partial last HCG1 operand");
  multi.hcg = good;
  multi.hcg.push_back(0);
  bad(multi, "accepted trailing HCG1 bytes");
  multi.hcg = good;
  replace(multi.json, "\"collective_table_id\":12", "\"collective_table_id\":10");
  bad(multi, "HCG1 aliased as HDS1");
  replace(multi.json, "\"collective_table_id\":10", "\"collective_table_id\":12");
  replace(multi.json, "},\"version\"", "},\"rodata_id\":12,\"version\"");
  bad(multi, "HCG1 aliased as VM constants");

  // A one-ordinal table is correctly sized even for an implicit single
  // rank. Only the absence of an explicit domain should reject this case.
  Bundle single_domain({1, 4, 0, HEFRA_PLAN_HOST_STAGED}, elf);
  must(single_domain.verify());
  replace(single_domain.json, "\"logical_ranks\":[0],", "");
  replace(single_domain.json, ",\"transport\":\"host_staged\"", "");
  bad(single_domain, "accepted HCG1 without domain");

  // The wire verifier does not execute the image. Test CUDA nccl rejection
  // even on CPU-only hosts, with the equivalent staged CUDA plan as control.
  Bytes opaque_cubin{1};
  Bundle cuda({3, 4, 80, HEFRA_PLAN_HOST_STAGED}, opaque_cubin);
  must(cuda.verify());
  replace(cuda.json, "host_staged", "nccl");
  bad(cuda, "accepted nccl transport");
  Bundle indexed_cuda({3, 4, 80, HEFRA_PLAN_HOST_STAGED, true}, opaque_cubin);
  must(indexed_cuda.verify());
  set_word(indexed_cuda.hds, 32 + 4, 0, 4); // add32 descriptor, init32 ordinal
  bad(indexed_cuda, "v4 descriptor bypassed HCK1 validation");

  // The pool cannot fit this P2P group even when completely idle. Reject
  // during linking, before device lookup, also on hosts without CUDA.
  Bundle undersized({3, 4, 80, HEFRA_PLAN_P2P}, opaque_cubin);
  replace(undersized.json, "\"event_capacity\":64", "\"event_capacity\":2");
  Bytes file;
  must(undersized.serialize(file));
  auto digest = sha(file);
  HefraSessionRank ranks[]{{0, {1}}, {1, {2}}, {2, {3}}};
  HefraDomainDeployment domain{2, 3, ranks, 0, 0, nullptr};
  HefraSessionOptions opts{};
  opts.abi_version = HEFRA_RUNTIME_ABI_VERSION;
  opts.struct_size = sizeof(opts);
  opts.bundle_sha256 = digest.data();
  opts.allow_count = std::size(grants);
  opts.allowlist = grants;
  opts.domain_count = 1;
  opts.domains = &domain;
  HefraSession *s = nullptr;
  auto st = hefra_session_open(file.data(), file.size(), &opts, &s);
  check(st.code == HEFRA_STATUS_OUT_OF_MEMORY && !s, "undersized P2P event pool reached device lookup");
}

using Session = std::unique_ptr<HefraSession, decltype(&hefra_session_destroy)>;
using Ref = std::unique_ptr<HefraVmRef, decltype(&hefra_vm_ref_release)>;
HefraSessionInspection inspect(const Session &s) {
  HefraSessionInspection i{};
  must(hefra_session_inspect_full(s.get(), &i));
  return i;
}
void close(const Session &s) {
  must(hefra_session_close(s.get()));
  auto i = inspect(s);
  check(!i.stats.live_allocations && !i.current_vram_bytes, "leaked rank allocation at close");
}
// HCG1 without HDS1, images, or sidecars other than the UUID mapping. The
// pure variant imports no collective at all. The mixed one interleaves two
// different rooted broadcasts with a transfer in the same ordinal space.
void transfer_session(Layout l, std::vector<HefraSessionRank> ranks, bool mixed, bool missing_link = false) {
  const auto n = l.ranks, dst = n - 1, w = l.width;
  const unsigned capacity = mixed ? 8 : 1; // a P2P transfer reserves one event, not n
  const unsigned bytes = 256 * 1024 + w, result_bytes = bytes + 2 * w; // partial final staging chunk
  const Span arena{0, 2 * w}, workspace{1, w};
  auto hcg = text("HCG1");
  fields(hcg, {2, 0, mixed ? 3u : 1u});
  auto broadcast = [&](unsigned root) {
    fields(hcg, {HEFRA_COLLECTIVE_BROADCAST, root, 1, 0});
    le(hcg, bytes / w, 8);
    for (unsigned r = 0; r < n; ++r) {
      fields(hcg, {r == root ? 1u : 0u, 0});
      le(hcg, r == root ? workspace.offset : 0, 8);
      le(hcg, arena.offset, 8);
    }
  };
  if (mixed) broadcast(0);
  transfer_record(hcg, 0, dst, mixed ? arena : workspace, mixed ? workspace : arena, bytes);
  if (mixed) broadcast(dst);
  const char *allowed[]{"hal.transfer_async", "hal.fill_rank", "hal.download_results", "hal.collective_async"};
  enum { Xfer, Fill, Results, Group };
  auto im = text("HIM1");
  const uint8_t count = mixed ? 4 : 3, nargs[]{3, 7, 1, 3};
  im.push_back(count);
  for (unsigned i = 0; i < count; ++i) {
    name(im, allowed[i]);
    im.insert(im.end(), {nargs[i], 0, 0, uint8_t(i == Results)});
    if (i == Results) {
      im.insert(im.end(), {HEFRA_REF_HOST_VIEW, l.dtype(), 1});
      le(im, result_bytes / w, 8);
    }
  }
  std::vector<Body> cases(1);
  auto &ok = cases.front();
  ok.call(Fill, {0, 1, w, bytes, UINT64_C(0x3928170655443322), 0, 1});
  if (mixed) ok.call(Group, {0, 1, 1});
  ok.call(Xfer, {unsigned(mixed), 1, 1});
  const auto from = mixed ? arena : workspace;
  ok.call(Fill, {0, from.resource, from.offset, bytes, 0, 1, 1}); // source overwrite after the remote read
  if (mixed) ok.call(Group, {2, 1, 1});
  if (mixed) {
    cases.emplace_back().call(Xfer, {0, 0, 0});
    cases.emplace_back().call(Group, {1, 0, 0});
  }
  cases.emplace_back().call(Xfer, {UINT64_C(1) << 32, 0, 0});
  cases.emplace_back().call(Xfer, {unsigned(mixed), 512, 0});
  cases.emplace_back().call(Xfer, {unsigned(mixed), 0, 512});
  cases.emplace_back().call(Xfer, {unsigned(mixed), 0, 0}); // discarded signal still drains on VM failure
  cases.back().call(Xfer, {UINT64_MAX, 0, 0});
  auto vm = text("HVM1");
  vm.insert(vm.end(), {uint8_t(cases.size()), 255, 0, 0});
  for (auto &body : cases) {
    body.call(Results, {1}, {0});
    body.insert(body.end(), {HEFRA_VM_RETURN, 0});
    vm.insert(vm.end(), {1, 7, 1, 0, 0, 0, 1, HEFRA_REF_HOST_VIEW, HEFRA_REF_HOST_VIEW});
    le(vm, body.size(), 4);
  }
  for (const auto &body : cases) vm.insert(vm.end(), body.begin(), body.end());
  std::string logical_ids;
  for (unsigned r = 0; r < n; ++r) {
    ranks[r].logical_rank = 31 - r * 5;
    logical_ids += (r ? "," : "") + to_string(ranks[r].logical_rank);
  }
  auto json = std::string(R"({"collective_table_id":12,"feature_bits":"0","imports_id":4,"numerical_status":"Unknown","residue_format":")") +
      l.residue() + R"(","resources":{"arena_alignment":64,"arena_bytes":)" + quoted(bytes + 3 * w) +
      ",\"device_kind\":\"" + (l.sm ? "cuda" : "cpu") + "\",\"event_capacity\":" + to_string(capacity) +
      ",\"logical_ranks\":[" + logical_ids +
      "],\"output_spans\":[{\"byte_length\":" + quoted(result_bytes) + ",\"offset\":" + quoted(w) +
      ",\"rank\":" + to_string(dst) + "}],\"queue_count\":2,\"staging_chunk_bytes\":\"0\",\"staging_chunks\":0,\"target_sm\":" +
      to_string(l.sm) + ",\"transport\":\"" + (l.transport == HEFRA_PLAN_P2P ? "p2p" : "host_staged") +
      "\",\"workspace_bytes\":" + quoted(bytes + w) + "},\"version\":1,\"vm_code_id\":3}";
  Bytes index{2, 0, 0, 0}, file;
  Digest digest;
  auto encode_plan = [&] {
    auto p = text(json);
    must(encode({section(1, 1, index), section(2, 2, p), section(3, 3, vm), section(4, 4, im),
                 section(5, 12, hcg)}, file));
    digest = sha(file);
  };
  HefraDomainDeployment domain{2, n, ranks.data(), 0, 0, nullptr};
  HefraSessionOptions o{};
  o.abi_version = HEFRA_RUNTIME_ABI_VERSION;
  o.struct_size = sizeof(o);
  o.bundle_sha256 = digest.data();
  o.domain_count = 1;
  o.domains = &domain;
  encode_plan();
  HefraSession *raw = nullptr;
  o.allowlist = allowed + 1;
  o.allow_count = count - 1;
  check(hefra_session_open(file.data(), file.size(), &o, &raw).code && !raw, "ungranted transfer linked");
  o.allowlist = allowed;
  o.allow_count = count;
  if (!l.sm && mixed) {
    // A full P2P group still needs n reservations, even without HDS1.
    // Check policy before resolving synthetic device UUIDs.
    auto saved = json;
    replace(json, "\"cpu\"", "\"cuda\"");
    replace(json, "\"target_sm\":0", "\"target_sm\":80");
    replace(json, "host_staged", "p2p");
    replace(json, "\"event_capacity\":8", "\"event_capacity\":1");
    encode_plan();
    check(hefra_session_open(file.data(), file.size(), &o, &raw).code == HEFRA_STATUS_OUT_OF_MEMORY && !raw,
          "missing mixed-group P2P reservation");
    json = saved;
    encode_plan();
  }
  if (missing_link) {
    check(hefra_session_open(file.data(), file.size(), &o, &raw).code && !raw, "missing transfer link silently staged");
    return;
  }
  for (unsigned fn = cases.size(); fn-- > 0;) {
    must(hefra_session_open(file.data(), file.size(), &o, &raw));
    Session s(raw, hefra_session_destroy);
    HefraVmRef *out = nullptr;
    HefraHostCallArgs args{nullptr, 0, nullptr, 0, nullptr, 0, &out, 1};
    if (fn) {
      check(hefra_session_invoke(raw, fn, &args).code == HEFRA_STATUS_VERIFICATION_FAILED && !out,
            "bad transfer index, kind or fence accepted");
      auto i = inspect(s);
      const auto traffic = i.collective_cpu_copy_bytes + i.collective_p2p_bytes + i.collective_h2d_bytes;
      check(i.stats.quarantined && i.stats.free_events == capacity && traffic == (fn + 1 == cases.size() ? bytes : 0),
            "failed transfer invoke did not quarantine or drain its prefix");
    } else {
      Bytes{}.swap(file); // no borrowed bundle descriptors survive open
      for (unsigned run = 1; run <= 2; ++run) {
        must(hefra_session_invoke(raw, fn, &args));
        Ref view(out, hefra_vm_ref_release);
        out = nullptr;
        HefraHostBufferView v{};
        check(hefra_vm_inspect_host_view(view.get(), &v) && v.byte_length == result_bytes && v.dtype == l.dtype(),
              "wrong transfer result shape");
        auto *p = static_cast<uint8_t *>(v.data);
        for (unsigned i = 0; i < result_bytes; ++i) {
          uint8_t expected = i < w || i >= bytes + w ? 0 : UINT64_C(0x3928170655443322) >> (8 * ((i - w) % 8));
          if (p[i] != expected) throw std::runtime_error("transfer data/canary mismatch");
        }
        auto i = inspect(s);
        const uint64_t unit = run * bytes, broadcasts = mixed ? 2 : 0;
        const bool peer = l.transport == HEFRA_PLAN_P2P, staged = l.sm && !peer;
        check(i.stats.free_events == capacity && i.stats.invocations_completed == run &&
                  i.collective_cpu_copy_bytes == (!l.sm ? unit * (1 + n * broadcasts) : 0) &&
                  i.collective_p2p_bytes == (peer ? unit * (1 + (n - 1) * broadcasts) : 0) &&
                  i.collective_local_d2d_bytes == (peer ? unit * broadcasts : 0) &&
                  i.collective_h2d_bytes == (staged ? unit * (1 + n * broadcasts) : 0) &&
                  i.collective_d2h_bytes == (staged ? unit * (1 + broadcasts) : 0) &&
                  i.h2d_bytes == i.collective_h2d_bytes &&
                  i.d2h_bytes == i.collective_d2h_bytes + (l.sm ? run * result_bytes : 0), "wrong transfer accounting");
      }
    }
    close(s);
  }
}
// Near-modulus inputs make both limbs wrap on reduce. Width=8 uses residues
// beyond 2^53; neither folding to 32 bits nor floating point is exact here.
uint64_t input(const Layout &l, unsigned rank, unsigned i, unsigned iteration) {
  return l.prime(i / coeffs) - 3 * l.seed(0) - 10000 + 37 * rank + 2 * i + iteration;
}
uint64_t local_result(const Layout &l, unsigned rank, unsigned i, unsigned iteration) {
  uint64_t x = input(l, rank, i, iteration) + 3 * (l.seed(rank) + i);
  for (unsigned p = 0; p < 3; ++p) x += weight(ordinal(rank, p), i);
  return x;
}
void run_vm(const Session &s, const Layout &l, unsigned iteration) {
  std::vector<HefraVmRef *> in, out(l.domain() ? l.ranks * (l.ranks + 2) : 1, nullptr);
  std::vector<Ref> refs;
  int64_t shape = elements;
  for (unsigned r = 0; r < l.ranks; ++r) {
    HefraHostBufferView v{};
    auto *ref = hefra_vm_alloc_host_view(l.dtype(), 1, &shape, &v);
    check(ref, "input allocation");
    refs.emplace_back(ref, hefra_vm_ref_release);
    in.push_back(ref);
    for (unsigned i = 0; i < elements; ++i) {
      auto x = input(l, r, i, iteration);
      std::memcpy(static_cast<uint8_t *>(v.data) + i * l.width, &x, l.width);
    }
  }
  HefraHostCallArgs args{nullptr, 0, in.data(), l.ranks, nullptr, 0, out.data(), uint32_t(out.size())};
  must(hefra_session_invoke(s.get(), 1, &args));
  for (auto *ref : out) refs.emplace_back(ref, hefra_vm_ref_release);
  unsigned idx = 0;
  auto compare = [&](unsigned source, bool reduce) {
    HefraHostBufferView v{};
    check(hefra_vm_inspect_host_view(out.at(idx++), &v) && v.dtype == l.dtype() && v.rank == 1 &&
              v.shape[0] == elements,
          "download result shape/type mismatch");
    for (unsigned i = 0; i < elements; ++i) {
      uint64_t x = 0, expected = local_result(l, source, i, iteration);
      std::memcpy(&x, static_cast<uint8_t *>(v.data) + i * l.width, l.width);
      if (reduce) {
        expected = 0;
        for (unsigned r = 0; r < l.ranks; ++r)
          expected = (expected + local_result(l, r, i, iteration)) % l.prime(i / coeffs);
      }
      check(x == expected, "view " + to_string(idx - 1) + " element " + to_string(i) + ": got " + to_string(x) +
                               ", expected " + to_string(expected));
    }
  };
  if (!l.domain())
    compare(0, false);
  else
    for (unsigned r = 0; r < l.ranks; ++r) {
      compare(l.ranks - 1, false); // broadcast from last ordinal
      for (unsigned src = 0; src < l.ranks; ++src) compare(src, false);
      compare(0, true);
    }
}
void session_test(Layout l, const Bytes &elf, const std::vector<HefraSessionRank> &ranks,
                  bool missing_link = false, bool profile_phases = false) {
  const unsigned n = l.ranks, b = l.bytes();
  std::fprintf(stderr, "%s sm%u, %u ranks, u%u, transport %u, HDS1 v%u\n", l.sm ? "CUDA" : "CPU", l.sm, n,
               l.width * 8, l.transport, l.indexed ? 4u : 3u);
  Bundle bundle(l, elf);
  if (l.indexed) {
    // One legal count but over 64 MiB expanded; the short ranges must still run.
    bundle.hds.resize(bundle.hds.size() + 4 * oversized_batch, 0);
    set_word(bundle.hds, 12, l.base_sites() + oversized_batch, 4);
  }
  Bytes file;
  must(bundle.serialize(file));
  auto digest = sha(file);
  HefraDomainDeployment domain{2, n, ranks.data(), 0, 0, nullptr};
  auto &p = bundle.params;
  HefraPlanDeployment d{2, 0, nullptr, 0, {}, p.manifest.data(), p.manifest.size(), 9, nparams, p.mounts};
  if (l.sm && !l.domain()) std::memcpy(d.cuda_uuid, ranks.front().uuid, 16);
  HefraSessionOptions options{};
  options.abi_version = HEFRA_RUNTIME_ABI_VERSION;
  options.struct_size = sizeof(options);
  options.allow_count = import_count(l);
  options.allowlist = grants;
  options.bundle_sha256 = digest.data();
  options.deployment_count = 1;
  options.deployments = &d;
  if (l.domain()) {
    options.domain_count = 1;
    options.domains = &domain;
  }
  auto open = [&]() {
    HefraSession *s = nullptr;
    must(hefra_session_open(file.data(), file.size(), &options, &s));
    return Session(s, hefra_session_destroy);
  };
  if (profile_phases) {
    // Independent oracle for the second Invoke, not a cumulative measurement.
    auto s = open();
    uint64_t exec0, wall0, exec1, wall1;
    run_vm(s, l, 0);
    must(hefra_session_inspect_timing(s.get(), &exec0, &wall0));
    run_vm(s, l, 1);
    must(hefra_session_inspect_timing(s.get(), &exec1, &wall1));
    std::printf("%llu %llu\n", (unsigned long long)(exec1 - exec0), (unsigned long long)(wall1 - wall0));
    return;
  }
  auto reject = [&](const char *why) {
    HefraSession *s = nullptr;
    auto st = hefra_session_open(file.data(), file.size(), &options, &s);
    Session cleanup(s, hefra_session_destroy);
    check(st.code && !s, why);
  };
  if (missing_link) {
    reject("p2p silently fell back to staging");
    return;
  }
  HefraSessionExecutable external{};
  d.executables = &external;
  reject("accepted external HDS1 launch override");
  d.executables = nullptr;
  if (l.domain()) {
    // Even a *valid* group is not a schedule override, and a pointer is not
    // equivalent to NULL when collective_count is zero.
    std::vector<HefraCollectiveOperand> ops(n, {0, 1, 0, 0});
    HefraSessionCollective group{HEFRA_COLLECTIVE_ALL_GATHER, 0, limbs, n, coeffs, nullptr, ops.data()};
    domain.collective_count = 1;
    domain.collectives = &group;
    reject("accepted collective sidecar override");
    domain.collective_count = 0;
    reject("accepted non-null collective override with zero count");
    domain.collectives = nullptr;
  } else {
    --options.allow_count; // old five-argument Load remains granted; LoadOn is not
    reject("accepted ungranted param.load_slot_async_on");
    ++options.allow_count;
  }
  if (l.domain() && !l.indexed) {
    // Stage through rings smaller than a single parameter, including a
    // partial final chunk. Neither the plan nor its digest changes.
    HefraStagingOptions staging{b / 4 + 1, 2, 2};
    auto staged_open = [&](HefraSession **out) {
      return hefra_session_open_with_staging(file.data(), file.size(), &options, nullptr, 0, &staging, out);
    };
    HefraSession *raw = nullptr;
    auto check_config = [&](HefraSession *session, HefraStagingOptions expected) {
      HefraStagingOptions actual{123, 1, 1};
      must(hefra_session_inspect_staging(session, &actual));
      check(actual.chunk_bytes == expected.chunk_bytes && actual.chunks_per_rank == expected.chunks_per_rank &&
                actual.read_threads == expected.read_threads, "wrong effective staging configuration");
    };
    if (l.streaming) {
      for (bool automatic : {true, false}) {
        staging = {};
        if (automatic) must(hefra_session_open(file.data(), file.size(), &options, &raw));
        else must(staged_open(&raw));
        Session s(raw, hefra_session_destroy);
        check_config(raw, automatic ? HefraStagingOptions{2u << 20, 4, 4} : HefraStagingOptions{});
        auto before = inspect(s);
        check(before.stats.file_bytes_read == l.param_bytes() && before.stats.parameter_loads == 1 &&
                  before.stats.staging_bytes == ((automatic ? 16u : 2u) << 20), "wrong startup ring or loads");
        run_vm(s, l, 0);
        auto after = inspect(s);
        check(after.stats.file_bytes_read == 129 * l.param_bytes() && after.stats.parameter_loads == 129,
              "lost or duplicated a load at staging transition");
        close(s);
      }
      return;
    }
    {
      auto automatic = open(); // multiple exports, no unique static traffic estimate
      check_config(automatic.get(), {});
      check(inspect(automatic).stats.staging_bytes == 2 * b, "automatic staging ignored the Plan");
      check(hefra_session_inspect_staging(automatic.get(), nullptr).code == HEFRA_STATUS_INVALID_ARGUMENT,
            "accepted null staging snapshot");
    }
    if (l.sm && n > 1) {
      must(staged_open(&raw));
      Session parallel(raw, hefra_session_destroy);
      auto before = inspect(parallel);
      check(before.stats.staging_bytes == staging.chunk_bytes * 2 * n && !before.stats.file_bytes_read,
            "incorrect rank-local staging reservation");
      for (unsigned j = 0; j < 2; ++j) run_vm(parallel, l, j);
      auto after = inspect(parallel);
      check(!after.validation_bytes_read && after.stats.file_bytes_read == 6 * n * b &&
                after.stats.parameter_loads == 6 * n && after.stats.free_events == 64 &&
                after.reserved_vram_bytes == before.reserved_vram_bytes,
            "bad parallel staging traffic or retirement");
      check_config(raw, staging);
      close(parallel);
      check_config(raw, staging);
    } else {
      check(staged_open(&raw).code && !raw, "accepted parallel reads without CUDA submission workers");
    }
    staging = {}; // explicit opt-out, including on CPU
    must(staged_open(&raw));
    {
      Session shared(raw, hefra_session_destroy);
      check_config(raw, {});
      check(inspect(shared).stats.staging_bytes == 2 * b, "opt-out did not restore the Plan ring");
    }
    const HefraStagingOptions invalid[]{{0, 2, 1}, {b, 0, 1}, {0, 0, 1}, {b, 2, 65}, {1, 65537, 1}, {UINT64_MAX, 2, 1}};
    for (auto bad : invalid) {
      staging = bad;
      check(staged_open(&raw).code == HEFRA_STATUS_INVALID_ARGUMENT && !raw, "accepted invalid staging options");
    }
  }
  // Each failed invoke quarantines its own session. Neither an invalid range
  // nor an out-of-range load queue may submit work or read parameter bytes.
  for (unsigned fn = 2; fn < probe_fn(l); ++fn) {
    auto s = open();
    HefraHostCallArgs a{};
    check(hefra_session_invoke(s.get(), fn, &a).code == HEFRA_STATUS_VERIFICATION_FAILED,
          "expected verification failure for export " + to_string(fn));
    auto i = inspect(s);
    check(i.stats.quarantined && i.stats.dispatch_submissions == n && !i.stats.parameter_loads &&
              !i.stats.file_bytes_read && i.stats.free_events == 64, "invalid invoke submitted or leaked work");
    // Only the last collective failure has a successful broadcast prefix.
    const uint64_t sent = fn == after_groups - 1 ? n * b : 0;
    check(i.collective_cpu_copy_bytes + i.collective_local_d2d_bytes + i.collective_p2p_bytes +
              i.collective_h2d_bytes == sent, "wrong traffic after failed invocation");
    close(s);
  }
  if (l.probe()) {
    auto s = open();
    int64_t shape = elements;
    HefraHostBufferView view{};
    Ref input(hefra_vm_alloc_host_view(l.dtype(), 1, &shape, &view), hefra_vm_ref_release);
    auto *in = input.get();
    std::vector<HefraVmRef *> out(n);
    HefraHostCallArgs a{nullptr, 0, &in, 1, nullptr, 0, out.data(), n};
    must(hefra_session_invoke(s.get(), probe_fn(l), &a));
    std::vector<Ref> refs;
    for (auto *raw : out) refs.emplace_back(raw, hefra_vm_ref_release);
    for (auto &ref : refs) {
      check(hefra_vm_inspect_host_view(ref.get(), &view) && view.byte_length == b, "bad P2P probe result");
      uint32_t token;
      std::memcpy(&token, view.data, sizeof(token));
      check(token == 42, "P2P blocked independent work, missed a producer, or published completion too early");
    }
    auto i = inspect(s);
    check(i.collective_local_d2d_bytes == 3 * b && i.collective_p2p_bytes == 3 * (n - 1) * b &&
              i.stats.free_events == 64, "repeated async group accounting or retirement failed");
    close(s);
  }
  auto s = open();
  if (l.probe()) {
    // Exactly one group's capacity must work under backpressure, with no
    // fallback to staging, dynamic pool growth, or leaked upstream pins.
    replace(bundle.json, "\"event_capacity\":64", "\"event_capacity\":" + to_string(n));
    must(bundle.serialize(file));
    digest = sha(file);
    auto tiny = open();
    run_vm(tiny, l, 0);
    check(inspect(tiny).stats.free_events == n, "small event pool was not reclaimed");
    close(tiny);
  }
  Bytes{}.swap(file);
  auto i = inspect(s);
  auto reserved = n * (l.arena() + l.workspace() + 3 * b);
  check(i.rank_count == n && i.transport == l.transport && i.stats.dispatch_submissions == n &&
            !i.validation_bytes_read && !i.stats.file_bytes_read && i.stats.slot_bytes == 2 * n * b &&
            i.stats.live_allocations == 5 * n && i.reserved_vram_bytes == (l.sm ? reserved : 0),
        "incorrect initial reservation/init");
  constexpr unsigned repeats = 2;
  for (unsigned j = 0; j < repeats; ++j) run_vm(s, l, j);
  i = inspect(s);
  const uint64_t unit = repeats * b;
  check(i.stats.invocations_completed == repeats && i.stats.parameter_loads == repeats * 3 * n &&
            i.stats.file_bytes_read == unit * 3 * n && !i.validation_bytes_read &&
            i.stats.dispatch_submissions == (1 + 3 * repeats) * n,
        "incorrect dispatch/load counters");
  // One broadcast, one all-gather, one all-reduce; check the selected
  // transport, not merely that *some* bytes moved.
  bool cpu = l.domain() && !l.sm, staged = l.sm && l.transport == HEFRA_PLAN_HOST_STAGED,
       peer = l.transport == HEFRA_PLAN_P2P;
  check(i.collective_cpu_copy_bytes == (cpu ? unit * n * (n + 2) : 0) &&
            i.collective_p2p_bytes == (peer ? unit * (n - 1) * (2 * n + 1) : 0) &&
            i.collective_local_d2d_bytes == (peer ? unit * (2 * n + 1) : 0) &&
            i.collective_d2h_bytes == (staged ? unit * (2 * n + 1) : 0) &&
            i.collective_h2d_bytes == (staged ? unit * n * (n + 2) : 0),
        "incorrect collective byte accounting/transport");
  check(i.h2d_bytes == (l.sm ? unit * 4 * n + i.collective_h2d_bytes : 0) &&
            i.d2h_bytes == (l.sm ? unit * (l.domain() ? n * (n + 2) : 1) + i.collective_d2h_bytes : 0),
        "incorrect host transfer counters");
  close(s);
  const auto final = inspect(s);
  check(final.stats.dispatch_submissions == i.stats.dispatch_submissions &&
            final.stats.file_bytes_read == i.stats.file_bytes_read && final.h2d_bytes == i.h2d_bytes &&
            final.d2h_bytes == i.d2h_bytes && final.reserved_vram_bytes == i.reserved_vram_bytes,
        "lost reservation or cumulative counters at close");
}
// Reuse the S1 write_id export unchanged. This short program mixes static and
// dynamic sites, uses the last fence in-place, and checks first-use grouping Q2,Q1,Q2.
void legacy_image_test(const Bytes &elf) {
  Layout l{1, 8, 0, HEFRA_PLAN_TRANSPORT_NONE};
  auto hds = hds_header(l, 3, 4);
  auto writer = [&](unsigned q, unsigned off, bool fixed, unsigned value) {
    fields(hds, {6, 0, 0, q, 2, 1, 1, 1, 1, 1, 0, 1, 1, fixed ? embedded : 0});
    fields(hds, {0, l.fmt()});
    for (unsigned x : {off, 16u, 16u, 0u}) le(hds, x, 8);
    fields(hds, {0, 0});
    name(hds, "write_id");
    if (fixed) le(hds, value, 8);
  };
  writer(0, 0, false, 0);
  writer(2, 16, true, 9);
  writer(1, 32, true, 12);
  writer(2, 16, true, 15);
  const char *allowed[]{"hal.dispatch", "hal.dispatch_range", "hal.fill_rank", "hal.dispatch_async_c1",
                        "hal.dispatch_async", "hal.dispatch_range_async", "hal.copy_rank", "hal.fence_await",
                        "hal.read_i64"};
  enum { SyncSite, SyncRange, Fill, Dynamic, AsyncSite, Batch, Copy, Await, Read };
  auto im = text("HIM1");
  im.push_back(std::size(allowed));
  const uint8_t nargs[]{1, 2, 7, 4, 3, 4, 8, 1, 2};
  for (unsigned i = 0; i < std::size(allowed); ++i) {
    name(im, allowed[i]);
    im.insert(im.end(), {nargs[i], 0, uint8_t(i == Read), 0});
  }
  Body body;
  body.call(SyncSite, {1});
  body.call(SyncRange, {2, 1}); // await the implicit chain before switching to explicit fences
  body.call(Fill, {0, 1, 0, 32, 42, 0, last_fence});
  body.call(Dynamic, {0, 5, last_fence, last_fence});
  body.call(AsyncSite, {1, last_fence, last_fence});
  body.call(Batch, {1, 3, last_fence, last_fence});
  body.call(Copy, {0, 0, 8, 1, 8, 8, last_fence, last_fence});
  body.call(Await, {last_fence});
  body.call(Read, {1, 0}, {8});
  body.call(Read, {1, 8}, {9});
  body.call(Read, {0, 24}, {10});
  body.call(Read, {0, 40}, {11});
  body.insert(body.end(), {HEFRA_VM_RETURN, 8, 9, 10, 11});
  auto vm = text("HVM1");
  vm.insert(vm.end(), {1, 255, 0, 0, 1, 12, 0, 0, 0, 4, 0});
  le(vm, body.size(), 4);
  vm.insert(vm.end(), body.begin(), body.end());
  auto json = plan(l);
  replace(json, "\"param_index_id\":9,", "");
  replace(json, "\"slot_bytes\":[\"256\",\"256\"],", "");
  Bytes p = text(json), index{2, 0, 0, 0}, file;
  auto x = text(R"({"feature_bits":"0","image_id":7,"residue_format":"canonical_u64_le","version":1})");
  must(encode({section(1, 1, index), section(2, 2, p), section(3, 3, vm), section(4, 4, im),
               section(5, 10, hds), section(6, 6, x), section(7, 7, elf)}, file));
  auto digest = sha(file);
  HefraSessionOptions o{};
  o.abi_version = HEFRA_RUNTIME_ABI_VERSION;
  o.struct_size = sizeof(o);
  o.bundle_sha256 = digest.data();
  o.allowlist = allowed;
  o.allow_count = std::size(allowed);
  HefraSession *raw;
  must(hefra_session_open(file.data(), file.size(), &o, &raw));
  Session s(raw, hefra_session_destroy);
  std::array<int64_t, 4> result{};
  HefraHostCallArgs a{nullptr, 0, nullptr, 0, result.data(), 4, nullptr, 0};
  must(hefra_session_invoke(raw, 0, &a));
  check(result == std::array<int64_t, 4>{42, 6, 16, 13}, "incorrect ranked fill/copy or scheduled dispatch");
  close(s);
}
#if HEFRA_ENABLE_CUDA
void cu_ok(CUresult rc) {
  if (rc == CUDA_SUCCESS) return;
  const char *s = nullptr;
  cuGetErrorName(rc, &s);
  throw std::runtime_error(s ? s : "CUDA probe failed");
}
void cuda_cases(int argc, char **argv) {
  auto rc = cuInit(0);
  if (rc == CUDA_ERROR_NO_DEVICE) {
    std::fprintf(stderr, "no visible CUDA device\n");
    return;
  }
  cu_ok(rc);
  int count;
  cu_ok(cuDeviceGetCount(&count));
  bool matched = false;
  for (int a = 3; a < argc; a += 2) {
    unsigned sm = std::stoul(argv[a]);
    std::vector<CUdevice> devices;
    for (int i = 0; i < count; ++i) {
      CUdevice dev;
      int major, minor;
      cu_ok(cuDeviceGet(&dev, i));
      cu_ok(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
      cu_ok(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
      if (sm == unsigned(major * 10 + minor)) devices.push_back(dev);
    }
    if (devices.empty()) continue;
    matched = true;
    auto cubin = image(argv[a + 1]);
    for (unsigned n = 1; n <= 3 && n <= devices.size(); ++n) {
      // Search the matching-SM devices rather than assuming 0,1,2 form a
      // clique. Exercise staging even if none of the directed links work.
      std::vector<unsigned> selected(n);
      bool clique = false;
      for (unsigned j = 0; j < n; ++j) selected[j] = j;
      for (;;) {
        clique = true;
        for (auto i : selected)
          for (auto j : selected)
            if (i != j) {
              int ok;
              cu_ok(cuDeviceCanAccessPeer(&ok, devices[i], devices[j]));
              clique &= ok != 0;
            }
        if (clique) break;
        int k = int(n) - 1;
        while (k >= 0 && selected[k] == devices.size() - n + k) --k;
        if (k < 0) break;
        ++selected[k];
        for (unsigned j = k + 1; j < n; ++j) selected[j] = selected[j - 1] + 1;
      }
      std::vector<HefraSessionRank> ranks(n);
      for (unsigned r = 0; r < n; ++r) {
        CUuuid id;
        cu_ok(cuDeviceGetUuid_v2(&id, devices[selected[r]]));
        ranks[r].logical_rank = logical[r];
        std::memcpy(ranks[r].uuid, id.bytes, 16);
      }
      if (n > 1) {
        int link;
        cu_ok(cuDeviceCanAccessPeer(&link, devices[selected.back()], devices[selected.front()]));
        transfer_session({n, 4, sm, HEFRA_PLAN_HOST_STAGED}, ranks, false);
        transfer_session({n, 8, sm, HEFRA_PLAN_P2P}, ranks, false, !link);
        if (clique) transfer_session({n, 4, sm, HEFRA_PLAN_P2P}, ranks, true);
      }
      if (n == 2) session_test({n, 4, sm, HEFRA_PLAN_HOST_STAGED, false, true}, cubin, ranks);
      for (unsigned w : {4, 8}) {
        if (n == 1) session_test({n, w, sm, HEFRA_PLAN_TRANSPORT_NONE}, cubin, ranks);
        if (w == 8) session_test({n, w, sm, HEFRA_PLAN_HOST_STAGED, true}, cubin, ranks);
        session_test({n, w, sm, HEFRA_PLAN_HOST_STAGED}, cubin, ranks);
        session_test({n, w, sm, HEFRA_PLAN_P2P}, cubin, ranks, !clique);
      }
    }
  }
  check(!count || matched, "no CUBIN matches visible SM; configure CMAKE_CUDA_ARCHITECTURES");
}
#endif
} // namespace
int main(int argc, char **argv) try {
  check(argc >= 3 && (argc % 2), "expected CPU ELF fixtures and optional (SM CUBIN) pairs");
  auto elf = image(argv[1]);
  wire_tests(elf);
  transfer_wire_tests(elf);
  scatter_wire_tests();
  indexed_wire_tests(elf);
  const bool profile_phases = std::string(argv[2]) == "--profile-phases";
  if (!profile_phases && std::string(argv[2]) != "-") legacy_image_test(image(argv[2]));
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
  std::vector<HefraSessionRank> ranks(3);
  for (unsigned r = 0; r < 3; ++r) {
    ranks[r].logical_rank = logical[r];
    ranks[r].uuid[0] = r + 1;
  }
  if (profile_phases) {
    session_test({3, 4, 0, HEFRA_PLAN_HOST_STAGED}, elf, ranks, false, true);
    return 0;
  }
  for (unsigned width : {4, 8}) {
    transfer_session({3, width, 0, HEFRA_PLAN_HOST_STAGED}, ranks, false);
    transfer_session({3, width, 0, HEFRA_PLAN_HOST_STAGED}, ranks, true);
    session_test({1, width, 0, HEFRA_PLAN_TRANSPORT_NONE}, elf, ranks);
    session_test({3, width, 0, HEFRA_PLAN_HOST_STAGED}, elf, ranks);
  }
  session_test({3, 8, 0, HEFRA_PLAN_HOST_STAGED, true}, elf, ranks);
#endif
#if HEFRA_ENABLE_CUDA
  cuda_cases(argc, argv);
#endif
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
#endif
