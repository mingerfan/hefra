#include "hefra_rt/bundle.h"
#include "hefra_rt/channel.h"
#include "hefra_rt/param_store.h"
#include "buffer_call.h"
#include "buffer_params.h"
#include "rns_profile.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <new>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using hefra::rt::HefraParamRequirement;

namespace {
struct CpuLaunch {
  uint64_t target_hash;
  std::vector<std::string_view> entry_names;
  std::vector<HefraSessionKernel> kernels;
  std::vector<std::vector<HefraSessionBinding>> bindings; // owns kernels[i].bindings
};
struct OwnedDispatchTable {
  hefra::rt::DispatchTable table;
  std::vector<std::vector<HefraSessionBinding>> bindings; // owns sites[i].launch.bindings
};
struct CollectiveStorage {
  std::vector<uint64_t> moduli;
  std::vector<HefraCollectiveOperand> operands;
};
struct OwnedCollectiveTable {
  hefra::rt::CollectiveTable table;
  std::vector<CollectiveStorage> storage; // backs the pointers in table.groups
};
struct CudaKernelStorage {
  using Pair = uint16_t[2];
  std::vector<uint32_t> alignment;
  std::unique_ptr<Pair[]> pairs;
  std::string name;
};
struct OwnedCudaMeta {
  hefra::rt::CudaMetaTable table;
  std::vector<CudaKernelStorage> storage; // aligned arrays and NUL-terminated names
};
struct Metadata {
  HefraBundleMetadata fields{};
  uint32_t collective_table_id = 0, dispatch_table_id = 0;
  uint64_t persistent_bytes = 0;
  std::vector<uint64_t> slots; // empty = legacy one-to-one typed slots
  bool has_host_imports = false;
  std::vector<hefra::rt::HostImport> host_imports;
  std::vector<hefra::rt::BufferCallSite> buffer_sites;
  std::vector<uint32_t> executables, ranks;
  std::vector<hefra::rt::OutputSpan> outputs;
  uint32_t transport = HEFRA_PLAN_TRANSPORT_NONE;
};
} // namespace
struct HefraVerifiedBundle {
  std::map<uint32_t, Metadata> meta;
  std::map<uint32_t, OwnedCudaMeta> cuda_meta; // keyed by EXEC_META id
  std::map<uint32_t, CpuLaunch> cpu_launches; // keyed by EXEC_META id
  std::map<uint32_t, OwnedDispatchTable> dispatch_tables; // keyed by PLAN_META id
  std::map<uint32_t, OwnedCollectiveTable> collective_tables; // keyed by PLAN_META id
  std::vector<HefraBundleSection> sections;
  std::map<uint32_t, uint32_t> ordinals;
  std::map<uint32_t, std::vector<HefraParamRequirement>> params;
};

namespace {
using View = std::string_view;
constexpr uint32_t kMaxSections = 65536;
constexpr size_t kMaxMetadataBytes = 16 * 1024 * 1024;
constexpr uint64_t kMaxBytes = UINT64_MAX / 8; // SHA-256's 64-bit bit length
constexpr size_t kHeader = 64, kEntry = 64;

HefraStatus error(HefraStatusCode code, const char *why) noexcept {
  HefraStatus s{};
  s.code = code;
  std::snprintf(s.message, sizeof(s.message), "%s", why);
  return s;
}
[[noreturn]] void invalid(const char *why) { throw error(HEFRA_STATUS_VERIFICATION_FAILED, why); }
void check(bool ok, const char *why) {
  if (!ok) invalid(why);
}

template <class F> HefraStatus guarded(F fn) noexcept {
  try {
    fn();
    return {};
  } catch (const HefraStatus &s) {
    return s;
  } catch (const std::bad_alloc &) {
    return error(HEFRA_STATUS_OUT_OF_MEMORY, "bundle allocation failed");
  } catch (...) {
    return error(HEFRA_STATUS_INTERNAL, "internal bundle error");
  }
}

uint32_t le32(const uint8_t *p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
uint64_t le64(const uint8_t *p) { return le32(p) | (uint64_t(le32(p + 4)) << 32); }
void put32(uint8_t *p, uint32_t n) {
  for (unsigned i = 0; i < 4; ++i)
    p[i] = uint8_t(n >> (8 * i));
}
void put64(uint8_t *p, uint64_t n) {
  put32(p, uint32_t(n));
  put32(p + 4, uint32_t(n >> 32));
}

// SHA-256, FIPS 180-4. Digest words and the padded bit length are big endian
// regardless of the HFR0 container's byte order. No allocations or global state.
using Hash = std::array<uint32_t, 8>;
uint32_t rotr(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }
void compress(Hash &h, const uint8_t *p) {
  static constexpr uint32_t k[64] = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
      0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
      0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
      0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
      0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
      0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
      0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
      0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
  uint32_t w[64];
  for (unsigned i = 0; i < 16; ++i, p += 4)
    w[i] = (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
  for (unsigned i = 16; i < 64; ++i) {
    uint32_t x = w[i - 15], y = w[i - 2];
    w[i] = w[i - 16] + (rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)) + w[i - 7] +
           (rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10));
  }
  auto [a, b, c, d, e, f, g, z] = h;
  for (unsigned i = 0; i < 64; ++i) {
    uint32_t t1 = z + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
    uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
    z = g;
    g = f;
    f = e;
    e = d + t1;
    d = c;
    c = b;
    b = a;
    a = t1 + t2;
  }
  h[0] += a;
  h[1] += b;
  h[2] += c;
  h[3] += d;
  h[4] += e;
  h[5] += f;
  h[6] += g;
  h[7] += z;
}
void sha256(const uint8_t *bytes, size_t size, uint8_t *out) {
  Hash h{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  uint64_t bits = uint64_t(size) * 8;
  while (size >= 64) {
    compress(h, bytes);
    bytes += 64;
    size -= 64;
  }
  uint8_t tail[128]{};
  if (size) std::memcpy(tail, bytes, size);
  tail[size] = 0x80;
  size_t end = size < 56 ? 64 : 128;
  for (unsigned i = 0; i < 8; ++i)
    tail[end - 1 - i] = uint8_t(bits >> (8 * i));
  compress(h, tail);
  if (end == 128) compress(h, tail + 64);
  for (uint32_t word : h)
    for (int i = 3; i >= 0; --i)
      *out++ = uint8_t(word >> (8 * i));
}
void check_hash(const uint8_t *p, size_t n, const uint8_t *expected, const char *why) {
  uint8_t digest[32];
  sha256(p, n, digest);
  check(std::memcmp(digest, expected, 32) == 0, why);
}

// Schema-driven parser. Keys are consumed once, in canonical order. No
// general JSON value skipping: nested/unknown semantics cannot bypass policy.
uint64_t decimal(View v, uint64_t max) {
  check(!v.empty() && (v.size() == 1 || v.front() != '0'), "noncanonical unsigned decimal");
  uint64_t n = 0;
  for (char c : v) {
    check(c >= '0' && c <= '9', "invalid unsigned decimal");
    unsigned digit = unsigned(c - '0');
    check(n <= (max - digit) / 10, "decimal overflow");
    n = n * 10 + digit;
  }
  return n;
}
struct Json {
  View rest;
  bool take(char c) {
    if (rest.empty() || rest.front() != c) return false;
    rest.remove_prefix(1);
    return true;
  }
  void need(char c) { check(take(c), "unexpected JSON token"); }
  View str() {
    need('"');
    size_t n = rest.find('"');
    check(n != View::npos, "unterminated string");
    View s = rest.substr(0, n);
    rest.remove_prefix(n + 1);
    // Callers further restrict these to an enum, decimal, hex or identifier.
    return s;
  }
  uint64_t u64() { return decimal(str(), UINT64_MAX); }
  uint32_t u32() {
    size_t n = rest.find_first_not_of("0123456789");
    View v = rest.substr(0, n);
    rest.remove_prefix(v.size());
    return uint32_t(decimal(v, UINT32_MAX));
  }
  template <class F> void array(F item) {
    need('[');
    if (take(']')) return;
    do {
      item();
    } while (take(','));
    need(']');
  }
};
struct Fields {
  Json &j;
  bool first = true;
  explicit Fields(Json &input) : j(input) { j.need('{'); }
  bool opt(View key) {
    Json look = j;
    if ((!first && !look.take(',')) || !look.take('"') || look.rest.substr(0, key.size()) != key)
      return false;
    look.rest.remove_prefix(key.size());
    if (!look.take('"') || !look.take(':')) return false;
    first = false;
    j = look;
    return true;
  }
  void key(View k) { check(opt(k), "missing, unknown, or noncanonical JSON key"); }
  void end() { j.need('}'); }
};

const HefraBundleSection &target(const HefraVerifiedBundle &v, uint32_t id) {
  auto it = v.ordinals.find(id);
  check(it != v.ordinals.end(), "unresolved section id");
  return v.sections[it->second];
}
uint32_t link(const HefraVerifiedBundle &v, uint32_t id, uint32_t kind) {
  check(target(v, id).kind == kind, "section reference has wrong kind");
  return id;
}
void feature_bits(Json &j, Fields &f, uint64_t enabled, Metadata &m) {
  f.key("feature_bits");
  m.fields.feature_bits = j.u64();
  if (m.fields.feature_bits & ~(enabled & HEFRA_FEATURES_SUPPORTED))
    throw error(HEFRA_STATUS_UNSUPPORTED, "unknown or disabled metadata feature");
}
void residue_format(Json &j, Fields &f, Metadata &m) {
  f.key("residue_format");
  auto format = j.str();
  check(format == "canonical_u32_le" || format == "canonical_u64_le", "invalid residue_format");
  m.fields.residue_format =
      format == "canonical_u32_le" ? HEFRA_FORMAT_CANONICAL_U32_LE : HEFRA_FORMAT_CANONICAL_U64_LE;
}

// Restrict names to portable, path-free symbolic identifiers. In particular,
// an absolute/relative path, a drive/URI prefix and dot components cannot be
// made into a trusted key merely by quoting or escaping them in JSON.
bool identifier(View s) {
  if (s.empty() || s.size() > 255 || s.front() == '.') return false;
  for (char c : s) {
    if (!(('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || ('0' <= c && c <= '9') || c == '_' ||
          c == '.' || c == '-'))
      return false;
  }
  return true;
}
bool lower_hex(View s, size_t width) {
  return s.size() == width && std::all_of(s.begin(), s.end(), [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}
uint64_t scale_bits(View s) {
  check(lower_hex(s, 16), "scale_bits must be 16 lowercase hex digits");
  uint64_t n = 0;
  for (char c : s)
    n = n * 16 + (c <= '9' ? c - '0' : 10 + c - 'a');
  check(n != 0 && n < UINT64_C(0x7ff0000000000000), "scale must be positive and finite");
  return n;
}

View name(Json &j) {
  View s = j.str();
  check(identifier(s), "invalid symbolic identifier");
  return s;
}

std::vector<uint32_t> ordered_ids(Json &j) {
  std::vector<uint32_t> values;
  j.array([&] { values.push_back(j.u32()); });
  return values;
}

std::vector<hefra::rt::HefraParamSpan> param_spans(Json &j) {
  std::vector<hefra::rt::HefraParamSpan> spans;
  j.array([&] {
    Fields span(j);
    span.key("byte_length");
    uint64_t len = j.u64();
    span.key("dst_byte_offset");
    uint64_t dst = j.u64();
    span.key("src_byte_offset");
    uint64_t src = j.u64();
    span.end();
    spans.push_back({src, dst, len});
  });
  return spans;
}

HefraParamRequirement param_entry(Json &j) {
  HefraParamRequirement r{};
  auto &d = r.descriptor;
  Fields f(j);
  f.key("byte_length");
  d.byte_length = j.u64();
  f.key("content_id");
  View content = j.str();
  check(lower_hex(content, 64), "content_id must be a lowercase SHA-256 digest");
  d.content_id = content;
  if (f.opt("context_id")) d.context_id = name(j);
  if (f.opt("digit_ids")) d.digit_ids = ordered_ids(j);
  if (f.opt("dtype")) d.dtype = name(j);
  if (f.opt("encoder_convention")) d.encoder_convention = name(j);
  if (f.opt("evk_direction")) d.evk_direction = name(j);
  if (f.opt("gadget")) d.gadget = name(j);
  if (f.opt("keyset_id")) d.keyset_id = name(j);
  if (f.opt("level")) d.level = j.u32();
  if (f.opt("ordered_prime_ids")) d.ordered_prime_ids = ordered_ids(j);
  if (f.opt("rank_spans")) {
    j.array([&] {
      check(r.rank_spans.size() < 64, "too many EVK ranks");
      r.rank_spans.push_back(param_spans(j));
    });
    check(!r.rank_spans.empty(), "empty ranked parameter table");
  }
  if (f.opt("residue_format")) {
    View format = j.str();
    check(format == "canonical_u32_le" || format == "canonical_u64_le",
          "invalid descriptor residue_format");
    d.residue_format = format;
  }
  if (f.opt("scale_bits")) d.scale_bits = scale_bits(j.str());
  f.key("scope");
  d.scope = name(j);
  if (f.opt("shape")) {
    j.array([&] { d.shape.push_back(j.u64()); });
    check(!d.shape.empty(), "empty raw tensor shape");
  }
  f.key("slot_bytes");
  r.slot_bytes = j.u64();
  if (f.opt("slot_order")) d.slot_order = name(j);
  if (r.rank_spans.empty()) {
    f.key("spans");
    r.spans = param_spans(j);
  }
  f.end();
  if (auto st = hefra::rt::check_param_requirement(r); st.code) throw st;
  return r;
}

void param_entries(Json &j, Fields &f, HefraVerifiedBundle &v, uint32_t id) {
  f.key("entries");
  auto &entries = v.params[id];
  // Ordinals survive vector growth and avoid copying the descriptor arrays.
  auto less = [&entries](size_t a, size_t b) { return entries[a].descriptor < entries[b].descriptor; };
  std::set<size_t, decltype(less)> identities(less);
  j.array([&] {
    entries.push_back(param_entry(j));
    check(identities.insert(entries.size() - 1).second, "duplicate parameter descriptor");
  });
}
void check_entry_formats(const std::vector<HefraParamRequirement> &entries, uint32_t format) {
  View residue = format == HEFRA_FORMAT_CANONICAL_U32_LE ? "canonical_u32_le" : "canonical_u64_le";
  for (const auto &r : entries)
    check(r.descriptor.residue_format.empty() || r.descriptor.residue_format == residue,
          "PARAM_INDEX and entry residue formats differ");
}

HefraPlanResources resources(Json &j, Fields &plan, Metadata &m) {
  HefraPlanResources r{HEFRA_PLAN_CPU, 0, 1, 8, 64, 0, 0, 0, 0};
  if (!plan.opt("resources")) return r;
  Fields f(j);
  f.key("arena_alignment");
  r.arena_alignment = j.u32();
  f.key("arena_bytes");
  r.arena_bytes = j.u64();
  f.key("device_kind");
  auto dev = j.str();
  check(dev == "cpu" || dev == "cuda", "unsupported Plan device kind");
  r.device_kind = dev == "cpu" ? HEFRA_PLAN_CPU : HEFRA_PLAN_CUDA;
  f.key("event_capacity");
  r.event_capacity = j.u32();
  if (f.opt("logical_ranks")) {
    j.array([&] {
      uint32_t id = j.u32();
      check(m.ranks.size() < 64 && std::find(m.ranks.begin(), m.ranks.end(), id) == m.ranks.end(),
            "too many or duplicate logical ranks");
      m.ranks.push_back(id);
    });
    check(!m.ranks.empty(), "empty collective domain");
  }
  if (f.opt("output_spans")) {
    // Host-only and communication-only plans have no image or HDS1, but
    // still use the same ordered result import.
    const bool host_only = m.has_host_imports && m.executables.empty() &&
                           (m.ranks.empty() || !m.buffer_sites.empty());
    const bool communication_only = m.collective_table_id && m.executables.empty();
    check((m.dispatch_table_id || host_only || communication_only) && m.fields.imports_id,
          "output spans require a scheduled plan with imports");
    const uint64_t width = m.fields.residue_format == HEFRA_FORMAT_CANONICAL_U32_LE ? 4 : 8;
    const auto ranks = m.ranks.empty() ? 1 : m.ranks.size();
    uint64_t remaining = 64u << 20; // cumulative host-view allocation budget, not per result
    j.array([&] {
      Fields entry(j);
      entry.key("byte_length");
      const auto length = j.u64();
      entry.key("offset");
      const auto off = j.u64();
      entry.key("rank");
      const auto rank = j.u32();
      entry.end();
      check(m.outputs.size() < 64 && rank < ranks && length && length <= remaining &&
                !(length % width) && !(off % width) && off <= r.arena_bytes && length <= r.arena_bytes - off,
            "invalid output span or result budget exceeded");
      // Repeated SSA returns may read the same bytes. Partial overlaps cannot
      // be distinct, simultaneously live whole ciphertexts.
      for (const auto &prev : m.outputs)
        check(rank != prev.rank || (off == prev.offset && length == prev.byte_length) ||
                  off + length <= prev.offset || prev.offset + prev.byte_length <= off,
              "partially overlapping output spans");
      remaining -= length;
      m.outputs.push_back({rank, off, length});
    });
    check(!m.outputs.empty(), "empty output spans");
  }
  if (f.opt("persistent_bytes")) m.persistent_bytes = j.u64();
  f.key("queue_count");
  r.queue_count = j.u32();
  if (f.opt("slot_bytes")) {
    j.array([&] {
      auto bytes = j.u64();
      check(bytes && m.slots.size() < 4096, "invalid physical parameter slots");
      m.slots.push_back(bytes);
    });
    check(!m.slots.empty(), "empty physical parameter slots");
  }
  f.key("staging_chunk_bytes");
  r.staging_chunk_bytes = j.u64();
  f.key("staging_chunks");
  r.staging_chunks = j.u32();
  f.key("target_sm");
  r.target_sm = j.u32();
  if (!m.ranks.empty()) {
    f.key("transport");
    auto transport = j.str();
    check(transport == "host_staged" || (dev == "cuda" && transport == "p2p"),
          "unsupported transport for plan device kind");
    m.transport = transport == "host_staged" ? HEFRA_PLAN_HOST_STAGED : HEFRA_PLAN_P2P;
  }
  f.key("workspace_bytes");
  r.workspace_bytes = j.u64();
  f.end();
  check(r.queue_count && r.queue_count <= 64 && r.event_capacity && r.event_capacity <= 65536 &&
            r.arena_alignment && !(r.arena_alignment & (r.arena_alignment - 1)) &&
            bool(r.staging_chunks) == bool(r.staging_chunk_bytes) &&
            (!r.staging_chunks || r.staging_chunk_bytes <= PTRDIFF_MAX / r.staging_chunks) &&
            (dev == "cpu" ? !r.target_sm : r.target_sm >= 10),
        "invalid Plan resources");
  return r;
}
void buffer_basis(Json &j, std::vector<uint64_t> &basis) {
  std::set<uint64_t> seen;
  j.array([&] {
    auto q = j.u64();
    check(basis.size() < hefra::rt::kMaxBufferBasis && seen.insert(q).second, "invalid buffer call basis");
    basis.push_back(q);
  });
  check(!basis.empty(), "empty buffer call basis");
}
void buffer_ports(Json &j, std::vector<hefra::rt::BufferCallPort> &ports) {
  j.array([&] {
    check(ports.size() < hefra::rt::kMaxBufferPorts, "too many buffer call ports");
    auto &p = ports.emplace_back();
    Fields f(j);
    f.key("basis"); buffer_basis(j, p.basis);
    f.key("ncomp"); p.ncomp = j.u32();
    f.key("offset"); p.offset = j.u64();
    f.key("padded"); p.padded = j.u32();
    f.key("scale_bits"); p.scale_bits = scale_bits(j.str());
    f.end();
    check(p.ncomp >= 1 && p.ncomp <= 3 && p.padded <= 1, "invalid buffer call port");
  });
  check(!ports.empty(), "empty buffer call port list");
}
std::string buffer_params(View hex) {
  check(!hex.empty() && !(hex.size() % 2) && hex.size() <= 2 * hefra::rt::kMaxBufferParams &&
            lower_hex(hex, hex.size()), "invalid buffer call params encoding or size");
  auto digit = [](char c) { return c <= '9' ? c - '0' : 10 + c - 'a'; };
  std::string result(hex.size() / 2, '\0');
  for (size_t i = 0; i < result.size(); ++i)
    result[i] = char(16 * digit(hex[2 * i]) + digit(hex[2 * i + 1]));
  check(hefra::rt::BufferParams(result).valid(), "noncanonical buffer call params JSON");
  return result;
}
void buffer_calls(Json &j, Metadata &m) {
  j.array([&] {
    check(m.buffer_sites.size() < 8192, "too many buffer calls");
    auto &s = m.buffer_sites.emplace_back();
    Fields h(j);
    // Canonical key order distinguishes the two encodings before version.
    if (h.opt("basis")) {
      s.version = HEFRA_BUFFER_CALL_ABI_VERSION;
      buffer_basis(j, s.basis);
      h.key("degree"); s.degree = j.u32();
      h.key("dst"); s.dst = j.u64();
      h.key("dst_padded"); s.dst_padded = j.u32();
      h.key("import"); s.symbol = name(j);
      h.key("ncomp"); s.ncomp = j.u32();
      h.key("src"); s.src = j.u64();
      h.key("src_padded"); s.src_padded = j.u32();
      check(s.ncomp && s.ncomp <= 16 && s.src_padded <= 1 && s.dst_padded <= 1, "invalid buffer call layout");
    } else {
      s.version = HEFRA_BUFFER_CALL_ABI_VERSION_V3;
      h.key("degree"); s.degree = j.u32();
      h.key("import"); s.symbol = name(j);
      h.key("inputs"); buffer_ports(j, s.inputs);
      h.key("outputs"); buffer_ports(j, s.outputs);
      h.key("params"); s.params = buffer_params(j.str());
    }
    h.key("version");
    check(j.u32() == s.version && s.degree >= 2 && !(s.degree & (s.degree - 1)) &&
              s.degree == m.buffer_sites.front().degree && hefra::rt::buffer_symbol(s.symbol),
          "invalid buffer call contract");
    h.end();
  });
  check(!m.buffer_sites.empty(), "empty buffer call table");
}
void validate_buffer_calls(const Metadata &m) {
  const auto &r = m.fields.resources;
  check(m.has_host_imports && m.fields.vm_code_id && m.fields.imports_id &&
            (r.device_kind == HEFRA_PLAN_CUDA || m.ranks.empty()), "missing buffer call imports or invalid domain");
  const uint64_t width = m.fields.residue_format == HEFRA_FORMAT_CANONICAL_U32_LE ? 4 : 8;
  const size_t ranks = m.ranks.empty() ? 1 : m.ranks.size();
  std::map<View, uint32_t> versions;
  for (const auto &s : m.buffer_sites) {
    check(versions.emplace(s.symbol, s.version).first->second == s.version && versions.size() <= 64,
          "conflicting or excessive buffer call symbols");
    auto check_basis = [&](const auto &basis) {
      for (auto q : basis)
        check(hefra::rt::fits_rns_profile(q, m.fields.residue_format) && q % (2ull * s.degree) == 1,
              "invalid buffer call modulus");
    };
    // ncomp <= 16, limbs <= 4096 and degree is u32, so all products fit u64.
    const uint64_t row = width * s.degree;
    if (s.version == HEFRA_BUFFER_CALL_ABI_VERSION) {
      check_basis(s.basis);
      const uint64_t size = row * s.basis.size() * s.ncomp;
      check(size <= r.arena_bytes && std::max(s.src, s.dst) <= r.arena_bytes - size &&
                !(s.src % width || s.dst % width) && std::min(s.src, s.dst) + size <= std::max(s.src, s.dst),
            "overlapping, misaligned or out-of-bounds buffer call");
      continue;
    }
    // All ranks share offsets. Rank zero always owns ceil(basis/ranks)
    // rows, so its actual span dominates every compact or padded shard.
    std::vector<hefra::rt::BufferAccess> spans;
    spans.reserve(s.inputs.size() + s.outputs.size());
    for (auto *ports : {&s.inputs, &s.outputs}) {
      for (const auto &p : *ports) {
        check_basis(p.basis);
        const uint64_t size = row * ((p.basis.size() + ranks - 1) / ranks) * p.ncomp;
        check(!(p.offset % width) && size <= r.arena_bytes && p.offset <= r.arena_bytes - size,
              "misaligned or out-of-bounds buffer call port");
        spans.push_back({p.offset, p.offset + size, ports == &s.outputs});
      }
    }
    check(hefra::rt::disjoint_buffer_writes(spans.data(), spans.size()), "overlapping writable buffer call port");
  }
  std::map<uint32_t, uint32_t> images;
  for (const auto &h : m.host_imports) {
    auto it = versions.find(h.symbol);
    check(it != versions.end(), "embedded buffer import has no call site");
    check(images.emplace(h.image_id, it->second).first->second == it->second,
          "one host image cannot supply different buffer call ABIs");
  }
}
void parse_plan_meta(const HefraVerifiedBundle &v, Json &j, Fields &f, uint64_t enabled, Metadata &m) {
  if (f.opt("collective_table_id")) m.collective_table_id = link(v, j.u32(), HEFRA_SECTION_RODATA);
  if (f.opt("dispatch_table_id")) m.dispatch_table_id = link(v, j.u32(), HEFRA_SECTION_RODATA);
  if (f.opt("exec_meta_ids")) {
    std::set<uint32_t> ids;
    j.array([&] {
      uint32_t id = link(v, j.u32(), HEFRA_SECTION_EXEC_META);
      check(ids.insert(id).second, "duplicate executable id");
      m.executables.push_back(id);
    });
  }
  feature_bits(j, f, enabled, m);
  if (f.opt("host_buffer_sites")) buffer_calls(j, m);
  if (f.opt("host_imports")) {
    m.has_host_imports = true;
    check(m.fields.feature_bits & HEFRA_FEATURE_OPAQUE_CALL_RESEARCH, "host imports require research opt-in");
    std::set<View> symbols;
    j.array([&] {
      Fields h(j);
      h.key("entry");
      auto entry = name(j);
      h.key("image_id");
      auto image_id = link(v, j.u32(), HEFRA_SECTION_HOST_ELF);
      h.key("import");
      auto symbol = name(j);
      h.end();
      check(symbol.find('-') == View::npos && symbol.substr(0, 4) != "hal." && symbol.substr(0, 6) != "param." &&
                symbols.size() < 64 && symbols.insert(symbol).second,
            "invalid, reserved, duplicate or excessive host import");
      m.host_imports.push_back({symbol, entry, image_id});
    });
  }
  if (f.opt("imports_id")) m.fields.imports_id = link(v, j.u32(), HEFRA_SECTION_IMPORTS);
  f.key("numerical_status");
  View status = j.str();
  check(status == "Unknown" ||
            (status == "Proven Safe" && !(m.fields.feature_bits & HEFRA_FEATURES_SUPPORTED)),
        "invalid or unapproved plan numerical_status");
  m.fields.proven_safe = status == "Proven Safe";
  if (f.opt("param_index_id")) m.fields.param_index_id = link(v, j.u32(), HEFRA_SECTION_PARAM_INDEX);
  residue_format(j, f, m);
  m.fields.resources = resources(j, f, m);
  check(!m.has_host_imports || !m.buffer_sites.empty() || (m.ranks.size() <= 1 && m.fields.imports_id),
        "host imports require a single device and HIM1 imports");
  if (f.opt("rodata_id")) m.fields.rodata_id = link(v, j.u32(), HEFRA_SECTION_RODATA);
  f.key("version");
  check(j.u32() == 1, "unsupported JSON version");
  if (f.opt("vm_code_id")) m.fields.vm_code_id = link(v, j.u32(), HEFRA_SECTION_VM_CODE);
  if (!m.buffer_sites.empty()) validate_buffer_calls(m);
}

// Launch metadata is independent of native struct layout and section alignment.
// Check the remaining byte budget before every allocation driven by a wire count.
struct LaunchReader {
  const uint8_t *p;
  size_t left;
  explicit LaunchReader(const HefraBundleSection &wire, size_t limit = kMaxMetadataBytes)
      : p(wire.data), left(wire.length) {
    check(left <= limit, "launch metadata section too large");
  }
  const uint8_t *take(size_t n) {
    check(n <= left, "truncated launch metadata");
    const uint8_t *record = p;
    p += n;
    left -= n;
    return record;
  }
  View entry_name() {
    uint8_t length = *take(1);
    View entry(reinterpret_cast<const char *>(take(length)), length);
    check(identifier(entry), "invalid launch entry_name");
    return entry;
  }
  // Both layouts have contiguous geometry (grid, block, shared_bytes) and
  // arity (constant_count, binding_count), but put queue at different offsets.
  View kernel(const uint8_t *geometry, const uint8_t *arity, uint32_t residue, HefraSessionKernel &k,
              std::vector<HefraSessionBinding> &bindings, bool cuda = false) {
    auto dims = [](uint32_t (&dst)[3], const uint8_t *src) {
      uint64_t product = 1;
      for (unsigned j = 0; j < 3; ++j) {
        dst[j] = le32(src + 4 * j);
        check(dst[j] && product <= UINT64_MAX / dst[j], "invalid launch dimensions");
        product *= dst[j];
      }
    };
    dims(k.grid, geometry);
    dims(k.block, geometry + 12);
    k.shared_bytes = le32(geometry + 24);
    k.constant_count = le32(arity);
    k.binding_count = le32(arity + 4);
    check((cuda || !k.shared_bytes) && k.queue < 64 && k.constant_count <= 64 &&
              k.binding_count <= 4096 && left >= 2 && k.binding_count <= (left - 2) / 48,
          "invalid launch contract");
    bindings.resize(k.binding_count);
    for (auto &b : bindings) {
      const auto *r = take(48);
      b = {le32(r), le32(r + 4), le64(r + 8), le64(r + 16), le64(r + 24), le64(r + 32),
           le32(r + 40), le32(r + 44)};
      bool canonical = b.format == HEFRA_FORMAT_CANONICAL_U32_LE || b.format == HEFRA_FORMAT_CANONICAL_U64_LE;
      check(!b.reserved && b.format <= HEFRA_FORMAT_F32_LE && (!canonical || b.format == residue),
            "invalid launch binding format/flags");
      const unsigned width = b.format == HEFRA_FORMAT_RAW_BYTES ? 1 :
                             b.format == HEFRA_FORMAT_CANONICAL_U32_LE || b.format == HEFRA_FORMAT_F32_LE ? 4 : 8;
      check(b.length && b.length <= UINT64_MAX - b.offset && b.length >= b.min_bytes &&
                b.offset % width == 0 && b.length % width == 0 &&
                (b.bytes_per_constant ? b.constant_index < k.constant_count : !b.constant_index),
            "invalid launch binding range/length rule");
    }
    k.bindings = bindings.empty() ? nullptr : bindings.data();
    return entry_name();
  }
};

uint64_t cpu_profile(const uint8_t *field) {
  uint64_t hash = le64(field);
  check(hash == HEFRA_CPU_BASELINE_X86_64 || hash == HEFRA_CPU_BASELINE_AARCH64, "unknown CPU profile");
  return hash;
}
void parse_cpu_launch(const HefraBundleSection &wire, uint32_t residue, CpuLaunch &out) {
  LaunchReader in(wire);
  const auto *header = in.take(16);
  check(!std::memcmp(header, "HCL1", 4), "invalid CPU launch magic/version");
  const uint32_t count = le32(header + 4);
  out.target_hash = cpu_profile(header + 8);
  check(count && count <= 4096 && count <= in.left / 42, "invalid HCL1 kernel count");
  out.kernels.resize(count);
  out.bindings.resize(count);
  for (uint32_t i = 0; i < count; ++i) {
    const auto *k = in.take(40);
    out.kernels[i].queue = le32(k + 28);
    out.entry_names.push_back(in.kernel(k, k + 32, residue, out.kernels[i], out.bindings[i]));
  }
  check(!in.left, "trailing bytes in HCL1 records");
}

void parse_cuda_meta(const HefraBundleSection &wire, uint32_t residue, OwnedCudaMeta &out) {
  LaunchReader in(wire);
  const auto *h = in.take(24);
  check(!std::memcmp(h, "HCK1", 4) && le32(h + 4) == 1 && !le32(h + 8), "invalid HCK1 header");
  const uint32_t sm = le32(h + 12), features = le32(h + 16), count = le32(h + 20);
  check(sm && count && count <= 16384 && count <= in.left / 34, "invalid HCK1 target/count");
  out.table.kernels.resize(count);
  out.storage.resize(count); // stable even for short strings
  for (uint32_t i = 0; i < count; ++i) {
    auto &m = out.table.kernels[i];
    auto &owned = out.storage[i];
    auto *k = in.take(32);
    m.abi_version = HEFRA_DISPATCH_ABI_VERSION;
    m.struct_size = sizeof(m);
    m.target_sm = sm;
    m.target_feature_flags = features;
    m.binding_count = le32(k);
    m.constant_count = le32(k + 4);
    for (unsigned j = 0; j < 3; ++j) m.fixed_block_dim[j] = le32(k + 8 + 4*j);
    auto &block = m.fixed_block_dim;
    check(bool(block[0]) == bool(block[1]) && bool(block[1]) == bool(block[2]), "partially fixed HCK1 block");
    m.max_dynamic_shared_bytes = le32(k + 20);
    m.in_place_pair_count = le32(k + 24);
    check(m.binding_count <= 4096 && m.constant_count <= 64 && m.in_place_pair_count <= 4096 && !le32(k + 28),
          "invalid HCK1 arity/flags");
    m.binding_access = in.take(m.binding_count);
    m.binding_format = in.take(m.binding_count);
    const auto *align = in.take(4 * m.binding_count);
    owned.alignment.reserve(m.binding_count);
    for (uint32_t j = 0; j < m.binding_count; ++j) {
      uint32_t a = le32(align + 4*j), f = m.binding_format[j];
      check(m.binding_access[j] <= HEFRA_BINDING_RW && f <= HEFRA_FORMAT_F32_LE && a && !(a & (a - 1)) &&
                ((f != HEFRA_FORMAT_CANONICAL_U32_LE && f != HEFRA_FORMAT_CANONICAL_U64_LE) || f == residue),
            "invalid HCK1 binding contract");
      owned.alignment.push_back(a);
    }
    m.binding_min_align = owned.alignment.data();
    const auto *pairs = in.take(4 * m.in_place_pair_count);
    if (m.in_place_pair_count) owned.pairs = std::make_unique<CudaKernelStorage::Pair[]>(m.in_place_pair_count);
    std::set<uint32_t> seen;
    for (uint32_t j = 0; j < m.in_place_pair_count; ++j) {
      uint32_t pair = le32(pairs + 4*j);
      uint16_t a = uint16_t(pair), b = uint16_t(pair >> 16);
      check(a < m.binding_count && b < m.binding_count && m.binding_access[a] == HEFRA_BINDING_RO &&
                m.binding_access[b] == HEFRA_BINDING_RW && m.binding_format[a] == m.binding_format[b] &&
                seen.insert(pair).second, "invalid or duplicate HCK1 in-place pair");
      owned.pairs[j][0] = a;
      owned.pairs[j][1] = b;
    }
    m.in_place_pairs = owned.pairs.get();
    owned.name = in.entry_name();
    m.entry_name = owned.name.c_str();
  }
  check(!in.left, "trailing bytes in HCK1 records");
}

// The PARAM_INDEX descriptors and their agreement with the plan's residue
// format have already been verified. No mount or parameter payload is needed.
void check_resource_span(const Metadata &m, const std::vector<HefraParamRequirement> *params,
                         uint32_t resource, uint32_t format, uint64_t offset, uint64_t length,
                         bool allow_persistent) {
  const auto &plan = m.fields;
  uint64_t bytes;
  if (resource == HEFRA_RESOURCE_PERSISTENT) {
    check(allow_persistent && m.persistent_bytes, "persistent binding requires HDS1 v2+ and reserved storage");
    bytes = m.persistent_bytes;
  } else if (resource < 2) {
    bytes = resource == 0 ? plan.resources.arena_bytes : plan.resources.workspace_bytes;
  } else if (!m.slots.empty()) {
    check(resource - 2 < m.slots.size(), "unknown physical parameter slot");
    bytes = m.slots[resource - 2];
  } else {
    uint32_t slot = resource - 2;
    check(params && slot < params->size(), "unknown parameter slot");
    const auto &param = (*params)[slot];
    bytes = param.slot_bytes;
    const auto &d = param.descriptor;
    uint32_t expected = plan.residue_format; // pt, evk
    if (d.scope == "coeff") expected = HEFRA_FORMAT_I64_LE;
    if (d.scope == "raw") {
      expected = d.dtype == "f64_le" ? HEFRA_FORMAT_F64_LE :
                 d.dtype == "f32_le" ? HEFRA_FORMAT_F32_LE : HEFRA_FORMAT_RAW_BYTES;
    }
    check(format == expected, "wrong parameter slot format");
  }
  check(offset <= bytes && length <= bytes - offset, "span exceeds plan resource");
}
void parse_dispatch_table(const HefraVerifiedBundle &v, const Metadata &plan, OwnedDispatchTable &out) {
  const auto &p = plan.fields;
  const auto &wire = target(v, plan.dispatch_table_id);
  using hefra::rt::DispatchTable;
  LaunchReader in(wire, DispatchTable::max_bytes);
  const auto *header = in.take(24);
  const uint32_t version = le32(header + 4);
  const bool cuda = p.resources.device_kind == HEFRA_PLAN_CUDA;
  check(!std::memcmp(header, "HDS1", 4) && version >= 1 && version <= 4 && !le32(header + 8),
        "invalid HDS1 magic/version/flags");
  check(version != 2 || wire.length <= kMaxMetadataBytes, "HDS1 v2 section too large");
  check((!cuda || version >= 2) && (plan.ranks.empty() || version >= 3),
        "unsupported HDS1 device or collective domain");
  out.table.version = version;
  const uint32_t rank_count = plan.ranks.empty() ? 1 : uint32_t(plan.ranks.size());
  const uint32_t allowed_flags = (version >= 2 ? HEFRA_SITE_FLAG_INIT_ONLY : 0u) |
                                 (version >= 3 ? HEFRA_SITE_FLAG_STATIC_CONSTANTS : 0u);
  std::set<uint32_t> authorized(plan.executables.begin(), plan.executables.end());
  for (uint32_t id : authorized) {
    check(!v.cpu_launches.count(id), "HDS1 plan also references HCL1");
    link(v, v.meta.at(id).fields.image_id, cuda ? HEFRA_SECTION_CUDA_CUBIN : HEFRA_SECTION_CPU_ELF);
    check(!cuda || v.cuda_meta.count(id), "missing HCK1 for scheduled CUBIN");
  }
  const auto *params = p.param_index_id ? &v.params.at(p.param_index_id) : nullptr;
  const uint32_t n = le32(header + 12);
  out.table.cpu_target_hash = cuda ? le64(header + 16) : cpu_profile(header + 16);
  check(!cuda || !out.table.cpu_target_hash, "nonzero CUDA schedule CPU hash");
  uint32_t count = n;
  if (version == 4) {
    const auto *ext = in.take(8);
    count = le32(ext);
    const uint32_t bytes = le32(ext + 4);
    check(n && n <= DispatchTable::max_schedule_sites && count && count <= n &&
              count <= DispatchTable::max_descriptors && count <= bytes / 58 &&
              uint64_t(bytes) + 4ull * n == in.left, "invalid HDS1 dictionary size");
    // Limit the record reader before parsing any variable-length kernel.
    const auto *ids = in.p + bytes;
    in.left = bytes;
    out.table.schedule.reserve(n);
    uint32_t next = 0;
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t id = le32(ids + 4 * i);
      check(id < count && id <= next, "invalid HDS1 descriptor reference or first-use order");
      if (id == next) ++next;
      out.table.schedule.push_back(id);
    }
    check(next == count, "unused HDS1 descriptor");
  } else {
    check(count && count <= (version == 2 ? 16384u : DispatchTable::max_descriptors) && count <= in.left / 58,
          "invalid HDS1 site count");
  }
  out.table.sites.resize(count);
  out.bindings.resize(count);
  for (uint32_t i = 0; i < count; ++i) {
    const auto *s = in.take(56);
    auto &site = out.table.sites[i];
    site.exec_meta_id = le32(s);
    site.kernel_ordinal = le32(s + 4);
    site.launch.queue = le32(s + 12);
    check(authorized.count(site.exec_meta_id), "HDS1 executable not in plan");
    uint32_t flags = le32(s + 52);
    site.rank = le32(s + 8);
    check(site.rank < rank_count && !(flags & ~allowed_flags), "invalid HDS1 rank/flags");
    site.init_only = flags & HEFRA_SITE_FLAG_INIT_ONLY;
    site.has_static_constants = flags & HEFRA_SITE_FLAG_STATIC_CONSTANTS;
    check(site.launch.queue < p.resources.queue_count, "invalid HDS1 queue");
    auto &launch = site.launch;
    site.entry_name = in.kernel(s + 16, s + 44, p.residue_format, launch, out.bindings[i], cuda);
    if (site.has_static_constants) {
      const auto *words = in.take(8 * launch.constant_count); // count <= 64
      site.static_constants.resize(launch.constant_count);
      for (uint32_t j = 0; j < launch.constant_count; ++j)
        site.static_constants[j] = le64(words + 8 * j);
    }
    site.record_bytes = uint32_t(in.p - s);
    if (cuda) {
      const auto &kernels = v.cuda_meta.at(site.exec_meta_id).table.kernels;
      check(site.kernel_ordinal < kernels.size(), "invalid HDS1 CUDA ordinal");
      const auto &m = kernels[site.kernel_ordinal];
      check(site.entry_name == m.entry_name && launch.shared_bytes <= m.max_dynamic_shared_bytes &&
                (!m.fixed_block_dim[0] || std::equal(launch.block, launch.block + 3, m.fixed_block_dim)) &&
                launch.binding_count == m.binding_count && launch.constant_count == m.constant_count,
            "HDS1 CUDA site disagrees with HCK1");
    }
    for (const auto &b : out.bindings[i]) {
      check_resource_span(plan, params, b.resource, b.format, b.offset, b.length, version >= 2);
      if (site.has_static_constants) {
        const uint64_t value = b.bytes_per_constant ? site.static_constants[b.constant_index] : 0;
        check(hefra::rt::covers_binding_minimum(b.length, b.min_bytes, b.bytes_per_constant, value),
              "HDS1 binding too short for static constants");
      }
    }
  }
  check(!in.left, "trailing bytes in HDS1 records");
}

void parse_collective_table(const HefraVerifiedBundle &v, const Metadata &plan, OwnedCollectiveTable &out) {
  check(!plan.ranks.empty(), "HCG1 requires explicit logical ranks");
  const uint32_t n = uint32_t(plan.ranks.size());
  const auto &p = plan.fields;
  const auto *params = p.param_index_id ? &v.params.at(p.param_index_id) : nullptr;
  const uint64_t width = p.residue_format == HEFRA_FORMAT_CANONICAL_U32_LE ? 4 : 8;
  LaunchReader in(target(v, plan.collective_table_id));
  const auto *h = in.take(16);
  const uint32_t version = le32(h + 4), count = le32(h + 12);
  check(!std::memcmp(h, "HCG1", 4) && (version == 1 || version == 2) && !le32(h + 8), "invalid HCG1 header");
  const size_t minimum = version == 1 ? 24 + 24 * n : 48;
  check(count && count <= 16384 && count <= in.left / minimum, "invalid HCG1 record count");
  out.table.records.reserve(count);
  out.storage.reserve(count);
  auto check_span = [&](uint32_t resource, uint64_t offset, uint64_t bytes) {
    check(offset % width == 0, "unaligned HCG1 operand span");
    check_resource_span(plan, params, resource, p.residue_format, offset, bytes, false);
  };
  for (uint32_t i = 0; i < count; ++i) {
    const auto *r = in.take(24);
    if (version == 2 && le32(r) == 5) {
      const auto *span = in.take(24);
      hefra::rt::TransferRecord t{le32(r + 4), le32(r + 8), le32(r + 12), le32(r + 16),
                                  le64(span), le64(span + 8), le64(span + 16)};
      check(!le32(r + 20) && t.src_rank < n && t.dst_rank < n && t.src_rank != t.dst_rank &&
                t.src_resource < 2 && t.dst_resource < 2 && t.byte_length &&
                t.byte_length <= PTRDIFF_MAX && !(t.byte_length % width), "invalid HCG1 transfer");
      check_span(t.src_resource, t.src_offset, t.byte_length);
      check_span(t.dst_resource, t.dst_offset, t.byte_length);
      out.table.peer_sources[t.dst_rank] |= UINT64_C(1) << t.src_rank;
      out.table.records.emplace_back(t);
      continue;
    }
    auto &storage = out.storage.emplace_back();
    HefraSessionCollective g{le32(r), le32(r + 4), le32(r + 8), n, le64(r + 16), nullptr, nullptr};
    const bool broadcast = g.op == HEFRA_COLLECTIVE_BROADCAST;
    const bool all_gather = g.op == HEFRA_COLLECTIVE_ALL_GATHER;
    const bool reduce = g.op == HEFRA_COLLECTIVE_ALL_REDUCE_MOD;
    const bool gather_limbs = g.op == HEFRA_COLLECTIVE_GATHER_LIMBS;
    const bool scatter = version == 2 && g.op == hefra::rt::channel::scatter_mod;
    check(!le32(r + 12) && (scatter || ((broadcast || all_gather || reduce || gather_limbs) &&
              g.root < n && (broadcast || gather_limbs || !g.root))), "invalid HCG1 operation/root/flags");
    const uint64_t contributors = scatter ? le64(in.take(8)) : 0;
    if (scatter)
      check(plan.transport == HEFRA_PLAN_P2P && g.root && g.root < g.limbs &&
                g.limbs <= hefra::rt::channel::max_scatter_basis && g.coeffs <= 65536 &&
                contributors && (n == 64 || !(contributors >> n)), "invalid HCG1 reduce-scatter");
    check(g.limbs && g.coeffs && g.coeffs <= uint64_t(PTRDIFF_MAX) / width / g.limbs,
          "invalid HCG1 dimensions");
    const uint64_t row_bytes = width * g.coeffs, payload = row_bytes * g.limbs, parts = all_gather ? n : 1;
    check(payload <= uint64_t(PTRDIFF_MAX) / parts, "HCG1 output size overflow");
    if (reduce || scatter) {
      const auto *words = in.take(size_t(g.limbs) * 8);
      storage.moduli.resize(g.limbs);
      for (uint32_t l = 0; l < g.limbs; ++l) {
        uint64_t q = le64(words + size_t(l) * 8);
        check(hefra::rt::fits_rns_profile(q, p.residue_format), "invalid HCG1 modulus");
        storage.moduli[l] = q;
      }
      g.moduli = storage.moduli.data();
    }
    const auto *ops = in.take(24 * n);
    storage.operands.resize(n);
    uint64_t senders = 0;
    for (uint32_t rank = 0; rank < n; ++rank) {
      const auto *o = ops + 24 * rank;
      auto &operand = storage.operands[rank];
      operand = {le32(o), le32(o + 4), le64(o + 8), le64(o + 16)};
      uint64_t output = gather_limbs && rank != g.root ? 0 : payload * parts;
      uint64_t send = broadcast && rank != g.root ? 0 : payload;
      if (scatter) {
        check(operand.send_resource < 2 && operand.recv_resource < 2, "invalid HCG1 reduce-scatter resource");
        send = (contributors >> rank) & 1 ? 2 * payload : 0;
        output = 2 * row_bytes * hefra::rt::channel::scatter_rows(g.root, g.limbs, n, rank);
      }
      if (gather_limbs)
        send = row_bytes * hefra::rt::channel::gather_limb_rows(g.limbs, n, rank);
      if (output)
        check_span(operand.recv_resource, operand.recv_offset, output);
      else
        check(!operand.recv_resource && !operand.recv_offset, "noncanonical unused HCG1 recv");
      if (send) {
        check_span(operand.send_resource, operand.send_offset, send);
        senders |= UINT64_C(1) << rank;
      } else {
        check(!operand.send_resource && !operand.send_offset, "noncanonical unused HCG1 send");
      }
      // Different ranks have disjoint allocations, even for the same resource id.
      if (send && output && operand.send_resource == operand.recv_resource)
        check(operand.send_offset + send <= operand.recv_offset ||
                  operand.recv_offset + output <= operand.send_offset,
              "overlapping HCG1 operands");
    }
    // A receiving stream reads every active send, except its own via D2D.
    for (uint32_t dst = 0; dst < n; ++dst)
      if ((!gather_limbs || dst == g.root) && (!scatter || dst < g.root))
        out.table.peer_sources[dst] |= senders & ~(UINT64_C(1) << dst);
    g.operands = storage.operands.data();
    if (scatter) {
      out.table.records.emplace_back(hefra::rt::ScatterRecord{g, contributors});
    } else {
      out.table.records.emplace_back(uint32_t(out.table.groups.size()));
      out.table.groups.push_back(g);
    }
  }
  check(!in.left, "trailing bytes in HCG1 records");
}

void parse_metadata(HefraVerifiedBundle &v, uint64_t enabled) {
  bool have_plan_index = false;
  std::set<uint32_t> launch_sections;
  for (const auto &s : v.sections) {
    if (s.kind == HEFRA_SECTION_PLAN_INDEX) {
      check(!have_plan_index && s.length % 4 == 0 && s.length / 4 <= v.sections.size(),
            "invalid PLAN_INDEX");
      have_plan_index = true;
      std::set<uint32_t> ids;
      for (size_t i = 0; i < s.length; i += 4)
        check(ids.insert(link(v, le32(s.data + i), HEFRA_SECTION_PLAN_META)).second, "duplicate plan id");
      continue;
    }
    if (s.kind != HEFRA_SECTION_PLAN_META && s.kind != HEFRA_SECTION_EXEC_META &&
        s.kind != HEFRA_SECTION_PARAM_INDEX)
      continue;
    check(s.length <= kMaxMetadataBytes, "metadata section too large");
    Json j{View(reinterpret_cast<const char *>(s.data), s.length)};
    Fields f(j);
    Metadata &m = v.meta[s.id];
    m.fields.kind = s.kind;
    switch (s.kind) {
    case HEFRA_SECTION_PLAN_META:
      parse_plan_meta(v, j, f, enabled, m);
      if (m.collective_table_id)
        check(launch_sections.insert(m.collective_table_id).second, "collective table has multiple owners");
      if (m.dispatch_table_id)
        check(launch_sections.insert(m.dispatch_table_id).second, "dispatch table has multiple owners");
      break;
    case HEFRA_SECTION_EXEC_META: {
      uint32_t launch_id = 0;
      if (f.opt("cpu_launch_id")) {
        launch_id = link(v, j.u32(), HEFRA_SECTION_RODATA);
        check(launch_sections.insert(launch_id).second, "CPU launch section has multiple owners");
      }
      uint32_t cuda_id = 0;
      if (f.opt("cuda_meta_id")) {
        cuda_id = link(v, j.u32(), HEFRA_SECTION_RODATA);
        check(!launch_id && launch_sections.insert(cuda_id).second, "conflicting CUDA metadata owner");
      }
      feature_bits(j, f, enabled, m);
      if (f.opt("image_id")) {
        m.fields.image_id = j.u32();
        uint32_t kind = target(v, m.fields.image_id).kind;
        check(kind == HEFRA_SECTION_CPU_ELF || kind == HEFRA_SECTION_CUDA_CUBIN,
              "invalid executable image reference");
      }
      residue_format(j, f, m);
      f.key("version");
      check(j.u32() == 1, "unsupported JSON version");
      if (cuda_id) {
        link(v, m.fields.image_id, HEFRA_SECTION_CUDA_CUBIN);
        parse_cuda_meta(target(v, cuda_id), m.fields.residue_format, v.cuda_meta[s.id]);
      } else if (launch_id) {
        link(v, m.fields.image_id, HEFRA_SECTION_CPU_ELF);
        parse_cpu_launch(target(v, launch_id), m.fields.residue_format, v.cpu_launches[s.id]);
      }
      break;
    }
    case HEFRA_SECTION_PARAM_INDEX:
      param_entries(j, f, v, s.id);
      feature_bits(j, f, enabled, m);
      residue_format(j, f, m);
      check_entry_formats(v.params.at(s.id), m.fields.residue_format);
      f.key("version");
      check(j.u32() == 1, "unsupported JSON version");
      break;
    }
    f.end();
    check(j.rest.empty(), "trailing metadata bytes");
  }
  for (const auto &kv : v.meta) {
    const auto &plan = kv.second.fields;
    auto compatible = [&](uint32_t id) {
      const auto &child = v.meta.at(id).fields;
      check(plan.residue_format == child.residue_format, "plan and linked metadata residue formats differ");
      check((child.feature_bits & ~plan.feature_bits) == 0, "plan omits linked metadata feature");
    };
    for (auto id : kv.second.executables) {
      compatible(id);
      if (auto m = v.cuda_meta.find(id); m != v.cuda_meta.end() && plan.resources.device_kind == HEFRA_PLAN_CUDA)
        check(m->second.table.kernels.front().target_sm == plan.resources.target_sm, "HCK1/plan target SM mismatch");
    }
    const auto &slots = kv.second.slots;
    if (!slots.empty()) {
      check(plan.param_index_id && !v.params.at(plan.param_index_id).empty(), "physical slots without parameters");
      auto capacity = *std::max_element(slots.begin(), slots.end());
      for (const auto &param : v.params.at(plan.param_index_id))
        check(param.slot_bytes <= capacity, "parameter fits no physical slot");
    }
    if (plan.param_index_id) {
      compatible(plan.param_index_id);
      for (const auto &param : v.params.at(plan.param_index_id))
        if (!param.rank_spans.empty())
          check(plan.resources.device_kind == HEFRA_PLAN_CUDA && !slots.empty() &&
                    param.rank_spans.size() == kv.second.ranks.size(),
                "ranked EVK requires matching CUDA domain and physical slots");
    }
    check(!launch_sections.count(plan.rodata_id), "launch metadata reused as VM constants");
    if (kv.second.dispatch_table_id)
      parse_dispatch_table(v, kv.second, v.dispatch_tables[kv.first]);
    if (kv.second.collective_table_id)
      parse_collective_table(v, kv.second, v.collective_tables[kv.first]);
  }
}

void add_section(HefraVerifiedBundle &v, const HefraBundleSection &s) {
  check(s.kind >= HEFRA_SECTION_PLAN_INDEX && s.kind <= HEFRA_SECTION_HOST_ELF, "unknown TOC kind");
  check(s.id != 0 && v.ordinals.emplace(s.id, uint32_t(v.sections.size())).second,
        "zero or duplicate section id");
  check(s.alignment && !(s.alignment & (s.alignment - 1)), "section alignment not a power of two");
  check(s.length || s.kind == HEFRA_SECTION_IMPORTS || s.kind == HEFRA_SECTION_RODATA, "empty section");
  v.sections.push_back(s);
}

std::unique_ptr<HefraVerifiedBundle> verify(const uint8_t *bytes, size_t size, uint64_t enabled) {
  check(size >= kHeader && size <= kMaxBytes, "invalid bundle size");
  check(std::memcmp(bytes, "HFR0", 4) == 0 && le32(bytes + 4) == 1, "invalid bundle magic or version");
  check(le64(bytes + 8) == size && le32(bytes + 28) == 0, "invalid header length or flags");
  uint64_t toc = le64(bytes + 16);
  uint32_t count = le32(bytes + 24);
  check(count && count <= kMaxSections, "invalid TOC count");
  size_t toc_bytes = kEntry * count;
  check(toc >= kHeader && toc % 8 == 0 && toc <= size && toc_bytes <= size - toc, "invalid TOC range");
  check_hash(bytes + toc, toc_bytes, bytes + 32, "TOC hash mismatch");

  auto v = std::make_unique<HefraVerifiedBundle>();
  v->sections.reserve(count);
  std::vector<std::pair<size_t, size_t>> ranges{{0, kHeader}, {toc, toc + toc_bytes}};
  for (uint32_t i = 0; i < count; ++i) {
    const uint8_t *e = bytes + toc + i * kEntry;
    uint64_t off = le64(e + 8), len = le64(e + 16);
    uint32_t align = le32(e + 24);
    check(off >= kHeader && off <= size && len <= size - off, "section out of bounds");
    check(align && off % align == 0 && le32(e + 28) == 0, "misaligned section or unsupported flags");
    add_section(*v, {le32(e), le32(e + 4), align, bytes + off, size_t(len)});
    ranges.emplace_back(off, off + len);
  }
  // Establish disjointness BEFORE hashing sections (reject alias-amplified
  // work). Unassigned bytes are padding, never unhashed covert payloads.
  std::sort(ranges.begin(), ranges.end());
  size_t end = 0;
  for (auto [a, b] : ranges) {
    check(a >= end, "overlapping bundle ranges");
    check(std::all_of(bytes + end, bytes + a, [](uint8_t x) { return x == 0; }), "nonzero bundle padding");
    end = b;
  }
  check(end == size, "unassigned trailing bytes");
  for (uint32_t i = 0; i < count; ++i) {
    const auto &s = v->sections[i];
    check_hash(s.data, s.length, bytes + toc + i * kEntry + 32, "section hash mismatch");
  }
  parse_metadata(*v, enabled);
  return v;
}

} // namespace

extern "C" HefraStatus hefra_bundle_sha256(const uint8_t *bytes, size_t size, uint8_t out_digest[32]) {
  if ((!bytes && size) || !out_digest || size > kMaxBytes)
    return error(HEFRA_STATUS_INVALID_ARGUMENT, "invalid digest input");
  sha256(bytes, size, out_digest);
  return {};
}
extern "C" HefraStatus hefra_bundle_serialize(const HefraBundleSection *sections, uint32_t count,
                                              uint8_t **out_bytes, size_t *out_size) {
  if (out_bytes) *out_bytes = nullptr;
  if (out_size) *out_size = 0;
  if (!out_bytes || !out_size || !sections || !count || count > kMaxSections)
    return error(HEFRA_STATUS_INVALID_ARGUMENT, "invalid bundle serializer arguments");
  return guarded([&] {
    HefraVerifiedBundle v;
    std::vector<size_t> offsets;
    size_t end = kHeader + count * kEntry;
    for (uint32_t i = 0; i < count; ++i) {
      const auto &s = sections[i];
      check(s.data || !s.length, "missing section input");
      add_section(v, s);
      size_t gap = (-end) & size_t(s.alignment - 1);
      check(gap <= kMaxBytes - end && s.length <= kMaxBytes - end - gap, "bundle size overflow");
      offsets.push_back(end + gap);
      end += gap + s.length;
    }
    parse_metadata(v, HEFRA_FEATURES_SUPPORTED);
    std::unique_ptr<uint8_t, decltype(&std::free)> file(static_cast<uint8_t *>(std::calloc(1, end)),
                                                        &std::free);
    if (!file) throw std::bad_alloc();
    uint8_t *p = file.get();
    std::memcpy(p, "HFR0", 4);
    put32(p + 4, 1);
    put64(p + 8, end);
    put64(p + 16, kHeader);
    put32(p + 24, count);
    for (uint32_t i = 0; i < count; ++i) {
      uint8_t *e = p + kHeader + i * kEntry;
      const auto &s = sections[i];
      put32(e, s.kind);
      put32(e + 4, s.id);
      put64(e + 8, offsets[i]);
      put64(e + 16, s.length);
      put32(e + 24, s.alignment);
      if (s.length) std::memcpy(p + offsets[i], s.data, s.length);
      sha256(p + offsets[i], s.length, e + 32);
    }
    sha256(p + kHeader, count * kEntry, p + 32);
    *out_size = end;
    *out_bytes = file.release();
  });
}
extern "C" void hefra_bundle_free(void *bytes) { std::free(bytes); }
extern "C" HefraStatus hefra_bundle_verify(const uint8_t *bytes, size_t size, uint64_t enabled_features,
                                           HefraVerifiedBundle **out) {
  if (out) *out = nullptr;
  if (!out || !bytes) return error(HEFRA_STATUS_INVALID_ARGUMENT, "invalid verify arguments");
  return guarded([&] { *out = verify(bytes, size, enabled_features).release(); });
}
extern "C" void hefra_bundle_destroy(HefraVerifiedBundle *bundle) { delete bundle; }
extern "C" uint32_t hefra_bundle_count(const HefraVerifiedBundle *bundle) {
  return bundle ? uint32_t(bundle->sections.size()) : 0;
}
extern "C" HefraStatus hefra_bundle_at(const HefraVerifiedBundle *bundle, uint32_t ordinal,
                                       HefraBundleSection *out) {
  if (out) *out = {};
  if (!bundle || !out) return error(HEFRA_STATUS_INVALID_ARGUMENT, "invalid bundle_at arguments");
  if (ordinal >= bundle->sections.size()) return error(HEFRA_STATUS_NOT_FOUND, "TOC ordinal out of range");
  *out = bundle->sections[ordinal];
  return {};
}
extern "C" HefraStatus hefra_bundle_find(const HefraVerifiedBundle *bundle, uint32_t id,
                                         HefraBundleSection *out) {
  if (out) *out = {};
  if (!bundle || !out) return error(HEFRA_STATUS_INVALID_ARGUMENT, "invalid bundle_find arguments");
  auto it = bundle->ordinals.find(id);
  if (it == bundle->ordinals.end()) return error(HEFRA_STATUS_NOT_FOUND, "section id not found");
  *out = bundle->sections[it->second];
  return {};
}
extern "C" HefraStatus hefra_bundle_metadata(const HefraVerifiedBundle *bundle, uint32_t id,
                                             HefraBundleMetadata *out) {
  if (out) *out = {};
  if (!bundle || !out) return error(HEFRA_STATUS_INVALID_ARGUMENT, "invalid metadata arguments");
  auto it = bundle->meta.find(id);
  if (it == bundle->meta.end()) return error(HEFRA_STATUS_NOT_FOUND, "metadata id not found");
  *out = it->second.fields;
  out->exec_meta_count = static_cast<uint32_t>(it->second.executables.size());
  out->exec_meta_ids = it->second.executables.data();
  return {};
}
const std::vector<hefra::rt::HostImport> *hefra::rt::host_imports(const HefraVerifiedBundle &v, uint32_t id) {
  auto it = v.meta.find(id);
  return it == v.meta.end() || !it->second.has_host_imports ? nullptr : &it->second.host_imports;
}
const std::vector<hefra::rt::BufferCallSite> &hefra::rt::buffer_call_sites(const HefraVerifiedBundle &v, uint32_t id) {
  return v.meta.at(id).buffer_sites;
}
const hefra::rt::CudaMetaTable *hefra::rt::cuda_meta_table(const HefraVerifiedBundle &v, uint32_t id) {
  auto it = v.cuda_meta.find(id);
  return it == v.cuda_meta.end() ? nullptr : &it->second.table;
}
uint64_t hefra::rt::persistent_bytes(const HefraVerifiedBundle &v, uint32_t id) {
  auto it = v.meta.find(id);
  return it == v.meta.end() ? 0 : it->second.persistent_bytes;
}
const std::vector<uint64_t> *hefra::rt::physical_slot_bytes(const HefraVerifiedBundle &v, uint32_t id) {
  auto it = v.meta.find(id);
  return it == v.meta.end() || it->second.slots.empty() ? nullptr : &it->second.slots;
}
const std::vector<hefra::rt::OutputSpan> *hefra::rt::output_spans(const HefraVerifiedBundle &v, uint32_t id) {
  auto it = v.meta.find(id);
  return it == v.meta.end() || it->second.outputs.empty() ? nullptr : &it->second.outputs;
}
const hefra::rt::DispatchTable *hefra::rt::dispatch_table(const HefraVerifiedBundle &v, uint32_t plan_id) {
  auto it = v.dispatch_tables.find(plan_id);
  return it == v.dispatch_tables.end() ? nullptr : &it->second.table;
}
const hefra::rt::CollectiveTable *hefra::rt::collective_table(const HefraVerifiedBundle &v, uint32_t plan_id) {
  auto it = v.collective_tables.find(plan_id);
  return it == v.collective_tables.end() ? nullptr : &it->second.table;
}
std::string_view hefra::rt::cpu_entry_name(const HefraVerifiedBundle &v, uint32_t id, uint32_t ordinal) {
  auto it = v.cpu_launches.find(id);
  return it == v.cpu_launches.end() ? std::string_view{} : it->second.entry_names.at(ordinal);
}
extern "C" HefraStatus hefra_bundle_cpu_launch(const HefraVerifiedBundle *bundle, uint32_t id,
                                               HefraSessionExecutable *out, uint64_t *hash) {
  if (out) *out = {};
  if (hash) *hash = 0;
  if (!bundle || !out || !hash) return error(HEFRA_STATUS_INVALID_ARGUMENT, "invalid CPU launch arguments");
  auto it = bundle->cpu_launches.find(id);
  if (it == bundle->cpu_launches.end()) return error(HEFRA_STATUS_NOT_FOUND, "no HCL1 CPU contract");
  const auto &launch = it->second;
  *out = {id, uint32_t(launch.kernels.size()), launch.kernels.data(), nullptr, nullptr};
  *hash = launch.target_hash;
  return {};
}
extern "C" HefraStatus hefra_bundle_plan_domain(const HefraVerifiedBundle *bundle, uint32_t id,
                                                HefraPlanDomain *out) {
  if (out) *out = {};
  if (!bundle || !out) return error(HEFRA_STATUS_INVALID_ARGUMENT, "invalid plan domain arguments");
  auto it = bundle->meta.find(id);
  if (it == bundle->meta.end() || it->second.fields.kind != HEFRA_SECTION_PLAN_META)
    return error(HEFRA_STATUS_NOT_FOUND, "not a plan id");
  const auto &m = it->second;
  *out = {m.transport, m.ranks.empty() ? 1u : uint32_t(m.ranks.size()),
          m.ranks.empty() ? nullptr : m.ranks.data()};
  return {};
}
HefraStatus hefra::rt::decode_param_index(const HefraVerifiedBundle *bundle, uint32_t id,
                                          std::vector<HefraParamRequirement> &out) {
  if (!bundle) return error(HEFRA_STATUS_INVALID_ARGUMENT, "missing verified bundle");
  auto it = bundle->params.find(id);
  if (it == bundle->params.end()) return error(HEFRA_STATUS_NOT_FOUND, "PARAM_INDEX id not found");
  return guarded([&] {
    auto decoded = it->second;
    out.swap(decoded);
  });
}
