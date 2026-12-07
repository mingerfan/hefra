#include "hefra_rt/bundle.h"
#include "hefra_rt/param_store.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <new>
#include <set>
#include <string_view>
#include <utility>
#include <vector>

using hefra::rt::HefraParamRequirement;

namespace {
struct Metadata {
  HefraBundleMetadata fields{};
  std::vector<uint32_t> executables, ranks;
  uint32_t transport = HEFRA_PLAN_TRANSPORT_NONE;
};
} // namespace
struct HefraVerifiedBundle {
  std::map<uint32_t, Metadata> meta;
  std::vector<HefraBundleSection> sections;
  std::map<uint32_t, uint32_t> ordinals;
  std::map<uint32_t, std::vector<HefraParamRequirement>> params;
};

namespace {
using View = std::string_view;
constexpr uint32_t kMaxSections = 65536;
constexpr size_t kMaxJson = 16 * 1024 * 1024;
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
  f.key("spans");
  j.array([&] {
    Fields span(j);
    span.key("byte_length");
    uint64_t len = j.u64();
    span.key("dst_byte_offset");
    uint64_t dst = j.u64();
    span.key("src_byte_offset");
    uint64_t src = j.u64();
    span.end();
    r.spans.push_back({src, dst, len});
  });
  f.end();
  if (auto st = hefra::rt::check_param_requirement(r); st.code) throw st;
  return r;
}

void param_entries(Json &j, Fields &f, HefraVerifiedBundle &v, uint32_t id) {
  f.key("entries");
  auto &entries = v.params[id];
  std::set<std::pair<std::string, std::string>> identities;
  j.array([&] {
    auto r = param_entry(j);
    const auto &d = r.descriptor;
    check(identities.emplace(d.scope, d.content_id).second, "duplicate parameter identity");
    entries.push_back(std::move(r));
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
  f.key("queue_count");
  r.queue_count = j.u32();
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
void parse_plan_meta(const HefraVerifiedBundle &v, Json &j, Fields &f, uint64_t enabled, Metadata &m) {
  if (f.opt("exec_meta_ids")) {
    std::set<uint32_t> ids;
    j.array([&] {
      uint32_t id = link(v, j.u32(), HEFRA_SECTION_EXEC_META);
      check(ids.insert(id).second, "duplicate executable id");
      m.executables.push_back(id);
    });
  }
  feature_bits(j, f, enabled, m);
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
  if (f.opt("rodata_id")) m.fields.rodata_id = link(v, j.u32(), HEFRA_SECTION_RODATA);
  f.key("version");
  check(j.u32() == 1, "unsupported JSON version");
  if (f.opt("vm_code_id")) m.fields.vm_code_id = link(v, j.u32(), HEFRA_SECTION_VM_CODE);
}

void parse_metadata(HefraVerifiedBundle &v, uint64_t enabled) {
  bool have_plan_index = false;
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
    check(s.length <= kMaxJson, "metadata section too large");
    Json j{View(reinterpret_cast<const char *>(s.data), s.length)};
    Fields f(j);
    Metadata &m = v.meta[s.id];
    m.fields.kind = s.kind;
    switch (s.kind) {
    case HEFRA_SECTION_PLAN_META:
      parse_plan_meta(v, j, f, enabled, m);
      break;
    case HEFRA_SECTION_EXEC_META:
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
      break;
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
    for (auto id : kv.second.executables)
      compatible(id);
    if (plan.param_index_id) compatible(plan.param_index_id);
  }
}

void add_section(HefraVerifiedBundle &v, const HefraBundleSection &s) {
  check(s.kind >= HEFRA_SECTION_PLAN_INDEX && s.kind <= HEFRA_SECTION_PARAM_INDEX, "unknown TOC kind");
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
