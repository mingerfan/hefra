#ifdef HEFRA_TEST_BUNDLE_PARAM
#include "hefra_rt/param_store.h"
#include "../src/staging.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <sys/stat.h>
#include <unistd.h>

#include "hefra_rt/bundle.h"
#include <array>
#include <future>
#include <sys/mman.h>

namespace {
using namespace hefra::rt;
using Bytes = std::vector<uint8_t>;
using Verified = std::unique_ptr<HefraVerifiedBundle, decltype(&hefra_bundle_destroy)>;
void test_fail(int line, const char *expr, const char *msg = "") {
  throw std::runtime_error(std::to_string(line) + ": " + expr + " " + msg);
}
#define CHECK(x)                                                                                           \
  do {                                                                                                     \
    if (!(x)) test_fail(__LINE__, #x);                                                                     \
  } while (false)
#define OK(x)                                                                                              \
  do {                                                                                                     \
    auto st_ = (x);                                                                                        \
    if (st_.code) test_fail(__LINE__, #x, st_.message);                                                    \
  } while (false)

std::string sha(const void *p, size_t n) {
  uint8_t digest[32];
  OK(hefra_bundle_sha256(static_cast<const uint8_t *>(p), n, digest));
  std::string hex;
  for (uint8_t b : digest) {
    static const char digits[] = "0123456789abcdef";
    hex += digits[b >> 4];
    hex += digits[b & 15];
  }
  return hex;
}
Bytes encode(std::vector<HefraBundleSection> sections) {
  uint8_t *p = nullptr;
  size_t n = 0;
  OK(hefra_bundle_serialize(sections.data(), sections.size(), &p, &n));
  std::unique_ptr<void, decltype(&hefra_bundle_free)> owner(p, hefra_bundle_free);
  return Bytes(p, p + n);
}
Verified verify(const Bytes &b, uint64_t features = 0) {
  HefraVerifiedBundle *v = nullptr;
  OK(hefra_bundle_verify(b.data(), b.size(), features, &v));
  return Verified(v, hefra_bundle_destroy);
}
void reject(const Bytes &b, uint64_t features = 0) {
  HefraVerifiedBundle *out = nullptr;
  CHECK(hefra_bundle_verify(b.data(), b.size(), features, &out).code != HEFRA_STATUS_OK && !out);
}
HefraBundleSection json(uint32_t kind, uint32_t id, const std::string &s) {
  return {kind, id, 8, reinterpret_cast<const uint8_t *>(s.data()), s.size()};
}
std::string replace(std::string s, const std::string &from, const std::string &to) {
  auto pos = s.find(from);
  CHECK(pos != std::string::npos);
  return s.replace(pos, from.size(), to);
}
std::string param_json(const std::string &entries) {
  return "{\"entries\":[" + entries +
         "],\"feature_bits\":\"0\",\"residue_format\":\"canonical_u64_le\",\"version\":1}";
}
std::string pt_json() {
  return "{\"byte_length\":\"32\",\"content_id\":\"" + std::string(64, 'b') +
         "\",\"context_id\":\"ctx\",\"encoder_convention\":\"enc1\",\"level\":0,\"ordered_prime_ids\":[7,1,"
         "9],"
         "\"residue_format\":\"canonical_u64_le\",\"scale_bits\":\"3ff0000000000001\",\"scope\":\"pt\","
         "\"slot_bytes\":\"32\","
         "\"slot_order\":\"natural\",\"spans\":[{\"byte_length\":\"8\",\"dst_byte_offset\":\"0\",\"src_"
         "byte_offset\":\"24\"}]}";
}
void test_bundle() {
  CHECK(sha(nullptr, 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  CHECK(sha("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  CHECK(sha("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", 56) ==
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  std::string large(1000000, 'a');
  CHECK(sha(large.data(), large.size()) ==
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
  const std::string plan =
      R"({"exec_meta_ids":[6],"feature_bits":"0","imports_id":4,"numerical_status":"Unknown","param_index_id":9,"residue_format":"canonical_u64_le","rodata_id":5,"version":1,"vm_code_id":3})";
  const std::string exec =
      R"({"feature_bits":"0","image_id":7,"residue_format":"canonical_u64_le","version":1})";
  const auto scaled = replace(pt_json(), "3ff0000000000001", "3ff0000000000002");
  const auto reordered = replace(pt_json(), "[7,1,9]", "[9,1,7]");
  const std::string idx = param_json(pt_json() + "," + scaled + "," + reordered);
  uint8_t plans[]{2, 0, 0, 0}, data[]{23, 45, 67};
  std::vector<HefraBundleSection> sections{
      {HEFRA_SECTION_PLAN_INDEX, 1, 64, plans, 4}, json(HEFRA_SECTION_PLAN_META, 2, plan),
      {HEFRA_SECTION_VM_CODE, 3, 1, data, 3},      {HEFRA_SECTION_IMPORTS, 4, 1, data, 3},
      {HEFRA_SECTION_RODATA, 5, 8, data, 3},       json(HEFRA_SECTION_EXEC_META, 6, exec),
      {HEFRA_SECTION_CPU_ELF, 7, 64, data, 3},     {HEFRA_SECTION_CUDA_CUBIN, 8, 64, data, 3},
      json(HEFRA_SECTION_PARAM_INDEX, 9, idx)};
  Bytes b = encode(sections);
  CHECK(encode(sections) == b);
  auto v = verify(b);
  CHECK(hefra_bundle_count(v.get()) == sections.size());
  HefraBundleMetadata m{};
  OK(hefra_bundle_metadata(v.get(), 2, &m));
  CHECK(m.exec_meta_count == 1 && m.exec_meta_ids[0] == 6 && m.vm_code_id == 3 && m.imports_id == 4 &&
        m.rodata_id == 5 && m.param_index_id == 9 && !m.proven_safe && !m.feature_bits);
  OK(hefra_bundle_metadata(v.get(), m.exec_meta_ids[0], &m));
  CHECK(m.image_id == 7 && m.residue_format == HEFRA_FORMAT_CANONICAL_U64_LE);
  std::vector<HefraParamRequirement> decoded;
  OK(decode_param_index(v.get(), 9, decoded));
  CHECK(decoded.size() == 3 && decoded[0].descriptor.scale_bits == UINT64_C(0x3ff0000000000001));
  CHECK(decoded[1].descriptor.scale_bits == UINT64_C(0x3ff0000000000002) &&
        decoded[1].descriptor.content_id == decoded[0].descriptor.content_id);
  CHECK(decoded[2].descriptor.ordered_prime_ids == std::vector<uint32_t>({9, 1, 7}));
  for (unsigned i = 0; i < sections.size(); ++i) {
    HefraBundleSection s{}, ord{};
    OK(hefra_bundle_find(v.get(), sections[i].id, &s));
    OK(hefra_bundle_at(v.get(), i, &ord));
    CHECK(ord.data == s.data && ord.id == s.id && s.kind == sections[i].kind &&
          s.length == sections[i].length && !std::memcmp(s.data, sections[i].data, s.length));
    auto corrupt = b;
    corrupt[s.data - b.data()] ^= 0x80;
    reject(corrupt);
  }
  HefraBundleSection missing{};
  CHECK(hefra_bundle_find(v.get(), 42, &missing).code == HEFRA_STATUS_NOT_FOUND && !missing.data);
  Bytes c = b;
  c[32] ^= 1;
  reject(c); // corrupted TOC digest
  c = b;
  c[64 + 4] ^= 1;
  reject(c); // corrupted directory entry (digest unchanged)
  for (size_t i : {0, 4, 6, 8, 16, 24, 28}) {
    c = b;
    c[i] ^= 1;
    reject(c);
  }
  c = b;
  c.pop_back();
  reject(c);
  // Repair the TOC hash after each structural corruption: these negatives
  // must reach the range/ID checks, not just the digest checks.
  auto reject_toc = [&](Bytes &x) {
    OK(hefra_bundle_sha256(x.data() + 64, sections.size() * 64, x.data() + 32));
    reject(x);
  };
  for (unsigned i : {0, 4, 8, 16, 24, 28}) {
    c = b;
    c[64 + i] = (i == 24 ? 3 : 0xff);
    if (i == 8 || i == 16) std::memset(c.data() + 64 + i, 0xff, 8);
    if (i == 4) c[64 + i] = 2; // duplicate id
    reject_toc(c);
  }
  for (unsigned other : {0u, 1u, 2u}) {
    c = b;
    uint64_t offset = other == 0   ? 0
                      : other == 1 ? 64
                                   : [&] {
                                       uint64_t x;
                                       std::memcpy(&x, b.data() + 64 + 8, 8);
                                       return x;
                                     }();
    std::memcpy(c.data() + 64 * 2 + 8, &offset, 8);
    reject_toc(c);
  }
  auto reject_json = [&](uint32_t at, const std::string &s) {
    auto input = sections;
    input[at] = json(input[at].kind, input[at].id, s);
    uint8_t *p = nullptr;
    size_t n = 0;
    CHECK(hefra_bundle_serialize(input.data(), input.size(), &p, &n).code && !p && !n);
  };
  reject_json(1, replace(plan, "{", "{ "));
  reject_json(1, replace(plan, "\"version\":1", "\"version\":1,\"version\":1"));
  reject_json(1, replace(plan, "\"vm_code_id\":3", "\"vm_code_id\":7")); // wrong kind
  reject_json(1, replace(plan, "\"imports_id\":4", "\"imports_id\":42"));
  reject_json(1, replace(plan, "\"feature_bits\":\"0\"", "\"feature_bits\":\"2\""));
  reject_json(1, replace(plan, "canonical_u64_le", "canonical_u32_le")); // contradicts linked indices
  reject_json(5, replace(exec, "\"image_id\":7", "\"path\":\"/tmp/x\""));
  reject_json(8, param_json(pt_json() + "," + pt_json()));
  auto layout = replace(pt_json(), "\"slot_bytes\":\"32\"", "\"slot_bytes\":\"8\"");
  layout = replace(layout, "\"24\"", "\"0\"");
  reject_json(8, param_json(pt_json() + "," + layout)); // spans and slot size are not identity
  for (auto s : {replace(idx, "ctx", "/etc/passwd"), replace(idx, "ctx", "..\\\\evk"),
                 replace(idx, "3ff0000000000001", "7ff0000000000000"),
                 replace(idx, "3ff0000000000001", "3FF0000000000001"), replace(idx, "\"32\"", "32"),
                 replace(idx, "\"32\"", "\"032\""), replace(idx, "\"32\"", "\"18446744073709551616\""),
                 replace(idx, "[7,1,9]", "[7,1,7]"), replace(idx, "\"pt\"", "\"other\""),
                 replace(idx, "\"24\"", "\"25\""), replace(idx, "\"level\":0,", ""),
                 replace(idx, std::string(64, 'b'), "manifest/evk")})
    reject_json(8, s);
  auto enabled = replace(plan, "\"feature_bits\":\"0\"", "\"feature_bits\":\"4\"");
  sections[1] = json(HEFRA_SECTION_PLAN_META, 2, enabled);
  c = encode(sections);
  reject(c);
  verify(c, HEFRA_FEATURE_RNS_OPAQUE_CALL);
  reject_json(1, replace(enabled, "Unknown", "Proven Safe"));
  // Exercise malformed JSON via the reader after repairing BOTH hashes.
  c = b;
  HefraBundleSection s;
  OK(hefra_bundle_find(v.get(), 9, &s));
  size_t off = s.data - b.data();
  c[off + s.length - 1] = ']';
  OK(hefra_bundle_sha256(c.data() + off, s.length, c.data() + 64 * 9 + 32));
  reject_toc(c);

  // The v2 host basis uses decimal u64 moduli, but the two disjoint
  // [2][8] payloads must still fit exactly in 128 bytes of u32 storage.
  const std::string buffers =
      R"({"feature_bits":"4","host_buffer_sites":[{"basis":["1073741857","4294966769"],"degree":8,)"
      R"("dst":"64","dst_padded":0,"import":"ext_test","ncomp":1,"src":"0","src_padded":0,"version":2}],)"
      R"("host_imports":[],"imports_id":4,"numerical_status":"Unknown","residue_format":"canonical_u32_le",)"
      R"("resources":{"arena_alignment":64,"arena_bytes":"128","device_kind":"cpu","event_capacity":8,)"
      R"("queue_count":1,"staging_chunk_bytes":"0","staging_chunks":0,"target_sm":0,"workspace_bytes":"0"},)"
      R"("version":1,"vm_code_id":3})";
  sections[1] = json(HEFRA_SECTION_PLAN_META, 2, buffers);
  c = encode(sections);
  auto host = verify(c, HEFRA_FEATURE_OPAQUE_CALL_RESEARCH);
  CHECK(buffer_call_sites(*host, 2).at(0).basis == std::vector<uint64_t>({1073741857, 4294966769}));
  for (auto invalid : {"4294967969", "4294967291", "1073741857"}) // too wide, wrong congruence, duplicate
    reject_json(1, replace(buffers, "4294966769", invalid));

  // Repeated PT reads are legal. CT3 writes the remaining 96 bytes exactly.
  const std::string pt = R"({"basis":["4294966769"],"ncomp":1,"offset":"0","padded":0,"scale_bits":"0000000000000001"})";
  const std::string ct = R"({"basis":["17"],"ncomp":3,"offset":"32","padded":1,"scale_bits":"3ff0000000000000"})";
  const std::string site = R"({"degree":8,"import":"bench_ports","inputs":[)" + pt + "," + pt +
      R"(],"outputs":[)" + ct + R"(],"params":"7b7d","version":3})";
  const auto begin = buffers.find("[{"), end = buffers.find("],\"host_imports\"");
  const auto v2 = buffers.substr(begin + 1, end - begin - 1);
  const std::string multi = replace(buffers, v2, site + "," + v2);
  auto validate = [&](const std::string &plan) {
    sections[1] = json(HEFRA_SECTION_PLAN_META, 2, plan);
    c = encode(sections);
    auto verified = verify(c, HEFRA_FEATURE_OPAQUE_CALL_RESEARCH);
    return buffer_call_sites(*verified, 2).front().params;
  };
  CHECK(validate(multi) == "{}");
  auto hex = [](const std::string &value) {
    std::string result;
    for (unsigned char b : value) {
      result += "0123456789abcdef"[b >> 4];
      result += "0123456789abcdef"[b & 15];
    }
    return result;
  };
  const std::string params = R"({"a":[false,true,1,-0.0,1e-05,1.25,null,{"x":"\n\u0001"}],"β":"雪"})";
  CHECK(validate(replace(multi, "7b7d", hex(params))) == params);
  const auto largest = std::string("{\"v\":\"") + std::string(65528, 'x') + "\"}";
  CHECK(validate(replace(multi, "7b7d", hex(largest))).size() == 65536);
  reject_json(1, replace(multi, "7b7d", hex(replace(largest, "x", "xx"))));
  for (const auto *bad : {"", "7b7", "7B7D", "7b007d", "7bff7d", "7b2261223a22c080227d"})
    reject_json(1, replace(multi, "7b7d", bad));
  for (const auto *bad : {"{ }", "{}{}", "{\"a\":1,\"a\":2}", "{\"b\":1,\"a\":2}", "{\"x\":1e999}",
                          "{\"x\":NaN}", "{\"x\":01}", "{\"x\":[1,]}", "{\"x\":\"\\u0041\"}"})
    reject_json(1, replace(multi, "7b7d", hex(bad)));
  for (const auto *bad : {"7ff0000000000000", "8000000000000000", "0000000000000000", "3FF0000000000000", "1"})
    reject_json(1, replace(multi, "0000000000000001", bad));
  for (const auto *bad : {"28", "33", "36", "18446744073709551612", "18446744073709551616"})
    reject_json(1, replace(multi, "\"32\"", std::string("\"") + bad + "\""));
  for (const auto *bad : {"ext_test", "bad", "example_", "ext_x.y", "hal.upload"})
    reject_json(1, replace(multi, "bench_ports", bad));
  for (const auto &bad : {replace(multi, pt + "," + pt, ""), replace(multi, ct, ""),
                          replace(multi, ct, ct + "," + ct), replace(multi, "\"version\":3", "\"version\":2"),
                          replace(multi, "\"degree\":8", "\"degree\":4"), replace(multi, "\"ncomp\":1", "\"ncomp\":0"),
                          replace(multi, "\"ncomp\":3", "\"ncomp\":4"), replace(multi, "\"padded\":1", "\"padded\":2"),
                          replace(multi, "\"padded\":1", "\"padded\":1,\"resource\":2"),
                          replace(multi, "[\"17\"]", "[\"17\",\"17\"]"), replace(multi, "[\"17\"]", "[]"),
                          replace(multi, "4294966769", "4294967969"), replace(multi, "4294966769", "4294967291")})
    reject_json(1, bad);
  std::string ports = pt;
  for (int i = 1; i < 256; ++i) ports += "," + pt;
  CHECK(validate(replace(multi, pt + "," + pt, ports)) == "{}");
  reject_json(1, replace(multi, pt + "," + pt, ports + "," + pt));
  std::string writes;
  for (unsigned i = 1; i <= 256; ++i) {
    if (i > 1) writes += ',';
    writes += replace(pt, "\"0\"", "\"" + std::to_string(32 * i) + "\"");
  }
  auto wide = replace(multi, "\"128\"", "\"8224\"");
  CHECK(validate(replace(wide, ct, writes)) == "{}");
  reject_json(1, replace(wide, ct, writes + "," + pt));

  // Offline ranked validation: rank 1 has no PT and only one CT limb;
  // rank 0's two CT limbs per component fit exactly, not a global 3x3 CT.
  auto ranked = replace(multi, "," + v2, "");
  ranked = replace(ranked, "[\"17\"]", "[\"17\",\"97\",\"113\"]");
  ranked = replace(ranked, "\"128\"", "\"224\"");
  ranked = replace(ranked, "\"cpu\"", "\"cuda\"");
  ranked = replace(ranked, "\"queue_count\"", "\"logical_ranks\":[17,4],\"queue_count\"");
  ranked = replace(ranked, "\"target_sm\":0", "\"target_sm\":80,\"transport\":\"host_staged\"");
  CHECK(validate(ranked) == "{}");
  reject_json(1, replace(ranked, "\"224\"", "\"220\""));
}

struct TempFile {
  char name[64] = "/tmp/hefra-param-XXXXXX";
  int fd = mkstemp(name);
  TempFile() { CHECK(fd >= 0); }
  ~TempFile() {
    close(fd);
    unlink(name);
  }
};
// A valid content hash does not imply that a plan's native bindings are
// legal. Exercise the same validator used by the session startup probe.
void test_launch_contract() {
  HalRuntime rt(1);
  Device dev;
  OK(rt.cpu_device(1, dev));
  constexpr uint32_t usage = HEFRA_BUFFER_USAGE_DISPATCH_RO | HEFRA_BUFFER_USAGE_DISPATCH_RW;
  Buffer buf;
  OK(dev->allocate(256, 64, usage, HEFRA_FORMAT_CANONICAL_U64_LE, buf));
  uint8_t access[] = {HEFRA_BINDING_RO, HEFRA_BINDING_RW};
  uint8_t formats[] = {HEFRA_FORMAT_CANONICAL_U64_LE, HEFRA_FORMAT_CANONICAL_U64_LE};
  uint32_t align[] = {64, 64};
  HefraCpuKernelMeta k{};
  k.entry_name = "binding_probe";
  k.fn = [](const HefraCpuDispatchState *, const HefraCpuWorkgroupState *) -> int32_t { return 0; };
  k.binding_count = 2;
  k.binding_access = access;
  k.binding_format = formats;
  k.binding_min_align = align;
  HefraCpuExportTable table{1, sizeof(table), 7, 1, 0, &k};
  LengthRules rules(1, std::vector<LengthRule>(2, {8, 0, 0, HEFRA_FORMAT_CANONICAL_U64_LE}));
  Executable exe;
  rules[0][0].format = HEFRA_FORMAT_CANONICAL_U32_LE;
  CHECK(load_cpu_table(dev, &table, 7, rules, exe).code);
  rules[0][0].format = HEFRA_FORMAT_CANONICAL_U64_LE;
  OK(load_cpu_table(dev, &table, 7, rules, exe));
  HefraCommandBuffer cb(dev);
  OK(cb.begin());
  auto record = [&](uint64_t off) {
    return cb.dispatch(exe, 0, {1,1,1}, {1,1,1}, 0, {{buf,0,128}, {buf,off,8}}, {});
  };
  CHECK(record(64).code && record(136).code); // aligned overlap; unaligned disjoint
  OK(record(128));
}
void test_sparse_file() {
  TempFile file;
  constexpr uint64_t total = (UINT64_C(1) << 35) + 1024;
  CHECK(ftruncate(file.fd, total) == 0);
  uint8_t pattern[257];
  for (unsigned i = 0; i < sizeof(pattern); ++i)
    pattern[i] = (i * 71 + 1) & 255;
  CHECK(pwrite(file.fd, pattern, sizeof(pattern), total - 300) == ssize_t(sizeof(pattern)));
  HefraParamStore store;
  HefraParamRequirement r;
  auto &d = r.descriptor;
  d.scope = "raw";
  d.byte_length = total;
  d.content_id.assign(64, '9'); // deployment-attested ID
  r.slot_bytes = 264;
  r.spans = {{total - 300, 7, 257}, {0, 0, 7}};
  OK(store.mount_file(d, file.name));
  CHECK(store.mount_file(d, file.name).code); // immutable name, never replace under caller
  OK(store.validate(r, HEFRA_FORMAT_RAW_BYTES));
  auto broken = r;
  broken.spans.back().src_byte_offset = UINT64_MAX;
  CHECK(store.validate(broken, HEFRA_FORMAT_RAW_BYTES).code);
  broken = r;
  broken.spans.back().dst_byte_offset = 1;
  CHECK(store.validate(broken, HEFRA_FORMAT_RAW_BYTES).code);
  auto wrong = d;
  wrong.byte_length--;
  wrong.content_id[0] = 'a';
  CHECK(store.mount_file(wrong, file.name).code);
  // The digest alone must not suppress validation or conflate two inodes.
  TempFile copy;
  auto tensor = r;
  tensor.descriptor.dtype = "f64_le";
  tensor.descriptor.shape = {total / 8};
  tensor.spans = {{0, 0, 8}};
  CHECK(store.mount_file(tensor.descriptor, copy.name).code); // still empty
  CHECK(ftruncate(copy.fd, total) == 0);
  CHECK(pwrite(copy.fd, pattern, sizeof(pattern), total - 300) == ssize_t(sizeof(pattern)));
  OK(store.mount_file(tensor.descriptor, copy.name));
  OK(store.validate(tensor, HEFRA_FORMAT_F64_LE));
  CHECK(store.file_bytes_read() == 0 && store.validation_bytes_read() == 0);
  // Version rotation. Load must use the old inode, never reopen this path.
  TempFile replacement;
  CHECK(ftruncate(replacement.fd, total) == 0 && rename(replacement.name, file.name) == 0);
  HalRuntime runtime(3);
  Device cpu;
  OK(runtime.cpu_device(2, cpu));
  Buffer dst;
  OK(cpu->allocate(264, 8, HEFRA_BUFFER_USAGE_TRANSFER, HEFRA_FORMAT_RAW_BYTES, dst));
  std::memset(dst->device_ptr, 0xff, 264);
  OK(store.reserve_staging(runtime, cpu, 2, 13));
  CHECK(store.reserve_staging(runtime, cpu, 2, 1024).code);
  HefraFence ready;
  CHECK(store.async_load_spans(cpu, 1, broken, {}, dst, ready).code);
  CHECK(store.file_bytes_read() == 0 && ready.points().empty());
  OK(store.async_load_spans(cpu, 1, r, {}, dst, ready));
  OK(runtime.await(ready));
  CHECK(store.file_bytes_read() == 264);
  auto p = static_cast<uint8_t *>(dst->device_ptr);
  CHECK(!std::memcmp(p + 7, pattern, 257) && std::all_of(p, p + 7, [](auto x) { return !x; }));
  // In-place truncation violates the publishing contract. Detect a changed
  // size during validation, still without reading any more payload bytes.
  CHECK(ftruncate(file.fd, 1) == 0 && store.validate(r, HEFRA_FORMAT_RAW_BYTES).code);
  OK(store.validate(tensor, HEFRA_FORMAT_F64_LE)); // independent open inode
  CHECK(store.file_bytes_read() == 264 && store.validation_bytes_read() == 0 && store.h2d_bytes_submitted() == 0);
  OK(runtime.drain());
}
void test_auto_staging() {
  constexpr uint64_t MiB = 1ull << 20;
  std::vector<HefraParamRequirement> params(3);
  params[0].spans = {{0, 0, 12}, {16, 32, 4}}; // neither source length nor slot capacity
  params[1].rank_spans = {{{4, 0, 8}}, {{8, 0, 12}, {64, 12, 20}}, {}};
  params[2].spans = {{0, 0, 256 * MiB}};
  staging::PinnedMounts pinned{{2, nullptr}};
  staging::FileTraffic traffic(params, pinned, 3);
  CHECK(traffic.load(0, 0) && traffic.load(0, 0) && traffic.load(0, 1) && traffic.load(1, 1));
  CHECK(traffic.load(2, 2) && traffic.bytes() == 72);
  CHECK(!traffic.load(2, 1) && !traffic.load(UINT64_MAX, 0) && !traffic.load(1, UINT64_MAX));
  params[2].spans = {{0, 0, uint64_t(1) << 63}};
  pinned.clear();
  CHECK(traffic.load(0, 2) && !traffic.load(0, 2));

  auto choose = [&](uint64_t bytes, uint32_t ranks, uint64_t plan = 16ull << 20) {
    HefraStagingOptions selected{};
    OK(staging::try_parallel(bytes, ranks, plan, [](auto) { return status(); }, selected));
    if (selected.chunks_per_rank)
      CHECK(selected.read_threads == 4 && selected.chunk_bytes == 2 * MiB);
    return selected.chunks_per_rank;
  };
  CHECK(!choose(0, 2) && !choose(128 * MiB - 1, 2) && !choose(2048 * MiB, 1));
  CHECK(choose(128 * MiB, 2) == 4 && choose(2048 * MiB - 1, 4) == 4);
  CHECK(!choose(128 * MiB, 8) && choose(256 * MiB, 8) == 4);
  CHECK(choose(2048 * MiB, 8) == 32 && choose(4096 * MiB, 64) == 4);
  CHECK(!choose(512 * MiB, 2, 32 * MiB)); // shared initializer must fit
  for (int failures : {1, 2}) {
    int attempts = 0;
    HefraStagingOptions selected{};
    auto reserve = [&](auto request) {
      CHECK(request.chunks_per_rank == (attempts ? 4u : 32u));
      return ++attempts <= failures ? status(HEFRA_STATUS_OUT_OF_MEMORY) : status();
    };
    OK(staging::try_parallel(2048 * MiB, 2, 16 * MiB, reserve, selected));
    CHECK(attempts == 2 && selected.chunks_per_rank == (failures == 1 ? 4u : 0u));
  }
  HefraStagingOptions selected{};
  auto fatal = [](auto x) { CHECK(x.chunks_per_rank == 32); return status(HEFRA_STATUS_DEVICE_ERROR); };
  CHECK(staging::try_parallel(2048 * MiB, 2, 16 * MiB, fatal, selected).code == HEFRA_STATUS_DEVICE_ERROR);
}
void test_staging_readers() {
  TempFile file;
  std::array<uint8_t, 256> bytes{};
  for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = uint8_t(i);
  CHECK(pwrite(file.fd, bytes.data(), bytes.size(), 0) == ssize_t(bytes.size()));
  HefraParamRequirement r;
  r.descriptor.scope = "raw";
  r.descriptor.content_id.assign(64, 'b');
  r.descriptor.byte_length = bytes.size();
  r.slot_bytes = 96;
  HalRuntime runtime(4);
  Device cpu;
  OK(runtime.cpu_device(2, cpu));
  auto store = std::make_unique<HefraParamStore>();
  OK(store->mount_file(r.descriptor, file.name));
  CHECK(store->start_readers(1).code);
  CHECK(store->reserve_rank_staging(runtime, cpu, 2, SIZE_MAX / 2, 2).code);
  CHECK(store->reserve_rank_staging(runtime, cpu, 2, 3, 13, 2, 40).code);
  OK(store->reserve_rank_staging(runtime, cpu, 2, 3, 13, 2, 31));
  CHECK(store->start_readers(0).code && store->start_readers(7).code);
  std::array<Buffer, 2> dst;
  std::array<HefraFence, 2> done;
  for (auto &buf : dst) OK(cpu->allocate(96, 8, HEFRA_BUFFER_USAGE_TRANSFER, HEFRA_FORMAT_RAW_BYTES, buf));
  // The initializer uses a shared ring even for rank 1. Switching layouts
  // must retire its DMA before any reader can overwrite those same bytes.
  r.spans = {{17, 0, 96}};
  OK(store->async_load_spans(cpu, 1, r, {}, dst[1], done[1], 1));
  OK(store->start_readers(3));
  CHECK(!std::memcmp(dst[1]->device_ptr, bytes.data() + 17, 96));
  CHECK(store->start_readers(1).code);
  for (unsigned rank = 0; rank < 2; ++rank) {
    r.spans = {{128 * rank + 32, 0, 79}, {128 * rank, 79, 17}};
    CHECK(store->async_load_spans(cpu, rank, r, {}, dst[rank], done[rank], 2).code);
    OK(store->async_load_spans(cpu, rank, r, {}, dst[rank], done[rank], rank));
  }
  // Ring wraps, short final chunks, different source offsets on each rank.
  // Destruction retires outstanding preads but must not free a DMA source.
  store.reset();
  for (unsigned rank = 0; rank < 2; ++rank) {
    OK(runtime.await(done[rank]));
    const auto *out = static_cast<const uint8_t *>(dst[rank]->device_ptr);
    CHECK(!std::memcmp(out, bytes.data() + 128 * rank + 32, 79));
    CHECK(!std::memcmp(out + 79, bytes.data() + 128 * rank, 17));
  }
  OK(runtime.drain());
}
void test_descriptors() {
  const std::string metadata = param_json(pt_json());
  Bytes b = encode({json(HEFRA_SECTION_PARAM_INDEX, 10, metadata)});
  auto verified = verify(b);
  std::vector<HefraParamRequirement> rs;
  OK(decode_param_index(verified.get(), 10, rs));
  verified.reset();
  b.clear();
  b.shrink_to_fit();
  auto pt = rs.at(0), coeff = pt, evk = pt, raw = pt;
  coeff.descriptor.scope = "coeff";
  coeff.descriptor.residue_format.clear();
  evk.descriptor.scope = "evk";
  evk.descriptor.keyset_id = "set1";
  evk.descriptor.gadget = "g1";
  evk.descriptor.evk_direction = "switch-first";
  evk.descriptor.digit_ids = {5, 4};
  {
    auto ranked = evk;
    ranked.slot_bytes = 16;
    ranked.spans.clear();
    ranked.rank_spans = {{{0, 0, 8}}, {{24, 0, 8}, {8, 8, 8}}, {}};
    OK(check_param_requirement(ranked));
    auto reject_layout = [&](auto mutate) {
      auto bad = ranked;
      mutate(bad);
      CHECK(check_param_requirement(bad).code);
    };
    reject_layout([](auto &r) { r.spans = {{0, 0, 8}}; });
    reject_layout([](auto &r) { r.rank_spans[1][1].dst_byte_offset = 0; });
    reject_layout([](auto &r) { r.rank_spans[1][0].src_byte_offset = 32; });
    reject_layout([](auto &r) { r.rank_spans[0][0].src_byte_offset = 1; });
    reject_layout([](auto &r) { r.slot_bytes = 24; });
    reject_layout([](auto &r) { r.descriptor.scope = "pt"; });
    const uint64_t words[] = {11, 22, 33, 44};
    HalRuntime runtime(3);
    Device cpu;
    OK(runtime.cpu_device(2, cpu));
    Buffer dst;
    OK(cpu->allocate(16, 8, HEFRA_BUFFER_USAGE_TRANSFER, HEFRA_FORMAT_CANONICAL_U64_LE, dst));
    HefraParamStore store;
    OK(store.mount_memory_entry(ranked.descriptor, words, sizeof(words), false, [](void *) {}, nullptr));
    OK(store.reserve_staging(runtime, cpu, 1, 8));
    HefraFence f;
    CHECK(store.async_load_spans(cpu, 1, ranked, {}, dst, f, 2).code);
    CHECK(store.async_load_spans(cpu, 1, ranked, {}, dst, f, 3).code);
    OK(store.async_load_spans(cpu, 1, ranked, {}, dst, f, 1));
    OK(runtime.await(f));
    auto *got = static_cast<const uint64_t *>(dst->device_ptr);
    CHECK(got[0] == 44 && got[1] == 22 && !store.validation_bytes_read());
  }
  raw.descriptor = {};
  raw.descriptor.scope = "raw";
  raw.descriptor.byte_length = 32;
  raw.descriptor.content_id = pt.descriptor.content_id;
  raw.descriptor.dtype = "f32_le";
  raw.descriptor.shape = {2, 4};
  auto scaled = pt;
  ++scaled.descriptor.scale_bits;
  // One content ID across four scopes and two pt scales. PROT_NONE causes
  // even a one-byte validation-time access to fault, unlike a timing test.
  void *ptr = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  CHECK(ptr != MAP_FAILED);
  std::atomic<int> leases{0};
  {
    HefraParamStore store;
    for (auto *r : {&pt, &scaled, &coeff, &evk, &raw})
      OK(store.mount_memory_entry(
          r->descriptor, ptr, 32, false, [](void *p) { ++*static_cast<std::atomic<int> *>(p); }, &leases));
    OK(store.validate(pt, HEFRA_FORMAT_CANONICAL_U64_LE));
    OK(store.validate(scaled, HEFRA_FORMAT_CANONICAL_U64_LE));
    auto missing = scaled;
    ++missing.descriptor.scale_bits;
    CHECK(store.validate(missing, HEFRA_FORMAT_CANONICAL_U64_LE).code == HEFRA_STATUS_VERIFICATION_FAILED);
    missing.descriptor.content_id[0] = 'c';
    CHECK(store.validate(missing, HEFRA_FORMAT_CANONICAL_U64_LE).code == HEFRA_STATUS_NOT_FOUND);
    OK(store.validate(coeff, HEFRA_FORMAT_I64_LE));
    OK(store.validate(evk, HEFRA_FORMAT_CANONICAL_U64_LE));
    OK(store.validate(raw, HEFRA_FORMAT_F32_LE));
    auto bad = [&store, &evk](auto mutate) {
      auto r = evk;
      mutate(r.descriptor);
      CHECK(store.validate(r, HEFRA_FORMAT_CANONICAL_U64_LE).code);
    };
    bad([](auto &d) { d.content_id[0] = 'a'; });
    bad([](auto &d) { ++d.scale_bits; });
    bad([](auto &d) { d.context_id += "x"; });
    bad([](auto &d) { d.keyset_id += "x"; });
    bad([](auto &d) { d.encoder_convention += "x"; });
    bad([](auto &d) { d.level = 1; });
    bad([](auto &d) { std::reverse(d.ordered_prime_ids.begin(), d.ordered_prime_ids.end()); });
    bad([](auto &d) { d.residue_format = "canonical_u32_le"; });
    bad([](auto &d) { d.slot_order += "x"; });
    bad([](auto &d) { std::swap(d.digit_ids[0], d.digit_ids[1]); });
    bad([](auto &d) { d.gadget += "x"; });
    bad([](auto &d) { d.evk_direction += "x"; });
    bad([](auto &d) { d.byte_length *= 2; });
    CHECK(store.validate(pt, HEFRA_FORMAT_CANONICAL_U32_LE).code);
    std::swap(raw.descriptor.shape[0], raw.descriptor.shape[1]);
    CHECK(store.validate(raw, HEFRA_FORMAT_F32_LE).code);
    CHECK(store.mount_memory_entry(pt.descriptor, ptr, 32, false, nullptr, nullptr).code);
    CHECK(store
              .mount_memory_entry(
                  pt.descriptor, ptr, 32, false, [](void *p) { ++*static_cast<std::atomic<int> *>(p); },
                  &leases)
              .code);
    CHECK(leases == 0 && !store.validation_bytes_read());
  }
  CHECK(leases == 5 && munmap(ptr, 4096) == 0);
}
void test_memory_lifetime(bool pinned) {
  HalRuntime runtime(4);
  Device cpu;
  OK(runtime.cpu_device(2, cpu));
  std::atomic<bool> released{false};
  auto store = std::make_unique<HefraParamStore>();
  std::array<uint8_t, 16> data{10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25};
  HefraParamRequirement r;
  auto &d = r.descriptor;
  d.scope = "raw";
  d.content_id = sha(data.data(), 16);
  d.byte_length = 16;
  r.slot_bytes = 8;
  r.spans = {{12, 0, 4}, {4, 4, 4}};
  OK(store->mount_memory_entry(
      d, data.data(), 16, pinned, [](void *o) { static_cast<std::atomic<bool> *>(o)->store(true); },
      &released));
  if (!pinned) OK(store->reserve_staging(runtime, cpu, 2, 8));
  Buffer dst;
  OK(cpu->allocate(8, 8, HEFRA_BUFFER_USAGE_TRANSFER, HEFRA_FORMAT_RAW_BYTES, dst));
  std::promise<void> unblock;
  auto gate = unblock.get_future().share();
  auto cb = std::make_shared<HefraCommandBuffer>(cpu);
  OK(cb->begin());
  OK(cb->callback([gate](void *) {
    gate.wait();
    return status();
  }));
  OK(cb->finalize());
  HefraFence wait, result;
  OK(cpu->queue_execute(0, {}, cb, wait));
  // Do not strand the worker if an assertion fails before we open the gate.
  struct OpenGate {
    std::promise<void> &p;
    bool opened = false;
    ~OpenGate() {
      if (!opened) p.set_value();
    }
  } unlock{unblock};
  OK(store->async_load_spans(cpu, 1, r, wait, dst, result));
  store.reset();
  CHECK(!released.load());
  unblock.set_value();
  unlock.opened = true;
  OK(runtime.await(result));
  OK(runtime.drain());
  CHECK(released.load() && !std::memcmp(dst->device_ptr, data.data() + 12, 4) &&
        !std::memcmp(static_cast<uint8_t *>(dst->device_ptr) + 4, data.data() + 4, 4));
}
} // namespace

int main() {
  try {
    test_bundle();
    test_launch_contract();
    test_sparse_file();
    test_auto_staging();
    test_staging_readers();
    test_descriptors();
    test_memory_lifetime(false);
    test_memory_lifetime(true);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "bundle/ParamStore test: %s\n", e.what());
    return 1;
  }
}
#else

#include "hefra_rt/rns_kernels.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {
#define CHECK(expr)                                                                                \
  do {                                                                                             \
    if (!(expr)) {                                                                                 \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);                              \
      std::abort();                                                                                \
    }                                                                                              \
  } while (false)

using u32 = uint32_t;
using u64 = uint64_t;
using wide = __int128_t;
constexpr size_t N = 8, L = 4, span = N * L;
template <class T> using Poly = std::array<T, span>;
using Basis = std::array<u64, L>;
constexpr u32 rev[N] = {0, 4, 2, 6, 1, 5, 3, 7};

u64 mod(wide x, u64 q) {
  const wide r = x % q;
  return r < 0 ? r + q : r;
}

// Direct evaluation at the prescribed odd powers of independently derived
// psi. No butterflies, twiddle accessor, or runtime inverse used as oracle.
template <class T> Poly<T> evaluate(const Poly<T> &a, const Basis &qs, const Basis &psi) {
  Poly<T> result;
  for (size_t l = 0; l < L; ++l) {
    for (size_t j = 0; j < N; ++j) {
      u64 z = 1, y = 0;
      for (size_t i = 0; i < 2 * rev[j] + 1; ++i)
        z = mod(wide(z) * psi[l], qs[l]);
      for (size_t i = N; i > 0; --i)
        y = mod(wide(y) * z + a[l * N + i - 1], qs[l]);
      result[l * N + j] = y;
    }
  }
  return result;
}

template <class T, class S> Poly<T> reduceCoeffs(const S *x, const Basis &qs) {
  Poly<T> a;
  for (size_t l = 0; l < L; ++l)
    for (size_t j = 0; j < N; ++j)
      a[l * N + j] = mod(x[j], qs[l]);
  return a;
}

HefraRnsCall kernel(u32 op, const void *a, void *out) {
  HefraRnsCall call{};
  call.abi_version = HEFRA_DISPATCH_ABI_VERSION;
  call.struct_size = sizeof(call);
  call.op = op;
  call.a = a;
  call.out = out;
  return call;
}

void validation() {
  constexpr u32 f32 = HEFRA_FORMAT_CANONICAL_U32_LE, f64 = HEFRA_FORMAT_CANONICAL_U64_LE;
  const u64 duplicate[] = {97, 97};
  auto reject = [](u32 n, u32 l, const u64 *p, u32 f) {
    HefraRnsContext *ctx = nullptr;
    CHECK(hefra_rns_create(n, l, p, f, &ctx) != 0 && !ctx);
  };
  reject(1, 1, duplicate, f32);
  reject(6, 1, duplicate, f32);
  reject(8, 0, duplicate, f64);
  reject(8, 1, nullptr, f64);
  reject(8, 2, duplicate, f64);
  reject(8, 1, duplicate, HEFRA_FORMAT_RAW_BYTES);
  CHECK(hefra_rns_create(8, 1, duplicate, f32, nullptr) != 0);
  // Wrong congruence, small composite, strong pseudoprime to bases
  // 2,3,5,7,11,13,17, and an actual NTT prime beyond the 60-bit limit.
  for (u64 q : {1ULL, 2ULL, 19ULL, 49ULL, 341550071728321ULL, 2305843009213693921ULL})
    reject(8, 1, &q, f64);
  // Valid NTT primes above UINT32_MAX. Truncating the first to u32 would
  // give 673, itself a valid NTT prime, so check the original u64 value.
  for (u64 q : {4294967969ULL, 8589934513ULL}) {
    reject(8, 1, &q, f32);
    HefraRnsContext *ctx = nullptr;
    CHECK(hefra_rns_create(8, 1, &q, f64, &ctx) == 0 && hefra_rns_primes(ctx)[0] == q);
    hefra_rns_destroy(ctx);
  }
  for (u64 q : {4294967281ULL, 4294967291ULL}) // composite, wrong congruence
    reject(8, 1, &q, f32);
  const u64 five = 5;
  HefraRnsContext *ctx = nullptr;
  CHECK(hefra_rns_create(2, 1, &five, f32, &ctx) == 0); // MR witness divisible by 5
  u32 a[2]{}, out[2]{};
  auto call = kernel(HEFRA_RNS_ADD, a, out);
  CHECK(hefra_rns_cpu(ctx, &call) != 0); // missing rhs
  call.op = HEFRA_RNS_RESCALE_LAST;
  CHECK(hefra_rns_cpu(ctx, &call) != 0);
  call.op = HEFRA_RNS_NEG;
  CHECK(hefra_rns_cpu(nullptr, &call) != 0 && hefra_rns_cpu(ctx, nullptr) != 0);
  call.abi_version++;
  CHECK(hefra_rns_cpu(ctx, &call) != 0);
  call.abi_version--;
  call.struct_size--;
  CHECK(hefra_rns_cpu(ctx, &call) != 0);
  call.struct_size++;
  call.op = UINT32_MAX;
  CHECK(hefra_rns_cpu(ctx, &call) != 0);
  hefra_rns_destroy(ctx);
}

template <class T> void arithmetic(const HefraRnsContext *ctx, const Basis &qs, const Basis &psi) {
  Poly<T> a, b, c, out;
  for (size_t k = 0; k < span; ++k) {
    const u64 q = qs[k / N];
    a[k] = k % N == 0 ? 0 : mod(wide(q) - 11 * k, q);
    b[k] = k % 3 ? q - 1 : q / 2;
    c[k] = mod(123 + wide(k) * 117, q);
    // Exercise a 33-bit sum and products above INT64_MAX on full u32 limbs.
    if (q > INT32_MAX && q <= UINT32_MAX) {
      if (k % N == 1) a[k] = b[k] = q - 1;
      if (k % N == 2) {
        a[k] = b[k] = q - 37;
        c[k] = q - 1;
      }
    }
  }
  for (u32 op : {HEFRA_RNS_ADD, HEFRA_RNS_SUB, HEFRA_RNS_NEG, HEFRA_RNS_MUL, HEFRA_RNS_MADD}) {
    auto call = kernel(op, a.data(), out.data());
    call.b = op == HEFRA_RNS_NEG ? nullptr : b.data();
    call.c = op == HEFRA_RNS_MADD ? c.data() : nullptr;
    CHECK(hefra_rns_cpu(ctx, &call) == 0);
    for (size_t k = 0; k < span; ++k) {
      const wide x = a[k], y = b[k], z = c[k];
      const wide v = op == HEFRA_RNS_ADD   ? x + y
                     : op == HEFRA_RNS_SUB ? x - y
                     : op == HEFRA_RNS_NEG ? -x
                     : op == HEFRA_RNS_MUL ? x * y
                                           : x * y + z;
      CHECK(out[k] == mod(v, qs[k / N]));
    }
  }
  const Poly<T> ntt = evaluate(a, qs, psi);
  auto call = kernel(HEFRA_RNS_NTT, a.data(), out.data());
  CHECK(hefra_rns_cpu(ctx, &call) == 0 && out == ntt);
  call = kernel(HEFRA_RNS_INTT, ntt.data(), out.data());
  CHECK(hefra_rns_cpu(ctx, &call) == 0 && out == a);
  for (u32 g : {5u, UINT32_MAX}) {
    Poly<T> sigma;
    for (size_t l = 0; l < L; ++l) {
      for (size_t i = 0; i < N; ++i) {
        const size_t h = (g % (2 * N)) * i;
        sigma[l * N + h % N] = mod((h / N % 2 ? -1 : 1) * wide(a[l * N + i]), qs[l]);
      }
    }
    call = kernel(HEFRA_RNS_AUTOMORPHISM_COEFF, a.data(), out.data());
    call.arg = g;
    CHECK(hefra_rns_cpu(ctx, &call) == 0 && out == sigma);
    call.op = HEFRA_RNS_AUTOMORPHISM_NTT;
    call.a = ntt.data();
    CHECK(hefra_rns_cpu(ctx, &call) == 0 && out == evaluate(sigma, qs, psi));
    call.arg = 2;
    CHECK(hefra_rns_cpu(ctx, &call) != 0);
  }
  std::array<u64, span> sums;
  for (size_t k = 0; k < span; ++k)
    sums[k] = UINT64_MAX - k;
  call = kernel(HEFRA_RNS_MOD_REDUCE, sums.data(), out.data());
  CHECK(hefra_rns_cpu(ctx, &call) == 0);
  for (size_t k = 0; k < span; ++k)
    CHECK(out[k] == sums[k] % qs[k / N]);
  const int64_t coeff[N] = {INT64_MIN, INT64_MAX, -19, -1, 0, 1, 98765432101LL, -9999999999LL};
  call = kernel(HEFRA_RNS_COEFF_TO_NTT, coeff, out.data());
  CHECK(hefra_rns_cpu(ctx, &call) == 0 && out == evaluate(reduceCoeffs<T>(coeff, qs), qs, psi));
}

template <class T> void keySwitch(const HefraRnsContext *ctx, const Basis &qs) {
  constexpr size_t count = 3;
  std::array<T, count * span> digits, keyB, keyA;
  Poly<T> u0, u1, want0, want1;
  for (size_t k = 0; k < span; ++k) {
    const u64 q = qs[k / N];
    wide x = 0, y = 0;
    for (size_t d = 0; d < count; ++d) {
      const size_t i = d * span + k;
      digits[i] = mod(q - wide(1 + d * k + d), q);
      keyB[i] = mod(q - wide(2 + i), q);
      keyA[i] = mod(5 * wide(i) + 13, q);
      x += wide(digits[i]) * keyB[i];
      y += wide(digits[i]) * keyA[i];
    }
    want0[k] = mod(x, q);
    want1[k] = mod(y, q);
  }
  auto call = kernel(HEFRA_RNS_KEY_SWITCH_INNER, digits.data(), u0.data());
  call.b = keyB.data();
  call.c = keyA.data();
  call.out1 = u1.data();
  call.count = count;
  CHECK(hefra_rns_cpu(ctx, &call) == 0 && u0 == want0 && u1 == want1);
}

// Use integers with known quotients/remainders, not a second Garner. The two
// residues at either side of D/2 are indistinguishable in binary64 even in
// the u32 profile. For u64 the exact two-prime product needs 120 bits.
template <class T> void basisChanges(const HefraRnsContext *ctx, const Basis &qs, u32 format) {
  Poly<T> a, out;
  const u32 selected[] = {2, 1}; // non-prefix, reverse order, truncated input
  const wide m = wide(qs[1]) * qs[2], h = m / 2;
  const wide lifts[N] = {h, -h, h - 1, -h + 1, -1, 0, 1, m / 3};
  const Poly<T> want = reduceCoeffs<T>(lifts, qs);
  std::array<T, 3 * N> src{};
  std::copy_n(want.data() + N, 2 * N, src.data() + N);
  auto call = kernel(HEFRA_RNS_MOD_UP, src.data(), out.data());
  call.indices = selected;
  call.count = 2;
  CHECK(hefra_rns_cpu(ctx, &call) == 0 && out == want);
  for (const u32 bad : {1u, u32(L)}) {
    const u32 indices[] = {1, bad};
    call.indices = indices;
    CHECK(hefra_rns_cpu(ctx, &call) != 0);
  }

  static_assert(HEFRA_RNS_ONLINE_ENCODE == 16 && HEFRA_RNS_EMBED_P == 17);
  call = kernel(HEFRA_RNS_EMBED_P, want.data(), out.data());
  for (u32 drop : {1u, 2u, 3u}) {
    call.arg = drop;
    out.fill(T(-1));
    CHECK(hefra_rns_cpu(ctx, &call) == 0);
    for (size_t i = 0; i < L; ++i)
      for (size_t j = 0; j < N; ++j) {
        wide x = want[i * N + j];
        for (size_t t = L - drop; t < L; ++t)
          x = x * qs[t] % qs[i];
        CHECK(out[i * N + j] == x);
      }
  }
  for (u32 bad : {0u, u32(L), UINT32_MAX}) {
    call.arg = bad;
    CHECK(hefra_rns_cpu(ctx, &call) == HEFRA_STATUS_INVALID_ARGUMENT);
  }
  call.arg = 1;
  call.indices = selected;
  CHECK(hefra_rns_cpu(ctx, &call) == HEFRA_STATUS_INVALID_ARGUMENT);

  // Check each individual rescale and a two-prime mod_down; also verify
  // that successive single-prime tail deletions implement the same division.
  const int quotient[N] = {-7, 9, 0, -1, 4, -2, 1, 3};
  for (size_t count : {1u, 2u}) {
    const wide d = count == 1 ? qs[3] : wide(qs[3]) * qs[2];
    const wide tail[N] = {d / 2, -d / 2, d / 2 - 1, 1 - d / 2, 0, 1, -1, d / 3};
    wide x[N];
    for (size_t j = 0; j < N; ++j)
      x[j] = d * quotient[j] + tail[j];
    a = reduceCoeffs<T>(x, qs);
    out.fill(std::numeric_limits<T>::max());
    call = kernel(count == 1 ? HEFRA_RNS_RESCALE_LAST : HEFRA_RNS_MOD_DOWN, a.data(), out.data());
    call.arg = count;
    CHECK(hefra_rns_cpu(ctx, &call) == 0);
    const auto expected = reduceCoeffs<T>(quotient, qs);
    const size_t written = (L - count) * N;
    CHECK(std::equal(out.begin(), out.begin() + written, expected.begin()));
    CHECK(std::all_of(out.begin() + written, out.end(),
                      [](T v) { return v == std::numeric_limits<T>::max(); }));
    if (count == 2) {
      std::array<T, (L - 1) * N> intermediate;
      call = kernel(HEFRA_RNS_RESCALE_LAST, a.data(), intermediate.data());
      CHECK(hefra_rns_cpu(ctx, &call) == 0);
      HefraRnsContext *sub = nullptr;
      CHECK(hefra_rns_create(N, L - 1, qs.data(), format, &sub) == 0);
      std::array<T, (L - 2) * N> twice;
      call = kernel(HEFRA_RNS_RESCALE_LAST, intermediate.data(), twice.data());
      CHECK(hefra_rns_cpu(sub, &call) == 0 && std::equal(twice.begin(), twice.end(), out.begin()));
      hefra_rns_destroy(sub);
    }
  }

  // D = product of the last three moduli (180 bits in the wide context).
  // Generate residues of (D-1)/2 + delta directly, without constructing D.
  u64 dModQ = 1;
  for (size_t l = 1; l < L; ++l)
    dModQ = mod(wide(dModQ) * qs[l], qs[0]);
  for (size_t j = 0; j < N; ++j) {
    const int delta = int(j) - 3;
    for (size_t l = 1; l < L; ++l)
      a[l * N + j] = mod(wide(qs[l] / 2) + delta, qs[l]);
    a[j] = mod((wide(dModQ) - 1) * ((qs[0] + 1) / 2) + delta, qs[0]);
  }
  call = kernel(HEFRA_RNS_MOD_DOWN, a.data(), out.data());
  call.arg = L - 1;
  CHECK(hefra_rns_cpu(ctx, &call) == 0);
  for (size_t j = 0; j < N; ++j)
    CHECK(out[j] == (j > 3));
  call.arg = L;
  CHECK(hefra_rns_cpu(ctx, &call) != 0);
}

template <class T> void encoder(const HefraRnsContext *ctx, const Basis &qs, const Basis &psi) {
  double re[N / 2] = {0.125, -3, 0.25, 1}, im[N / 2] = {2.5, 0.5, 1, -2};
  // Certified rounded coefficients from oracle.ckks.encode_coeff, not the
  // runtime FFT. Complex and real-only inputs distinguish sign and slot map.
  const int64_t complexWant[N] = {-208, 550, 668, -424, 256, 534, 238, 188};
  const int64_t realWant[N] = {-208, 181, 215, -479, 0, 479, -215, -181};
  int64_t coeff[N];
  Poly<T> out;
  auto call = kernel(HEFRA_RNS_ONLINE_ENCODE, re, out.data());
  call.scale = 512;
  call.b = im;
  call.out1 = coeff;
  CHECK(hefra_rns_cpu(ctx, &call) == 0 && std::equal(coeff, coeff + N, complexWant));
  CHECK(out == evaluate(reduceCoeffs<T>(complexWant, qs), qs, psi));
  call.b = nullptr;
  call.out1 = nullptr;
  CHECK(hefra_rns_cpu(ctx, &call) == 0 && out == evaluate(reduceCoeffs<T>(realWant, qs), qs, psi));

  call.scale = 1;
  call.out1 = coeff;
  // Exact DC = (2^62 + 2 - 2^62 +/- 2^-400)/4. Testing both sides
  // rules out using any fixed epsilon for a near-tie. All other coordinates
  // are frozen oracle.ckks.encode_coeff results, not binary64 FFT outputs.
  re[0] = 0x1p62;
  re[1] = 2;
  re[2] = -0x1p62;
  for (int sign : {-1, 1}) {
    re[3] = sign * 0x1p-400;
    const int64_t expected[N] = {sign > 0, 2130321161396766248LL, 0, 882407917260943721LL, 0,
                                 -882407917260943721LL, 0, -2130321161396766248LL};
    CHECK(hefra_rns_cpu(ctx, &call) == 0 && std::equal(coeff, coeff + N, expected));
    CHECK(out == evaluate(reduceCoeffs<T>(expected, qs), qs, psi));
  }
  // Two distinct irrational weights cancel to within 2^-153 of a half.
  // Pick W (four binary64 chunks) on either side of
  // (2 - 2^62*cos(pi/8))/cos(3*pi/8); c1 = (2^62*cos(pi/8)+W*cos(3*pi/8))/4.
  call.b = im;
  re[1] = 0x1.3504f333f9de6p+63;
  re[2] = 0;
  im[0] = -0x1.1e796990443f3p+9;
  im[1] = im[3] = 0;
  im[2] = 0x1.9b47ccbb8892dp-46;
  for (int above : {0, 1}) {
    re[3] = above ? -0x1.62c95b3bc230ap-100 : -0x1.62c95b3bc230bp-100;
    const int64_t expected[N] = {3936320237380291584LL, above, -1152921504606846975LL,
                                 3012729078657709704LL, -143, -3012729078657709968LL,
                                 1152921504606846773LL, -110};
    CHECK(hefra_rns_cpu(ctx, &call) == 0 && std::equal(coeff, coeff + N, expected));
    CHECK(out == evaluate(reduceCoeffs<T>(expected, qs), qs, psi));
  }
  call.b = nullptr;
  int prev = std::fegetround();
  CHECK(std::fesetround(FE_DOWNWARD) == 0);
  for (double x : {1.5, 2.5, -1.5, -2.5, -0x1p63}) {
    std::fill_n(re, N / 2, x);
    CHECK(hefra_rns_cpu(ctx, &call) == 0);
    CHECK(coeff[0] == (x == -0x1p63 ? INT64_MIN : x > 0 ? 2 : -2));
    CHECK(std::all_of(coeff + 1, coeff + N, [](int64_t c) { return !c; }));
  }
  CHECK(std::fegetround() == FE_DOWNWARD && std::fesetround(prev) == 0);
  for (double s : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                   std::numeric_limits<double>::quiet_NaN()}) {
    call.scale = s;
    CHECK(hefra_rns_cpu(ctx, &call) != 0);
  }
  call.scale = 1;
  std::fill_n(re, N / 2, 0x1p63);
  CHECK(hefra_rns_cpu(ctx, &call) != 0);
  re[1] = std::numeric_limits<double>::quiet_NaN();
  CHECK(hefra_rns_cpu(ctx, &call) != 0);
}

// Small spec regressions (05-compiler-system-spec, M0). The NTT nodes are
// psi^(2*bitrev(j)+1) with psi = 38 and 9 respectively (oracle.rns_math).
// Evaluate the *expected* integer polynomial at those nodes, rather than
// converting the runtime's own coefficients or comparing two runtime paths.
template <class T> void degreeFour(u32 format) {
  constexpr u64 qs[] = {41, 17}, nodes[2][4] = {{38, 3, 14, 27}, {9, 8, 15, 2}};
  HefraRnsContext *ctx = nullptr;
  CHECK(hefra_rns_create(4, 2, qs, format, &ctx) == 0);
  const T one[8] = {1, 0, 0, 0, 1, 0, 0, 0}; // constant polynomial 1 on both limbs
  std::array<T, 4> scaled = {9, 9, 9, 9};
  const std::array<T, 4> zero{};
  auto call = kernel(HEFRA_RNS_RESCALE_LAST, one, scaled.data());
  CHECK(hefra_rns_cpu(ctx, &call) == 0 && scaled == zero);
  const T edge[8] = {8, 9, 33, 32, 8, 9, 9, 8}; // +8, +9, -8, -9
  const std::array<T, 4> edgeWant{0, 1, 0, 40};
  call.a = edge;
  CHECK(hefra_rns_cpu(ctx, &call) == 0 && scaled == edgeWant);

  using Slots = std::array<double, 2>;
  using Coeff = std::array<int64_t, 4>;
  const auto check = [&](Slots re, Slots im, double scale, Coeff want) {
    Coeff got;
    T ntt[8];
    auto enc = kernel(HEFRA_RNS_ONLINE_ENCODE, re.data(), ntt);
    enc.b = im.data();
    enc.out1 = got.data();
    enc.scale = scale;
    CHECK(hefra_rns_cpu(ctx, &enc) == 0 && got == want);
    for (size_t l = 0; l < 2; ++l)
      for (size_t j = 0; j < 4; ++j) {
        u64 v = 0;
        for (size_t k = 4; k > 0; --k)
          v = mod(wide(v) * nodes[l][j] + want[k - 1], qs[l]);
        CHECK(ntt[4 * l + j] == v);
      }
  };
  // Spec's single-rounding example: binary64 multiplication loses 3.
  check({32771, 32771}, {}, 0x1p40 + 1, {32771LL * ((1LL << 40) + 1), 0, 0, 0});
  // Exact rational ties in nonconstant complex inputs: c0 = 2.5, c2 =
  // -2.5 in the first case, +5.5 and -3.5 in the second (ties to even).
  check({3, 2}, {7, -12}, 1, {2, 7, -2, 6});
  check({7, 4}, {-7, 0}, 1, {6, -1, -4, -4});
  // For real [x,-x], c1 = x/sqrt(2), c3 = -c1. The Pell identities
  // p^2 - 2*x^2 = +1 and -1 place c1 just below and just above p/2;
  // treating either as an exact tie gives the wrong (even) integer.
  check({4217293152016490., -4217293152016490.}, {}, 1,
        {0, 2982076586042449LL, 0, -2982076586042449LL});
  check({1746860020068409., -1746860020068409.}, {}, 1,
        {0, 1235216565974041LL, 0, -1235216565974041LL});
  // c1 = (re0-re1+im0-im1)/(2*sqrt(2)). Split floor(2^207*sqrt(2))
  // into four 52-bit chunks, then increase the last by one unit: c1
  // straddles 0.5 at a separation too small even for a 128-bit oracle.
  const Slots split = {0x1.6a09e667f3bccp+0, -0x1.21165f626cdd4p-53};
  check(split, {0x1.2afa7c75bd82cp-105, -0x1.512775099da2ep-156}, 1, {1, 0, 0, 0});
  check(split, {0x1.2afa7c75bd82cp-105, -0x1.512775099da30p-156}, 1, {1, 1, 0, 0});
  // A pre-normalization butterfly can overflow even though the slots are
  // finite and all the exact scaled coefficients fit in i64.
  check({0x1p1023, -0x1p1023}, {}, 0x1p-970, {0, 6369051672525773LL, 0, -6369051672525773LL});
  check({0x1p64, -2}, {}, 1, {INT64_MAX, 6521908912666391107LL, 0, -6521908912666391107LL});
  // A rounded negative edge tie is in range; subnormal input/scale values
  // are dyadic, not zero (each DC coefficient in the last two cases is 1.5).
  check({-0x1p64, -1}, {}, 1, {INT64_MIN, -6521908912666391106LL, 0, 6521908912666391106LL});
  check({0x1p1023, 0x1p1023}, {}, 0x0.cp-1022, {2, 0, 0, 0});
  check({0x1p-1023, 0x1p-1023}, {}, 0x1.8p1023, {2, 0, 0, 0});
  // DC cancels, but the first nonconstant coefficient overflows int64.
  const Slots tooLarge{0x1p64, -0x1p64};
  T out[8];
  call = kernel(HEFRA_RNS_ONLINE_ENCODE, tooLarge.data(), out);
  call.scale = 1;
  CHECK(hefra_rns_cpu(ctx, &call) == HEFRA_STATUS_INVALID_ARGUMENT);
  hefra_rns_destroy(ctx);
}

template <class T> void suite(const Basis &qs, const Basis &psi, u32 format) {
  HefraRnsContext *ctx = nullptr;
  Basis input = qs;
  CHECK(hefra_rns_create(N, L, input.data(), format, &ctx) == 0 && ctx);
  input.fill(0);
  CHECK(hefra_rns_degree(ctx) == N && hefra_rns_limbs(ctx) == L && hefra_rns_format(ctx) == format);
  CHECK(std::equal(qs.begin(), qs.end(), hefra_rns_primes(ctx)));
  const auto *fw = hefra_rns_twiddles(ctx, 0), *iv = hefra_rns_twiddles(ctx, 1);
  for (size_t l = 0; l < L; ++l) {
    u64 w = 1;
    for (size_t k = 0; k < N; ++k) {
      const size_t pos = l * N + rev[k];
      CHECK(fw[pos] == w && iv[pos] < qs[l] && mod(wide(w) * iv[pos], qs[l]) == 1);
      w = mod(wide(w) * psi[l], qs[l]);
    }
    CHECK(w == qs[l] - 1);
  }
  arithmetic<T>(ctx, qs, psi);
  keySwitch<T>(ctx, qs);
  basisChanges<T>(ctx, qs, format);
  encoder<T>(ctx, qs, psi);
  hefra_rns_destroy(ctx);
}
} // namespace

int main() {
  validation();
  degreeFour<u32>(HEFRA_FORMAT_CANONICAL_U32_LE);
  degreeFour<u64>(HEFRA_FORMAT_CANONICAL_U64_LE);
  const Basis small = {97, 1073740609, 1073741441, 1073741329};
  const Basis smallPsi = {8, 154235627, 114739670, 234737418};
  suite<u32>(small, smallPsi, HEFRA_FORMAT_CANONICAL_U32_LE);
  suite<u64>(small, smallPsi, HEFRA_FORMAT_CANONICAL_U64_LE);
  // A 31-bit limb and three 32-bit primes. Both two-prime products used
  // by the mixed-radix tests exceed INT64_MAX. psi = g^((q-1)/16) mod q.
  const Basis full = {1073741857, 4267442177, 4294966769, 4293918721};
  const Basis fullPsi = {980524046, 3575980608, 934114644, 3453551898};
  suite<u32>(full, fullPsi, HEFRA_FORMAT_CANONICAL_U32_LE);
  suite<u64>(full, fullPsi, HEFRA_FORMAT_CANONICAL_U64_LE);
  suite<u64>({97, 1152921504606846577, 1152921504606846097, 1152921504606845777},
             {8, 155081206635847819, 853650392011927380, 732797018223858342},
             HEFRA_FORMAT_CANONICAL_U64_LE);
  return 0;
}
#endif
