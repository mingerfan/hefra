// Run with the path to test_session_cpu_image.cpp compiled as a shared library.
#include "hefra_rt/bundle.h"
#include "hefra_rt/vm.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Bytes = std::vector<uint8_t>;
void check(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}
void must(HefraStatus s) { check(!s.code, s.message); }
Bytes text(const std::string &s) { return {s.begin(), s.end()}; }
void le(Bytes &b, uint64_t n, unsigned bytes) {
  for (unsigned i = 0; i < bytes; ++i)
    b.push_back(uint8_t(n >> (8 * i)));
}
Bytes launch() {
  auto b = text("HCL1");
  le(b, 1, 4);
#if defined(__aarch64__)
  le(b, HEFRA_CPU_BASELINE_AARCH64, 8);
#else
  le(b, HEFRA_CPU_BASELINE_X86_64, 8);
#endif
  for (unsigned n : {2, 1, 1, 1, 1, 1, 0, 1, 1, 1})
    le(b, n, 4);
  le(b, 0, 4); // arena, canonical_u64_le at offset 8
  le(b, HEFRA_FORMAT_CANONICAL_U64_LE, 4);
  for (unsigned n : {8, 16, 0, 8})
    le(b, n, 8);
  le(b, 0, 4); // min length = 0 + 8 * constants[0]
  le(b, 0, 4);
  b.push_back(8);
  auto name = text("write_id");
  b.insert(b.end(), name.begin(), name.end());
  return b;
}
Bytes module() {
  Bytes body{HEFRA_VM_CALL_IMPORT, 0, 0, HEFRA_VM_CONST, 1};
  le(body, 0, 8); // arena
  body.insert(body.end(), {HEFRA_VM_CONST, 2});
  le(body, 16, 8); // second word of binding
  body.insert(body.end(), {HEFRA_VM_CALL_IMPORT, 1, 1, 2, 3, HEFRA_VM_RETURN, 3});
  auto b = text("HVM1");
  b.insert(b.end(), {1, 255, 0, 0, 1, 4, 0, 1, 0, 1, 0});
  le(b, body.size(), 4);
  b.insert(b.end(), body.begin(), body.end());
  return b;
}
constexpr char dispatch[] = "hal.dispatch.6.0", read_word[] = "hal.read_i64";
Bytes imports() {
  auto b = text("HIM1");
  b.push_back(2);
  for (auto name : {dispatch, read_word}) {
    b.push_back(uint8_t(std::strlen(name)));
    b.insert(b.end(), name, name + std::strlen(name));
    bool read = std::strcmp(name, read_word) == 0;
    b.insert(b.end(), {uint8_t(read ? 2 : 1), 0, uint8_t(read), 0});
  }
  return b;
}
constexpr char exec_meta[] =
    R"({"cpu_launch_id":10,"feature_bits":"0","image_id":7,"residue_format":"canonical_u64_le","version":1})";
HefraStatus encode(const Bytes &wire, const Bytes &elf, Bytes &file, const std::string &exec = exec_meta) {
  Bytes index{2, 0, 0, 0}, code = module(), im = imports(), exe = text(exec);
  auto plan = text(
      R"({"exec_meta_ids":[6],"feature_bits":"0","imports_id":4,"numerical_status":"Unknown","residue_format":"canonical_u64_le","resources":{"arena_alignment":64,"arena_bytes":"24","device_kind":"cpu","event_capacity":4,"queue_count":2,"staging_chunk_bytes":"0","staging_chunks":0,"target_sm":0,"workspace_bytes":"0"},"version":1,"vm_code_id":3})");
  auto section = [](uint32_t kind, uint32_t id, const Bytes &b) -> HefraBundleSection {
    return {kind, id, 1, b.data(), b.size()};
  };
  HefraBundleSection sections[]{section(1, 1, index), section(2, 2, plan), section(3, 3, code),
                                section(4, 4, im),    section(6, 6, exe),  section(7, 7, elf),
                                section(5, 10, wire)};
  uint8_t *data;
  size_t length;
  auto st = hefra_bundle_serialize(sections, 7, &data, &length);
  if (!st.code) {
    file.assign(data, data + length);
    hefra_bundle_free(data);
  } else
    check(!data && !length, "serializer published invalid bundle");
  return st;
}
void test(const Bytes &elf) {
  auto wire = launch();
  Bytes file;
  check(wire.size() == 113, "wrong test wire layout");
  for (size_t n = 0; n < wire.size(); ++n)
    check(encode(Bytes(wire.begin(), wire.begin() + n), elf, file).code, "accepted truncated HCL1");
  auto corrupt = [&](size_t offset, uint8_t value) {
    auto bad = wire;
    bad.at(offset) = value;
    check(encode(bad, elf, file).code, "accepted invalid HCL1 field");
  };
  corrupt(0, 'X');
  corrupt(4, 2);
  corrupt(16, 0);
  corrupt(40, 1);
  corrupt(48, 65);
  corrupt(52, 255);
  corrupt(60, 7);
  corrupt(64, 1);
  corrupt(72, 0);
  corrupt(96, 1);
  corrupt(100, 1);
  auto trailing = wire;
  trailing.push_back(0);
  check(encode(trailing, elf, file).code, "accepted trailing HCL1 data");
  std::string wrong_ref = exec_meta;
  wrong_ref[wrong_ref.find("\"image_id\":7") + 11] = '4';
  check(encode(wire, elf, file, wrong_ref).code, "accepted non-ELF reference");

  uint8_t digest[32];
  const char *allow[]{dispatch, read_word};
  HefraSessionOptions options{};
  options.abi_version = HEFRA_RUNTIME_ABI_VERSION;
  options.struct_size = sizeof(options);
  options.allowlist = allow;
  options.allow_count = 2;
  HefraSession *s;
  auto open = [&] { return hefra_session_open(file.data(), file.size(), &options, &s); };
  auto reject = [&] { check(open().code && !s, "published invalid session"); };
  auto approve = [&](const Bytes &w) {
    must(encode(w, elf, file));
    must(hefra_bundle_sha256(file.data(), file.size(), digest)); // trusted local fixture only
    options.bundle_sha256 = digest;
  };
  auto bad = wire;
  bad.back() = 'x'; // valid contract but not the queried export
  approve(bad);
  reject();
  bad = wire;
  bad[56] = 1; // unreserved workspace
  approve(bad);
  reject();
  bad = wire;
  bad[44] = 2; // queue outside plan
  approve(bad);
  reject();
  bad = wire;
  bad[28] = 2; // block differs from native export
  approve(bad);
  reject();
  approve(wire);
  options.bundle_sha256 = nullptr;
  reject();
  options.bundle_sha256 = digest;
  digest[0] ^= 1;
  reject();
  digest[0] ^= 1;
  options.allow_count = 1;
  reject();
  options.allow_count = 2;
  must(open());
  Bytes{}.swap(file); // session owns the launch contract and image
  int64_t value = 2, result = -1;
  HefraHostCallArgs args{&value, 1, nullptr, 0, &result, 1, nullptr, 0};
  must(hefra_session_invoke(s, 0, &args));
  check(result == 3, "did not dispatch linked native kernel");
  value = 3;
  check(hefra_session_invoke(s, 0, &args).code && result == 3, "ignored dynamic binding minimum");
  hefra_session_destroy(s);
}
} // namespace
int main(int argc, char **argv) {
  try {
    check(argc == 2, "expected path to CPU ELF fixture");
    std::ifstream f(argv[1], std::ios::binary);
    check(f.good(), "cannot read CPU ELF fixture");
    Bytes elf{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
    test(elf);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
