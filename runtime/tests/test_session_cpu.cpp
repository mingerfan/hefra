// Run with the path to test_session_cpu_image.cpp compiled as a shared library.
#include "hefra_rt/bundle.h"
#include "hefra_rt/vm.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <memory>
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
#if defined(__aarch64__)
constexpr auto baseline = HEFRA_CPU_BASELINE_AARCH64;
#else
constexpr auto baseline = HEFRA_CPU_BASELINE_X86_64;
#endif
void binding(Bytes &b, const HefraSessionBinding &s) {
  le(b, s.resource, 4);
  le(b, s.format, 4);
  for (auto n : {s.offset, s.length, s.min_bytes, s.bytes_per_constant}) le(b, n, 8);
  le(b, s.constant_index, 4);
  le(b, s.reserved, 4);
}
void entry(Bytes &b, const char *name) {
  b.push_back(uint8_t(std::strlen(name)));
  b.insert(b.end(), name, name + std::strlen(name));
}
Bytes launch() {
  auto b = text("HCL1");
  le(b, 1, 4);
  le(b, baseline, 8);
  for (unsigned n : {2, 1, 1, 1, 1, 1, 0, 1, 1, 1})
    le(b, n, 4);
  binding(b, {0, HEFRA_FORMAT_CANONICAL_U64_LE, 8, 16, 0, 8, 0, 0});
  entry(b, "write_id");
  return b;
}
// HCL1 contracts are in native export order. Keep the original one-record
// wire fixture for the parser tests; describe both exports when loading the ELF.
Bytes image_launch() {
  auto b = launch();
  b[4] = 2;
  for (unsigned n : {1, 1, 1, 1, 1, 1, 0, 0, 0, 2}) le(b, n, 4);
  binding(b, {0, HEFRA_FORMAT_CANONICAL_U64_LE, 0, 8, 8, 0, 0, 0});
  binding(b, {0, HEFRA_FORMAT_RAW_BYTES, 8, 8, 8, 0, 0, 0});
  entry(b, "advance");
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
HefraBundleSection section(uint32_t kind, uint32_t id, const Bytes &b) {
  return {kind, id, 1, b.data(), b.size()};
}
using Sections = std::vector<HefraBundleSection>;
HefraStatus serialize(const Sections &sections, Bytes &file) {
  uint8_t *data;
  size_t length;
  auto st = hefra_bundle_serialize(sections.data(), uint32_t(sections.size()), &data, &length);
  if (!st.code) {
    file.assign(data, data + length);
    hefra_bundle_free(data);
  } else
    check(!data && !length, "serializer published invalid bundle");
  return st;
}
HefraStatus encode(const Bytes &wire, const Bytes &elf, Bytes &file, const std::string &exec = exec_meta) {
  Bytes index{2, 0, 0, 0}, code = module(), im = imports(), exe = text(exec);
  auto plan = text(
      R"({"exec_meta_ids":[6],"feature_bits":"0","imports_id":4,"numerical_status":"Unknown","residue_format":"canonical_u64_le","resources":{"arena_alignment":64,"arena_bytes":"24","device_kind":"cpu","event_capacity":4,"queue_count":2,"staging_chunk_bytes":"0","staging_chunks":0,"target_sm":0,"workspace_bytes":"0"},"version":1,"vm_code_id":3})");
  return serialize({section(1, 1, index), section(2, 2, plan), section(3, 3, code), section(4, 4, im),
                    section(6, 6, exe), section(7, 7, elf), section(5, 10, wire)}, file);
}
void test_hcl1(const Bytes &elf) {
  auto wire = launch();
  Bytes file;
  check(wire.size() == 113, "wrong test wire layout");
  must(encode(wire, elf, file));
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
  wrong_ref[wrong_ref.find("\"image_id\":7") + std::strlen("\"image_id\":")] = '4';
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
  wire = image_launch();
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

// HDS1 records are in site order, NOT native export order. No host structs
// (or their padding/pointers) are copied to the wire.
struct Site {
  uint32_t ordinal, queue, grid_x, constants;
  std::vector<HefraSessionBinding> bindings;
  const char *name;
  uint32_t flags = 0;
};
Site writer(uint64_t offset, uint64_t base) {
  return {0, 1, 2, 1, {{0, HEFRA_FORMAT_CANONICAL_U64_LE, offset, 16, base, 8, 0, 0}}, "write_id"};
}
Site advance(uint64_t dst, uint64_t length, uint32_t src_resource, uint64_t src_offset) {
  return {1, 0, 1, 0, {{0, HEFRA_FORMAT_CANONICAL_U64_LE, dst, length, 8, 0, 0, 0},
                       {src_resource, HEFRA_FORMAT_RAW_BYTES, src_offset, 8, 8, 0, 0, 0}}, "advance"};
}
Bytes schedule(const std::vector<Site> &sites, uint64_t hash = baseline, uint32_t version = 1) {
  auto b = text("HDS1");
  le(b, version, 4);
  le(b, 0, 4);
  le(b, sites.size(), 4);
  le(b, hash, 8);
  for (const auto &s : sites) {
    for (uint32_t field : {6u, s.ordinal, 0u, s.queue, s.grid_x, 1u, 1u, 1u, 1u, 1u,
                           0u, s.constants, uint32_t(s.bindings.size()), s.flags}) le(b, field, 4);
    for (const auto &span : s.bindings) binding(b, span);
    entry(b, s.name);
  }
  return b;
}

// Export a tiny forwarding function per builtin, so the caller can drive
// bounds/arity cases without manufacturing different VM code for each one.
struct Builtin { const char *name; uint8_t args, results; };
constexpr Builtin single{"hal.dispatch", 1, 0}, range{"hal.dispatch_range", 2, 0},
    c1{"hal.dispatch_c1", 2, 0}, read{read_word, 2, 1}, load{"param.load", 1, 0};
struct Program {
  Bytes code = text("HVM1"), im = text("HIM1");
  std::vector<const char *> allow;
  Program(std::initializer_list<Builtin> imports, Bytes initializer = {}, uint8_t init_regs = 0) {
    const auto count = uint8_t(imports.size());
    code.insert(code.end(), {uint8_t(count + !initializer.empty()), initializer.empty() ? uint8_t(255) : count, 0, 0});
    im.push_back(count);
    Bytes bodies;
    for (auto fn : imports) {
      Bytes body{HEFRA_VM_CALL_IMPORT, uint8_t(allow.size())};
      allow.push_back(fn.name);
      entry(im, fn.name);
      im.insert(im.end(), {fn.args, 0, fn.results, 0});
      auto regs = uint8_t(fn.args + fn.results);
      for (uint8_t r = 0; r < regs; ++r) body.push_back(r);
      body.push_back(HEFRA_VM_RETURN);
      if (fn.results) body.push_back(fn.args);
      code.insert(code.end(), {1, regs, 0, fn.args, 0, fn.results, 0});
      le(code, body.size(), 4);
      bodies.insert(bodies.end(), body.begin(), body.end());
    }
    if (!initializer.empty()) {
      code.insert(code.end(), {0, init_regs, 0, 0, 0, 0, 0});
      le(code, initializer.size(), 4);
      bodies.insert(bodies.end(), initializer.begin(), initializer.end());
    }
    code.insert(code.end(), bodies.begin(), bodies.end());
  }
};
constexpr char plan_meta[] =
    R"({"dispatch_table_id":10,"exec_meta_ids":[6],"feature_bits":"0","imports_id":4,"numerical_status":"Unknown","residue_format":"canonical_u64_le","resources":{"arena_alignment":64,"arena_bytes":"2048","device_kind":"cpu","event_capacity":4,"queue_count":2,"staging_chunk_bytes":"0","staging_chunks":0,"target_sm":0,"workspace_bytes":"0"},"version":1,"vm_code_id":3})";
constexpr char image_meta[] =
    R"({"feature_bits":"0","image_id":7,"residue_format":"canonical_u64_le","version":1})";
struct ScheduledBundle {
  const Bytes &elf;
  Program vm;
  Bytes wire;
  std::string plan = plan_meta, exec = image_meta;
  Bytes index{2, 0, 0, 0};
  HefraStatus encode(Bytes &file, Sections extra = {}) const {
    auto p = text(plan), x = text(exec);
    extra.insert(extra.end(), {section(1, 1, index), section(2, 2, p), section(3, 3, vm.code),
                               section(4, 4, vm.im), section(6, 6, x), section(7, 7, elf),
                               section(5, 10, wire)});
    return serialize(extra, file);
  }
};
using Session = std::unique_ptr<HefraSession, decltype(&hefra_session_destroy)>;
struct Approved {
  Bytes file;
  uint8_t digest[32];
  HefraSessionOptions opts{};
  Approved(const Approved &) = delete; // opts borrows digest
  Approved &operator=(const Approved &) = delete;
  explicit Approved(const ScheduledBundle &bundle, Sections extra = {}) {
    must(bundle.encode(file, extra));
    must(hefra_bundle_sha256(file.data(), file.size(), digest)); // trusted local fixture only
    opts.abi_version = HEFRA_RUNTIME_ABI_VERSION;
    opts.struct_size = sizeof(opts);
    opts.bundle_sha256 = digest;
    opts.allowlist = bundle.vm.allow.data();
    opts.allow_count = uint32_t(bundle.vm.allow.size());
  }
  HefraStatus open(HefraSession **out) const {
    return hefra_session_open(file.data(), file.size(), &opts, out);
  }
  Session open() const {
    HefraSession *s;
    must(open(&s));
    return {s, hefra_session_destroy};
  }
  void reject(const char *why) const {
    HefraSession *s;
    check(open(&s).code && !s, why);
  }
};
HefraStatus invoke(const Session &s, uint32_t fn, std::initializer_list<int64_t> in, int64_t *out = nullptr) {
  HefraHostCallArgs args{in.begin(), uint32_t(in.size()), nullptr, 0, out, uint32_t(out != nullptr), nullptr, 0};
  return hefra_session_invoke(s.get(), fn, &args);
}
HefraSessionStats stats(const Session &s) {
  HefraSessionStats st{};
  must(hefra_session_inspect(s.get(), &st));
  return st;
}
// HVM1 still calls each adapter with exactly (site, wait, signal), regardless
// of the number of ports. Exercise both providers in one host-only Plan.
void test_buffer_ports(const Bytes &elf) {
  struct Probe { unsigned unary = 0, ports = 0; bool fail = false; };
  static Probe probe;
  const char *allow[]{"hal.upload", "ext_copy", "bench_butterfly", "example_observe", "hal.download_results"};
  auto copy = [](const HefraHostCallContext *base, const HefraHostCallArgs *a, void *data, HefraStatus *st) {
    ++static_cast<Probe *>(data)->unary;
    check(base->abi_version == 2 && base->struct_size == sizeof(HefraBufferCallContext), "wrong copy ABI");
    auto &ctx = *reinterpret_cast<const HefraBufferCallContext *>(base);
    HefraBufferShard src{}, dst{};
    check(ctx.get_shard(base, a->ref_args[0], 0, &src) && ctx.get_shard(base, a->ref_args[1], 0, &dst) &&
          src.span_bytes == 32 && dst.span_bytes == 32, "bad copy span");
    std::memcpy(dst.data, src.data, 32);
    *st = {};
  };
  auto observe = [](const HefraHostCallContext *base, const HefraHostCallArgs *a, void *data, HefraStatus *st) {
    auto &p = *static_cast<Probe *>(data);
    ++p.ports;
    check(base->abi_version == 3 && base->struct_size == sizeof(HefraBufferCallContextV3), "wrong observe ABI");
    auto &ctx = *reinterpret_cast<const HefraBufferCallContextV3 *>(base);
    check(ctx.input_count == 3 && ctx.output_count == 2 && ctx.params_size == 2 && !std::strcmp(ctx.params, "{}"),
          "wrong observe layout");
    HefraBufferShard x{}, repeated{}, ct{}, pt{};
    check(ctx.get_shard(base, a->ref_args[0], 0, 0, &x) && ctx.get_shard(base, a->ref_args[0], 2, 0, &repeated) &&
          x.data == repeated.data && !repeated.is_writable, "lost repeated read");
    check(ctx.get_shard(base, a->ref_args[1], 0, 0, &ct) && ctx.get_shard(base, a->ref_args[1], 1, 0, &pt) &&
          ct.span_bytes == 24 && pt.span_bytes == 8 && ct.is_writable && pt.is_writable &&
          ctx.outputs[0].ncomp == 3 && ctx.outputs[0].basis[0] == 17 && ctx.outputs[1].ncomp == 1 &&
          ctx.outputs[1].moduli[0] == 4294966769 && ctx.outputs[1].scale_bits == 1, "bad heterogeneous outputs");
    std::memset(ct.data, 0, ct.span_bytes);
    std::memset(pt.data, 0, pt.span_bytes);
    *st = p.fail ? HefraStatus{HEFRA_STATUS_DEVICE_ERROR, "observe failure"} : HefraStatus{};
  };
  check(!hefra_register_buffer_fn(allow[1], copy, HEFRA_DTYPE_U32, &probe), "cannot register v2");
  check(!hefra_register_buffer_fn_v3(allow[3], observe, HEFRA_DTYPE_U32, &probe), "cannot register v3");
  auto im = text("HIM1");
  im.push_back(5);
  auto shape = [&] { im.insert(im.end(), {HEFRA_DTYPE_U32, 1}); le(im, 8, 8); };
  entry(im, allow[0]); im.insert(im.end(), {2, 1, 0, 0, 8}); shape();
  for (unsigned i = 1; i <= 3; ++i) {
    entry(im, allow[i]); im.insert(im.end(), {3, 0, 0, 0});
  }
  entry(im, allow[4]); im.insert(im.end(), {1, 0, 0, 2, 8, 8}); shape(); shape();
  Bytes body;
  auto constant = [&](uint8_t reg, unsigned value) {
    body.insert(body.end(), {HEFRA_VM_CONST, reg}); le(body, value, 8);
  };
  constant(0, 0);
  for (uint8_t i = 0; i < 2; ++i) {
    constant(1, 8 + 40 * i);
    body.insert(body.end(), {HEFRA_VM_CALL_IMPORT, 0, 0, 1, i});
  }
  for (uint8_t i = 1; i <= 3; ++i) {
    constant(1, i - 1);
    body.insert(body.end(), {HEFRA_VM_CALL_IMPORT, i, 1, 0, 0});
  }
  body.insert(body.end(), {HEFRA_VM_CALL_IMPORT, 4, 0, 2, 3, HEFRA_VM_RETURN, 2, 3});
  auto vm = text("HVM1");
  vm.insert(vm.end(), {1, 255, 0, 0, 1, 2, 4, 0, 2, 0, 2, 8, 8, 8, 8, 8, 8, 8, 8});
  le(vm, body.size(), 4); vm.insert(vm.end(), body.begin(), body.end());
  const auto port = [](unsigned offset) {
    return R"({"basis":["4294966769","17"],"ncomp":2,"offset":")" + std::to_string(offset) +
           R"(","padded":0,"scale_bits":"3ff0000000000000"})";
  };
  for (bool repeat : {false, true}) {
    auto plan = text(R"({"feature_bits":"4","host_buffer_sites":[)"
      R"({"basis":["4294966769","17"],"degree":2,"dst":"88","dst_padded":0,"import":"ext_copy","ncomp":2,"src":"8","src_padded":0,"version":2},)"
      R"({"degree":2,"import":"bench_butterfly","inputs":[)" + port(88) + "," + port(repeat ? 88 : 48) +
      R"(],"outputs":[)" + port(128) + "," + port(168) + R"(],"params":"7b226f70223a226266227d","version":3},)"
      R"({"degree":2,"import":"example_observe","inputs":[)" + port(128) + "," + port(168) + "," + port(128) +
      R"(],"outputs":[{"basis":["17"],"ncomp":3,"offset":"208","padded":0,"scale_bits":"4000000000000000"},)"
      R"({"basis":["4294966769"],"ncomp":1,"offset":"240","padded":1,"scale_bits":"0000000000000001"}],"params":"7b7d","version":3}],)"
      R"("host_imports":[{"entry":"butterfly","image_id":7,"import":"bench_butterfly"}],"imports_id":4,"numerical_status":"Unknown",)"
      R"("residue_format":"canonical_u32_le","resources":{"arena_alignment":64,"arena_bytes":"248","device_kind":"cpu","event_capacity":8,)"
      R"("output_spans":[{"byte_length":"32","offset":"128","rank":0},{"byte_length":"32","offset":"168","rank":0}],)"
      R"("queue_count":1,"staging_chunk_bytes":"0","staging_chunks":0,"target_sm":0,"workspace_bytes":"0"},"version":1,"vm_code_id":3})");
    Bytes index{2, 0, 0, 0}, file;
    must(serialize({section(1, 1, index), section(2, 2, plan), section(3, 3, vm), section(4, 4, im), section(10, 7, elf)}, file));
    uint8_t digest[32];
    must(hefra_bundle_sha256(file.data(), file.size(), digest));
    HefraSessionOptions opts{};
    opts.abi_version = HEFRA_RUNTIME_ABI_VERSION; opts.struct_size = sizeof(opts);
    opts.enabled_features = HEFRA_FEATURE_OPAQUE_CALL_RESEARCH;
    opts.allowlist = allow; opts.allow_count = 5; opts.bundle_sha256 = digest;
    HefraSession *raw{};
    auto open = [&] { return hefra_session_open(file.data(), file.size(), &opts, &raw); };
    check(!setenv("HEFRA_TEST_BUFFER_WRONG_VERSION", "1", 1), "setenv failed");
    check(open().code && !raw, "accepted v2 table for v3 query");
    unsetenv("HEFRA_TEST_BUFFER_WRONG_VERSION");
    must(open());
    Session session(raw, hefra_session_destroy);
    Bytes{}.swap(file); // all port metadata, including short params, must now be session-owned
    int64_t words = 8;
    HefraVmRef *in[2];
    HefraHostBufferView views[2];
    for (int i = 0; i < 2; ++i) {
      in[i] = hefra_vm_alloc_host_view(HEFRA_DTYPE_U32, 1, &words, &views[i]);
      check(in[i], "allocation failed");
    }
    uint32_t x[]{4294966768, 1, 5, 10, 3000000000, 4, 8, 3}, y[]{7, 9, 6, 16, 2000000000, 1, 2, 13};
    for (unsigned pass = 0; pass < 3; ++pass) {
      x[1] += 13;
      std::memcpy(views[0].data, x, sizeof(x)); std::memcpy(views[1].data, y, sizeof(y));
      HefraVmRef *out[2]{};
      HefraHostCallArgs args{nullptr, 0, in, 2, nullptr, 0, out, 2};
      probe = {0, 0, pass == 2};
      auto result = hefra_session_invoke(raw, 0, &args);
      check(probe.unary == 1 && probe.ports == 1, "wrong invocation count");
      if (probe.fail) {
        check(result.code == HEFRA_STATUS_DEVICE_ERROR && !out[0] && !out[1] && stats(session).quarantined,
              "failed multiport call published results");
        continue;
      }
      must(result);
      HefraHostBufferView a{}, b{};
      check(hefra_vm_inspect_host_view(out[0], &a) && hefra_vm_inspect_host_view(out[1], &b), "missing results");
      for (int i = 0; i < 8; ++i) {
        uint64_t q = (i & 2) ? 17 : 4294966769, rhs = repeat ? x[i] : y[i];
        uint64_t sum = static_cast<uint32_t *>(a.data)[i], diff = static_cast<uint32_t *>(b.data)[i];
        check(sum == (x[i] + rhs) % q && diff == (x[i] + q - rhs) % q && (sum + q - diff) % q == 2 * rhs % q,
              "wrong ordered butterfly residues");
      }
      hefra_vm_ref_release(out[0]); hefra_vm_ref_release(out[1]);
    }
    hefra_vm_ref_release(in[0]); hefra_vm_ref_release(in[1]);
  }
  check(!hefra_vm_live_refs(), "leaked multiport refs");
}

void test_many_sites(const Bytes &elf) {
  // The range after the first site must itself exceed v2's 16384 limit.
  constexpr int64_t count = 16386;
  std::vector<Site> sites;
  for (int64_t i = 0; i < count; ++i) {
    // Distinct destination lengths carry expected results 1..count. The addend
    // is the zero word immediately beyond the longest span; queues alternate.
    sites.push_back(advance(0, 8 * (i + 1), 0, 8 * count));
    sites.back().queue = uint32_t(i % 2);
  }
  ScheduledBundle bundle{elf, {single, range}, schedule(sites)};
  bundle.plan.replace(bundle.plan.find("2048"), 4, "262144");
  bundle.wire[4] = 2;
  Bytes rejected;
  check(bundle.encode(rejected).code, "accepted oversized HDS1 v2 schedule");
  bundle.wire[4] = 1;
  Approved a(bundle);
  a.opts.bundle_sha256 = nullptr;
  a.reject("opened HDS1 without trusted digest");
  a.opts.bundle_sha256 = a.digest;
  a.digest[0] ^= 1;
  a.reject("opened HDS1 with wrong trusted digest");
  a.digest[0] ^= 1;
  a.opts.allowlist = nullptr;
  a.opts.allow_count = 0;
  a.reject("linked HDS1 builtins without an allowlist");
  a.opts.allowlist = bundle.vm.allow.data();
  a.opts.allow_count = 1;
  a.reject("linked dispatch_range without allowlist grant");
  a.opts.allow_count = 2;
  auto s = a.open();
  Bytes{}.swap(a.file);
  check(!stats(s).dispatch_submissions, "dry-run submitted a kernel");
  must(invoke(s, 0, {0}));
  must(invoke(s, 1, {1, count - 1})); // advance checks the exact accumulated value in the ELF
  auto st = stats(s);
  check(st.dispatch_submissions == count && st.invocations_completed == 2 && !st.quarantined,
        "incorrect HDS1 range accounting");
  // The final site expects exactly count, not count+1. This negative control also
  // catches a no-op dispatcher that only updates the submission counter.
  check(invoke(s, 0, {count - 1}).code, "replayed final step without detecting wrong result");
  // A range that starts at site 1 on a fresh (zero) accumulator fails on
  // its first kernel. Do not admit any of the remaining sites after failure.
  Approved fresh(bundle);
  s = fresh.open();
  check(invoke(s, 1, {1, count - 1}).code && stats(s).dispatch_submissions == 1,
        "dispatch_range did not stop at the first failed kernel");
}
void test_indexed_sites(const Bytes &elf) {
  // Each advance checks the *new* accumulator against its span length / 8.
  // ABCABC therefore admits C,A,B from zero, not A,B,C or a sorted batch.
  const auto records = schedule({advance(0, 16, 0, 64), advance(0, 24, 0, 64),
                                 advance(0, 8, 0, 64), writer(0, 0)}, baseline, 3);
  constexpr int64_t n = 300000;
  std::vector<uint32_t> ids{0, 1, 2, 0, 1, 2, 3, 3};
  ids.resize(n, 2);
  ids[n - 2] = 0;
  ids.back() = 1; // another C,A,B at the very end
  ScheduledBundle bundle{elf, {single, range, c1, read, {"hal.dispatch_range_async", 4, 0},
                               {"hal.dispatch_async_c1", 4, 0}}, text("HDS1")};
  auto &wire = bundle.wire;
  wire.reserve(32 + records.size() - 24 + 4 * ids.size());
  le(wire, 4, 4);
  le(wire, 0, 4);
  le(wire, n, 4);
  le(wire, baseline, 8);
  le(wire, 4, 4);
  le(wire, records.size() - 24, 4);
  wire.insert(wire.end(), records.begin() + 24, records.end());
  for (auto id : ids) le(wire, id, 4);
  Approved a(bundle);
  HefraVerifiedBundle *v;
  must(hefra_bundle_verify(a.file.data(), a.file.size(), 0, &v));
  auto table = hefra::rt::dispatch_table(*v, 2);
  check(table && table->version == 4 && table->sites.size() == 4 && table->schedule == ids,
        "HDS1 v4 lost or expanded its dictionary");
  hefra_bundle_destroy(v);

  auto reject = [&](unsigned fn, std::initializer_list<int64_t> args, const char *why) {
    auto s = a.open();
    check(invoke(s, fn, args).code == HEFRA_STATUS_VERIFICATION_FAILED && !stats(s).dispatch_submissions, why);
  };
  reject(1, {5, 2}, "submitted prefix before dynamic site in indexed range");
  reject(1, {8, 16385}, "accepted oversized indexed sync range");
  reject(4, {8, 262145, 0, 1}, "accepted oversized indexed async range");
  reject(4, {n - 1, 2, 0, 1}, "indexed range overran schedule");

  auto s = a.open();
  Bytes{}.swap(a.file); // neither descriptors nor indices may borrow the bundle
  auto check_result = [&](uint64_t submissions) {
    int64_t result = -1;
    must(invoke(s, 3, {0, 0}, &result));
    check(result == 3 && stats(s).dispatch_submissions == submissions, "wrong indexed dispatch result/count");
  };
  must(invoke(s, 1, {2, 3}));
  check_result(3);
  must(invoke(s, 2, {7, 1})); // reset to 1, then A,B as individual calls
  must(invoke(s, 0, {3}));
  must(invoke(s, 0, {4}));
  must(invoke(s, 2, {7, 0})); // same descriptor, different dynamic value
  must(invoke(s, 1, {n - 3, 3}));
  must(invoke(s, 5, {6, 0, 0, 1}));
  must(invoke(s, 4, {n - 3, 3, 0, 1}));
  check_result(14);
  check(invoke(s, 2, {7, 3}).code && stats(s).dispatch_submissions == 14,
        "reused descriptor bypassed dynamic length check");
}
void test_site_contracts(const Bytes &elf) {
  // Two distinct sites of ordinal 0: identical native ABI, different spans
  // and different maximum c0 (2 vs 1). Site 2 consumes site 0's result.
  auto first = writer(0, 8), second = writer(16, 4);
  first.bindings[0].bytes_per_constant = 4;
  ScheduledBundle bundle{elf, {single, range, c1, read},
                         schedule({first, second, advance(32, 24, 0, 0)})};
  Approved a(bundle);
  auto s = a.open();
  must(invoke(s, 2, {0, 2}));
  must(invoke(s, 2, {1, 1}));
  must(invoke(s, 0, {2}));
  int64_t offset = 0;
  for (int64_t expected : {2, 3, 1, 2, 3}) {
    int64_t result = -1;
    must(invoke(s, 3, {0, offset}, &result));
    check(result == expected, "incorrect per-site binding or native result");
    offset += 8;
  }
  check(invoke(s, 2, {1, 2}).code, "ignored stricter dynamic minimum at second write_id site");
  auto st = stats(s);
  check(st.quarantined && st.dispatch_submissions == 3 && st.invocations_completed == 8,
        "failed dynamic check submitted work");
  s.reset();
  auto reject_call = [&](unsigned fn, std::initializer_list<int64_t> args, const char *why) {
    auto fresh = a.open(); // an invoke failure quarantines the session
    check(invoke(fresh, fn, args).code, why);
    auto failed = stats(fresh);
    check(failed.quarantined && !failed.invocations_completed && !failed.dispatch_submissions,
          "invalid HDS1 call submitted work");
  };
  reject_call(0, {0}, "dispatch accepted c1 site");
  reject_call(1, {1, 1}, "dispatch_range accepted c1 site");
  reject_call(2, {2, 0}, "dispatch_c1 accepted zero-constant site");
  reject_call(0, {3}, "dispatch accepted out-of-range site");
  reject_call(2, {-1, 0}, "dispatch_c1 accepted negative site");
  reject_call(1, {2, 0}, "dispatch_range accepted empty range");
  reject_call(1, {2, 2}, "dispatch_range ran past the last site");
  reject_call(1, {2, INT64_MAX}, "dispatch_range accepted excessive count");
  reject_call(1, {-1, 1}, "dispatch_range accepted negative start");
}

void replace_field(std::string &json, const std::string &from, const char *to) {
  json.replace(json.find(from), from.size(), to);
}
void test_bad_schedules(const Bytes &elf) {
  const auto wire = schedule({writer(0, 0)});
  ScheduledBundle b{elf, {c1}, wire};
  Bytes file;
  must(b.encode(file));
  for (size_t n = 0; n < wire.size(); ++n) {
    b.wire.assign(wire.begin(), wire.begin() + n);
    check(b.encode(file).code, "accepted truncated HDS1");
  }
  b.wire = wire;
  b.wire.push_back(0);
  check(b.encode(file).code, "accepted trailing HDS1 bytes");
  auto corrupt = [&](size_t offset, uint8_t value, const char *why) {
    b.wire = wire;
    b.wire.at(offset) = value;
    check(b.encode(file).code, why);
  };
  constexpr size_t site = 24, span = site + 56;
  corrupt(0, 'X', "accepted wrong HDS1 magic");
  corrupt(4, 5, "accepted unknown HDS1 version");
  corrupt(8, 1, "accepted HDS1 flags");
  corrupt(12, 0, "accepted empty HDS1");
  corrupt(16, wire[16] ^ 1, "accepted unknown HDS1 CPU profile");
  corrupt(site + 8, 1, "accepted nonzero rank");
  corrupt(site + 12, 2, "accepted queue outside plan");
  corrupt(site + 16, 0, "accepted empty grid");
  corrupt(site + 52, 1, "accepted reserved site bits");
  corrupt(span, 2, "accepted undeclared parameter slot");
  corrupt(span + 4, HEFRA_FORMAT_CANONICAL_U32_LE, "accepted mismatched residue format");
  corrupt(span + 8, 1, "accepted partial element offset");
  corrupt(span + 40, 1, "accepted out-of-range constant index");
  corrupt(span + 44, 1, "accepted reserved binding bits");
  b.wire = schedule({writer(2040, 0)});
  check(b.encode(file).code, "accepted binding past arena end");
  b.wire = wire;
  b.wire[site] = 8;
  auto other_exec = text(image_meta);
  check(b.encode(file, {section(6, 8, other_exec)}).code, "accepted executable not listed by plan");

  b.wire = wire;
  replace_field(b.plan, "\"dispatch_table_id\":10", "\"dispatch_table_id\":4");
  check(b.encode(file).code, "accepted non-RODATA schedule reference");
  b.plan = plan_meta;
  replace_field(b.plan, "},\"version\"", "},\"rodata_id\":10,\"version\"");
  check(b.encode(file).code, "accepted schedule as VM constants");
  b.plan = plan_meta;
  check(b.encode(file, {section(5, 10, wire)}).code, "accepted duplicate RODATA id");
  le(b.index, 12, 4);
  auto other_plan = text(plan_meta);
  check(b.encode(file, {section(2, 12, other_plan)}).code, "accepted schedule shared by two plans");
  std::string vm_only = plan_meta;
  replace_field(vm_only, "\"dispatch_table_id\":10,", "");
  replace_field(vm_only, "},\"version\"", "},\"rodata_id\":10,\"version\"");
  other_plan = text(vm_only);
  check(b.encode(file, {section(2, 12, other_plan)}).code, "accepted another plan's schedule as VM constants");
  b.index.resize(4);
  b.exec = exec_meta;
  replace_field(b.exec, "\"cpu_launch_id\":10", "\"cpu_launch_id\":11");
  auto hcl = image_launch();
  check(b.encode(file, {section(5, 11, hcl)}).code, "accepted HDS1 mixed with valid HCL1");
  b.exec = image_meta;
  replace_field(b.exec, "\"image_id\":7,", "");
  check(b.encode(file).code, "accepted HDS1 without embedded image");
}
void test_native_link(const Bytes &elf) {
  const auto first = writer(0, 0), last = advance(32, 24, 0, 0);
  ScheduledBundle b{elf, {c1}, schedule({first, last})};
  // Only dispatch_c1 is imported. Even the last (zero-constant) site must
  // match the actual export table and pass its dry-run BEFORE open returns.
  Approved(b).open(); // positive control: importing only dispatch_c1 is legal
  auto reject_site = [&](const Site &bad, const char *why) {
    b.wire = schedule({first, bad});
    Approved(b).reject(why);
  };
  auto bad = last;
  bad.ordinal = 2;
  reject_site(bad, "opened HDS1 with invalid native ordinal");
  bad = last;
  bad.name = "absent";
  reject_site(bad, "opened HDS1 with wrong native entry name");
  bad = last;
  bad.constants = 1;
  reject_site(bad, "opened HDS1 with wrong native constant count");
  bad = last;
  bad.bindings[1].offset = 32;
  reject_site(bad, "opened HDS1 with overlapping bindings");
  b.wire = schedule({first, last}, baseline == HEFRA_CPU_BASELINE_X86_64 ? HEFRA_CPU_BASELINE_AARCH64
                                                                        : HEFRA_CPU_BASELINE_X86_64);
  Approved(b).reject("loaded HDS1 targeting a different CPU");
}
void test_mounts_only(const Bytes &elf) {
  ScheduledBundle b{elf, {load, single, read}, schedule({advance(0, 32, 2, 0)})};
  replace_field(b.plan, "\"numerical_status\":\"Unknown\",", "\"numerical_status\":\"Unknown\",\"param_index_id\":9,");
  replace_field(b.plan, "\"staging_chunk_bytes\":\"0\",\"staging_chunks\":0",
                "\"staging_chunk_bytes\":\"8\",\"staging_chunks\":1");
  // Immutable eight-byte little-endian 3, also named by its trusted manifest.
  const uint64_t weight = 3;
  auto param = text(R"({"entries":[{"byte_length":"8","content_id":"35be322d094f9d154a8aba4733b8497f180353bd7ae7b0a15f90b586b549f28b","scope":"raw","slot_bytes":"8","spans":[{"byte_length":"8","dst_byte_offset":"0","src_byte_offset":"0"}]}],"feature_bits":"0","residue_format":"canonical_u64_le","version":1})");
  Bytes manifest;
  must(serialize({section(9, 25, param)}, manifest));
  auto close_file = [](FILE *f) { std::fclose(f); };
  std::unique_ptr<FILE, decltype(close_file)> tmp(std::tmpfile(), close_file);
  check(tmp && std::fwrite(&weight, sizeof(weight), 1, tmp.get()) == 1 && !std::fflush(tmp.get()),
        "cannot create parameter fixture");
  auto path = "/proc/self/fd/" + std::to_string(fileno(tmp.get()));
  HefraSessionMount mount{path.c_str(), 0, HEFRA_FORMAT_RAW_BYTES};
  HefraPlanDeployment d{2, 0, nullptr, 0, {}, manifest.data(), manifest.size(), 25, 1, &mount};
  Approved a(b, {section(9, 9, param)});
  a.reject("opened HDS1 without required mount");
  a.opts.deployments = &d;
  a.opts.deployment_count = 1;

  // Supply an otherwise valid legacy sidecar for this very ELF: a deployment
  // may supply mounts but must not replace (or silently ignore) the schedule.
  Bytes legacy;
  must(encode(image_launch(), elf, legacy));
  HefraVerifiedBundle *v;
  must(hefra_bundle_verify(legacy.data(), legacy.size(), 0, &v));
  std::unique_ptr<HefraVerifiedBundle, decltype(&hefra_bundle_destroy)> keep(v, hefra_bundle_destroy);
  HefraSessionExecutable x;
  must(hefra_bundle_cpu_launch(v, 6, &x, &d.cpu_target_hash));
  d.exec_count = 1;
  d.executables = &x;
  a.reject("accepted external executable override with HDS1 mounts");
  d.exec_count = 0;
  a.reject("accepted non-null external executables with zero count");
  d.executables = nullptr;
  d.cpu_target_hash = 0;
  auto s = a.open();
  tmp.reset(); // session retained its own read handle
  HefraSessionInspection info{};
  must(hefra_session_inspect_full(s.get(), &info));
  check(!info.validation_bytes_read && !info.stats.file_bytes_read && info.stats.slot_bytes == 8,
        "incorrect mounts-only reservation or validation I/O");
  must(invoke(s, 0, {0})); // load the raw parameter into resource 2
  must(invoke(s, 1, {0})); // advance reads the mounted value
  int64_t result = -1;
  must(invoke(s, 2, {0, 0}, &result));
  auto st = stats(s);
  check(result == 4 && st.file_bytes_read == 8 && st.parameter_loads == 1 && st.dispatch_submissions == 1,
        "HDS1 dispatch did not consume mounted parameter");
}
void test_typed_aliases(const Bytes &elf) {
  ScheduledBundle b{elf, {load, read}, schedule({writer(0, 0)})};
  replace_field(b.plan, "\"residue_format\"", "\"param_index_id\":9,\"residue_format\"");
  replace_field(b.plan, "\"staging_chunk_bytes\":\"0\",\"staging_chunks\":0",
                "\"staging_chunk_bytes\":\"8\",\"staging_chunks\":1");
  // 0.5 at scale 2^40 and 0.25 at scale 2^41 have the same nonzero DC coefficient.
  constexpr int64_t coeff = INT64_C(1) << 39;
  const std::string first =
      R"({"byte_length":"8","content_id":"22f23252fcd4f43ed48d75ca5e7323df657fbff031410740d914a01433e7580f",)"
      R"("context_id":"ctx","encoder_convention":"enc","scale_bits":"4270000000000000","scope":"coeff",)"
      R"("slot_bytes":"8","slot_order":"natural","spans":[{"byte_length":"8","dst_byte_offset":"0","src_byte_offset":"0"}]})";
  auto second = first;
  replace_field(second, "4270000000000000", "4280000000000000");
  auto placed = second;
  replace_field(placed, "\"slot_bytes\":\"8\"", "\"slot_bytes\":\"16\"");
  replace_field(placed, "\"dst_byte_offset\":\"0\"", "\"dst_byte_offset\":\"8\"");
  auto index = [](const std::string &entries) {
    return text("{\"entries\":[" + entries + R"(],"feature_bits":"0","residue_format":"canonical_u64_le","version":1})");
  };
  auto plan = index(first + "," + placed);
  auto catalog = index(second + "," + first); // independent order and destination layout
  Bytes manifest;
  must(serialize({section(9, 25, catalog)}, manifest));
  auto close_file = [](FILE *f) { std::fclose(f); };
  std::unique_ptr<FILE, decltype(close_file)> tmp(std::tmpfile(), close_file);
  check(tmp && std::fwrite(&coeff, sizeof(coeff), 1, tmp.get()) == 1 && !std::fflush(tmp.get()),
        "cannot create shared parameter fixture");
  auto path = "/proc/self/fd/" + std::to_string(fileno(tmp.get()));
  HefraSessionMount mounts[]{{path.c_str(), 1, HEFRA_FORMAT_I64_LE}, {path.c_str(), 0, HEFRA_FORMAT_I64_LE}};
  HefraPlanDeployment d{2, 0, nullptr, 0, {}, manifest.data(), manifest.size(), 25, 2, mounts};
  Approved a(b, {section(9, 9, plan)});
  a.opts.deployments = &d;
  a.opts.deployment_count = 1;
  std::swap(mounts[0], mounts[1]);
  a.reject("accepted swapped trusted scales");
  std::swap(mounts[0], mounts[1]);
  mounts[1].manifest_entry = 1;
  HefraSession *invalid;
  check(a.open(&invalid).code == HEFRA_STATUS_VERIFICATION_FAILED && !invalid,
        "did not check the second trusted descriptor against its plan entry");
  mounts[1].manifest_entry = 0;
  mounts[1].binding_format = HEFRA_FORMAT_RAW_BYTES;
  a.reject("accepted wrong binding format for shared content");
  mounts[1].binding_format = HEFRA_FORMAT_I64_LE;
  mounts[1].immutable_path = "/proc/self/fd/-1";
  a.reject("shared content bypassed the second trusted path");
  mounts[1].immutable_path = path.c_str();
  // The two typed views share one source but have independent leases and
  // reversed catalog ordinals. The second destination starts at offset 8.
  struct Leases { int acquired = 0, released = 0; } leases;
  HefraPinnedMount pins[2]{};
  for (uint32_t i = 0; i < 2; ++i)
    pins[i] = {2, 1-i, &coeff, sizeof(coeff), &leases,
               [](void *o) { ++static_cast<Leases *>(o)->acquired; },
               [](void *o) { ++static_cast<Leases *>(o)->released; }};
  auto open = [&](const HefraPinnedMount *p, uint32_t n, HefraSession **out) {
    return hefra_session_open_with_pinned(a.file.data(), a.file.size(), &a.opts, p, n, out);
  };
  auto reject = [&](const HefraPinnedMount *p, uint32_t n) {
    check(open(p, n, &invalid).code && !invalid && leases.acquired == leases.released,
          "accepted invalid memory mount or leaked a lease");
  };
  reject(nullptr, 1);
  reject(pins, UINT32_MAX); // surplus count must fail before indexing
  reject(pins, 1); // ambiguous path + memory
  mounts[1].immutable_path = nullptr;
  a.reject("file-only open accepted missing path");
  auto bad = pins[0];
  bad.plan_id = 99;
  reject(&bad, 1);
  bad = pins[0]; bad.mount_index = 2;
  reject(&bad, 1);
  bad = pins[0]; bad.byte_length--;
  reject(&bad, 1);
  bad = pins[0]; bad.release = nullptr;
  reject(&bad, 1);
  bad = pins[0]; bad.retain = nullptr;
  reject(&bad, 1);
  bad = pins[0]; bad.data = nullptr;
  reject(&bad, 1);
  bad = pins[0]; bad.data = reinterpret_cast<const void *>(UINTPTR_MAX - 2);
  reject(&bad, 1);
  HefraPinnedMount dup[]{pins[0], pins[0]};
  reject(dup, 2);
  mounts[0].immutable_path = nullptr;
  mounts[1].manifest_entry = 1;
  reject(pins, 2); // after acquiring the first lease
  mounts[1].manifest_entry = 0;
  mounts[1].binding_format = HEFRA_FORMAT_RAW_BYTES;
  reject(pins, 2); // after acquiring both
  mounts[1].binding_format = HEFRA_FORMAT_I64_LE;
  check(leases.acquired == 3, "unexpected partial open leases");
  for (unsigned n : {2u, 1u}) {
    if (n == 1) mounts[0].immutable_path = path.c_str();
    HefraSession *raw = nullptr;
    must(open(pins, n, &raw));
    Session pinned(raw, hefra_session_destroy);
    check(leases.acquired - leases.released == int(n), "wrong live lease count");
    for (int64_t i : {0, 1, 1, 0}) {
      must(invoke(pinned, 0, {i}));
      int64_t value = 0;
      must(invoke(pinned, 1, {2+i, 8*i}, &value));
      check(value == coeff, "wrong pinned coefficient or span");
    }
    auto snapshot = stats(pinned);
    check(snapshot.file_bytes_read == (2-n)*16 && snapshot.staging_bytes == (2-n)*8 &&
          snapshot.parameter_loads == 4, "wrong mixed transfer accounting");
    must(hefra_session_close(raw));
    check(leases.acquired == leases.released, "leaked pinned leases on close");
  }
  mounts[1].immutable_path = path.c_str();
  auto s = a.open();
  unsigned handles = 0;
  for (const auto &fd : std::filesystem::directory_iterator("/proc/self/fd")) {
    std::error_code ec;
    if (std::filesystem::equivalent(fd.path(), path, ec)) ++handles;
  }
  check(handles == 2, "expected one fixture fd and one shared read-only fd");
  tmp.reset();
  HefraSessionInspection info{};
  must(hefra_session_inspect_full(s.get(), &info));
  check(!info.validation_bytes_read && !info.stats.file_bytes_read && info.stats.slot_bytes == 24,
        "shared mount read payload or used catalog slot layout");
  for (int64_t i : {0, 1}) {
    must(invoke(s, 0, {i}));
    int64_t result = -1;
    must(invoke(s, 1, {2 + i, 8 * i}, &result));
    check(result == coeff, "incorrect shared coefficient or destination span");
  }
  auto st = stats(s);
  check(st.file_bytes_read == 16 && st.parameter_loads == 2, "wrong shared transfer accounting");
}
// No GPU, driver or native code needed to check the packed HCK1 reader.
void test_hck1() {
  Bytes wire = text("HCK1");
  for (unsigned field : {1, 0, 80, 0, 1, 2, 1, 32, 1, 1, 16, 1, 0}) le(wire, field, 4);
  wire.insert(wire.end(), {0, 1, HEFRA_FORMAT_CANONICAL_U64_LE, HEFRA_FORMAT_CANONICAL_U64_LE});
  le(wire, 8, 4); le(wire, 8, 4); le(wire, 0, 2); le(wire, 1, 2);
  entry(wire, "add");
  auto x = text(R"({"cuda_meta_id":11,"feature_bits":"0","image_id":7,"residue_format":"canonical_u64_le","version":1})");
  Bytes cubin{1}, file;
  auto encode = [&](const Bytes &w, Sections extra = {}) {
    extra.insert(extra.end(), {section(6, 6, x), section(5, 11, w), section(8, 7, cubin)});
    return serialize(extra, file);
  };
  must(encode(wire));
  HefraVerifiedBundle *verified;
  must(hefra_bundle_verify(file.data(), file.size(), 0, &verified));
  auto table = hefra::rt::cuda_meta_table(*verified, 6);
  check(table && table->kernels.size() == 1, "missing decoded HCK1");
  const auto &k = table->kernels[0];
  check(!std::strcmp(k.entry_name, "add") && k.struct_size == sizeof(k) && k.target_sm == 80 &&
        k.max_dynamic_shared_bytes == 16 && k.binding_min_align[1] == 8 && k.in_place_pairs[0][1] == 1,
        "incorrect HCK1 record");
  hefra_bundle_destroy(verified);
  for (size_t n = 0; n < wire.size(); ++n)
    check(encode(Bytes(wire.begin(), wire.begin() + n)).code, "accepted truncated HCK1");
  auto corrupt = [&](size_t offset, uint8_t value) {
    auto bad = wire;
    bad.at(offset) = value;
    check(encode(bad).code, "accepted malformed HCK1 field");
  };
  corrupt(4, 2);   // version
  corrupt(8, 1);   // flags
  corrupt(12, 0);  // target_sm
  corrupt(20, 0);  // kernel_count
  corrupt(28, 65); // constant_count
  corrupt(32, 0);  // partially fixed block
  corrupt(52, 1);  // reserved
  corrupt(56, 2);  // access
  corrupt(58, HEFRA_FORMAT_CANONICAL_U32_LE); // incompatible residue
  corrupt(60, 3);  // min_align
  corrupt(68, 1);  // pair starts at RW operand
  corrupt(70, 2);  // pair out of range
  corrupt(73, '.'); // name
  auto bad = wire;
  bad[48] = 2;
  bad.insert(bad.begin() + 72, {0, 0, 1, 0});
  check(encode(bad).code, "accepted duplicate HCK1 pair");
  bad = wire;
  bad.push_back(0);
  check(encode(bad).code, "accepted HCK1 trailing bytes");
  check(encode(wire, {section(6, 12, x)}).code, "HCK1 shared between two EXEC_META records");
  auto plan = text(R"({"feature_bits":"0","numerical_status":"Unknown","residue_format":"canonical_u64_le","rodata_id":11,"version":1})");
  check(encode(wire, {section(2, 12, plan)}).code, "HCK1 shared with VM constants");
}
void test_persistent(const Bytes &elf) {
  auto write = writer(0, 0);
  write.flags = HEFRA_SITE_FLAG_INIT_ONLY;
  write.bindings[0].resource = HEFRA_RESOURCE_PERSISTENT;
  auto consume = advance(0, 32, HEFRA_RESOURCE_PERSISTENT, 8); // add 1 + (2 + workgroup id 1)
  auto init_step = advance(0, 32, 0, 64);
  init_step.flags = HEFRA_SITE_FLAG_INIT_ONLY;
  Bytes init{HEFRA_VM_CONST, 0};
  le(init, 0, 8);
  init.insert(init.end(), {HEFRA_VM_CONST, 1});
  le(init, 2, 8);
  init.insert(init.end(), {HEFRA_VM_CALL_IMPORT, 0, 0, 1, HEFRA_VM_RETURN});
  ScheduledBundle b{elf, Program({c1, range, read, {"hal.fill", 4, 0}}, init, 2),
                    schedule({write, consume, init_step}, baseline, 2)};
  replace_field(b.plan, "\"queue_count\"", "\"persistent_bytes\":\"16\",\"queue_count\"");
  Approved a(b);
  auto s = a.open();
  check(stats(s).dispatch_submissions == 1 && stats(s).live_allocations == 2, "initializer/reservation missing");
  must(invoke(s, 1, {1, 1}));
  int64_t value = -1;
  must(invoke(s, 2, {0, 0}, &value));
  check(value == 4, "inference failed to consume persistent data");
  check(invoke(s, 0, {0, 2}).code && stats(s).dispatch_submissions == 2, "invoked init_only site");
  must(hefra_session_close(s.get()));
  check(!stats(s).live_allocations, "persistent root leaked");
  s = a.open();
  check(invoke(s, 1, {1, 2}).code && stats(s).dispatch_submissions == 1, "submitted range with init_only tail");
  s = a.open();
  check(invoke(s, 3, {HEFRA_RESOURCE_PERSISTENT, 0, 8, 0}).code, "hal.fill wrote persistent root");
  write.flags = 0;
  b.wire = schedule({write}, baseline, 2);
  Approved(b).reject("opened site writing persistent without init_only");
  write.flags = 2;
  b.wire = schedule({write}, baseline, 2);
  Bytes unused;
  check(b.encode(unused).code, "accepted unknown v2 site flags");
}

void test_physical_slots(const Bytes &elf) {
  constexpr Builtin load_slot{"param.load_slot", 2, 0};
  ScheduledBundle b{elf, {load, single, read, load_slot},
                    schedule({advance(0, 32, 2, 0), advance(0, 80, 2, 0)}, baseline, 2)};
  replace_field(b.plan, "\"residue_format\"", "\"param_index_id\":9,\"residue_format\"");
  replace_field(b.plan, "\"staging_chunk_bytes\":\"0\",\"staging_chunks\":0",
                "\"slot_bytes\":[\"9\"],\"staging_chunk_bytes\":\"8\",\"staging_chunks\":1");
  // A 9-byte physical slot can hold either 8-byte typed prefix. The host
  // mount remains typed; the scheduled consumer takes a raw subspan.
  const uint64_t values[]{3, 5};
  auto close_file = [](FILE *f) { std::fclose(f); };
  using Temp = std::unique_ptr<FILE, decltype(close_file)>;
  Temp f[]{Temp(std::tmpfile(), close_file), Temp(std::tmpfile(), close_file)};
  std::string paths[2], entries;
  HefraSessionMount mounts[2];
  for (unsigned i = 0; i < 2; ++i) {
    check(f[i] && std::fwrite(values + i, 8, 1, f[i].get()) == 1 && !std::fflush(f[i].get()), "slot fixture I/O");
    paths[i] = "/proc/self/fd/" + std::to_string(fileno(f[i].get()));
    mounts[i] = {paths[i].c_str(), i, HEFRA_FORMAT_F64_LE};
    uint8_t digest[32];
    must(hefra_bundle_sha256(reinterpret_cast<const uint8_t *>(values + i), 8, digest));
    std::string hex;
    for (auto x : digest) { char byte[3]; std::snprintf(byte, sizeof(byte), "%02x", x); hex += byte; }
    if (i) entries += ',';
    entries += R"({"byte_length":"8","content_id":")" + hex +
        R"(","dtype":"f64_le","scope":"raw","shape":["1"],"slot_bytes":"8","spans":[{"byte_length":"8","dst_byte_offset":"0","src_byte_offset":"0"}]})";
  }
  auto param = text("{\"entries\":[" + entries + R"(],"feature_bits":"0","residue_format":"canonical_u64_le","version":1})");
  Bytes manifest;
  must(serialize({section(9, 25, param)}, manifest));
  HefraPlanDeployment d{2, 0, nullptr, 0, {}, manifest.data(), manifest.size(), 25, 2, mounts};
  Approved a(b, {section(9, 9, param)});
  a.opts.deployments = &d;
  a.opts.deployment_count = 1;
  --a.opts.allow_count;
  a.reject("param.load_slot linked without grant");
  ++a.opts.allow_count;
  auto s = a.open();
  must(invoke(s, 0, {0})); // legacy alias selects physical slot 0
  must(invoke(s, 1, {0}));
  must(invoke(s, 3, {1, 0}));
  must(invoke(s, 1, {1}));
  int64_t result = -1;
  must(invoke(s, 2, {0, 0}, &result));
  check(result == 10 && stats(s).slot_bytes == 9 && stats(s).parameter_loads == 2, "incorrect physical slot reuse");
  check(invoke(s, 0, {1}).code, "param.load(1) used non-existent slot 1");
  s = a.open();
  check(invoke(s, 3, {0, -1}).code, "accepted negative physical slot");
  replace_field(b.plan, "[\"9\"]", "[\"9\",\"7\"]");
  Approved two_slots(b, {section(9, 9, param)});
  two_slots.opts.deployments = &d;
  two_slots.opts.deployment_count = 1;
  s = two_slots.open();
  check(invoke(s, 3, {0, 1}).code && !stats(s).file_bytes_read, "loaded into undersized selected slot");
  replace_field(b.plan, "[\"9\",\"7\"]", "[\"7\"]");
  Bytes file;
  check(b.encode(file, {section(9, 9, param)}).code, "parameter exceeds all physical slots");
}
} // namespace
int main(int argc, char **argv) {
  try {
    check(argc == 2, "expected path to CPU ELF fixture");
    std::ifstream f(argv[1], std::ios::binary);
    check(f.good(), "cannot read CPU ELF fixture");
    Bytes elf{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
    test_hcl1(elf);
    test_buffer_ports(elf);
    test_hck1();
    test_many_sites(elf);
    test_indexed_sites(elf);
    test_site_contracts(elf);
    test_bad_schedules(elf);
    test_native_link(elf);
    test_mounts_only(elf);
    test_typed_aliases(elf);
    test_persistent(elf);
    test_physical_slots(elf);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
