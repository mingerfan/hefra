// Trusted test producer and consumer of HDS1 v2 and v4 bundles. No host-side
// executable sidecar, nvcc invocation, or source-tree lookup at session open.
#include "hefra_rt/bundle.h"
#include "hefra_rt/vm.h"
#include <cuda.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

extern "C" uint64_t hefra_test_cuda_graph_launches(HefraSession *);

namespace {
using Bytes = std::vector<uint8_t>;
using Words = std::vector<uint32_t>;
using Digest = std::array<uint8_t, 32>;
constexpr uint32_t count = 64, block = 32, nbytes = count * 8, seed = 17;
constexpr uint32_t word_format = HEFRA_FORMAT_CANONICAL_U64_LE;
constexpr const char *kernel_names[]{"hefra_test_init_persistent", "hefra_test_add_persistent_and_param", "hefra_test_copy_result"};
constexpr const char *grants[]{"hal.dispatch_c2", "hal.dispatch_c1", "param.load_slot", "hal.dispatch_range", "hal.fill", "hal.read_i64"};
void check(bool ok, const char *msg) { if (!ok) throw std::runtime_error(msg); }
void must(HefraStatus st) { check(!st.code, st.message); }
void cuda_ok(CUresult r) {
  if (r == CUDA_SUCCESS) return;
  const char *s = nullptr;
  cuGetErrorName(r, &s);
  throw std::runtime_error(s ? s : "CUDA probe failed");
}
Bytes text(const std::string &s) { return {s.begin(), s.end()}; }
void le(Bytes &b, uint64_t n, unsigned width) {
  for (unsigned i = 0; i < width; ++i) b.push_back(uint8_t(n >> (8*i)));
}
void fields(Bytes &b, const Words &ws) { for (auto w : ws) le(b, w, 4); }
void name(Bytes &b, const char *s) {
  b.push_back(uint8_t(std::strlen(s)));
  b.insert(b.end(), s, s + std::strlen(s));
}
Digest sha(const Bytes &data) {
  Digest digest;
  must(hefra_bundle_sha256(data.data(), data.size(), digest.data()));
  return digest;
}
Bytes read_image(const char *path) {
  std::ifstream f(path, std::ios::binary);
  check(f.good(), "cannot read compiled CUBIN fixture");
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}
using Sections = std::vector<HefraBundleSection>;
HefraBundleSection section(uint32_t kind, uint32_t id, const Bytes &bytes) {
  return {kind, id, 8, bytes.data(), bytes.size()};
}
Bytes encode(const Sections &sections) {
  uint8_t *ptr;
  size_t size;
  must(hefra_bundle_serialize(sections.data(), uint32_t(sections.size()), &ptr, &size));
  std::unique_ptr<uint8_t, decltype(&hefra_bundle_free)> storage(ptr, hefra_bundle_free);
  return {ptr, ptr + size};
}
Bytes hck1(uint32_t sm, bool extra_copy_arg) {
  auto b = text("HCK1");
  fields(b, {1, 0, sm, 0, 3});
  auto kernel = [&](uint32_t ordinal, unsigned constants, Bytes access) {
    fields(b, {uint32_t(access.size()), constants, block, 1, 1, 0, 0, 0});
    b.insert(b.end(), access.begin(), access.end());
    b.insert(b.end(), access.size(), word_format);
    fields(b, Words(access.size(), 8));
    name(b, kernel_names[ordinal]);
  };
  kernel(0, 2, {1});
  kernel(1, 1, {0, 0, 0, 1});
  kernel(2, extra_copy_arg ? 1 : 0, {0, 1});
  return b;
}
void site(Bytes &b, uint32_t k, uint32_t queue, uint32_t constants, uint32_t flags,
          std::initializer_list<std::pair<uint32_t, uint32_t>> bindings) {
  fields(b, {6, k, 0, queue, count/block, 1, 1, block, 1, 1, 0, constants, uint32_t(bindings.size()), flags});
  for (auto [resource, offset] : bindings) {
    fields(b, {resource, word_format});
    le(b, offset, 8); le(b, nbytes, 8);
    le(b, constants ? 0 : nbytes, 8); le(b, constants ? 8 : 0, 8);
    fields(b, {0, 0});
  }
  name(b, kernel_names[k]);
}
Bytes hds2(bool init_only, bool extra_copy_arg) {
  auto b = text("HDS1");
  fields(b, {2, 0, 3});
  le(b, 0, 8); // CUDA has no CPU profile
  site(b, 0, 0, 2, init_only ? HEFRA_SITE_FLAG_INIT_ONLY : 0, {{HEFRA_RESOURCE_PERSISTENT, 0}});
  site(b, 1, 1, 1, 0, {{0, 0}, {HEFRA_RESOURCE_PERSISTENT, 0}, {2, 0}, {0, nbytes}});
  site(b, 2, 0, extra_copy_arg ? 1 : 0, 0, {{0, nbytes}, {0, 0}});
  return b;
}
Bytes imports() {
  auto b = text("HIM1");
  b.push_back(6);
  const uint8_t args[]{3, 2, 2, 2, 4, 2};
  for (unsigned i = 0; i != 6; ++i) {
    name(b, grants[i]);
    b.insert(b.end(), {args[i], 0, uint8_t(i == 5), 0});
  }
  return b;
}
void constant(Bytes &body, uint8_t reg, uint64_t value) {
  body.insert(body.end(), {HEFRA_VM_CONST, reg}); le(body, value, 8);
}
Bytes program() {
  Bytes init;
  constant(init, 0, 0); constant(init, 1, count); constant(init, 2, seed);
  init.insert(init.end(), {HEFRA_VM_CALL_IMPORT, 0, 0, 1, 2, HEFRA_VM_RETURN});
  Bytes run;
  constant(run, 0, 0); constant(run, 1, 1); constant(run, 2, 2);
  constant(run, 3, nbytes); constant(run, 4, 3); constant(run, 5, count);
  // fill input with 3; load(0,0), add; range(copy); load(1,0), add.
  run.insert(run.end(), {HEFRA_VM_CALL_IMPORT, 4, 0, 0, 3, 4,
                         HEFRA_VM_CALL_IMPORT, 2, 0, 0, HEFRA_VM_CALL_IMPORT, 1, 1, 5,
                         HEFRA_VM_CALL_IMPORT, 3, 2, 1,
                         HEFRA_VM_CALL_IMPORT, 2, 1, 0, HEFRA_VM_CALL_IMPORT, 1, 1, 5,
                         HEFRA_VM_RETURN});
  Bytes read{HEFRA_VM_CALL_IMPORT, 5, 0, 1, 2, HEFRA_VM_RETURN, 2};
  Bytes dispatch{HEFRA_VM_CALL_IMPORT, 0, 0, 1, 2, HEFRA_VM_RETURN};
  Bytes b = text("HVM1"), bodies;
  b.insert(b.end(), {4, 0, 0, 0});
  auto func = [&](uint8_t pub, uint8_t regs, uint8_t args, uint8_t rets, const Bytes &body) {
    b.insert(b.end(), {pub, regs, 0, args, 0, rets, 0});
    le(b, body.size(), 4);
    bodies.insert(bodies.end(), body.begin(), body.end());
  };
  func(0, 3, 0, 0, init); func(1, 6, 0, 0, run); func(1, 3, 2, 1, read); func(1, 3, 3, 0, dispatch);
  b.insert(b.end(), bodies.begin(), bodies.end());
  return b;
}
uint64_t weight(uint32_t ordinal, uint32_t i) { return ordinal ? 23 + i*i : 13 + 2*i; }
struct CloseFile { void operator()(FILE *f) const { std::fclose(f); } };
struct Mounts {
  std::unique_ptr<FILE, CloseFile> files[2];
  std::string paths[2];
  HefraSessionMount mounts[2];
  Bytes param, manifest;
  Mounts() {
    std::string entries;
    for (uint32_t j = 0; j < 2; ++j) {
      Bytes payload;
      for (unsigned i = 0; i != count; ++i) le(payload, weight(j, i), 8);
      files[j].reset(std::tmpfile());
      auto *f = files[j].get();
      check(f && std::fwrite(payload.data(), nbytes, 1, f) == 1 && !std::fflush(f), "temporary parameter file");
      paths[j] = "/proc/self/fd/" + std::to_string(fileno(f));
      mounts[j] = {paths[j].c_str(), j, HEFRA_FORMAT_RAW_BYTES};
      std::string hex;
      for (auto x : sha(payload)) { char byte[3]; std::snprintf(byte, sizeof(byte), "%02x", unsigned(x)); hex += byte; }
      std::string n = '"' + std::to_string(nbytes) + '"';
      if (j) entries += ',';
      entries += "{\"byte_length\":" + n + ",\"content_id\":\"" + hex + "\",\"scope\":\"raw\",\"slot_bytes\":" + n +
          ",\"spans\":[{\"byte_length\":" + n + ",\"dst_byte_offset\":\"0\",\"src_byte_offset\":\"0\"}]}";
    }
    param = text("{\"entries\":[" + entries + R"(],"feature_bits":"0","residue_format":"canonical_u64_le","version":1})");
    manifest = encode({section(9, 9, param)});
  }
};
Bytes bundle(const Bytes &image, uint32_t sm, const Bytes &param, bool init_only = true, bool extra_copy_arg = false) {
  Bytes index{2, 0, 0, 0}, code = program(), im = imports(), hck = hck1(sm, extra_copy_arg), hds = hds2(init_only, extra_copy_arg);
  auto x = text(R"({"cuda_meta_id":11,"feature_bits":"0","image_id":7,"residue_format":"canonical_u64_le","version":1})");
  auto p = text(R"({"dispatch_table_id":10,"exec_meta_ids":[6],"feature_bits":"0","imports_id":4,"numerical_status":"Unknown","param_index_id":9,"residue_format":"canonical_u64_le","resources":{"arena_alignment":64,"arena_bytes":")" +
                std::to_string(2*nbytes) + R"(","device_kind":"cuda","event_capacity":16,"persistent_bytes":")" +
                std::to_string(nbytes) + R"(","queue_count":2,"slot_bytes":[")" + std::to_string(nbytes) +
                R"("],"staging_chunk_bytes":"256","staging_chunks":2,"target_sm":)" + std::to_string(sm) +
                R"(,"workspace_bytes":"0"},"version":1,"vm_code_id":3})");
  return encode({section(1,1,index), section(2,2,p), section(3,3,code), section(4,4,im), section(5,10,hds),
                 section(5,11,hck), section(6,6,x), section(8,7,image), section(9,9,param)});
}
// Same shape as the resident export: initializer-only slot load, asynchronous
// upload on queue 1, one indexed range on queue 0, then a dependent download.
// The add/copy recurrence detects stale inputs, omissions and duplicate chunks.
constexpr const char *graph_grants[]{"hal.dispatch_c2", "param.load_slot_async_on", "hal.upload_rank",
                                    "hal.dispatch_range_async", "hal.download_like_rank"};
Bytes graph_bundle(const Bytes &image, uint32_t sm, const Bytes &param, uint32_t steps, bool streaming) {
  Bytes records;
  site(records, 0, 0, 2, HEFRA_SITE_FLAG_INIT_ONLY, {{HEFRA_RESOURCE_PERSISTENT, 0}});
  site(records, 1, 0, 1, HEFRA_SITE_FLAG_STATIC_CONSTANTS, {{0, 0}, {HEFRA_RESOURCE_PERSISTENT, 0}, {2, 0}, {1, 0}});
  le(records, count, 8);
  if (steps > 1) site(records, 2, 0, 0, 0, {{1, 0}, {0, 0}});
  auto hds = text("HDS1");
  fields(hds, {4, 0, steps + 1, 0, 0, steps > 1 ? 3u : 2u, uint32_t(records.size())});
  hds.insert(hds.end(), records.begin(), records.end());
  le(hds, 0, 4);
  for (uint32_t i = 0; i < steps; ++i) le(hds, 1 + i % 2, 4);
  auto im = text("HIM1");
  im.push_back(std::size(graph_grants));
  auto view = [&] { im.insert(im.end(), {HEFRA_DTYPE_U64, 1}); le(im, count, 8); };
  name(im, graph_grants[0]); im.insert(im.end(), {3, 0, 0, 0});
  name(im, graph_grants[1]); im.insert(im.end(), {6, 0, 0, 0});
  name(im, graph_grants[2]); im.insert(im.end(), {5, 1, 0, 0, 8}); view();
  name(im, graph_grants[3]); im.insert(im.end(), {4, 0, 0, 0});
  name(im, graph_grants[4]); im.insert(im.end(), {4, 1, 0, 1, 8, 8}); view(); view();
  Bytes init, run;
  constant(init, 0, 0); constant(init, 1, 1); constant(init, 2, count); constant(init, 3, seed);
  init.insert(init.end(), {HEFRA_VM_CALL_IMPORT, 0, 0, 2, 3, HEFRA_VM_CALL_IMPORT, 1, 0, 0, 0, 1, 0, 1,
                           HEFRA_VM_RETURN});
  constant(run, 0, 0); constant(run, 1, 1); constant(run, 2, steps);
  run.insert(run.end(), {HEFRA_VM_CALL_IMPORT, 2, 0, 0, 0, 0, 1, 0});
  if (streaming) run.insert(run.end(), {HEFRA_VM_CALL_IMPORT, 1, 0, 1, 0, 1, 1, 1});
  run.insert(run.end(), {HEFRA_VM_CALL_IMPORT, 3, 1, 2, 1, 1,
                         HEFRA_VM_CALL_IMPORT, 4, 0, uint8_t(steps % 2), 0, 1, 0, 1, HEFRA_VM_RETURN, 1});
  auto vm = text("HVM1");
  vm.insert(vm.end(), {2, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0}); le(vm, init.size(), 4);
  vm.insert(vm.end(), {1, 3, 2, 0, 1, 0, 1, 8, 8, 8, 8}); le(vm, run.size(), 4);
  vm.insert(vm.end(), init.begin(), init.end()); vm.insert(vm.end(), run.begin(), run.end());
  Bytes index{2, 0, 0, 0}, hck = hck1(sm, false);
  auto x = text(R"({"cuda_meta_id":11,"feature_bits":"0","image_id":7,"residue_format":"canonical_u64_le","version":1})");
  auto n = std::to_string(nbytes);
  auto p = text(R"({"dispatch_table_id":10,"exec_meta_ids":[6],"feature_bits":"0","imports_id":4,"numerical_status":"Unknown","param_index_id":9,"residue_format":"canonical_u64_le","resources":{"arena_alignment":64,"arena_bytes":")" + n +
                R"(","device_kind":"cuda","event_capacity":8,"persistent_bytes":")" + n +
                R"(","queue_count":2,"slot_bytes":[")" + n + R"("],"staging_chunk_bytes":"256","staging_chunks":2,"target_sm":)" +
                std::to_string(sm) + R"(,"workspace_bytes":")" + n + R"("},"version":1,"vm_code_id":3})");
  return encode({section(1,1,index), section(2,2,p), section(3,3,vm), section(4,4,im), section(5,10,hds),
                 section(5,11,hck), section(6,6,x), section(8,7,image), section(9,9,param)});
}
void test_graph(const Bytes &image, uint32_t sm, const CUuuid &uuid, uint32_t steps, bool streaming = false) {
  Mounts m;
  HefraPlanDeployment d{2, 0, nullptr, 0, {}, m.manifest.data(), m.manifest.size(), 9, 2, m.mounts};
  std::memcpy(d.cuda_uuid, uuid.bytes, 16);
  auto file = graph_bundle(image, sm, m.param, steps, streaming);
  auto digest = sha(file);
  HefraSessionOptions opts{};
  opts.abi_version = HEFRA_RUNTIME_ABI_VERSION;
  opts.struct_size = sizeof(opts);
  opts.allowlist = graph_grants;
  opts.allow_count = std::size(graph_grants);
  opts.bundle_sha256 = digest.data();
  opts.deployment_count = 1;
  opts.deployments = &d;
  if (steps < 8192) check(!setenv("HEFRA_CUDA_GRAPH_CHUNK", "2", 1), "setenv");
  else unsetenv("HEFRA_CUDA_GRAPH_CHUNK");
  HefraSession *s;
  must(hefra_session_open(file.data(), file.size(), &opts, &s));
  std::unique_ptr<HefraSession, decltype(&hefra_session_destroy)> session(s, hefra_session_destroy);
  Bytes{}.swap(file);
  HefraSessionInspection info{};
  uint64_t launches = 0;
  const uint32_t chunk = steps < 8192 ? 2 : 8192;
  const char *modes[]{"auto", "auto", "on", "off", "on", "on"};
  for (uint32_t pass = 0; pass < std::size(modes); ++pass) {
    check(!setenv("HEFRA_CUDA_GRAPH", modes[pass], 1) && !setenv("HEFRA_TRACE_GPU", pass == 4 ? "1" : "0", 1), "setenv");
    HefraHostBufferView input{}, output{};
    int64_t extent = count;
    auto *in = hefra_vm_alloc_host_view(HEFRA_DTYPE_U64, 1, &extent, &input);
    check(in, "input allocation");
    for (unsigned i = 0; i < count; ++i) static_cast<uint64_t *>(input.data)[i] = 31 * pass + i;
    HefraVmRef *out = nullptr;
    HefraHostCallArgs args{nullptr, 0, &in, 1, nullptr, 0, &out, 1};
    must(hefra_session_invoke(s, 1, &args));
    hefra_vm_ref_release(in);
    check(hefra_vm_inspect_host_view(out, &output) && output.byte_length == nbytes, "missing graph result");
    for (unsigned i = 0; i < count; ++i) {
      auto expected = 31 * pass + i + ((steps + 1) / 2) * (seed + 7*i + weight(streaming, i));
      check(static_cast<uint64_t *>(output.data)[i] == expected, "wrong graph result or duplicate execution");
    }
    hefra_vm_ref_release(out);
    if (!streaming && steps >= 2 && pass && pass != 3 && pass != 4) launches += (steps + chunk - 1) / chunk;
    check(hefra_test_cuda_graph_launches(s) == launches, "unexpected graph capture, replay or fallback");
    const auto before = info.invocation_wall_ns;
    must(hefra_session_inspect_full(s, &info));
    check(info.stats.dispatch_submissions == 1 + steps * (pass + 1) && info.stats.invocations_completed == pass + 1 &&
          info.stats.parameter_loads == 1 + streaming * (pass + 1) && info.stats.free_events == 8 &&
          info.current_vram_bytes == 4*nbytes && !info.stats.quarantined, "incorrect graph accounting");
    if (steps >= 8192) {
      std::printf("%u sites pass %u: %.3f ms, %llu cumulative graph launches\n", steps, pass,
                  (info.invocation_wall_ns - before) * 1e-6, static_cast<unsigned long long>(launches));
      std::fflush(stdout);
    }
  }
  unsetenv("HEFRA_CUDA_GRAPH"); unsetenv("HEFRA_CUDA_GRAPH_CHUNK"); unsetenv("HEFRA_TRACE_GPU");
  // Fail a subsequent VM call with a *live* graph cache. The established
  // inspection ABI retains genuine invocation failures even after close.
  const bool fail = steps == 5 && !streaming;
  if (fail) {
    HefraHostCallArgs missing_input{};
    check(hefra_session_invoke(s, 1, &missing_input).code, "accepted invalid invocation");
  }
  must(hefra_session_close(s));
  must(hefra_session_close(s));
  must(hefra_session_inspect_full(s, &info));
  check(!info.stats.live_allocations && !info.current_vram_bytes && info.stats.quarantined == fail &&
        !info.validation_bytes_read, "graph close leaked device storage or changed quarantine state");
}
// Exercise open (not just the serializer) on a malformed but integrity- and
// digest-correct external HDS1. This test writer uses a TOC at byte 64.
void excessive_shared(Bytes &file) {
  HefraVerifiedBundle *v;
  must(hefra_bundle_verify(file.data(), file.size(), 0, &v));
  std::unique_ptr<HefraVerifiedBundle, decltype(&hefra_bundle_destroy)> owner(v, hefra_bundle_destroy);
  uint32_t n = hefra_bundle_count(v);
  for (uint32_t i = 0; i < n; ++i) {
    HefraBundleSection sec;
    must(hefra_bundle_at(v, i, &sec));
    if (sec.id != 10) continue;
    auto *p = file.data() + (sec.data - file.data());
    owner.reset();
    p[24 + 40] = 1; // first site's shared_bytes > HCK1 max_dynamic_shared_bytes=0
    must(hefra_bundle_sha256(p, sec.length, file.data() + 64 + 64*i + 32));
    must(hefra_bundle_sha256(file.data() + 64, 64*n, file.data() + 32));
    return;
  }
  throw std::runtime_error("missing HDS1 fixture");
}
HefraStatus invoke(HefraSession *s, unsigned fn, std::initializer_list<int64_t> args, int64_t *ret = nullptr) {
  HefraHostCallArgs a{args.begin(), uint32_t(args.size()), nullptr, 0, ret, uint32_t(ret != nullptr), nullptr, 0};
  return hefra_session_invoke(s, fn, &a);
}
void test(const Bytes &image, const Bytes &wrong, uint32_t sm, const CUuuid &uuid) {
  Mounts m;
  HefraPlanDeployment d{2, 0, nullptr, 0, {}, m.manifest.data(), m.manifest.size(), 9, 2, m.mounts};
  std::memcpy(d.cuda_uuid, uuid.bytes, 16);
  HefraSessionOptions opts{};
  opts.abi_version = HEFRA_RUNTIME_ABI_VERSION;
  opts.struct_size = sizeof(opts);
  opts.allow_count = std::size(grants);
  opts.allowlist = grants;
  opts.deployment_count = 1;
  opts.deployments = &d;
  auto file = bundle(image, sm, m.param);
  auto digest = sha(file);
  opts.bundle_sha256 = digest.data();
  auto reject = [&](const Bytes &f, const char *why) {
    HefraSession *s;
    auto st = hefra_session_open(f.data(), f.size(), &opts, &s);
    check(st.code && !s, why);
  };
  opts.bundle_sha256 = nullptr;
  reject(file, "accepted missing digest");
  opts.bundle_sha256 = digest.data();
  d.cuda_uuid[0] ^= 1;
  reject(file, "accepted wrong UUID");
  d.cuda_uuid[0] ^= 1;
  file.back() ^= 1;
  reject(file, "accepted tampered bundle");
  file.back() ^= 1;
  HefraSessionExecutable x{};
  d.executables = &x;
  reject(file, "accepted CUDA schedule override");
  d.executables = nullptr;
  auto bad = bundle(image, sm, m.param, false);
  digest = sha(bad);
  reject(bad, "accepted RW persistent without init_only");
  bad = bundle(wrong, sm, m.param); // metadata matches the device, real ELF does not
  digest = sha(bad);
  reject(bad, "accepted wrong-SM CUBIN");
  // HCK1 and HDS1 agree, but this (non-initializer) export does not have
  // the advertised third 64-bit slot. The real CUBIN ABI must reject open.
  bad = bundle(image, sm, m.param, true, true);
  digest = sha(bad);
  reject(bad, "did not verify CUBIN parameter slots at open");
  bad = file;
  excessive_shared(bad);
  digest = sha(bad);
  reject(bad, "accepted excessive shared_bytes");
  digest = sha(file);
  HefraSession *raw;
  // The memory provider owns a primary context independently of the Session.
  // No current context is required of the thread calling open.
  CUdevice dev;
  CUcontext context, popped;
  cuda_ok(cuDeviceGet(&dev, 0));
  cuda_ok(cuDevicePrimaryCtxRetain(&context, dev));
  cuda_ok(cuCtxPushCurrent(context));
  void *data = nullptr;
  cuda_ok(cuMemHostAlloc(&data, 2*nbytes, CU_MEMHOSTALLOC_PORTABLE));
  cuda_ok(cuCtxPopCurrent(&popped));
  int refs = 0;
  HefraPinnedMount pins[2]{};
  for (unsigned j = 0; j < 2; ++j) {
    auto *p = static_cast<uint64_t *>(data) + j*count;
    for (unsigned i = 0; i < count; ++i) p[i] = weight(j, i);
    pins[j] = {2, j, p, nbytes, &refs, [](void *o) { ++*static_cast<int *>(o); },
              [](void *o) { --*static_cast<int *>(o); }};
  }
  auto pageable = pins[0];
  std::array<uint64_t, count> unpinned{};
  pageable.data = unpinned.data();
  m.mounts[0].immutable_path = nullptr;
  check(hefra_session_open_with_pinned(file.data(), file.size(), &opts, &pageable, 1, &raw).code &&
        !raw && !refs, "accepted pageable host allocation");
  for (unsigned n : {1u, 2u}) {
    m.mounts[n-1].immutable_path = nullptr;
    must(hefra_session_open_with_pinned(file.data(), file.size(), &opts, pins, n, &raw));
    std::unique_ptr<HefraSession, decltype(&hefra_session_destroy)> owner(raw, hefra_session_destroy);
    check(refs == int(n), "incorrect pinned source lease count");
    for (unsigned pass = 0; pass < 2; ++pass) {
      must(invoke(raw, 1, {}));
      int64_t value = 0;
      must(invoke(raw, 2, {0, nbytes + 8*17}, &value));
      check(uint64_t(value) == 3 + 2*(seed + 7*17) + weight(0,17) + weight(1,17), "wrong pinned upload");
    }
    HefraSessionInspection snapshot{};
    must(hefra_session_inspect_full(raw, &snapshot));
    check(snapshot.stats.file_bytes_read == (2-n)*2*nbytes && snapshot.stats.parameter_loads == 4 &&
          snapshot.h2d_bytes == 4*nbytes && snapshot.stats.staging_bytes == (2-n)*512 &&
          !snapshot.validation_bytes_read, "wrong CUDA pinned accounting");
    must(hefra_session_close(raw));
    check(!refs, "pinned source lease outlived clean close");
  }
  cuda_ok(cuCtxPushCurrent(context));
  cuda_ok(cuMemFreeHost(data));
  cuda_ok(cuCtxPopCurrent(&popped));
  cuda_ok(cuDevicePrimaryCtxRelease(dev));
  for (unsigned j = 0; j < 2; ++j) m.mounts[j].immutable_path = m.paths[j].c_str();
  must(hefra_session_open(file.data(), file.size(), &opts, &raw));
  std::unique_ptr<HefraSession, decltype(&hefra_session_destroy)> session(raw, hefra_session_destroy);
  Bytes{}.swap(file); // all launch/metadata views must have been retired
  HefraSessionInspection info;
  must(hefra_session_inspect_full(raw, &info));
  check(info.stats.live_allocations == 3 && info.stats.dispatch_submissions == 1 &&
        info.reserved_vram_bytes == 4*nbytes && info.current_vram_bytes == info.reserved_vram_bytes &&
        !info.validation_bytes_read && !info.stats.file_bytes_read, "incorrect initial reservation/initializer");
  must(invoke(raw, 1, {}));
  for (unsigned i = 0; i != count; ++i) {
    int64_t result = -1;
    must(invoke(raw, 2, {0, nbytes + 8*i}, &result));
    check(uint64_t(result) == 3 + 2*(seed + 7*i) + weight(0,i) + weight(1,i), "wrong CUDA result");
  }
  check(invoke(raw, 3, {0, count, seed}).code, "accepted init_only dispatch during invoke");
  must(hefra_session_close(raw));
  must(hefra_session_inspect_full(raw, &info));
  check(info.stats.quarantined && info.stats.dispatch_submissions == 4 && info.stats.parameter_loads == 2 &&
        info.stats.slot_bytes == nbytes && info.stats.file_bytes_read == 2*nbytes && !info.validation_bytes_read &&
        info.reserved_vram_bytes == 4*nbytes && !info.current_vram_bytes && !info.stats.live_allocations,
        "incorrect final counters or live CUDA allocation");
}
} // namespace

int main(int argc, char **argv) {
  try {
    const bool graph = argc == 6 && !std::strcmp(argv[5], "--graph");
    check(argc == 5 || graph, "expected two CUBIN paths and SMs, optionally --graph");
    int devices = 0;
    auto rc = cuInit(0);
    if (rc == CUDA_ERROR_NO_DEVICE) return 77;
    cuda_ok(rc);
    cuda_ok(cuDeviceGetCount(&devices));
    if (!devices) return 77;
    CUdevice dev;
    CUuuid uuid;
    int major, minor;
    cuda_ok(cuDeviceGet(&dev, 0));
    cuda_ok(cuDeviceGetUuid_v2(&uuid, dev));
    cuda_ok(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
    cuda_ok(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
    int sm = major*10 + minor, a = std::stoi(argv[2]), b = std::stoi(argv[4]);
    check(a != b && (sm == a || sm == b), "set HEFRA_TEST_CUDA_ARCH to visible device SM");
    // The default 70/80 pair serves both deployment hosts without a rebuild.
    auto image = read_image(argv[sm == a ? 1 : 3]);
    if (graph) {
      test_graph(image, sm, uuid, 109425);
      test_graph(image, sm, uuid, 5);
      test_graph(image, sm, uuid, 5, true);
      test_graph(image, sm, uuid, 1);
    } else {
      test(image, read_image(argv[sm == a ? 3 : 1]), sm, uuid);
    }
    check(!hefra_vm_live_refs(), "leaked CUDA session refs");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
