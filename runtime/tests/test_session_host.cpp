// Standalone CPU host-only HFR0: no dispatch/SDK checkout/sidecar needed.
#include "hefra_rt/bundle.h"
#include "hefra_rt/vm.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

namespace {
const HefraRefTypeId view = HEFRA_REF_HOST_VIEW;
const HefraHostFnSignature unary{0, 1, &view, 0, 1, &view};
} // namespace

#ifdef HEFRA_TEST_HOST_IMAGE
// Trace even eager dlopen without queries: failed authorization or missing
// HIM1 bindings must reject the candidate before native constructors execute.
__attribute__((constructor)) static void trace_load() {
  if (const char *fd = std::getenv("HEFRA_TEST_HOST_FD")) (void)write(std::atoi(fd), "L", 1);
}
static void step(const HefraHostCallContext *ctx, const HefraHostCallArgs *args, void *data, HefraStatus *st) {
  static uint64_t calls = 0; // proves state isolation between simultaneous sessions
  st->code = HEFRA_STATUS_INVALID_ARGUMENT;
  HefraHostBufferView a{}, b{};
  if (data || !ctx->inspect_host_view(args->ref_args[0], &a) || a.is_writable || a.byte_length != 16) return;
  args->ref_rets[0] = ctx->alloc_host_view(ctx->runtime, a.dtype, a.rank, a.shape, &b);
  if (!args->ref_rets[0]) return;
  ++calls;
  for (unsigned i = 0; i < 2; ++i)
    static_cast<uint64_t*>(b.data)[i] = static_cast<const uint64_t*>(a.data)[i] + calls;
  st->code = HEFRA_STATUS_OK;
}
extern "C" const HefraHostExportTable *hefra_host_executable_query_v1() {
  static const HefraHostExport entry{"step", step, unary, HEFRA_DTYPE_U64, 0};
  static const HefraHostExport wrong{"step", step, {}, HEFRA_DTYPE_U64, 0};
  static const HefraHostExportTable good{1, sizeof(good), 1, 0, &entry}, bad{1, sizeof(bad), 1, 0, &wrong};
  return std::getenv("HEFRA_TEST_HOST_BAD_SIGNATURE") ? &bad : &good;
}
#else
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Bytes = std::vector<uint8_t>;
void check(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
void must(HefraStatus s) { check(!s.code, s.message); }
Bytes bytes(const std::string &s) { return {s.begin(), s.end()}; }
void text(Bytes &b, const char *s) {
  b.push_back(uint8_t(std::strlen(s)));
  b.insert(b.end(), s, s + std::strlen(s));
}
constexpr char symbol[] = "ext_test_step";
struct Fixture {
  Bytes file;
  const char *allow[2]{symbol, "hal.fill"}; // second import intentionally unused in code
  uint8_t digest[32];
  HefraSessionOptions opts{};
  explicit Fixture(const Bytes &elf, const char *binding = symbol, uint8_t dtype = HEFRA_DTYPE_U64) {
    // VM entry takes/returns one view; import returns the new view in r1.
    auto vm = bytes("HVM1");
    vm.insert(vm.end(), {1,255,0,0, 1,0,2, 0,1,0,1,8,8, 8,8, 6,0,0,0, HEFRA_VM_CALL_IMPORT,0,0,1,HEFRA_VM_RETURN,1});
    auto im = bytes("HIM1");
    im.push_back(2); text(im, symbol);
    im.insert(im.end(), {0,1,0,1,8,8});
    for (unsigned j = 0; j < 2; ++j) {
      im.insert(im.end(), {dtype,3});
      for (auto n : {2,1,1}) { im.push_back(uint8_t(n)); im.insert(im.end(), 7, 0); }
    }
    text(im, "hal.fill"); im.insert(im.end(), {4,0,0,0});
    auto record = binding ? std::string(R"({"entry":"step","image_id":7,"import":")") + binding + "\"}" : "";
    auto plan = bytes(R"({"feature_bits":"4","host_imports":[)" + record +
                      R"(],"imports_id":4,"numerical_status":"Unknown","residue_format":"canonical_u64_le","version":1,"vm_code_id":3})");
    Bytes index{2,0,0,0};
    HefraBundleSection sections[] = {{1,1,1,index.data(),4},{2,2,1,plan.data(),plan.size()},
      {3,3,1,vm.data(),vm.size()},{4,4,1,im.data(),im.size()},{10,7,1,elf.data(),elf.size()}};
    uint8_t *b; size_t n;
    must(hefra_bundle_serialize(sections, binding ? 5 : 4, &b, &n));
    file.assign(b, b+n); hefra_bundle_free(b);
    must(hefra_bundle_sha256(file.data(), n, digest)); // trusted local test approval
    opts.abi_version = HEFRA_RUNTIME_ABI_VERSION; opts.struct_size = sizeof(opts);
    opts.enabled_features = HEFRA_FEATURE_OPAQUE_CALL_RESEARCH;
    opts.bundle_sha256 = digest; opts.allowlist = allow; opts.allow_count = 2;
  }
  HefraStatus open(HefraSession **s) { return hefra_session_open(file.data(), file.size(), &opts, s); }
  void reject(const char *message) {
    HefraSession *s;
    auto st = open(&s);
    check(!s && st.code && std::strstr(st.message, message), st.code ? st.message : "unexpected success");
  }
};
void invoke(HefraSession *s, uint64_t delta) {
  int64_t shape[]{2,1,1};
  HefraHostBufferView a{}, b{};
  auto *in = hefra_vm_alloc_host_view(HEFRA_DTYPE_U64, 3, shape, &a);
  check(in, "cannot allocate input");
  uint64_t values[]{100,99}; std::memcpy(a.data, values, sizeof(values));
  HefraVmRef *out = nullptr;
  HefraHostCallArgs args{nullptr,0,&in,1,nullptr,0,&out,1};
  must(hefra_session_invoke(s, 0, &args));
  check(hefra_vm_inspect_host_view(out, &b) && static_cast<uint64_t*>(b.data)[0] == 100+delta &&
        static_cast<uint64_t*>(b.data)[1] == 99+delta, "wrong result/session isolation");
  hefra_vm_ref_release(out); hefra_vm_ref_release(in);
}
void unused(const HefraHostCallContext*, const HefraHostCallArgs*, void*, HefraStatus*) {}
void exercise(const Bytes &elf) {
  auto close_file = [](FILE *f) { std::fclose(f); };
  std::unique_ptr<FILE, decltype(close_file)> marker(std::tmpfile(), close_file);
  check(bool(marker), "tmpfile failed");
  int fd = fileno(marker.get());
  check(!setenv("HEFRA_TEST_HOST_FD", std::to_string(fd).c_str(), 1), "setenv failed");
  auto loads = [&] { return lseek(fd, 0, SEEK_END); };
  Fixture ok(elf);
  ok.opts.enabled_features = 0; ok.reject("feature"); ok.opts.enabled_features = 4;
  ok.opts.bundle_sha256 = nullptr; ok.reject("SHA-256"); ok.opts.bundle_sha256 = ok.digest;
  ok.digest[0] ^= 1; ok.reject("SHA-256"); ok.digest[0] ^= 1;
  ok.opts.allow_count = 1; ok.reject("unauthorized"); ok.opts.allow_count = 2;
  Fixture(elf, symbol, HEFRA_DTYPE_U32).reject("view contract");
  Fixture(elf, "ext_unused").reject("unregistered");
  check(loads() == 0, "ran DSO constructors before full authorization/link checks");
  check(!setenv("HEFRA_TEST_HOST_BAD_SIGNATURE", "1", 1), "setenv failed");
  ok.reject("signature"); unsetenv("HEFRA_TEST_HOST_BAD_SIGNATURE");
  HefraSession *a, *b; must(ok.open(&a)); must(ok.open(&b));
  // No global fallback while loaded. The caller can discard bundle bytes.
  Fixture(elf, nullptr).reject("unregistered");
  Bytes{}.swap(ok.file);
  invoke(a,1); invoke(b,1); invoke(a,2);
  hefra_session_destroy(a); hefra_session_destroy(b);
  check(!hefra_vm_live_refs(), "leaked view");
  auto before = loads();
  check(!hefra_register_host_fn(symbol, unused, &unary, nullptr), "fixture registry failure");
  Fixture(elf).reject("ambiguous"); check(loads() == before, "loaded ambiguous DSO");
}
} // namespace
int main(int argc, char **argv) {
  try {
    check(argc == 2, "expected fixture DSO path");
    std::ifstream f(argv[1], std::ios::binary);
    Bytes elf((std::istreambuf_iterator<char>(f)), {});
    check(!elf.empty(), "empty fixture image");
    exercise(elf); return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what()); return 1;
  }
}
#endif
