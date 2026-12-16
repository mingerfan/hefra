#include "hefra_rt/vm.h"
#include "hefra_rt/bundle.h"
#include "hefra_rt/channel.h"
#include "hefra_rt/hal.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {
[[noreturn]] void fail(int line, const char* expr, const char* msg = "") {
  std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, line, expr, msg);
  std::abort();
}
#define CHECK(x)                                                                                   \
  do {                                                                                             \
    if (!(x))                                                                                      \
      fail(__LINE__, #x);                                                                          \
  } while (false)
#define OK(x)                                                                                      \
  do {                                                                                             \
    auto st = (x);                                                                                 \
    if (st.code)                                                                                   \
      fail(__LINE__, #x, st.message);                                                              \
  } while (false)
using B = std::vector<uint8_t>;
constexpr uint8_t V = HEFRA_REF_HOST_VIEW, L = HEFRA_REF_LIST, D = HEFRA_REF_DEVICE;
void append(B& b, const B& a) { b.insert(b.end(), a.begin(), a.end()); }
void word(B& b, uint64_t v, unsigned bytes = 4) {
  for (unsigned i = 0; i < bytes; ++i) {
    b.push_back(uint8_t(v));
    v >>= 8;
  }
}
void constant(B& b, uint8_t dst, int64_t n) {
  append(b, {HEFRA_VM_CONST, dst});
  word(b, uint64_t(n), 8);
}
struct Sig {
  uint8_t ia{};
  B ra;
  uint8_t io{};
  B ro;
};
void emit(B& b, const Sig& s) {
  append(b, {s.ia, uint8_t(s.ra.size()), s.io, uint8_t(s.ro.size())});
  append(b, s.ra);
  append(b, s.ro);
}
struct Fn {
  uint8_t exported, ni;
  B rt;
  Sig sig;
  B body;
};
B module(const std::vector<Fn>& funcs, uint8_t init = 255, uint8_t ngi = 0, B grt = {}) {
  B b{'H', 'V', 'M', '1', uint8_t(funcs.size()), init, ngi, uint8_t(grt.size())};
  append(b, grt);
  for (const auto& f : funcs) {
    append(b, {f.exported, f.ni, uint8_t(f.rt.size())});
    emit(b, f.sig);
    append(b, f.rt);
    word(b, f.body.size());
  }
  for (const auto& f : funcs)
    append(b, f.body);
  return b;
}
B import(const std::string& name, const Sig& sig) {
  B b{'H', 'I', 'M', '1', 1, uint8_t(name.size())};
  b.insert(b.end(), name.begin(), name.end());
  emit(b, sig);
  for (const auto& bank : {sig.ra, sig.ro})
    for (auto t : bank)
      if (t == V) {
        append(b, {HEFRA_DTYPE_U32, 1});
        word(b, 2, 8); // all view ports: u32[2]
      }
  return b;
}
using Module = std::unique_ptr<HefraVmModule, decltype(&hefra_vm_destroy)>;
using Allow = std::vector<const char*>;
Module load(const B& code, const B& imports = {}, const Allow& allow = {}, const B& ro = {}) {
  HefraVmModule* p = nullptr;
  OK(hefra_vm_load(code.data(), code.size(), imports.data(), imports.size(), ro.data(), ro.size(),
                   allow.data(), allow.size(), &p));
  CHECK(p);
  return {p, hefra_vm_destroy};
}
HefraStatusCode reject(const B& code, const B& imports = {}, const Allow& allow = {},
                       const B& ro = {}) {
  HefraVmModule* p = reinterpret_cast<HefraVmModule*>(1);
  auto s = hefra_vm_load(code.data(), code.size(), imports.data(), imports.size(), ro.data(),
                         ro.size(), allow.data(), allow.size(), &p);
  CHECK(s.code != HEFRA_STATUS_OK && p == nullptr);
  return s.code;
}
void edge(B& body, uint32_t target, const B& ints = {}, const B& refs = {}) {
  word(body, target);
  append(body, {uint8_t(ints.size() / 2), uint8_t(refs.size() / 2)});
  append(body, ints);
  append(body, refs);
}
using Ref = std::unique_ptr<HefraVmRef, decltype(&hefra_vm_ref_release)>;
Ref view(uint32_t value, int64_t len = 2) {
  HefraHostBufferView d{};
  auto* v = hefra_vm_alloc_host_view(HEFRA_DTYPE_U32, 1, &len, &d);
  CHECK(v && d.byte_length == uint64_t(len) * 4 && d.is_writable == 1);
  std::memcpy(d.data, &value, 4);
  return {v, hefra_vm_ref_release};
}
uint32_t first(const HefraVmRef* p) {
  HefraHostBufferView d{};
  uint32_t v;
  CHECK(hefra_vm_inspect_host_view(p, &d));
  std::memcpy(&v, d.data, 4);
  return v;
}
struct DeviceStub final : HefraVmRefBase {
  static void dispose(HefraVmRef* p) noexcept { delete static_cast<DeviceStub*>(p); }
  DeviceStub() : HefraVmRefBase(D, dispose) {}
};
enum class Mode {
  success,
  partial,
  unset,
  wrong_shape,
  wrong_dtype,
  wrong_type,
  missing,
  borrowed,
  duplicate
};
struct Tracer {
  Mode mode;
  unsigned calls;
} trace{};
constexpr char name[] = "bench_vm_gather";
void host(const HefraHostCallContext* ctx, const HefraHostCallArgs* a, void* data, HefraStatus* s) {
  CHECK(data == &trace);
  ++trace.calls;
  CHECK(ctx->abi_version == 1 && ctx->struct_size == sizeof(*ctx) && ctx->runtime);
  CHECK(a->num_i64_args == 3 && a->num_i64_rets == 2 && a->num_ref_args == 3 &&
        a->num_ref_rets == 2);
  CHECK(s->code != HEFRA_STATUS_OK && !a->i64_rets[0] && !a->i64_rets[1] && !a->ref_rets[0] &&
        !a->ref_rets[1]);
  CHECK(a->i64_args[0] == 30 && a->i64_args[1] == 10 && a->i64_args[2] == 30);
  CHECK(a->ref_args[0] == a->ref_args[2] && a->ref_args[1] != a->ref_args[0]);
  for (unsigned i = 0; i < 3; ++i) {
    HefraHostBufferView d{};
    CHECK(ctx->ref_type_of(a->ref_args[i]) == V && ctx->inspect_host_view(a->ref_args[i], &d));
    CHECK(!d.is_writable && d.dtype == HEFRA_DTYPE_U32 && d.rank == 1 && d.shape[0] == 2 &&
          d.byte_length == 8);
    uint32_t x;
    std::memcpy(&x, d.data, 4);
    CHECK(x == (i == 1 ? 111u : 222u));
  }
  a->i64_rets[0] = 42;
  a->i64_rets[1] = 43;
  auto fresh = [&](uint32_t value, int64_t n, unsigned dtype) {
    HefraHostBufferView d{};
    auto* p = ctx->alloc_host_view(ctx->runtime, dtype, 1, &n, &d);
    CHECK(p && d.is_writable && d.byte_length >= 4);
    CHECK(ctx->inspect_host_view(p, &d) && d.is_writable);
    std::memcpy(d.data, &value, 4);
    return p;
  };
  a->ref_rets[0] = fresh(333, 2, HEFRA_DTYPE_U32);
  switch (trace.mode) {
  case Mode::partial:
    s->code = HEFRA_STATUS_DEVICE_ERROR;
    std::strcpy(s->message, "mid-flight");
    return;
  case Mode::unset:
    return; // don't mistake the partial result for success
  case Mode::wrong_shape:
    a->ref_rets[1] = fresh(444, 1, HEFRA_DTYPE_U32);
    break;
  case Mode::wrong_dtype:
    a->ref_rets[1] = fresh(444, 2, HEFRA_DTYPE_I32);
    break;
  case Mode::wrong_type:
    a->ref_rets[1] = new DeviceStub;
    break;
  case Mode::missing:
    break;
  case Mode::borrowed: // owns +1 but is not a fresh output
    ctx->ref_retain(a->ref_args[0]);
    a->ref_rets[1] = a->ref_args[0];
    break;
  case Mode::duplicate:
    ctx->ref_retain(a->ref_rets[0]);
    a->ref_rets[1] = a->ref_rets[0];
    break;
  default:
    a->ref_rets[1] = fresh(444, 2, HEFRA_DTYPE_U32);
    break;
  }
  s->code = HEFRA_STATUS_OK;
}
void other(const HefraHostCallContext*, const HefraHostCallArgs*, void*, HefraStatus*) {}
void registry_and_calls() {
  char local_name[sizeof(name)];
  std::strcpy(local_name, name);
  HefraRefTypeId ts[] = {V, V, V};
  HefraHostFnSignature hs{3, 3, ts, 2, 2, ts};
  CHECK(!hefra_register_host_fn(local_name, host, &hs, &trace));
  local_name[0] = 'x';
  ts[0] = D;
  CHECK(hefra_register_host_fn(name, host, &hs, &trace));
  ts[0] = V;
  CHECK(!hefra_register_host_fn(name, host, &hs, nullptr)); // same triple, first data wins
  CHECK(hefra_register_host_fn(name, other, &hs, &trace));
  hs.ref_arg_types = nullptr;
  CHECK(hefra_register_host_fn("test_bad_sig", host, &hs, nullptr));
  Sig hs_wire{3, {V, V, V}, 2, {V, V}}, entry{3, {V, V}, 2, {V, V}};
  B h = import(name, hs_wire);
  Fn worker{0,
            3,
            {V, V, V, V},
            entry,
            {HEFRA_VM_RETAIN,
             3,
             1,
             HEFRA_VM_CALL_IMPORT,
             0,
             2,
             0,
             2,
             3,
             0,
             3,
             2,
             0,
             0,
             3,
             HEFRA_VM_RETURN,
             2,
             0,
             0,
             3}};
  Fn main{1,
          3,
          {V, V},
          entry,
          {HEFRA_VM_CALL, 1, 0, 1, 2, 0, 1, 0, 1, 0, 1, HEFRA_VM_RETURN, 0, 1, 0, 1}};
  B code = module({main, worker});
  reject(code, h); // registration alone does not grant permission
  reject(code, import(name, {2, {V, V, V}, 2, {V, V}}), {name});
  CHECK(reject(code, import("bench_missing", hs_wire), {"bench_missing"}) ==
        HEFRA_STATUS_NOT_FOUND);
  auto bad = worker;
  bad.body[14] = 0; // duplicate ref destination (0,0)
  reject(module({main, bad}), h, {name});
  bad = worker;
  bad.body[12] = 2; // duplicate i64 destination (2,2)
  reject(module({main, bad}), h, {name});
  bad = worker;
  bad.body[8] = 7;
  reject(module({main, bad}), h, {name});
  B truncated = h;
  truncated.pop_back();
  reject(code, truncated, {name});
  auto m = load(code, h, {name});
  auto x = view(111), y = view(222);
  int64_t ins[]{10, 20, 30}, outs[]{-1, -2};
  HefraVmRef *inr[]{x.get(), y.get()}, *outr[2]{};
  HefraHostCallArgs args{ins, 3, inr, 2, outs, 2, outr, 2};
  for (Mode mode : {Mode::partial, Mode::unset, Mode::wrong_shape, Mode::wrong_dtype,
                    Mode::wrong_type, Mode::missing, Mode::borrowed, Mode::duplicate}) {
    trace.mode = mode;
    auto count = trace.calls;
    auto s = hefra_vm_execute(m.get(), 0, &args);
    CHECK(s.code != HEFRA_STATUS_OK && trace.calls == count + 1);
    if (mode == Mode::partial)
      CHECK(s.code == HEFRA_STATUS_DEVICE_ERROR && !std::strcmp(s.message, "mid-flight"));
    CHECK(!outr[0] && !outr[1] && outs[0] == -1 && outs[1] == -2);
    CHECK(first(x.get()) == 111 && first(y.get()) == 222);
    CHECK(x->ref_count.load() == 1 && y->ref_count.load() == 1 && hefra_vm_live_refs() == 2);
  }
  auto count = trace.calls;
  auto short_view = view(222, 1);
  inr[1] = short_view.get();
  CHECK(hefra_vm_execute(m.get(), 0, &args).code && trace.calls == count);
  short_view.reset();
  inr[1] = nullptr;
  CHECK(hefra_vm_execute(m.get(), 0, &args).code && trace.calls == count);
  inr[1] = y.get();
  CHECK(hefra_vm_execute(m.get(), 1, &args).code && trace.calls == count); // not exported
  trace.mode = Mode::success;
  OK(hefra_vm_execute(m.get(), 0, &args));
  m.reset();
  x.reset();
  y.reset();
  CHECK(first(outr[0]) == 333 && first(outr[1]) == 444 && outs[0] == 42 && outs[1] == 43);
  hefra_vm_ref_release(outr[0]);
  hefra_vm_ref_release(outr[1]);
  CHECK(!hefra_vm_live_refs());
}

void echo(const HefraHostCallContext* ctx, const HefraHostCallArgs* a, void*, HefraStatus* st) {
  CHECK(a->ref_args[0] == a->ref_args[2] && ctx->ref_type_of(a->ref_args[0]) == D);
  CHECK(ctx->ref_type_of(a->ref_args[1]) == V && ctx->ref_type_of(nullptr) == HEFRA_REF_NULL);
  HefraHostBufferView d{};
  CHECK(!ctx->inspect_host_view(a->ref_args[0], &d));
  // Builtins (unlike user HostView results) may legally return two +1s on the
  // same object. The source and both destinations already own refs to it.
  for (unsigned i = 0; i < 2; ++i) {
    ctx->ref_retain(a->ref_args[0]);
    a->ref_rets[i] = a->ref_args[0];
  }
  st->code = HEFRA_STATUS_OK;
}
void builtin_alias_and_ordered_signature() {
  const char* symbol = "hal.vm_echo";
  HefraRefTypeId it[]{D, V, D}, ot[]{D, D};
  HefraHostFnSignature hs{0, 3, it, 0, 2, ot};
  CHECK(!hefra_register_host_fn(symbol, echo, &hs, nullptr));
  CHECK(hefra_register_host_fn("ext_private_device", echo, &hs, nullptr));
  it[0] = V;
  ot[0] = V; // prove registry owns both arrays
  Sig sig{0, {D, V, D}, 0, {D, D}};
  Fn f{1,
       0,
       {D, V, D},
       {0, {D, V}, 0, {D, D}},
       {HEFRA_VM_RETAIN, 2, 0, HEFRA_VM_CALL_IMPORT, 0, 0, 1, 2, 0, 2, HEFRA_VM_RETURN, 0, 2}};
  auto code = module({f});
  // Same counts, wrong ordered arg types / result types, even on unused imports.
  auto unused = module({{1, 0, {}, {}, {HEFRA_VM_RETURN}}});
  CHECK(reject(unused, import(symbol, {0, {D, D, V}, 0, {D, D}}), {symbol}) ==
        HEFRA_STATUS_VERIFICATION_FAILED);
  CHECK(reject(unused, import(symbol, {0, {D, V, D}, 0, {V, D}}), {symbol}) ==
        HEFRA_STATUS_VERIFICATION_FAILED);
  auto m = load(code, import(symbol, sig), {symbol});
  Ref device(new DeviceStub, hefra_vm_ref_release);
  auto image = view(123);
  HefraVmRef *in[]{device.get(), image.get()}, *out[2]{};
  HefraHostCallArgs a{nullptr, 0, in, 2, nullptr, 0, out, 2};
  OK(hefra_vm_execute(m.get(), 0, &a));
  CHECK(out[0] == device.get() && out[1] == device.get() && device->ref_count == 3 &&
        image->ref_count == 1);
  hefra_vm_ref_release(out[0]);
  hefra_vm_ref_release(out[1]);
  device.reset();
  image.reset();
  CHECK(!hefra_vm_live_refs());
}

void static_export_analysis() {
  using namespace hefra::rt;
  const char *name = "param.load_slot_async";
  auto fn = +[](const HefraHostCallContext *, const HefraHostCallArgs *, void *, HefraStatus *) {
    CHECK(false); // probing a linked, verified program never executes it
  };
  int context = 0;
  VmBuiltin local{name, 2, 0, fn, &context};
  std::vector<uint64_t> seen;
  auto inspect = [&](const B &code, unsigned outputs = 0) {
    seen.clear();
    local.outputs = outputs;
    auto table = import(name, {2, {}, uint8_t(outputs), {}});
    HefraVmModule *raw = nullptr;
    OK(vm_prepare(code.data(), code.size(), table.data(), table.size(), nullptr, 0,
                  &name, 1, &local, 1, &raw));
    Module vm(raw, hefra_vm_destroy);
    return vm_visit_static_builtins(*vm, [&](HefraHostFn target, void *data, const uint64_t *args) {
      CHECK(target == fn && data == &context);
      seen.insert(seen.end(), {args[0], args[1]});
      return true;
    });
  };
  Fn init{0, 2, {}, {}, {}}, run{1, 2, {}, {}, {}};
  constant(init.body, 0, 99);
  append(init.body, {HEFRA_VM_CALL_IMPORT, 0, 0, 0, HEFRA_VM_RETURN});
  run.body = {HEFRA_VM_RETURN};
  CHECK(inspect(module({init, run}, 0)) && seen.empty());
  CHECK(!inspect(module({run, run}))); // no unique inference export
  run.body.clear();
  constant(run.body, 1, 7);
  constant(run.body, 0, 1);
  append(run.body, {HEFRA_VM_CALL_IMPORT, 0, 0, 1});
  constant(run.body, 1, 9);
  append(run.body, {HEFRA_VM_CALL_IMPORT, 0, 0, 1, HEFRA_VM_RETURN});
  CHECK(inspect(module({run, init}, 1)) && seen == std::vector<uint64_t>({1, 7, 1, 9}));
  run.sig.ia = 2;
  run.body = {HEFRA_VM_CALL_IMPORT, 0, 0, 1, HEFRA_VM_RETURN};
  CHECK(!inspect(module({run}))); // dynamic mount/rank
  run.body.clear();
  constant(run.body, 0, 1);
  append(run.body, {HEFRA_VM_CALL_IMPORT, 0, 0, 0, 0, HEFRA_VM_CALL_IMPORT, 0, 0, 0, 0, HEFRA_VM_RETURN});
  CHECK(!inspect(module({run}), 1)); // an import result killed the constant
  run.body = {HEFRA_VM_CALL, 1, HEFRA_VM_RETURN};
  CHECK(!inspect(module({run, init})));
}

void buffer_registry_and_link() {
  using namespace hefra::rt;
  static_assert(HEFRA_BUFFER_CALL_ABI_VERSION == 2 && HEFRA_HOST_CALL_ABI_VERSION == 1);
  CHECK(!std::strcmp(HEFRA_BUFFER_DSO_QUERY_SYMBOL, "hefra_host_executable_query_v2"));
  constexpr char symbol[] = "ext_vm_buffer";
  static int user_data;
  auto author = +[](const HefraHostCallContext*, const HefraHostCallArgs*, void*, HefraStatus*) {
    CHECK(false); // Arbitrary VM imports must never reach the registered author.
  };
  HefraHostFn fn{};
  void* data{};
  CHECK(lookup_buffer_fn(symbol, HEFRA_DTYPE_U64, fn, data).code == HEFRA_STATUS_NOT_FOUND);
  for (auto* bad : {"", "bad-name", "hal.reserved", "param.reserved"})
    CHECK(hefra_register_buffer_fn(bad, author, HEFRA_DTYPE_U64, nullptr));
  CHECK(hefra_register_buffer_fn(nullptr, author, HEFRA_DTYPE_U64, nullptr));
  CHECK(hefra_register_buffer_fn(std::string(256, 'x').c_str(), author, HEFRA_DTYPE_U64, nullptr));
  CHECK(hefra_register_buffer_fn(symbol, nullptr, HEFRA_DTYPE_U64, nullptr));
  CHECK(hefra_register_buffer_fn(symbol, author, HEFRA_DTYPE_I64, nullptr));
  std::string copied = symbol;
  CHECK(!hefra_register_buffer_fn(copied.c_str(), author, HEFRA_DTYPE_U64, &user_data));
  copied[0] = 'y';
  CHECK(!hefra_register_buffer_fn(symbol, author, HEFRA_DTYPE_U64, nullptr));
  CHECK(hefra_register_buffer_fn(symbol, other, HEFRA_DTYPE_U64, nullptr));
  CHECK(hefra_register_buffer_fn(symbol, author, HEFRA_DTYPE_U32, nullptr));
  OK(lookup_buffer_fn(symbol, HEFRA_DTYPE_U64, fn, data));
  CHECK(fn == author && data == &user_data);
  CHECK(lookup_buffer_fn(symbol, HEFRA_DTYPE_U32, fn, data).code == HEFRA_STATUS_VERIFICATION_FAILED);
  CHECK(!fn && !data);
  const HefraRefTypeId lists[]{L, L};
  const HefraHostFnSignature two_lists{0, 2, lists, 0, 0, nullptr}, scalar{3, 0, nullptr, 0, 0, nullptr};
  CHECK(hefra_lookup_host_fn(symbol, &two_lists, &fn, &data));
  CHECK(hefra_register_host_fn("ext_vm_lists", author, &two_lists, nullptr));
  CHECK(hefra_register_host_fn(symbol, other, &scalar, nullptr));
  const char* v1 = "ext_vm_scalar";
  CHECK(!hefra_register_host_fn(v1, other, &scalar, nullptr));
  CHECK(hefra_register_buffer_fn(v1, author, HEFRA_DTYPE_U32, nullptr));
  CHECK(lookup_buffer_fn(v1, HEFRA_DTYPE_U32, fn, data).code == HEFRA_STATUS_VERIFICATION_FAILED);

  static_assert(HEFRA_BUFFER_CALL_ABI_VERSION_V3 == 3);
  CHECK(!std::strcmp(HEFRA_BUFFER_DSO_QUERY_SYMBOL_V3, "hefra_host_executable_query_v3"));
  const char* multi = "example_vm_ports";
  for (auto* bad : {"", "hal.upload", "nonprefixed", "ext_", "bench_x.y", symbol, v1})
    CHECK(hefra_register_buffer_fn_v3(bad, author, HEFRA_DTYPE_U64, nullptr));
  CHECK(!hefra_register_buffer_fn_v3(multi, author, HEFRA_DTYPE_U64, &user_data));
  CHECK(!hefra_register_buffer_fn_v3(multi, author, HEFRA_DTYPE_U64, nullptr));
  CHECK(hefra_register_buffer_fn(multi, author, HEFRA_DTYPE_U64, &user_data));
  CHECK(hefra_register_host_fn(multi, other, &scalar, nullptr));
  CHECK(lookup_buffer_fn(multi, HEFRA_DTYPE_U64, fn, data).code == HEFRA_STATUS_VERIFICATION_FAILED);
  CHECK(lookup_buffer_fn(symbol, HEFRA_DTYPE_U64, fn, data, 3).code == HEFRA_STATUS_VERIFICATION_FAILED);
  OK(lookup_buffer_fn(multi, HEFRA_DTYPE_U64, fn, data, 3));
  CHECK(fn == author && data == &user_data);

  const Sig wire{3, {}, 0, {}};
  // Even unused imports must fail during linkage, not when decoding a call.
  auto code = module({{1, 0, {}, {}, {HEFRA_VM_RETURN}}});
  auto table = import(symbol, wire), refs = import(symbol, {0, {L, L}, 0, {}});
  CHECK(reject(code, table, {symbol}) == HEFRA_STATUS_NOT_FOUND);
  CHECK(reject(code, refs, {symbol}) == HEFRA_STATUS_NOT_FOUND);
  unsigned calls = 0;
  auto adapter = [](const HefraHostCallContext* ctx, const HefraHostCallArgs* args, void* data,
                    HefraStatus* status) {
    CHECK(ctx->abi_version == 1 && args->num_i64_args == 3 && !args->num_ref_args &&
          !args->num_i64_rets && !args->num_ref_rets);
    CHECK(args->i64_args[0] == 7 && args->i64_args[1] == 1 && args->i64_args[2] == 2);
    ++*static_cast<unsigned*>(data);
    *status = {};
  };
  VmBuiltin local{symbol, 3, 0, adapter, &calls, 0, 0, 0, true};
  HefraVmModule* raw{};
  auto prepare = [&](const B& imports, const Allow& allow, const std::vector<VmBuiltin>& locals) {
    auto st = vm_prepare(code.data(), code.size(), imports.data(), imports.size(), nullptr, 0,
                         allow.data(), allow.size(), locals.data(), locals.size(), &raw);
    CHECK(bool(raw) == !st.code);
    return st;
  };
  CHECK(reject(code, import(multi, wire), {multi}) == HEFRA_STATUS_NOT_FOUND);
  auto mixed = table, registered = import(v1, wire);
  mixed[4] = 2;
  mixed.insert(mixed.end(), registered.begin() + 5, registered.end());
  CHECK(prepare(mixed, {symbol, v1}, {local}).code); // no registered v1 bypass in buffer plans
  CHECK(prepare(table, {}, {local}).code); // neither provider nor adapter grants permission
  CHECK(prepare({}, {symbol}, {local}).code);
  CHECK(prepare({'H', 'I', 'M', '1', 0}, {symbol}, {local}).code);
  CHECK(prepare(table, {symbol}, {local, local}).code);
  CHECK(prepare(refs, {symbol}, {local}).code);
  CHECK(prepare(import(symbol, {2, {}, 0, {}}), {symbol}, {local}).code);
  CHECK(prepare(import(symbol, {3, {}, 1, {}}), {symbol}, {local}).code);
  auto bad = local;
  bad.name = v1;
  CHECK(prepare(import(v1, wire), {v1}, {bad}).code);
  bad.name = "hal.reserved";
  CHECK(prepare(import(bad.name, wire), {bad.name}, {bad}).code);
  bad = local;
  bad.inputs = 2;
  CHECK(prepare(import(symbol, {2, {}, 0, {}}), {symbol}, {bad}).code);
  bad = local;
  bad.rns_dtype = HEFRA_DTYPE_U32;
  CHECK(prepare(table, {symbol}, {bad}).code);
  bad = local;
  bad.view_inputs = 1;
  CHECK(prepare(import(symbol, {3, {V}, 0, {}}), {symbol}, {bad}).code);
  code = module({{1, 3, {}, wire, {HEFRA_VM_CALL_IMPORT, 0, 0, 1, 2, HEFRA_VM_RETURN}}});
  OK(prepare(table, {symbol}, {local}));
  Module vm(raw, hefra_vm_destroy);
  OK(vm_initialize(vm.get()));
  int64_t values[]{7, 1, 2};
  HefraHostCallArgs args{values, 3, nullptr, 0, nullptr, 0, nullptr, 0};
  OK(hefra_vm_execute(vm.get(), 0, &args));
  CHECK(calls == 1);
  CHECK(reject(code, table, {symbol}) == HEFRA_STATUS_NOT_FOUND); // adapter is still Session-local
}

void buffer_lists_and_errors() {
  using namespace hefra::rt;
  // A genuine VM-created List<Buffer> is not this call's list. The reverse
  // direction must fail too, even for an entry that only stores a global.
  Fn make{1, 1, {L}, {0, {}, 0, {L}}, {}};
  constant(make.body, 0, 2);
  append(make.body, {HEFRA_VM_LIST_ALLOC, 0, 0, HEFRA_REF_BUFFER, HEFRA_VM_RETURN, 0});
  Fn save{1, 0, {L}, {0, {L}, 0, {}}, {HEFRA_VM_RSTORE, 0, 0, HEFRA_VM_RETURN}};
  auto vm = load(module({make, save}, 255, 0, {L}));
  HefraVmRef* foreign{};
  HefraHostCallArgs result{nullptr, 0, nullptr, 0, nullptr, 0, &foreign, 1};
  OK(hefra_vm_execute(vm.get(), 0, &result));
  Ref owner(foreign, hefra_vm_ref_release);
  HalRuntime rt(1);
  Device dev;
  OK(rt.cpu_device(1, dev));
  Buffer arena, input, output;
  OK(dev->allocate(128, 64, HEFRA_BUFFER_USAGE_HOST_MAP, HEFRA_FORMAT_RAW_BYTES, arena));
  OK(arena->subspan(8, 24, HEFRA_FORMAT_CANONICAL_U32_LE, input));
  OK(arena->subspan(64, 16, HEFRA_FORMAT_CANONICAL_U32_LE, output));
  uint32_t index[]{0};
  uint64_t basis[]{(UINT64_C(1) << 45) + 9}, moduli[]{257};
  HefraBufferCallContext layout{{}, 2, 2, 1, HEFRA_DTYPE_U32, 2, basis, moduli, nullptr};
  HefraBufferShard src[]{{input.get(), input->device_ptr, nullptr, -1, 17, HEFRA_BUFFER_CPU,
                          0, 1, index, 24, 16, 8},
                         {nullptr, nullptr, nullptr, -1, 4, HEFRA_BUFFER_CPU, 0, 0, nullptr, 0, 0, 0}};
  HefraBufferShard dst[]{{output.get(), output->device_ptr, nullptr, -1, 17, HEFRA_BUFFER_CPU,
                          1, 1, index, 16, 8, 8}, src[1]};
  dst[1].is_writable = 1;
  auto* x = static_cast<uint32_t*>(src[0].data);
  const uint32_t padded[]{3, 5, 999, 999, 7, 11};
  std::memcpy(x, padded, sizeof(padded));
  enum Outcome { success, failed, unset, invalid, threw };
  struct Probe {
    HefraVmModule* vm;
    HefraVmRef* foreign;
    Outcome mode;
    unsigned calls;
  } probe{vm.get(), foreign, success, 0};
  auto author = [](const HefraHostCallContext* base, const HefraHostCallArgs* args, void* data,
                   HefraStatus* status) {
    auto& p = *static_cast<Probe*>(data);
    ++p.calls;
    CHECK(base->abi_version == 2 && base->struct_size == sizeof(HefraBufferCallContext));
    CHECK(!base->ref_retain && !base->ref_release && !base->inspect_host_view && !base->alloc_host_view);
    const auto& ctx = *reinterpret_cast<const HefraBufferCallContext*>(base);
    CHECK(ctx.ncomp == 2 && ctx.ring_degree == 2 && ctx.basis_count == 1 && ctx.dtype == HEFRA_DTYPE_U32);
    CHECK(ctx.rank_count == 2 && ctx.basis[0] == (UINT64_C(1) << 45) + 9 && ctx.moduli[0] == 257);
    CHECK(args->num_ref_args == 2 && args->ref_args[0] != args->ref_args[1] && !args->num_ref_rets &&
          !args->num_i64_args && !args->num_i64_rets && !args->ref_rets && !args->i64_rets && !args->i64_args);
    HefraBufferShard active[2]{}, empty{};
    for (unsigned i = 0; i < 2; ++i) {
      auto* list = args->ref_args[i];
      CHECK(base->ref_type_of(list) == L && ctx.get_shard(base, list, 0, active + i) == 1);
      // Bypassing the absent context callbacks must not grant ownership either.
      hefra_vm_ref_retain(list);
      CHECK(list->ref_count == 1);
      hefra_vm_ref_release(list);
      CHECK(list->ref_count == 1);
      const auto& shard = active[i];
      CHECK(base->ref_type_of(shard.buffer) == HEFRA_REF_BUFFER && shard.buffer->ref_count == 2);
      CHECK(shard.device_kind == HEFRA_BUFFER_CPU && !shard.context && shard.device_ordinal == -1);
      CHECK(shard.logical_rank == 17 && shard.is_writable == i && shard.limb_count == 1 &&
            shard.limb_indices[0] == 0 && shard.limb_stride_bytes == 8);
      CHECK(ctx.get_shard(base, list, 1, &empty) == 1 && empty.logical_rank == 4 &&
            !empty.buffer && !empty.data && !empty.limb_count && !empty.span_bytes);
      auto copy = ctx;
      CHECK(!ctx.get_shard(&copy.base, list, 0, &empty) && !ctx.get_shard(nullptr, list, 0, &empty));
      CHECK(!ctx.get_shard(base, list, 2, &empty) && !ctx.get_shard(base, list, 0, nullptr));
      CHECK(!ctx.get_shard(base, shard.buffer, 0, &empty) && !ctx.get_shard(base, p.foreign, 0, &empty));
      HefraHostCallArgs attempt{nullptr, 0, &list, 1, nullptr, 0, nullptr, 0};
      CHECK(hefra_vm_execute(p.vm, 1, &attempt).code == HEFRA_STATUS_INVALID_ARGUMENT);
    }
    CHECK(active[0].span_bytes == 24 && active[1].span_bytes == 16);
    for (unsigned c = 0; c < ctx.ncomp; ++c) {
      auto* row = static_cast<const uint8_t*>(active[0].data) + c * active[0].component_stride_bytes;
      auto* out = static_cast<uint8_t*>(active[1].data) + c * active[1].component_stride_bytes;
      std::memcpy(out, row, ctx.ring_degree * sizeof(uint32_t));
    }
    switch (p.mode) {
    case success: *status = {}; break;
    case failed: *status = {HEFRA_STATUS_DEVICE_ERROR, "author failed"}; break;
    case unset: break;
    case invalid: std::memset(&status->code, 0xff, sizeof(status->code)); break;
    case threw: throw 1;
    }
  };
  auto baseline = hefra_vm_live_refs();
  for (auto mode : {success, failed, unset, invalid, threw}) {
    probe.mode = mode;
    auto before = probe.calls;
    auto st = invoke_buffer_fn(author, &probe, layout, src, dst);
    CHECK(probe.calls == before + 1 && hefra_vm_live_refs() == baseline);
    CHECK(input->ref_count == 1 && output->ref_count == 1);
    if (mode == success) {
      CHECK(!st.code);
      uint32_t expected[]{3, 5, 7, 11};
      CHECK(!std::memcmp(dst[0].data, expected, sizeof(expected)) && x[2] == 999);
    } else if (mode == failed) {
      CHECK(st.code == HEFRA_STATUS_DEVICE_ERROR && !std::strcmp(st.message, "author failed"));
    } else {
      CHECK(st.code == HEFRA_STATUS_INTERNAL);
    }
  }
  const auto before = probe.calls;
  auto reject_call = [&] {
    auto st = invoke_buffer_fn(author, &probe, layout, src, dst);
    CHECK(st.code == HEFRA_STATUS_INVALID_ARGUMENT && probe.calls == before);
    CHECK(hefra_vm_live_refs() == baseline && input->ref_count == 1 && output->ref_count == 1);
  };
  layout.rank_count = 0;
  reject_call();
  layout.rank_count = 65;
  reject_call();
  layout.rank_count = 2;
  dst[0].is_writable = 0;
  reject_call();
  dst[0].is_writable = 1;
  dst[0].buffer = foreign;
  reject_call();
  dst[0].buffer = nullptr;
  reject_call();
  dst[0].buffer = input.get();
  reject_call();
  dst[0].buffer = output.get();
  src[1].buffer = input.get();
  reject_call();
  src[1].buffer = nullptr;
  src[1].data = x;
  reject_call();
  src[1].data = nullptr;
  src[1].span_bytes = 4;
  reject_call();
  src[1].span_bytes = 0;
  src[0] = src[1];
  dst[0] = dst[1];
  reject_call();
}

void multiport_lists() {
  using namespace hefra::rt;
  HalRuntime rt(1);
  Device dev;
  OK(rt.cpu_device(1, dev));
  Buffer arena;
  OK(dev->allocate(512, 64, HEFRA_BUFFER_USAGE_HOST_MAP, HEFRA_FORMAT_RAW_BYTES, arena));
  std::vector<Buffer> pins;
  uint32_t indices[]{0, 2, 1};
  auto shard = [&](bool output, uint32_t r, uint32_t n, uint32_t limbs, uint32_t stride) {
    HefraBufferShard s{};
    s.device_kind = HEFRA_BUFFER_CPU;
    s.logical_rank = r ? 4 : 17;
    s.device_ordinal = -1;
    s.is_writable = output;
    if (!limbs) return s;
    s.limb_count = limbs;
    s.limb_indices = indices + (r ? 2 : 0);
    s.limb_stride_bytes = 16;
    s.component_stride_bytes = stride * 16;
    s.span_bytes = (n - 1) * s.component_stride_bytes + limbs * 16;
    Buffer sub;
    OK(arena->subspan(pins.size() * 96, s.span_bytes, HEFRA_FORMAT_CANONICAL_U64_LE, sub));
    s.buffer = sub.get();
    s.data = sub->device_ptr;
    pins.push_back(std::move(sub));
    return s;
  };
  // PT one limb -> CT3 three limbs. A short rank is compact in one
  // direction, padded in the other, and entirely absent from the PT.
  const uint64_t q[]{17, 97, 41};
  constexpr uint64_t one = UINT64_C(0x3ff0000000000000);
  HefraBufferPort inputs[]{{1, 1, one, q, q}, {2, 3, one, q, q}};
  HefraBufferPort outputs[]{{3, 3, one + 1, q, q}};
  HefraBufferShard src[]{shard(false, 0, 1, 1, 1), shard(false, 1, 1, 0, 0),
                         shard(false, 0, 2, 2, 2), shard(false, 1, 2, 1, 1)};
  HefraBufferShard dst[]{shard(true, 0, 3, 2, 2), shard(true, 1, 3, 1, 2)};
  HefraBufferCallContextV3 layout{{}, 2, HEFRA_DTYPE_U64, 2, 2, 1, 2, inputs, outputs, "{}", nullptr};
  unsigned calls = 0;
  auto author = [](const HefraHostCallContext* base, const HefraHostCallArgs* a, void* data, HefraStatus* st) {
    ++*static_cast<unsigned*>(data);
    CHECK(base->abi_version == 3 && base->struct_size == sizeof(HefraBufferCallContextV3));
    CHECK(!base->ref_retain && !base->ref_release && !base->inspect_host_view && !base->alloc_host_view);
    auto& ctx = *reinterpret_cast<const HefraBufferCallContextV3*>(base);
    CHECK(ctx.input_count == 2 && ctx.output_count == 1 && ctx.rank_count == 2 && a->num_ref_args == 2);
    auto *in = a->ref_args[0], *out = a->ref_args[1];
    CHECK(base->ref_type_of(in) == L && base->ref_type_of(out) == L);
    hefra_vm_ref_retain(in); hefra_vm_ref_release(out);
    CHECK(in->ref_count == 1 && out->ref_count == 1);
    HefraBufferShard s{};
    CHECK(ctx.get_shard(base, in, 0, 1, &s) && !s.data && !s.buffer && !s.limb_count && !s.span_bytes);
    CHECK(ctx.get_shard(base, in, 1, 1, &s) && !s.is_writable && s.logical_rank == 4 && s.limb_indices[0] == 1);
    CHECK(s.component_stride_bytes == 16 && s.span_bytes == 32);
    CHECK(ctx.get_shard(base, out, 0, 1, &s) && s.is_writable && s.logical_rank == 4 && s.limb_count == 1);
    CHECK(s.component_stride_bytes == 32 && s.span_bytes == 80);
    CHECK(ctx.get_shard(base, out, 0, 0, &s) && s.limb_count == 2 && s.limb_indices[1] == 2);
    auto copy = ctx;
    CHECK(!ctx.get_shard(&copy.base, out, 0, 0, &s) && !ctx.get_shard(base, s.buffer, 0, 0, &s));
    CHECK(!ctx.get_shard(base, in, 0, 2, &s) && !ctx.get_shard(base, in, 2, 0, &s));
    CHECK(!ctx.get_shard(base, out, 1, 0, &s) && !ctx.get_shard(base, in, UINT32_MAX, 0, &s));
    CHECK(!ctx.get_shard(base, out, 0, 0, nullptr) && !ctx.get_shard(base, nullptr, 0, 0, &s));
    *st = {HEFRA_STATUS_DEVICE_ERROR, "intentional multiport failure"};
  };
  auto baseline = hefra_vm_live_refs();
  CHECK(invoke_buffer_fn(author, &calls, layout, src, dst).code == HEFRA_STATUS_DEVICE_ERROR);
  auto valid = dst[1];
  dst[1].data = src[3].data;
  CHECK(invoke_buffer_fn(author, &calls, layout, src, dst).code == HEFRA_STATUS_INVALID_ARGUMENT);
  dst[1] = valid;
  dst[1].span_bytes = 79;
  CHECK(invoke_buffer_fn(author, &calls, layout, src, dst).code == HEFRA_STATUS_INVALID_ARGUMENT);
  dst[1] = valid;
  dst[1].is_writable = 0;
  CHECK(invoke_buffer_fn(author, &calls, layout, src, dst).code == HEFRA_STATUS_INVALID_ARGUMENT);
  layout.input_count = 257;
  CHECK(invoke_buffer_fn(author, &calls, layout, src, dst).code == HEFRA_STATUS_INVALID_ARGUMENT);
  CHECK(calls == 1 && hefra_vm_live_refs() == baseline);
  for (auto& pin : pins) CHECK(pin->ref_count == 1);
}

void cfg_and_limits() {
  Fn f{1, 2, {}, {1, {}, 1, {}}, {HEFRA_VM_COND_BR, 0}};
  // One predecessor defines i1, the other does not. Joining by union instead
  // of intersection would allow returning an undefined value on the false path.
  edge(f.body, 14);
  edge(f.body, 24);
  constant(f.body, 1, 12);
  append(f.body, {HEFRA_VM_RETURN, 1});
  reject(module({f}));
  f.body.back() = 0;
  auto m = load(module({f}));
  int64_t v = 0, out = -1;
  HefraHostCallArgs a{&v, 1, nullptr, 0, &out, 1, nullptr, 0};
  OK(hefra_vm_execute(m.get(), 0, &a));
  CHECK(out == 0);
  f.body[2] = 15;
  reject(module({f})); // jump into const immediate
  f.body[2] = 0;
  reject(module({f})); // unbounded backedge
  f.body[2] = 26;
  reject(module({f})); // past end
  f.body = {HEFRA_VM_BR};
  edge(f.body, 7);
  reject(module({f}));
  f.body = {HEFRA_VM_ADD, 0, 0, 0};
  reject(module({f})); // no terminator
  f.body = {HEFRA_VM_RETURN, 0, HEFRA_VM_RETURN, 0};
  reject(module({f}));
  f.body = {255};
  reject(module({f}));
  f.body = {HEFRA_VM_RETURN, 2};
  reject(module({f}));
  reject(module({{1, 1, {V}, {0, {}, 1, {}}, {HEFRA_VM_IS_NULL, 0, 0, HEFRA_VM_RETURN, 0}}}));
  Fn duplicate_edge{1, 2, {}, {1, {}, 1, {}}, {HEFRA_VM_BR}};
  edge(duplicate_edge.body, 11, {1, 0, 1, 0});
  append(duplicate_edge.body, {HEFRA_VM_RETURN, 1});
  reject(module({duplicate_edge}));
  f.body = {HEFRA_VM_CALL, 0, 0, 0, HEFRA_VM_RETURN, 0};
  reject(module({f}));
  f.body = {HEFRA_VM_CALL_IMPORT, 0};
  reject(module({f}));
  f.body = {HEFRA_VM_CONST, 1};
  reject(module({f}));
  f = {1, 2, {}, {1, {}, 1, {}}, {}};
  constant(f.body, 1, 1);
  append(f.body, {HEFRA_VM_ADD, 0, 0, 1, HEFRA_VM_REPEAT, 3, 0});
  edge(f.body, 10);
  append(f.body, {HEFRA_VM_RETURN, 0});
  m = load(module({f}));
  OK(hefra_vm_execute(m.get(), 0, &a));
  CHECK(out == 4);
  f.body[15] = 0;
  reject(module({f})); // zero loop bound
  f.body[16] = 5;
  reject(module({f})); // excessive bound
  f.body[16] = 4;
  f.body.resize(f.body.size() - 2);
  append(f.body, {HEFRA_VM_REPEAT, 0, 4});
  edge(f.body, 10);
  append(f.body, {HEFRA_VM_RETURN, 0});
  m = load(module({f}));
  out = -1;
  CHECK(hefra_vm_execute(m.get(), 0, &a).code && out == -1); // nested loop would exceed shared fuel
  f.body = {HEFRA_VM_RETURN, 0};
  B code = module({f});
  for (size_t n = 0; n < code.size(); ++n)
    reject(B(code.begin(), code.begin() + n));
  code.push_back(0);
  reject(code);
  code.pop_back();
  code[4] = 33;
  reject(code);
  reject(module({f}, 0));
  reject(module({f}), {}, {}, {1});
  f.ni = 65;
  reject(module({f}));
}

void large_module_limits() {
  // A straight-line export larger than both former limits (8K / 1 MiB).
  Fn f{1, 1, {}, {0, {}, 1, {}}, {}};
  constexpr unsigned count = 1u << 18;
  f.body.reserve(count * 10);
  for (unsigned i = 0; i < count - 1; ++i) constant(f.body, 0, i);
  append(f.body, {HEFRA_VM_RETURN, 0});
  int64_t out = -1;
  HefraHostCallArgs args{};
  args.num_i64_rets = 1;
  args.i64_rets = &out;
  {
    auto m = load(module({f}));
    OK(hefra_vm_execute(m.get(), 0, &args));
    CHECK(out == count - 2);
  }
  // Instruction budget applies across functions, including uncalled ones.
  reject(module({f, {0, 0, {}, {}, {HEFRA_VM_RETURN}}}));
  // Reject excessive section lengths before inspecting any of their bytes.
  const auto code = module({{1, 0, {}, {}, {HEFRA_VM_RETURN}}});
  HefraVmModule* m = nullptr;
  auto st = hefra_vm_load(code.data(), code.size(), nullptr, 0, code.data(),
                          (64u << 20) + 8, nullptr, 0, &m);
  CHECK(st.code && !m && std::strstr(st.message, "section exceeds"));
}

void globals_lists_and_parallel_edges() {
  // An initializer stores rodata into global 0. Branch arguments swap two refs
  // and two integers; sequential copies would duplicate one of each pair.
  Fn init{0, 1, {}, {}, {HEFRA_VM_RODATA, 0, 0, 0, 0, 0, HEFRA_VM_ISTORE, 0, 0, HEFRA_VM_RETURN}};
  Fn f{1, 3, {V, V, L}, {1, {V, V}, 2, {V, V}}, {HEFRA_VM_ILOAD, 1, 0, HEFRA_VM_BR}};
  edge(f.body, 18, {0, 1, 1, 0}, {0, 1, 1, 0});
  append(f.body, {HEFRA_VM_LIST_ALLOC, 2, 0, V});
  constant(f.body, 2, 0);
  append(f.body, {HEFRA_VM_LIST_SET,
                  2,
                  2,
                  1,
                  HEFRA_VM_RELEASE,
                  1,
                  HEFRA_VM_LIST_GET,
                  1,
                  2,
                  2,
                  HEFRA_VM_RSTORE,
                  0,
                  1,
                  HEFRA_VM_RELEASE,
                  1,
                  HEFRA_VM_RLOAD,
                  1,
                  0,
                  HEFRA_VM_RETURN,
                  0,
                  1,
                  0,
                  1});
  B ro;
  word(ro, 2, 8);
  auto m = load(module({init, f}, 0, 1, {V}), {}, {}, ro);
  auto x = view(111), y = view(222);
  int64_t n = 9, io[2]{};
  HefraVmRef *in[]{x.get(), y.get()}, *out[2]{};
  HefraHostCallArgs a{&n, 1, in, 2, io, 2, out, 2};
  OK(hefra_vm_execute(m.get(), 1, &a));
  CHECK(io[0] == 2 && io[1] == 9 && out[0] == y.get() && out[1] == x.get());
  hefra_vm_ref_release(out[0]);
  hefra_vm_ref_release(out[1]);
  x.reset();
  y.reset();
  CHECK(hefra_vm_live_refs() == 1);
  m.reset();
  CHECK(!hefra_vm_live_refs());
  f.body[21] = L;
  reject(module({init, f}, 0, 1, {V}), {}, {}, ro); // list<list>
  f.body[21] = V;
  f.body[17] = 2;
  reject(module({init, f}, 0, 1, {V}), {}, {}, ro); // mismatched ref edge
  auto failed = init;
  failed.body = {HEFRA_VM_FAIL, HEFRA_STATUS_DEVICE_ERROR};
  CHECK(reject(module({failed}, 0)) == HEFRA_STATUS_DEVICE_ERROR);
}
void arithmetic() {
  Fn f{1,
       4,
       {},
       {2, {}, 1, {}},
       {HEFRA_VM_ADD,
        2,
        0,
        1,
        HEFRA_VM_SUB,
        2,
        2,
        1,
        HEFRA_VM_MUL,
        2,
        2,
        1,
        HEFRA_VM_CMP,
        3,
        0,
        1,
        4,
        HEFRA_VM_SELECT,
        2,
        3,
        1,
        2,
        HEFRA_VM_RETURN,
        2}};
  auto m = load(module({f}));
  int64_t in[]{INT64_MAX, 2}, out = 0;
  HefraHostCallArgs a{in, 2, nullptr, 0, &out, 1, nullptr, 0};
  OK(hefra_vm_execute(m.get(), 0, &a));
  CHECK(out == -2); // wraps, including intermediate overflow
  in[0] = 1;
  OK(hefra_vm_execute(m.get(), 0, &a));
  CHECK(out == 2);
  f.body = {HEFRA_VM_DIV, 2, 0, 1, HEFRA_VM_RETURN, 2};
  m = load(module({f}));
  in[0] = -7;
  in[1] = 2;
  OK(hefra_vm_execute(m.get(), 0, &a));
  CHECK(out == -3);
  in[1] = 0;
  CHECK(hefra_vm_execute(m.get(), 0, &a).code && out == -3);
  in[0] = INT64_MIN;
  in[1] = -1;
  CHECK(hefra_vm_execute(m.get(), 0, &a).code && out == -3);
}
void atomic_lifetime_and_alloc() {
  auto* p = new DeviceStub;
  std::vector<std::thread> threads;
  for (int i = 0; i < 4; ++i) {
    hefra_vm_ref_retain(p);
    threads.emplace_back([p] {
      for (int j = 0; j < 2048; ++j) {
        hefra_vm_ref_retain(p);
        hefra_vm_ref_release(p);
      }
      hefra_vm_ref_release(p);
    });
  }
  for (auto& t : threads)
    t.join();
  CHECK(p->ref_count.load() == 1 && hefra_vm_live_refs() == 1);
  hefra_vm_ref_release(p);
  HefraHostBufferView d{};
  int64_t shape[]{INT64_MAX, 2};
  CHECK(!hefra_vm_alloc_host_view(HEFRA_DTYPE_F64, 2, shape, &d));
  shape[0] = -1;
  CHECK(!hefra_vm_alloc_host_view(HEFRA_DTYPE_F32, 1, shape, &d));
  CHECK(!hefra_vm_alloc_host_view(HEFRA_DTYPE_U8, 9, shape, &d));
  CHECK(!hefra_vm_alloc_host_view(0, 0, nullptr, &d));
  auto* scalar = hefra_vm_alloc_host_view(HEFRA_DTYPE_U64, 0, nullptr, &d);
  CHECK(scalar && d.byte_length == 8);
  hefra_vm_ref_release(scalar);
  CHECK(!hefra_vm_live_refs());
}

struct Section {
  uint32_t kind, id;
  B data;
};
B text(const std::string &s) { return {s.begin(), s.end()}; }
B bundle(const std::vector<Section> &records) {
  std::vector<HefraBundleSection> sections;
  for (const auto &r : records) sections.push_back({r.kind, r.id, 8, r.data.data(), r.data.size()});
  uint8_t *bytes;
  size_t size;
  OK(hefra_bundle_serialize(sections.data(), sections.size(), &bytes, &size));
  B copy(bytes, bytes + size);
  hefra_bundle_free(bytes);
  return copy;
}
void add_import(B &table, const char *name, const Sig &sig) {
  auto entry = import(name, sig);
  ++table[4];
  table.insert(table.end(), entry.begin() + 5, entry.end());
}
unsigned initializations;
void initialized(const HefraHostCallContext *, const HefraHostCallArgs *, void *, HefraStatus *s) {
  ++initializations;
  *s = {};
}
int32_t kernel(const HefraCpuDispatchState *ds, const HefraCpuWorkgroupState *) {
  uint64_t x, y;
  CHECK(ds->binding_count == 2 && ds->constant_count == 1 && ds->binding_lengths[0] == 8 &&
        ds->binding_lengths[1] == 8);
  std::memcpy(&x, ds->binding_ptrs[0], 8);
  std::memcpy(&y, ds->binding_ptrs[1], 8);
  if (ds->constants[0] == 777) return HEFRA_STATUS_DEVICE_ERROR;
  x += y + ds->constants[0];
  std::memcpy(ds->binding_ptrs[0], &x, 8);
  return 0;
}
B raw_parameter(uint64_t value, unsigned slot_bytes = 8, unsigned copy_bytes = 8) {
  uint8_t hash[32];
  OK(hefra_bundle_sha256(reinterpret_cast<const uint8_t *>(&value), 8, hash));
  std::string hex;
  const char digits[] = "0123456789abcdef";
  for (auto b : hash) {
    hex += digits[b >> 4];
    hex += digits[b & 15];
  }
  return text(
      std::string(R"({"entries":[{"byte_length":"8","content_id":")") + hex +
      R"(","scope":"raw","slot_bytes":")" + std::to_string(slot_bytes) +
      R"(","spans":[{"byte_length":")" + std::to_string(copy_bytes) +
      R"(","dst_byte_offset":"0","src_byte_offset":"0"}]}],"feature_bits":"0","residue_format":"canonical_u64_le","version":1})");
}
void integrated_session() {
  static_assert(HEFRA_FEATURE_ROUTE_B_DUAL_PRIME == 1 && HEFRA_FEATURE_RNS_OPAQUE_CALL == 4);
  CHECK(hefra_runtime_abi_version() == HEFRA_RUNTIME_ABI_VERSION);
  HefraHostFnSignature init_sig{};
  CHECK(!hefra_register_host_fn("session_started", initialized, &init_sig, nullptr));
  const char *allow[]{"session_started",  "param.load",   "hal.upload",
                      "hal.dispatch.6.0", "hal.read_i64", "hal.download_like"};
  B imports{'H', 'I', 'M', '1', 0};
  add_import(imports, allow[0], {});
  add_import(imports, allow[1], {1, {}, 0, {}});
  add_import(imports, allow[2], {2, {V}, 0, {}});
  add_import(imports, allow[3], {1, {}, 0, {}});
  add_import(imports, allow[4], {2, {}, 1, {}});
  add_import(imports, allow[5], {2, {V}, 0, {V}});
  Fn init{0, 0, {}, {}, {HEFRA_VM_CALL_IMPORT, 0, HEFRA_VM_RETURN}};
  Fn run{1, 3, {V, V}, {1, {V}, 1, {V}}, {}};
  constant(run.body, 1, 0);
  append(run.body, {HEFRA_VM_CALL_IMPORT,
                    1,
                    1,
                    HEFRA_VM_CALL_IMPORT,
                    2,
                    1,
                    1,
                    0,
                    HEFRA_VM_CALL_IMPORT,
                    3,
                    0,
                    HEFRA_VM_CALL_IMPORT,
                    4,
                    1,
                    1,
                    2,
                    HEFRA_VM_CALL_IMPORT,
                    5,
                    1,
                    1,
                    0,
                    1,
                    HEFRA_VM_RETURN,
                    2,
                    1});
  Fn fire{1, 1, {V}, {1, {V}, 1, {V}}, {HEFRA_VM_CALL_IMPORT, 3, 0, HEFRA_VM_RETURN, 0, 0}};
  auto code = module({init, run, fire}, 0);
  auto plan = [](const char *arena) {
    return text(
        std::string(
            R"({"exec_meta_ids":[6],"feature_bits":"0","imports_id":4,"numerical_status":"Unknown","param_index_id":9,"residue_format":"canonical_u64_le","resources":{"arena_alignment":64,"arena_bytes":")") +
        arena +
        R"(","device_kind":"cpu","event_capacity":2,"queue_count":2,"staging_chunk_bytes":"4","staging_chunks":2,"target_sm":0,"workspace_bytes":"16"},"version":1,"vm_code_id":3})");
  };
  uint64_t weight = 5;
  auto param = raw_parameter(weight);
  auto manifest = bundle({{HEFRA_SECTION_PARAM_INDEX, 25, param}});
  auto exec = text(R"({"feature_bits":"0","residue_format":"canonical_u64_le","version":1})");
  B index;
  word(index, 2);
  word(index, 10);
  std::vector<Section> records{{1, 1, index},   {2, 2, plan("4")}, {2, 10, plan("8")}, {3, 3, code},
                               {4, 4, imports}, {6, 6, exec},      {9, 9, param}};
  auto file = bundle(records);
  uint8_t digest[32];
  OK(hefra_bundle_sha256(file.data(), file.size(), digest));
  // Deployment owns the path/manifest, not PLAN_META. Verify with an immutable
  // read handle; remove the publisher's handle before the first invocation.
  auto *tmp = std::tmpfile();
  CHECK(tmp && std::fwrite(&weight, 8, 1, tmp) == 1 && !std::fflush(tmp));
  std::string path = "/proc/self/fd/" + std::to_string(fileno(tmp));
  HefraSessionMount mount{path.c_str(), 0, HEFRA_FORMAT_RAW_BYTES};
  uint8_t access[]{HEFRA_BINDING_RW, HEFRA_BINDING_RO},
      formats[]{HEFRA_FORMAT_CANONICAL_U64_LE, HEFRA_FORMAT_RAW_BYTES};
  uint32_t align[]{8, 8};
  HefraCpuKernelMeta native{"sum", kernel, 2, 1, access, formats, align, {1, 1, 1}, 0, 0, 0, nullptr};
  HefraCpuExportTable table{1, sizeof(table), 123, 1, 0, &native};
  HefraSessionBinding bindings[]{{0, HEFRA_FORMAT_CANONICAL_U64_LE, 0, 8, 8, 0, 0, 0},
                                 {2, HEFRA_FORMAT_RAW_BYTES, 0, 8, 8, 0, 0, 0}};
  HefraSessionKernel contract{{1, 1, 1}, {1, 1, 1}, 0,       1,
                              1,         2,         bindings}; // dispatch on queue 1, transfers on 0
  HefraSessionExecutable sidecar{6, 1, &contract, &table, nullptr};
  HefraPlanDeployment deployments[2]{};
  for (unsigned i = 0; i < 2; ++i) {
    auto &d = deployments[i];
    d.plan_id = i ? 10 : 2;
    d.cpu_target_hash = 123;
    d.exec_count = 1;
    d.executables = &sidecar;
    d.manifest_bytes = manifest.data();
    d.manifest_size = manifest.size();
    d.manifest_id = 25;
    d.mount_count = 1;
    d.mounts = &mount;
  }
  HefraSessionOptions opts{1, offsetof(HefraSessionOptions, domain_count), 0, 2, 6, allow, digest, 2, 0,
                           deployments, UINT32_MAX, 0, nullptr}; // legacy size: tail must not be read
  HefraSession *s = nullptr;
  auto reject_open = [&] {
    CHECK(hefra_session_open(file.data(), file.size(), &opts, &s).code && !s && !initializations);
  };
  reject_open(); // forced undersized arena: no fallback, no initializer
  opts.force_plan_id = 10;
  digest[0] ^= 1;
  reject_open();
  digest[0] ^= 1;
  opts.allow_count = 5;
  reject_open();
  opts.allow_count = 6;
  mount.binding_format = HEFRA_FORMAT_F64_LE;
  reject_open();
  mount.binding_format = HEFRA_FORMAT_RAW_BYTES;
  deployments[1].cpu_target_hash = 999;
  reject_open();
  deployments[1].cpu_target_hash = 123;
  // Disagree with an independently supplied manifest. Never trust a path
  // merely because its ordinal or stat size happens to match this plan.
  auto other_param = raw_parameter(weight + 1);
  auto other = bundle({{HEFRA_SECTION_PARAM_INDEX, 25, other_param}});
  deployments[1].manifest_bytes = other.data();
  deployments[1].manifest_size = other.size();
  reject_open();
  deployments[1].manifest_bytes = manifest.data();
  deployments[1].manifest_size = manifest.size();
  records[3].data.back() = 250;
  auto bad_code = bundle(records);
  uint8_t bad_digest[32];
  OK(hefra_bundle_sha256(bad_code.data(), bad_code.size(), bad_digest));
  opts.bundle_sha256 = bad_digest;
  CHECK(hefra_session_open(bad_code.data(), bad_code.size(), &opts, &s).code && !s && !initializations);
  opts.bundle_sha256 = digest;
  opts.force_plan_id = 0;
  OK(hefra_session_open(file.data(), file.size(), &opts, &s));
  CHECK(initializations == 1 && s);
  std::fclose(tmp);
  B{}.swap(file);
  B{}.swap(manifest); // successful session must own everything it uses
  HefraSessionStats stats{};
  OK(hefra_session_inspect(s, &stats));
  CHECK(stats.plan_id == 10 && stats.candidates_tried == 2 && stats.arena_bytes == 8 &&
        stats.workspace_bytes == 16 && stats.slot_bytes == 8 && stats.staging_bytes == 8 &&
        stats.file_bytes_read == 0 && stats.live_allocations == 3 && stats.free_events == 2 &&
        !stats.quarantined);
  auto invoke = [&](int64_t value) {
    auto in = view(uint32_t(value));
    auto *p = in.get();
    HefraVmRef *out = nullptr;
    int64_t result = 0;
    HefraHostCallArgs args{&value, 1, &p, 1, &result, 1, &out, 1};
    OK(hefra_session_invoke(s, 1, &args));
    CHECK(out && out != p && first(out) == 2 * value + weight && uint64_t(result) == 2 * value + weight &&
          first(p) == value);
    return Ref(out, hefra_vm_ref_release);
  };
  Ref kept = invoke(7);
  std::vector<std::thread> callers;
  for (int n = 0; n < 4; ++n)
    callers.emplace_back([&, n] {
      for (int i = 0; i < 4; ++i) invoke(10 * n + i);
    });
  for (auto &t : callers) t.join();
  OK(hefra_session_inspect(s, &stats));
  CHECK(stats.invocations_completed == 17 && stats.file_bytes_read == 17 * 8 &&
        stats.parameter_loads == 17 && stats.dispatch_submissions == 17);
  auto input = kept.get();
  int64_t value = 777, result = 911;
  HefraVmRef *out = nullptr;
  HefraHostCallArgs args{&value,  1, &input, 1,
                         &result, 1, &out,   1}; // async kernel fails AFTER the VM returns
  CHECK(hefra_session_invoke(s, 2, &args).code == HEFRA_STATUS_DEVICE_ERROR && result == 911 && !out);
  OK(hefra_session_inspect(s, &stats));
  CHECK(stats.quarantined && stats.invocations_completed == 17);
  value = 1;
  CHECK(hefra_session_invoke(s, 1, &args).code && !out);
  CHECK(hefra_session_close(s).code == HEFRA_STATUS_DEVICE_ERROR);
  OK(hefra_session_close(s));
  CHECK(hefra_session_invoke(s, 2, &args).code);
  hefra_session_destroy(s);
  CHECK(first(kept.get()) == 19);
}

void multirank_session() {
  // Non-dense logical IDs in non-sorted order. Only rank 4 loads the weight.
  // Reduce into separate workspaces, then gather the un-reduced operands to
  // prove both the rank-local dispatch/copy isolation and the wire rank order.
  const char *allow[]{"param.load.rank.4",        "hal.upload.rank.17",      "hal.upload.rank.4",
                      "hal.dispatch.6.0.rank.17", "hal.dispatch.6.0.rank.4", "hal.collective.0",
                      "hal.copy.rank.4",          "hal.read_i64.rank.4",     "hal.collective.1",
                      "hal.read_i64.rank.17"};
  B imports{'H', 'I', 'M', '1', 0};
  for (int i = 0; i < 10; ++i) {
    Sig sig;
    if (i == 0 || i == 3 || i == 4) sig.ia = 1;
    if (i == 1 || i == 2) sig = {2, {V}, 0, {}};
    if (i == 6) sig.ia = 5;
    if (i == 7 || i == 9) sig = {2, {}, 1, {}};
    add_import(imports, allow[i], sig);
  }
  Fn run{1, 7, {V, V}, {0, {V, V}, 3, {}}, {}};
  constant(run.body, 0, 0);
  constant(run.body, 1, 1);
  constant(run.body, 2, 8);
  constant(run.body, 3, 16);
  auto call = [&](B instruction) {
    run.body.push_back(HEFRA_VM_CALL_IMPORT);
    append(run.body, instruction);
  };
  call({0, 0});       // load rank 4's slot
  call({1, 0, 0, 0}); // distinct host inputs -> local arenas
  call({2, 0, 0, 1});
  call({3, 1});             // rank 17: x + 0 + 1
  call({4, 1});             // rank 4:  y + weight + 1
  call({5});                // all_reduce_mod into workspace[0]
  call({6, 1, 0, 1, 3, 2}); // copy reduced word to workspace[16]
  call({7, 1, 3, 4});
  call({8}); // all_gather into workspace[0..16)
  call({7, 1, 0, 5});
  call({9, 1, 2, 6});
  append(run.body, {HEFRA_VM_RETURN, 4, 5, 6});
  auto make_plan = [](std::string ranks, std::string transport) {
    return text(
        std::string(
            R"({"exec_meta_ids":[6],"feature_bits":"0","imports_id":4,"numerical_status":"Unknown","param_index_id":9,"residue_format":"canonical_u64_le","resources":{"arena_alignment":64,"arena_bytes":"8","device_kind":"cpu","event_capacity":3,"logical_ranks":)") +
        ranks +
        R"(,"queue_count":2,"staging_chunk_bytes":"4","staging_chunks":2,"target_sm":0,"transport":")" +
        transport + R"(","workspace_bytes":"24"},"version":1,"vm_code_id":3})");
  };
  B index;
  word(index, 2);
  uint64_t weight = 5;
  auto param = raw_parameter(weight);
  auto exec = text(R"({"feature_bits":"0","residue_format":"canonical_u64_le","version":1})");
  auto file = bundle({{1, 1, index},
                      {2, 2, make_plan("[17,4]", "host_staged")},
                      {3, 3, module({run})},
                      {4, 4, imports},
                      {6, 6, exec},
                      {9, 9, param}});
  for (auto invalid : {make_plan("[]", "host_staged"), make_plan("[4,4]", "host_staged"),
                       make_plan("[17,4]", "p2p"), make_plan("[17,4]", "nccl")}) {
    // Include referenced sections so rejection is for topology, not an unresolved ID.
    HefraBundleSection sections[]{{2, 2, 8, invalid.data(), invalid.size()},
                                  {6, 6, 8, exec.data(), exec.size()},
                                  {4, 4, 8, nullptr, 0},
                                  {3, 3, 8, index.data(), index.size()},
                                  {9, 9, 8, param.data(), param.size()}};
    uint8_t *p = nullptr;
    size_t n;
    CHECK(hefra_bundle_serialize(sections, 5, &p, &n).code && !p);
  }
  auto *tmp = std::tmpfile();
  CHECK(tmp && std::fwrite(&weight, 8, 1, tmp) == 1 && !std::fflush(tmp));
  auto path = "/proc/self/fd/" + std::to_string(fileno(tmp));
  HefraSessionMount mount{path.c_str(), 0, HEFRA_FORMAT_RAW_BYTES};
  auto manifest = bundle({{9, 25, param}});
  uint8_t access[]{HEFRA_BINDING_RW, HEFRA_BINDING_RO},
      formats[]{HEFRA_FORMAT_CANONICAL_U64_LE, HEFRA_FORMAT_RAW_BYTES};
  uint32_t align[]{8, 8};
  HefraCpuKernelMeta native{"sum", kernel, 2, 1, access, formats, align, {1, 1, 1}, 0, 0, 0, nullptr};
  HefraCpuExportTable table{1, sizeof(table), 123, 1, 0, &native};
  HefraSessionBinding bindings[]{{0, HEFRA_FORMAT_CANONICAL_U64_LE, 0, 8, 8, 0, 0, 0},
                                 {2, HEFRA_FORMAT_RAW_BYTES, 0, 8, 8, 0, 0, 0}};
  HefraSessionKernel contract{{1, 1, 1}, {1, 1, 1}, 0, 1, 1, 2, bindings};
  HefraSessionExecutable sidecar{6, 1, &contract, &table, nullptr};
  HefraPlanDeployment deployment{2, 1, &sidecar, 123, {}, manifest.data(), manifest.size(), 25, 1, &mount};
  HefraSessionRank ranks[]{{17, {42}}, {4, {37}}};
  HefraCollectiveOperand operands[]{{0, 1, 0, 0}, {0, 1, 0, 0}};
  uint64_t q = 17;
  HefraSessionCollective groups[]{{HEFRA_COLLECTIVE_ALL_REDUCE_MOD, 0, 1, 2, 1, &q, operands},
                                  {HEFRA_COLLECTIVE_ALL_GATHER, 0, 1, 2, 1, nullptr, operands}};
  HefraDomainDeployment domain{2, 2, ranks, 2, 0, groups};
  uint8_t digest[32];
  OK(hefra_bundle_sha256(file.data(), file.size(), digest));
  HefraSessionOptions opts{1, sizeof(opts), 0, 2, 10, allow, digest, 1, 0, &deployment, 1, 0, &domain};
  HefraSession *s = nullptr;
  auto reject = [&] { CHECK(hefra_session_open(file.data(), file.size(), &opts, &s).code && !s); };
  std::swap(ranks[0], ranks[1]);
  reject();
  std::swap(ranks[0], ranks[1]);
  ranks[1].uuid[0] = 42;
  reject();
  ranks[1].uuid[0] = 37;
  operands[1].recv_resource = 0;
  reject();
  operands[1].recv_resource = 1;
  operands[1].recv_offset = 16;
  reject();
  operands[1].recv_offset = 0;
  opts.domain_count = 0;
  reject();
  opts.domain_count = 1;
  opts.deployment_count = 0;
  opts.bundle_sha256 = nullptr;
  CHECK(hefra_session_open(file.data(), file.size(), &opts, &s).code == HEFRA_STATUS_INVALID_ARGUMENT &&
        !s);
  opts.bundle_sha256 = digest;
  opts.deployment_count = 1;
  OK(hefra_session_open(file.data(), file.size(), &opts, &s));
  std::fclose(tmp);
  B{}.swap(file);
  B{}.swap(manifest);
  q = 3; // no borrowed modulus/operand arrays after open
  operands[0].recv_offset = UINT64_MAX;
  HefraSessionInspection info{};
  OK(hefra_session_inspect_full(s, &info));
  CHECK(info.rank_count == 2 && info.transport == HEFRA_PLAN_HOST_STAGED &&
        info.stats.live_allocations == 6 && info.stats.arena_bytes == 16 &&
        info.stats.workspace_bytes == 48 && info.stats.slot_bytes == 16 && info.stats.staging_bytes == 8 &&
        !info.invocation_wall_ns && !info.stats.file_bytes_read);
  CHECK(info.validation_bytes_read == 0); // mount/validate may stat, never pread payloads
  auto x = view(8), y = view(6);
  HefraVmRef *in[]{x.get(), y.get()};
  uint64_t elapsed = 0;
  for (unsigned n = 1; n <= 2; ++n) {
    int64_t result[3]{};
    HefraHostCallArgs args{nullptr, 0, in, 2, result, 3, nullptr, 0};
    OK(hefra_session_invoke(s, 0, &args));
    CHECK(result[0] == 4 && result[1] == 9 && result[2] == 12);
    OK(hefra_session_inspect_full(s, &info));
    CHECK(info.stats.invocations_completed == n && info.stats.dispatch_submissions == 2 * n &&
          info.stats.parameter_loads == n && info.stats.file_bytes_read == 8 * n &&
          info.validation_bytes_read == 0 && info.invocation_wall_ns > elapsed &&
          info.collective_cpu_copy_bytes == 48 * n && !info.collective_local_d2d_bytes &&
          !info.collective_p2p_bytes && !info.collective_d2h_bytes && !info.collective_h2d_bytes &&
          !info.h2d_bytes && !info.d2h_bytes && !info.reserved_vram_bytes && !info.current_vram_bytes);
    elapsed = info.invocation_wall_ns;
  }
  OK(hefra_session_close(s));
  hefra_session_destroy(s);
}

// No CUDA SDK dependency in the VM test. To exercise the same session on a
// real device, supply HEFRA_TEST_SESSION_UUID (32 lowercase hex digits) and
// HEFRA_TEST_SESSION_SM (e.g. 89). A requested CUDA run must not fall back.
void staged_transfer_metrics() {
  const char *uuid = std::getenv("HEFRA_TEST_SESSION_UUID");
  const char *sm = std::getenv("HEFRA_TEST_SESSION_SM");
  CHECK(bool(uuid) == bool(sm));
  HefraSessionRank rank{0, {}};
  if (uuid) {
    CHECK(std::strlen(uuid) == 32);
    const char *digits = "0123456789abcdef";
    for (unsigned i = 0; i < 32; ++i) {
      auto p = std::strchr(digits, uuid[i]);
      CHECK(p);
      rank.uuid[i / 2] = (rank.uuid[i / 2] << 4) | uint8_t(p - digits);
    }
  }
  const char *allow[]{"param.load.rank.0", "hal.upload.rank.0", "hal.collective.0", "hal.read_i64.rank.0"};
  B imports{'H', 'I', 'M', '1', 0};
  add_import(imports, allow[0], {1, {}, 0, {}});
  add_import(imports, allow[1], {2, {V}, 0, {}});
  add_import(imports, allow[2], {});
  add_import(imports, allow[3], {2, {}, 1, {}});
  Fn init{0, 1, {}, {}, {}};
  constant(init.body, 0, 0);
  append(init.body, {HEFRA_VM_CALL_IMPORT, 0, 0, HEFRA_VM_RETURN});
  Fn run{1, 4, {V}, {1, {V}, 2, {}}, {}};
  constant(run.body, 1, 0);
  append(run.body, {HEFRA_VM_CALL_IMPORT, 1, 1, 0, 0, HEFRA_VM_CALL_IMPORT, 2});
  constant(run.body, 2, 1);
  append(run.body, {HEFRA_VM_CALL_IMPORT, 3, 2, 1, 3});
  constant(run.body, 2, 2);
  append(run.body, {HEFRA_VM_CALL_IMPORT, 3, 2, 1, 0, HEFRA_VM_RETURN, 3, 0});
  auto plan = text(
      std::string(
          R"({"feature_bits":"0","imports_id":4,"numerical_status":"Unknown","param_index_id":9,"residue_format":"canonical_u64_le","resources":{"arena_alignment":64,"arena_bytes":"8","device_kind":")") +
      (uuid ? "cuda" : "cpu") +
      R"(","event_capacity":2,"logical_ranks":[0],"queue_count":1,"staging_chunk_bytes":"4","staging_chunks":1,"target_sm":)" +
      (sm ? sm : "0") + R"(,"transport":"host_staged","workspace_bytes":"8"},"version":1,"vm_code_id":3})");
  B index;
  word(index, 2);
  uint64_t weight = 5;
  auto param = raw_parameter(weight, 24, 4); // copy 4, not the entire file (8) or slot (24)
  auto file =
      bundle({{1, 1, index}, {2, 2, plan}, {3, 3, module({init, run}, 0)}, {4, 4, imports}, {9, 9, param}});
  uint8_t digest[32];
  OK(hefra_bundle_sha256(file.data(), file.size(), digest));
  auto *tmp = std::tmpfile();
  CHECK(tmp && std::fwrite(&weight, 8, 1, tmp) == 1 && !std::fflush(tmp));
  auto path = "/proc/self/fd/" + std::to_string(fileno(tmp));
  HefraSessionMount mount{path.c_str(), 0, HEFRA_FORMAT_RAW_BYTES};
  auto manifest = bundle({{9, 25, param}});
  HefraPlanDeployment d{2, 0, nullptr, 0, {}, manifest.data(), manifest.size(), 25, 1, &mount};
  HefraCollectiveOperand op{0, 1, 0, 0};
  HefraSessionCollective group{HEFRA_COLLECTIVE_BROADCAST, 0, 1, 1, 1, nullptr, &op};
  HefraDomainDeployment domain{2, 1, &rank, 1, 0, &group};
  HefraSessionOptions opts{1, sizeof(opts), 0, 2, 4, allow, digest, 1, 0, &d, 1, 0, &domain};
  HefraSession *s = nullptr;
  OK(hefra_session_open(file.data(), file.size(), &opts, &s));
  std::fclose(tmp);
  HefraSessionInspection info{};
  OK(hefra_session_inspect_full(s, &info));
  CHECK(info.stats.file_bytes_read == 4 && info.validation_bytes_read == 0 &&
        info.stats.parameter_loads == 1 && !info.invocation_wall_ns && info.h2d_bytes == (uuid ? 4 : 0) &&
        !info.d2h_bytes && info.reserved_vram_bytes == (uuid ? 40 : 0) &&
        info.current_vram_bytes == info.reserved_vram_bytes);
  auto v = view(39);
  auto *ref = v.get();
  int64_t offset = 0, result[2]{};
  HefraHostCallArgs args{&offset, 1, &ref, 1, result, 2, nullptr, 0};
  OK(hefra_session_invoke(s, 1, &args));
  CHECK(result[0] == 39 && result[1] == 5);
  OK(hefra_session_inspect_full(s, &info));
  CHECK(info.h2d_bytes == (uuid ? 20 : 0) && info.d2h_bytes == (uuid ? 24 : 0) &&
        info.collective_h2d_bytes == (uuid ? 8 : 0) && info.collective_d2h_bytes == (uuid ? 8 : 0) &&
        info.collective_cpu_copy_bytes == (uuid ? 0 : 8) && info.stats.invocations_completed == 1 &&
        info.invocation_wall_ns > 0);
  auto before = info;
  offset = 7; // rejected upload: no planned bytes counted
  CHECK(hefra_session_invoke(s, 1, &args).code);
  OK(hefra_session_inspect_full(s, &info));
  CHECK(info.stats.quarantined && info.h2d_bytes == before.h2d_bytes &&
        info.d2h_bytes == before.d2h_bytes && info.invocation_wall_ns > before.invocation_wall_ns &&
        info.stats.invocations_completed == 1);
  OK(hefra_session_close(s));
  hefra_session_destroy(s);
}

void initializer_rollback() {
  B index;
  word(index, 2);
  word(index, 3);
  auto plan = [](unsigned code) {
    return text(
        std::string(
            R"({"feature_bits":"0","numerical_status":"Unknown","residue_format":"canonical_u64_le","version":1,"vm_code_id":)") +
        std::to_string(code) + "}");
  };
  Fn init{0, 1, {L}, {}, {}};
  constant(init.body, 0, 4);
  append(init.body,
         {HEFRA_VM_LIST_ALLOC, 0, 0, V, HEFRA_VM_RSTORE, 0, 0, HEFRA_VM_FAIL, HEFRA_STATUS_DEVICE_ERROR});
  Fn good{1, 1, {}, {1, {}, 1, {}}, {HEFRA_VM_RETURN, 0}};
  auto file = bundle({{1, 1, index},
                      {2, 2, plan(4)},
                      {2, 3, plan(5)},
                      {3, 4, module({init}, 0, 0, {L})},
                      {3, 5, module({good})}});
  HefraSession *s = nullptr;
  HefraSessionOptions opts{};
  opts.abi_version = 1;
  opts.struct_size = sizeof(opts);
  opts.force_plan_id = 2;
  CHECK(hefra_session_open(file.data(), file.size(), &opts, &s).code == HEFRA_STATUS_DEVICE_ERROR && !s);
  CHECK(!hefra_vm_live_refs());
  OK(hefra_session_open(file.data(), file.size(), nullptr, &s));
  HefraSessionStats stats{};
  OK(hefra_session_inspect(s, &stats));
  CHECK(stats.plan_id == 3 && stats.candidates_tried == 2 && !stats.live_allocations &&
        !hefra_vm_live_refs());
  OK(hefra_session_close(s));
  hefra_session_destroy(s);
}
} // namespace

int main() {
  registry_and_calls();
  builtin_alias_and_ordered_signature();
  static_export_analysis();
  buffer_registry_and_link();
  buffer_lists_and_errors();
  multiport_lists();
  CHECK(!hefra_vm_live_refs());
  cfg_and_limits();
  large_module_limits();
  globals_lists_and_parallel_edges();
  arithmetic();
  atomic_lifetime_and_alloc();
  integrated_session();
  multirank_session();
  staged_transfer_metrics();
  initializer_rollback();
  CHECK(!hefra_vm_live_refs());
  return 0;
}
