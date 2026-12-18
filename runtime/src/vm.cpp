#include "hefra_rt/vm.h"
#include "buffer_call.h"
#include "../profiler/trace.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
constexpr unsigned kRegs = 64, kFunctions = 32, kImports = 64;
constexpr unsigned kBufferRanks = 64; // PLAN_META logical_ranks bound, not VM register use
constexpr unsigned kInstructions = 1u << 18, kFuel = 1u << 21;
constexpr size_t kSection = 64u << 20, kPayload = 64u << 20;
std::atomic<uint64_t> live{0};

HefraStatus error(HefraStatusCode code, const char* message) noexcept {
  HefraStatus s{};
  s.code = code;
  std::snprintf(s.message, sizeof(s.message), "%s", message);
  return s;
}
void verify(bool ok, const char* why) {
  if (!ok)
    throw error(HEFRA_STATUS_VERIFICATION_FAILED, why);
}
void require(bool ok, const char* why) {
  if (!ok)
    throw error(HEFRA_STATUS_INVALID_ARGUMENT, why);
}
template <class F> HefraStatus guarded(F&& f) noexcept {
  try {
    f();
    return {};
  } catch (const HefraStatus& s) {
    return s;
  } catch (const std::bad_alloc&) {
    return error(HEFRA_STATUS_OUT_OF_MEMORY, "VM allocation failed");
  } catch (...) {
    return error(HEFRA_STATUS_INTERNAL, "unexpected runtime exception");
  }
}
bool valid_type(unsigned t) { return t >= HEFRA_REF_DEVICE && t <= HEFRA_REF_HOST_VIEW; }

// Native layout is never used to walk a wire section. memcpy is safe even for
// unaligned immediates (runtime.h requires a little-endian machine).
struct Reader {
  const uint8_t* p;
  size_t left;
  const uint8_t* take(size_t n) {
    verify(n <= left, "truncated VM section");
    const auto* start = p;
    if (n)
      p += n;
    left -= n;
    return start;
  }
  template <class T> T read() {
    T v;
    std::memcpy(&v, take(sizeof(T)), sizeof(T));
    return v;
  }
  uint8_t byte() { return read<uint8_t>(); }
  uint8_t count(unsigned max) {
    auto n = byte();
    verify(n <= max, "VM count exceeds limit");
    return n;
  }
  uint8_t type() {
    auto t = byte();
    verify(valid_type(t), "invalid ref type");
    return t;
  }
  void magic(const char* text) {
    verify(!std::memcmp(take(4), text, 4), "wrong VM section magic/version");
  }
  void end() const { verify(left == 0, "trailing bytes in VM section"); }
};
using Bytes = std::vector<uint8_t>;
Bytes types(Reader& r, unsigned count) {
  Bytes v;
  for (unsigned i = 0; i < count; ++i)
    v.push_back(r.type());
  return v;
}
struct Signature {
  unsigned ia, io;
  Bytes ra, ro;
  bool operator==(const Signature& s) const {
    return ia == s.ia && io == s.io && ra == s.ra && ro == s.ro;
  }
};
Signature signature(Reader& r) {
  auto ia = r.count(kRegs), ra = r.count(kRegs), io = r.count(kRegs), ro = r.count(kRegs);
  return {ia, io, types(r, ra), types(r, ro)};
}
bool valid_name(std::string_view name) {
  return !name.empty() && name.size() <= 255 &&
         std::all_of(name.begin(), name.end(), [](unsigned char c) {
           return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                  c == '_' || c == '.';
         });
}
bool builtin(std::string_view s) {
  return s.compare(0, 4, "hal.") == 0 || s.compare(0, 6, "param.") == 0;
}
bool buffer_name(const char* name) {
  return name && strnlen(name, 256) < 256 && valid_name(name) && !builtin(name);
}
bool buffer_dtype(uint32_t dtype) {
  return dtype == HEFRA_DTYPE_U32 || dtype == HEFRA_DTYPE_U64;
}
#ifdef HEFRA_ENFORCE_SELECTED_HOST_PREFIXES
// Generated from the selected LayerSpec extensions at build time. An empty
// selection is deliberately deny-all; there is no environment override.
// Standalone VMs have no Python bundle selection and retain their existing
// registration contract. In both cases link() requires a trusted allowlist.
bool selected_name(std::string_view name) {
  constexpr std::string_view prefixes[] = {
#include "HostFnPrefixes.inc"
    {} // sentinel; the generated include may be empty
  };
  for (auto prefix : prefixes)
    if (!prefix.empty() && name.size() > prefix.size() && name.substr(0, prefix.size()) == prefix)
      return true;
  return false;
}
#endif
struct Binding {
  Signature sig;
  HefraHostFn fn;
  void* data;
};
struct BufferBinding {
  uint32_t version, dtype;
  HefraHostFn fn;
  void* data;
};
struct Registry {
  std::mutex mutex;
  std::map<std::string, Binding> names;
  // Same namespace and lock, but never a source of VM imports or v1 lookups.
  std::map<std::string, BufferBinding> buffers;
};
Registry& registry() {
  static Registry r;
  return r;
}

size_t element_bytes(unsigned dtype) {
  switch (dtype) {
  case HEFRA_DTYPE_I64:
  case HEFRA_DTYPE_U64:
  case HEFRA_DTYPE_F64:
    return 8;
  case HEFRA_DTYPE_I32:
  case HEFRA_DTYPE_U32:
  case HEFRA_DTYPE_F32:
    return 4;
  case HEFRA_DTYPE_U8:
    return 1;
  default:
    return 0;
  }
}
bool view_size(unsigned dtype, unsigned rank, const int64_t* dims, size_t& bytes) {
  bytes = element_bytes(dtype);
  if (!bytes || rank > 8 || (rank && !dims))
    return false;
  for (unsigned i = 0; i < rank; ++i) {
    if (dims[i] < 0)
      return false;
    if (!dims[i])
      bytes = 0;
  }
  for (unsigned i = 0; i < rank; ++i) {
    if (bytes && uint64_t(dims[i]) > kPayload / bytes)
      return false;
    bytes *= uint64_t(dims[i]);
  }
  return true;
}
// Each call gets a unique, lifetime-safe identity for checking result freshness
// (stack addresses, freed object addresses and wrapping counters are not IDs).
struct CallIdentity {};
// inspect_host_view has no context parameter. Scope the writable capability
// to this synchronous callback, without changing shared view state (another
// module/thread may be inspecting the same input). Restore on nested calls.
thread_local const CallIdentity* active_call = nullptr;
struct CallScope {
  const CallIdentity* previous;
  explicit CallScope(const CallIdentity* id) : previous(std::exchange(active_call, id)) {}
  ~CallScope() { active_call = previous; }
};
struct HostView final : HefraVmRef {
  static void dispose(HefraVmRef* p) noexcept { delete static_cast<HostView*>(p); }
  HostView(size_t n, std::shared_ptr<CallIdentity> id)
      : HefraVmRef(HEFRA_REF_HOST_VIEW, dispose), storage(n), creator(std::move(id)) {}
  std::vector<uint8_t> storage;
  HefraHostBufferView desc{};
  std::shared_ptr<CallIdentity> creator;
};
const HostView* as_view(const HefraVmRef* p) {
  return p && p->type_id == HEFRA_REF_HOST_VIEW && p->destroy == HostView::dispose
             ? static_cast<const HostView*>(p)
             : nullptr;
}
void copy_ref(HefraVmRef*& dst, HefraVmRef* src) {
  hefra_vm_ref_retain(src);
  hefra_vm_ref_release(std::exchange(dst, src));
}
struct List final : HefraVmRef {
  static void dispose(HefraVmRef* p) noexcept { delete static_cast<List*>(p); }
  List(size_t n, uint8_t t, const HefraBufferShard* shards = nullptr)
      : HefraVmRef(HEFRA_REF_LIST, dispose), items(n), type(t), shards(shards) {}
  ~List() {
    for (auto* p : items)
      hefra_vm_ref_release(p);
  }
  std::vector<HefraVmRef*> items;
  uint8_t type;
  const HefraBufferShard* const shards; // non-null only for immutable callback lists
  std::mutex lock;
};
struct BufferCall {
  const HefraHostCallContext* context;
  uint32_t ranks;
  List src, dst;
};
bool callback_list(const HefraVmRef* p) {
  return p && p->destroy == List::dispose && static_cast<const List*>(p)->shards;
}
List& checked_list(HefraVmRef* p, int64_t index, uint8_t t) {
  require(p && p->destroy == List::dispose, "not a VM list");
  auto& l = *static_cast<List*>(p);
  require(t == l.type && uint64_t(index) < l.items.size(), "bad list element type or index");
  return l;
}

struct Shape {
  uint8_t dtype{}, rank{};
  std::array<int64_t, 8> dims{};
  size_t bytes{};
  bool matches(const HostView* view) const {
    if (!view)
      return false;
    const auto& d = view->desc;
    return d.dtype == dtype && d.rank == rank && d.byte_length == bytes && (bytes == 0 || d.data) &&
           std::equal(dims.begin(), dims.begin() + rank, d.shape);
  }
};
struct Import {
  Binding host;
  bool user;
  std::vector<Shape> in, out;
  HEFRA_TRACE(std::string trace_name{};)
};
std::vector<Shape> shapes(Reader& r, const Bytes& ts) {
  std::vector<Shape> out(ts.size());
  for (size_t i = 0; i < ts.size(); ++i)
    if (ts[i] == HEFRA_REF_HOST_VIEW) {
      auto& s = out[i];
      s.dtype = r.byte();
      s.rank = r.count(8);
      for (unsigned j = 0; j < s.rank; ++j)
        s.dims[j] = r.read<int64_t>();
      verify(view_size(s.dtype, s.rank, s.dims.data(), s.bytes), "invalid import view contract");
    }
  return out;
}
std::vector<Import> link(Reader r, const char *const *allow, size_t count, const hefra::rt::VmBuiltin *locals,
                         size_t nlocals) {
  require(count <= kImports && (!count || allow), "invalid import allowlist");
  std::set<std::string> names;
  for (size_t i = 0; i < count; ++i) {
    require(allow[i] && strnlen(allow[i], 256) < 256 && valid_name(allow[i]),
            "invalid allowed name");
    names.emplace(allow[i]);
  }
  require(!nlocals || locals, "missing Session bindings");
  std::map<std::string, const hefra::rt::VmBuiltin*> required_hosts;
  bool buffer_plan = false, view_plan = false;
  for (size_t i = 0; i < nlocals; ++i) {
    const auto& b = locals[i];
    require(b.name, "missing Session binding name");
    buffer_plan |= b.buffer_call;
    view_plan |= b.rns_dtype != 0;
    verify(!buffer_plan || !view_plan, "cannot mix buffer calls and v1 host views");
    if (b.buffer_call)
      verify(buffer_name(b.name) && b.fn && b.inputs == 3 && !b.outputs && !b.view_inputs &&
                 !b.view_outputs && !b.rns_dtype, "invalid Session buffer adapter");
    if (b.rns_dtype || b.buffer_call)
      verify(!builtin(b.name) && required_hosts.emplace(b.name, &b).second,
             "reserved or duplicate Session host import");
  }
  std::vector<Import> out;
  if (!r.left) {
    verify(required_hosts.empty(), "missing Session host import");
    return out;
  }
  r.magic("HIM1");
  auto n = r.count(kImports);
  auto& reg = registry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  for (unsigned i = 0; i < n; ++i) {
    auto len = r.byte();
    std::string name(reinterpret_cast<const char*>(r.take(len)), len);
    verify(valid_name(name) && names.erase(name), "unauthorized or duplicate import");
    auto sig = signature(r);
    Binding host{};
    const hefra::rt::VmBuiltin *local = nullptr;
    if (auto it = required_hosts.find(name); it != required_hosts.end()) {
      local = it->second;
      verify(!reg.names.count(name) && (local->buffer_call || !reg.buffers.count(name)),
             "ambiguous registered and Session host import");
      required_hosts.erase(it);
    } else if (locals && builtin(name)) {
      local = std::find_if(locals, locals + nlocals, [&](const auto &b){ return name == b.name; });
      if (local == locals + nlocals) throw error(HEFRA_STATUS_NOT_FOUND, "unknown session builtin");
    }
    if (local) {
      host = {{local->inputs, local->outputs, Bytes(local->view_inputs, HEFRA_REF_HOST_VIEW),
               Bytes(local->view_outputs, HEFRA_REF_HOST_VIEW)}, local->fn, local->user_data};
    } else {
      verify(!buffer_plan, "cannot mix buffer calls and registered v1 imports");
      auto it = reg.names.find(name);
      if (it == reg.names.end()) throw error(HEFRA_STATUS_NOT_FOUND, "unregistered import");
      host = it->second;
    }
    verify(sig == host.sig, "import signature mismatch");
    out.push_back({std::move(host), !builtin(name), shapes(r, sig.ra), shapes(r, sig.ro)});
    HEFRA_TRACE(out.back().trace_name = name;)
    if (local && local->view_output_bytes) {
      for (size_t j = 0; j < out.back().out.size(); ++j) {
        const auto &view = out.back().out[j];
        verify(view.rank == 1 && view.dtype == local->view_output_dtype && view.bytes == local->view_output_bytes[j],
               "result view disagrees with plan output span");
      }
    }
    if (local && local->rns_dtype) {
      const auto& im = out.back();
      const auto& a = im.in.at(0);
      const auto& b = im.out.at(0);
      verify(a.dtype == local->rns_dtype && a.rank == 3 && a.bytes && b.dtype == a.dtype &&
                 b.rank == a.rank && b.dims == a.dims, "embedded host import RNS view contract mismatch");
    }
  }
  verify(required_hosts.empty(), "Session host binding has no corresponding HIM1 import");
  r.end();
  return out;
}

struct Registers {
  Bytes ia, ra, io, ro;
};
struct Edge {
  uint32_t target;
  Registers regs;
};
struct Inst {
  uint8_t op;
  Registers regs;
  uint64_t imm = 0;
  std::vector<Edge> edges;
};
struct Function {
  bool exported;
  uint8_t ni;
  Bytes rt;
  Signature sig;
  uint32_t size;
  std::vector<Inst> body;
};
// Fixed contiguous storage doubles as call scratch. Only owned ref slots may
// be placed here. Unwinding on any error (including allocation failure) frees
// every populated slot. Borrowed inputs are gathered separately below.
struct Slots {
  std::array<int64_t, kRegs> i{};
  std::array<HefraVmRef*, kRegs> r{};
  Slots() = default;
  Slots(const Slots&) = delete;
  ~Slots() {
    for (auto* p : r)
      hefra_vm_ref_release(p);
  }
};
} // namespace

struct HefraVmModule {
  std::mutex admission;
  Slots globals;
  uint8_t ngi{}, init{};
  bool started = false, ready = false;
  Bytes grt;
  std::vector<uint64_t> rodata;
  std::vector<Import> imports;
  std::vector<Function> funcs;
};
// Borrowed within the synchronous host invocation only.
struct HefraRuntime {
  size_t& remaining;
  std::shared_ptr<CallIdentity> id;
  const BufferCall* buffers = nullptr;
};

HefraVmRef::HefraVmRef(HefraRefTypeId t, Destroy d) noexcept : type_id(t), destroy(d) {
  if (!valid_type(t) || !d)
    std::abort();
  live.fetch_add(1, std::memory_order_relaxed);
}
HefraVmRef::~HefraVmRef() { live.fetch_sub(1, std::memory_order_relaxed); }
extern "C" uint64_t hefra_vm_live_refs() { return live.load(std::memory_order_relaxed); }
extern "C" void hefra_vm_ref_retain(HefraVmRef* p) {
  // The two callback lists are scoped to a stack frame, never ref-owned.
  // Even a linked author using the VM entry points cannot take ownership.
  if (!p || callback_list(p))
    return;
  auto n = p->ref_count.load(std::memory_order_relaxed);
  do {
    if (n <= 0 || n == INT32_MAX)
      std::abort(); // never wrap or resurrect
  } while (!p->ref_count.compare_exchange_weak(n, n + 1, std::memory_order_relaxed));
}
extern "C" void hefra_vm_ref_release(HefraVmRef* p) {
  if (p && !callback_list(p)) {
    auto old = p->ref_count.fetch_sub(1, std::memory_order_acq_rel);
    if (old <= 0)
      std::abort();
    if (old == 1)
      p->destroy(p);
  }
}
extern "C" HefraRefTypeId hefra_vm_ref_type_of(const HefraVmRef* p) {
  return p ? p->type_id : HefraRefTypeId(HEFRA_REF_NULL);
}
extern "C" const char* hefra_register_host_fn(const char* name, HefraHostFn fn,
                                              const HefraHostFnSignature* s, void* data) noexcept {
  try {
    if (!name || strnlen(name, 256) >= 256 || !valid_name(name) || !fn || !s ||
        s->num_i64_args > kRegs || s->num_i64_rets > kRegs || s->num_ref_args > kRegs ||
        s->num_ref_rets > kRegs || (s->num_ref_args && !s->ref_arg_types) ||
        (s->num_ref_rets && !s->ref_ret_types))
      return "invalid host function registration";
#ifdef HEFRA_ENFORCE_SELECTED_HOST_PREFIXES
    if (!selected_name(name))
      return "host function name lacks a selected extension prefix";
#endif
    bool user = !builtin(name);
    auto copy = [&](const HefraRefTypeId* p, unsigned n, Bytes& out) {
      for (unsigned i = 0; i < n; ++i) {
        if (!valid_type(p[i]) || (user && p[i] != HEFRA_REF_HOST_VIEW))
          return false;
        out.push_back(uint8_t(p[i]));
      }
      return true;
    };
    Signature sig{s->num_i64_args, s->num_i64_rets, {}, {}};
    if (!copy(s->ref_arg_types, s->num_ref_args, sig.ra) ||
        !copy(s->ref_ret_types, s->num_ref_rets, sig.ro))
      return "invalid host function ref type";
    auto& reg = registry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    if (reg.buffers.count(name))
      return "conflicting buffer function registration";
    auto it = reg.names.find(name);
    if (it != reg.names.end())
      return it->second.fn == fn && it->second.sig == sig
                 ? nullptr
                 : "conflicting host function registration";
    reg.names.emplace(name, Binding{std::move(sig), fn, data});
    return nullptr;
  } catch (...) {
    return "could not register host function";
  }
}
extern "C" const char* hefra_lookup_host_fn(const char* name, const HefraHostFnSignature* s,
                                            HefraHostFn* fn, void** data) noexcept {
  if (!name || strnlen(name, 256) >= 256 || !s || !fn || !data ||
      (s->num_ref_args && !s->ref_arg_types) || (s->num_ref_rets && !s->ref_ret_types))
    return "invalid host function lookup";
  try {
    auto& reg = registry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    auto it = reg.names.find(name);
    if (it == reg.names.end()) return "unknown host function";
    const auto& entry = it->second;
    const auto& sig = entry.sig;
    if (s->num_i64_args != sig.ia || s->num_i64_rets != sig.io ||
        s->num_ref_args != sig.ra.size() || s->num_ref_rets != sig.ro.size() ||
        !std::equal(sig.ra.begin(), sig.ra.end(), s->ref_arg_types) ||
        !std::equal(sig.ro.begin(), sig.ro.end(), s->ref_ret_types))
      return "host function signature mismatch";
    *fn = entry.fn;
    *data = entry.data;
    return nullptr;
  } catch (...) {
    return "host function lookup failed";
  }
}
static const char* register_buffer(const char* name, HefraHostFn fn, uint32_t dtype, void* data,
                                   uint32_t version) noexcept {
  try {
    if (!buffer_name(name) || !fn || !buffer_dtype(dtype) ||
        (version == HEFRA_BUFFER_CALL_ABI_VERSION_V3 && !hefra::rt::buffer_symbol(name)))
      return "invalid buffer function registration";
#ifdef HEFRA_ENFORCE_SELECTED_HOST_PREFIXES
    if (!selected_name(name))
      return "buffer function name lacks a selected extension prefix";
#endif
    auto& reg = registry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    if (reg.names.count(name))
      return "conflicting host function registration";
    const auto& entry = reg.buffers.emplace(name, BufferBinding{version, dtype, fn, data}).first->second;
    return entry.fn == fn && entry.dtype == dtype && entry.version == version
               ? nullptr : "conflicting buffer function registration";
  } catch (...) {
    return "could not register buffer function";
  }
}
extern "C" const char* hefra_register_buffer_fn(const char* name, HefraHostFn fn, uint32_t dtype,
                                                void* data) noexcept {
  return register_buffer(name, fn, dtype, data, HEFRA_BUFFER_CALL_ABI_VERSION);
}
extern "C" const char* hefra_register_buffer_fn_v3(const char* name, HefraHostFn fn, uint32_t dtype,
                                                   void* data) noexcept {
  return register_buffer(name, fn, dtype, data, HEFRA_BUFFER_CALL_ABI_VERSION_V3);
}
HefraStatus hefra::rt::lookup_buffer_fn(const char* name, uint32_t dtype, HefraHostFn& fn, void*& data) {
  return lookup_buffer_fn(name, dtype, fn, data, HEFRA_BUFFER_CALL_ABI_VERSION);
}
HefraStatus hefra::rt::lookup_buffer_fn(const char* name, uint32_t dtype, HefraHostFn& fn, void*& data,
                                        uint32_t version) {
  fn = nullptr;
  data = nullptr;
  return guarded([&] {
    require(buffer_name(name) && buffer_dtype(dtype) && (version == HEFRA_BUFFER_CALL_ABI_VERSION ||
                version == HEFRA_BUFFER_CALL_ABI_VERSION_V3), "invalid buffer function lookup");
    auto& reg = registry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    verify(!reg.names.count(name), "host function ABI mismatch");
    auto it = reg.buffers.find(name);
    if (it == reg.buffers.end())
      throw error(HEFRA_STATUS_NOT_FOUND, "unregistered buffer function");
    verify(it->second.version == version, "buffer function ABI mismatch");
    verify(it->second.dtype == dtype, "buffer function dtype mismatch");
    fn = it->second.fn;
    data = it->second.data;
  });
}
extern "C" int32_t hefra_vm_inspect_host_view(const HefraVmRef* p, HefraHostBufferView* out) {
  if (auto* v = as_view(p); v && out) {
    *out = v->desc;
    return 1;
  }
  return 0;
}
namespace {
HefraVmRef* allocate_view(HefraRuntime* rt, uint32_t dtype, uint32_t rank, const int64_t* dims,
                          HefraHostBufferView* out) noexcept {
  size_t n;
  if (!rt || !out || !view_size(dtype, rank, dims, n) || n > rt->remaining)
    return nullptr;
  try {
    auto v = std::make_unique<HostView>(n, rt->id);
    auto& d = v->desc;
    d.struct_size = sizeof(d);
    d.rank = rank;
    d.dtype = dtype;
    d.byte_length = n;
    d.is_writable = 1;
    d.data = v->storage.data();
    if (rank)
      std::copy_n(dims, rank, d.shape);
    rt->remaining -= n;
    *out = d;
    return v.release();
  } catch (...) {
    return nullptr;
  }
}
int32_t inspect_user_view(const HefraVmRef* p, HefraHostBufferView* out) {
  auto* v = as_view(p);
  if (!out || !v)
    return 0;
  *out = v->desc;
  out->is_writable = active_call && v->creator.get() == active_call;
  return 1;
}
} // namespace
extern "C" HefraVmRef* hefra_vm_alloc_host_view(uint32_t dtype, uint32_t rank, const int64_t* dims,
                                                HefraHostBufferView* out) {
  size_t remaining = kPayload;
  HefraRuntime rt{remaining, {}};
  return allocate_view(&rt, dtype, rank, dims, out);
}

namespace {
using Mask = uint64_t;
Mask mask(const Bytes& regs) {
  Mask m = 0;
  for (auto index : regs)
    m |= Mask(1) << index;
  return m;
}
Mask prefix(unsigned n) { return n == 64 ? ~Mask(0) : (Mask(1) << n) - 1; }
void distinct(const Bytes& regs) {
  Mask seen = 0;
  for (auto r : regs) {
    Mask bit = Mask(1) << r;
    verify(!(seen & bit), "duplicate destination register");
    seen |= bit;
  }
}
struct Decode {
  Reader& r;
  const Function& f;
  uint8_t index(Bytes& v, size_t limit) {
    auto x = r.byte();
    verify(x < limit, "register index out of bounds");
    v.push_back(x);
    return x;
  }
  uint8_t integer(Bytes& v) { return index(v, f.ni); }
  uint8_t ref(Bytes& v, uint8_t expected = 0) {
    auto reg = index(v, f.rt.size());
    verify(!expected || f.rt[reg] == expected, "ref register type mismatch");
    return f.rt[reg];
  }
  void list(Bytes& is, Bytes& rs, unsigned n, const Bytes& ts) {
    for (unsigned i = 0; i < n; ++i)
      integer(is);
    for (auto t : ts)
      ref(rs, t);
  }
  Edge edge() {
    Edge e{r.read<uint32_t>(), {}};
    auto ni = r.count(kRegs), nr = r.count(kRegs);
    auto& g = e.regs;
    for (unsigned j = 0; j < ni; ++j) {
      integer(g.io);
      integer(g.ia);
    }
    for (unsigned j = 0; j < nr; ++j) {
      auto t = ref(g.ro);
      ref(g.ra, t);
    }
    distinct(g.io);
    distinct(g.ro);
    return e;
  }
};
Inst decode(Reader& r, const HefraVmModule& m, unsigned fn) {
  const auto& f = m.funcs[fn];
  Decode d{r, f};
  Inst ins{r.byte(), {}, 0, {}};
  auto& g = ins.regs;
  switch (ins.op) {
  case HEFRA_VM_CONST:
    d.integer(g.io);
    ins.imm = r.read<uint64_t>();
    break;
  case HEFRA_VM_ADD:
  case HEFRA_VM_SUB:
  case HEFRA_VM_MUL:
  case HEFRA_VM_DIV:
  case HEFRA_VM_CMP:
    d.integer(g.io);
    d.integer(g.ia);
    d.integer(g.ia);
    if (ins.op == HEFRA_VM_CMP)
      ins.imm = r.count(5);
    break;
  case HEFRA_VM_SELECT:
    d.integer(g.io);
    for (int i = 0; i < 3; ++i)
      d.integer(g.ia);
    break;
  case HEFRA_VM_RETAIN: {
    auto t = d.ref(g.ro);
    d.ref(g.ra, t);
    break;
  }
  case HEFRA_VM_RELEASE:
    d.ref(g.ra);
    break;
  case HEFRA_VM_IS_NULL:
    d.integer(g.io);
    d.ref(g.ra);
    break;
  case HEFRA_VM_BR:
    ins.edges.push_back(d.edge());
    break;
  case HEFRA_VM_COND_BR:
    d.integer(g.ia);
    ins.edges.push_back(d.edge());
    ins.edges.push_back(d.edge());
    break;
  case HEFRA_VM_REPEAT:
    ins.imm = r.read<uint16_t>();
    verify(ins.imm && ins.imm <= 1024, "invalid repeat limit");
    ins.edges.push_back(d.edge());
    break;
  case HEFRA_VM_CALL:
  case HEFRA_VM_CALL_IMPORT: {
    ins.imm = r.byte();
    const Signature* s;
    if (ins.op == HEFRA_VM_CALL) {
      verify(ins.imm < m.funcs.size() && ins.imm > fn && ins.imm != m.init,
             "invalid or recursive call");
      s = &m.funcs[ins.imm].sig;
    } else {
      verify(ins.imm < m.imports.size(), "import ordinal out of bounds");
      s = &m.imports[ins.imm].host.sig;
    }
    d.list(g.ia, g.ra, s->ia, s->ra);
    d.list(g.io, g.ro, s->io, s->ro);
    distinct(g.io);
    distinct(g.ro);
    break;
  }
  case HEFRA_VM_RETURN:
    d.list(g.ia, g.ra, f.sig.io, f.sig.ro);
    break;
  case HEFRA_VM_FAIL:
    ins.imm = r.count(HEFRA_STATUS_INTERNAL);
    verify(ins.imm, "fail with OK status");
    break;
  case HEFRA_VM_LIST_ALLOC:
    d.ref(g.ro, HEFRA_REF_LIST);
    d.integer(g.ia);
    ins.imm = r.type();
    verify(ins.imm != HEFRA_REF_LIST, "nested lists forbidden");
    break;
  case HEFRA_VM_LIST_GET:
    verify(d.ref(g.ro) != HEFRA_REF_LIST, "nested lists forbidden");
    d.ref(g.ra, HEFRA_REF_LIST);
    d.integer(g.ia);
    break;
  case HEFRA_VM_LIST_SET:
    d.ref(g.ra, HEFRA_REF_LIST);
    d.integer(g.ia);
    verify(d.ref(g.ra) != HEFRA_REF_LIST, "nested lists forbidden");
    break;
  case HEFRA_VM_RODATA:
    d.integer(g.io);
    ins.imm = r.read<uint32_t>();
    verify(ins.imm < m.rodata.size(), "invalid rodata index");
    break;
  case HEFRA_VM_ILOAD:
  case HEFRA_VM_ISTORE:
    if (ins.op == HEFRA_VM_ILOAD)
      d.integer(g.io);
    ins.imm = r.byte();
    verify(ins.imm < m.ngi, "invalid i64 global index");
    if (ins.op == HEFRA_VM_ISTORE)
      d.integer(g.ia);
    break;
  case HEFRA_VM_RLOAD:
    d.ref(g.ro);
    ins.imm = r.byte();
    verify(ins.imm < m.grt.size() && m.grt[ins.imm] == f.rt[g.ro[0]], "invalid ref global load");
    break;
  case HEFRA_VM_RSTORE:
    ins.imm = r.byte();
    verify(ins.imm < m.grt.size(), "invalid ref global index");
    d.ref(g.ra, m.grt[ins.imm]);
    break;
  default:
    verify(false, "unknown VM opcode");
  }
  return ins;
}

struct Defined {
  Mask i, r;
  bool reached;
};
Defined transfer(const Registers& g, Defined in) {
  verify(!(mask(g.ia) & ~in.i) && !(mask(g.ra) & ~in.r), "read before definite assignment");
  return {in.i | mask(g.io), in.r | mask(g.ro), true};
}
// Forward CFG is a DAG. Intersect all predecessor facts at joins. Check each
// bounded backedge preserves the already-proven loop entry invariant. No
// instruction kills a definition: RELEASE defines a typed NULL.
void verify_body(Function& f, const std::vector<uint32_t>& offsets) {
  verify(!f.body.empty(), "empty function");
  std::vector<Defined> at(f.body.size());
  at[0] = {prefix(f.sig.ia), prefix(unsigned(f.sig.ra.size())), true};
  auto merge = [&](size_t pc, Defined s) {
    verify(pc < at.size(), "control falls off end of function");
    auto& a = at[pc];
    a = a.reached ? Defined{a.i & s.i, a.r & s.r, true} : s;
  };
  for (size_t pc = 0; pc < f.body.size(); ++pc) {
    auto& op = f.body[pc];
    verify(at[pc].reached, "unreachable instruction");
    auto after = transfer(op.regs, at[pc]);
    for (auto& edge : op.edges) {
      auto pos = std::lower_bound(offsets.begin(), offsets.end(), edge.target);
      verify(pos != offsets.end() && *pos == edge.target, "jump not to instruction boundary");
      edge.target = uint32_t(pos - offsets.begin());
      auto passed = transfer(edge.regs, after);
      if (op.op == HEFRA_VM_REPEAT) {
        verify(edge.target <= pc, "repeat must be a backedge");
        const auto& inv = at[edge.target];
        verify(!(inv.i & ~passed.i) && !(inv.r & ~passed.r),
               "backedge violates loop entry definitions");
      } else {
        verify(edge.target > pc, "unbounded backward jump");
        merge(edge.target, passed);
      }
    }
    if (op.op != HEFRA_VM_RETURN && op.op != HEFRA_VM_FAIL && op.op != HEFRA_VM_BR &&
        op.op != HEFRA_VM_COND_BR)
      merge(pc + 1, after);
  }
}
void parse_module(HefraVmModule& m, Reader code, Reader data) {
  verify(data.left % 8 == 0, "partial rodata word");
  while (data.left)
    m.rodata.push_back(data.read<uint64_t>());
  code.magic("HVM1");
  auto nf = code.count(kFunctions);
  verify(nf, "no functions");
  m.init = code.byte();
  verify(m.init == 255 || m.init < nf, "bad initializer ordinal");
  m.ngi = code.count(kRegs);
  m.grt = types(code, code.count(kRegs));
  for (unsigned i = 0; i < nf; ++i) {
    Function f{};
    f.exported = code.count(1);
    f.ni = code.count(kRegs);
    auto nr = code.count(kRegs);
    f.sig = signature(code);
    f.rt = types(code, nr);
    f.size = code.read<uint32_t>();
    verify(f.sig.ia <= f.ni && f.sig.ra.size() <= nr &&
               std::equal(f.sig.ra.begin(), f.sig.ra.end(), f.rt.begin()),
           "invalid function entry registers");
    if (i == m.init)
      verify(!f.exported && !f.sig.ia && !f.sig.io && f.sig.ra.empty() && f.sig.ro.empty(),
             "initializer must be private and void");
    m.funcs.push_back(std::move(f));
  }
  unsigned total = 0;
  for (unsigned i = 0; i < nf; ++i) {
    auto& f = m.funcs[i];
    Reader body{code.take(f.size), f.size};
    std::vector<uint32_t> offsets;
    while (body.left) {
      verify(++total <= kInstructions, "too many instructions");
      offsets.push_back(uint32_t(f.size - body.left));
      f.body.push_back(decode(body, m, i));
    }
    verify_body(f, offsets);
  }
  code.end();
}

struct Budget {
  unsigned fuel = kFuel;
  size_t bytes = kPayload;
};
struct Borrowed {
  std::array<int64_t, kRegs> i{};
  std::array<HefraVmRef*, kRegs> r{};
  Borrowed(const Slots& frame, const Registers& g) {
    for (size_t n = 0; n < g.ia.size(); ++n)
      i[n] = frame.i[g.ia[n]];
    for (size_t n = 0; n < g.ra.size(); ++n)
      r[n] = frame.r[g.ra[n]];
  }
};
void commit(Slots& frame, const Registers& g, Slots& results) noexcept {
  for (size_t n = 0; n < g.io.size(); ++n)
    frame.i[g.io[n]] = results.i[n];
  // First move every +1 into its destination. Old destination refs now belong
  // to results, whose destructor runs only after the last move.
  for (size_t n = 0; n < g.ro.size(); ++n)
    std::swap(frame.r[g.ro[n]], results.r[n]);
}
void invoke_checked(HefraHostFn fn, void* data, const HefraHostCallContext& ctx,
                    const HefraHostCallArgs& args) {
  HefraStatus status{};
  status.code = HEFRA_STATUS_INTERNAL;
  try {
    CallScope scope(ctx.runtime->id.get());
    fn(&ctx, &args, data, &status);
  } catch (...) {
    throw error(HEFRA_STATUS_INTERNAL, "host function threw across ABI");
  }
  status.message[sizeof(status.message) - 1] = 0;
  uint32_t code;
  static_assert(sizeof(code) == sizeof(status.code), "status layout");
  std::memcpy(&code, &status.code, sizeof(code));
  if (code > HEFRA_STATUS_INTERNAL)
    throw error(HEFRA_STATUS_INTERNAL, "invalid import status");
  if (code != HEFRA_STATUS_OK)
    throw status;
}
int32_t lookup_shard(const HefraHostCallContext* ctx, const HefraVmRef* ref, uint32_t port,
                     uint32_t rank, HefraBufferShard* out) {
  if (!ctx->runtime || !out) return 0;
  const auto* call = ctx->runtime->buffers;
  if (!call || ctx != call->context || (ref != &call->src && ref != &call->dst) || rank >= call->ranks)
    return 0;
  const auto& list = *static_cast<const List*>(ref);
  // Widen first, even for an invalid port index supplied by the author.
  const size_t index = size_t(port) * call->ranks + rank;
  if (index >= list.items.size() || list.items[index] != list.shards[index].buffer)
    return 0;
  *out = list.shards[index];
  return 1;
}
int32_t get_shard(const HefraHostCallContext* ctx, const HefraVmRef* ref, uint32_t rank,
                  HefraBufferShard* out) {
  return ctx && ctx->abi_version == HEFRA_BUFFER_CALL_ABI_VERSION &&
         ctx->struct_size == sizeof(HefraBufferCallContext) && lookup_shard(ctx, ref, 0, rank, out);
}
int32_t get_shard_v3(const HefraHostCallContext* ctx, const HefraVmRef* ref, uint32_t port,
                     uint32_t rank, HefraBufferShard* out) {
  return ctx && ctx->abi_version == HEFRA_BUFFER_CALL_ABI_VERSION_V3 &&
         ctx->struct_size == sizeof(HefraBufferCallContextV3) && lookup_shard(ctx, ref, port, rank, out);
}
void pin_shard(List& list, size_t index, bool write) {
  const auto& shard = list.shards[index];
  require(shard.is_writable == uint32_t(write), "buffer call access mismatch");
  if (!shard.limb_count) {
    require(!shard.buffer && !shard.data && !shard.span_bytes, "invalid empty buffer shard");
    return;
  }
  require(hefra_vm_ref_type_of(shard.buffer) == HEFRA_REF_BUFFER && shard.data &&
              shard.limb_indices && shard.span_bytes, "invalid buffer shard");
  // Each List temporarily owns one strong reference. Unwinding releases
  // partial lists even if a later port is invalid or the callback fails.
  copy_ref(list.items[index], const_cast<HefraVmRef*>(shard.buffer));
}
void invoke_lists(HefraHostFn fn, void* data, BufferCall& call, HefraHostCallContext& base,
                  uint32_t version, uint32_t size) {
  size_t remaining = 0; // no view allocation or ref ownership API
  HefraRuntime rt{remaining, {}, &call};
  base = {version, size, &rt, nullptr, nullptr, hefra_vm_ref_type_of, nullptr, nullptr};
  HefraVmRef* refs[] = {&call.src, &call.dst};
  const HefraHostCallArgs args{nullptr, 0, refs, 2, nullptr, 0, nullptr, 0};
  invoke_checked(fn, data, base, args);
}
void call_host(const Import& imp, Budget& budget, const Borrowed& in, Slots& out) {
  const auto& host = imp.host;
  const auto& s = host.sig;
  for (size_t j = 0; j < s.ra.size(); ++j) {
    require(hefra_vm_ref_type_of(in.r[j]) == s.ra[j], "import argument type mismatch or NULL");
    if (s.ra[j] == HEFRA_REF_HOST_VIEW)
      require(imp.in[j].matches(as_view(in.r[j])), "input view contract mismatch");
  }
  HefraRuntime rt{budget.bytes, imp.user ? std::make_shared<CallIdentity>() : nullptr};
  const HefraHostCallContext ctx{HEFRA_HOST_CALL_ABI_VERSION,
                                 sizeof(HefraHostCallContext),
                                 &rt,
                                 hefra_vm_ref_retain,
                                 hefra_vm_ref_release,
                                 hefra_vm_ref_type_of,
                                 imp.user ? inspect_user_view : hefra_vm_inspect_host_view,
                                 allocate_view};
  const HefraHostCallArgs args{in.i.data(),  s.ia, in.r.data(),  uint32_t(s.ra.size()),
                               out.i.data(), s.io, out.r.data(), uint32_t(s.ro.size())};
  invoke_checked(host.fn, host.data, ctx, args);
  for (size_t j = 0; j < s.ro.size(); ++j) {
    auto* p = out.r[j];
    require(hefra_vm_ref_type_of(p) == s.ro[j], "import result type mismatch or NULL");
    require(!callback_list(p), "borrowed buffer list cannot enter the VM");
    if (s.ro[j] == HEFRA_REF_HOST_VIEW) {
      auto* v = as_view(p);
      require(imp.out[j].matches(v) && v->desc.is_writable == 1, "output view contract mismatch");
      if (imp.user) {
        require(v->creator == rt.id, "user result not allocated by this call");
        require(std::find(out.r.begin(), out.r.begin() + j, p) == out.r.begin() + j,
                "aliased user outputs");
      }
    }
  }
}
int64_t as_signed(uint64_t x) noexcept {
  int64_t result;
  std::memcpy(&result, &x, sizeof(x));
  return result;
}
int64_t binary(const Inst& ins, int64_t a, int64_t b) {
  uint64_t u = uint64_t(a), v = uint64_t(b);
  switch (ins.op) {
  case HEFRA_VM_ADD:
    return as_signed(u + v);
  case HEFRA_VM_SUB:
    return as_signed(u - v);
  case HEFRA_VM_MUL:
    return as_signed(u * v);
  case HEFRA_VM_DIV:
    require(b && !(a == INT64_MIN && b == -1), "invalid signed division");
    return a / b;
  default:
    switch (ins.imm) {
    case 0:
      return a == b;
    case 1:
      return a != b;
    case 2:
      return a < b;
    case 3:
      return a <= b;
    case 4:
      return u < v;
    default:
      return u <= v;
    }
  }
}
void run(HefraVmModule& m, unsigned fn, Budget& budget, const int64_t* integers,
         HefraVmRef* const* refs, Slots& returned) {
  const auto& f = m.funcs[fn];
  Slots frame;
  for (unsigned j = 0; j < f.sig.ia; ++j)
    frame.i[j] = integers[j];
  for (size_t j = 0; j < f.sig.ra.size(); ++j)
    copy_ref(frame.r[j], refs[j]);
  std::vector<uint16_t> iterations(f.body.size());
  for (size_t pc = 0;;) {
    require(budget.fuel != 0, "VM instruction budget exhausted");
    --budget.fuel;
    const auto& ins = f.body[pc];
    const auto& g = ins.regs;
    auto src = [&](unsigned j) { return frame.i[g.ia[j]]; };
    auto ref = [&](unsigned j) { return frame.r[g.ra[j]]; };
    switch (ins.op) {
    case HEFRA_VM_CONST:
      frame.i[g.io[0]] = as_signed(ins.imm);
      break;
    case HEFRA_VM_ADD:
    case HEFRA_VM_SUB:
    case HEFRA_VM_MUL:
    case HEFRA_VM_DIV:
    case HEFRA_VM_CMP:
      frame.i[g.io[0]] = binary(ins, src(0), src(1));
      break;
    case HEFRA_VM_SELECT:
      frame.i[g.io[0]] = src(0) ? src(1) : src(2);
      break;
    case HEFRA_VM_RETAIN:
      copy_ref(frame.r[g.ro[0]], ref(0));
      break;
    case HEFRA_VM_RELEASE:
      copy_ref(frame.r[g.ra[0]], nullptr);
      break;
    case HEFRA_VM_IS_NULL:
      frame.i[g.io[0]] = ref(0) == nullptr;
      break;
    case HEFRA_VM_BR:
    case HEFRA_VM_COND_BR:
    case HEFRA_VM_REPEAT: {
      if (ins.op == HEFRA_VM_REPEAT && iterations[pc]++ == ins.imm) {
        iterations[pc] = 0;
        break;
      }
      const auto& e = ins.edges[ins.op == HEFRA_VM_COND_BR && !src(0) ? 1 : 0];
      Slots tmp;
      for (size_t j = 0; j < e.regs.ia.size(); ++j)
        tmp.i[j] = frame.i[e.regs.ia[j]];
      for (size_t j = 0; j < e.regs.ra.size(); ++j)
        copy_ref(tmp.r[j], frame.r[e.regs.ra[j]]);
      commit(frame, e.regs, tmp);
      pc = e.target;
      continue;
    }
    case HEFRA_VM_CALL:
    case HEFRA_VM_CALL_IMPORT: {
      Borrowed in(frame, g);
      Slots out; // distinct, zeroed result scratch
      if (ins.op == HEFRA_VM_CALL)
        run(m, unsigned(ins.imm), budget, in.i.data(), in.r.data(), out);
      else {
        HEFRA_TRACE(hefra::rt::profile::Import call(m.imports[ins.imm].trace_name.c_str(), fn, pc);)
        call_host(m.imports[ins.imm], budget, in, out);
      }
      commit(frame, g, out);
      break;
    }
    case HEFRA_VM_RETURN:
      for (size_t j = 0; j < g.ia.size(); ++j)
        returned.i[j] = src(j);
      for (size_t j = 0; j < g.ra.size(); ++j)
        copy_ref(returned.r[j], ref(j));
      return;
    case HEFRA_VM_FAIL:
      throw error(HefraStatusCode(ins.imm), "explicit VM failure");
    case HEFRA_VM_LIST_ALLOC: {
      auto n = uint64_t(src(0));
      require(n <= budget.bytes / sizeof(HefraVmRef*), "invalid list size or budget exhausted");
      auto* list = new List(n, uint8_t(ins.imm));
      budget.bytes -= n * sizeof(HefraVmRef*);
      hefra_vm_ref_release(std::exchange(frame.r[g.ro[0]], list));
      break;
    }
    case HEFRA_VM_LIST_GET: {
      auto index = src(0);
      auto& l = checked_list(ref(0), index, f.rt[g.ro[0]]);
      HefraVmRef* p;
      {
        std::lock_guard<std::mutex> lock(l.lock);
        p = l.items[index];
        hefra_vm_ref_retain(p);
      }
      hefra_vm_ref_release(std::exchange(frame.r[g.ro[0]], p));
      break;
    }
    case HEFRA_VM_LIST_SET: {
      auto index = src(0);
      auto& l = checked_list(ref(0), index, f.rt[g.ra[1]]);
      HefraVmRef* p = ref(1);
      {
        std::lock_guard<std::mutex> lock(l.lock);
        hefra_vm_ref_retain(p);
        std::swap(l.items[index], p);
      }
      hefra_vm_ref_release(p);
      break;
    }
    case HEFRA_VM_RODATA:
      frame.i[g.io[0]] = as_signed(m.rodata[ins.imm]);
      break;
    case HEFRA_VM_ILOAD:
      frame.i[g.io[0]] = m.globals.i[ins.imm];
      break;
    case HEFRA_VM_ISTORE:
      m.globals.i[ins.imm] = src(0);
      break;
    case HEFRA_VM_RLOAD:
      copy_ref(frame.r[g.ro[0]], m.globals.r[ins.imm]);
      break;
    case HEFRA_VM_RSTORE:
      copy_ref(m.globals.r[ins.imm], ref(0));
      break;
    default:
      std::abort(); // unreachable in the verified representation
    }
    ++pc;
  }
}
} // namespace

HefraStatus hefra::rt::invoke_buffer_fn(HefraHostFn fn, void* data, const HefraBufferCallContext& layout,
                                        const HefraBufferShard* src, const HefraBufferShard* dst) {
  return guarded([&] {
    require(fn && src && dst && layout.ncomp && layout.ring_degree && layout.basis_count &&
                layout.basis && layout.moduli && buffer_dtype(layout.dtype) && layout.rank_count &&
                layout.rank_count <= kBufferRanks, "invalid buffer call layout");
    auto context = layout;
    context.get_shard = get_shard;
    BufferCall call{&context.base, layout.rank_count,
                    {layout.rank_count, HEFRA_REF_BUFFER, src},
                    {layout.rank_count, HEFRA_REF_BUFFER, dst}};
    bool nonempty = false;
    for (uint32_t i = 0; i < layout.rank_count; ++i) {
      require(src[i].logical_rank == dst[i].logical_rank &&
                  bool(src[i].limb_count) == bool(dst[i].limb_count), "buffer call rank mismatch");
      if (src[i].limb_count) {
        require(src[i].buffer != dst[i].buffer, "in-place buffer call");
        nonempty = true;
      }
      pin_shard(call.src, i, false);
      pin_shard(call.dst, i, true);
    }
    require(nonempty, "all buffer shards are empty");
    invoke_lists(fn, data, call, context.base, HEFRA_BUFFER_CALL_ABI_VERSION, sizeof(context));
  });
}

HefraStatus hefra::rt::invoke_buffer_fn(HefraHostFn fn, void* data, const HefraBufferCallContextV3& layout,
                                        const HefraBufferShard* src, const HefraBufferShard* dst) {
  return guarded([&] {
    const auto ranks = layout.rank_count;
    require(fn && src && dst && ranks && ranks <= kBufferRanks && buffer_dtype(layout.dtype) &&
                layout.ring_degree >= 2 && !(layout.ring_degree & (layout.ring_degree - 1)) &&
                layout.inputs && layout.input_count && layout.input_count <= kMaxBufferPorts &&
                layout.outputs && layout.output_count && layout.output_count <= kMaxBufferPorts &&
                layout.params && layout.params_size && layout.params_size <= kMaxBufferParams &&
                strnlen(layout.params, size_t(layout.params_size) + 1) == layout.params_size,
            "invalid multiport buffer call layout");
    auto context = layout;
    context.get_shard = get_shard_v3;
    BufferCall call{&context.base, ranks,
                    {size_t(ranks) * layout.input_count, HEFRA_REF_BUFFER, src},
                    {size_t(ranks) * layout.output_count, HEFRA_REF_BUFFER, dst}};
    const uint64_t row = element_bytes(layout.dtype) * layout.ring_degree;
    // The bundle verifier checks arena offsets. At this final handoff also
    // check the actual subspans and port-major mapping supplied by the HAL.
    std::array<BufferAccess, 2 * kMaxBufferPorts> spans;
    for (uint32_t r = 0; r < ranks; ++r) {
      size_t used = 0;
      auto populate = [&](List& list, const HefraBufferPort* ports, uint32_t count, bool write) {
        for (uint32_t p = 0; p < count; ++p) {
          const auto& port = ports[p];
          require(port.ncomp && port.ncomp <= 3 && port.basis && port.moduli && port.basis_count &&
                      port.basis_count <= kMaxBufferBasis && port.scale_bits &&
                      port.scale_bits < UINT64_C(0x7ff0000000000000), "invalid buffer call port");
          const size_t index = size_t(p) * ranks + r;
          const auto& shard = list.shards[index];
          const auto limbs = (port.basis_count + ranks - 1 - r) / ranks;
          require(shard.logical_rank == src[r].logical_rank && shard.limb_count == limbs,
                  "buffer call port rank mismatch");
          pin_shard(list, index, write);
          if (!limbs) continue;
          const auto addr = reinterpret_cast<uintptr_t>(shard.data);
          const auto stride = shard.component_stride_bytes;
          const auto padded = (port.basis_count + ranks - 1) / ranks;
          require(shard.limb_stride_bytes == row && (stride == limbs * row || stride == padded * row) &&
                      shard.span_bytes == (port.ncomp - 1) * stride + limbs * row &&
                      addr <= UINTPTR_MAX - shard.span_bytes, "invalid buffer call strides or span");
          for (uint32_t i = 0; i < limbs; ++i)
            require(shard.limb_indices[i] == i * ranks + r, "invalid buffer call limb mapping");
          spans[used++] = {addr, addr + shard.span_bytes, write};
        }
      };
      populate(call.src, layout.inputs, layout.input_count, false);
      populate(call.dst, layout.outputs, layout.output_count, true);
      require(disjoint_buffer_writes(spans.data(), used), "overlapping writable buffer shards");
    }
    invoke_lists(fn, data, call, context.base, HEFRA_BUFFER_CALL_ABI_VERSION_V3, sizeof(context));
  });
}

HefraStatus hefra::rt::vm_prepare(const uint8_t *code, size_t nc, const uint8_t *imports, size_t ni,
                                  const uint8_t *data, size_t nd, const char *const *allow, size_t na,
                                  const VmBuiltin *locals, size_t nlocals, HefraVmModule **out) {
  return guarded([&] {
    require(out, "missing module output");
    *out = nullptr;
    require(code && (!ni || imports) && (!nd || data), "missing VM section");
    verify(nc <= kSection && ni <= kSection && nd <= kSection, "VM section exceeds limit");
    auto m = std::make_unique<HefraVmModule>();
    m->imports = link({imports, ni}, allow, na, locals, nlocals);
    parse_module(*m, {code, nc}, {data, nd});
    *out = m.release();
  });
}
bool hefra::rt::vm_uses_builtin(const HefraVmModule &m, decltype(VmBuiltin::fn) fn) {
  return std::any_of(m.imports.begin(), m.imports.end(),
                     [fn](const auto &i) { return !i.user && i.host.fn == fn; });
}
bool hefra::rt::vm_visit_static_builtins(const HefraVmModule &m, const VmBuiltinVisitor &visit) {
  const Function *entry = nullptr;
  for (const auto &f : m.funcs) {
    if (!f.exported) continue;
    if (entry) return false; // no entry ordinal is selected at Session open
    entry = &f;
  }
  if (!entry) return false;
  std::array<uint64_t, kRegs> regs{}, args{};
  Mask known = 0;
  for (const auto &op : entry->body) {
    const auto &g = op.regs;
    if (op.op == HEFRA_VM_CONST) {
      regs[g.io[0]] = op.imm;
      known |= mask(g.io);
    } else if (op.op == HEFRA_VM_CALL_IMPORT) {
      const auto &im = m.imports[op.imm];
      if (!im.user) {
        if (mask(g.ia) & ~known) return false;
        for (size_t j = 0; j < g.ia.size(); ++j) args[j] = regs[g.ia[j]];
        if (!visit(im.host.fn, im.host.data, args.data())) return false;
      }
      known &= ~mask(g.io); // results may overwrite previously constant registers
    } else if (op.op == HEFRA_VM_RETURN) {
      return true;
    } else if (op.op != HEFRA_VM_RELEASE && op.op != HEFRA_VM_RETAIN) {
      return false; // including branches, repeats, private calls and computed indices
    }
  }
  return false;
}
HefraStatus hefra::rt::vm_initialize(HefraVmModule *m) {
  return guarded([&] {
    require(m, "missing module");
    std::lock_guard<std::mutex> gate(m->admission);
    require(!m->started, "initializer already attempted");
    m->started = true;
    if (m->init != 255) {
      Budget b;
      Slots none;
      run(*m, m->init, b, nullptr, nullptr, none);
    }
    m->ready = true;
  });
}
extern "C" HefraStatus hefra_vm_load(const uint8_t *code, size_t nc, const uint8_t *imports, size_t ni,
                                     const uint8_t *data, size_t nd, const char *const *allow, size_t na,
                                     HefraVmModule **out) {
  auto s = hefra::rt::vm_prepare(code, nc, imports, ni, data, nd, allow, na, nullptr, 0, out);
  if (!s.code && (s = hefra::rt::vm_initialize(*out)).code) delete std::exchange(*out, nullptr);
  return s;
}
extern "C" HefraStatus hefra_vm_execute(HefraVmModule *m, uint32_t ordinal, const HefraHostCallArgs *args) {
  return guarded([&] {
    require(m && args && ordinal < m->funcs.size() && m->funcs[ordinal].exported,
            "invalid VM entry");
    const auto& s = m->funcs[ordinal].sig;
    auto& a = *args;
    require(a.num_i64_args == s.ia && a.num_i64_rets == s.io && a.num_ref_args == s.ra.size() &&
                a.num_ref_rets == s.ro.size(),
            "wrong entry arity");
    require((!s.ia || a.i64_args) && (!s.io || a.i64_rets) && (s.ra.empty() || a.ref_args) &&
                (s.ro.empty() || a.ref_rets),
            "missing entry arguments or results");
    for (size_t j = 0; j < s.ra.size(); ++j) {
      require(!a.ref_args[j] || a.ref_args[j]->type_id == s.ra[j], "wrong entry ref type");
      require(!callback_list(a.ref_args[j]), "borrowed buffer list cannot enter the VM");
    }
    for (size_t j = 0; j < s.ro.size(); ++j)
      require(!a.ref_rets[j], "occupied entry output slot");
    std::lock_guard<std::mutex> gate(m->admission);
    require(m->ready, "module not initialized");
    Slots out;
    Budget budget;
    run(*m, ordinal, budget, a.i64_args, a.ref_args, out);
    for (unsigned j = 0; j < s.io; ++j)
      a.i64_rets[j] = out.i[j];
    for (size_t j = 0; j < s.ro.size(); ++j)
      a.ref_rets[j] = std::exchange(out.r[j], nullptr);
  });
}
extern "C" void hefra_vm_destroy(HefraVmModule* module) { delete module; }
