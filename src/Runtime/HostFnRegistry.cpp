#include "hefra/HostFnRegistry.h"

#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <string_view>
#include <utility>

namespace {
// No state in the public header or extension DSOs. Entries only grow, and are
// inspected at link/registration time, never on the call hot path.
struct Entry {
  std::unique_ptr<char[]> name;
  std::unique_ptr<HefraRefTypeId[]> args, rets;
  HefraHostFnSignature sig;
  HefraHostFn fn;
  void *data;
  std::unique_ptr<Entry> next;
};
std::mutex mutex;
std::unique_ptr<Entry> entries;

bool valid(const HefraHostFnSignature *s) {
  return s && (!s->num_ref_args || s->ref_arg_types) &&
         (!s->num_ref_rets || s->ref_ret_types);
}
bool same(const HefraHostFnSignature &a, const HefraHostFnSignature &b) {
  return a.num_i64_args == b.num_i64_args && a.num_i64_rets == b.num_i64_rets &&
         a.num_ref_args == b.num_ref_args && a.num_ref_rets == b.num_ref_rets &&
         (!a.num_ref_args || !std::memcmp(a.ref_arg_types, b.ref_arg_types,
                                          a.num_ref_args * sizeof(HefraRefTypeId))) &&
         (!a.num_ref_rets || !std::memcmp(a.ref_ret_types, b.ref_ret_types,
                                          a.num_ref_rets * sizeof(HefraRefTypeId)));
}
Entry *find(const char *name) {
  for (auto *e = entries.get(); e; e = e->next.get())
    if (!std::strcmp(name, e->name.get()))
      return e;
  return nullptr;
}
bool allowed(std::string_view name) {
  // ExtFunc.h checks the caller's own prefix. At the shared C ABI boundary
  // also reject symbols outside this bundle's selected host-function layers.
  constexpr std::string_view prefixes[] = {
#include "HostFnPrefixes.inc"
      {} // sentinel for a bundle with no host extensions
  };
  for (auto prefix : prefixes)
    if (!prefix.empty() && name.size() > prefix.size() &&
        name.substr(0, prefix.size()) == prefix)
      return true;
  return false;
}
} // namespace

const char *hefra_register_host_fn(const char *name, HefraHostFn fn,
                                   const HefraHostFnSignature *sig, void *data) noexcept {
  if (!name || !fn || !valid(sig))
    return "invalid host function registration";
  if (!allowed(name))
    return "host function name lacks a selected extension prefix";
  std::lock_guard<std::mutex> lock(mutex);
  if (const auto *e = find(name))
    return fn == e->fn && same(*sig, e->sig) ? nullptr : "conflicting host function registration";

  std::unique_ptr<Entry> e(new (std::nothrow) Entry);
  if (!e)
    return "out of memory";
  e->name.reset(new (std::nothrow) char[std::strlen(name) + 1]);
  e->args.reset(new (std::nothrow) HefraRefTypeId[sig->num_ref_args]);
  e->rets.reset(new (std::nothrow) HefraRefTypeId[sig->num_ref_rets]);
  if (!e->name || !e->args || !e->rets)
    return "out of memory";
  std::strcpy(e->name.get(), name);
  if (sig->num_ref_args)
    std::memcpy(e->args.get(), sig->ref_arg_types, sig->num_ref_args * sizeof(HefraRefTypeId));
  if (sig->num_ref_rets)
    std::memcpy(e->rets.get(), sig->ref_ret_types, sig->num_ref_rets * sizeof(HefraRefTypeId));
  e->sig = *sig;
  e->sig.ref_arg_types = e->args.get();
  e->sig.ref_ret_types = e->rets.get();
  e->fn = fn;
  e->data = data;
  e->next = std::move(entries);
  entries = std::move(e);
  return nullptr;
}

const char *hefra_lookup_host_fn(const char *name, const HefraHostFnSignature *sig,
                                 HefraHostFn *fn, void **data) noexcept {
  if (!name || !valid(sig) || !fn || !data)
    return "invalid host function lookup";
  std::lock_guard<std::mutex> lock(mutex);
  const auto *e = find(name);
  if (!e)
    return "unknown host function";
  if (!same(e->sig, *sig))
    return "host function signature mismatch";
  *fn = e->fn;
  *data = e->data;
  return nullptr;
}
