#include "hefra/Hardware/HwQueryCAPI.h"
#include "hefra/Hardware/HwQuerySnapshot.h"
#include "llvm/Support/JSON.h"
#include <cstdio>
#include <cstring>
#include <stdexcept>

struct HefraHwQuery {
  hefra::hw::HwQuerySnapshot snapshot;
};

namespace {
using namespace hefra::hw;
using llvm::json::Array;
using llvm::json::Object;
using llvm::json::Value;

llvm::StringRef view(HefraHwString s) {
  if (!s.data)
    throw std::invalid_argument("null string argument");
  llvm::StringRef text(s.data, s.size);
  if (!llvm::json::isUTF8(text))
    throw std::invalid_argument("invalid UTF-8 argument");
  return text;
}
const HwQuery &get(const HefraHwQuery *handle) {
  if (!handle)
    throw std::invalid_argument("null hardware query");
  return handle->snapshot;
}

template <class T, class Fn> const char *call(T *out, Fn fn) noexcept {
  if (!out)
    return "null output argument";
  *out = T{};
  try {
    *out = fn();
    return nullptr;
  } catch (const std::exception &e) {
    // Reporting even std::bad_alloc must not allocate or throw.
    thread_local char error[512];
    std::snprintf(error, sizeof(error), "%s", e.what());
    return error;
  } catch (...) {
    return "unexpected hardware query failure";
  }
}

char *encode(const Value &v) {
  std::string json;
  llvm::raw_string_ostream os(json);
  os << v;
  auto *result = new char[json.size() + 1];
  std::memcpy(result, json.c_str(), json.size() + 1);
  return result;
}
Object limits(const DeviceLimits &l) {
  return Object{{"memory_bytes", l.memory_bytes},
                {"compute_units", l.compute_units},
                {"queues", l.queues},
                {"shared_mem_per_block", l.shared_mem_per_block
                                             ? Value(*l.shared_mem_per_block)
                                             : Value(nullptr)}};
}
} // namespace

const char *hefra_hw_query_create_from_json(HefraHwString json,
                                            HefraHwQuery **out) {
  return call(out, [&] {
    return new HefraHwQuery{hefra::hw::HwQuerySnapshot(view(json))};
  });
}
void hefra_hw_query_destroy(HefraHwQuery *h) { delete h; }
void hefra_hw_query_free_string(char *json) { delete[] json; }

const char *hefra_hw_query_devices(const HefraHwQuery *h, char **out) {
  return call(out, [&] {
    Array a;
    for (const auto &d : get(h).devices())
      a.emplace_back(Object{{"id", d.id},
                            {"backend", d.backend},
                            {"exec_targets", Array(d.exec_targets)},
                            {"node_id", d.node_id},
                            {"profile", d.profile},
                            {"limits", limits(d.limits)}});
    return encode(std::move(a));
  });
}
const char *hefra_hw_query_device_limits(const HefraHwQuery *h,
                                         HefraHwString dev, char **out) {
  return call(out,
              [&] { return encode(limits(get(h).device_limits(view(dev)))); });
}
const char *hefra_hw_query_query_link(const HefraHwQuery *h, HefraHwString src,
                                      HefraHwString dst, char **out) {
  return call(out, [&] {
    auto l = get(h).query_link(view(src), view(dst));
    if (!l)
      return encode(nullptr);
    return encode(Object{{"src", l->src},
                         {"dst", l->dst},
                         {"transport", l->transport},
                         {"peer_access", l->peer_access},
                         {"profile_key", l->profile_key}});
  });
}
const char *hefra_hw_query_domain_members(const HefraHwQuery *h,
                                          HefraHwString domain, char **out) {
  return call(
      out, [&] { return encode(Array(get(h).domain_members(view(domain)))); });
}
const char *hefra_hw_query_supports_exec_target(const HefraHwQuery *h,
                                                HefraHwString dev,
                                                HefraHwString target,
                                                int *out) {
  return call(out, [&] {
    return get(h).supports_exec_target(view(dev), view(target));
  });
}
const char *hefra_hw_query_has_collective_domain(const HefraHwQuery *h,
                                                 HefraHwString domain,
                                                 int *out) {
  return call(out, [&] { return get(h).has_collective_domain(view(domain)); });
}
const char *hefra_hw_query_estimate_move_us(const HefraHwQuery *h,
                                            HefraHwString src,
                                            HefraHwString dst, uint64_t bytes,
                                            double *out) {
  return call(out, [&] {
    return get(h).estimate_move_us(view(src), view(dst), bytes);
  });
}
const char *hefra_hw_query_estimate_collective_us(const HefraHwQuery *h,
                                                  HefraHwString domain,
                                                  HefraHwString op,
                                                  uint64_t bytes, double *out) {
  return call(out, [&] {
    return get(h).estimate_collective_us(view(domain), view(op), bytes);
  });
}
const char *hefra_hw_query_estimate_kernel_us(const HefraHwQuery *h,
                                              HefraHwString dev,
                                              HefraHwString op, uint32_t limbs,
                                              uint32_t logN, double *out) {
  return call(out, [&] {
    return get(h).estimate_kernel_us(view(dev), view(op), limbs, logN);
  });
}
