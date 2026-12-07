#include "hefra/Hardware/HwQuerySnapshot.h"

#include "llvm/Support/ConvertUTF.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace hefra::hw {
namespace {
using llvm::StringRef;
using llvm::json::Array;
using llvm::json::Value;
using Pair = std::pair<std::string, std::string>;
constexpr double infinity = std::numeric_limits<double>::infinity();

void require(bool ok, const char *reason) {
  if (!ok)
    throw std::invalid_argument(reason);
}

unsigned codeUnit(StringRef &s) {
  unsigned n = 0;
  require(s.size() >= 4 && !s.take_front(4).getAsInteger(16, n),
          "invalid Unicode escape");
  s = s.drop_front(4);
  return n;
}

// LLVM's general JSON parser also accepts non-JSON numbers (+1, 01, 1.),
// replaces unpaired surrogates, and recurses before we can check the shape.
// Limit its input to the snapshot token vocabulary and schema depth first.
void checkTokens(StringRef s) {
  int depth = 0;
  while (!s.empty()) {
    char c = s.front();
    if (c >= '0' && c <= '9') {
      // Do not allow an overflowing integer to reach LLVM's double fallback.
      uint64_t n;
      auto [end, error] = std::from_chars(s.begin(), s.end(), n);
      require(error == std::errc{}, "snapshot integer exceeds uint64");
      require(c != '0' || end == s.begin() + 1, "leading zero in integer");
      s = s.drop_front(end - s.begin());
      continue;
    }
    s = s.drop_front();
    if (c == '"') {
      while (!s.empty() && s.front() != '"') {
        require(static_cast<unsigned char>(s.front()) >= 0x20,
                "unescaped control character in string");
        bool escape = s.front() == '\\';
        s = s.drop_front();
        if (!escape)
          continue;
        require(!s.empty(), "truncated escape");
        if (!s.consume_front("u")) {
          s = s.drop_front();
          continue; // LLVM validates the escape.
        }
        unsigned n = codeUnit(s);
        if (n >= 0xd800 && n <= 0xdbff) {
          require(s.consume_front("\\u"), "unpaired high surrogate");
          n = codeUnit(s);
          require(n >= 0xdc00 && n <= 0xdfff, "invalid surrogate pair");
        } else {
          require(n < 0xdc00 || n > 0xdfff, "unpaired low surrogate");
        }
      }
      require(s.consume_front("\""), "unterminated string");
    } else if (c == '[') {
      require(++depth <= 4, "snapshot nesting too deep");
    } else if (c == ']') {
      require(--depth >= 0, "unexpected closing bracket");
    } else if (c == 'n') {
      require(s.consume_front("ull"), "expected null");
    } else if (c == 't') {
      require(s.consume_front("rue"), "expected true");
    } else if (c == 'f') {
      require(s.consume_front("alse"), "expected false");
    } else {
      require(c == ',' || c == ' ' || c == '\t' || c == '\r' || c == '\n',
              "unexpected token in snapshot");
    }
  }
  require(depth == 0, "unclosed snapshot array");
}

const Array &array(const Value &v) {
  const auto *a = v.getAsArray();
  require(a != nullptr, "expected snapshot array");
  return *a;
}
const Array &row(const Value &v, size_t width) {
  const auto &a = array(v);
  require(a.size() == width, "wrong snapshot row width");
  return a;
}
uint64_t integer(const Value &v, uint64_t lo = 0, uint64_t hi = UINT64_MAX) {
  auto n = v.getAsUINT64();
  require(n && *n >= lo && *n <= hi, "snapshot integer out of range");
  return *n;
}
uint32_t u32(const Value &v, uint32_t lo = 0) {
  return static_cast<uint32_t>(integer(v, lo, UINT32_MAX));
}

// Python str.strip() uses Unicode whitespace (including U+001C..001F).
// LLVM has already validated UTF-8 by the time we inspect names.
bool spaceAt(const llvm::UTF8 *p, const llvm::UTF8 *end) {
  llvm::UTF32 cp = 0;
  require(llvm::convertUTF8Sequence(&p, end, &cp, llvm::strictConversion) ==
              llvm::conversionOK,
          "invalid UTF-8 name");
  return (cp >= 9 && cp <= 13) || (cp >= 0x1c && cp <= 0x20) || cp == 0x85 ||
         cp == 0xa0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200a) ||
         cp == 0x2028 || cp == 0x2029 || cp == 0x202f || cp == 0x205f ||
         cp == 0x3000;
}
std::string name(const Value &v) {
  auto s = v.getAsString();
  require(s && !s->empty(), "expected nonempty name");
  auto *begin = reinterpret_cast<const llvm::UTF8 *>(s->data());
  auto *end = begin + s->size();
  auto *last = end - 1;
  while ((*last & 0xc0) == 0x80)
    --last;
  require(!spaceAt(begin, end) && !spaceAt(last, end), "untrimmed name");
  return s->str();
}
std::vector<std::string> names(const Value &v) {
  std::vector<std::string> result;
  std::set<std::string> seen;
  for (const auto &item : array(v)) {
    auto s = name(item);
    require(seen.insert(s).second, "duplicate member or exec target");
    result.push_back(std::move(s));
  }
  require(!result.empty(), "empty member or exec target list");
  return result;
}
bool linkTransport(StringRef s) {
  return s == "nvlink" || s == "pcie" || s == "host_staged";
}
bool domainTransport(StringRef s) {
  return linkTransport(s) || s == "nccl" || s == "p2p";
}

struct Cost {
  double latency, rate;
};
double costNumber(const Value &v, bool positive) {
  uint64_t bits = integer(v);
  double d;
  static_assert(sizeof(bits) == sizeof(d) &&
                std::numeric_limits<double>::is_iec559);
  std::memcpy(&d, &bits, sizeof(d));
  require(std::isfinite(d) && !std::signbit(d) && (!positive || d > 0),
          "invalid snapshot cost");
  return d;
}
template <class Map, class Key, class T>
void insertUnique(Map &map, Key key, T value) {
  require(map.emplace(std::move(key), std::move(value)).second,
          "duplicate snapshot key");
}
template <class Map, class Key>
const typename Map::mapped_type *lookup(const Map &map, const Key &key) {
  auto it = map.find(key);
  return it == map.end() ? nullptr : &it->second;
}

// CPython divides the two integers before rounding to binary64. Casting a
// large byte count to double first can change the result by one ulp.
double kilobytes(uint64_t bytes) {
  if (bytes <= (uint64_t{1} << 53))
    return static_cast<double>(bytes) / 1000;
  uint64_t q = bytes / 1000;
  int shift = 52 - static_cast<int>(llvm::Log2_64(q));
  uint64_t den, mantissa, rem;
  if (shift >= 0) {
    den = 1000;
    uint64_t frac = (bytes % den) << shift;
    mantissa = (q << shift) + frac / den;
    rem = frac % den;
  } else {
    den = uint64_t{1000} << -shift;
    mantissa = bytes / den;
    rem = bytes % den;
  }
  if (2 * rem > den || (2 * rem == den && (mantissa & 1)))
    ++mantissa;
  return std::ldexp(static_cast<double>(mantissa), -shift);
}
double transfer(const Cost *c, uint64_t bytes) {
  return c ? c->latency + kilobytes(bytes) / c->rate : infinity;
}

struct Domain {
  std::vector<std::string> members;
  std::string transport;
};

} // namespace

struct HwQuerySnapshot::Impl {
  std::vector<Device> orderedDevices;
  std::map<std::string, size_t, std::less<>> byId;
  std::map<Pair, LinkLegality> links;
  std::map<std::string, Domain, std::less<>> domains;
  std::map<std::string, Cost> linkCosts;
  std::map<Pair, Cost> collectiveCosts, kernelCosts;

  const Device *device(StringRef id) const {
    const auto *i = lookup(byId, std::string_view(id));
    return i ? &orderedDevices[*i] : nullptr;
  }

  explicit Impl(StringRef json) {
    checkTokens(json);
    auto value = llvm::json::parse(json); // Validates UTF-8 and JSON syntax.
    if (!value)
      throw std::invalid_argument(llvm::toString(value.takeError()));
    const auto &root = row(*value, 7);
    integer(root[0], 1, 1);
    for (const auto &v : array(root[1])) {
      const auto &r = row(v, 6);
      const auto &l = row(r[5], 4);
      Device d{name(r[0]),
               name(r[1]),
               names(r[2]),
               u32(r[3]),
               name(r[4]),
               {integer(l[0], 1), u32(l[1], 1), u32(l[2], 1), std::nullopt}};
      require(d.backend == "cpu" || d.backend == "cuda", "unknown backend");
      if (!l[3].getAsNull())
        d.limits.shared_mem_per_block = u32(l[3], 1);
      require(d.backend != "cuda" || d.limits.shared_mem_per_block,
              "missing CUDA shared memory limit");
      insertUnique(byId, d.id, orderedDevices.size());
      orderedDevices.push_back(std::move(d));
    }
    require(!orderedDevices.empty(), "snapshot has no devices");
    for (const auto &v : array(root[2])) {
      const auto &r = row(v, 5);
      auto peer = r[3].getAsBoolean();
      require(peer.has_value(), "expected peer_access boolean");
      LinkLegality l{name(r[0]), name(r[1]), name(r[2]), *peer, name(r[4])};
      require(device(l.src) && device(l.dst) && l.src != l.dst,
              "invalid link endpoints");
      require(linkTransport(l.transport) &&
                  !(l.transport == "host_staged" && *peer),
              "invalid link transport or peer access");
      Pair key{l.src, l.dst};
      insertUnique(links, std::move(key), std::move(l));
    }
    for (const auto &v : array(root[3])) {
      const auto &r = row(v, 3);
      Domain d{names(r[1]), name(r[2])};
      require(domainTransport(d.transport), "invalid domain transport");
      for (const auto &m : d.members)
        require(device(m), "unknown domain member");
      insertUnique(domains, name(r[0]), std::move(d));
    }
    for (const auto &v : array(root[4])) {
      const auto &r = row(v, 3);
      insertUnique(linkCosts, name(r[0]),
                   Cost{costNumber(r[1], false), costNumber(r[2], true)});
    }
    for (unsigned section : {5u, 6u}) {
      for (const auto &v : array(root[section])) {
        const auto &r = row(v, 4);
        Pair key{name(r[0]), name(r[1])};
        require(section != 5 || domainTransport(key.first),
                "invalid collective cost transport");
        insertUnique(section == 5 ? collectiveCosts : kernelCosts,
                     std::move(key),
                     Cost{costNumber(r[2], false), costNumber(r[3], true)});
      }
    }
  }
};

HwQuerySnapshot::HwQuerySnapshot(StringRef snapshot_json)
    : impl(std::make_unique<const Impl>(snapshot_json)) {}
HwQuerySnapshot::~HwQuerySnapshot() = default;

const std::vector<Device> &HwQuerySnapshot::devices() const {
  return impl->orderedDevices;
}
bool HwQuerySnapshot::supports_exec_target(StringRef id,
                                           StringRef target) const {
  const Device *d = impl->device(id);
  return d && std::find(d->exec_targets.begin(), d->exec_targets.end(),
                        target) != d->exec_targets.end();
}
DeviceLimits HwQuerySnapshot::device_limits(StringRef id) const {
  if (const Device *d = impl->device(id))
    return d->limits;
  throw std::out_of_range("unknown device");
}
std::optional<LinkLegality> HwQuerySnapshot::query_link(StringRef src,
                                                        StringRef dst) const {
  if (const auto *l = lookup(impl->links, Pair{src.str(), dst.str()}))
    return *l;
  return std::nullopt;
}
bool HwQuerySnapshot::has_collective_domain(StringRef id) const {
  return lookup(impl->domains, std::string_view(id)) != nullptr;
}
std::vector<std::string> HwQuerySnapshot::domain_members(StringRef id) const {
  if (const auto *d = lookup(impl->domains, std::string_view(id)))
    return d->members;
  return {};
}
double HwQuerySnapshot::estimate_move_us(StringRef src, StringRef dst,
                                         uint64_t bytes) const {
  if (src == dst && impl->device(src))
    return 0;
  const auto *l = lookup(impl->links, Pair{src.str(), dst.str()});
  return l ? transfer(lookup(impl->linkCosts, l->profile_key), bytes)
           : infinity;
}
double HwQuerySnapshot::estimate_collective_us(StringRef id, StringRef op,
                                               uint64_t bytes) const {
  const auto *d = lookup(impl->domains, std::string_view(id));
  return d ? transfer(
                 lookup(impl->collectiveCosts, Pair{d->transport, op.str()}),
                 bytes)
           : infinity;
}
double HwQuerySnapshot::estimate_kernel_us(StringRef id, StringRef op,
                                           uint32_t limbs,
                                           uint32_t logN) const {
  const Device *d = impl->device(id);
  const auto *c =
      d ? lookup(impl->kernelCosts, Pair{d->profile, op.str()}) : nullptr;
  if (!c)
    return infinity;
  if (!limbs)
    return c->latency;
  // Even the smallest positive subnormal overflows by this exponent.
  if (logN > 16 + 2098)
    return infinity;
  // Match Python's two roundings, even when FMA contraction is enabled.
  volatile double work =
      std::ldexp(c->rate, static_cast<int>(logN) - 16) * limbs;
  return c->latency + work;
}
} // namespace hefra::hw
