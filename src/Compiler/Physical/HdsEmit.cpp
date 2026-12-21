#include "Plan.h"
#include "llvm/ADT/DenseMap.h"
#include <deque>

namespace hefra::compiler::physical {
namespace {
constexpr uint32_t maxBytes = 64u << 20, maxSites = 1u << 21,
                   maxDescriptors = 1u << 18;
struct KernelSchema {
  uint32_t image, ordinal, block[3], shared, constants, bindings;
  StringRef name, formats;
};

// `pool` owns every interned key. Hashes are only an index: equality is
// always over the entire encoded record, including rank, queue and flags.
class Dictionary {
  std::deque<std::string> pool;
  llvm::DenseMap<StringRef, uint32_t> ids;
  std::vector<uint32_t> schedule;
  uint64_t flat = 24, bytes = 0, overhead, budget;
  uint32_t count;

public:
  Dictionary(uint32_t count, uint64_t budget)
      : overhead(32 + 4ULL * count), budget(budget), count(count) {}
  BatchResult add(StringRef record) {
    flat += record.size();
    auto it = ids.find(record);
    uint32_t id;
    if (it == ids.end()) {
      id = pool.size();
      bytes += record.size();
      if ((count > maxDescriptors || flat > maxBytes) &&
          (id >= maxDescriptors || overhead + bytes > maxBytes))
        return capacity(id + 1);
      if (overhead + 2 * bytes + (id + 1ULL) * 128 > budget)
        return exhausted();
      pool.emplace_back(record.str());
      ids.try_emplace(pool.back(), id);
    } else {
      id = it->second;
      if (flat > maxBytes && overhead + bytes > maxBytes)
        return capacity(pool.size());
    }
    schedule.push_back(id);
    return {};
  }
  BatchResult capacity(uint32_t descriptors) const {
    return invalid(
        "HDS1 table exceeds capacity: sites=" + std::to_string(count) +
        ", descriptors=" + std::to_string(descriptors) + ", descriptor_bytes=" +
        std::to_string(bytes) + " so far (max 262144 descriptors, 64 MiB)");
  }
  BatchResult finish() {
    bool indexed = count > maxDescriptors ||
                   flat > std::min<uint64_t>(maxBytes, overhead + bytes);
    uint64_t size = indexed ? overhead + bytes : flat;
    if (size + overhead + bytes + pool.size() * 128ULL > budget)
      return exhausted();
    BatchResult result;
    result.report.reserve(size);
    result.report = "HDS1";
    Writer w{result.report};
    w.u32(indexed ? 4 : 3);
    w.u32(0);
    w.u32(count);
    w.u64(0);
    if (indexed) {
      w.u32(pool.size());
      w.u32(bytes);
      for (auto &record : pool)
        result.report += record;
      for (auto id : schedule)
        w.u32(id);
    } else {
      for (auto id : schedule)
        result.report += pool[id];
    }
    return result;
  }
};
} // namespace

BatchResult emitHds(StringRef schema, StringRef records, uint64_t budget) {
  Reader meta{schema}, in{records};
  uint32_t count = meta.u32(), kernels = meta.u32();
  if (!meta.ok || !count || count > maxSites || kernels > count)
    return invalid("invalid HDS1 schedule length");
  if (count * 4ULL > budget)
    return exhausted();
  std::vector<KernelSchema> entries;
  for (uint32_t i = 0; i < kernels; ++i) {
    KernelSchema k{
        meta.u32(),  meta.u32(), {meta.u32(), meta.u32(), meta.u32()},
        meta.u32(),  meta.u32(), meta.u32(),
        meta.text(), {}};
    k.formats = meta.take(k.bindings);
    if (!meta.ok || k.name.empty() || k.name.size() > 255 || !k.bindings ||
        k.bindings > 4096 || k.constants > 4)
      return invalid("invalid static CUDA kernel schema");
    entries.push_back(k);
  }
  if (!meta.done())
    return invalid("invalid HDS1 schema size");
  Dictionary dict(count, budget);
  std::string record;
  Writer w{record};
  for (uint32_t i = 0; i < count; ++i) {
    if (!kernels) {
      auto raw = in.text();
      if (!in.ok)
        return invalid("HDS1 record count mismatch");
      auto status = dict.add(raw);
      if (status.status != HEFRA_COMPILER_OK)
        return status;
      continue;
    }
    uint32_t id = in.u32(), init = in.u32();
    if (!in.ok || id >= entries.size() || init > 1)
      return invalid("invalid static CUDA dispatch");
    const auto &k = entries[id];
    record.clear();
    w.u32(k.image);
    w.u32(k.ordinal);
    record += in.take(20); // rank, queue and grid[3]
    for (auto dim : k.block)
      w.u32(dim);
    uint32_t shared = in.u32();
    if (!in.ok || shared > k.shared)
      return invalid("CUDA launch disagrees with contract");
    w.u32(shared);
    w.u32(k.constants);
    w.u32(k.bindings);
    w.u32(2 | init);
    for (uint32_t j = 0; j < k.bindings; ++j) {
      uint32_t root = in.u32(), fmt = in.u32();
      if (!in.ok || fmt != uint8_t(k.formats[j]))
        return invalid("CUDA launch disagrees with contract: " + k.name.str());
      w.u32(root);
      w.u32(fmt);
      w.u64(in.u64());
      auto size = in.u64();
      w.u64(size);
      w.u64(size);
      w.u64(0);
      w.u64(0);
    }
    record.push_back(char(k.name.size()));
    record += k.name;
    record += in.take(8 * k.constants);
    if (!in.ok)
      return invalid("truncated HDS1 launch");
    auto status = dict.add(record);
    if (status.status != HEFRA_COMPILER_OK)
      return status;
  }
  if (!in.done())
    return invalid("HDS1 record count mismatch");
  return dict.finish();
}
} // namespace hefra::compiler::physical
