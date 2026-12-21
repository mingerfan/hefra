#include "Plan.h"
#include "llvm/ADT/SmallVector.h"

namespace hefra::compiler::physical {
namespace {
constexpr uint32_t persistent = UINT32_MAX;
constexpr unsigned alignment[] = {1, 4, 8, 8, 8};
struct Span {
  uint32_t root, format;
  uint64_t offset, size;
  bool valid() const {
    return format < 5 && size && offset <= INT64_MAX &&
           size <= INT64_MAX - offset && !(offset % alignment[format]) &&
           !(size % alignment[format]);
  }
  bool overlaps(const Span &other) const {
    return root == other.root && offset < other.offset + other.size &&
           other.offset < offset + size;
  }
};
struct Port {
  uint32_t format;
  uint64_t size;
};
struct Relocation {
  Span span;
  // A whole logical operand or a checked slice of it. Persistent tables and
  // per-site scratch have fixed addresses and never take part in rebasing.
  uint32_t parent, align, write;
};
struct Recipe {
  uint32_t reads;
  std::vector<Port> ports;
  std::vector<std::vector<Relocation>> launches;
};
Span readSpan(Reader &in) { return {in.u32(), in.u32(), in.u64(), in.u64()}; }
} // namespace

BatchResult expandCuda(StringRef schema, StringRef sites, uint64_t budget) {
  Reader meta{schema}, in{sites};
  auto count = meta.u32(), groups = meta.u32();
  if (!meta.ok || !count || count > groups || groups > (1u << 21) ||
      groups > sites.size() / 4)
    return invalid("invalid CUDA expansion counts");
  std::vector<Recipe> recipes;
  for (unsigned i = 0; i < count; ++i) {
    auto &r = recipes.emplace_back();
    uint32_t n = meta.u32();
    r.reads = meta.u32();
    uint32_t launches = meta.u32();
    if (!meta.ok || r.reads >= n || n > 4096 || !launches ||
        launches > meta.data.size() / 4)
      return invalid("invalid CUDA recipe");
    for (uint32_t j = 0; j < n; ++j) {
      Port port{meta.u32(), meta.u64()};
      if (!meta.ok || port.format >= 5 || !port.size)
        return invalid("invalid CUDA logical port");
      r.ports.push_back(port);
    }
    for (uint32_t j = 0; j < launches; ++j) {
      auto &bindings = r.launches.emplace_back();
      auto size = meta.u32();
      if (!meta.ok || !size || size > 4096 || size > meta.data.size() / 36)
        return invalid("invalid CUDA launch parameters");
      bindings.reserve(size);
      for (uint32_t t = 0; t < size; ++t) {
        Relocation b{readSpan(meta), meta.u32(), meta.u32(), meta.u32()};
        auto span = b.span;
        if (!meta.ok || !span.valid() || b.write > 1 ||
            b.align < alignment[span.format])
          return invalid("invalid CUDA binding extent or alignment");
        if (span.root == 0) {
          if (b.parent >= n || span.format != r.ports[b.parent].format ||
              span.offset + span.size > r.ports[b.parent].size ||
              (b.write && b.parent < r.reads))
            return invalid("CUDA subspan exceeds parent binding");
        } else if (span.root != 1 && (span.root != persistent || b.write)) {
          return invalid("invalid fixed CUDA recipe binding");
        }
        // C2C1 is symbol-independent. In particular a fused NTT-CRT
        // basis_conv reads U and writes C in the same launch, whereas
        // Garner -> ModUp could reuse U for C. Prove fixed scratch spans
        // disjoint once per recipe, including a read after a write.
        if (span.root == 1)
          for (const auto &other : bindings)
            if ((b.write || other.write) && span.overlaps(other.span))
              return invalid("overlapping CUDA input/output or temporary");
        bindings.push_back(b);
      }
    }
  }
  if (!meta.done())
    return invalid("trailing CUDA recipe data");
  BatchResult result;
  Writer w{result.report};
  llvm::SmallVector<Span, 16> ports, args;
  uint64_t expanded = 0;
  for (uint32_t i = 0; i < groups; ++i) {
    auto id = in.u32();
    if (!in.ok || id >= recipes.size())
      return invalid("unknown CUDA recipe");
    const auto &r = recipes[id];
    ports.clear();
    for (auto port : r.ports) {
      auto span = readSpan(in);
      if (!in.ok || !span.valid() || span.format != port.format ||
          span.size != port.size)
        return invalid("invalid CUDA logical binding format or extent");
      if (span.root &&
          (span.root < 2 || span.root == persistent || ports.size() >= r.reads))
        return invalid("invalid logical CUDA resource");
      if (ports.size() >= r.reads)
        for (auto other : ports)
          if (span.overlaps(other))
            return invalid("overlapping logical CUDA output binding");
      ports.push_back(span);
    }
    expanded += r.launches.size();
    // An adjacent down/add rewrite can remove at most one launch per site.
    if (expanded > (1u << 21) + i + 1)
      return invalid("expanded CUDA plan exceeds the HDS1 site limit");
    for (const auto &launch : r.launches) {
      if (launch.size() * 24 > budget - result.report.size())
        return exhausted();
      args.clear();
      for (auto b : launch) {
        auto span = b.span;
        if (!span.root) {
          auto parent = ports[b.parent];
          span.root = parent.root;
          span.offset += parent.offset;
        }
        if (span.offset % b.align)
          return invalid("invalid CUDA binding extent or alignment");
        // Logical ports can never relocate into root 1.
        if (b.write && span.root != 1)
          for (auto other : args)
            if (span.overlaps(other))
              return invalid("overlapping CUDA input/output or temporary");
        args.push_back(span);
        w.u32(span.root);
        w.u32(span.format);
        w.u64(span.offset);
        w.u64(span.size);
      }
    }
  }
  if (!in.done())
    return invalid("trailing CUDA site data");
  return result;
}
} // namespace hefra::compiler::physical
