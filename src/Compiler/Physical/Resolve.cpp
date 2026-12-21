#include "Logical.h"
#include "hefra/Dialect/HAL/HALDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include <array>

namespace hefra::compiler::physical {
namespace {
struct Span {
  uint32_t root;
  uint64_t off, size;
};
struct Dispatch {
  uint32_t ordinal;
  SmallVector<Span, 4> ports;
  DenseI8ArrayAttr formats;
};
struct Entry {
  SymbolRefAttr ref;
  std::array<uint32_t, 7> dims;
  DenseI8ArrayAttr access;
};
int64_t number(Value v) {
  auto c = v.getDefiningOp<arith::ConstantOp>();
  auto a = c ? dyn_cast<IntegerAttr>(c.getValue()) : IntegerAttr();
  return a && a.getValue().isSignedIntN(64) ? a.getValue().getSExtValue() : -1;
}
} // namespace

// Replay the *actual* verified HAL operands. No cached result from Stream
// lowering can mask a changed span, parameter version or submit dependency.
BatchResult resolve(const BatchInput &input, Reader in) {
  auto module = unwrap(input.module);
  auto fn = hostOf(module);
  if (!fn || fn.getNumArguments() != 1)
    return invalid("invalid logical HAL host");
  uint32_t count = in.u32();
  if (!in.ok || count > in.data.size() / 16)
    return invalid("invalid HAL parameter catalogue");
  std::vector<Parameter> params;
  for (uint32_t i = 0; i < count; ++i)
    params.push_back({in.text(), in.text(), in.u64(), {}});
  if (!in.done())
    return invalid("invalid HAL parameter catalogue");
  BatchResult out;
  Writer w{out.report};
  DenseMap<Value, Span> spans;
  DenseSet<uint32_t> roots;
  DenseMap<uint32_t, uint32_t> loaded;
  DenseMap<Value, Dispatch> pending;
  std::vector<Entry> entries;
  Value previous;
  for (Operation &op : fn.front()) {
    if (out.report.size() > input.limits.memoryBytes)
      return exhausted();
    auto args = op.getOperands();
    if (isa<hal::AllocatorAllocateOp>(op)) {
      auto id = op.getAttrOfType<IntegerAttr>("hefra.resource");
      int64_t size = number(args[1]);
      if (!id || !id.getValue().isIntN(32) || id.getInt() < 0 || size <= 0 ||
          !roots.insert(id.getInt()).second)
        return invalid("invalid HAL root");
      uint32_t r = id.getInt();
      spans[op.getResult(0)] = {r, 0, uint64_t(size)};
      w.u32(0);
      w.u32(r);
      w.u64(size);
    } else if (isa<hal::BufferSubspanOp>(op)) {
      auto span = spans.lookup(args[0]);
      int64_t off = number(args[1]), size = number(args[2]);
      if (off < 0 || size <= 0 || uint64_t(off) > span.size ||
          uint64_t(size) > span.size - off)
        return invalid("HAL binding out of bounds");
      spans[op.getResult(0)] = {span.root, span.off + off, uint64_t(size)};
    } else if (isa<hal::FenceCreateOp>(op)) {
      if (previous)
        return invalid("expected one initial fence");
      previous = op.getResult(0);
    } else if (auto load = dyn_cast<hal::DeviceQueueParamLoadOp>(op)) {
      auto span = spans.lookup(load.getDst());
      auto id = op.getAttrOfType<IntegerAttr>("hefra.param");
      if (load.getWait() != previous || span.root < 2 ||
          span.root - 2 >= count || !id || !id.getValue().isIntN(32) ||
          id.getInt() < 0 || id.getInt() >= count)
        return invalid("invalid HAL parameter load");
      uint32_t p = id.getInt();
      auto &rec = params[p];
      if (rec.scope != load.getScope() || rec.key != load.getKey() ||
          span.off || span.size < rec.size || load.getSpans().size() != 1 ||
          load.getSpans()[0] != Builder(module.getContext())
                                    .getI64ArrayAttr({0, int64_t(rec.size), 0}))
        return invalid("HAL load must select the full immutable parameter");
      loaded[span.root] = p;
      previous = load.getSignal();
      w.u32(1);
      w.u32(p);
      w.u32(span.root - 2);
    } else if (auto cmd = dyn_cast<hal::CommandBufferDispatchOp>(op)) {
      Entry k{op.getAttrOfType<SymbolRefAttr>("hefra.entry"),
              {},
              op.getAttrOfType<DenseI8ArrayAttr>("hefra.access")};
      auto formats = op.getAttrOfType<DenseI8ArrayAttr>("hefra.formats");
      uint32_t ordinal = cmd.getEntryOrdinal();
      auto bindings = cmd.getBindings();
      if (!k.ref || !k.access || !formats || !cmd.getConstants().empty() ||
          k.access.size() != bindings.size() ||
          formats.size() != bindings.size() || pending.count(args[0]) ||
          ordinal > entries.size())
        return invalid("invalid HAL executable contract");
      uint64_t product = 1;
      for (unsigned j = 0; j < 7; ++j) {
        int64_t d = number(args[2 + j]);
        if (j == 3)
          product = 1;
        if (j == 6 ? d != 0
                   : d <= 0 || d > UINT32_MAX || product > UINT64_MAX / d)
          return invalid("invalid static launch dimensions");
        k.dims[j] = d;
        product *= d;
      }
      if (ordinal == entries.size()) {
        if (k.ref.getRootReference().getValue() !=
                "m0_k" + std::to_string(ordinal) ||
            k.ref.getNestedReferences().size() != 1 ||
            k.ref.getLeafReference().getValue() != "entry")
          return invalid("invalid HAL executable contract");
        entries.push_back(k);
        w.u32(2);
        for (auto d : k.dims)
          w.u32(d);
        w.u32(k.access.size());
        out.report.append(
            reinterpret_cast<const char *>(k.access.asArrayRef().data()),
            k.access.size());
      } else if (entries[ordinal].ref != k.ref ||
                 entries[ordinal].dims != k.dims ||
                 entries[ordinal].access != k.access) {
        return invalid("invalid HAL executable contract");
      }
      auto &site = pending[args[0]];
      site.ordinal = ordinal;
      site.formats = formats;
      for (auto [v, rw] : llvm::zip_equal(bindings, k.access.asArrayRef())) {
        auto span = spans.lookup(v);
        auto r = span.root;
        if (!span.size || (rw != 0 && rw != 1) ||
            (r >= 2 && (rw || !loaded.count(r) ||
                        span.off + span.size > params[loaded.lookup(r)].size)))
          return invalid(
              "dispatch uses unloaded, undersized or writable parameter");
        if (rw)
          for (auto prev : site.ports)
            if (prev.root == r && prev.off + prev.size > span.off &&
                span.off + span.size > prev.off)
              return invalid("overlapping writable binding in HAL command");
        site.ports.push_back(span);
      }
    } else if (auto submit = dyn_cast<hal::DeviceQueueExecuteOp>(op)) {
      auto it = pending.find(args[2]);
      if (args[1] != previous || submit.getQueue() || it == pending.end())
        return invalid("nonlinear or nonlocal HAL submit");
      auto &site = it->second;
      w.u32(3);
      w.u32(site.ordinal);
      w.u32(site.ports.size());
      for (auto [span, fmt] :
           llvm::zip_equal(site.ports, site.formats.asArrayRef())) {
        w.u32(span.root);
        w.u32(fmt);
        w.u64(span.off);
        w.u64(span.size);
      }
      pending.erase(it);
      previous = submit.getSignal();
    } else if (isa<hal::FenceAwaitOp>(op)) {
      if (args[0] != previous)
        return invalid("incorrect final CPU fence");
    } else if (isa<func::ReturnOp>(op)) {
      if (args.empty() || !pending.empty())
        return invalid("incomplete HAL plan");
      w.u32(4);
      w.u32(args.size());
      for (auto v : args) {
        auto span = spans.lookup(v);
        if (span.root || !span.size)
          return invalid("incomplete HAL plan");
        w.u64(span.off);
        w.u64(span.size);
      }
    } else if (!isa<arith::ConstantOp, hal::DeviceGetOp,
                    hal::CommandBufferCreateOp, hal::CommandBufferFinalizeOp>(
                   op)) {
      return invalid("unsupported HAL op");
    }
  }
  if (out.report.size() > input.limits.memoryBytes)
    return exhausted();
  return out;
}
} // namespace hefra::compiler::physical
