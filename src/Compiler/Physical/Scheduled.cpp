#include "Logical.h"
#include "hefra/Dialect/Stream/StreamDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/SmallSet.h"

namespace hefra::compiler::physical {
namespace {
// Fill the dispatch bodies of a cloned single-rank schedule. The Python
// scheduler still owns all task edges, batch cuts and parameter versions.
class Captures {
  DenseMap<Value, Value> local;
  SmallVector<Value> outer;
  Block &body;
  Location loc;

public:
  Captures(Block &body, Location loc) : body(body), loc(loc) {}
  Value get(Value v) {
    auto &arg = local[v];
    if (!arg) {
      outer.push_back(v);
      arg = body.addArgument(v.getType(), loc);
    }
    return arg;
  }
  void attach(stream::CmdExecuteOp execute) {
    execute->insertOperands(1, outer);
  }
};
} // namespace

BatchResult scheduled(const BatchInput &input, Reader in) {
  auto source = unwrap(input.module);
  auto *ctx = source.getContext();
  OwningOpRef<ModuleOp> module(source.clone());
  auto fn = hostOf(*module);
  if (!fn || fn.getNumArguments() != 1)
    return invalid("expected explicit upload timepoint");
  uint32_t next = in.u32();
  OpBuilder b(ctx);
  auto loc = b.getUnknownLoc();
  auto index = b.getIndexType();
  auto i64 = b.getI64Type();
  DenseMap<uint32_t, Value> roots;
  DenseMap<std::tuple<uint32_t, uint64_t, uint64_t>, Value> views;
  DenseMap<std::pair<Type, uint64_t>, Value> constants;
  auto scalar = [&](Type ty, uint64_t value) -> Value {
    auto &v = constants[{ty, value}];
    if (!v)
      v = arith::ConstantOp::create(b, loc,
                                    b.getIntegerAttr(ty, int64_t(value)));
    return v;
  };
  uint64_t budget = input.limits.memoryBytes;
  for (auto &op : fn.front()) {
    if (auto alloc = dyn_cast<stream::ResourceAllocOp>(op)) {
      if (alloc.getAllocId() > UINT32_MAX ||
          !roots.try_emplace(alloc.getAllocId(), alloc.getResource()).second)
        return invalid("duplicate physical allocation ID");
      views[{alloc.getAllocId(), 0, alloc.getLength()}] = alloc;
      continue;
    }
    auto execute = dyn_cast<stream::CmdExecuteOp>(op);
    if (!execute)
      continue;
    auto &body = execute.getBody().front();
    auto first = op.getAttrOfType<IntegerAttr>("hefra.first");
    auto count = op.getAttrOfType<IntegerAttr>("hefra.count");
    if (!first || !count || !first.getType().isSignlessInteger(32) ||
        !count.getType().isSignlessInteger(32) || first.getInt() != next ||
        count.getInt() <= 0 || count.getInt() > (1 << 18) ||
        next + count.getInt() > (1 << 21) || !body.empty() ||
        body.getNumArguments())
      return invalid("invalid HDS1 site range");
    next += count.getInt();
    b.setInsertionPoint(execute);
    OpBuilder commands = OpBuilder::atBlockEnd(&body);
    Captures captures(body, loc);
    for (int64_t j = 0; j < count.getInt(); ++j) {
      auto name = in.text();
      uint32_t image = in.u32(), bindings = in.u32(), nconstants = in.u32();
      if (!in.ok || name.empty() || name.size() > 255 || bindings > 4096 ||
          nconstants > 4)
        return invalid("invalid scheduled dispatch header");
      uint64_t cost = 512 + 64ULL * bindings;
      if (cost > budget)
        return exhausted();
      budget -= cost;
      SmallVector<Value> args, immediates;
      SmallVector<int8_t> formats, access;
      Value dims[7];
      for (auto &d : dims)
        d = captures.get(scalar(index, in.u32()));
      for (uint32_t t = 0; t < bindings; ++t) {
        auto r = in.u32(), fmt = in.u32();
        auto off = in.u64(), size = in.u64();
        auto rw = in.u32();
        auto root = roots.lookup(r);
        if (!in.ok || !root || fmt > 127 || rw > 1 || off > INT64_MAX ||
            size > INT64_MAX - off)
          return invalid("invalid scheduled dispatch binding");
        auto &v = views[{r, off, size}];
        if (!v) {
          auto owner =
              root.getDefiningOp<stream::ResourceAllocOp>().getOwnerDevice();
          v = stream::ResourceSubviewOp::create(b, loc, root.getType(), root,
                                                owner, r, off, size);
        }
        args.push_back(captures.get(v));
        formats.push_back(fmt);
        access.push_back(rw);
      }
      for (unsigned c = 0; c < nconstants; ++c)
        immediates.push_back(captures.get(scalar(i64, in.u64())));
      if (!in.ok)
        return invalid("truncated scheduled dispatch");
      auto cmd = stream::CmdDispatchOp::create(
          commands, loc, FlatSymbolRefAttr::get(ctx, name), dims[0], dims[1],
          dims[2], dims[3], dims[4], dims[5], dims[6], args, immediates,
          access);
      cmd->setAttr("hefra.image", b.getI32IntegerAttr(image));
      cmd->setAttr("hefra.formats", b.getDenseI8ArrayAttr(formats));
    }
    captures.attach(execute);
  }
  if (!in.done())
    return invalid("scheduled dispatch count mismatch");
  return bytecode(*module, input.limits.memoryBytes);
}

// Independently re-read the real capture mapping after serialization. Never
// infer the read set from launches or trust the scheduler's hefra.read_slots.
BatchResult validateCommands(const BatchInput &input) {
  auto fn = hostOf(unwrap(input.module));
  if (!fn)
    return invalid("expected one physical schedule function");
  DenseMap<Value, int32_t> slots;
  for (Operation &op : fn.front()) {
    if (auto alloc = dyn_cast<stream::ResourceAllocOp>(op)) {
      if (alloc.getResource().getType().getKind() == "slot")
        slots[alloc.getResource()] = int32_t(alloc.getAllocId() - 2);
    } else if (auto view = dyn_cast<stream::ResourceSubviewOp>(op)) {
      auto it = slots.find(view.getSource());
      if (it != slots.end()) {
        auto slot = it->second;
        slots[view.getResource()] = slot;
      }
    } else if (auto exec = dyn_cast<stream::CmdExecuteOp>(op)) {
      auto &body = exec.getBody().front();
      // A standalone fill has real HAL operands, no HDS range or slot
      // metadata. Python still lowers and validates that entire command.
      if (llvm::hasSingleElement(body) && isa<stream::CmdFillOp>(body.front()))
        continue;
      llvm::SmallSet<int32_t, 8> reads;
      for (Operation &item : body) {
        auto cmd = dyn_cast<stream::CmdDispatchOp>(item);
        if (!cmd)
          return invalid("expected dispatch-only physical command buffer");
        for (auto [v, rw] :
             llvm::zip_equal(cmd.getBindings(), cmd.getBindingAccess())) {
          auto arg = dyn_cast<BlockArgument>(v);
          if (!arg || arg.getOwner() != &body ||
              arg.getArgNumber() >= exec.getCaptures().size())
            return invalid("unexpected scheduled dispatch capture");
          auto outer = exec.getCaptures()[arg.getArgNumber()];
          if (cast<stream::ResourceType>(outer.getType()).getKind() != "slot")
            continue;
          if (rw || !slots.count(outer))
            return invalid("expected read-only parameter slot");
          reads.insert(slots.lookup(outer));
        }
      }
      auto expected = op.getAttrOfType<DenseI32ArrayAttr>("hefra.read_slots");
      if (!expected || size_t(expected.size()) != reads.size())
        return invalid(
            "hefra.read_slots must match actual dispatch slot reads");
      for (int32_t slot : expected.asArrayRef())
        if (!reads.erase(slot))
          return invalid(
              "hefra.read_slots must match actual dispatch slot reads");
    }
  }
  return {};
}
} // namespace hefra::compiler::physical
