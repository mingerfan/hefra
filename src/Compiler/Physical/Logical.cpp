#include "Logical.h"
#include "hefra/Dialect/HAL/HALDialect.h"
#include "hefra/Dialect/Stream/StreamDialect.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/SetVector.h"

namespace hefra::compiler::physical {
func::FuncOp hostOf(ModuleOp module) {
  func::FuncOp host;
  for (auto &op : module.getBody()->getOperations()) {
    if (isa<flow::ExecutableOp>(op))
      continue;
    if (host || !(host = dyn_cast<func::FuncOp>(op)) ||
        !llvm::hasSingleElement(host.getBody()))
      return {};
  }
  return host;
}

BatchResult bytecode(ModuleOp module, uint64_t budget) {
  if (failed(verify(module)))
    return invalid("physical MLIR verification failed");
  BatchResult result;
  llvm::raw_string_ostream os(result.moduleBytecode);
  if (failed(writeBytecodeToFile(module, os)))
    return invalid("cannot write physical MLIR bytecode");
  if (result.moduleBytecode.size() > budget)
    return exhausted();
  return result;
}

BatchResult buildStream(ModuleOp module, Index &idx, uint64_t budget) {
  auto high = pack(idx.values);
  if (!high)
    return invalid(llvm::toString(high.takeError()));
  idx.caps[0] = *high;
  auto *ctx = module.getContext();
  OpBuilder b(ctx);
  auto loc = b.getUnknownLoc();
  auto slot = stream::ResourceType::get(ctx, "slot");
  auto trans = stream::ResourceType::get(ctx, "transient");
  auto tp = stream::TimepointType::get(ctx);
  b.setInsertionPointToEnd(module.getBody());
  SmallVector<Type> results(idx.returned.size(), trans);
  auto host = func::FuncOp::create(b, loc, idx.host.getSymName(),
                                   b.getFunctionType({}, results));
  SmallVector<int64_t> offsets, lengths;
  for (uint32_t i = 0; i < idx.host.getNumArguments(); ++i) {
    offsets.push_back(idx.values[i].offset);
    lengths.push_back(idx.values[i].size);
  }
  host->setAttr("hefra.input_offsets", b.getDenseI64ArrayAttr(offsets));
  host->setAttr("hefra.input_lengths", b.getDenseI64ArrayAttr(lengths));
  host->setAttr("hefra.naive_arena_bytes", b.getI64IntegerAttr(idx.naive));
  b.setInsertionPointToStart(host.addEntryBlock());
  StringRef owner = idx.affinity.getDevice().getValue();
  SmallVector<Value> roots(idx.caps.size());
  for (auto [r, cap] : llvm::enumerate(idx.caps))
    if (cap)
      roots[r] = stream::ResourceAllocOp::create(b, loc, r < 2 ? trans : slot,
                                                 owner, r, 0, cap);
  using Range = std::tuple<uint32_t, uint64_t, uint64_t>;
  DenseMap<Range, Value> views;
  auto view = [&](uint32_t r, uint64_t off, uint64_t n) -> Value {
    auto &v = views[{r, off, n}];
    if (!v)
      v = stream::ResourceSubviewOp::create(b, loc, roots[r].getType(),
                                            roots[r], owner, r, off, n);
    return v;
  };
  DenseMap<int64_t, Value> constants;
  Value done = stream::TimepointImmediateOp::create(b, loc, tp);
  for (auto &site : idx.sites) {
    for (auto [p, s] : site.loads) {
      auto &rec = idx.parameters[p];
      auto span = b.getI64ArrayAttr({0, int64_t(rec.size), 0});
      auto load = stream::ParamLoadOp::create(
          b, loc, tp, roots[2 + s], done, rec.scope, rec.key,
          b.getArrayAttr({span}), idx.affinity);
      load->setAttr("hefra.param", b.getI32IntegerAttr(p));
      done = load;
    }
    auto &k = idx.kernels[site.ordinal];
    SmallVector<Value> args(7);
    SmallVector<int8_t> formats, access;
    SmallVector<Range> spans;
    for (auto port : site.ports) {
      auto r = port.root;
      uint64_t off = r ? 0 : idx.values[port.value].offset;
      uint64_t n = r ? port.value : idx.values[port.value].size;
      bool write = spans.size() >= site.reads;
      if (write)
        for (auto [rr, start, end] : spans)
          if (rr == r && start < off + n && off < end)
            return invalid("aliased CPU dispatch result or workspace");
      spans.emplace_back(r, off, off + n);
      args.push_back(view(r, off, n));
      formats.push_back(port.format);
      access.push_back(write);
    }
    int64_t dims[] = {k.gx, k.gy, 1, 1, 1, 1, 0};
    for (unsigned i = 0; i < 7; ++i) {
      auto &v = constants[dims[i]];
      if (!v)
        v = arith::ConstantIndexOp::create(b, loc, dims[i]);
      args[i] = v;
    }
    llvm::SmallSetVector<Value, 16> captures;
    captures.insert(args.begin(), args.end());
    auto execute = stream::CmdExecuteOp::create(b, loc, tp, idx.affinity, done,
                                                captures.getArrayRef());
    done = execute;
    OpBuilder::InsertionGuard guard(b);
    auto *body = b.createBlock(&execute.getBody());
    DenseMap<Value, Value> local;
    for (Value v : captures)
      local[v] = body->addArgument(v.getType(), loc);
    for (auto &v : args)
      v = local.lookup(v);
    auto cmd = stream::CmdDispatchOp::create(
        b, loc, k.ref, args[0], args[1], args[2], args[3], args[4], args[5],
        args[6], ValueRange(args).drop_front(7), ValueRange{}, access);
    cmd->setAttr("hefra.ordinal", b.getI32IntegerAttr(site.ordinal));
    cmd->setAttr("hefra.formats", b.getDenseI8ArrayAttr(formats));
  }
  stream::TimepointAwaitOp::create(b, loc, done);
  SmallVector<Value> returned;
  for (uint32_t id : idx.returned)
    returned.push_back(view(0, idx.values[id].offset, idx.values[id].size));
  func::ReturnOp::create(b, loc, returned);
  return bytecode(module, budget);
}

BatchResult lowerHal(const BatchInput &input) {
  auto src = unwrap(input.module);
  auto fn = hostOf(src);
  if (!fn || !fn.getNumResults() || fn.getNumArguments())
    return invalid("expected at least one Stream result");
  // Only the device-only logical grammar is native. Select the reference
  // implementation before lowering any host or external operation.
  FlatSymbolRefAttr owner;
  for (auto &op : fn.front()) {
    if (isa<stream::SyncHostCallOp, stream::SyncBufferCallOp>(op))
      return BatchResult::failure(HEFRA_COMPILER_UNSUPPORTED, "host boundary");
    if (auto alloc = dyn_cast<stream::ResourceAllocOp>(op)) {
      if (owner && owner != alloc.getOwnerDeviceAttr())
        return invalid("nonlocal logical root");
      owner = alloc.getOwnerDeviceAttr();
    }
    if (auto exec = dyn_cast<stream::CmdExecuteOp>(op)) {
      auto &body = exec.getBody().front();
      if (!llvm::hasSingleElement(body) ||
          !isa<stream::CmdDispatchOp>(body.front()))
        return invalid("expected exactly one dispatch per submit");
      if (isa<FlatSymbolRefAttr>(
              cast<stream::CmdDispatchOp>(body.front()).getEntryPoint()))
        return BatchResult::failure(HEFRA_COMPILER_UNSUPPORTED,
                                    "external dispatch");
    }
  }
  if (!owner)
    return invalid("missing Stream root");
  auto *ctx = src.getContext();
  OpBuilder b(ctx);
  auto loc = b.getUnknownLoc();
  OwningOpRef<ModuleOp> module(ModuleOp::create(loc));
  if (auto crypto = src->getAttr("rns.crypto_context"))
    (*module)->setAttr("rns.crypto_context", crypto);
  b.setInsertionPointToEnd(module->getBody());
  for (auto exe : src.getOps<flow::ExecutableOp>())
    b.clone(*exe);
  auto buf = hal::BufferType::get(ctx);
  auto fence = hal::FenceType::get(ctx);
  auto cb = hal::CommandBufferType::get(ctx);
  SmallVector<Type> results(fn.getNumResults(), buf);
  auto host = func::FuncOp::create(
      b, loc, fn.getSymName(),
      b.getFunctionType({hal::ExecutableType::get(ctx)}, results));
  for (StringRef key : {"hefra.input_offsets", "hefra.input_lengths",
                        "hefra.naive_arena_bytes"}) {
    if (!fn->hasAttr(key))
      return invalid("missing Stream host IO metadata");
    host->setAttr(key, fn->getAttr(key));
  }
  b.setInsertionPointToStart(host.addEntryBlock());
  DenseMap<int64_t, Value> constants;
  DenseMap<Value, Value> env;
  auto imm = [&](int64_t n) -> Value {
    auto &v = constants[n];
    if (!v)
      v = arith::ConstantIntOp::create(b, loc, n, 64);
    return v;
  };
  Value device =
      hal::DeviceGetOp::create(b, loc, hal::DeviceType::get(ctx), owner);
  for (Operation &op : fn.front()) {
    SmallVector<Value> args;
    for (auto operand : op.getOperands()) {
      auto v = env.lookup(operand);
      if (!v)
        return invalid("unresolved Stream operand");
      args.push_back(v);
    }
    Value value;
    if (auto alloc = dyn_cast<stream::ResourceAllocOp>(op)) {
      auto root = hal::AllocatorAllocateOp::create(b, loc, buf, device,
                                                   imm(alloc.getLength()), 7u);
      root->setAttr("hefra.resource", alloc.getAllocIdAttr());
      value = root;
    } else if (auto view = dyn_cast<stream::ResourceSubviewOp>(op)) {
      auto off = imm(view.getCheckedAbsOffset());
      auto n = imm(view.getLength());
      value = hal::BufferSubspanOp::create(b, loc, buf, args[0], off, n);
    } else if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      auto attr = dyn_cast<IntegerAttr>(c.getValue());
      if (!attr || !attr.getValue().isSignedIntN(64))
        return invalid("expected static integer constant");
      value = imm(attr.getValue().getSExtValue());
    } else if (isa<stream::TimepointImmediateOp>(op)) {
      value = hal::FenceCreateOp::create(b, loc, fence);
    } else if (auto load = dyn_cast<stream::ParamLoadOp>(op)) {
      auto p = op.getAttrOfType<IntegerAttr>("hefra.param");
      if (!p)
        return invalid("missing logical parameter ordinal");
      auto copy = hal::DeviceQueueParamLoadOp::create(
          b, loc, fence, device, 0u, args[0], args[1], load.getScope(),
          load.getKey(), load.getSpans());
      copy->setAttr("hefra.param", p);
      value = copy;
    } else if (auto exec = dyn_cast<stream::CmdExecuteOp>(op)) {
      auto &body = exec.getBody().front();
      auto cmd = cast<stream::CmdDispatchOp>(body.front());
      auto ordinal = cmd->getAttrOfType<IntegerAttr>("hefra.ordinal");
      auto formats = cmd->getAttrOfType<DenseI8ArrayAttr>("hefra.formats");
      if (!ordinal || !ordinal.getType().isSignlessInteger(32) || !formats ||
          !cmd.getConstants().empty())
        return invalid("invalid logical dispatch metadata");
      SmallVector<Value> v;
      for (auto arg : cmd.getOperands()) {
        auto a = dyn_cast<BlockArgument>(arg);
        if (!a || a.getOwner() != &body || a.getArgNumber() + 1 >= args.size())
          return invalid("unresolved Stream capture");
        v.push_back(args[1 + a.getArgNumber()]);
      }
      Value handle = hal::CommandBufferCreateOp::create(b, loc, cb, device);
      auto dispatch = hal::CommandBufferDispatchOp::create(
          b, loc, handle, host.getArgument(0), ordinal, v[0], v[1], v[2], v[3],
          v[4], v[5], v[6], ValueRange(v).drop_front(7), ValueRange{});
      dispatch->setAttr("hefra.formats", formats);
      dispatch->setAttr("hefra.entry", cmd.getEntryPoint());
      dispatch->setAttr("hefra.access", cmd.getBindingAccessAttr());
      hal::CommandBufferFinalizeOp::create(b, loc, handle);
      value = hal::DeviceQueueExecuteOp::create(b, loc, fence, device, 0u,
                                                args[0], handle);
    } else if (isa<stream::TimepointAwaitOp>(op)) {
      hal::FenceAwaitOp::create(b, loc, args[0]);
      continue;
    } else if (isa<func::ReturnOp>(op)) {
      func::ReturnOp::create(b, loc, args);
      continue;
    } else {
      return invalid("unsupported Stream operation");
    }
    env[op.getResult(0)] = value;
  }
  return bytecode(*module, input.limits.memoryBytes);
}
} // namespace hefra::compiler::physical
