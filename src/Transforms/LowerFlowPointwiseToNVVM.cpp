#include "hefra/Codegen/NvptxEmit.h"
#include "hefra/Dialect/Flow/FlowDialect.h"
#include "hefra/Dialect/RNS/RNSDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace hefra {
namespace {
struct Catalog {
  uint64_t n;
  DenseMap<int64_t, uint64_t> primes;
};

int64_t integer(Attribute a) {
  auto i = dyn_cast_if_present<IntegerAttr>(a);
  return i && i.getType().isSignlessInteger(64) ? i.getInt() : -1;
}

// Same deterministic Miller-Rabin witnesses as the CPU backend. All wide
// remainders here specialize constants on the host; none enter device IR.
using U128 = unsigned __int128;
bool isPrime(uint64_t q) {
  uint64_t d = q - 1;
  while (!(d & 1))
    d >>= 1;
  for (uint64_t a : {2, 325, 9375, 28178, 450775, 9780504, 1795265022}) {
    if (a % q == 0)
      continue;
    uint64_t x = 1;
    for (uint64_t n = d; n; n >>= 1) {
      if (n & 1)
        x = U128(x) * a % q;
      a = U128(a) * a % q;
    }
    if (x == 1)
      continue;
    for (uint64_t n = d; x != q - 1 && n < (q - 1) / 2; n <<= 1)
      x = U128(x) * x % q;
    if (x != q - 1)
      return false;
  }
  return true;
}

llvm::Expected<Catalog> readCatalog(ModuleOp input, int width) {
  auto spec = input->getAttrOfType<DictionaryAttr>("rns.crypto_context");
  if (!spec)
    return llvm::createStringError("expected rns.crypto_context dictionary");
  auto ring = spec.getAs<DictionaryAttr>("ring");
  auto n = ring ? integer(ring.get("N")) : -1;
  if (n < 2 || !llvm::isPowerOf2_64(n))
    return llvm::createStringError("ring.N must be a power of two >= 2");
  Catalog catalog;
  catalog.n = static_cast<uint64_t>(n);
  DenseSet<uint64_t> moduli;
  for (StringRef key : {"working_prime_universe", "ordered_P"}) {
    auto entries = spec.getAs<ArrayAttr>(key);
    if (!entries || (key == "working_prime_universe" && entries.empty()))
      return llvm::createStringError("invalid prime catalogue: " + key);
    for (Attribute a : entries) {
      auto dict = dyn_cast<DictionaryAttr>(a);
      auto id = integer(dict ? dict.get("id") : a);
      auto q = integer(dict ? dict.get("value") : a);
      int64_t limit = INT64_C(1) << (width == 4 ? 30 : 60);
      if (id < 0 || q <= 2 || q >= limit || !(q & 1) || !isPrime(q) ||
          !catalog.primes.try_emplace(id, q).second || !moduli.insert(q).second)
        return llvm::createStringError(
            "invalid prime, width or duplicate prime ID in " + key);
    }
  }
  return catalog;
}

rns::PolyType unbox(Type t) {
  if (auto box = dyn_cast<RankedTensorType>(t);
      box && box.getRank() == 0 && !box.getEncoding())
    t = box.getElementType();
  return dyn_cast<rns::PolyType>(t);
}

llvm::Expected<func::FuncOp> checkBody(flow::ExecutableOp exe,
                                       const Catalog &catalog, unsigned width) {
  func::FuncOp fn;
  flow::ExecutableExportOp decl;
  for (Operation &op : exe.getBody().front()) {
    if (!fn && isa<func::FuncOp>(op))
      fn = cast<func::FuncOp>(op);
    else if (!decl && isa<flow::ExecutableExportOp>(op))
      decl = cast<flow::ExecutableExportOp>(op);
    else
      return llvm::createStringError(
          "expected one function and one export in @" + exe.getSymName());
  }
  if (!fn || !decl || decl.getEntry() != "entry" ||
      fn.getSymName() != "entry" || !fn.getBody().hasOneBlock() ||
      fn.getNumResults() != 1 || fn.getNumArguments() == 0 ||
      (uint64_t(fn.getNumArguments()) + 1) * 8 > 32764)
    return llvm::createStringError(
        "expected a single-block exported @entry with K inputs and one output");
  auto out = unbox(fn.getResultTypes().front());
  auto valid = [&](Type t) {
    auto p = unbox(t);
    if (!p || !out || p.getCtx() != out.getCtx())
      return false;
    auto ids = p.getBasis().getIds();
    return !ids.empty() && ids.size() <= UINT32_MAX &&
           catalog.n <= UINT64_MAX / ids.size() / width &&
           llvm::all_of(
               ids, [&](int64_t id) { return catalog.primes.contains(id); });
  };
  if (!valid(fn.getResultTypes().front()) ||
      !llvm::all_of(fn.getArgumentTypes(), valid))
    return llvm::createStringError(
        "expected polynomial ports in the crypto context and prime catalogue");
  // Audit even dead instructions. Do not interpret a conversion_cast as a
  // license to reinterpret a basis, domain, shape or memory encoding.
  for (Operation &op : fn.getBody().front()) {
    if (isa<func::ReturnOp>(op))
      continue;
    if (isa<UnrealizedConversionCastOp>(op)) {
      if (op.getNumOperands() != 1 || op.getNumResults() != 1 ||
          op.getOperand(0).getType() == op.getResult(0).getType() ||
          unbox(op.getOperand(0).getType()) != unbox(op.getResult(0).getType()))
        return llvm::createStringError("invalid pointwise tensor cast");
    } else if (!isa<rns::PolyAddOp, rns::PolySubOp, rns::PolyNegOp,
                    rns::PolyMulOp, rns::PolyMaddOp, rns::DropLimbsOp,
                    rns::AutomorphismOp>(op)) {
      return llvm::createStringError("unsupported pointwise operation: " +
                                     op.getName().getStringRef());
    }
    if (!valid(op.getResult(0).getType()))
      return llvm::createStringError(
          "invalid polynomial context or basis in pointwise body");
  }
  return fn;
}

// An odd number is its own inverse mod 2. Six Newton steps double the
// precision six times, giving the inverse mod 2^64 (also mod any smaller 2^k).
uint64_t inverseOdd(uint64_t a) {
  uint64_t x = 1;
  for (unsigned i = 0; i < 6; ++i)
    x *= 2 - a * x;
  return x;
}

// An image can contain many different expressions over the same basis. Do not
// pay the (limited) PTX .const space for their identical tables repeatedly.
struct ConstantPool {
  llvm::StringSet<> names;
  unsigned serial = 0;
  DenseMap<Attribute, LLVM::GlobalOp> tables;
};

class KernelBuilder {
public:
  KernelBuilder(ModuleOp device, const Catalog &catalog, unsigned width,
                ConstantPool &pool)
      : device(device), b(device.getContext()), loc(device.getLoc()),
        catalog(catalog), width(width), word(b.getIntegerType(width * 8)),
        wide(b.getIntegerType(width * 16)), pool(pool) {}

  void emit(StringRef name, func::FuncOp source) {
    unsigned count = source.getNumArguments() + 1;
    auto ptr = LLVM::LLVMPointerType::get(b.getContext());
    SmallVector<Type> params(count, ptr);
    auto type = LLVM::LLVMFunctionType::get(
        LLVM::LLVMVoidType::get(b.getContext()), params);
    b.setInsertionPointToEnd(device.getBody());
    auto fn =
        LLVM::LLVMFuncOp::create(b, loc, name, type, LLVM::Linkage::External);
    fn->setAttr(NVVM::NVVMDialect::getKernelFuncAttrName(), b.getUnitAttr());
    fn->setAttr(NVVM::NVVMDialect::getReqntidAttrName(),
                b.getDenseI32ArrayAttr({256, 1, 1}));
    entry = fn.addEntryBlock(b);
    Block *body = b.createBlock(&fn.getBody());
    Block *exit = b.createBlock(&fn.getBody());
    LLVM::ReturnOp::create(b, loc, ValueRange{});
    b.setInsertionPointToEnd(entry);
    auto i64 = b.getI64Type(), i32 = b.getI32Type();
    Value tx = op<LLVM::ZExtOp>(i64, op<NVVM::ThreadIdXOp>(i32));
    Value bx = op<LLVM::ZExtOp>(i64, op<NVVM::BlockIdXOp>(i32));
    Value l = op<LLVM::ZExtOp>(i64, op<NVVM::BlockIdYOp>(i32));
    Value j = op<LLVM::AddOp>(op<LLVM::MulOp>(bx, index(256)), tx);
    auto ids = unbox(source.getResultTypes().front()).getBasis().getIds();
    auto outside =
        op<LLVM::OrOp>(cmp(LLVM::ICmpPredicate::uge, j, index(catalog.n)),
                       cmp(LLVM::ICmpPredicate::uge, l, index(ids.size())));
    LLVM::CondBrOp::create(b, loc, outside, exit, body);
    b.setInsertionPointToEnd(body);

    SmallVector<uint64_t> qs, inverses, squares;
    for (int64_t id : ids) {
      auto prime = catalog.primes.lookup(id);
      qs.push_back(prime);
      inverses.push_back(0 - inverseOdd(prime));
      U128 r = (U128(1) << (8 * width)) % prime;
      squares.push_back(r * r % prime);
    }
    q = tableLoad(table(word, qs), word, l);
    negInv = tableLoad(table(word, inverses), word, l);
    r2 = tableLoad(table(word, squares), word, l);
    auto ret = cast<func::ReturnOp>(source.getBody().front().getTerminator());
    Value value = scalar(ret.getOperand(0), l, j);
    LLVM::StoreOp::create(b, loc, value,
                          address(entry->getArgument(count - 1), l, j), width);
    LLVM::BrOp::create(b, loc, exit);
  }

private:
  template <class Op, class... Args> Value op(Args &&...args) {
    return Op::create(b, loc, std::forward<Args>(args)...).getResult();
  }
  Value index(uint64_t n) { return op<LLVM::ConstantOp>(b.getI64Type(), n); }
  Value cmp(LLVM::ICmpPredicate p, Value a, Value c) {
    return op<LLVM::ICmpOp>(p, a, c);
  }
  Value address(Value ptr, Value l, Value j) {
    Value offset = op<LLVM::AddOp>(op<LLVM::MulOp>(l, index(catalog.n)), j);
    return op<LLVM::GEPOp>(ptr.getType(), word, ptr, ValueRange{offset});
  }
  LLVM::GlobalOp table(IntegerType elem, ArrayRef<uint64_t> values) {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(device.getBody());
    SmallVector<APInt> bits;
    for (auto v : values)
      bits.emplace_back(elem.getWidth(), v, /*isSigned=*/false,
                        /*implicitTrunc=*/true);
    auto init = DenseIntElementsAttr::get(
        RankedTensorType::get({int64_t(bits.size())}, elem), bits);
    auto &global = pool.tables[init];
    if (global)
      return global;
    std::string name;
    do {
      name = "__hefra_table_" + std::to_string(pool.serial++);
    } while (!pool.names.insert(name).second);
    auto array = LLVM::LLVMArrayType::get(elem, values.size());
    global =
        LLVM::GlobalOp::create(b, loc, array, true, LLVM::Linkage::Internal,
                               name, init, elem.getWidth() / 8,
                               /*addrSpace=*/4);
    return global;
  }
  Value tableLoad(LLVM::GlobalOp global, Type elem, Value l) {
    Value base = op<LLVM::AddressOfOp>(global);
    Value ptr = op<LLVM::GEPOp>(base.getType(), global.getGlobalType(), base,
                                ArrayRef<LLVM::GEPArg>{0, l});
    return op<LLVM::LoadOp>(elem, ptr);
  }
  Value reduceOnce(Value a) {
    return op<LLVM::SelectOp>(cmp(LLVM::ICmpPredicate::uge, a, q),
                              op<LLVM::SubOp>(a, q), a);
  }
  Value neg(Value a) {
    auto zero = op<LLVM::ConstantOp>(word, 0);
    return op<LLVM::SelectOp>(cmp(LLVM::ICmpPredicate::eq, a, zero), zero,
                              op<LLVM::SubOp>(q, a));
  }
  Value mont(Value a, Value c) {
    auto product = [&](Value x, Value y) {
      return op<LLVM::MulOp>(op<LLVM::ZExtOp>(wide, x),
                             op<LLVM::ZExtOp>(wide, y));
    };
    auto high = [&](Value x) {
      return op<LLVM::TruncOp>(
          word, op<LLVM::LShrOp>(x, op<LLVM::ConstantOp>(wide, width * 8)));
    };
    Value ab = product(a, c);
    Value lo = op<LLVM::TruncOp>(word, ab);
    Value kq = product(op<LLVM::MulOp>(lo, negInv), q);
    if (width == 4)
      return reduceOnce(high(op<LLVM::AddOp>(ab, kq)));
    // The low halves cancel. Their carry is one iff lo != 0, and the
    // high-half sum is < 2q, so even 60-bit primes cannot overflow it.
    Value carry = op<LLVM::ZExtOp>(
        word, cmp(LLVM::ICmpPredicate::ne, lo, op<LLVM::ConstantOp>(word, 0)));
    return reduceOnce(
        op<LLVM::AddOp>(op<LLVM::AddOp>(high(ab), high(kq)), carry));
  }
  Value reverse(Value j) {
    return op<LLVM::LShrOp>(op<LLVM::BitReverseOp>(j),
                            index(64 - llvm::Log2_64(catalog.n)));
  }

  // A demand denotes a single canonical residue of an SSA value, not a whole
  // polynomial. Different use sites may need different permutations. Drops
  // preserve the prime, so q/negInv/r2 ALWAYS use the output limb coordinate.
  Value scalar(Value v, Value l, Value j) {
    auto key = std::make_tuple(v, l, j);
    if (auto it = cache.find(key); it != cache.end())
      return it->second;
    Value x;
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      x = op<LLVM::LoadOp>(
          word, address(entry->getArgument(arg.getArgNumber()), l, j), width);
    } else {
      Operation *inst = v.getDefiningOp();
      Value a = inst->getOperand(0);
      if (isa<UnrealizedConversionCastOp>(inst)) {
        x = scalar(a, l, j);
      } else if (isa<rns::DropLimbsOp>(inst)) {
        auto &perm = permutations[inst];
        if (!perm) {
          auto src = unbox(a.getType()).getBasis().getIds();
          SmallVector<uint64_t> map;
          for (int64_t id : unbox(v.getType()).getBasis().getIds())
            map.push_back(llvm::find(src, id) - src.begin());
          perm = table(b.getI32Type(), map);
        }
        auto remap = op<LLVM::ZExtOp>(b.getI64Type(),
                                      tableLoad(perm, b.getI32Type(), l));
        x = scalar(a, remap, j);
      } else if (auto autom = dyn_cast<rns::AutomorphismOp>(inst)) {
        auto mask = 2 * catalog.n - 1;
        uint64_t g = autom.getGaloisElt() & mask;
        if (unbox(v.getType()).getDomain() == "ntt") {
          Value odd =
              op<LLVM::OrOp>(op<LLVM::ShlOp>(reverse(j), index(1)), index(1));
          Value e =
              op<LLVM::AndOp>(op<LLVM::MulOp>(odd, index(g)), index(mask));
          x = scalar(a, l, reverse(op<LLVM::LShrOp>(e, index(1))));
        } else {
          Value e = op<LLVM::AndOp>(
              op<LLVM::MulOp>(j, index(inverseOdd(g) & mask)), index(mask));
          Value y = scalar(a, l, op<LLVM::AndOp>(e, index(catalog.n - 1)));
          x = op<LLVM::SelectOp>(
              cmp(LLVM::ICmpPredicate::uge, e, index(catalog.n)), neg(y), y);
        }
      } else {
        Value lhs = scalar(a, l, j);
        if (isa<rns::PolyNegOp>(inst)) {
          x = neg(lhs);
        } else {
          Value rhs = scalar(inst->getOperand(1), l, j);
          if (isa<rns::PolyAddOp>(inst))
            x = reduceOnce(op<LLVM::AddOp>(lhs, rhs));
          else if (isa<rns::PolySubOp>(inst)) {
            Value diff = op<LLVM::SubOp>(lhs, rhs);
            x = op<LLVM::SelectOp>(cmp(LLVM::ICmpPredicate::uge, lhs, rhs),
                                   diff, op<LLVM::AddOp>(diff, q));
          } else {
            x = mont(mont(lhs, rhs), r2);
            if (isa<rns::PolyMaddOp>(inst))
              x = reduceOnce(
                  op<LLVM::AddOp>(x, scalar(inst->getOperand(2), l, j)));
          }
        }
      }
    }
    cache.try_emplace(key, x);
    return x;
  }
  ModuleOp device;
  OpBuilder b;
  Location loc;
  const Catalog &catalog;
  unsigned width;
  IntegerType word, wide;
  ConstantPool &pool;
  Block *entry;
  Value q, negInv, r2;
  DenseMap<std::tuple<Value, Value, Value>, Value> cache;
  DenseMap<Operation *, LLVM::GlobalOp> permutations;
};
} // namespace

llvm::Error lowerFlowPointwiseToNVVM(ModuleOp input, ModuleOp device,
                                     int wordBytes, NvptxEntries entries,
                                     std::vector<NvptxKernel> &kernels) {
  if (failed(verify(input)))
    return llvm::createStringError("invalid input module for NVPTX codegen");
  auto catalog = readCatalog(input, wordBytes);
  if (!catalog)
    return catalog.takeError();
  llvm::StringMap<flow::ExecutableOp> byName;
  SmallVector<flow::ExecutableOp> ordered;
  auto walked = input.walk<WalkOrder::PreOrder>([&](flow::ExecutableOp exe) {
    if (!byName.try_emplace(exe.getSymName(), exe).second)
      return WalkResult::interrupt();
    ordered.push_back(exe);
    return WalkResult::skip();
  });
  if (walked.wasInterrupted())
    return llvm::createStringError("ambiguous flow.executable name");
  if (entries) {
    ordered.clear();
    for (auto name : *entries) {
      auto exe = byName.lookup(name);
      if (!exe)
        return llvm::createStringError("missing flow.executable: " + name);
      ordered.push_back(exe);
    }
  }
  if (ordered.empty())
    return llvm::createStringError("no flow.executable selected");
  ConstantPool pool;
  for (auto exe : ordered) {
    auto name = exe.getSymName();
    if (name.empty() || name.size() > 255 || llvm::isDigit(name.front()) ||
        !llvm::all_of(name,
                      [](char c) { return llvm::isAlnum(c) || c == '_'; }) ||
        !pool.names.insert(name).second)
      return llvm::createStringError("invalid or duplicate CUDA entry name: " +
                                     name);
  }
  for (auto exe : ordered) {
    auto fn = checkBody(exe, *catalog, wordBytes);
    if (!fn)
      return fn.takeError();
    KernelBuilder(device, *catalog, wordBytes, pool)
        .emit(exe.getSymName(), *fn);
    kernels.push_back({exe.getSymName().str(), fn->getNumArguments() + 1});
  }
  return llvm::Error::success();
}
} // namespace hefra
