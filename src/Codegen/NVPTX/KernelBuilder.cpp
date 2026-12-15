#include "Pointwise.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"

#include <tuple>
#include <utility>

using namespace mlir;

namespace hefra::nvptx {
namespace {

using U128 = unsigned __int128;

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
    // Drops only remap inputs: the output basis determines all arithmetic.
    // Use one carry-safe path for mixed bases, without a device-side branch.
    fullU32 = width == 4 && llvm::any_of(qs, [](uint64_t prime) {
                return prime >= (UINT64_C(1) << 31);
              });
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

  // The exact sum is < 2q. On overflow the wrapping subtraction restores
  // the lost word, giving the same canonical result as a wider subtraction.
  Value reduceOnce(Value a, Value carry = {}) {
    Value ge = cmp(LLVM::ICmpPredicate::uge, a, q);
    if (carry)
      ge = op<LLVM::OrOp>(ge, carry);
    return op<LLVM::SelectOp>(ge, op<LLVM::SubOp>(a, q), a);
  }
  Value add(Value lhs, Value rhs) {
    Value sum = op<LLVM::AddOp>(lhs, rhs);
    Value carry;
    if (fullU32)
      carry = cmp(LLVM::ICmpPredicate::ult, sum, lhs);
    return reduceOnce(sum, carry);
  }
  Value neg(Value a) {
    auto zero = op<LLVM::ConstantOp>(word, 0);
    return op<LLVM::SelectOp>(cmp(LLVM::ICmpPredicate::eq, a, zero), zero,
                              op<LLVM::SubOp>(q, a));
  }
  Value sub(Value lhs, Value rhs) {
    Value diff = op<LLVM::SubOp>(lhs, rhs);
    return op<LLVM::SelectOp>(cmp(LLVM::ICmpPredicate::uge, lhs, rhs), diff,
                              op<LLVM::AddOp>(diff, q));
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
    if (width == 4 && !fullU32)
      return reduceOnce(high(op<LLVM::AddOp>(ab, kq)));
    // The low halves cancel, with a carry iff lo != 0. For canonical
    // operands high(ab) <= q-2, so adding this carry cannot wrap. Only
    // the final sum (< 2q) may need a 33rd bit for full-width u32 primes.
    Value carry = op<LLVM::ZExtOp>(
        word, cmp(LLVM::ICmpPredicate::ne, lo, op<LLVM::ConstantOp>(word, 0)));
    return add(op<LLVM::AddOp>(high(ab), carry), high(kq));
  }
  Value mul(Value lhs, Value rhs) { return mont(mont(lhs, rhs), r2); }

  Value dropLimbs(rns::DropLimbsOp drop, Value l, Value j) {
    auto &perm = permutations[drop];
    if (!perm) {
      auto src = drop.getInput().getType().getBasis().getIds();
      SmallVector<uint64_t> map;
      for (int64_t id : drop.getOut().getType().getBasis().getIds())
        map.push_back(llvm::find(src, id) - src.begin());
      perm = table(b.getI32Type(), map);
    }
    auto remap =
        op<LLVM::ZExtOp>(b.getI64Type(), tableLoad(perm, b.getI32Type(), l));
    return scalar(drop.getInput(), remap, j);
  }
  Value reverse(Value j) {
    return op<LLVM::LShrOp>(op<LLVM::BitReverseOp>(j),
                            index(64 - llvm::Log2_64(catalog.n)));
  }
  Value automorphism(rns::AutomorphismOp autom, Value l, Value j) {
    auto mask = 2 * catalog.n - 1;
    uint64_t g = autom.getGaloisElt() & mask;
    Value a = autom.getInput();
    if (autom.getOut().getType().getDomain() == "ntt") {
      Value odd =
          op<LLVM::OrOp>(op<LLVM::ShlOp>(reverse(j), index(1)), index(1));
      Value e = op<LLVM::AndOp>(op<LLVM::MulOp>(odd, index(g)), index(mask));
      return scalar(a, l, reverse(op<LLVM::LShrOp>(e, index(1))));
    }
    Value e = op<LLVM::AndOp>(op<LLVM::MulOp>(j, index(inverseOdd(g) & mask)),
                              index(mask));
    Value y = scalar(a, l, op<LLVM::AndOp>(e, index(catalog.n - 1)));
    return op<LLVM::SelectOp>(
        cmp(LLVM::ICmpPredicate::uge, e, index(catalog.n)), neg(y), y);
  }

  template <typename Op>
  std::pair<Value, Value> binaryOperands(Op inst, Value l, Value j) {
    Value lhs = scalar(inst.getA(), l, j);
    return {lhs, scalar(inst.getB(), l, j)};
  }
  Value emitScalarOp(Operation *inst, Value l, Value j) {
    // checkBody has already verified every instruction, even unused ones.
    return llvm::TypeSwitch<Operation *, Value>(inst)
        .Case<UnrealizedConversionCastOp>(
            [&](auto cast) { return scalar(cast.getInputs().front(), l, j); })
        .Case<rns::DropLimbsOp>(
            [&](auto drop) { return dropLimbs(drop, l, j); })
        .Case<rns::AutomorphismOp>(
            [&](auto autom) { return automorphism(autom, l, j); })
        .Case<rns::PolyNegOp>(
            [&](auto n) { return neg(scalar(n.getA(), l, j)); })
        .Case<rns::PolyAddOp>([&](auto inst) {
          auto [lhs, rhs] = binaryOperands(inst, l, j);
          return add(lhs, rhs);
        })
        .Case<rns::PolySubOp>([&](auto inst) {
          auto [lhs, rhs] = binaryOperands(inst, l, j);
          return sub(lhs, rhs);
        })
        .Case<rns::PolyMulOp>([&](auto inst) {
          auto [lhs, rhs] = binaryOperands(inst, l, j);
          return mul(lhs, rhs);
        })
        .Case<rns::PolyMaddOp>([&](auto madd) {
          auto [lhs, rhs] = binaryOperands(madd, l, j);
          Value product = mul(lhs, rhs);
          return add(product, scalar(madd.getC(), l, j));
        })
        .Default([](Operation *) -> Value {
          llvm_unreachable("unsupported op in verified pointwise body");
        });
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
      x = emitScalarOp(v.getDefiningOp(), l, j);
    }
    cache.try_emplace(key, x);
    return x;
  }
  ModuleOp device;
  OpBuilder b;
  Location loc;
  const Catalog &catalog;
  unsigned width;
  bool fullU32;
  IntegerType word, wide;
  ConstantPool &pool;
  Block *entry;
  Value q, negInv, r2;
  DenseMap<std::tuple<Value, Value, Value>, Value> cache;
  DenseMap<Operation *, LLVM::GlobalOp> permutations;
};

} // namespace

llvm::Error emitKernels(ModuleOp device, const Catalog &catalog, unsigned width,
                        ExecutableSelection selection,
                        std::vector<NvptxKernel> &kernels) {
  ConstantPool pool;
  pool.names = std::move(selection.names);
  for (auto exe : selection.ordered) {
    auto fn = checkBody(exe, catalog, width);
    if (!fn)
      return fn.takeError();
    KernelBuilder(device, catalog, width, pool).emit(exe.getSymName(), *fn);
    kernels.push_back({exe.getSymName().str(), fn->getNumArguments() + 1});
  }
  return llvm::Error::success();
}

} // namespace hefra::nvptx
