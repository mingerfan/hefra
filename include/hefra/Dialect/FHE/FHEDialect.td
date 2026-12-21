#ifndef HEFRA_DIALECT_FHE_FHEDIALECT_TD
#define HEFRA_DIALECT_FHE_FHEDIALECT_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def FHE_Dialect : Dialect {
  let name = "fhe";
  let cppNamespace = "::hefra::fhe";
  let summary = "Slot-level CKKS mathematics";
  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;
}

class FHE_Type<string name, string mnem> : TypeDef<FHE_Dialect, name> {
  let mnemonic = mnem;
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}

def FHE_Level : OptionalParameter<"std::optional<int32_t>"> {
  let parser = [{parseLevel($_parser)}];
  let printer = [{$_printer << *$_self}];
}

def FHE_Ct : FHE_Type<"Ct", "ct"> {
  let parameters = (ins "::mlir::FlatSymbolRefAttr":$ctx,
                        "::mlir::FlatSymbolRefAttr":$keyset,
                        FHE_Level:$level, "int32_t":$ncomp,
                        OptionalParameter<"::mlir::FloatAttr">:$scale);
}
def FHE_Pt : FHE_Type<"Pt", "pt"> {
  let parameters = (ins "::mlir::FlatSymbolRefAttr":$ctx, FHE_Level:$level,
                        OptionalParameter<"::mlir::FloatAttr">:$scale);
}

class FHE_Attr<string name, string mnem> : AttrDef<FHE_Dialect, name> {
  let mnemonic = mnem;
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}
// Structured form of the versioned mathematical context. This is data, not
// a target-dependent storage or launch configuration.
def FHE_CryptoContext : FHE_Attr<"CryptoContext", "crypto_context"> {
  let parameters = (ins "::mlir::DictionaryAttr":$spec);
  let assemblyFormat = "`<` $spec `>`";
}
def FHE_RegionContract : FHE_Attr<"RegionContract", "region_contract"> {
  let parameters = (ins "int32_t":$depth_cost, "::mlir::StringAttr":$scale_mode);
}
def FHE_CustomContract : FHE_Attr<"CustomContract", "custom_contract"> {
  let parameters = (ins "::mlir::Attribute":$level_rule,
                        "::mlir::Attribute":$scale_rule,
                        "::mlir::ArrayAttr":$required_evks,
                        OptionalParameter<"::mlir::DictionaryAttr">:$numerical_transfer);
}

def FHE_Encoded : AnyTypeOf<[FHE_Ct, FHE_Pt]>;
def FHE_Slots : RankedTensorOf<[F64], [HasAnyRankOfPred<[1]>, HasStaticShapePred]>;
def FHE_Port : AnyTypeOf<[FHE_Ct, FHE_Pt, FHE_Slots]>;

class FHE_Op<string mnem, list<Trait> traits = [Pure]> : Op<FHE_Dialect, mnem, traits>;
class FHE_MathOp<string mnem, dag args> : FHE_Op<mnem> {
  let arguments = args;
  let results = (outs FHE_Ct:$result);
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}
class FHE_UnaryOp<string mnem> : FHE_MathOp<mnem, (ins FHE_Ct:$in)>;
class FHE_BinaryOp<string mnem> : FHE_MathOp<mnem, (ins FHE_Ct:$lhs, FHE_Ct:$rhs)>;
class FHE_PlainOp<string mnem> : FHE_MathOp<mnem, (ins FHE_Ct:$ct, FHE_Pt:$pt)>;

def FHE_AddOp : FHE_BinaryOp<"add">;
def FHE_SubOp : FHE_BinaryOp<"sub">;
def FHE_NegOp : FHE_UnaryOp<"neg">;
def FHE_AddPlainOp : FHE_PlainOp<"add_plain">;
def FHE_SubPlainOp : FHE_PlainOp<"sub_plain">;
def FHE_MulOp : FHE_BinaryOp<"mul">;
def FHE_SquareOp : FHE_UnaryOp<"square">;
def FHE_MulPlainOp : FHE_PlainOp<"mul_plain">;
def FHE_RotateOp : FHE_MathOp<"rotate", (ins FHE_Ct:$in, I32Attr:$step)>;
def FHE_ConjugateOp : FHE_UnaryOp<"conjugate">;

def FHE_ConstRawOp : FHE_Op<"const_raw"> {
  let arguments = (ins StrAttr:$raw_id, StrAttr:$sha256, DenseI64ArrayAttr:$shape);
  let results = (outs FHE_Slots:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
  let hasVerifier = 1;
}
def FHE_EncodeOp : FHE_Op<"encode"> {
  let arguments = (ins FHE_Slots:$raw, OptionalAttr<I32Attr>:$level,
                       OptionalAttr<F64Attr>:$scale);
  let results = (outs FHE_Pt:$result);
  let assemblyFormat = "$raw attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}
def FHE_PolyEvalOp : FHE_MathOp<"poly_eval", (ins FHE_Ct:$x, F64ElementsAttr:$coeffs,
                                              StrAttr:$basis, F64ArrayAttr:$domain)>;
def FHE_NonlinearOp : FHE_MathOp<"nonlinear", (ins FHE_Ct:$x, StrAttr:$fn, StrAttr:$profile,
                                               OptionalAttr<DictionaryAttr>:$params,
                                               OptionalAttr<F64ArrayAttr>:$domain)>;

def FHE_RelinOp : FHE_UnaryOp<"relin">;
// Internal planned primitive. The input type supplies the source keyset.
def FHE_KeySwitchOp : FHE_MathOp<"key_switch", (ins FHE_Ct:$in, FlatSymbolRefAttr:$destination)>;
def FHE_RescaleNextOp : FHE_UnaryOp<"rescale_next">;
def FHE_ModDropOp : FHE_MathOp<"mod_drop", (ins FHE_Ct:$in, I32Attr:$target_level)>;
def FHE_ReinterpretScaleOp : FHE_MathOp<"reinterpret_scale",
                                        (ins FHE_Ct:$in, F64Attr:$target_scale)>;
// Only an explicit real_projection=true permits discarding the imaginary slots.
def FHE_BootstrapOp : FHE_MathOp<"bootstrap", (ins FHE_Ct:$in, OptionalAttr<I32Attr>:$target_level,
                                                   OptionalAttr<BoolAttr>:$real_projection)>;

def FHE_RegionOp : FHE_Op<"region", [IsolatedFromAbove, SingleBlock, RecursiveMemoryEffects]> {
  let arguments = (ins Variadic<FHE_Port>:$args, FHE_RegionContract:$contract);
  let results = (outs Variadic<FHE_Port>:$outputs);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = [{ `(` $args `)` attr-dict-with-keyword $body `:`
                          functional-type($args, $outputs) }];
  let hasRegionVerifier = 1;
}
def FHE_YieldOp : FHE_Op<"yield", [Pure, Terminator, HasParent<"RegionOp">]> {
  let arguments = (ins Variadic<FHE_Port>:$values);
  let assemblyFormat = "attr-dict ($values^ `:` type($values))?";
}
def FHE_CustomCallOp : FHE_Op<"custom_call"> {
  // Resolving the versioned semantic contract of callee is a Stage 1 check.
  let extraClassDeclaration = [{
    ::mlir::LogicalResult verifyRouteB(::mlir::Operation *module);
  }];
  let arguments = (ins Variadic<FHE_Encoded>:$args, SymbolRefAttr:$callee,
                       OptionalAttr<DictionaryAttr>:$params);
  let results = (outs Variadic<FHE_Encoded>:$outputs);
  let assemblyFormat = "$callee `(` $args `)` attr-dict `:` functional-type($args, $outputs)";
  let hasVerifier = 1;
}

#endif // HEFRA_DIALECT_FHE_FHEDIALECT_TD
