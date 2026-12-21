#ifndef HEFRA_DIALECT_RNS_TD
#define HEFRA_DIALECT_RNS_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def RNS_Dialect : Dialect {
  let name = "rns";
  let cppNamespace = "::hefra::rns";
  let summary = "Hardware-independent, exact integer CRT operations";
  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;
}

// Keep the ID order: neither a limb count nor a sorted set identifies a basis.
class RNS_Ids<string T> : ArrayRefParameter<T, "ordered stable IDs"> {
  let parser = "parseIds<" # T # ">($_parser)";
  let printer = [{printIds($_printer, $_self)}];
}
def RNS_BasisAttr : AttrDef<RNS_Dialect, "Basis"> {
  let mnemonic = "basis";
  let parameters = (ins RNS_Ids<"int64_t">:$ids);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}

def RNS_Keyword : StringRefParameter<"bare keyword"> {
  let parser = [{parseKeywordParam($_parser)}];
  let printer = [{$_printer << $_self}];
}
def RNS_BasisParam : AttrOrTypeParameter<"::hefra::rns::BasisAttr", "qualified ordered basis"> {
  let parser = [{parseBasisParam($_parser)}];
  let printer = [{$_printer.printAttribute($_self)}];
}
def RNS_GaloisElt : OptionalParameter<"std::optional<int64_t>"> {
  let parser = [{parseGaloisElt($_parser)}];
  let printer = [{$_printer << *$_self}];
}

class RNS_Type<string cppName, string mnem, dag params>
    : TypeDef<RNS_Dialect, cppName> {
  let mnemonic = mnem;
  let parameters = params;
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
}
def RNS_Poly : RNS_Type<"Poly", "poly", (ins
  "::mlir::FlatSymbolRefAttr":$ctx, RNS_BasisParam:$basis, RNS_Keyword:$domain)>;
def RNS_Ct : RNS_Type<"Ct", "ct", (ins
  "::mlir::FlatSymbolRefAttr":$ctx, "::mlir::FlatSymbolRefAttr":$keyset,
  RNS_BasisParam:$basis, "int32_t":$ncomp, RNS_Keyword:$domain,
  "::mlir::FloatAttr":$scale)>;
def RNS_Pt : RNS_Type<"Pt", "pt", (ins
  "::mlir::FlatSymbolRefAttr":$ctx, RNS_BasisParam:$basis, RNS_Keyword:$domain,
  "::mlir::FloatAttr":$scale)>;
def RNS_Evk : RNS_Type<"Evk", "evk", (ins
  "::mlir::FlatSymbolRefAttr":$ctx, "::mlir::FlatSymbolRefAttr":$keyset,
  RNS_Keyword:$kind, RNS_GaloisElt:$galois_elt, "::mlir::StringAttr":$src,
  "::mlir::StringAttr":$dst, RNS_BasisParam:$basis, RNS_Ids<"int32_t">:$active_digits)>;

// Ops share one assembly form: operands, attribute dictionary, function type.
// Types always carry their complete ordered basis; it is never inferred from
// the number of limbs.
class RNS_Op<string mnem, dag args, dag rets, list<Trait> traits = []>
    : Op<RNS_Dialect, mnem, traits> {
  let arguments = args;
  let results = rets;
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}
class RNS_PolyArithmetic<string mnem, dag args, bit nttOnly = 0>
    : RNS_Op<mnem, args, (outs RNS_Poly:$out), [Pure, SameOperandsAndResultType]> {
  let hasVerifier = nttOnly;
}
def RNS_PolyAddOp : RNS_PolyArithmetic<"poly_add", (ins RNS_Poly:$a, RNS_Poly:$b)>;
def RNS_PolySubOp : RNS_PolyArithmetic<"poly_sub", (ins RNS_Poly:$a, RNS_Poly:$b)>;
def RNS_PolyNegOp : RNS_PolyArithmetic<"poly_neg", (ins RNS_Poly:$a)>;
def RNS_PolyMulOp : RNS_PolyArithmetic<"poly_mul", (ins RNS_Poly:$a, RNS_Poly:$b), 1>;
def RNS_PolyMaddOp : RNS_PolyArithmetic<"poly_madd", (ins RNS_Poly:$a, RNS_Poly:$b, RNS_Poly:$c), 1>;

class RNS_PolyMap<string mnem, dag args = (ins RNS_Poly:$input)>
    : RNS_Op<mnem, args, (outs RNS_Poly:$out), [Pure]>;
def RNS_NttOp : RNS_PolyMap<"ntt">;
def RNS_InttOp : RNS_PolyMap<"intt">;
def RNS_DropLimbsOp : RNS_PolyMap<"drop_limbs", (ins RNS_Poly:$input, RNS_BasisAttr:$target_basis)>;
def RNS_RescaleBasisOp : RNS_PolyMap<"rescale_basis">;
def RNS_RescaleLastOp : RNS_PolyMap<"rescale_last">;
def RNS_ModUpOp : RNS_PolyMap<"mod_up", (ins RNS_Poly:$input, ConfinedAttr<I32Attr, [IntNonNegative]>:$digit_idx)>;
def RNS_EmbedPOp : RNS_PolyMap<"embed_p"> {
  let summary = "NTT embedding B -> B || P with one factor of product(P)";
  let description = [{
    Multiply each B row by product(P) modulo its prime and append zero P
    rows. This is neither a digit ModUp nor a joint centered ModRaise.
    In particular it is not the encoding of a plaintext on B || P.
  }];
}
def RNS_ModRaiseOp : RNS_PolyMap<"mod_raise"> {
  let summary = "Centered CRT lift from the bottom to the top working basis";
  let description = [{
    Reconstruct each coefficient modulo the product D of ALL source primes,
    choose its representative in (-D/2, D/2), and project it onto each output
    prime. Unlike mod_up, this uses neither a key-switch digit nor P.
  }];
}
def RNS_KeySwitchInnerOp : RNS_Op<"key_switch_inner", (ins Variadic<RNS_Poly>:$digits,
  RNS_Evk:$evk, I32ElementsAttr:$active_digit_ids), (outs RNS_Poly:$u0, RNS_Poly:$u1), [Pure]>;
def RNS_ModDownOp : RNS_PolyMap<"mod_down">;
def RNS_AutomorphismOp : RNS_Op<"automorphism", (ins RNS_Poly:$input, I64Attr:$galois_elt),
  (outs RNS_Poly:$out), [Pure, SameOperandsAndResultType]>;
def RNS_ModReduceOp : RNS_Op<"mod_reduce", (ins RankedTensorOf<[I32, I64, UI32, UI64]>:$in_acc,
  RNS_BasisAttr:$basis), (outs RNS_Poly:$out), [Pure]>;

def RNS_CtPackOp : RNS_Op<"ct_pack", (ins Variadic<RNS_Poly>:$parts), (outs RNS_Ct:$ct), [Pure]>;
def RNS_CtUnpackOp : RNS_Op<"ct_unpack", (ins RNS_Ct:$ct), (outs Variadic<RNS_Poly>:$parts), [Pure]>;
def RNS_PtUnpackOp : RNS_Op<"pt_unpack", (ins RNS_Pt:$pt), (outs RNS_Poly:$out), [Pure]>;

def RNS_RawRefOp : RNS_Op<"raw_ref", (ins StrAttr:$raw_id, StrAttr:$sha256,
  DenseI64ArrayAttr:$shape, StrAttr:$dtype, I64Attr:$byte_len), (outs 1DTensorOf<[F64]>:$raw), [Pure]>;
def RNS_EncodeCkksOp : RNS_Op<"encode_ckks", (ins 1DTensorOf<[F64]>:$raw), (outs RNS_Pt:$pt), [Pure]>;
def RNS_PtRefOp : RNS_Op<"pt_ref", (ins StrAttr:$pt_id, StrAttr:$sha256, I64Attr:$byte_len),
  (outs RNS_Pt:$pt), [Pure]>;
// dir spells the type's key expression pair as "src->dst". Metadata on a
// reference describes a logical view, not a device pointer or a file path.
def RNS_EvkRefOp : RNS_Op<"evk_ref", (ins StrAttr:$key_name, StrAttr:$kind,
  StrAttr:$dir, OptionalAttr<I64Attr>:$galois_elt, DenseI32ArrayAttr:$active_digits,
  RNS_BasisAttr:$basis), (outs RNS_Evk:$evk), [Pure]>;

def RNS_OpaqueCallOp : RNS_Op<"opaque_call", (ins Variadic<AnyTypeOf<[RNS_Ct, RNS_Pt, RNS_Evk]>>:$args,
  StrAttr:$callee, StrAttr:$contract_sha256, OptionalAttr<DictionaryAttr>:$params),
  (outs Variadic<AnyTypeOf<[RNS_Ct, RNS_Pt]>>:$outputs)>;

#endif // HEFRA_DIALECT_RNS_TD
