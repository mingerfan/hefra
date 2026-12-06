#ifndef HEFRA_DIALECT_VM_VMDIALECT_TD
#define HEFRA_DIALECT_VM_VMDIALECT_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def VM_Dialect : Dialect {
  let name = "vm";
  let cppNamespace = "::hefra::vm";
  let summary = "Two-slot host VM";
  let useDefaultTypePrinterParser = 1;
}

def VM_Ref : TypeDef<VM_Dialect, "Ref"> {
  let mnemonic = "ref";
  let summary = "Nullable handle with a concrete Hefra host ABI reference type ID";
  let parameters = (ins "uint32_t":$typeId);
  let assemblyFormat = "`<` $typeId `>`";
  let genVerifyDecl = 1;
}
def VM_Slot : AnyTypeOf<[I64, VM_Ref], "i64 or !vm.ref">;
// The ABI gives lists one object ID, independent of their element type.
def VM_List : ConfinedType<VM_Ref,
  [CPred<"::llvm::cast<::hefra::vm::RefType>($_self).getTypeId() == HEFRA_REF_LIST">],
  "list reference">, BuildableType<"::hefra::vm::RefType::get($_builder.getContext(), HEFRA_REF_LIST)">;
def VM_NonListRef : ConfinedType<VM_Ref,
  [CPred<"::llvm::cast<::hefra::vm::RefType>($_self).getTypeId() != HEFRA_REF_LIST">],
  "non-list reference">;
def VM_Element : AnyTypeOf<[I64, VM_NonListRef], "non-list VM slot">;

class VM_Op<string name, list<Trait> traits = []> : Op<VM_Dialect, name, traits>;
class VM_Decl<string name, list<Trait> traits = []>
    : VM_Op<name, !listconcat([HasParent<"ModuleOp">], traits)>;
class VM_Inst<string name, list<Trait> traits = []>
    : VM_Op<name, !listconcat([ParentOneOf<["FuncOp", "InitializerOp"]>], traits)>;

def VM_ModuleOp : VM_Op<"module", [Symbol, SymbolTable, IsolatedFromAbove,
                                     SingleBlock, NoTerminator, NoRegionArguments]> {
  let arguments = (ins SymbolNameAttr:$sym_name);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "$sym_name attr-dict-with-keyword $body";
  let hasRegionVerifier = 1;
}
def VM_RodataOp : VM_Decl<"rodata", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, DenseI8ArrayAttr:$value);
  let assemblyFormat = "$sym_name `=` $value attr-dict";
}
def VM_GlobalI64Op : VM_Decl<"global_i64", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, OptionalAttr<I64Attr>:$initial_value);
  let assemblyFormat = "$sym_name (`=` $initial_value^)? attr-dict";
}
def VM_GlobalRefOp : VM_Decl<"global_ref", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, TypeAttrOf<VM_Ref>:$ref_type);
  let assemblyFormat = "$sym_name `:` $ref_type attr-dict";
}
def VM_InitializerOp : VM_Decl<"initializer", [IsolatedFromAbove]> {
  let regions = (region AnyRegion:$body);
  let assemblyFormat = "attr-dict-with-keyword $body";
  let hasRegionVerifier = 1;
}
def VM_FuncOp : VM_Decl<"func", [FunctionOpInterface, IsolatedFromAbove]> {
  let arguments = (ins SymbolNameAttr:$sym_name, TypeAttrOf<FunctionType>:$function_type,
                       OptionalAttr<StrAttr>:$sym_visibility,
                       OptionalAttr<DictArrayAttr>:$arg_attrs,
                       OptionalAttr<DictArrayAttr>:$res_attrs);
  let regions = (region AnyRegion:$body);
  let extraClassDeclaration = [{
    ::mlir::Region *getCallableRegion() { return &getBody(); }
    ::llvm::ArrayRef<::mlir::Type> getArgumentTypes() { return getFunctionType().getInputs(); }
    ::llvm::ArrayRef<::mlir::Type> getResultTypes() { return getFunctionType().getResults(); }
  }];
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let hasRegionVerifier = 1;
}
def VM_ExportOp : VM_Decl<"export", [DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let arguments = (ins FlatSymbolRefAttr:$entry);
  let assemblyFormat = "$entry attr-dict";
}
def VM_ImportOp : VM_Decl<"import", [Symbol]> {
  let arguments = (ins SymbolNameAttr:$sym_name, TypeAttrOf<FunctionType>:$function_type);
  let assemblyFormat = "$sym_name `:` $function_type attr-dict";
  let hasVerifier = 1;
}
class VM_Call<string name> : VM_Inst<name, [DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let arguments = (ins FlatSymbolRefAttr:$callee, Variadic<VM_Slot>:$args);
  let results = (outs Variadic<VM_Slot>:$results);
  let assemblyFormat = "$callee `(` $args `)` attr-dict `:` functional-type($args, $results)";
}
def VM_CallOp : VM_Call<"call">;
def VM_CallImportOp : VM_Call<"call_import">;

def VM_ReturnOp : VM_Inst<"return", [ReturnLike, Terminator]> {
  let arguments = (ins Variadic<VM_Slot>:$values);
  let assemblyFormat = "attr-dict ($values^ `:` type($values))?";
  let hasVerifier = 1;
}
def VM_ConstI64Op : VM_Inst<"const_i64", [Pure, ConstantLike]> {
  let arguments = (ins I64Attr:$value);
  let results = (outs I64:$result);
  let assemblyFormat = "$value attr-dict";
  let hasFolder = 1;
}
class VM_Binary<string name, list<Trait> traits> : VM_Inst<name, traits> {
  let arguments = (ins I64:$lhs, I64:$rhs);
  let results = (outs I64:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict";
}
def VM_AddI64Op : VM_Binary<"add_i64", [Pure]>;
def VM_SubI64Op : VM_Binary<"sub_i64", [Pure]>;
def VM_MulI64Op : VM_Binary<"mul_i64", [Pure]>;
// Signed division can fail (zero divisor or signed overflow); do not speculate.
def VM_DivI64Op : VM_Binary<"div_i64", []>;
def VM_CmpI64Op : VM_Inst<"cmp_i64", [Pure]> {
  let arguments = (ins StrAttr:$predicate, I64:$lhs, I64:$rhs);
  let results = (outs I64:$result);
  let assemblyFormat = "$predicate $lhs `,` $rhs attr-dict";
  let hasVerifier = 1;
}
def VM_SelectI64Op : VM_Inst<"select_i64", [Pure]> {
  let arguments = (ins I64:$condition, I64:$true_value, I64:$false_value);
  let results = (outs I64:$result);
  let assemblyFormat = "$condition `,` $true_value `,` $false_value attr-dict";
}

def VM_RefRetainOp : VM_Inst<"ref_retain", [SameOperandsAndResultType]> {
  let arguments = (ins VM_Ref:$ref);
  let results = (outs VM_Ref:$result);
  let assemblyFormat = "$ref attr-dict `:` qualified(type($ref))";
}
def VM_RefReleaseOp : VM_Inst<"ref_release"> {
  let arguments = (ins VM_Ref:$ref);
  let assemblyFormat = "$ref attr-dict `:` qualified(type($ref))";
}
def VM_RefIsNullOp : VM_Inst<"ref_is_null", [Pure]> {
  let arguments = (ins VM_Ref:$ref);
  let results = (outs I64:$result);
  let assemblyFormat = "$ref attr-dict `:` qualified(type($ref))";
}

def VM_BrOp : VM_Inst<"br", [DeclareOpInterfaceMethods<BranchOpInterface>, Terminator]> {
  let arguments = (ins Variadic<VM_Slot>:$dest_operands);
  let successors = (successor AnySuccessor:$dest);
  let assemblyFormat = "$dest (`(` $dest_operands^ `:` type($dest_operands) `)`)? attr-dict";
}
def VM_CondBrOp : VM_Inst<"cond_br", [AttrSizedOperandSegments,
                                      DeclareOpInterfaceMethods<BranchOpInterface>, Terminator]> {
  // VM i64s are public scalars. Ciphertexts are opaque objects, never i64s.
  let arguments = (ins I64:$condition, Variadic<VM_Slot>:$true_operands,
                       Variadic<VM_Slot>:$false_operands);
  let successors = (successor AnySuccessor:$true_dest, AnySuccessor:$false_dest);
  let assemblyFormat = [{
    $condition `,` $true_dest (`(` $true_operands^ `:` type($true_operands) `)`)? `,`
    $false_dest (`(` $false_operands^ `:` type($false_operands) `)`)? attr-dict
  }];
  let hasVerifier = 1;
}
def VM_FailOp : VM_Inst<"fail", [Terminator]> {
  let arguments = (ins I64Attr:$status);
  let assemblyFormat = "$status attr-dict";
  let hasVerifier = 1;
}

def VM_ListAllocOp : VM_Inst<"list_alloc"> {
  let arguments = (ins I64:$size, TypeAttrOf<VM_Element>:$element_type);
  let results = (outs VM_List:$list);
  let assemblyFormat = "$size attr-dict `:` $element_type";
}
def VM_ListGetOp : VM_Inst<"list_get"> {
  let arguments = (ins VM_List:$list, I64:$index);
  let results = (outs VM_Element:$value);
  let assemblyFormat = "$list `[` $index `]` attr-dict `:` qualified(type($value))";
}
def VM_ListSetOp : VM_Inst<"list_set"> {
  let arguments = (ins VM_List:$list, I64:$index, VM_Element:$value);
  let assemblyFormat = "$list `[` $index `]` `,` $value attr-dict `:` qualified(type($value))";
}

#endif // HEFRA_DIALECT_VM_VMDIALECT_TD
