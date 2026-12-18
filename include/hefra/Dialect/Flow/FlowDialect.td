#ifndef HEFRA_DIALECT_FLOW_FLOWDIALECT_TD
#define HEFRA_DIALECT_FLOW_FLOWDIALECT_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Flow_Dialect : Dialect {
  let name = "flow";
  let cppNamespace = "::hefra::flow";
  let summary = "Immutable device computations, placement and communication";
  let useDefaultAttributePrinterParser = 1;
}

class Flow_Attr<string name, string spelling> : AttrDef<Flow_Dialect, name> {
  let mnemonic = spelling;
  let genVerifyDecl = 1;
}

def Flow_ExecTarget : Flow_Attr<"ExecTarget", "exec_target"> {
  let parameters = (ins "::mlir::StringAttr":$format,
                        OptionalParameter<"::mlir::DictionaryAttr">:$config);
  let assemblyFormat = "`<` $format (`,` $config^)? `>`";
}
def Flow_DeviceTarget : Flow_Attr<"DeviceTarget", "device_target"> {
  let parameters = (ins "::mlir::StringAttr":$backend,
                        "::mlir::DictionaryAttr":$config,
                        "::mlir::ArrayAttr":$targets);
  let assemblyFormat = "`<` $backend `,` $config `,` $targets `>`";
}
def Flow_DeviceAffinity : Flow_Attr<"DeviceAffinity", "device_affinity"> {
  let parameters = (ins "::mlir::FlatSymbolRefAttr":$device,
                        "::mlir::ArrayAttr":$queues);
  let assemblyFormat = "`<` $device `,` $queues `>`";
}
def Flow_DeviceTopology : Flow_Attr<"DeviceTopology", "device_topology"> {
  let parameters = (ins "::mlir::ArrayAttr":$domains, "::mlir::ArrayAttr":$links);
  let assemblyFormat = "`<` struct(params) `>`";
}
def Flow_LayoutKind : AttrOrTypeParameter<"::mlir::StringAttr", "layout kind keyword"> {
  let parser = [{ [&]() -> ::mlir::FailureOr<::mlir::StringAttr> {
    std::string kind;
    if ($_parser.parseKeywordOrString(&kind)) return ::mlir::failure();
    return $_parser.getBuilder().getStringAttr(kind);
  }() }];
  let printer = [{ $_printer << $_self.getValue() }];
}
def Flow_DistLayout : Flow_Attr<"DistLayout", "dist_layout"> {
  let parameters = (ins "::mlir::FlatSymbolRefAttr":$domain,
                        Flow_LayoutKind:$kind, "::mlir::StringAttr":$axis,
                        "::mlir::ArrayAttr":$rank_map);
  let assemblyFormat = "`<` struct(params) `>`";
}

// Use the registered attribute's fully qualified name, not a textual prefix
// or an OpaqueAttr. Keep the RNS operations out of Flow's generated op list.
def Flow_RnsBasis : Attr<CPred<[{$_self.getAbstractAttribute().getName() == "rns.basis"}]>,
                         "registered #rns.basis attribute"> {
  let storageType = "::mlir::Attribute";
  let returnType = "::mlir::Attribute";
  let convertFromStorage = "$_self";
}
def Flow_Value : AnyTypeOf<[AnyTensor, AnySignlessInteger, AnyFloat, Index]>;

class Flow_Op<string mnemonic, list<Trait> traits = []>
    : Op<Flow_Dialect, mnemonic, traits>;

def Flow_ExecutableOp : Flow_Op<"executable", [Symbol, SymbolTable,
    IsolatedFromAbove, SingleBlock, NoTerminator, NoRegionArguments]> {
  let arguments = (ins SymbolNameAttr:$sym_name);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "$sym_name attr-dict-with-keyword $body";
  let hasRegionVerifier = 1;
}
// Export an existing symbol; a second Symbol with the same name as the
// implementation would collide in the executable's symbol table.
def Flow_ExecutableExportOp : Flow_Op<"executable_export", [HasParent<"ExecutableOp">,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let arguments = (ins FlatSymbolRefAttr:$entry);
  let assemblyFormat = "$entry attr-dict";
}

// Six fixed workgroup dimensions avoid a segment-size attribute (and the
// ambiguity it would introduce). Known constants and dynamic SSA use one ABI.
class Flow_LaunchOp<string name, Attr calleeType, dag extra, list<Trait> traits = []>
    : Flow_Op<name, traits> {
  let arguments = !con((ins calleeType:$callee, Index:$grid_x, Index:$grid_y,
      Index:$grid_z, Index:$block_x, Index:$block_y, Index:$block_z,
      Index:$dynamic_shared_bytes, Variadic<Flow_Value>:$inputs,
      Flow_DeviceAffinity:$affinity), extra);
  let results = (outs Variadic<AnyTensor>:$outputs);
  let assemblyFormat = [{
    $callee `grid` `[` $grid_x `,` $grid_y `,` $grid_z `]`
    `block` `[` $block_x `,` $block_y `,` $block_z `]`
    `smem` `(` $dynamic_shared_bytes `)` `(` $inputs `)` attr-dict
    `:` functional-type($inputs, $outputs)
  }];
  let hasVerifier = 1;
}
def Flow_DispatchOp : Flow_LaunchOp<"dispatch", SymbolRefAttr, (ins),
    [DeclareOpInterfaceMethods<SymbolUserOpInterface>]>;
def Flow_ExternKernelOp : Flow_LaunchOp<"extern_kernel", FlatSymbolRefAttr,
    (ins StrAttr:$manifest_ref)>;

def Flow_ParamRefOp : Flow_Op<"param_ref", [Pure]> {
  let arguments = (ins StrAttr:$scope, StrAttr:$key, OptionalAttr<StrAttr>:$format,
                       ArrayAttr:$spans, OptionalAttr<StrAttr>:$sha256);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
  let hasVerifier = 1;
}
def Flow_EncodePlainOp : Flow_Op<"encode_plain", [Pure]> {
  let arguments = (ins AnyTensor:$raw, Flow_RnsBasis:$basis, F64Attr:$scale,
                       OptionalAttr<Flow_DistLayout>:$dist_layout, BoolAttr:$is_const);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$raw attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}
// One synchronous invocation borrows all logical inputs and outputs. Unlike
// a dispatch this has neither a workgroup grid nor a per-rank invocation.
// No Pure trait: an invocation with unused results must still execute.
def Flow_BufferCallOp : Flow_Op<"buffer_call"> {
  let arguments = (ins Variadic<AnyType>:$inputs, StrAttr:$binding,
                       StrAttr:$semantic_id, StrAttr:$contract_sha256);
  let results = (outs Variadic<AnyType>:$outputs);
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def Flow_ExtCallOp : Flow_Op<"ext_call"> {
  let arguments = (ins FlatSymbolRefAttr:$callee, Variadic<Flow_Value>:$args,
                       StrAttr:$side_effect);
  let results = (outs Variadic<Flow_Value>:$outputs);
  let assemblyFormat = "$callee `(` $args `)` attr-dict `:` functional-type($args, $outputs)";
  let hasVerifier = 1;
}
def Flow_TensorTransferOp : Flow_Op<"tensor_transfer", [SameOperandsAndResultType]> {
  let arguments = (ins AnyTensor:$input, Flow_DeviceAffinity:$src_affinity,
                       Flow_DeviceAffinity:$dst_affinity, StrAttr:$route);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$input attr-dict `:` type($input)";
  let hasVerifier = 1;
}
class Flow_DistOp<string name> : Flow_Op<name> {
  let arguments = (ins AnyTensor:$input, Flow_DistLayout:$src_layout,
                       Flow_DistLayout:$dst_layout);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$input attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}
def Flow_DistSplitOp : Flow_DistOp<"dist_split">;
def Flow_DistGatherOp : Flow_DistOp<"dist_gather">;
def Flow_DistReshardOp : Flow_DistOp<"dist_reshard">;

def Flow_CollectiveOp : Flow_Op<"collective"> {
  let arguments = (ins AnyTensor:$input, StrAttr:$op, FlatSymbolRefAttr:$domain,
      I64Attr:$seq_id, OptionalAttr<Flow_RnsBasis>:$basis, StrAttr:$elem_format,
      OptionalAttr<I32Attr>:$acc_width);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$input attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}
#endif // HEFRA_DIALECT_FLOW_FLOWDIALECT_TD
