#ifndef HEFRA_DIALECT_STREAM_STREAMDIALECT_TD
#define HEFRA_DIALECT_STREAM_STREAMDIALECT_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Stream_Dialect : Dialect {
  let name = "stream";
  let cppNamespace = "::hefra::stream";
  let summary = "Explicit device resources and asynchronous command submission";
  let useDefaultTypePrinterParser = 1;
}

def Stream_Kind : StringRefParameter<"storage lifetime"> {
  let parser = [{ [&]() -> ::mlir::FailureOr<std::string> {
    ::llvm::StringRef keyword;
    if ($_parser.parseKeyword(&keyword)) return ::mlir::failure();
    return keyword.str();
  }() }];
  let printer = [{ $_printer << $_self }];
}

def Stream_Resource : TypeDef<Stream_Dialect, "Resource"> {
  let mnemonic = "resource";
  let parameters = (ins Stream_Kind:$kind);
  let assemblyFormat = "`<` $kind `>`";
  let genVerifyDecl = 1;
}

def Stream_Timepoint : TypeDef<Stream_Dialect, "Timepoint"> {
  let mnemonic = "timepoint";
  let assemblyFormat = "";
}

class Stream_ResourceOfKind<string kind> : ConfinedType<Stream_Resource,
    [CPred<"::llvm::cast<::hefra::stream::ResourceType>($_self).getKind() == \"" # kind # "\"">],
    kind # " resource">;
def Stream_Slot : Stream_ResourceOfKind<"slot">;
def Stream_Transient : Stream_ResourceOfKind<"transient">;

// Use the registered name rather than importing Flow's op/type definitions.
def Stream_Affinity : ConfinedAttr<AnyAttr, [AttrConstraint<
    CPred<"$_self.getAbstractAttribute().getName() == \"flow.device_affinity\"">,
    "of type #flow.device_affinity">]>;
def Stream_Nat : ConfinedAttr<I64Attr, [IntNonNegative]>;
def Stream_Span : ConfinedAttr<I64ArrayAttr, [ArrayCount<3>]>;
def Stream_Spans : TypedArrayAttrBase<Stream_Span,
                                      "array of (source offset, length, destination offset) triples">;
def Stream_HostView : ConfinedType<AnyMemRef,
    [CPred<"!::llvm::cast<::mlir::MemRefType>($_self).getMemorySpace()">],
    "host memref in the default memory space">;
def Stream_Capture : AnyTypeOf<[Stream_Resource, Index, I64]>;

class Stream_Op<string mnemonic, list<Trait> traits = []>
    : Op<Stream_Dialect, mnemonic, traits>;

// Resource-producing operations carry absolute byte-range metadata. A subview
// preserves the underlying allocation identity; it is not a fresh allocation.
class Stream_ResourceOp<string mnemonic, dag inputs, Type resultType,
                        list<Trait> traits = []> : Stream_Op<mnemonic, traits> {
  let arguments = !con(inputs, (ins FlatSymbolRefAttr:$owner_device,
      Stream_Nat:$alloc_id, Stream_Nat:$checked_abs_offset, Stream_Nat:$length));
  let results = (outs resultType:$resource);
  let hasVerifier = 1;
}

def Stream_ResourceAllocOp : Stream_ResourceOp<"resource_alloc", (ins), Stream_Resource> {
  let assemblyFormat = "attr-dict `:` type($resource)";
}

def Stream_ResourceDeallocOp : Stream_Op<"resource_dealloc"> {
  let arguments = (ins Stream_Resource:$resource);
  let assemblyFormat = "$resource attr-dict `:` type($resource)";
}

def Stream_ResourcePackOp : Stream_ResourceOp<"resource_pack",
    (ins Variadic<Stream_Transient>:$slices), Stream_Transient> {
  let summary = "Pack logical transient allocations into a per-device root arena";
  let assemblyFormat = "`(` $slices `)` attr-dict `:` functional-type($slices, $resource)";
}

def Stream_ResourceSubviewOp : Stream_ResourceOp<"resource_subview",
    (ins Stream_Resource:$source), Stream_Resource, [AllTypesMatch<["source", "resource"]>]> {
  let assemblyFormat = "$source attr-dict `:` type($source)";
}

def Stream_ParamLoadOp : Stream_Op<"param_load"> {
  let summary = "Copy parameter spans into an explicitly owned prefetch slot";
  let arguments = (ins Stream_Slot:$dst_slot, Stream_Timepoint:$await_tp,
      StrAttr:$scope, StrAttr:$key, Stream_Spans:$spans, Stream_Affinity:$copy_affinity);
  let results = (outs Stream_Timepoint:$done);
  let assemblyFormat = "`(` $dst_slot `,` $await_tp `)` attr-dict `:` type($dst_slot)";
  let hasVerifier = 1;
}

def Stream_ResourceTransferOp : Stream_Op<"resource_transfer"> {
  let arguments = (ins Stream_Resource:$src, Stream_Resource:$dst, Stream_Timepoint:$await_tp,
      Stream_Affinity:$src_affinity, Stream_Affinity:$dst_affinity, StrAttr:$route);
  let results = (outs Stream_Timepoint:$done);
  let assemblyFormat = "`(` $src `,` $dst `,` $await_tp `)` attr-dict `:` type($src) `,` type($dst)";
  let hasVerifier = 1;
}

def Stream_CmdExecuteOp : Stream_Op<"cmd_execute", [SingleBlock, NoTerminator, IsolatedFromAbove]> {
  let arguments = (ins Stream_Affinity:$affinity, Stream_Timepoint:$await_tp, Variadic<Stream_Capture>:$captures);
  let results = (outs Stream_Timepoint:$done);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = [{ `on` `(` $affinity `)` `await` `(` $await_tp `)`
                          `with` `(` $captures `:` type($captures) `)` $body attr-dict }];
  let hasRegionVerifier = 1;
}

class Stream_Command<string mnemonic, list<Trait> traits = []>
    : Stream_Op<mnemonic, !listconcat([HasParent<"CmdExecuteOp">], traits)>;

def Stream_CmdDispatchOp : Stream_Command<"cmd_dispatch", [AttrSizedOperandSegments]> {
  let arguments = (ins SymbolRefAttr:$entry_point,
      Index:$grid_x, Index:$grid_y, Index:$grid_z, Index:$block_x, Index:$block_y, Index:$block_z,
      Index:$dynamic_shared_bytes, Variadic<Stream_Resource>:$bindings, Variadic<I64>:$constants,
      DenseI8ArrayAttr:$binding_access);
  let assemblyFormat = [{ $entry_point `grid` `[` $grid_x `,` $grid_y `,` $grid_z `]`
      `block` `[` $block_x `,` $block_y `,` $block_z `]` `smem` `(` $dynamic_shared_bytes `)`
      `bindings` `(` $bindings `:` type($bindings) `)` `constants` `(` $constants `)` attr-dict }];
  let hasVerifier = 1;
}

def Stream_CmdCopyOp : Stream_Command<"cmd_copy"> {
  let arguments = (ins Stream_Resource:$src, Stream_Resource:$dst, Stream_Nat:$src_offset,
      Stream_Nat:$dst_offset, Stream_Nat:$length);
  let assemblyFormat = "$src `,` $dst attr-dict `:` type($src) `,` type($dst)";
  let hasVerifier = 1;
}

def Stream_CmdFillOp : Stream_Command<"cmd_fill"> {
  let arguments = (ins Stream_Resource:$dst, Stream_Nat:$dst_offset, Stream_Nat:$length, I64Attr:$pattern);
  let assemblyFormat = "$dst attr-dict `:` type($dst)";
  let hasVerifier = 1;
}

def Stream_CmdCollectiveOp : Stream_Op<"cmd_collective", [AttrSizedOperandSegments]> {
  let arguments = (ins Variadic<Stream_Resource>:$send_bufs, Variadic<Stream_Resource>:$recv_bufs,
      Variadic<Stream_Timepoint>:$await_tps, StrAttr:$op, FlatSymbolRefAttr:$domain, Stream_Nat:$seq_id);
  let results = (outs Variadic<Stream_Timepoint>:$out_tps);
  let assemblyFormat = [{ `send` `(` $send_bufs `:` type($send_bufs) `)`
      `recv` `(` $recv_bufs `:` type($recv_bufs) `)` `await` `(` $await_tps `)`
      attr-dict `->` type($out_tps) }];
  let hasVerifier = 1;
}

// A synchronous boundary in the host schedule, never inside cmd_execute.
// The host sees typed copies, not these arena subviews or the timepoint.
def Stream_SyncHostCallOp : Stream_Op<"sync_host_call"> {
  let arguments = (ins Stream_Transient:$src, Stream_Transient:$dst, Stream_Timepoint:$wait,
      StrAttr:$binding);
  let results = (outs Stream_Timepoint:$done);
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

// Physical, rank-ordered subviews borrowed for one synchronous invocation.
// Empty shards keep their position. The single completion covers all ranks.
def Stream_SyncBufferCallOp : Stream_Op<"sync_buffer_call", [AttrSizedOperandSegments]> {
  let arguments = (ins Variadic<Stream_Transient>:$reads, Variadic<Stream_Transient>:$writes,
      Stream_Timepoint:$wait, Stream_Nat:$site_id);
  let results = (outs Stream_Timepoint:$done);
  let assemblyFormat = [{ `read` `(` $reads `:` type($reads) `)`
      `write` `(` $writes `:` type($writes) `)` `await` `(` $wait `)` attr-dict }];
}

def Stream_CmdExtCallOp : Stream_Op<"cmd_ext_call"> {
  let arguments = (ins FlatSymbolRefAttr:$callee, Variadic<Stream_HostView>:$host_views);
  let results = (outs Variadic<Stream_HostView>:$out_host_views);
  let assemblyFormat = "$callee `(` $host_views `)` attr-dict `:` functional-type($host_views, $out_host_views)";
}

def Stream_TimepointImmediateOp : Stream_Op<"timepoint_immediate", [Pure]> {
  let results = (outs Stream_Timepoint:$tp);
  let assemblyFormat = "attr-dict";
}

def Stream_TimepointJoinOp : Stream_Op<"timepoint_join", [Pure]> {
  let arguments = (ins Variadic<Stream_Timepoint>:$inputs);
  let results = (outs Stream_Timepoint:$tp);
  let assemblyFormat = "`(` $inputs `)` attr-dict";
}

def Stream_TimepointAwaitOp : Stream_Op<"timepoint_await"> {
  let arguments = (ins Stream_Timepoint:$tp);
  let assemblyFormat = "$tp attr-dict";
}

#endif // HEFRA_DIALECT_STREAM_STREAMDIALECT_TD
