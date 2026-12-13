#ifndef HEFRA_DIALECT_HAL_HALDIALECT_TD
#define HEFRA_DIALECT_HAL_HALDIALECT_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def HAL_Dialect : Dialect {
  let name = "hal";
  let cppNamespace = "::hefra::hal";
  let summary = "Kernel ABI and one-shot host command submission";
  let useDefaultTypePrinterParser = 1;
}
class HAL_Object<string name, string spelling> : TypeDef<HAL_Dialect, name> {
  let mnemonic = spelling;
  let assemblyFormat = "";
}
def HAL_Device : HAL_Object<"Device", "device">;
def HAL_Buffer : HAL_Object<"Buffer", "buffer">;
def HAL_Executable : HAL_Object<"Executable", "executable">;
def HAL_CommandBuffer : HAL_Object<"CommandBuffer", "command_buffer">;
def HAL_Fence : HAL_Object<"Fence", "fence">;
def HAL_Channel : HAL_Object<"Channel", "channel">;

class HAL_Op<string name, dag args, dag rets = (outs), list<Trait> traits = []>
    : Op<HAL_Dialect, name, traits> {
  let arguments = args;
  let results = rets;
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}
def HAL_Ordinal : ConfinedAttr<I32Attr, [IntNonNegative]>;
def HAL_InterfaceBindingSubspanOp : HAL_Op<"interface_binding_subspan",
    (ins HAL_Ordinal:$binding, Index:$offset, Index:$length), (outs AnyMemRef:$view), [Pure]>;
def HAL_InterfaceConstantLoadOp : HAL_Op<"interface_constant_load",
    (ins HAL_Ordinal:$ordinal), (outs I64:$value), [Pure]>;
class HAL_WorkgroupOp<string name> : HAL_Op<name,
    (ins ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<2>]>:$dimension),
    (outs Index:$value), [Pure]>;
def HAL_InterfaceWorkgroupIdOp : HAL_WorkgroupOp<"interface_workgroup_id">;
def HAL_InterfaceWorkgroupCountOp : HAL_WorkgroupOp<"interface_workgroup_count">;
def HAL_InterfaceWorkgroupSizeOp : HAL_WorkgroupOp<"interface_workgroup_size">;

def HAL_DeviceGetOp : HAL_Op<"device_get", (ins FlatSymbolRefAttr:$device_id), (outs HAL_Device:$device)>;
def HAL_ChannelGetOp : HAL_Op<"channel_get", (ins FlatSymbolRefAttr:$domain), (outs HAL_Channel:$channel)>;
// Transfer, dispatch RO/RW, host map and collective are the five v0 usage bits.
def HAL_AllocatorAllocateOp : HAL_Op<"allocator_allocate", (ins HAL_Device:$device, I64:$length,
    ConfinedAttr<I32Attr, [IntMinValue<1>, IntMaxValue<31>]>:$usage_flags), (outs HAL_Buffer:$buffer)>;
def HAL_BufferSubspanOp : HAL_Op<"buffer_subspan", (ins HAL_Buffer:$source,
    I64:$offset, I64:$length), (outs HAL_Buffer:$view)>;
def HAL_CommandBufferCreateOp : HAL_Op<"command_buffer_create", (ins HAL_Device:$device),
    (outs HAL_CommandBuffer:$command_buffer)> {
  let hasVerifier = 1;
}
// Buffer subspans already carry offset and length. Keep bindings and full-width
// constants separate all the way to the device ABI.
def HAL_CommandBufferDispatchOp : HAL_Op<"command_buffer_dispatch",
    (ins HAL_CommandBuffer:$command_buffer, HAL_Executable:$executable, HAL_Ordinal:$entry_ordinal,
         I64:$grid_x, I64:$grid_y, I64:$grid_z, I64:$block_x, I64:$block_y, I64:$block_z,
         I64:$dynamic_shared_bytes, Variadic<HAL_Buffer>:$bindings, Variadic<I64>:$constants),
    (outs), [AttrSizedOperandSegments]> {
  let assemblyFormat = [{ $command_buffer `,` $executable `[` $entry_ordinal `]`
    `grid` `[` $grid_x `,` $grid_y `,` $grid_z `]`
    `block` `[` $block_x `,` $block_y `,` $block_z `]` `smem` `(` $dynamic_shared_bytes `)`
    `bindings` `(` $bindings `)` `constants` `(` $constants `)` attr-dict }];
  let hasVerifier = 1;
}
def HAL_CommandBufferCopyOp : HAL_Op<"command_buffer_copy", (ins HAL_CommandBuffer:$command_buffer,
    HAL_Buffer:$src, I64:$src_offset, HAL_Buffer:$dst, I64:$dst_offset, I64:$length)> {
  let hasVerifier = 1;
}
def HAL_CommandBufferFillOp : HAL_Op<"command_buffer_fill", (ins HAL_CommandBuffer:$command_buffer,
    HAL_Buffer:$dst, I64:$dst_offset, I64:$length, I64:$pattern)>;
def HAL_CommandBufferFinalizeOp : HAL_Op<"command_buffer_finalize", (ins HAL_CommandBuffer:$command_buffer)>;

def HAL_DeviceQueueExecuteOp : HAL_Op<"device_queue_execute", (ins HAL_Device:$device,
    HAL_Ordinal:$queue, HAL_Fence:$wait, HAL_CommandBuffer:$command_buffer), (outs HAL_Fence:$signal)>;
// A transfer copies the exact buffer views across devices. transfer_id indexes
// the shared HCG record table, not a per-transfer sequence or a device rank.
def HAL_DeviceQueueTransferOp : HAL_Op<"device_queue_transfer", (ins HAL_Buffer:$src,
    HAL_Buffer:$dst, HAL_Fence:$wait, StrAttr:$route,
    ConfinedAttr<I64Attr, [IntNonNegative]>:$transfer_id), (outs HAL_Fence:$signal)> {
  let hasVerifier = 1;
}
def HAL_Span : ConfinedAttr<I64ArrayAttr, [ArrayCount<3>]>;
def HAL_DeviceQueueParamLoadOp : HAL_Op<"device_queue_param_load", (ins HAL_Device:$device,
    HAL_Ordinal:$queue, HAL_Buffer:$dst, HAL_Fence:$wait, StrAttr:$scope, StrAttr:$key,
    TypedArrayAttrBase<HAL_Span, "(source offset, length, destination offset) spans">:$spans),
    (outs HAL_Fence:$signal)> {
  let hasVerifier = 1;
}
def HAL_ChannelCollectiveGroupOp : HAL_Op<"channel_collective_group", (ins HAL_Channel:$channel,
    Variadic<HAL_Buffer>:$sends, Variadic<HAL_Buffer>:$recvs, Variadic<HAL_Fence>:$waits,
    StrAttr:$op, ConfinedAttr<I64Attr, [IntNonNegative]>:$seq_id, StrAttr:$elem_format),
    (outs Variadic<HAL_Fence>:$signals), [AttrSizedOperandSegments]> {
  let assemblyFormat = [{ $channel `send` `(` $sends `)` `recv` `(` $recvs `)`
    `await` `(` $waits `)` attr-dict `->` type($signals) }];
  let hasVerifier = 1;
}
def HAL_SyncHostCallOp : HAL_Op<"sync_host_call", (ins HAL_Buffer:$src, HAL_Buffer:$dst,
    HAL_Fence:$wait, StrAttr:$binding), (outs HAL_Fence:$signal)>;
// Await one frontier, borrow both rank-ordered lists, signal on success.
def HAL_SyncBufferCallOp : HAL_Op<"sync_buffer_call", (ins Variadic<HAL_Buffer>:$reads,
    Variadic<HAL_Buffer>:$writes, HAL_Fence:$wait, ConfinedAttr<I64Attr, [IntNonNegative]>:$site_id),
    (outs HAL_Fence:$signal), [AttrSizedOperandSegments]> {
  let assemblyFormat = [{ `read` `(` $reads `)` `write` `(` $writes `)`
      `await` `(` $wait `)` attr-dict }];
}
def HAL_FenceCreateOp : HAL_Op<"fence_create", (ins), (outs HAL_Fence:$fence)>;
def HAL_FenceJoinOp : HAL_Op<"fence_join", (ins Variadic<HAL_Fence>:$waits), (outs HAL_Fence:$joined)>;
def HAL_FenceAwaitOp : HAL_Op<"fence_await", (ins HAL_Fence:$fence)>;

#endif // HEFRA_DIALECT_HAL_HALDIALECT_TD
