# 02. ABI 详细规格（Spec）

本文档严格只定义两套稳定 C ABI（小端、64 位指针平台，纯 `extern "C"`，跨边界禁止传递 STL、C++ 虚表或异常；所有公开结构体均带 `abi_version` 与 `struct_size` 并做 `sizeof/offsetof` 静态断言）：
1. **Dispatch ABI**（CPU / CUDA 设备计算核调用约定）；
2. **Host Function Call ABI**（VM 调用宿主 C++ 函数的统一调用约定与扩展注册机制）。

---

## 一、Dispatch ABI 规格

### 1.1 通用导出契约（CPU 与 CUDA 共用的元数据约束）

每个编译或手写的设备 Kernel 必须附带不可变导出元数据：
- 身份：`entry_name`、`abi_version (=1)`、`code_sha256`、`binding_count (B)`、`constant_count (C)`；
- 每个 Binding（`0..B-1`）：
  - `access_mode`：`RO`（只读）或 `RW`（读写）；
  - `binding_format`：显式物理元素格式（`HefraBindingFormat`，如 `canonical_u32_le / canonical_u64_le / i64_le / f64_le / raw_bytes`）——**仅靠 `min_byte_length` 拦不住把大一号的 `u64` 缓冲误传给 `u32` 核**，链接与 launch 前必须强制核对格式一致；
  - `min_byte_length`（静态最小长度，或由指定 constant 计算的长度公式）；
  - `required_alignment`（如 CPU `64` / CUDA `256`）；
- **别名与原地策略（Alias Policy）**：
  - 默认不允许任何 `RW` binding 与其他 binding（无论 `RO` 或 `RW`）存在底层区间重叠；
  - 允许**全 `RO` 重叠**；
  - 若某核支持安全原地更新，必须在元数据中显式列出**完全相同 span 的 `in_place_pairs[]`**（禁止未声明的部分偏移重叠）；
  - 仅在编译器与 launch 校验器共同确认无交叠后，对应核才允许标注 `noalias / __restrict__`；
- **Launch 几何参数**：`grid[3]`、`block[3]`、`dynamic_shared_bytes` 从 `flow` 一路显式保留到 `hal.command_buffer.dispatch` 和驱动 launch；**`0` 不再兼任“待推断”**（静态固定的 `block_dim` 也必须明确写入导出元数据与调用参数并核对一致）。
- **地址追踪不变量**：每个 Binding 均由 `(root_alloc_id, checked_abs_offset, length)` 唯一描述（嵌套 subspan 校验父范围并累加绝对偏移），launch 前强制校验 `(base_addr + checked_abs_offset) % required_alignment == 0` 且无加法溢出。

---

### 1.2 CPU Dispatch ABI（`llvm-cpu` / C++ 参考核）

```c
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum HefraBindingAccess {
  HEFRA_BINDING_RO = 0,
  HEFRA_BINDING_RW = 1,
} HefraBindingAccess;

typedef enum HefraBindingFormat {
  HEFRA_FORMAT_RAW_BYTES        = 0,
  HEFRA_FORMAT_CANONICAL_U32_LE = 1, // GPU 32-bit RNS (如路线 B 双素数)
  HEFRA_FORMAT_CANONICAL_U64_LE = 2, // 64-bit RNS / u64 扩宽归约缓冲
  HEFRA_FORMAT_I64_LE           = 3, // coeff_gpu 有符号整数系数
  HEFRA_FORMAT_F64_LE           = 4, // 原始浮点明文槽
  HEFRA_FORMAT_F32_LE           = 5,
} HefraBindingFormat;

// 一次 Dispatch 内所有 workgroup 共享的不变状态（只读，调用期间由调度器保活）
typedef struct HefraCpuDispatchState {
  uint32_t abi_version;         // 固定为 1
  uint32_t struct_size;         // sizeof(HefraCpuDispatchState)
  uint32_t workgroup_count[3];  // grid[x, y, z]
  uint32_t workgroup_size[3];   // 逻辑 block[x, y, z]（供核内按需读取）
  uint32_t binding_count;
  uint32_t constant_count;

  void* const* binding_ptrs;    // 长度 B，已含 checked_abs_offset 并过对齐校验
  const uint64_t* binding_lengths; // 长度 B，有效字节长度
  const uint64_t* constants;    // 长度 C，全 64 位标量常量
} HefraCpuDispatchState;

// 单个逻辑 workgroup 独享的坐标与局部 scratch（不含 CUDA 式硬件 barrier 语义）
typedef struct HefraCpuWorkgroupState {
  uint32_t struct_size;         // sizeof(HefraCpuWorkgroupState)
  uint32_t workgroup_id[3];
  uint32_t worker_id;           // 当前执行线程编号
  uint32_t reserved;

  void* local_scratch;          // 独占且满足 scratch_align 的临时区（可为 NULL）
  uint64_t local_scratch_bytes;
} HefraCpuWorkgroupState;

// CPU 核统一入口：返回 0 表示成功，非 0 表示 HefraStatusCode
typedef int32_t (*HefraCpuKernelFn)(
    const HefraCpuDispatchState* dispatch_state,
    const HefraCpuWorkgroupState* workgroup_state);

typedef struct HefraCpuKernelMeta {
  const char* entry_name;
  HefraCpuKernelFn fn;
  uint32_t binding_count;
  uint32_t constant_count;
  const uint8_t* binding_access;     // 长度 B (HEFRA_BINDING_RO / RW)
  const uint8_t* binding_format;     // 长度 B (HefraBindingFormat，严防 u64/u32 混传)
  const uint32_t* binding_min_align; // 长度 B
  uint32_t expected_block_dim[3];    // 若核固定了逻辑 block 尺寸则非 0
  uint32_t local_scratch_bytes;
  uint32_t local_scratch_align;
  uint32_t in_place_pair_count;
  const uint16_t (*in_place_pairs)[2]; // 允许完全同 span 原地复用的 (ro, rw) 对
} HefraCpuKernelMeta;

typedef struct HefraCpuExportTable {
  uint32_t abi_version;         // 固定为 1
  uint32_t struct_size;         // sizeof(HefraCpuExportTable)
  uint64_t target_triple_hash;  // 目标 triple/ISA 特征指纹
  uint32_t kernel_count;
  uint32_t reserved;
  const HefraCpuKernelMeta* kernels;
} HefraCpuExportTable;

// 动态库（.so）按 DSO 句柄查询该固定导出符号；静态链接须使用按 exe_hash 区分的符号名
typedef const HefraCpuExportTable* (*HefraCpuQueryLibraryFn)(void);
#define HEFRA_CPU_DSO_QUERY_SYMBOL "hefra_cpu_executable_query_v1"

#ifdef __cplusplus
}
#endif
```

**并发错误收敛规则**：线程池分发所有 workgroup 时维护 `std::atomic<int32_t> first_error{0}`；任意一个 workgroup 返回非 0 即记录首个错误码，整次 Dispatch 判失败且结果绝不发布为成功 Fence。

---

### 1.3 CUDA Dispatch ABI（`cuda-sm*` AOT CUBIN 与手写 `flow.extern_kernel`）

#### (1) 设备核入口签名（零额外间接寻址）
```cuda
// 先按序排 B 个设备指针，再排 C 个 uint64_t 常量；有效长度若需要则作为显式 constant 传入
extern "C" __global__ void hefra_kernel_entry(
    uint8_t* binding_0,
    uint8_t* binding_1,
    /* ... 共 B 个已加偏移的设备指针（仅经无别名证明的变体允许加 __restrict__）... */
    uint64_t const_0,
    uint64_t const_1
    /* ... 共 C 个 64 位标量常量 ... */
);
```
- **驱动 Launch 方式**：`cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, dynamic_shared_bytes, stream, kernelParams, NULL)`，其中 **`kernelParams[i]` 指向宿主侧保存 `CUdeviceptr` 或 `uint64_t` 值的参数槽地址**（不是设备指针本身）；
- `workgroup_id / count / size` 直接映射硬件内建 `blockIdx / gridDim / blockDim`。

#### (2) CUDA Kernel 导出元数据（伴随 CUBIN 打包）
```c
typedef struct HefraCudaKernelMeta {
  uint32_t abi_version;              // 固定为 1
  uint32_t struct_size;              // sizeof(HefraCudaKernelMeta)
  const char* entry_name;
  uint32_t target_sm;                // 精确 SM（如 89, 90）；严格 AOT 要求 actual_sm == target_sm
  uint32_t target_feature_flags;     // 如 sm_90a 特殊架构后缀位
  uint32_t binding_count;
  uint32_t constant_count;
  const uint8_t* binding_access;     // 长度 B
  const uint8_t* binding_format;     // 长度 B (HefraBindingFormat，严防 u64/u32 混传)
  const uint32_t* binding_min_align; // 长度 B（典型为 256）
  uint32_t fixed_block_dim[3];       // 静态编译确定的 block 维（全 0 仅在明确支持变长 block 时合法）
  uint32_t max_dynamic_shared_bytes; // 允许的最大动态共享内存
  uint32_t in_place_pair_count;
  const uint16_t (*in_place_pairs)[2];
} HefraCudaKernelMeta;
```

#### (3) Launch 前强制校验与架构兼容规则
1. **严格离线 AOT**：只装载最终 `.cubin`，**要求设备 SM 与 `target_feature_flags` 精确匹配**（严禁 `actual_sm >= target_sm`）；PTX 仅作为编译机离线喂给锁定版 `ptxas` 的中间物（若另设允许 Driver JIT 的开发 Plan，必须显式标记为非严格 AOT 并校验 PTX ISA，绝不静默兜底）。
2. **手写 `.cu` 核**：离线编成 `.cubin` + 契约 sidecar（绝不把普通宿主机 `.o` 当 CUDA module 装载）；打包期验符号、目标、参数个数、**`binding_format`** 和摘要，运行期 launch 前验 `binding` 权限/格式/对齐/长度、别名不交叠、grid/block 各维及总线程数、`opt-in shared memory` 和参数区字节上限。

---

## 二、Host Function Call ABI 规格

VM 的 `vm.call.import`（涵盖内置 `@hal.*`、`@param.*` 与扩展 `@ext_*`、`@bench_*`）全部走这一套唯一 C ABI。**严格禁用异步用户外调**。不得保存借用资源供返回后使用。普通宿主视图不暴露设备指针；只有下述受限 v2 入口可在同步调用期间借用设备地址和上下文，不暴露 Hefra 的 stream 或 fence。

### 2.1 状态码、原子引用头与宿主张量视图

```c
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum HefraStatusCode {
  HEFRA_STATUS_OK = 0,
  HEFRA_STATUS_INVALID_ARGUMENT = 1,
  HEFRA_STATUS_OUT_OF_MEMORY = 2,
  HEFRA_STATUS_NOT_FOUND = 3,
  HEFRA_STATUS_DEVICE_ERROR = 4,
  HEFRA_STATUS_VERIFICATION_FAILED = 5,
  HEFRA_STATUS_UNSUPPORTED = 6,
  HEFRA_STATUS_INTERNAL = 7,
} HefraStatusCode;

typedef struct HefraStatus {
  HefraStatusCode code;
  char message[256]; // 由 callee 写入 NUL 结尾错误描述，严禁跨 ABI 抛异常
} HefraStatus;

typedef uint32_t HefraRefTypeId;
enum HefraBuiltinRefTypeId {
  HEFRA_REF_NULL = 0,
  HEFRA_REF_DEVICE = 1,
  HEFRA_REF_BUFFER = 2,
  HEFRA_REF_EXECUTABLE = 3,
  HEFRA_REF_COMMAND_BUFFER = 4,
  HEFRA_REF_FENCE = 5,
  HEFRA_REF_CHANNEL = 6,
  HEFRA_REF_LIST = 7,
  HEFRA_REF_HOST_VIEW = 8,
};

typedef enum HefraHostDType {
  HEFRA_DTYPE_I64 = 1,
  HEFRA_DTYPE_U64 = 2,
  HEFRA_DTYPE_F64 = 3,
  HEFRA_DTYPE_I32 = 4,
  HEFRA_DTYPE_F32 = 5,
  HEFRA_DTYPE_U8  = 6,
  HEFRA_DTYPE_U32 = 7,
} HefraHostDType;

// 对扩展完全不透明；引用计数只能经 Runtime 的原子 retain/release 回调修改
typedef struct HefraVmRef HefraVmRef;

// 同步用户外调专用的连续主机数据视图（对应 HEFRA_REF_HOST_VIEW）
typedef struct HefraHostBufferView {
  uint32_t struct_size;
  uint32_t dtype;             // HefraHostDType
  void* data;                 // 连续主机可读/可写指针（D2H 完成后才允许解引用）
  uint64_t byte_length;       // 必须等于 product(shape) * elem_bytes
  uint32_t rank;              // <= 8
  uint8_t is_writable;        // 0 = 只读输入，1 = 新分配的可写输出
  uint8_t reserved[3];
  int64_t shape[8];
} HefraHostBufferView;

#ifdef __cplusplus
}
#endif
```

### 2.2 统一宿主函数签名

```c
#ifdef __cplusplus
extern "C" {
#endif

typedef struct HefraRuntime HefraRuntime;

typedef struct HefraHostCallContext {
  uint32_t abi_version;       // 固定为 1
  uint32_t struct_size;       // sizeof(HefraHostCallContext)
  HefraRuntime* runtime;      // 借用指针，仅在本次调用内有效

  // 真正的原子引用计数 API（relaxed retain；acq_rel release；禁止从 0 复活）
  void (*ref_retain)(HefraVmRef* ref);
  void (*ref_release)(HefraVmRef* ref);
  HefraRefTypeId (*ref_type_of)(const HefraVmRef* ref);

  // 读取不透明 HEFRA_REF_HOST_VIEW 的视图字段（非 HOST_VIEW 返回 0）
  int32_t (*inspect_host_view)(const HefraVmRef* ref, HefraHostBufferView* out_view);

  // 分配一个新的可写 HOST_VIEW（返回带 +1 所有权的 ref，失败返回 NULL）
  HefraVmRef* (*alloc_host_view)(
      HefraRuntime* rt, uint32_t dtype, uint32_t rank, const int64_t* shape,
      HefraHostBufferView* out_view);
} HefraHostCallContext;

typedef struct HefraHostCallArgs {
  const int64_t* i64_args;
  uint32_t num_i64_args;
  HefraVmRef* const* ref_args; // 借用输入，禁止 release
  uint32_t num_ref_args;

  int64_t* i64_rets;           // 调用方预分配并清零
  uint32_t num_i64_rets;
  HefraVmRef** ref_rets;       // 调用方预分配并清 NULL；callee 写入必须带 +1 所有权
  uint32_t num_ref_rets;
} HefraHostCallArgs;

typedef void (*HefraHostFn)(
    const HefraHostCallContext* ctx,
    const HefraHostCallArgs* args,
    void* user_data,
    HefraStatus* out_status);

#ifdef __cplusplus
}
#endif
```

**Stage 2 研究态密文宿主导入**也遵循上述同步签名。独立部署的宿主 `.so` 在包内作为 `HOST_ELF`，通过唯一的 `hefra_host_executable_query_v1` 或 `hefra_host_executable_query_v2` 导出 `HefraHostExportTable`（`include/hefra/ExtFunc.h`），不复用 CPU dispatch 查询表。Plan 将 VM import 显式绑定到镜像和镜像内的入口；运行时须独立批准 bundle 哈希、研究授权与导入名。预注册实现则必须已存在于同一 runtime 的注册表中；不从作者路径加载函数。详见 [Stage 2 API 示例](../../external-kernels.md#explicit-synchronous-host-implementation)。

**v2 借用例外**：Session 适配器的 HIM1 签名为 `(i64 site, i64 wait, i64 signal) -> ()`，仅限显式绑定并授权的用户 import；这是调度参数，不透传给作者。适配器等待后调用一次 `HefraHostFn`，其 `HefraBufferCallContext` 以 v1 context 为首成员并声明版本 2 和完整大小。作者签名为 `(LIST<BUFFER> src, LIST<BUFFER> dst) -> ()`，零整数、零返回引用，只有预分配的 dst 有效区域可写。列表仅在适配器内构造，不成为可保存、修改或返回的字节码寄存器。v2 使用 `hefra_register_buffer_fn` 或嵌入镜像，不放宽普通注册入口。布局、空 rank、借用规则与完成责任见[作者契约](../../black-box-author.md)。

### 2.3 `OP_CALL_IMPORT` 的 Gather / Commit 原子所有权协议

VM 执行一次外部调用严格分 **3 步**（杜绝 `in == out` 同槽踩踏、重复引用泄漏和异常双释）：
1. **Gather（不写原帧）**：校验源/目标寄存器索引、返回目标槽互不重复；把非连续寄存器 gather 到局部 scratch `i64_args/ref_args`（输入 ref 为借用，原帧在整个调用期间保活）；独立输出 scratch `tmp_ref_rets[]` 清零，`status.code` 初始化为非 OK。
2. **Call & Validate**：调用 `fn(&ctx, &args, user_data, &status)`；若 `status.code == HEFRA_STATUS_OK`，再逐项验证每个 `tmp_ref_rets[j]` 的非空性、`type_id`、以及若是 `HOST_VIEW` 则核验 `dtype/shape/byte_length/writable`。用户外调必须只读输入；返回的引用须为新拥有的输出。v2 无返回槽，失败不发布目的缓冲区。
3. **Commit or Rollback**：
   - 全部验证通过：无失败地把 `tmp_ref_rets[j]` move 进帧目标槽，**随后**对被覆盖的旧槽引用执行 `ref_release`；
   - 任一步失败：释放全部非空 `tmp_ref_rets[j]`，原帧保持不变，转入 VM 错误退栈。
4. **仅限 v1 设备与宿主视图之间的传输**：用户外调前，编译器保证输入已完成 **D2H 且 `fence_await` 就绪**；调用返回的输出 `HostView` 若被下游异步 H2D 传回 GPU，其存储必须挂载到该 H2D 的在途完成票据上，**保活至 H2D 完成**而非宿主函数返回。

---

### 2.4 `-fno-exceptions` 安全的外部函数注册宏（`include/hefra/ExtFunc.h`）

因 `hefra` 编译扩展对象开启了 `-fno-exceptions`（见 [extensions.cmake.j2](../../../python-core/templates/extensions.cmake.j2)），注册宏严禁抛 C++ 异常，统一返回静态错误字符串并注册到进程唯一的 `HefraHostFnRegistry`：

```cpp
// benchmarks/my_exp/ExtOps.cpp
#include "hefra/ExtFunc.h"

namespace {
void postprocess_fn(const HefraHostCallContext* ctx,
                    const HefraHostCallArgs* args,
                    void* /*user_data*/, HefraStatus* status) {
  HefraHostBufferView in_v{}, out_v{};
  if (!ctx->inspect_host_view(args->ref_args[0], &in_v)) {
    status->code = HEFRA_STATUS_INVALID_ARGUMENT;
    return;
  }
  HefraVmRef* out_ref = ctx->alloc_host_view(
      ctx->runtime, in_v.dtype, in_v.rank, in_v.shape, &out_v);
  if (!out_ref) {
    status->code = HEFRA_STATUS_OUT_OF_MEMORY;
    return;
  }
  // ... 纯 C++ 读写 in_v.data -> out_v.data ...
  args->ref_rets[0] = out_ref; // 转移 +1 所有权给 VM
  status->code = HEFRA_STATUS_OK;
}
} // namespace

HEFRA_REGISTER_EXT_FUNCS(reg) {
  static const HefraRefTypeId kIn[] = {HEFRA_REF_HOST_VIEW};
  static const HefraRefTypeId kOut[] = {HEFRA_REF_HOST_VIEW};
  // 前缀由 LayerSpec 自动注入校验（如 bench_my_exp_ / ext_my_opt_）；冲突/非法时返回错误码，不 throw
  reg.add("bench_my_exp_postprocess", &postprocess_fn,
          HefraHostFnSignature{0, 1, kIn, 0, 1, kOut});
}
```
- **幂等与防冲突**：同一 `(name, fn_ptr, signature)` 重复注册视作幂等成功；同名不同实现返回非空错误字符串，由 nanobind 绑定层转为 Python `RuntimeError`。
