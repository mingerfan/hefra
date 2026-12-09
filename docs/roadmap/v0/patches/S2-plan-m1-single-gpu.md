# S2 实施规划：统一多 Workgroup 表示 + M1 单卡 GPU 单轨闭环

> **基线提交**：`origin/main` @ `8d7ed34`（S0 与 S1 全 5 切片已闭环，`S0-01`–`S0-04` 与 `M0-01`–`M0-03` 全三栏 PASS）  
> **状态**：COMPLETED（全切片 `S2-0`、`S2a`、`S2b`、`S2c-1`、`S2c-2`、`S2d` 已完成并经 `qdai` A800 `sm_80` 与 `188Server` V100 `sm_70` 双机真机签收，`M1-01` 与 `M1-02` 全三栏 PASS）

---

## 一、S2 核心目标与明确边界

### 1.1 S2 要完成什么（Done 定义）
按 [P04](./P04-single-track-mlir-and-path2-scope.md) 与 `03`/`04`/`05-spec.md`，S2 的目标是把 **M1（单卡 GPU 单轨闭环 + 真实 `.cu` 扩展审计）** 完整切进单一原生 MLIR 轨道，同时以 **“统一多 Workgroup 网格表示 + CPU 多核先行验证”** 作为前置验证切片，打通 CPU 多核与 GPU 共享的外层并行模型：

1. **前置验证切片（`S2-0`）：统一 3D Workgroup 网格表示 + CPU 多核并行验证**
   - 解除 S1d 在 `flow → stream → hal → HDS1` 中硬编码的 `grid = [1, 1, 1]` 限制；
   - 由 `HwQuery` 驱动外层 `(grid_x, grid_y, grid_z)` / `(block_x, block_y, block_z)` 几何推导，打开 [hal_cpu.cpp](../../../../runtime/src/hal_cpu.cpp#L57-L108) 中已实现但此前休眠的 `Workers` 多核线程池（最多 16 线程）与每线程隔离 `wg.local_scratch`；
   - 在 CPU 多线程下提前验透多 Workgroup 切分、跨 limb 并行（NTT/逐元素）、跨系数 tile 并行（ModUp/ModDown/Rescale）、零数据竞争与大 $N$（$N=4096/8192$）对拍。
2. **运行时自描述 GPU 底座（`S2a`）**：
   - 在 `EXEC_META` 增加 `cuda_meta_id`（指向专属 `RODATA` 的紧凑小端 **`HCK1`** 表，编码 `HefraCudaKernelMeta[]`）；
   - 将 `HDS1` 扩展至 **`HDS1` v2（支持 `device_kind == "cuda"`）**，配合 `load_scheduled_cuda_cubin`（每个 `EXEC_META` 仅 `cuModuleLoadData` 一次，每个 `site_id` 保留各自 span / `shared_bytes` / 长度规则，启动时 100% 静态干跑校验 SM、ELF64 结构、参数槽、边界与别名）；
   - 新增 `PLAN_META.resources.persistent_bytes` 独立常驻显存根（`HEFRA_RESOURCE_PERSISTENT = 0xFFFFFFFFu`），用于 **`vm.initializer`** 一次性派生 NTT 旋转因子、Montgomery 模数与 Garner 表（初始化后对推理阶段只读）；
   - 补齐 `param.load_slot(i64 param_ordinal, i64 slot_idx)` 物理槽复用（解开 S1d 留下的 `param.load(i) -> resource 2+i` 限制，提前为 S3 多旋转键的 N 槽复用铺路）；
   - 部署端打开 GPU `.hefra` 仅传可信 `bundle_sha256`、`allowlist`、`cuda_uuid[16]` 与外部 `ParamStore` 挂载（`exec_count = 0, executables = NULL`）。
3. **真实 `.cu` 扩展离线 `--cubin` 编译与审计（`S2b` / `M1-02`）**：
   - 新增真实 `.cu` 扩展（如 `extensions/hefra_cuda_pointwise/`）声明 `cuda_kernels` 与受审 sidecar 契约；
   - 走通 [extensions.cmake.j2](../../../../python-core/templates/extensions.cmake.j2#L50-L74) 在 `HEFRA_PROFILE=aot-cuda`、`HEFRA_CUDA_ARCH=80` 下离线产出 `_kernels/sm_80/*.cubin`；
   - 补齐 `check_extension.py` / `build_wheel.py` 对 `.cubin` ELF64、SM、参数槽与**零 host `libcuda`/`libcudart` 依赖**的审计，并在 `qdai` A800 上经 `libhefra_runtime.so` 实跑对拍。
4. **原生 MLIR Stage 2 单卡 CUDA 后端（`S2c` — IREE 正统双轨核策略，零 Python 拼 CUDA 字符串！）**：
   - **重算子核库**（NTT/INTT 至 $N=65536$、ModUp/ModDown/RescaleLast/RescaleBasis、KeySwitchInner、Automorphism、DropLimbs、CoeffToNTT、OnlineEncode、InitTables）：封装为**静态受审 CUDA C++ 核库**（复用 [rns_cuda.cu](../../../../runtime/cuda/rns_cuda.cu) 经真机验证的 Montgomery REDC / `ntt_tile` / Garner 算法），离线 `nvcc --cubin -arch=sm_<70|80>` 编译，Stage 2 编译器只做阶段拆分、显式 `workspace` 编排与 `HDS1` 调度，**零字符串拼接**；
   - **融合逐元素核**（`flow.executable` 里的 `poly_add/sub/neg/mul/madd`）：
     - 在 `default` profile 下支持合法拆解为静态受审 `.cubin` 库核（保证无 `aot-cuda` 也能离线产出可用 GPU `.hefra`）；
     - 在 `HEFRA_PROFILE=aot-cuda` 下落地**真正的 C++ MLIR → `gpu`/`nvvm`/`llvm` Dialect → LLVM 23 `NVPTX` → `ptxas` → `.cubin` 后端**（直接利用 `qdai` 上已编好的 `llvm-aot-cuda-*` `Native;NVPTX` 目标，零 CUDA C 源码拼接，100% 兑现 `03-spec §3.5`！）；
   - 通过 **`vm.initializer`** 在 GPU 上并行初始化 `persistent_bytes` 常驻表（`.hefra` 保持百 KB 级体积，推理阶段 **0 次 `cudaMalloc`、0 次额外 H2D 拷贝**）；
   - `hefra compile model.s1 --plan targets/1x_a800_pcie.toml`（与单卡 V100 `1x_v100_pcie.toml`）直出单卡 GPU `.hefra`；S2 退休旧 `python-core/codegen/cuda_codegen.py` 中的字符串拼接逻辑；S3 后收口进一步删除整个旧 `python-core/codegen/` 包，正式 `.cubin` 审计统一使用 `python-core/check_extension.py`。
5. **M1 单卡真机黄金闭环验收（`S2d`）**：
   - 在 **`qdai`（A800 `sm_80`）** 与 **`188Server`（单卡 V100 `sm_70`，`CUDA_VISIBLE_DEVICES=1`）** 通过三进程隔离测试 `tests/test_m1_gpu_golden.py`（离线编译 → 删除 `model.s1/` → 仅凭 `.hefra` + `cuda_uuid` + `ParamStore` 挂载在真机跑原生 HVM1）：
     - `x^4 + x`（`canonical_u64_le` 单素数 & `canonical_u32_le` 路线 B 双素数）、旋转/共轭/权重（`pt`/`coeff`/`raw`）、`fhe.nonlinear` + L2 C++ Pass + L1 宿主扩展、以及 **$N=32768$ 大尺度单卡电路**（验证两阶段分块 NTT + 显存常驻表）；
     - 全部与 CPU M0 & 独立大整数 Oracle **逐位（bit-exact）一致**，且 `validation_bytes_read == 0`、`live_allocations == 0`、推理期零新增 `cudaMalloc`；
     - 负向验收：将 `sm_80` `.hefra` 喂给 V100 `sm_70` 被 `hefra_session_open` 严格拒载（绝不触发 PTX JIT）；篡改/错误摘要/越权 import 全部拒载。

### 1.2 S2 明确**不做**什么（防范围蔓延）
- **不做** 多卡切分执行、`c_api.cpp` 多队列异步重叠调度、`channel` 跨卡集合通信 HVM1 集成、以及 B1–B3 从 `runtime_bridge.py` 切到多卡 HVM1（归 **S3 / M2**，因此 S2 暂不动 `runtime_bridge.py`）；
- **不做** Cerium 风格同类重算子横向 Batching 或模板/Bitcode 尾端融合（归 v1 L1/L2 性能优化 Pass）；
- **不做** NCCL 后端（P01 deferred）与 `manylinux_2_28` 容器修补（归发布前 `PKG-01`）。

---

## 二、需审阅拍板的 4 项核心架构决策

### 决策 1：统一 3D Workgroup 几何模型与 CPU 多核前置验证（`S2-0`）
**现状**：[hal_cpu.cpp](../../../../runtime/src/hal_cpu.cpp#L83-L236) 的 `Workers` 线程池与 `wg.workgroup_id[0..2]` / `wg.local_scratch` 均已就绪，但 Stage 2 编译器（`_native_stream.py` / `_native_hal.py` / `_native_vm.py` / `_native_emit.py`）硬编码了 `(1,1,1)`。

**拟定方案（对齐 IREE“外层 Workgroup 统一、内层设备特化”）**：
- **统一外层 Grid 切分**：Stage 2 新增统一的几何规划模块（受 `HwQuery` 驱动），在 `flow.dispatch` → `stream.cmd_dispatch` → `hal.command_buffer_dispatch` → `HDS1` 全链真实传递 `(grid_x, grid_y, grid_z)`、`(block_x, block_y, block_z)` 与 `shared_bytes`：
  - 逐元素融合体 / `drop_limbs` / `automorphism` / `key_switch_inner`：`grid = (ceil(N / tile_N), L, 1)`；
  - `ntt` / `intt`：CPU `grid = (1, L, 1)`（$L$ 条 limb 并行）；GPU 小 $N$ `grid = (1, L, 1)`，大 $N$（$4096 \dots 65536$）两阶段分块 `grid = (tiles, L, 1)`；
  - `mod_up` / `mod_down` / `rescale_last` / `rescale_basis`：`grid = (ceil(N / tile_N), 1, 1)`（跨系数分段并行，每段写入互斥切片，每线程临时 Garner 数组放 `wg.local_scratch`，无需全局 `workspace` 冲突！）。
- **设备特化内层**：CPU `block = (1, 1, 1)`（单线程跑完一个 tile 循环，`tile_N` 取 `256..1024`，小 $N \le 64$ 自动收敛为 1 tile 避免线程唤醒开销）；GPU `block = (256, 1, 1)`（或 NTT `block = (128/256, 1, 1)` + `shared_bytes`）。

> **审阅确认项 1**：是否确认先执行 `S2-0`（在 CPU 多核上先验透整条 3D `grid`/`block`/`local_scratch` 编译链），再切入 GPU 后端？

---

### 决策 2：GPU 自描述二进制契约（`HCK1` + `HDS1` v2 + `persistent_bytes` 冻结只读）
**现状**：[hal_cuda.cu](../../../../runtime/cuda/hal_cuda.cu#L365-L599) 已完整实现 ELF64 CUBIN + SM + 8 字节紧凑参数槽校验，但 `HDS1` v1 仅限 CPU，且缺少嵌入式 `HefraCudaKernelMeta` 与常驻表根。

**拟定方案**：
1. **`EXEC_META.cuda_meta_id` → 专属 `RODATA` `HCK1`**：
   - Packed little-endian（无 host struct dump、无 padding、无尾随字节，≤ 16 MiB）：
     - Header (`<4sIIIII`): `"HCK1"`, `version=1`, `flags=0`, `target_sm`, `target_feature_flags`, `kernel_count` (`1..16384`)；
     - Per-kernel (`kernel_ordinal = 0..kernel_count-1`): `binding_count`, `constant_count`, `fixed_block[3]`, `max_dynamic_shared_bytes`, `in_place_pair_count`, `binding_access[b]`, `binding_format[b]`, `binding_min_align[b]`, `in_place_pairs[2*p]`, `entry_name`（u8 长度前缀 ASCII）。
   - `load_scheduled_cuda_cubin` 与 S1b 的 `load_scheduled_cpu_dso` 完全对称：按 `EXEC_META` 只调一次 `cuModuleLoadData` + 全部 `prepare_function`（含 SM、shared mem、64-bit 参数槽校验），不绑定特定 site 的长度规则；每个 site 在打开时单独执行 `op.record` 静态干跑校验。
2. **`HDS1` v2（向后兼容 v1 CPU）**：
   - `version == 1` 保持 S1 CPU 语义不变；`version == 2` 允许 `device_kind == "cuda"`（头部 `cpu_target_hash` 在 CUDA 计划中为 `0`，校验 `site.shared_bytes <= kernel.max_shared`，`site.block` 符合 `kernel.fixed_block` / device limits，且允许标明 `init_only` 标志位用于 `vm.initializer` 阶段写 `persistent_bytes`！）。
3. **独立常驻显存根 `PLAN_META.resources.persistent_bytes`**：
   - 资源号固定为哨兵 **`HEFRA_RESOURCE_PERSISTENT = 0xFFFFFFFFu`**（与 `roots[0]=arena`、`roots[1]=workspace`、`roots[2+i]=param_slot[i]` 零编号冲突，完全不破坏 S1 `HDS1` v1！）；
   - **只读冻结安全边界**：`vm.initializer` 期间允许 `init_only` site 以 `RW` 写入 `persistent_root`；`vm_initialize()` 完成后进入推理阶段，任何非 `init_only` site 若以 `RW` 绑定 `HEFRA_RESOURCE_PERSISTENT`，在 `hefra_session_open` 静态校验阶段即直接拒载！
4. **`param.load_slot(i64 param_ordinal, i64 slot_idx)` 物理槽复用**：
   - `PLAN_META.resources` 增加可选 `slot_count` / `slot_bytes[]`（缺省兼容 S1 的 1-to-1 `params.size()`）；新增受 allowlist 管控的 `param.load_slot(param_ordinal, slot_idx)`，校验 `param_ordinal < params.size()`、`slot_idx < slot_count`、目标槽字节容量与格式匹配，使不同参数可安全复用同一物理槽（保留旧 `param.load(i)` 100% 兼容）。

> **审阅确认项 2**：`HEFRA_RESOURCE_PERSISTENT = 0xFFFFFFFFu` + `init_only` 冻结只读边界，以及在 S2a 同步补齐 `param.load_slot`，是否认可？

---

### 决策 3：GPU 代码生成 —— 零字符串拼接的 IREE 正统双轨核策略
结合 IREE 与 Cerium 源码分析，且严格遵守 [P04 §2.2](./P04-single-track-mlir-and-path2-scope.md#L25-L27)（禁止将“Python 拼 CUDA 字符串”作为永久后端）：

1. **重算子核库（静态受审 `.cu` → `nvcc --cubin`）**：
   - 新增静态受审设备核源文件 `runtime/cuda/rns_dispatch_kernels.cu`（复用 `rns_cuda.cu` 已验证的 `Mod<T>` / `mont<u64|u32>` / `ntt_tile` / `garner` / `project` 算法，**全部入口严格遵守 8 字节紧凑参数槽 ABI**：所有 `void*` 绑定指针在前、所有 `uint64_t` 常量标量在后，100% 兼容 `qdai` CUDA 11.8 `.nv.info` 与 `188Server` CUDA 12.2 `cuFuncGetParamInfo`！）；
   - 离线用 `nvcc --cubin -arch=sm_<70|80> -O3` 编译为单一静态受审 `.cubin`（支持 `u64` & `u32`、全部重算子 + 单步逐元素基元 + `init_*` 显存建表核，并顺手提供 `mod_down_add` 等高频固定特化核）；
   - Stage 2 编译器**不拼接任何 CUDA 源码**，只从真 MLIR 规划调用序列、多阶段 NTT / Garner `workspace` 偏移与 `HDS1` v2 调度表。
2. **融合逐元素核（真 C++ MLIR → `nvvm`/`llvm` → LLVM 23 `NVPTX` → `ptxas` → `.cubin`）**：
   - 新增轻量 C++ MLIR Pass（`src/Transforms/LowerFlowPointwiseToNVVM.cpp` + `src/Codegen/NvptxEmit.cpp`，仅在 `HEFRA_PROFILE=aot-cuda` 时启用，约 350–450 行，只覆盖 `flow.executable` 内 `rns.poly_{add,sub,neg,mul,madd}` 这 5 个纯算术 op）：
     - 直接将 `flow.executable` 降为 `nvvm`/`llvm` Dialect（`nvvm.read.ptx.sreg.tid.x` / `ctaid.x` / `ctaid.y` + 128-bit 精确宽乘取模或 Montgomery 乘，严格 8 字节参数槽签名）；
     - 调用已预编译在 `qdai` 上的 **LLVM 23 `NVPTX` TargetMachine** 发射 PTX，再经 `ptxas -arch=sm_<70|80>` 生成二进制 `.cubin`（作为第二个 `EXEC_META` 与重算子库 `.cubin` 共存于同一个 `.hefra` 中！）；
   - 在 `default` profile（未编 `NVPTX` 后端）下编译 GPU `.hefra` 时，遇到融合逐元素 `flow.executable` 自动合法拆解为静态受审库核调用（不静默拼字符串，也不阻塞无 LLVM-NVPTX 机器离线编译！）。

> **审阅确认项 3**：采用 **“静态受审 `.cu` 重算子库（`nvcc --cubin`） + `aot-cuda` 下真 C++ MLIR→NVVM→NVPTX→`ptxas` 融合逐元素 `.cubin`（`default` profile 合法拆解到静态库）”**，彻底消除任何 Python 拼 CUDA 源码，是否确认？

---

### 决策 4：CPU Wheel 零 CUDA 驱动依赖隔离
- **铁律不变**：默认 Python Wheel 中的 `libhefra_runtime.so` 永远保持 `HEFRA_ENABLE_CUDA=OFF`，`build_wheel.py --verify` 的 ELF 审计继续严禁 `libcuda.so`/`libcudart.so`/`libnccl.so` 出现在任何 Wheel 二进制的 `DT_NEEDED` 中；
- **编译 vs 执行彻底解耦**：
  - 离线编译 GPU `.hefra`（`compile_stage2_cuda`）可在无 GPU 机器上完成（仅需 `nvcc` / `ptxas` 工具链）；
  - 真机执行 GPU `.hefra`（`run_cuda_bundle`）通过 `HEFRA_RUNTIME_LIB`（或独立构建的零 LLVM `runtime/` CUDA `libhefra_runtime.so`）加载驱动版运行时。

---

## 三、S2 子切片拆解、并行编排与验收门禁

S2 拆为 **5 个小步快跑、独立验证、独立 commit+push 的子切片**；其中 `S2a` 与 `S2b` 可开双 worktree 零冲突并行，`S2c` 的 LLVM NVPTX 融合 Pass 与静态重算子后端也可清晰解耦：

```mermaid
flowchart LR
  S20["S2-0: 统一3D Workgroup网格 + CPU多核先行验证"]
  S2a["S2a: 运行时GPU自描述底座 (HCK1 + HDS1 v2 + persistent_bytes + param.load_slot)"]
  S2b["S2b: 真实.cu扩展离线--cubin编译与审计 (M1-02)"]
  S2c["S2c: 原生MLIR Stage 2单卡CUDA后端 (静态重算子.cubin + vm.initializer + MLIR->NVPTX融合)"]
  S2d["S2d: A800(sm_80) & V100(sm_70) 三进程黄金闭环 + 矩阵更新"]

  S20 --> S2a
  S20 --> S2c
  S2a --> S2c
  S2b --> S2d
  S2c --> S2d
```

### 切片 S2-0：统一 3D Workgroup 网格表示 + CPU 多核先行验证（轻、快、先排雷）
- **改动文件**：
  - `src/Transforms/FlowFusePointwise.cpp`：保留 `flow.dispatch` 可由下游重写 `grid`/`block`（不再强制假设所有下游消费端只能 `[1,1,1]`）；
  - `python-core/stage2/_native_stream.py`、`_native_hal.py`、`_native_vm.py`、`_native_emit.py`、`_native_kernels.py`：
    - 解除 `_geometry` 只能 `(1,1,1,1,1,1,0)` 的硬限制，把真实 3D `grid`/`block`/`shared_bytes` 贯通至 `HDS1`；
    - CPU 核改用 `wg->workgroup_id[0..1]` 处理分片（逐元素 `(tile_x, limb_y)`、NTT/INTT `(0, limb_y)`、ModUp/ModDown/Rescale `(tile_x, 0)` 使用 `wg->local_scratch`），在 `HefraCpuKernelMeta` 中准确声明 `local_scratch_bytes` 与 `local_scratch_align`；
  - `tests/test_m0_golden.py`（或新增 `tests/test_cpu_multicore.py`）：
    - 验证非 `[1,1,1]` `grid` 在 `HDS1` 真实生效、多核线程池并发执行（$N=4096/8192$、`L>=4`）结果与单核/大整数 Oracle **逐位一致**、且多线程并发下零越界/零写冲突/零泄漏。
- **验收门禁**：本地 + `qdai` 全部 M0 & S0 原生测试绿灯；`N=4096` CPU 实跑验证多 workgroup 并发正确且提速可观测。

### 切片 S2a：运行时自描述 GPU 底座（`runtime/`）
- **改动文件**：
  - `runtime/include/hefra_rt/{bundle.h,hal.h,runtime.h}`；
  - `runtime/src/{bundle.cpp,c_api.cpp,hal_cpu.cpp}`、`runtime/cuda/hal_cuda.cu`；
  - `runtime/CMakeLists.txt`、`runtime/tests/test_session_cuda.cpp`（新建，CUDA 启用时加入 CTest）；
  - `docs/roadmap/v0/04-runtime-spec.md`（精简补充 `HCK1`、`HDS1` v2、`persistent_bytes` 与 `param.load_slot`）。
- **核心验证（`test_session_cuda.cpp` 在 `qdai` A800 `sm_80` 与 `188Server` V100 `sm_70` 双机实跑）**：
  - 构造自描述 GPU `.hefra`（含 `CUDA_CUBIN` + `HCK1` + `HDS1` v2 + `persistent_bytes` + `vm.initializer` 写常驻表 + 推理期 `hal.dispatch_range` 读常驻表 + `param.load_slot` 复用同一物理槽装载 2 个不同参数）；
  - 仅传 `cuda_uuid` + `bundle_sha256` + `allowlist` + mounts（`exec_count=0, executables=NULL`）；
  - 负向用例：推理期 site 试图 `RW` 写 `HEFRA_RESOURCE_PERSISTENT` 拒载；错误 `target_sm`（如 `sm_70` 喂给 A800 或反之）拒载；`shared_bytes > max_shared` 拒载；缺少 `bundle_sha256` / 篡改 / 错误 `cuda_uuid` 拒载；`live_allocations == 0`。
- **验收门禁**：`qdai`（A800 `sm_80`）和 `188Server`（3×V100 `sm_70`）`runtime/` CUDA CTest **8/8 全绿**；CPU Wheel `--verify` 零 CUDA 依赖不变。

### 切片 S2b：真实 `.cu` 扩展离线 `--cubin` 编译与审计（`M1-02`，可与 S2a 并行）
- **改动文件**：
  - 新增 `extensions/hefra_cuda_pointwise/`（`hefra_ext.py`、`PolyScaleAdd.cu`、`PolyScaleAdd.meta.json`、`README.md`；标记 `packaged=False` 或仅在 `aot-cuda` 打包，避免污染默认 CPU Wheel！）；
  - `python-core/check_extension.py` & `scripts/build_wheel.py`：补齐对扩展 `_kernels/sm_<arch>/*.cubin` 的 ELF64/SM/参数槽/sidecar 一致性审计，并严检 `libHefraPythonCAPI.so` 在 `aot-cuda` 下依然 **0 `libcuda`/`libcudart` `DT_NEEDED`**；
  - 新增 `tests/test_cuda_extension.py`：在 `qdai` 用 `HEFRA_PROFILE=aot-cuda HEFRA_CUDA_ARCH=80` 编译该扩展，校验审计通过并用 `libhefra_runtime.so` 在 A800 真机运行 `PolyScaleAdd.cu.cubin` 与 Oracle 逐位对拍。
- **验收门禁**：`qdai` `aot-cuda` 编译 + sidecar 审计 + A800 实跑全绿；默认 CPU profile 与 CPU Wheel `--verify` 零回归。

### 切片 S2c：原生 MLIR Stage 2 单卡 CUDA 后端（静态重算子 `.cubin` + `vm.initializer` + 真 MLIR→NVVM→NVPTX 融合）
- **改动文件**：
  - 新增静态受审设备核库 `runtime/cuda/rns_dispatch_kernels.cu`（含全套 `u64`/`u32` 重算子、`init_*` 常驻表派生核与基础逐元素核，全部严格 8 字节参数槽 ABI）+ 元数据清单；
  - 新增 C++ MLIR → NVVM → LLVM `NVPTX` → `ptxas` 融合逐元素后端（`src/Transforms/LowerFlowPointwiseToNVVM.cpp`、`src/Codegen/NvptxEmit.cpp`、`CMakeLists.txt` 条件编入 `HEFRA_PROFILE=aot-cuda`、`src/Bindings/` 暴露窄入口 `compile_flow_pointwise_cubin(module, sm, word_bytes)`）；
  - 新增 `python-core/stage2/_native_cuda_kernels.py`、扩展 `python-core/stage2/{native.py,_native_hw.py,_native_stream.py,_native_hal.py,_native_vm.py,_native_emit.py,_native_runtime.py}`：
    - `compile_stage2_cuda(...)` 与统一 `compile_stage2(...)`；
    - 生成 `vm.initializer` 派生 `persistent_bytes` 表、多阶段 NTT（至 $N=65536$）与 Garner `workspace` 编排、双 `EXEC_META`（静态重算子 `.cubin` + MLIR/NVPTX 融合逐元素 `.cubin`）或 `default` profile 下单 `EXEC_META`；
    - `run_cuda_bundle(..., cuda_uuid=..., runtime_lib=...)` 经独立 CUDA 版 `libhefra_runtime.so` 执行；
  - `python-core/cli.py` 支持 `--plan targets/1x_a800_pcie.toml` 与 `--plan targets/1x_v100_pcie.toml`（新增 `targets/1x_v100_pcie.toml`）；
  - S2 清理旧 CUDA 源码拼接函数；S3 后收口删除 `python-core/codegen/` 及其专属 `tests/test_codegen.py`。结构审计回归归入 `tests/test_cuda_extension.py`；共享模拟 CUBIN 移至 `tests/_cuda_fixtures.py`，继续服务正式 Stage 2 离线测试。`tests/test_v0_invariants.py` 同时禁止旧包与 Python 字符串拼 CUDA 核后端回流；打包验证确认 Wheel 不再包含旧包。
- **验收门禁**：`qdai` 上在 `default` profile（合法拆解路径）和 `aot-cuda` profile（真 MLIR→NVVM→NVPTX→`ptxas` 融合路径）均编出合法自描述 `.hefra`，零源码字符串拼接。

### 切片 S2d：M1 单卡真机黄金闭环验收（A800 `sm_80` + V100 `sm_70`）与矩阵更新
- **改动文件**：
  - 新增 `tests/test_m1_gpu_golden.py`（三进程隔离：离线编译 `.hefra` → 删 `model.s1/` → 仅凭 `.hefra` + `cuda_uuid` + `ParamStore` 挂载在真机跑原生 HVM1）：
    1. **`x^4 + x`（`u64` 单素数 + `u32` 双素数路线 B）**；
    2. **旋转 + 共轭 + `mul_plain`/`add_plain` + 外部 `const_raw(path=...)` 权重（`pt` / `coeff` / `raw`）**；
    3. **`fhe.nonlinear` + L2 C++ Pass (`bench-single-track-neg-opt-fold`) + L1 宿主扩展 (`ext_hefra_host_summary_l2_stats`)** 同 VM 混跑；
    4. **$N=32768$ 大尺度单卡电路**（验证两阶段分块 NTT + `vm.initializer` 常驻表 + `param.load_slot` 槽复用 + 推理期零 `cudaMalloc`）；
    5. **跨架构拒载与安全负向用例**（`sm_80` `.hefra` 喂给 V100 `sm_70` 严格拒载、篡改/错误摘要/错误 `cuda_uuid` 拒载、`live_allocations == 0`、`validation_bytes_read == 0`）；
    6. **`aot-cuda` 下融合逐元素 `.cubin` 实跑对拍**：验证 MLIR→NVVM→NVPTX 生成的 `.cubin` 与静态库、CPU M0 及独立大整数 Oracle 全部 **逐位一致**；
  - 更新 [acceptance_matrix.md](./acceptance_matrix.md)（`M1-01`、`M1-02` 全三栏转 **PASS**）与本计划状态为 `COMPLETED`。
- **验收门禁**：
  - **`qdai`（A800 `sm_80`）**：`runtime/` CTest 8/8 + `test_m1_gpu_golden.py`（含 `aot-cuda` NVPTX 融合）+ `test_cuda_extension.py` + 既有全量原生/非原生回归 + CPU Wheel `--verify` 全绿；
  - **`188Server`（单卡 V100 `sm_70`，`CUDA_VISIBLE_DEVICES=1`）**：`runtime/` CTest 8/8 + `sm_70` `.hefra` 真机实跑对拍 + `sm_80` 跨架构拒载测试全绿。

---

## 四、S2 完成后验收矩阵预期跃迁

| 验收 ID | 当前单轨发布路径状态 | S2 完成后预期 |
| :--- | :--- | :--- |
| `M1-01`（单卡 GPU 重算子 `.cubin` + `vm.initializer` + 严格 SM/格式/别名校验） | PENDING | **PASS**（A800 `sm_80` + V100 `sm_70`，含真 MLIR→NVVM→NVPTX 融合） |
| `M1-02`（真实 `.cu` 扩展走通 `extensions.cmake.j2` `--cubin` 与 sidecar 审计） | PENDING | **PASS**（`qdai` `aot-cuda` + A800 实跑） |
| `M2-01` / `B1–B3` | PENDING | 留待 **S3**（多卡异步三队列重叠 + B1–B3 切 GPU HVM1 + 删除 `runtime_bridge.py`） |

---

## 五、主要风险与规避措施

1. **CUDA 11.8（`qdai`）与 CUDA 12.2（`188Server`）的 `.nv.info` 差异**：
   - `hal_cuda.cu` 在 CUDA `< 12.4` 下解析 `.nv.info.<symbol>` 强制每个参数槽严格 `off == 8*i && size == 8`。
   - **规避**：`rns_dispatch_kernels.cu` 与 `LowerFlowPointwiseToNVVM` 生成的每一个 `__global__` 核一律只接收 `void*`（64-bit）和 `uint64_t` 标量，绝不传 `uint32_t` 或 struct；且在 `S2a`/`S2c` 立即于 `qdai`（11.8）与 `188Server`（12.2）双机实测。
2. **MLIR → NVVM → NVPTX 128-bit 模乘精度（`u64` 60-bit 素数）**：
   - `u64` 乘法若在 LLVM IR 里直接用 `i128` 除法会触发 `nvptx` 软件库调用失败（PTX 无 `__udivti3` 运行时库！）。
   - **规避**：融合逐元素核里的 `u64` 模乘直接采用 **`rns_cuda.cu` 已验证的 Montgomery REDC**（只需 `mul.hi.u64` + 64-bit 加减，对应 LLVM `i128` 截断移位，完全不产生任何 128-bit 除法指令！），由 `vm.initializer` 把每个素数的 `(q, neg_inv, r2)` 放进 `persistent_bytes`（或 `u64` 常量），既 100% bit-exact 又避开 PTX 128-bit 除法坑！
3. **`aot-cuda` 仅在 `qdai` 预编译，本地笔记本保持轻量**：
   - **规避**：本地笔记本只做 `S2-0`（CPU 多核）、`S2a` 的 CPU 侧检查与代码编辑；所有 `HEFRA_PROFILE=aot-cuda` 编译、`nvcc --cubin`、LLVM `NVPTX` 测试与 GPU 执行全部放到 **`qdai`（64 核 + A800）** 与 **`188Server`（3×V100）** 执行，绝不在本机重编 LLVM 或跑重任务。
