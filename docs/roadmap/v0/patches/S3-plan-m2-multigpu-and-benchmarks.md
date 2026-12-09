# S3 实施规划草案：M2 单机多卡异步三队列 + B1–B3 单轨 GPU HVM1 迁移与 `runtime_bridge` 退休

> **基线提交**：`origin/main` @ `2975d4e`（S0、S1、S2 全切片已闭环，`S0-01`–`S0-04`、`W0-01`–`W0-03`、`M0-01`–`M0-03`、`M1-01`、`M1-02` 全三栏 PASS）  
> **状态**：**COMPLETED**（`S3a` `1a8851f`、`S3b` `d64248d`、`S3c` `9486ed4`、`S3d` `97b04fe`、`S3e` 全部完成并在 `qdai` A800 与离线 `188Server` 3×V100 双机真机验收通过；`M2-01`、`B1`、`B2`、`B3` 全三栏转 PASS，`runtime_bridge.py` 已退休并加入防回流守卫）

---

## 一、S3 核心目标与明确边界

### 1.1 S3 要完成什么（Done 定义）
按 [P01](./P01-v100-pcie-host-staged.md)、[P02](./P02-b3-staged-refresh.md)、[P04](./P04-single-track-mlir-and-path2-scope.md) 与 `03`/`04`/`05-spec.md`，S3 是 **Hefra v0 主线收官里程碑**，目标是将 **M2（单机多卡异步三队列重叠）** 与 **B1 / B2 / B3（20 层 ResNet-20）** 全部切入单一原生 MLIR → 自描述 `.hefra` → C++ HVM1 轨道，并在确认后退休 `runtime_bridge.py`：

1. **运行时异步多队列与自描述多卡底座（`S3a`）**：
   - 彻底消除 [c_api.cpp](../../../../runtime/src/c_api.cpp) 单一 `State::last` 串行化，将显式 `wait_fence` / `signal_fence` 依赖边真正接入 [fence.cpp](../../../../runtime/src/fence.cpp) 的无回绕独占事件池，跑通 **Queue 0（compute）∥ Queue 1（param_load / copy）∥ Queue 2（comm / collective）** 真异步重叠，且多卡 rank 并发发射零宿主串行阻塞；
   - 升级至 **`HDS1` v3**（100% 向后兼容 v1 CPU 与 v2 单卡 GPU）：
     - 支持多卡 `rank ∈ [0, rank_count)` 与多队列 `queue ∈ [0, queue_count)`；
     - 支持**静态站点常量内嵌**（`static_constants[constant_count]` 直接编码进 `HDS1` v3，释放 `hal.dispatch_range_async` 批量执行任意连续静态核序列，不再为每个核消耗 3–5 条 HVM1 指令）；
     - 合理放宽多卡/深电路站点上限至 `262144`（段大小 ≤ 64 MiB，仍严格有界防 OOM）；
   - 新增 **`PLAN_META.collective_table_id` → 专属 `RODATA` `HCG1`**（小端紧凑编码全部集合通信组 `BROADCAST / ALL_GATHER / ALL_REDUCE_MOD`、素数表与 per-rank 收发绑定），部署端仅传 `HefraDomainDeployment` 的 `(logical_rank, uuid[16])` 映射，**`collective_count = 0, collectives = NULL`**（彻底践行 P04 §1.3 自描述原则，不在 C 结构体重建编译器调度）；
   - 补齐多卡按 rank 装载 `param.load_slot_async(rank, ordinal, slot, wait_f, sig_f)` 与多 rank 宿主分片传输 `hal.upload_rank` / `hal.download_like_rank`，并在 `qdai`（A800）与 `188Server`（3×V100 `p2p` & `host_staged`）通过独立 CTest `test_session_multi_gpu`。
2. **多卡目标拓扑与 B1–B3 原生 MLIR DSL 适配（`S3b`，与 `S3a` 零冲突并行）**：
   - 新增对齐实机 `188Server` 健康三卡的目标拓扑：`targets/2x_v100_pcie.toml`、`targets/2x_v100_pcie_staged.toml`、`targets/3x_v100_pcie.toml`、`targets/3x_v100_pcie_staged.toml`；
   - 新增 `benchmarks/_native_dsl_engine.py`（实现 B1/B2/B3 共享的 `FheEngine` 协议），将 [bsgs_conv_block](../../../../benchmarks/bsgs_conv_block/)、[resnet20_stage](../../../../benchmarks/resnet20_stage/) 与 [resnet20_staged](../../../../benchmarks/resnet20_staged/) 的 7 个 P02 分段**原封不动地直接追踪进真正的 `hefra._mlir` `@fhe_func` → Stage 1 `model.s1/`（`.mlirbc`）**；
   - 支持紧凑权重分块文件（避免 `B3 stage3b` 4,592 个明文在磁盘上炸出 4,592 个零碎小文件），并验证 B1/B2/B3 全分段通过 Gate 1A、`hefra-convert-fhe-to-rns`、`.mlirbc` 跨进程重载与 Gate 1B。
3. **原生 MLIR Stage 2 单机多卡 + 异步三队列编译器（`S3c`）**：
   - `select_target` 放开单机多卡 `collective_domains`（`2..64` 卡，支持 `p2p` 与 `host_staged`，遇 `nccl` 严格 fail-closed 拒编，绝不静默降级 `p2p → host_staged`）；
   - 实现与 P01/P03 数学完全一致的 **Limb 循环切分（`k % G`）+ Digit 轮询切分（`d % G`）**：
     - 逐元素 / NTT / INTT / Automorphism / CoeffToNTT 在 `G` 张卡上完全并发本地执行；
     - `rescale_last` / `rescale_basis` 经 `HCG1` `BROADCAST` 广播 1–2 条顶部 limb 后全卡并发归约；
     - `KeySwitch` 经 `HCG1` `ALL_GATHER`（收集各卡所需 digit limb）→ 全卡并发本地 `ModUp + NTT + KeySwitchInner`（各卡仅加载本卡负责的 EVK digit 分片）→ `HCG1` `ALL_REDUCE_MOD`（精确模加无溢出）→ 全卡并发本地 `INTT + ModDown + NTT`；
   - 实现 **Packaged Plaintext Slabs（受控 `<= 64 MiB` 权重 Slab 分块）** 与 **双槽 Queue-1 异步预取重叠**（Queue 1 预取下一块 EVK / 明文 Slab 的同时 Queue 0 计算当前块），使最重的 `B3 stage3b`（472 rot、4,592 pt）仅需 **~20–50 个 `PARAM_INDEX` 条目**与 **~150–400 条 `HVM1` 指令**（远低于 `8192` 指令与 `65536` fuel 上限，零 `ulimit -n` fd 爆炸）；
   - 同时兼容 `HEFRA_PROFILE=aot-cuda`（双 `EXEC_META`：静态重算子库 + 真 C++ MLIR→NVVM→NVPTX 融合逐元素核）与 `HEFRA_PROFILE=default`（单 `EXEC_META` 静态库合法拆解），支持 CLI `--plan targets/2x_v100_pcie.toml` / `3x_v100_pcie.toml`。
4. **M2 多卡与 B1–B3 单轨 GPU HVM1 真机黄金验收（`S3d`）**：
   - 迁移 `benchmarks/{bsgs_conv_block,resnet20_stage,resnet20_staged}/run.py` 经由原生单轨 MLIR → Stage 1 → Stage 2 `.hefra` → C++ HVM1 `libhefra_runtime.so` 执行（并支持离线导出 + 纯标准库跨主机验证）；
   - 新增 `tests/test_m2_multigpu_golden.py`（含纯标准库 `--export-multigpu` / `--verify-exported` 用于离线 `188Server` 2×/3×V100）：
     - **`M2-01`**：`188Server` 2×V100 与 3×V100 × `p2p` & `host_staged` × `u64` & `u32`（路线 B 跨卡双素数）同一密文非对角 EVK 非零 Limb+Digit KeySwitch，与 CPU M0 & 大整数 Oracle **逐位（bit-exact）一致**，且 `validation_bytes_read == 0`、`live_allocations == 0`；
     - **异步重叠实证**：A800 与 3×V100 实测验证 Queue-0 计算 ∥ Queue-1 预取重叠与多卡并发发射；
     - **`B1`（$N=32768$, depth 4, 38 rot）**：A800（`u64`/`u32`）、1×V100、2×V100（`p2p`/`staged`）、3×V100（`p2p`/`staged`）单轨 HVM1 实跑，误差匹配明文参考（`u64 <= 3.6e-9`，`u32 <= 2.6e-12`）；
     - **`B2`（$N=32768$, depth 12, 152 rot）**：A800（`u64`/`u32`）、1×V100、2×V100（`p2p`/`staged`）单轨 HVM1 实跑，误差匹配明文参考（`u64 <= 2.2e-9`，`u32 <= 1.4e-12`）；
     - **`B3`（完整 20 层 ResNet-20，7 段独立 `.hefra`，1686 rot，12779 pt，段间按 P02 仅在测试驱动刷新）**：A800（`u64`/`u32`）与 2×V100（`p2p`/`staged`）单轨 HVM1 实跑，精度对齐明文参考（`u64 <= 3.4e-9`，`u32 <= 1.6e-12`）与 100% top-1 一致率；
     - **负向门禁**：`nccl` Plan 严格拒载、`p2p` 链路不可用时绝不静默降级到 `host_staged`、重复 UUID / 跨 SM / 篡改 / 错误摘要全拒载。
5. **退休 `runtime_bridge.py` 与 v0 矩阵收官（`S3e`，执行删除前需你再次确认本地未提交改动）**：
   - 在获得你的明确确认后，删除 `python-core/runtime_bridge.py` 与旧 `tests/test_m1_m2_gpu_runtime.py`（其多卡对拍已由单轨 `tests/test_m2_multigpu_golden.py` 全覆盖）；
   - 在 `tests/test_v0_invariants.py` 增加防回流守卫，确保 B1–B3 与 `python-core/` 零 `runtime_bridge` 残留；
   - 更新 [acceptance_matrix.md](./acceptance_matrix.md)（`M2-01`、`B1`、`B2`、`B3` 全三栏转 **PASS**）、[README.md](../../../../README.md) 与本计划状态为 `COMPLETED`。

### 1.2 S3 明确**不做**什么（防范围蔓延）
- **不做** NCCL 后端实现（`188Server` 无 `libnccl`，按 P01 保持显式 `DEFERRED`，遇 `nccl` Plan 严格 fail-closed 拒载）；
- **不做** B4 Bootstrapping（保留在 `origin/boot` 分支，归 v1）；
- **不做** `manylinux_2_28` 容器 `auditwheel repair`（归发布前独立 `PKG-01` 任务）；
- **不做** 通用重算子+轻算子 LLVM Bitcode 尾端融合或同类重算子横向 Batching（归 v1 性能专项）。

---

## 二、实测 B1–B3 规模摸底与 4 项核心架构决策

我们对 B1、B2 与 B3 全部 7 个分段在 $N=32768$（$S=16384$）下做了精确摸底：

| 负载 / 分段 | Depth | 旋转次数 | 唯一旋转键 | 明文次数 | 关键工程约束 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **B1** (`bsgs_conv_block`) | 4 | 38 | 14 | 150 | ~1,500–2,000 sites |
| **B2** (`resnet20_stage`, 2 blocks) | 12 | 152 | 14 | 592 | ~5,500 sites |
| **B3 `stem-stage1a`** | 9 | 114 | 14 | 444 | ~4,000 sites |
| **B3 `stage1b`** | 12 | 152 | 14 | 592 | ~5,500 sites |
| **B3 `stage2a`** | 8 | 300 | 72 | 1,955 | ~12,000 sites |
| **B3 `stage2b`** | 12 | 312 | 22 | 2,288 | ~14,000 sites |
| **B3 `stage3a`** | 8 | 292 | 91 | 2,770 | ~15,000 sites |
| **B3 `stage3b`**（最大分段） | 12 | 472 | 30 | 4,592 | ~25,000–55,000 sites（多卡） |
| **B3 `head`** | 2 | 44 | 35 | 138 | ~1,200 sites |

上述实测数据直接决定了以下 **4 项必须提前拍板的架构决策**：

### 决策 1：`HDS1` v3 静态常量内嵌 + 上限扩容至 `262144` 站点（破解 B2/B3 的 HVM1 8192 指令上限！）
**痛点**：在 S2c 中，每个重算子核带 1–4 个编译期已知 `uint64_t` 常量，导致无法进入 `hal.dispatch_range`，只能逐个发 `hal.dispatch_c1..c4`（每个核占 3–5 条 HVM1 指令）。在 `B3 stage3b`（~25,000+ 次核调用）下会直接撞穿 `vm.cpp` 的 `8192` 指令上限与 `16384` `HDS1` 站点上限。

**拟定方案**：
- **`HDS1` v3**（保留 v1 CPU / v2 单卡 100% 兼容）：
  - Header `<4sIIIQ>` = `"HDS1", version=3, flags=0, site_count (1..262144), cpu_target_hash (CUDA=0)`，段上限 64 MiB；
  - 每点在 `bindings` 与 `entry_name` 之后，新增位标 `HEFRA_SITE_FLAG_STATIC_CONSTANTS = (1u << 1)`：置位时紧跟 `constant_count` 个小端 `u64` 静态常量（已在 `hefra_session_open` 时干跑校验）；
  - **`hal.dispatch_range_async(start, count, wait_f, sig_f)`** 可一次性批量提交任意连续静态常量站点（无论 `constant_count` 是 0 还是 1..4！），同一 `(rank, queue)` 合并录制，不同 rank 并发提交！
  - 结果：一段包含 500 个连续 NTT/Garner/KeySwitch/逐元素核的计算块，在 `HVM1` 里只需要 **1 条 `hal.dispatch_range_async` 调用（5 条字节码指令）**！

> **审阅确认项 1**：是否认可 `HDS1` v3 内嵌静态常量（`HEFRA_SITE_FLAG_STATIC_CONSTANTS`）并将 v3 上限扩容至 `262144` 站点（64 MiB）？

---

### 决策 2：显式 64 槽 Fence 表 + 三队列真异步重叠（消除 `c_api.cpp` 单 `State::last`）
**痛点**：`c_api.cpp` 当前只有一个 `State::last`，且 `dispatch_range` 每发一个核就 `hal->await(last)`，完全堵死了 Queue 0（compute）、Queue 1（param_load）与 Queue 2（collective）的并发重叠，也堵死了多卡并发。

**拟定方案**：
- 在 `State` 维护定长 `std::array<HefraFence, 64> fences`（`0` 固定为空 Fence，`1..63` 为编译器静态分配的可复用 Fence 槽，每次 invoke 结束 `drain()` 后清零，无需增加 VM ref 计数开销或改动 `vm.cpp`！）；
- 新增 allowlist 管控的异步 builtin（原有 S0/S1/S2 同步 builtin 保持 100% 兼容）：
  - `hal.fence_join(dst_f, a_f, b_f)`：纯宿主向量时钟合并，零 GPU 同步；
  - `hal.dispatch_async(site_id, wait_f, sig_f)` / `hal.dispatch_range_async(start, count, wait_f, sig_f)`：按 `(site.rank, site.queue)` 异步提交（多 rank 并发提交并合并信号到 `fences[sig_f]`），**绝不在区间中间 `await`**；
  - `param.load_slot_async(rank, param_ordinal, slot_idx, wait_f, sig_f)`：在 **Queue 1（copy 流）** 异步搬运参数到指定 rank 的物理槽，与 **Queue 0（compute 流）** 真重叠；
  - `hal.collective_async(group_id, wait_f, sig_f)`：仅等待 `fences[wait_f]`（不 `drain()` 无关的 Queue-1 预取流！），经 `HefraChannel` 在 **Queue 2（comm 流）** 执行 `HCG1` 集合通信并发布 `fences[sig_f]`；
  - `hal.upload_rank(rank, resource, offset, host_view, wait_f, sig_f)` / `hal.download_like_rank(rank, resource, offset, template_view, wait_f) -> host_view`：支持多卡分片输入/输出传输；
  - `hal.fence_await(f)`：仅在必要点同步等待指定 Fence。

> **审阅确认项 2**：采用 `State::fences[64]` 显式整数 Fence 槽 + 上述异步三队列 builtin（保持旧同步 builtin 全兼容），是否认可？

---

### 决策 3：自描述多卡集合通信表 `HCG1` + 循环 Limb / 轮询 Digit 切分
**拟定方案**：
- **`PLAN_META.collective_table_id` → 专属 `RODATA` `HCG1`**（小端、无填充、≤ 16 MiB）：
  - Header `<4sIII>` = `"HCG1", version=1, flags=0, group_count (1..16384)`；
  - 每组 `group_id`：`<4IQ>` = `op (BROADCAST=1 | ALL_GATHER=2 | ALL_REDUCE_MOD=3), root, limbs, reserved=0, coeffs`；若 `op == ALL_REDUCE_MOD` 紧跟 `u64 moduli[limbs]`；随后按 `logical_ranks` 顺序紧跟 `rank_count` 条 `<IIQQ>` = `(send_resource, recv_resource, send_offset, recv_offset)`（支持 `arena=0`、`workspace=1`）。
  - 打开多卡自描述 `.hefra` 时，部署方仅需传入 `HefraDomainDeployment` 的 `rank_count` 与 `ranks[i].{logical_rank, uuid[16]}`，**`collective_count = 0, collectives = NULL`**；`hefra_session_open` 在启动时完成全部跨 rank 边界、格式、非重叠与 peer 链路校验！
- **多卡切分策略（严格复刻 P01/P03 已验证的零偏差数学）**：
  - 密文与明文 Limb：`k % G` 归属 `rank = k % G`（局部索引 `k // G`）；
  - KeySwitch Digit：`d % G` 归属 `rank = d % G`（每卡只装载自己负责的 EVK digit 分片，显著降低单卡显存与 H2D）；
  - `rescale_last` / `rescale_basis`：`HCG1` `BROADCAST` 广播 1–2 条顶部 limb → 全卡并发本地 rescale；
  - `KeySwitch`：`HCG1` `ALL_GATHER` 收集所需 digit limb → 全卡并发本地 `ModUp + NTT + KeySwitchInner` → `HCG1` `ALL_REDUCE_MOD`（`p2p` 或 `host_staged`，精确模加无溢出）→ 全卡并发本地 `INTT + ModDown + NTT`。

> **审阅确认项 3**：是否确认 `HCG1` 嵌入式集合通信表与循环 Limb + 轮询 Digit 多卡切分方案？

---

### 决策 4：Packed Plaintext Slabs（破解 B3 4,592 个明文的 fd 与指令数瓶颈）+ 谨慎退休 `runtime_bridge.py`
**痛点**：`B3 stage3b` 单段就有 `4,592` 个明文向量；若每个明文建 1 个独立文件 + 1 个 `PARAM_INDEX` 条目 + 1 次 `param.load_slot`，会瞬间打爆 Linux 默认 `ulimit -n = 1024` 与 HVM1 `8192` 指令上限。

**拟定方案**：
- **Stage 1 / Stage 2 权重 Slab 打包（零 Dialect 改动！）**：
  - `benchmarks/_native_dsl_engine.py` 将同一分段内所有明文权重（`raw` 向量）按去重内容写入单份（或少量分片）只读权重文件，通过 `fhe.const_raw` 传入真实 `hefra._mlir`（逻辑 IR 语义完全不变！）；
  - Stage 2 `ParamPlanner` 自动将同段内的多个 `coeff`/`raw`/`pt` 明文按顺序打包进受控大小的 **`ParamStore` Slab**（每块 `<= 64 MiB`，例如 256 个 `coeff` 向量/块），每个 Slab 仅占 **1 个 `PARAM_INDEX` 条目**与 **1 个只读 `fd`**；
  - 执行期由 **Queue 1 双槽异步预取**整块加载 Slab 到物理槽 `slot 0 / slot 1`，块内 256 个明文直接通过 `HDS1` v3 静态子偏移读取，**每明文消耗 0 条 `HVM1` 指令**！
- **尊重本地工作区改动**：
  - `S3a`–`S3d` 全程**不碰**你本地未提交的 `python-core/runtime_bridge.py` 与 `tests/test_m1_m2_gpu_runtime.py`；
  - 待 `S3d` 在 A800 与 2×/3×V100 上跑通全部 M2 与 B1–B3 单轨黄金验收后，进入 `S3e` 时先征求你明确确认，再执行删除 `runtime_bridge.py` 与旧测试文件。

> **审阅确认项 4**：是否认可 Packed Plaintext Slabs + 双槽 Queue-1 异步预取设计，以及 `S3e` 退休 `runtime_bridge.py` 前再确认的节奏？

---

## 三、S3 子切片拆解、并行编排与验收门禁

S3 拆为 **5 个独立验证、小步快跑的子切片**；其中 **`S3a` 与 `S3b` 文件边界完全零冲突，可直接双 worktree 并行开干**：

```mermaid
flowchart LR
  S3a["S3a: 运行时异步多队列 + 自描述多卡底座 (HDS1 v3 + HCG1 + State::fences[64])"]
  S3b["S3b: 多卡 V100 TOML + B1-B3 原生 MLIR DSL 适配与 Stage 1 闭环"]
  S3c["S3c: Stage 2 单机多卡 + 异步三队列编译器 (Limb+Digit 切分 + Slab 双槽预取)"]
  S3d["S3d: M2 (2x/3x V100 p2p/staged) + B1-B3 单轨 GPU HVM1 双机黄金验收"]
  S3e["S3e: 退休 runtime_bridge.py + 防回流守卫 + 验收矩阵收官"]

  S3a --> S3c
  S3b --> S3d
  S3c --> S3d
  S3d --> S3e
```

### 切片 S3a：运行时异步多队列 + 自描述多卡底座（`runtime/`）
- **改动文件**：
  - `runtime/include/hefra_rt/{bundle.h,runtime.h,hal.h}`
  - `runtime/src/{bundle.cpp,c_api.cpp}`
  - `runtime/CMakeLists.txt`
  - `runtime/tests/test_session_multi_gpu.cpp`（新建；同时支持 CPU-sim 多 rank 测试与 CUDA 多卡/单卡异步三队列测试）
  - `docs/roadmap/v0/04-runtime-spec.md`
- **验收门禁**：
  - `qdai`（A800 `sm_80`）：`runtime/` CUDA CTest **9/9 PASS**（含单卡 Queue-0 计算 ∥ Queue-1 参数装载重叠实证、`HDS1` v3 静态常量内嵌、`nccl` 拒载）+ CPU CTest **7/7 PASS**（含 CPU-sim 多 rank `HCG1`）+ 零 CUDA `DT_NEEDED`；
  - `188Server`（3×V100 `sm_70`, `CUDA_VISIBLE_DEVICES=1,2,3`）：`runtime/` CUDA CTest **9/9 PASS**（实机跑通 3 卡自描述 `HDS1` v3 + `HCG1` `BROADCAST`/`ALL_GATHER`/`ALL_REDUCE_MOD` 的 `p2p` 与 `host_staged` 双传输后端，`collective_count=0`，`live_allocations == 0`）。

### 切片 S3b：多卡 V100 拓扑 + B1–B3 原生 MLIR DSL 适配（可与 `S3a` 并行）
- **改动文件**：
  - 新增 `targets/{2x_v100_pcie,2x_v100_pcie_staged,3x_v100_pcie,3x_v100_pcie_staged}.toml`；
  - 新增 `benchmarks/_native_dsl_engine.py`（实现 `FheEngine` 协议，支持紧凑只读权重打包，把 B1 / B2 / B3 7 个分段直接追踪为真实 `hefra._mlir` `@fhe_func`）；
  - （如需小幅增强 `fhe.const_raw` 支持 `(path, offset, shape)` 或打包权重引用，仅作最小后向兼容扩展，不破 Stage 1 契约）；
  - 新增 `tests/test_benchmarks_stage1_native.py`（验证 B1、B2、B3 全部 7 分段在 small 与 full $N=32768$ 下产出真 `.mlirbc` 并过 Gate 1A/1B，且 small 夹具在 CPU M0 上与明文参考一致）。
- **验收门禁**：`qdai` 上 `tests/test_benchmarks_stage1_native.py` 全绿；既有 Stage 1 / M0 / M1 测试零回归。

### 切片 S3c：原生 MLIR Stage 2 单机多卡 + 异步三队列编译器
- **改动文件**：
  - 新增 `python-core/stage2/_native_multigpu.py`；
  - 扩展 `python-core/stage2/{native.py,_native_hw.py,_native_cuda_kernels.py,_native_params.py,_native_stream.py,_native_vm.py,_native_emit.py,_native_runtime.py,_inspect.py}` 与 `python-core/cli.py`；
  - 新增 `tests/test_stage2_multigpu.py`。
- **核心能力**：
  - 单卡与多卡统一发射 `HDS1` v3（静态常量内嵌 + `hal.dispatch_range_async`）+ 双槽 Queue-1 异步预取 + Packed Plaintext Slabs；
  - 多卡 Limb 循环 + Digit 轮询切分 + `HCG1` 集合通信 + per-rank EVK 分片 + `run_multigpu_bundle`；
  - 同时兼容 `aot-cuda`（双 `EXEC_META` NVPTX 融合）与 `default`（静态库合法拆解）。
- **验收门禁**：`qdai`（A800 单卡异步重叠 + 离线生成 2×/3×V100 `p2p`/`staged` `.hefra` 静态结构校验）与 `188Server`（2×/3×V100 实跑对拍）全绿。

### 切片 S3d：M2 多卡 + B1–B3 单轨 GPU HVM1 真机黄金验收
- **改动文件**：
  - 升级 `benchmarks/{bsgs_conv_block,resnet20_stage,resnet20_staged}/run.py` 走单轨原生 MLIR → Stage 1 → Stage 2 `.hefra` → C++ HVM1 执行（支持离线导出/独立执行模式）；
  - 新增 `tests/test_m2_multigpu_golden.py`（含纯标准库 `--export-multigpu` / `--verify-exported` 用于离线 `188Server` 2×/3×V100 验收）。
- **双机黄金验收清单**：
  - **`qdai`（A800 `sm_80`）**：B1（`u64`/`u32`）、B2（`u64`/`u32`）、B3 完整 20 层 ResNet-20（7 段 `.hefra`，`u64`/`u32`）全部经单轨 HVM1 实跑达标（同时测试 `aot-cuda` 双 `EXEC_META` 与 `default`）+ Queue-0/Queue-1 异步重叠实测验证 + CPU Wheel `--verify` 全绿；
  - **`188Server`（2×/3×V100 `sm_70`, `CUDA_VISIBLE_DEVICES=1,2,3`）**：
    - `M2-01`：2×V100 & 3×V100 × `p2p` & `host_staged` × `u64` & `u32` 跨卡双素数同密文 KeySwitch 逐位一致 CPU & Oracle；
    - B1（1×/2×/3×V100 `p2p`/`staged`）、B2（1×/2×V100 `p2p`/`staged`）、B3 完整 20 层 ResNet-20（2×V100 `p2p`/`staged`）全部经纯系统 `python3 -IS` + 独立 CUDA `libhefra_runtime.so` 单轨 HVM1 实跑达标；
    - 报告实测稳态时延、峰值显存、H2D/D2H/P2P 字节数与对比 P03 `runtime_bridge.py` 的加速收益！

### 切片 S3e：退休 `runtime_bridge.py` + 验收矩阵收官（删除前请确认）
- 删除 `python-core/runtime_bridge.py` 与旧 `tests/test_m1_m2_gpu_runtime.py`；
- 在 `tests/test_v0_invariants.py` 增加 `runtime_bridge` 防回流守卫；
- 更新 [acceptance_matrix.md](./acceptance_matrix.md)（`M2-01`、`B1`、`B2`、`B3` 全三栏转 **PASS**）、[README.md](../../../../README.md) 与本计划状态为 `COMPLETED`。

---

## 四、S3 完成后验收矩阵预期跃迁

| 验收 ID | 当前单轨发布路径状态 | S3 完成后预期 |
| :--- | :--- | :--- |
| `M2-01`（多卡同密文非对角 EVK KeySwitch + 异步三队列重叠 + 自描述 HVM1） | PENDING | **PASS**（2×/3×V100 `p2p` & `host_staged` × `u64`/`u32` 逐位一致） |
| **B1**（`bsgs_conv_block`, $N=32768$, depth 4） | PENDING | **PASS**（A800 + 1×/2×/3×V100 单轨 HVM1） |
| **B2**（`resnet20_stage`, $N=32768$, depth 12） | PENDING | **PASS**（A800 + 1×/2×V100 单轨 HVM1） |
| **B3**（`resnet20_staged`, 20 层 ResNet-20, P02） | PENDING | **PASS**（A800 + 2×V100 单轨 HVM1，7 段编译态 `.hefra`） |
| `M2-02` (NCCL) / `PKG-01` (`manylinux_2_28`) | DEFERRED / PENDING | 保持显式边界（NCCL 按 P01 延期；`PKG-01` 进容器发包前收口） |

---

## 五、主要风险与规避措施

1. **B3 `stage3b` 的编译耗时与内存占用（472 rot + 4,592 pt）**：
   - **规避**：`S3b` 在 Stage 1 层将段内明文打包为单一/少量权重 blob，避免 4,592 次磁盘小文件 I/O；`S3c` 用 Packed Plaintext Slabs 将 4,592 个明文折叠为 ~10–20 个 `PARAM_INDEX` 条目，并确保 Stage 2 活跃期打包 `pack()` 与 `HDS1` v3 生成均为 $O(V \log V)$，不出现 $O(V^2)$ 扫描（在 `S3c` 实测 `B3 stage3b` 离线编译时间应控制在秒级/十秒级）。
2. **`HefraChannel` 与 Queue 0 / Queue 1 异步交互的安全性**：
   - **规避**：`hal.collective_async(group_id, wait_f, sig_f)` 严格只等待 `fences[wait_f]`（覆盖该 collective 读写操作数的全部上游计算），不全局 `drain()` 正在运行的 Queue-1 预取流；并且 `HefraChannel` 内部自带 `in_flight` 故障隔离与 `cudaStreamSynchronize` 保护，绝不出现悬空 DMA 或跨流竞争。
3. **`188Server` 离线无 LLVM 环境的多卡验收**：
   - **规避**：继续沿用 S2d 已被验证极好用的跨主机模式——在 `qdai`（64 核 + CUDA 11.8 + LLVM 23 `aot-cuda`）离线编译全套 `sm_70` 2×/3×V100 `.hefra` 与 `ParamStore`，打包传至离线 `188Server`（`CUDA_VISIBLE_DEVICES=1,2,3`），由纯系统 `/usr/bin/python3 -IS` + 独立 CUDA `libhefra_runtime.so` 真机验收。
