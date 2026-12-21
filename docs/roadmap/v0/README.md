# Hefra v0 架构蓝图（单机多卡完备版）

本目录是 `hefra` **v0（单机多卡完备版）** 的定稿设计蓝图。全套文档经过两轮独立设计与交叉审查收敛，所有数学契约、并发安全、多卡通信和 `hefra/` 仓库构建细节均已闭环。

---

## 一句话看懂 Hefra v0 的交付边界

> **v0 是一个面向 CKKS/RNS 的离线 AOT 编译器与单机多卡运行时：必须能把同一条密文的一次 Hybrid KeySwitch 拆到至少两张真实 GPU 上完成跨卡归约、降基与后续计算（同时支持按 Limb 切分与按独立密文 Batch 并行），全链路与外部参考库解密对拍无误，并且天然兼容 `hefra/` 现有的 L0/L1/L2 多 Agent 扩展架构。**

### 核心选型一览
- **6 层最小 Dialect**：上层 `fhe → rns` 管密码学与精确模数链（完全硬件无关，提供免改 L0 底座的 `fhe.nonlinear` 与受契约黑盒 `fhe.custom_call` / `rns.opaque_call`；通过 `basis_at_level[]` 与统一 `rns.rescale_basis` 同时支持 **64-bit 单素数** 与 **GPU 32-bit 路线 B 双素数复合缩放**，并为 v1 的 **Cheddar 25–30 有理数重缩放** 留好干净契约；Stage 1 磁盘存紧凑 `raw` 权重而非 40×–60× 膨胀的完整 RNS 明文，可跨进程独立重载）；下层 `flow → stream → hal → vm` 管物理存储格式（`u32/u64`）、多卡切分、按明文选择编码路线（`offline_rns / coeff_gpu / online_gpu / auto`）、显存打包、异步双队列预取与执行；底层算子代码生成复用上游 MLIR，手写 CUDA 核可无缝挂接。
- **单机多卡（v0 必过真机验收）+ 多机 SPMD 预留**：机内支持 **Limb 切分、Digit KeySwitch、Batch 并行**，单进程多卡 NCCL 成组提交 + `NVLink P2P → PCIe P2P → pinned host staged` 三级显式路线；多机仅冻结 `domain / rank / collective` 语义与 `ChannelProvider` 内部接口（v1 启用）。
- **离线 AOT，两套极简 ABI**：部署端不跑 MLIR/LLVM/`ptxas`；ABI 严格只定义 **Dispatch ABI**（CPU / CUDA）和 **Host Function Call ABI**（VM 调内置 `@hal.*`/`@param.*` 与扩展 `@ext_*`/`@bench_*`，v0 仅同步宿主外调），其他一律不造。
- **克制防过度设计**：模块级 `CryptoContext` 锁定单一种标准算术规约（保持 `!rns.poly` 只有 3 个字段）；EVK 预取槽采用编译器静态显式 N 槽 Ring + 提交图判环（不用重型 Runtime 动态 LRU 状态机）；外部配置用 Python 3.12 标准库 `tomllib`（TOML），工件与清单沿用标准库 `json`（零新增外部依赖）。

---

## v0 内部三步验收门禁（全部属于 v0，M2 过线才算发布）

| 里程碑 | 核心验收标准 |
| :--- | :--- |
| **M0：CPU 黄金闭环** | Stage 1 跨进程落盘重载（删源码与源权重后独立加载紧凑 `raw_blobs/`）+ 无源码运行 CPU AOT 包；与独立大整数参考库逐系数对比并真实加解密验收（**同时覆盖 64-bit 单素数与路线 B 双素数目录**，含 `relin`、正负旋转、`x⁴+x` 跨深度合流、`reinterpret_scale` 零开销小差对齐与 25 步平方 `scale_bits` 定宽、双素数等价与底层多素数 headroom、非子集 `mod_drop` 拒编、有理数重缩放单测夹具、同 raw 多 scale 与动态入参不合并、`i64` 越界回退、三态数值分析、编码误差契约、同步外部 C++ 函数与 host-only Wheel）。 |
| **M1：单卡 GPU 闭环** | 严格 AOT CUBIN（+ 可选 `NVPTX` 生成逐元素核，**同时跑通 64-bit 与真实 `u32` 路线 B 双素数目录**）与 M0 CPU 按素数 ID 逐 limb 一致；验收 `offline_rns` / `coeff_gpu`（含路线 B 大权重回退）逐系数一致及 `online_gpu` `E_enc <= E_enc_allow` 契约、对齐/别名/`u32-u64` 格式/错 SM 拒绝、延迟 D2H 不早读、小事件池（含 `A→B→C` 持旧 Fence 不死锁与超 256 次提交）及注入错误无泄漏。 |
| **M2：单机多卡异步闭环** | **≥2 张真实 GPU**：强制同一密文走**非对角 EVK 项非零**的 Limb + Digit KeySwitch 跨卡归约（覆盖 64-bit 与 **`u32` 路线 B 双素数跨卡归属**、扩宽 `u64` 归约与 8-rank 溢出决策测试、非均匀 limb/尾 digit、紧槽预算、多 batch，并在同图内混用 `offline_rns` 与 `coeff_gpu`）并与 M0 逐系数一致；另强制实测一次 `host-staged` 路线与 NCCL 故障隔离。CPU 回退不抵扣多卡验收。 |

---

## 文档导航

每个方向分两篇：**`*-why.md`（说人话讲思路、取舍与踩过的坑）** 与 **`*-spec.md`（可直接开工落地的精确契约）**。

后续提案：[Runtime 统一异构执行队列与调度](../runtime-heterogeneous-execution.md)（CPU / CUDA 共用执行契约、NPU / FPGA 接入边界及设备级 Profiler；不改变下列 v0 规格）。

| 模块 | 上层设计思路（Why） | 具体细节规格（Spec） | 核心内容 |
| :--- | :--- | :--- | :--- |
| **1. Dialect 设计** | [01-dialect-why.md](./01-dialect-why.md) | [01-dialect-spec.md](./01-dialect-spec.md) | 6 层 Dialect、唯一 `CryptoContext`（含 `basis_at_level[]` 与并集安全表）、`fhe.nonlinear` 与 `fhe.custom_call`/`rns.opaque_call`、极简 3 字段 `!rns.poly`、统一 `rns.rescale_basis`、多卡分布属性与完整 Op 清单 |
| **2. ABI 设计** | [02-abi-why.md](./02-abi-why.md) | [02-abi-spec.md](./02-abi-spec.md) | 严格仅含 **Dispatch ABI**（CPU / CUDA，含 `block_dim`/`shared_mem`/`binding_format`/对齐/别名/SM 精确匹配）与 **Host Function Call ABI**（gather/commit 原子所有权 + `-fno-exceptions` 注册） |
| **3. 下降方法** | [03-lowering-why.md](./03-lowering-why.md) | [03-lowering-spec.md](./03-lowering-spec.md) | 确定性全 DAG `binary64` Scale 规划（支持 64-bit 单素数 + GPU 32-bit 路线 B 双素数、零开销 `reinterpret_scale` 与 `x⁴+x` 对齐）、Gate 1A 硬结构+三态数值分析与 Gate 1B、Stage 1 存紧凑 `raw`、单机多卡切分、`stream` 编码路线决策与显式 N 槽判环排程 |
| **4. Runtime 设计** | [04-runtime-why.md](./04-runtime-why.md) | [04-runtime-spec.md](./04-runtime-spec.md) | 6 个 HAL 对象、独占事件池本地向量时钟 `Fence`、单进程多卡 NCCL 成组提交、`@raw/@coeff/@pt/@evk` 多 Span 异步加载、64B Header/TOC 离线 Bundle 与启动体检 |
| **5. 编译系统设计** | [05-compiler-system-why.md](./05-compiler-system-why.md) | [05-compiler-system-spec.md](./05-compiler-system-spec.md) | L0/L1/L2 隔离、`aot-cpu`/`aot-cuda` LLVM 构建树分离、完整扩展能力位升级、TOML 硬件配置与校验、L0 硬件查询 API、Python DSL/Pass 与完备缓存键 |
