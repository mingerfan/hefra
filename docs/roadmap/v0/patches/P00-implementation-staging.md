# P00. 实施分期：v0-alpha 执行路径与 Benchmark 阶梯

## 动机

v0 蓝图（M0/M1/M2）是完整的发布门禁，覆盖 6 层 Dialect、两套 C ABI、15 个 Pass、VM 字节码与多卡 Runtime。若严格按层水平铺开（先写完全部 Dialect，再写全部 Pass，最后 Runtime），在很长时间内无法跑通任何一条真实密文，Bug 也无法定位。因此落地按**垂直切片**推进，并引入一个中间执行形态 **v0-alpha**，先让密码学正确性与多卡执行在真实硬件上闭环，再逐步把执行路径替换为蓝图中的完整 `flow → stream → hal → vm`。

## 修订内容

### 1. 独立数学真值（Oracle）先行

- `tests/oracle/`：纯 Python 任意精度整数实现的 CKKS/RNS 参考（NTT/INTT、居中 CRT、`rescale_last`/`rescale_basis`、`mod_up`/`mod_down`、Hybrid KeySwitch、自同构、编码/解码、加/解密）。与编译器、Runtime **零共享代码**。
- Oracle 自身用小 N 的朴素 O(N²) 负循环卷积交叉校验。所有 C++/CUDA 核与编译产物以 Oracle 为逐系数 bit-exact 基准。

### 2. RNS 核心算子库（`runtime/`，L0）

- 手写 CPU 参考核 + CUDA 核（NTT/INTT、逐元素模算术、BaseConv、`mod_up`/`mod_down`、KeySwitch 内积、自同构、`rescale_last`），对应蓝图 03 §3.1 中“重算子优先绑定 `flow.extern_kernel` 预编译核”的那一层。
- 先支持 `canonical_u64_le`（64-bit 单素数目录，素数 < 2^60）；`u32` 路线 B 在其后补齐。
- CUDA 目标：`sm_70`（V100）与 `sm_80`（A800），离线编译，精确 SM 匹配。

### 3. v0-alpha 执行路径（过渡态，最终由完整 Stage 2 取代）

```text
Python DSL → fhe（MLIR，自有 Dialect） → Pass 1.1/1.2/Gate 1A → convert-fhe-to-rns → model.s1/
model.s1/ → Gate 1B → RNS 执行器（按 rns.* op 顺序调度 runtime/ 核；CPU / 单 GPU / 多 GPU）
```

- **Stage 1 严格按蓝图实现**（`fhe`/`rns` Dialect、Scale 规划、Gate 1A/1B、`model.s1/` 落盘），这是 v0 的密码学契约核心，不做简化。
- **RNS 执行器**是蓝图 W1 “RNS IR 解释器”的升级版：直接从 `model.s1/` 读 `rns.*` 程序并调度 `runtime/` 核。多卡下按 Limb 切分 + Digit KeySwitch 执行，通信走 P01 定义的通道后端。它是正式 Stage 2（`flow/stream/hal/vm` + AOT Bundle）落地前的**可验证执行基线**，之后 Stage 2 的每一层都必须与它逐系数一致。
- 执行器不得引入任何蓝图之外的密码学语义；它只是 Stage 2 的一个朴素实现。

### 4. Benchmark 阶梯（全部在 `benchmarks/` 下，按 AGENTS.md L2 隔离）

| 阶梯 | 位置 | 内容 | 验收 |
| :--- | :--- | :--- | :--- |
| B0 | `tests/` | 玩具参数单算子、`x⁴+x`、`reinterpret_scale`、三态分析等 | 与 Oracle 逐系数一致 |
| B1 | `benchmarks/bsgs_conv_block/` | N=2^15~2^16，BSGS 卷积/线性 + 多项式激活 + 残差 | CPU/单卡/多卡与 Oracle 或 CPU 基线一致 |
| B2 | `benchmarks/resnet20_stage/` | ResNet-20 的 1~2 个真实 BasicBlock（纯 Leveled） | 与明文 PyTorch/NumPy 参考精度对拍 |
| B3 | `benchmarks/resnet20_staged/` | 完整 ResNet-20，按段 Leveled，段间测试态刷新（见 P02） | 单卡与 4×V100 均跑通并与明文参考对拍 |
| B4 | `benchmarks/resnet20_full/` | 接入 `fhe.bootstrap` 的完整非交互 ResNet-20（v0 之后） | — |

### 5. 不变的红线

- `!rns.poly` 3 字段、`scale_bits` 比特级精确、Gate 1A 硬规则、`mod_drop` 真子集、`all_reduce_mod` 溢出证明、Stage 1 零硬件信息——全部照原文执行。
- 禁止静默降级：多卡失败不退单卡、SM 不匹配不 JIT、Scale 不放宽。

## 影响条款

- README「v0 内部三步验收门禁」：M0/M1/M2 的完整门禁不变；本 patch 只规定到达门禁前的中间里程碑与执行基线。
- 05-spec §六：B3 跑通不等价于 M2 发布门禁；M2 仍要求完整 Stage 2 与全部验收条目。
