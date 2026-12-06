# 03. 朴素下降方法详细规格（Spec）

本文档定义 Hefra v0（单机多卡完备版）端到端下降管线的精确 Pass 顺序、数学规划规则、双门禁条件、单机多卡切分与显式 N 槽无环排程算法。

---

## 一、全链路 Pass 管线总览

```text
════════════════════ Stage 1（硬件无关，输出可独立落盘重载）════════════════════
  Pass 1.1  fhe-expand-and-inline       展开受审定非线性/多项式 + 内联纯 fhe.region
  Pass 1.2  fhe-level-and-scale-plan    确定性全 DAG 有理数 Scale/Level 规划 + encode 克隆
  Gate 1A   verify-fhe-crypto-contract  【L0 门禁 1A】fhe 擦除前验 exact scale、幅值 headroom、总模数安全
  Pass 1.3  convert-fhe-to-rns          【L0 受信转换】fhe -> rns（精确中心 CRT、switch-first 旋转）
  Pass 1.4  rns-fold-const-encodes      离线编码 fhe.const_raw -> 内容寻址 @pt blobs + rns.pt_ref
  Emit 1.5  serialize-stage1-artifact   原子写出 program.rns.mlirbc + interface.json + pt blobs
  Gate 1B   verify-rns-artifact         【L0 门禁 1B】磁盘重载后验白名单、有序基、域、EVK/PT 契约

════════════════════ Stage 2（离线 AOT，单机多卡，外部 JSON 注入）══════════════
  Pass 2.1  hefra-inject-topology       校验并注入外部 target/topology/placement JSON
  Pass 2.2  rns-to-flow-and-shard       rns -> flow（挂接 Limb/Digit/Batch 分布布局与通信）
  Pass 2.3  flow-fuse-pointwise         【朴素融合】合并同卡同基连续逐元素多项式算子
  Pass 2.4  convert-flow-to-stream      值语义 -> 多卡多队列资源 + 显式 N 槽预取 + host_staged 展开
  Pass 2.5  stream-verify-and-pack      【关键安全门】最终提交图拓扑判环 + 每卡显存峰值校验 + 贪心 Arena
  Pass 2.6  convert-stream-to-hal       stream -> HAL 6 对象（带完整 grid/block/smem 与 NCCL 成组提交）
  Pass 2.7  convert-hal-to-vm           hal 宿主编排 + 宿主外调包装 -> 极简 2 槽 VM 字节码

════════════════════ 右侧分支：Native Codegen（命中 Kernel Cache）══════════════
  Branch A  codegen-cpu                 hal.executable(llvm-cpu) -> PIC object + 导出表链接
  Branch B  codegen-cuda                hal.executable(cuda-sm*) -> NVVM -> NVPTX -> 离线 ptxas CUBIN
  Branch C  link-extern-kernels         flow.extern_kernel -> 校验契约 sidecar 并打包预编译 CUBIN
```

---

## 二、Stage 1 精确规格（`fhe → rns` 与磁盘工件）

### 2.1 输入图范围（v0）
- 仅接受**静态 SSA DAG**（固定次数循环在前端静态展开；公开控制流；禁止加密条件分支）；
- 遇到未验证分解的 `fhe.bootstrap` 或未注册非线性近似 profile，直接拒编。

### 2.2 Pass 1.1：`fhe-expand-and-inline`
- `fhe.relu / gelu / exp / inv_sqrt` 查已审定近似 profile 表展开为 `fhe.poly_eval`（含固定区间变换与系数表）；
- `fhe.poly_eval` 按既定明文/密文乘法树展开（不凭估算深度，最终由真实展开图重新计深）；
- `fhe.region` 必须同时通过 `IsolatedFromAbove` + body 递归无副作用检查，随后内联替换 `fhe.yield`；v0 拒绝任何未定链的跨层 `bridge_to_rns`。

### 2.3 Pass 1.2：`fhe-level-and-scale-plan`（确定性全 DAG 有理数规划）
1. **输入参数与目录选择**：
   - 新建 `CryptoContext` 从审定参数目录中按实际深度选定有序素数链 $Q_{\max}, P$（所有素数 $< 2^{60}$，互异奇素数且 $m \equiv 1 \pmod{2N}$）；
   - 输入密文由 `interface.json` 固定输入 `level`、精确有理数 `scale` 和输入幅值上界 `max_abs_bound`（缺省取 profile 默认值）；绝不接受“运行时随便换一个任意 scale 密文硬跑”。
2. **精确有理数传播与 `encode` 克隆**：
   - 全程使用约分后的正有理数 `num/den` 追踪每条 SSA 边的实际 scale $s$；
   - `fhe.mul` / `fhe.square`：先对齐两输入 `level`（高者 drop），张量积 scale 为 $s_1 \cdot s_2$，基线紧接 `fhe.relin` + `fhe.rescale_next`，输出 scale 为 $s_1 s_2 / q_\ell$；
   - `fhe.mul_plain(%ct, encode(%raw))`（在层 $\ell$，密文**实际** scale 为 $s$，目标稳态 scale 为 $T$）：
     - 反解明文编码精确 scale：**$U = q_\ell \cdot T / s$**；乘后接 `fhe.rescale_next` 精确落到 $(\ell - 1, T)$；
     - `fhe.add_plain / sub_plain` 直接按密文实际 scale $s$ 编码；
     - 同一 `fhe.encode` 被不同 `(level, scale)` 消费者复用时，按 `(raw_hash, level, scale)` 自动克隆去重；外来已编码 PT 冲突则直接拒编。
3. **不同深度与同层合流修复（含 $x^4 + x$ 完备处理）**：
   - 设 `add / sub` 深支为 $(\ell_d, s_d)$、浅支为 $(\ell_s, s_s)$（$\ell_s > \ell_d$）：
     - 若 $s_s == s_d$：直接 `mod_drop` 浅支到 $\ell_d$；
     - 若 $s_s \ne s_d$：将浅支 `mod_drop` 到 **$\ell_d + 1$**，乘以按 $U = q_{\ell_d+1} \cdot (s_d / s_s)$ 编码的**数值 1 明文 `encode(1, U)`**，再 `rescale_next`，精确落到 $(\ell_d, s_d)$！
   - 若同层合流（$\ell_L == \ell_R$）且 $s_L \ne s_R$：
     - 若其中一支有未 drop 的 $\ell+1$ 上层前驱，退回该前驱做上述“乘编码 1 + rescale”；
     - 或若当前 $\ell > 0$ 且全图后继重算深度仍有余量，允许双方共消耗一层对齐；
     - 若已到底层 `ℓ = 0` 或无修复空间，**立即报 `UNSAT` 拒编**（严禁静默改 metadata 或做低精度小乘数 `upscale`）。
4. **重算与收敛**：按最终插入的对齐操作重算最大深度并复验参数链。

### 2.4 Gate 1A：`verify-fhe-crypto-contract`（在擦除 `fhe` 之前执行）
独立于 Planner 逐项硬验，任一失败即拒编并打印违规节点/边：
1. 每条 `add / sub / add_plain / sub_plain` 两侧 `ctx`、`keyset`、`level` 与约分后的精确有理数 `scale` 严格相等；
2. **稳态漂移带校验**：仅针对**已 Rescale 后处于稳态的密文边**检查 $|\log_2 s - b_{\text{base}}| \le \delta_{\text{band}}$（例如 $\pm 2\text{ bit}$），**不误拒**乘法后、Rescale 前合法的 $\sim 2 b_{\text{base}}$ 临时乘积；
3. **明文编码有效精度底线**：所有 `encode` 的 $U$ 满足 $\log_2 U \ge b_{\min}$（如 $\ge 25\text{ bit}$），杜绝低精度小乘数；
4. **输入幅值与底层 Headroom 检查**：结合 `interface.json` 中每个输入的 `max_abs_bound`（按加乘保守传播上界）与 profile 噪声余量，校验所有中间层、`mod_drop` 目标层及底层 $q_0$ 输出满足 centered headroom，防止如末层 `add(ct, ct)` 导致的静默模数回绕；
5. **总公开模数安全检查**：按 $\log_2(|Q_{\max}| \cdot |P|)$、$N$ 与 `security_profile` 核对 128-bit 安全表。

### 2.5 Pass 1.3 – 1.5 & Gate 1B（`rns` 转换、离线预编码与磁盘交接）
- **Pass 1.3 (`convert-fhe-to-rns`)**：L0 受信转换器，严格按 [01-dialect-spec.md](./01-dialect-spec.md) 的整数定义展开 `rescale_last`、`mod_up`、`key_switch_inner`、`mod_down`、`pt_unpack` 以及 **`switch-first` 旋转**（`s → σ_(g⁻¹)(s)` key 做 KS + 加 `c0` + 对两分量施 `σ_g`）。
- **Pass 1.4 (`rns-fold-const-encodes`)**：使用唯一可复现多精度/参考 encoder，把所有源为 `fhe.const_raw` 的 `rns.encode_ckks` 离线编码为内容寻址的 `@pt` 二进制文件，原地替换为 `rns.pt_ref`。
- **Emit 1.5 (`serialize-stage1-artifact`)**：原子写出自包含目录 `model.s1/`：
  - `program.rns.mlirbc`（仅允许 `builtin`、受限 `func`、`rns` 及静态张量/标量类型，**零 `fhe.*`、零 `flow.*`、零 raw 路径、零设备信息**）；
  - `interface.json`（含 `CryptoContext`、`context_id`、I/O 契约、`max_abs_bound`、必需 EVK 列表及方向、外部同步宿主编排声明）；
  - `pt_blobs/<sha256>.bin`。
- **Gate 1B (`verify-rns-artifact`)**：在 Stage 2 入口（从磁盘重载后）独立扫描全模块，核验方言白名单、有序 `#rns.basis`、`poly_mul` 必在 `ntt` 域、`rescale_last/mod_up/mod_down` 必在 `coeff` 域、`active_digit_ids` 无漏无重、EVK 方向与 `pt_ref` 摘要/字节长度全部匹配。

---

## 三、Stage 2 精确规格（单机多卡切分、N 槽判环与下降）

### 3.1 Pass 2.1 & 2.2：外部 JSON 注入 + 单机多卡切分（`rns → flow`）
- **配置注入**：仅接受标准库 `json` 解析并过 schema 校验的 `target.json`（含设备与拓扑）、`profile.json` 和可选 `placement.json`。
- **三种一等公民多卡放置（规则式默认放置器 + `placement.json` 覆盖）**：
  1. **按 Limb 切分**：把 $Q_\ell$ 划分为 $G$ 个互不相交的有序 `Q_slice` 分给 `@gpu0..@gpu_{G-1}`；
     - `poly_* / ntt / intt / automorphism / drop_limbs` 全本地零通信；
     - `rescale_last`：top-limb 所在卡执行 `intt(a_top)` → `flow.collective(broadcast)` 发送单 limb 居中系数 → 各卡本地完成 $(a_i - t) q_{\text{top}}^{-1} \bmod q_i$；
     - `mod_up` / `mod_down`：通过 `flow.collective(all_gather)`（或 P2P gather）收集活动 digit 的源 limb 或 $P$ 基 → 各卡本地对自有目标 limb 做精确基转换。
  2. **按 Digit 切分 Hybrid KeySwitch**：
     - 各卡负责指派的活动 digit 子集及对应 EVK 行（显著降低单卡 EVK 显存占用），本地算出 `(u0_r, u1_r)` partial（均按统一逻辑坐标 `(batch/ct, comp, target_limb, coeff)` 对齐；分到 0 个 digit 的卡发**同形零缓冲**，严禁跳过 collective！）；
     - 执行 **`flow.collective(all_reduce_mod)`**（或归约后本地切片 / 等长填充再裁切，不把变长切片直接喂给等长 `ReduceScatter`）：
       - 若满足编译期证明 $\sum_{r=0}^{G-1}(m - 1) \le 2^{64} - 1$（v0 `m < 2^60` 且单机 $G \le 16$ 天然成立），降为标准 `ncclAllReduce(ncclUint64, ncclSum)` + 紧跟本地 `rns.mod_reduce` kernel 恢复 canonical `[0, m)`；
       - 否则降为分块 `all_gather` + 本地模加。
     - 归约完成后再执行 `mod_down`！
  3. **按独立密文 / Batch 并行**：不同样本/独立分支按 `#hefra.device.affinity` 分配到不同卡，跨卡边插入 `flow.tensor.transfer`（按可用链接选 `p2p` 或显式 `host_staged`）。
- **EVK 多 Span 展开**：`rns.evk_ref` 依据每卡实际负责的 `(active_digits, local_Q_slice ∪ P)`，展开为包含 **Q 前缀 span + P 尾 span** 的 `flow.param.ref`（严禁单一前缀假设）。
- **重算子与外部核**：`ntt/intt/mod_up/mod_down/key_switch_inner/automorphism/rescale_last` 在 GPU 上优先绑定受契约校验的 `flow.extern_kernel`（预编译 CUBIN），在 CPU 上绑定参考核；外部 C++ 宿主函数由独立宿主编排声明降为同步 `flow.ext_call`。

### 3.2 Pass 2.3：`flow-fuse-pointwise`
- 合并同设备、同有序基、同 `domain` 的连续逐元素多项式算子（`poly_add/sub/neg/mul/madd` + `mod_reduce`）为单个 `flow.executable` + `flow.dispatch`，显式填满 `grid[3]`、`block[3]` 和 `dynamic_shared_bytes`（零值不作推断标记）。

### 3.3 Pass 2.4 & 2.5：双/三队列资源调度 + 显式静态 N 槽判环 + 显存预算（`flow → stream`）
1. **队列划分**：每卡分配 `0=compute`、`1=copy`、`2=comm`（可映射到独立流或串行流）。
2. **显式静态 N 槽 EVK 预取环**：
   - 编译器根据每卡显存预算为 `@evk` 分配固定 $K$ 个 `!stream.resource<slot>`；
   - 每个 `stream.param.load(%dst_slot, %await_tp)` 显式绑定目标槽，其 `%await_tp` 必须 `join` 上一轮读取该槽的**全部**计算/通信时间点；
   - 在合法前提下将 `stream.param.load` 提前 1~2 步发射到 copy 队列 `[1]`，与 compute 队列 `[0]` 重叠。
3. **最终提交图无环检查（杜绝槽死锁！）**：
   - 将所有队列 FIFO 边、`load → reader` 边、跨卡/跨队列依赖边、以及 `old_reader → slot_overwrite` 边合并成最终提交有向图，运行拓扑排序判环；
   - 若因单次 `key_switch_inner` 同时读取行数超过槽数出现环：自动扩大槽布局，或将 `key_switch_inner` 拆成按 digit 分块累加 canonical partial（最后统一 `mod_down`）；若仍超出每卡显存预算则直接拒编该 Plan！
4. **每卡硬显存峰值校验与贪心 Arena 打包**：
   - 按实际重叠生命周期计算每卡峰值：`external_io + persistent_tables + K_prefetch_slots + transient_arena + comm_buffers + workspace + safety_margin <= device_budget`（全机 pinned 池另算）；
   - `transient` 区间复用必须满足：**同队列 FIFO**，或跨队列存在显式 `happens-before` 依赖边（严禁仅凭线性 IR 位置复用跨队列区间！）；
   - `host_staged` 跨卡传输明确展开为 `D2H(src -> pinned_chunk) → chunk_ready → H2D(pinned_chunk -> dst) → chunk_free`。
5. **同步 `flow.ext_call` 展开**：在调用前强制插入必要分片 gather + D2H 拷贝 + `stream.timepoint.await`；返回的新 `HostView` 在后续异步 H2D 期间保持存活。

### 3.4 Pass 2.6 & 2.7（`stream → hal → vm`）与右侧 Native Codegen
- `stream.cmd.execute` → 一次性（one-shot）`hal.command_buffer` 录制与提交（显式传 `grid/block/smem`）；
- `stream.cmd.collective` → 单进程多卡成组调用 `hal.channel.collective_group`（按全局一致 `seq_id` 顺序）；
- `vm.rodata` 仅存轻量 `CryptoContext` 与素数种子；`vm.initializer` 按固定种子/原根派生并校验 NTT 与 BaseConv 常驻表。
- **右侧 Native Codegen**：
  - **CPU (`aot-cpu`)**：`linalg.generic` → `scf/vector/llvm` + 专用入口包装（把上游 `memref` 描述符适配为 [02-abi-spec.md](./02-abi-spec.md) 的 `HefraCpuKernelFn`），通过 LLVM `TargetMachine` 产 PIC `.o` 并离线链接成 `.so`（含导出表）；
  - **CUDA (`aot-cuda`)**：逐元素融合核（含 128 位宽乘模约减 helper）经 `linalg → gpu → nvvm → NVPTX` 产出 PTX，再由编译机锁定版 `ptxas` 离线编为目标精确 SM 的 `.cubin`；重算子直接校验并打包 `flow.extern_kernel` 的预编译 `.cubin`。
