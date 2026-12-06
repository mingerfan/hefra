# 01. Dialect 设计思路（Why）

这份文档不罗列琐碎的表结构，只用大白话讲清楚三个根本问题：
1. **为什么 Hefra 要划成这 6 层 Dialect（而不是 1 层、3 层，或者直接把 IREE 搬过来改）？**
2. **在 FHE 密码学和单机多卡系统工程交汇的地方，每个关键边界为什么必须这样画？**
3. **我们在“数学绝不出错”和“IR 绝不臃肿”之间，具体做了哪些克制的取舍？**

具体每一层的 Type、Attribute、Op 签名与参数清单，请看配套规格文档 [01-dialect-spec.md](./01-dialect-spec.md)。

---

## 一、核心痛点：FHE 编译器其实在同时解两道完全不同的题

如果你把一个全同态加密（以 CKKS/RNS 为主）程序从前端一路编到单机多卡 GPU / CPU 上跑，会发现整个过程里混杂着两类气质截然不同的问题：

1. **前半段是“密码学数学题”**：
   - ReLU / GELU / Exp 这类非线性函数没法直接同态计算，必须展开成受审定的多项式近似；
   - 密文做乘法后分量数会从 2 涨到 3、Scale 会翻倍、层级（level）会掉，必须配合重线性化（Relin）、精确中心舍入的重缩放（Rescale）、模数丢弃（ModDrop）来维持精确对齐；
   - 一条大模数要拆成几十个互异的 RNS 素数（如 CPU 常见的 40–60 位素数，或 GPU 偏好的 ~30 位双素数/复合链），每个素数对应一个多项式分量（limb），还要严格管好 Hybrid KeySwitch 的 digit 分组、旋转密钥方向（`switch-first` 还是 `auto-then-ks`）、以及并集总公开模数 $\log_2(|B_*||P|)$ 的安全预算。
   - **关键特点**：这半段里所有的对错都是纯粹的数论和数值分析问题，**和你有几张卡、卡是 4090 还是 H100、卡间是 NVLink 还是 PCIe 一毛钱关系都没有**。

2. **后半段是“硬核系统与多卡并行题”**：
   - 一份 CKKS 程序的中间密文和旋转评估密钥（`@evk`）动辄几十 GB，单张 GPU 显存根本装不下——既要把单条大密文按 Limb 或按 Digit 切到多张卡上算、靠单进程多卡 NCCL 做不溢出的跨卡归约，又要拿独立的 Copy 队列把下一阶段要用的 `@evk` 切片异步预取进有限的显存槽；
   - 连续的逐元素多项式算子如果不融合，光来回读写 HBM 就把带宽打废了；
   - 还要同时兼容 CPU 参考执行、单卡/多卡 CUDA 执行，以及未来多机 SPMD 扩展。
   - **关键特点**：这半段专心压榨显存、带宽和并发，**但严禁私自改坏前半段定好的任何一条密码学等价关系**。

**如果在同一个 Dialect 里把这两道题混在一起做，后果几乎必然是灾难**：
- 写显存打包、多卡分片和算子融合的人，整天要提心吊胆自己是不是把 CKKS 的 Scale 或中心舍入搞歪了；
- 写多项式展开和模数链规划的人，整天被 CUDA stream、多卡 rank 和显存偏移干扰；
- 最糟糕的是当多个 AI Agent 并行优化不同 Benchmark 时，上下文塞满八竿子打不着的语义，改一个内存布局不小心就把密码学正确性改坏了。

因此 Hefra 的第一条铁律就是：**刀法必须干脆——上下两半彻底切开，中间架两道硬门禁（Gate 1A + Gate 1B），Stage 1 产出硬件无关的磁盘工件，Stage 2 专心做多卡与硬件落地。**

---

## 二、为什么不直接把 IREE 的 Dialect 搬过来魔改？

IREE 的后端分层思想（`Flow → Stream → HAL → VM`）在工程上极其成熟，所以我们**借它的主干骨头，但坚决不搬它的整副躯体**：

1. **体量太大、耦合太深**：IREE 的后端跨了 7+ 个强耦合 Dialect（`Util / Flow / Stream / HAL / VM / LinalgExt / IREEGPU`），约 630 个 Op、13 万行代码，里面背着大量通用机器学习动态 shape、稀疏张量、移动端 Vulkan/Metal 驱动枚举等 FHE 根本用不上的历史包袱。
2. **LLVM 版本锁死冲突**：`hefra` 已经锁定在上游 LLVM/MLIR 23.1.6，强行 vendor IREE 源码会陷入永无止境的 LLVM API 升级冲突。
3. **底层假设正好反着来**：IREE 很多默认优化是为“权重相对较小、常驻显存”的常规神经网络设计的（比如看到 `transparent_access = true` 就直接把拷贝删掉走零拷贝）；放到 FHE 里，如果高频复用的 `@evk` 或密文被删掉拷贝去走 PCIe 直读，性能会直接雪崩。而且 IREE 没有原生 RNS 有序基、按 `(digit, comp)` 保留尾部 $P$ 基切片以及 RNS 模加归约语义。

所以最划算、最可控的路线是：**自己写极简的 6 层 Dialect（总计不到 85 个核心 Op），上层贴合 CKKS/RNS 数学本质，下层吸收 IREE 最精华的 4 层调度骨架，底层计算代码生成直接复用上游 MLIR，不重复造轮子。**

---

## 三、6 层 Dialect 的全景分工（为什么正好是这 6 个）

```text
  ┌──────────────────────────────────────────────────────────────────────┐
  │  Stage 1：纯密码学世界（完全硬件无关，可独立落盘重载，换卡换拓扑不重跑）│
  │                                                                      │
  │  [1] fhe    槽位密文语义：加乘旋转、受审定非线性、显式编码、纯数学黑盒 │
  │       │     ──► Gate 1A（fhe 擦除前）：硬验 f64 Scale/结构/安全 + 三态轻量数值分析
  │       ▼                                                              │
  │  [2] rns    具体模数链与精确整数 CRT：有序基、NTT/Coeff、多 Digit KS、 │
  │             紧凑 raw 权重引用 + 带精确 basis/scale 的 encode、显式 %evk│
  │             ──► Gate 1B（磁盘重载后）：验白名单、有序基、域、EVK/raw契约│
  └──────────────────────────────────┬───────────────────────────────────┘
                                     │
  ┌──────────────────────────────────┴───────────────────────────────────┐
  │  Stage 2：硬件与单机多卡执行世界（离线 AOT，从外部 TOML 注入硬件/拓扑）│
  │                                                                      │
  │  [3] flow   值语义图划分：算子融合、多卡 Limb/Digit/Batch 切分与通信、 │
  │             逻辑 flow.encode_plain、Dispatch(grid/block/smem)、外部核  │
  │       ▼                                                              │
  │  [4] stream 显式资源与异步时间点：多卡队列、按明文选编码路线(offline / │
  │             coeff_gpu / online_gpu)、显式静态 N 槽预取、判环与 Arena   │
  │       ▼                                                              │
  │  [5] hal    硬件抽象接口：6 个轻量对象（Device/Buffer/Executable/     │
  │             CommandBuffer/Fence/Channel）与命令缓冲录制                │
  │       ▼                                                              │
  │  [6] vm     极简 2 槽主控虚拟机（i64 + ref）：只跑控制流与外部调用胶水 │
  └──────────────────────────────────────────────────────────────────────┘
            │
            └── 并行分支（Native Codegen）：
                每个 Dispatch 内部复用上游 MLIR
                (linalg / scf / memref / vector / gpu / nvvm / llvm)
                手写高速 CUDA 重核通过 flow.extern_kernel 零胶水挂接
```

下面逐个拆解最容易引发争论的 **8 个核心架构决策**，讲清楚每个选择背后的真实考量。

---

### 决策 1：为什么暂时不做 `he_tensor`（自动 Layout / Packing 层）？

像 HEIR 那样在 `fhe` 上面再加一层 `tensor` 自动打包（自动搜索矩阵怎么按对角线、行主序或 BSGS 塞进 CKKS 槽位）确实很有学术价值，但**自动 Layout 优化的搜索空间是指数级的，而且极易和下层规模参数强耦合**，第一版一头扎进去，很容易把整个项目拖死在前端，连一条多卡 GPU 密文都跑不出来。

v0 务实地从 **槽位级密文（`fhe`）** 起步：
- 前端或用户脚本已经确定了数据怎么放进物理槽位；
- `fhe` 提供统一的非线性原语 `fhe.nonlinear`（Python DSL 保留 `fhe.relu / gelu / exp / inv_sqrt` 等顺手写法，新增 `silu / sigmoid / tanh / sign` 无需改 L0 Dialect）、多项式求值 `fhe.poly_eval` 与显式明文编码 `fhe.encode`，足够表达真实 FHE 推理与科学计算；
- 未来真要做自动 Layout 优化，完全可以在 `fhe` 上方无痛叠加一层 `he_tensor`，不会动摇下面任何一层。

---

### 决策 2：为什么 `!rns.poly` 必须带“有序基 `basis_id`”，但又克制地只留 3 个字段？

这里我们在两轮深审里做过一次非常经典的“**守底线 + 砍过度防御**”权衡：

- **绝对不能省的两个字段**：
  1. 早期草稿只写了 `limbs = 12`，这是个隐蔽的致命坑——**同样是 12 个 limb，它到底是 $Q_{11}$、是某个 digit 子集、还是 $Q_8 \| P_3$？** 多卡按 limb 切分时，卡 0 拿 `[q0..q5]`、卡 1 拿 `[q6..q11]`，如果类型里只记个数 `6`，跨卡归约把 `q0` 和 `q6` 加到一起都查不出来！所以必须换成 **`basis_id`（有序素数 ID 向量）**。
  2. **`domain = ntt | coeff`** 绝不能省：逐点乘法 `rns.poly_mul` 只有在 `ntt` 域才是环上的多项式乘法，在 `coeff` 域做逐点乘在数学上完全是错的；而 `rescale_last / mod_up / mod_down` 的居中 CRT 舍入则必须在 `coeff` 域定义。
- **果断砍掉的过度防御**：
  - 有人会提议把 `ntt_layout_id`（自然序 vs bit-reversed）、`residue_encoding`（普通域 vs Montgomery 域）、`lazy_range = k` 甚至物理存储字宽 `u32/u64` 全塞进每个 `!rns.poly` 类型，变成 7~8 个正交属性。
  - 如果真这么干，v0 里所有 `rns` Pass 都会被各种 `normal↔mont`、`u32↔u64`、`range=2→1` 转换胶水淹没，AI Agent 写一个 Pass 动不动就撞类型组合爆炸。
  - **更聪明的做法**：把每素数的 $2N$ 次本原单位根 $\psi_m$、bit-reversed NTT 排列序和算子边界的规范余数 `[0, m)`（即 `range = 1`）**全部锁定在模块级 `#hefra.crypto_context` 里**；而**物理存储位宽（`u32` 还是 `u64`）纯粹交给 Stage 2 的硬件表示层决定**（同一套 30-bit 素数链，CPU 可用 `u64` 算真值，GPU 可用 `u32` 跑加速，数学上 100% 等价！）。这样 `!rns.poly` 永远只有极其清爽的 **3 个字段：`(ctx, basis_id, domain)`**——零数学歧义，写 Pass 极其顺手！

---

### 决策 2.5：为什么不把“1 个逻辑层 = 1 个素数”写死？（同时兼容 64-bit、GPU 32-bit 路线 B 与未来的 Cheddar 25–30）

如果按传统 CPU 库习惯，把 `level = ℓ` 死绑成“前 $\ell+1$ 个 60-bit 素数”、每次 Rescale 固定丢 1 个素数，一上 GPU 立刻就会被卡死：
- GPU 天生擅长 32-bit 原生整数算力（`IMAD` 吞吐高、Shared Memory 装得下 2× 系数），用 ~30-bit 素数收益巨大；
- 但单个 30-bit 素数装不下 40~58 bit 的 CKKS 精度，所以 GPU 工程上主要走两条路：
  1. **路线 B（双 30-bit 素数复合缩放，v0 一等支持）**：每次逻辑 Rescale 丢掉**一对** ~27–30 bit 素数（乘积约 54–58 bit），底层 `level = 0` 也允许留 **2~3 个素数**给明文整数位留足空间（2 个 30-bit 素数不到 60 bit，58-bit Scale 下连数字 `2` 都装不下！）；
  2. **Cheddar 25–30 素数系统（有理数重缩放，v0 留契约、v1 执行）**：为了配出 35/40/45 bit Scale，每次重缩放会**丢掉几个素数、同时换进来几个素数**（比如丢 3 个 30-bit、换进 2 个 25-bit，净除 40 bit），且循环里还会把主素数加回来。
- **极简的统一解法（零多余 Dialect）**：
  - 在 `CryptoContext` 里放一张有限表 `basis_at_level[]`，明确“每个逻辑层对应哪几个素数”，不再假设第 $\ell$ 层就是前 $\ell+1$ 个素数；
  - `fhe.mod_drop` 只有在目标层素数全都在当前层里时才合法；
  - `rns` 层用一个统一原语 `rns.rescale_basis(src -> dst)` 同时涵盖单素数、双素数尾删和未来的“丢一组+换进一组”有理数重缩放（单素数 `rns.rescale_last` 保留为特例）；
  - EVK 建在全部层级的素数**并集**上（安全位数也按这个并集算），靠我们已有的 CRT 幂等元格式和多 Span 加载，天然无需为非嵌套基重写底层通信与预取！

---

### 决策 3：为什么改名 `ncomp`、旋转定死 `switch-first`、`key_slice` 必须改多 Span？

这三个全是 FHE 工程里一不留神就让人调一周解密垃圾的“隐形雷区”：

1. **密文分量数改叫 `ncomp`（不用 `degree`）**：在多处文献里 `degree` 既指多项式次数 $N$ 又指关于私钥 $s$ 的次数，写 `degree = 2`（实际是 1 次多项式、2 个分量 `(c0, c1)`）非常容易误导开发者。直接叫 `ncomp = 2 / 3`，谁看都零误解。
2. **旋转方向只锁死唯一一种：`switch-first`**：
   - 旋转密文有两条路：`auto-then-ks`（先对 `(c0, c1)` 做自同构 $\sigma_g$，再用 $\sigma_g(s) \to s$ 的 key 做 KeySwitch）和 **`switch-first`**（先用 $s \to \sigma_{g^{-1}}(s)$ 的 key 对 `c1` 做 KeySwitch、加回 `c0`，再一起做 $\sigma_g$）。
   - 两者的密钥**方向相反、绝不能混用**！v0 直接锁死 **`switch-first`**，不仅杜绝混用，还有一个白捡的大红利：**同一条密文要做 10 次不同步长旋转时，可以天然复用原 `c1` 的那一次 digit 分解**，未来上 Hoisted Rotations / BSGS 连密钥格式都不用改！
3. **`key_slice` 绝不是简单的“读文件前 N 字节”**：
   - Hybrid KeySwitch 的外部评估密钥通常按 `[digit][comp][B_* || P][N]` 存放。当密文降到低层基 $B$ 时，确实不需要未激活的高位工作素数了，但**末尾那段辅助素数 $P$ 依然是必须的**（而在未来的非嵌套基里，存活的工作素数本身也可能不连续）！
   - 如果偷懒把 `key_slice` 当成一个连续字节前缀 `[0, sliced_bytes]`，丢掉的就是末尾的 $P$ 基，算出来的密文必废！所以在 `rns` 里明确把 EVK 绑定到满足任意子集投影恒等式的 CRT 幂等元格式，到 `flow`/`stream` 按活动坐标 `(digit_id, target_prime_id, comp)` 生成多 Span 列表并合并连续段（传统前缀层自然合并成“Q 前缀 + P 尾”两段），既不浪费一字节带宽，又 100% 数学正确。

---

### 决策 4：为什么不单开一个 Key Dialect？

评估密钥（Relin / Rotation / Conj Key）体量巨大、调度敏感，但这并不意味着要单开一个 Dialect：
- 在 `fhe` 层，算子只需要表达逻辑意图（`fhe.rotate %ct {step = 4}`），根本不该操心物理密钥文件；
- 到了 `rns` 层，密钥就是一个带明确 `(ctx, keyset, kind, dir, active_digits, basis)` 类型的普通 SSA 值 `%evk`，由 `rns.evk_ref` 声明并喂给 `rns.key_switch_inner`；
- 到了 `flow`/`stream` 层，它自然变成带多 Span 的 `flow.param.ref` 和挂在 Copy 队列上的显式槽预取 `stream.param.load`。整个链路没有半点冗余层。

---

### 决策 5：为什么把 `fhe.nonlinear` 和 `fhe.custom_call` 分成两个扩展口，既方便 Agent 快速迭代、又不破坏正确性边界？

在多 Agent 并行研究里，最常见两类扩展需求：一类是“想换/加一种非线性近似（比如 `silu / sign / sigmoid`）”，另一类是“想先自己手写一个 FHE 算法黑盒（直出 RNS 甚至直通手写核）跑出效果，以后再慢慢解耦回标准 RNS”。如果不管三七二十一放开任意黑盒，整套编译器立刻漏成筛子；如果一刀切全禁，Agent 又改不动。我们的解法是**按“规划前 vs 规划后”劈成两个职责截然不同的扩展口**：

1. **规划前展开——`fhe.nonlinear`（只留这 1 个通用非线性 Op）**：
   - 不再在 L0 里硬编码 `fhe.relu / gelu / exp / inv_sqrt`（全降成 Python DSL 语法糖）。L1/L2 Agent 只要注册不可变配方（允许展开成多段 `poly_eval` + 普通 FHE 加乘，比如复合 ReLU 或牛顿迭代 `inv_sqrt`），Pass 1.1 就全部展开成标准 `fhe` 图，并把区间和近似误差记录挂给 Gate 1A 检查——**完全不用改 L0 Dialect**！
2. **规划后落地——`fhe.custom_call`（契约先行、路线 A/B 任选、后期零改上层解耦）**：
   - **依然禁止无契约的 `bridge_to_rns`**：在素数链和 Scale 还没定之前随便塞个任意 cast，外面的规划器根本没法替下游排计划。
   - **正确做法是把“语义契约”和“底层实现”拆开**：Agent 用 `fhe.custom_call @my_op(%x, ...)` 调用黑盒，在规划前白纸黑字报备清外部接口（吃吐几条密文、耗几层、输出 Scale 怎么按 `RN64` 算、要哪几把 EVK、有无误差证明——没证明就老实标 `Unknown`，刚好由三态分析告警放行）。
   - 等 Pass 1.2 把素数链和 `scale_bits` 定死之后，支持两条落地路线：
     - **路线 A（推荐终点）**：在 Pass 1.3 直接展开成标准 `rns.*` 子图，Stage 1 依然 100% 硬件无关，自动白嫖后面的算子融合与多卡切分；
     - **路线 B（研究态快速迭代）**：在 Stage 1 留一个冻结了全部具体基和 `scale_bits` 的逻辑占位符 **`rns.opaque_call`**（不含任何路径或 GPU 信息），到了 Stage 2 再链接成 Agent 手写的 CPU `.so` 或 CUDA `.cubin` 核（`flow.extern_kernel`）；等后期重构时，在同一个 `@my_op` 契约下补写路线 A 的纯 `rns.*` 实现并拿同一份密文对拍，**外面的 FHE 模型代码一个字都不用改！**
3. **`fhe.region`、`flow.ext_call` 和 `flow.extern_kernel` 依然各司其职**：
   - `fhe.region` 必须同时通过 `IsolatedFromAbove` + 递归无副作用校验，Stage 1 内联并过 Gate 1A 后消失；
   - `flow.ext_call` 只做宿主普通标量/张量的同步编排，绝不充当密文黑盒通道——**无论 CPU C++ 还是 CUDA，只要处理密文就一律走 `flow.extern_kernel`（Dispatch ABI）**，免费享受 `binding_format(u32/u64)`、对齐、别名和异步 Fence 保护；
   - 如果只是给**现有 RNS 已经能表达的算子**（如 NTT/KeySwitch）写超快 CUDA 核，压根不用在 `fhe` 层写 `custom_call`，直接走标准 `fhe → rns` 并在 Stage 2 替换该 RNS 子图即可。

---

### 决策 6：为什么 `flow` 和 `stream` 坚决不能合并，且 `flow` 原生携带多卡分布语义？

这是整个后端最重要的一道防呆护栏：
- **`flow` 是纯值语义（Value Semantics）**：输入是不可变张量，输出是新张量，**没有显存地址、没有原地覆盖、没有队列和时间点**。在这里做算子融合、做单机多卡的 **Limb 切分 / Digit KeySwitch / Batch 并行**，怎么重排都不会踩显存别名和异步竞态的雷。
  - 而且因为在 `flow` 上就给分布张量显式标出了 **`shard`（分片）、`replica`（副本）、`partial`（待归约部分和）** 与每个 rank 持有的有序逻辑下标，编译器在进入 `stream` 之前就能静态验证：Digit KeySwitch 产生的 `partial` 必须在 `mod_down` 之前过 `AllReduceMod`，不同 prime-id 的 limb 绝不会被糊涂地加到一起！
- **`stream` 是显式资源与时间语义（Resource + Timepoint Semantics）**：一切值都变成了带物理归属（属于哪张卡、哪块根分配、绝对偏移多少）的显存资源和显式时间点。在这里专心算每卡显存峰值、排双/三队列异步预取、做最终提交图拓扑判环防死锁。

用 MLIR 的类型系统把这两个世界硬切开，人类工程师和多个并行 AI Agent 各自写融合 Pass 和显存调度 Pass 时，彼此绝不会互相踩坏前提假设。

---

### 决策 7：为什么把硬件和拓扑 Attribute 放在 IR 里，却不算“写死在源码里”？

我们在 Stage 2 借鉴了 IREE HAL 的设备与拓扑 Attribute（`#hefra.device.target / topology / link / affinity`），但划清了三条红线：
1. **绝不污染 Stage 1 源 IR**：用户的 `fhe` 程序和 Stage 1 落盘的 `rns` 工件里**一个硬件/拓扑属性都没有**；这些属性是在 Stage 2 离线 AOT 编译时，从校验过的外部 TOML 配置通过注入 Pass 临时贴到中间 IR 上的。这么做只是为了让任意一步中间 IR 自包含、好 dump、好写单测。
2. **IR 里只存轻量合法性，不塞庞大实测曲线**：有向链路 `@gpu0 -> @gpu1` 里只放 `transport`（`nvlink / pcie / host_staged`）、`peer_access` 和 `profile_key`；真正的带宽/延迟分段曲线和核耗时表留在外部 `profile.toml` 里，换卡标定时不用动 IR 语法。
3. **避开 IREE 的零拷贝陷阱**：即使两张卡或 GPU↔CPU 硬件支持直访（`transparent_access` / `peer_access`），也只代表**合法**，绝不代表**应该删掉拷贝**——FHE 里高频复用的 `@evk` 和密文走 PCIe 直读性能会崩塌，所以基线默认保留显式拷贝与预取。

---

### 决策 8：为什么在 `rns` 层只存紧凑 `raw` 数据，把明文编码方式推迟到 `stream` 层决策？

这是一个在大模型权重（如几百 MB 到数 GB 的神经网络/LLM 权重）下**立刻决定生死**的架构取舍：
- **算一笔账就知道全量 RNS 预编码有多恐怖**：满实槽 `f64[N/2]` 的原始权重占 $4N$ 字节；而编码成完整 RNS/NTT 明文 `uint64_t[L, N]` 后占 $8NL$ 字节——**膨胀倍数高达 $2L$！在 20~30 层 limb 下直接膨胀 40×~60×**！100 MB 原始权重瞬间炸成 4~6 GB，既撑爆 Stage 1 磁盘工件，又把 PCIe H2D 带宽彻底打穿。
- **核心思路：冻结“算什么值”，延迟决定“怎么存、在哪儿编”**：
  1. 在 **`rns` 层（Stage 1）**：只用 `rns.raw_ref` 引用内容寻址的紧凑原始权重（同一份 raw 甚至能被多个不同 `(level, scale)` 的 `rns.encode_ckks` 复用，磁盘只存一份！），同时 `rns.encode_ckks` 已经把精确 `basis` 和比特级锁定的 `f64` `scale`（规范序列化为 16 字符 hex `scale_bits`）彻底焊死——数学语义一丝没少，磁盘体积却砍掉几十倍！
  2. 在 **`flow` 层**：保留一个极轻的纯值原语 `flow.encode_plain(%raw_ref) {basis, scale, dist_layout}`，跟着多卡 Limb 切分自动知道每张卡只负责哪段 `Q_slice`，绝不提前锁死物理表示；
  3. 在 **`stream` 层**：`stream` 是第一个同时看见**每卡真实 `Q_slice` 长度、PCIe 带宽、GPU 算力、显存/workspace 预算和槽复用情况**的层！由 `stream-plan-plain-encode` Pass 对每份明文独立决策走 `offline_rns`（纯静态离线）、`coeff_gpu`（离线做好精确 IFFT+舍入存紧凑 `i64[N]`、GPU 只跑 `mod_q+NTT`）还是 `online_gpu`（传 `raw` 上 GPU 完整现编），直接降成已有的 `stream.param.load` + `stream.cmd.dispatch`——**连新的 `stream.encode` Op 都不用加！**

---

## 四、小结

这 6 个 Dialect 就像一条职责绝对纯粹的流水线，每一层只懂一类事、刻意不懂其他事：
- `fhe`：懂 CKKS 算法、非线性近似与 `f64` Scale 对齐（含显式零开销 `reinterpret_scale`），不懂素数链实现，不懂硬件；
- `rns`：懂具体有序素数基、精确中心 CRT、紧凑 `raw_ref` 与 `%evk` 方向，不懂融合、多卡和物理编码路线；
- `flow`：懂融合、多卡 `shard/replica/partial` 切分、逻辑 `encode_plain` 与外部核挂接，不懂显存槽与异步流；
- `stream`：懂多卡队列、按明文选编码物化路线、显式 N 槽预取、提交图无环与每卡显存峰值，不懂 CUDA/NCCL API；
- `hal`：懂 6 个抽象硬件对象与单进程多卡成组提交，不懂底层驱动私有细节；
- `vm`：懂用最简 2 槽字节码把上述一切按顺序串起来跑。

具体每一层的 Type、Attribute 和全部 Op 定义，请看 [01-dialect-spec.md](./01-dialect-spec.md)。
