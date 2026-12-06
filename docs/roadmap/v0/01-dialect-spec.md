# 01. Dialect 详细规格（Spec）

本文档给出 Hefra v0（单机多卡完备版）全部 6 个核心 Dialect 及硬件/拓扑/分布 Attribute 的精确定义。

> **全篇约定**：以 $Q_\ell = [q_0, \dots, q_\ell]$ 表示有序工作素数基（`level = ℓ` 是最高存活素数下标，`ℓ = 0` 仍有 1 个素数 $q_0$ 但不能再 rescale），以 $P = [p_0, \dots, p_{k-1}]$ 表示有序辅助素数基，$|Q_\ell| = \prod_{i=0}^\ell q_i$，$|P| = \prod_{j=0}^{k-1} p_j$。

---

## 一、唯一数学上下文：`#hefra.crypto_context`

挂在模块顶层，是 Stage 1 与外部参考库互操作的唯一真值契约（`context_id = SHA256(规范化 JSON)`，不含 GPU 或租户信息）：

| 字段 | 规范定义 |
| :--- | :--- |
| `scheme` / `ring` | `CKKS`，环 $\mathbb{Z}[X]/(X^N+1)$，$N = 2^k$，物理满槽数 $S = N/2$ |
| `ordered_Q` / `ordered_P` | 互异奇素数有序列表，均满足 $m \equiv 1 \pmod{2N}$；**v0 基线要求所有素数 $m < 2^{60}$** |
| `digit_partition` | 最大基 $Q_{\max}$ 划分为有序 digit 块 $[D_0^{\max}, \dots, D_{d-1}^{\max}]$（尾部块可不满） |
| `ntt_convention` | 对每个素数 $m$ 固定 $2N$ 次本原单位根 $\psi_m$（满足 $\psi_m^N \equiv -1 \pmod m$）或确定性选根算法；正变换 $A_j = \sum_i a_i \psi_m^{(2j+1)i}$，逆变换含 $N^{-1}$；统一固定 bit-reversed 物理序 |
| `arith_convention` | **模块级固定单一种边界规约**：所有 RNS 算子输入与输出均为标准规范余数 `[0, m)`（即 `range = 1`）；核内可自由采用 128 位宽乘、Barrett 或 Montgomery 局部计算 |
| `slot_map` / `rotation_order` | 槽 $i$ 对应复根指数 $5^i \bmod 2N$；`rotate(+k)` 定义为 `out[i] = in[(i+k) mod S]`，$g = 5^k \bmod 2N$；**唯一固定 `switch-first`**（先 KS 后施 $\sigma_g$） |
| `encoder_convention` | 固定 raw 字节解释、复槽排列与共轭补全、逆 canonical embedding 归一化、正有限 IEEE 754 `binary64`（JSON/缓存键固定 16 字符小写十六进制 `scale_bits`，按精确 `binary64` 实值解释）缩放与舍入规则（nearest / ties-to-even）及编码器语义版本号；`offline_rns` 与 `coeff_gpu` 严格共用该参考规约，`online_gpu` 需声明显式舍入误差契约 |
| `ks_gadget` | CRT 幂等元 Hybrid Gadget：$b_j + a_j s_{\text{dst}} = |P| I_j s_{\text{src}} + e_j \pmod{|Q_{\max}||P|}$（仅此类满足低层投影恒等式的 EVK 允许切片） |
| `security_profile` | 秘密密钥分布、噪声标准差及审定 128-bit 安全参数表（按总公开模数 $\log_2(|Q_{\max}||P|)$ 校验） |
| `default_input_bound` | 默认输入槽幅值上界 $M_{\text{default}}$（可在 `interface.json` 中按单个输入覆盖） |

---

## 二、`fhe` Dialect（槽位级 FHE 语义层）

### 2.1 Types & Attributes

| 名称 | 形式示例 | 说明 |
| :--- | :--- | :--- |
| `!fhe.ct` | `!fhe.ct<ctx=@ctx0, keyset=@ks, level=12, ncomp=2, scale=1099511627776.0 : f64>` | CKKS 密文。`ncomp` 为多项式分量数（2 或 3）；`scale` 为**正有限 IEEE 754 `binary64`（`f64`，严格禁止 `±0.0 / <0 / NaN / Inf`；规范 JSON 与缓存键统一记为 16 字符小写十六进制 `scale_bits`，如 `2^40` 为 `"4270000000000000"`，规划前可待解，规划后全程按比特位精确相等校验）**；`keyset` 绑定唯一不可混用的密钥身份参数 |
| `!fhe.pt` | `!fhe.pt<ctx=@ctx0, level=12, scale=1099511627776.0 : f64>` | 已编码明文多项式（仅绑定 `ctx`，不绑私钥；`scale` 同为正有限 `f64`） |
| `#fhe.region_contract` | `{depth_cost = 3, scale_mode = "preserve"}` | 纯数学黑盒 `fhe.region` 的声明契约 |

### 2.2 核心 Ops

#### 基础算术与旋转
| Op | 签名（操作数 / 属性 → 返回值） | 说明 |
| :--- | :--- | :--- |
| `fhe.add` / `sub` | `(%lhs: !fhe.ct, %rhs: !fhe.ct) -> !fhe.ct` | 密文加/减（Gate 1A 要求同 `ctx/keyset/level` 且 `f64` `scale` 比特级精确相等） |
| `fhe.neg` | `(%in: !fhe.ct) -> !fhe.ct` | 密文取反 |
| `fhe.add_plain` / `sub_plain` | `(%ct: !fhe.ct, %pt: !fhe.pt) -> !fhe.ct` | 密文加/减明文（同 `level`、同 `f64` 比特级精确 `scale`） |
| `fhe.mul` | `(%lhs: !fhe.ct, %rhs: !fhe.ct) -> !fhe.ct` | 密文张量积（同 `level/keyset`，`scale` 相乘，`ncomp: 2+2 -> 3`） |
| `fhe.square` | `(%in: !fhe.ct) -> !fhe.ct` | 密文平方（`ncomp: 2 -> 3`） |
| `fhe.mul_plain` | `(%ct: !fhe.ct, %pt: !fhe.pt) -> !fhe.ct` | 密文乘明文（`ncomp` 不变，`scale` 相乘） |
| `fhe.rotate` | `(%in: !fhe.ct) {step: i32} -> !fhe.ct` | 物理满槽循环旋转 `step` 步（对应 $g = 5^{\text{step}} \bmod 2N$） |
| `fhe.conjugate` | `(%in: !fhe.ct) -> !fhe.ct` | 复共轭（$g = -1 \bmod 2N$） |

#### 编码、多项式与管理
| Op | 签名 | 说明 |
| :--- | :--- | :--- |
| `fhe.const_raw` | `() {raw_id: StringAttr, sha256: StringAttr, shape: ...} -> tensor<Sxf64>` | 离线大型明文权重声明（携带内容摘要；仅存在于 Stage 1 前半段，在 `convert-fhe-to-rns` 时转为 `rns.raw_ref` 后彻底消失） |
| `fhe.encode` | `(%raw: tensor<Sxf64>) {level: i32?, scale: f64?} -> !fhe.pt` | 显式明文编码。规划前 `level/scale` 可留空由规划器按确定性 `RN64` 反解；共享 `encode` 按消费点克隆去重 |
| `fhe.poly_eval` | `(%x: !fhe.ct) {coeffs: dense<...> : tensor<Dxf64>, basis: "chebyshev"\|"monomial", domain: [f64, f64]} -> !fhe.ct` | 多项式求值原语（v0 展开为带精确系数表的明文加乘序列） |
| `fhe.relu` / `gelu` / `exp` / `inv_sqrt` | `(%x: !fhe.ct) {domain: [f64, f64], profile: StringAttr} -> !fhe.ct` | 受审定近似表驱动的非线性原语（v0 仅接受已注册近似 profile，未知配置直接拒编） |
| `fhe.relin` | `(%in: !fhe.ct) -> !fhe.ct` | 重线性化（`ncomp: 3 -> 2`，`s² → s`） |
| `fhe.rescale_next` | `(%in: !fhe.ct) -> !fhe.ct` | 向下精确中心舍入重缩放（`level: ℓ -> ℓ-1`，`scale` 除 $q_\ell$） |
| `fhe.mod_drop` | `(%in: !fhe.ct) {target_level: i32} -> !fhe.ct` | 丢弃高位模数（`level` 下降，`scale` 不变） |
| `fhe.reinterpret_scale` | `(%in: !fhe.ct) {target_scale: f64} -> !fhe.ct` | **规划器专用零开销 SSA 元数据视图**：同 `ctx/keyset/level/ncomp` 下仅把该次使用的 `scale` 重解释为正有限 `target_scale`（不改底层 RNS 余数、零设备指令、零层数消耗、不影响原值与其他消费者）；仅允许由受检 Stage 1 规划 Pass 在微小相对差距内按 `rel_tol` 生成，并在误差分析中显式记账 |
| `fhe.bootstrap` | `(%in: !fhe.ct) {target_level: i32} -> !fhe.ct` | v0 预留 Op；无已验证分解时 Gate 1A 直接拒编 |
| `fhe.region` / `fhe.yield` | `(%args...) {contract} { ... } -> (...)` | 必须同时满足 `IsolatedFromAbove` 且 body 递归无副作用、仅含受检 `fhe` 原语；Stage 1 内联并经 Gate 1A 验证后消失（**v0 禁止在未定链 `fhe` 中直接手写 `bridge_to_rns`**） |

---

## 三、`rns` Dialect（具体模数链与精确整数 CRT 层）

**定位**：Stage 1 磁盘落盘工件的唯一数学 IR。完全硬件无关，不含 `fhe.*` 或 `flow.*`。

### 3.1 精简且无歧义的 Types & Attributes

| 名称 | 形式示例 | 说明 |
| :--- | :--- | :--- |
| `#rns.basis` | `#rns.basis<Q[0..11]>` / `#rns.basis<P>` / `#rns.basis<QP[0..11]>` / `#rns.basis<digit(2), Q[0..11]>` / `#rns.basis<Q_slice(0..5)>` | **有序素数 ID 向量**，彻底杜绝“同 limb 数不同基”混淆 |
| `!rns.poly` | **`!rns.poly<ctx=@ctx0, basis=#rns.basis<Q[0..11]>, domain=ntt\|coeff>`** | **极简 3 字段**：NTT 序与 canonical `[0, m)` 规约由 `ctx` 全局固定，IR 干净无组合爆炸 |
| `!rns.ct` | `!rns.ct<ctx=@ctx0, keyset=@ks, basis=#rns.basis<Q[0..11]>, ncomp=2, domain=ntt, scale=1099511627776.0 : f64>` | 具体 RNS 密文（带正有限 `f64` `scale`，比特级精确匹配） |
| `!rns.pt` | `!rns.pt<ctx=@ctx0, basis=#rns.basis<Q[0..11]>, domain=ntt, scale=1099511627776.0 : f64>` | 具体 RNS 明文（带正有限 `f64` `scale`） |
| `!rns.evk` | `!rns.evk<ctx=@ctx0, keyset=@ks, kind=relin\|rot\|conj, galois_elt=5?, src="s", dst="inv_sigma_s", basis=#rns.basis<QP[0..11]>, active_digits=[0,1,2,3]>` | 评估密钥显式句柄：明确源/目标密钥表达式、方向、存活基与活动 digit 列表 |

### 3.2 核心 Ops（按精确整数语义定义）

| Op | 签名（操作数 / 属性 → 返回值） | 精确语义与校验规则 |
| :--- | :--- | :--- |
| `rns.poly_add` / `sub` / `neg` | `(%a, %b: !rns.poly) -> !rns.poly` | 逐素数模加/减/取反（要求同 `ctx/basis/domain`） |
| `rns.poly_mul` / `madd` | `(%a, %b[, %c]: !rns.poly) -> !rns.poly` | **强制要求 `domain = ntt`**（`coeff` 域非法！） |
| `rns.ntt` / `rns.intt` | `(%in: !rns.poly) -> !rns.poly` | 按 `ctx` 约定的 $\psi_m$ 与 bit-reversed 序在 `coeff <-> ntt` 间变换（`intt` 含 $N^{-1}$） |
| `rns.drop_limbs` | `(%in: !rns.poly<Q[0..ℓ]>) {target_basis} -> !rns.poly<Q[0..h]>` | 零计算投影保留前 $h+1$ 个素数 |
| `rns.rescale_last` | `(%in: !rns.poly<Q[0..ℓ], coeff>) -> !rns.poly<Q[0..ℓ-1], coeff>` | **要求 `coeff` 域**：取 $t = \operatorname{center}_{q_\ell}(a_\ell)$，输出 $b_i = (a_i - t) q_\ell^{-1} \bmod q_i$（$i < \ell$） |
| `rns.mod_up` | `(%in: !rns.poly<Q[0..ℓ], coeff>) {digit_idx: i32} -> !rns.poly<QP[0..ℓ], coeff>` | 对活动块 $D_j = D_j^{\max} \cap Q_\ell$ 做精确居中 CRT $d_j = \operatorname{center}_{D_j}(a|_{D_j})$，投影到 $Q_\ell \| P$ 全部素数（源 limb 保持不变；空块跳过） |
| `rns.key_switch_inner` | `(%digits: variadic<!rns.poly<QP[0..ℓ], ntt>>, %evk: !rns.evk) {active_digit_ids: dense<...>} -> (!rns.poly<QP[0..ℓ], ntt>, !rns.poly<QP[0..ℓ], ntt>)` | 显式接收全部活动 digit（无遗漏无重复），计算 $u_0 = \sum_j d_j b_j,\; u_1 = \sum_j d_j a_j$；`%evk` 必须同基同方向 |
| `rns.mod_down` | `(%in: !rns.poly<QP[0..ℓ], coeff>) -> !rns.poly<Q[0..ℓ], coeff>` | 取 $t = \operatorname{center}_P(\operatorname{CRT}(a|_P))$，输出 $b_i = (a_i - t)|P|^{-1} \bmod q_i$（单次除 $|P|$ 舍入，不改消息 scale） |
| `rns.automorphism` | `(%in: !rns.poly) {galois_elt: i64} -> !rns.poly` | 施 $\sigma_g: X \mapsto X^g$（支持 `coeff` 带符号置换或 `ntt` 索引置换，按 `domain` 明确定义） |
| `rns.mod_reduce` | `(%in_u64: tensor<...>) {basis: #rns.basis} -> !rns.poly` | 用于将多卡无溢出 `ncclSum` 后的非规范 `uint64_t` 累加结果规约回 canonical `!rns.poly` |
| `rns.ct_pack` / `ct_unpack` | `(!rns.poly...) <-> !rns.ct` | 密文与底层多项式分量间的受检拆装 |
| `rns.pt_unpack` | `(!rns.pt) -> !rns.poly` | 明文到多项式的受检拆包（杜绝 `poly_add(c0, pt)` 类型错误） |
| `rns.raw_ref` | `() {raw_id: StringAttr, sha256: StringAttr, shape: ..., dtype: ..., byte_len: i64} -> tensor<...>` | 引用 `model.s1/raw_blobs/<sha256>.bin` 中的不可变紧凑原始权重（不含 `basis/scale`，同一 raw 可被多次不同 `(level, scale)` 的 `rns.encode_ckks` 共享！） |
| `rns.encode_ckks` | `(%raw: tensor<...>) -> !rns.pt<ctx, basis, ntt, scale>` | 统一表达**常量（源为 `rns.raw_ref`）与动态入参明文**的精确数学编码（`basis` 与正有限 `f64` `scale` 直接承载于返回类型）；Stage 1 仅冻结数学语义，不提前膨胀为 RNS 文件 |
| `rns.pt_ref` | `() {pt_id: StringAttr, sha256: StringAttr, byte_len: i64} -> !rns.pt` | 仅用于确有的外部预编码明文输入（不再是离线常量的必经形态） |
| `rns.evk_ref` | `() {key_name: StringAttr, kind, dir, galois_elt?, active_digits, basis} -> !rns.evk` | 声明引用外部 `@evk` 密钥在当前层的合法逻辑视图（Stage 2 按布局展开为多 Span 切片） |

---

## 四、硬件、拓扑与多卡分布 Attributes（Stage 2 外部配置注入）

以下属性**绝不出现在 Stage 1 落盘的 `rns` 工件中**，仅在 Stage 2 根据校验后的外部 TOML 配置注入。

| Attribute | 形式示例 | 作用 |
| :--- | :--- | :--- |
| `#hefra.device.target` | `#hefra.device.target<"cuda", {node = 0, profile = "h100_sxm"}, [#hefra.exec.target<"cuda-sm90">]>` | 逻辑设备类型、静态限额与支持的可执行格式 |
| `#hefra.exec.target` | `#hefra.exec.target<"cuda-sm90", {sm = 90, sm_count = 132, shared_mem = 232448}>` | 单个后端代码生成目标（CUBIN 需精确匹配 `sm`） |
| `#hefra.device.affinity` | `#hefra.device.affinity<@gpu0, [0]>` | 逻辑设备与队列索引（`0=compute`, `1=copy`, `2=comm` 可映射至独立流或串行流） |
| `#hefra.device.topology` | `#hefra.device.topology<domains = [...], links = [...]>` | 挂在顶层 `module`，声明有向链路与通信域（`collective_domain` 固定有序 rank 列表） |
| `#hefra.device.link` | `(@gpu0 -> @gpu1 = {transport = "nvlink", peer_access = true}, {profile_key = "nvlink4"})` | 有向链路；实测带宽/延迟留在外部 `profile.toml` |
| `#hefra.dist.layout` | `#hefra.dist.layout<domain = @gpus, kind = shard\|replica\|partial, axis = "limb"\|"digit"\|"batch", rank_map = [[0..5], [6..11]]>` | **单机多卡分布契约**：显式标记分片/副本/待归约部分和及每个 rank 持有的有序逻辑下标 |

---

## 五、`flow` Dialect（值语义融合与多卡分片层，~12 个 Op）

**定位**：一切仍是不可变值（`tensor<...>`，可附 `#hefra.dist.layout`）。负责融合、多卡切分/通信、Dispatch 形成和外部函数挂接。

| Op | 签名（关键操作数 / 属性 → 返回值） | 说明 |
| :--- | :--- | :--- |
| `flow.executable` | `symbol @exe { flow.executable.export @entry ...; func.func @entry(...) }` | 融合后的纯设备计算体 |
| `flow.dispatch` | `flow.dispatch @exe::@entry grid[%gx,%gy,%gz] block[%bx,%by,%bz] smem(%smem) (%inputs...) {affinity} -> (%outputs...)` | **显式携带 `grid[3]`、`block[3]` 与 `dynamic_shared_bytes`**（0 不再兼任待推断！） |
| `flow.extern_kernel` | `flow.extern_kernel @sym grid[...] block[...] smem(...) (%inputs...) {manifest_ref, affinity} -> (%outputs...)` | 调用离线编好的手写 `.cubin`/CPU 核（绑定受校验的契约 sidecar，只替换实现不替换语义） |
| `flow.param.ref` | `() {scope: "raw"\|"coeff"\|"pt"\|"evk", key, spans: [(off, len, dst_off)...], sha256?} -> tensor<...>` | **支持多 Span 列表**与 4 类参数 scope（精确表达 EVK 的 Q 前缀 + P 尾部、紧凑 `@raw`/`@coeff` 或预编码 `@pt`） |
| `flow.encode_plain` | `(%raw: tensor<...>) {basis: #rns.basis, scale: f64, dist_layout: Attr?, is_const: bool} -> tensor<...>` | 纯值语义逻辑编码节点：结果携带多卡 `dist_layout`（标记各卡负责的 `Q_slice`），延迟至 `stream` 层决定具体物化路线（`offline_rns / coeff_gpu / online_gpu`）；动态输入（`is_const=false`）只能走在线编码 |
| `flow.ext_call` | `flow.ext_call @bench_foo(%args...) {side_effect: "none"\|"io"} -> (%outs...)` | **v0 仅同步宿主 C++ 外调**（由独立宿主编排层引入，收发普通主机标量/张量） |
| `flow.tensor.transfer` | `(%in) {src_affinity, dst_affinity, route: "p2p"\|"host_staged"} -> tensor<...>` | 显式跨卡/主机搬运（含已规划的传输路线） |
| `flow.dist.split` / `gather` / `reshard` | `(%in) {src_layout, dst_layout} -> tensor<...>` | 在多卡分布布局间做显式切分/拼装/重分布（Verifier 检查下标覆盖且不交叠） |
| `flow.collective` | `(%in) {op: "broadcast"\|"all_gather"\|"p2p"\|"all_reduce_mod"\|"reduce_scatter_mod", domain, seq_id, basis?, overflow_proven: bool} -> tensor<...>` | **严格逻辑坐标对齐的多卡通信**：`all_reduce_mod` 若 `overflow_proven = true`（$\sum_r (m-1) \le 2^{64}-1$）下沉为 `ncclSum` + 本地 `mod_reduce`，否则下沉为分块 `all_gather` + 本地模加 |

---

## 六、`stream` Dialect（显式资源、静态 N 槽预取与异步调度层，~18 个 Op）

**定位**：显式管理多卡显存生命周期、双/三队列异步调度与提交图无环检查。

### 6.1 Types
- `!stream.resource<external>`：函数 I/O
- `!stream.resource<persistent>`：常驻表（如 `vm.initializer` 派生的 NTT 旋转因子表）
- `!stream.resource<slot>`：**编译器静态管理的显式预取槽（用于 `@evk` 以及 `@raw / @coeff / @pt` 明文流式预取的 N 槽 Ring Buffer，单一所有权，消灭 Runtime 动态 LRU 驱逐竞态！）**
- `!stream.resource<transient>`：函数内临时中间结果（打入每卡 Arena，涵盖密文中间值与在线编码的临时 FFT/NTT workspace）
- `!stream.timepoint`：异步因果完成点

> **注**：`stream` **不新增**专门的 `stream.encode` Op；`flow.encode_plain` 在 `stream` 前置步骤中直接展开为现有的 `stream.param.load`（加载 `@pt / @coeff / @raw`）+ `stream.cmd.dispatch`（执行 GPU/CPU 编码或 `mod_q+NTT` 核），全部纳入同一提交图判环与显存峰值账本。

### 6.2 核心 Ops

| 分组 | 核心 Ops | 关键契约说明 |
| :--- | :--- | :--- |
| 显存与静态打包 | `stream.resource.alloc` / `dealloc` / `pack` / `subview` | 每个资源带 `owner_device`、`alloc_id`、`checked_abs_offset`、`length`；Arena 物理区间复用必须证明所有旧读/写 happens-before 新写（或显式插依赖边）；打包后仅消除 Arena `subview` 的物理释放（根 Arena/槽随 Session 生命周期管理，见 `03` 与 `04`） |
| 显式目标槽预取 | `stream.param.load(%dst_slot, %await_tp) {scope, key, spans, copy_affinity} -> !stream.timepoint` | **显式接收目标槽 `%dst_slot` 与 `%await_tp`**（必须 join 该槽上一轮所有读者完成点才允许覆写！）；支持多 Span 搬运 |
| 跨卡传输 | `stream.resource.transfer(%src, %dst, %await_tp) {src_affinity, dst_affinity, route} -> !stream.timepoint` | `host_staged` 路线明确降为 `D2H -> host_chunk_ready -> H2D` 两段异步拷贝，并保活 staging chunk 至 H2D 完成 |
| 异步命令区域 | `stream.cmd.execute on(#affinity) await(%tp) with(...) { ... } -> !stream.timepoint` | 含 `stream.cmd.dispatch`（带完整 `grid/block/smem` 与只读/读写权限）、`copy`、`fill` |
| 多卡成组集合通信 | `stream.cmd.collective(%send_bufs..., %recv_bufs..., %await_tps...) {op, domain, seq_id} -> (%out_tps...)` | **单进程多卡统一视图**：同时携带全组 rank 的 send/recv 与前置时间点，返回各 rank 完成点，确保集中提交器按同一顺序成组 `ncclGroupStart/End` 发射 |
| 同步宿主外调 | `stream.cmd.ext_call @bench_foo(%host_views...) -> (%out_host_views...)` | 编译器强制先完成 D2H 并 `stream.timepoint.await` 后才调用；返回的 `HostView` 保活至后续 H2D 完成 |
| 时间点同步 | `stream.timepoint.immediate` / `join` / `await` | `join` 表示等待所有输入时间点全部完成（不同流各自保留项，不乱合并成一个标量） |

---

## 七、`hal` 与 `vm` Dialect（硬件抽象与极简 2 槽主控层）

### 7.1 `hal` Dialect（6 个核心对象 + ~20 个 Op）
- **6 个核心对象**：`!hal.device`、`!hal.buffer`（含 `COLLECTIVE` 用途位）、`!hal.executable`、`!hal.command_buffer`（v0 明确为 one-shot 录制提交）、`!hal.fence`（独占事件池实现的单机本地向量时钟）、`!hal.channel`（单进程多卡 NCCL / 未来多机 SPMD 通道）。
- **Kernel 侧 4 个接口 Op**（在 `hal.executable.variant` 内供 Native Codegen 使用）：`hal.interface.binding.subspan`、`hal.interface.constant.load`（全 `uint64_t`）、`hal.interface.workgroup.{id,count,size}`。
- **宿主编排 Op**：设备/通道查找、Buffer 分配/subspan、CommandBuffer 录制（`dispatch` 显式带 `grid/block/smem`、`copy`、`fill`）、`hal.device.queue.execute`、`hal.device.queue.param_load`、`hal.channel.collective_group`（成组提交多卡 NCCL）、`hal.fence.{create,join,await}`。

### 7.2 `vm` Dialect（仅 2 槽：`i64` + `!vm.ref<T>`，~25 个 Op）
- **仅保留 2 种寄存器槽**：`i64`（所有整型、64 位素数、偏移、长度）和 `!vm.ref<T>`（带真正原子引用计数的对象句柄）。
- **核心 Ops**：`vm.module`、`vm.rodata`、`vm.global.{i64,ref}`、`vm.initializer`、`vm.func`、`vm.export`、`vm.import`、`vm.call`、`vm.call.import`、`vm.return`、`vm.const/add/sub/mul/div/cmp/select.i64`、`vm.ref.{retain,release,is_null}`、`vm.br`、`vm.cond_br`、`vm.fail`、`vm.list.{alloc,get,set}`（禁止可构成引用环的嵌套 list）。
- **安全约束**：`vm.cond_br` 仅允许公开控制流条件，严禁以加密密文作为分支条件；所有 `@hal.*`、`@param.*`、`@ext_*`、`@bench_*` 统一经 `vm.call.import` 走 [02-abi-spec.md](./02-abi-spec.md) 的 Host Function Call ABI。
