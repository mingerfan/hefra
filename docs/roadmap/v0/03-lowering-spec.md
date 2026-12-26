# 03. 朴素下降方法详细规格（Spec）

本文档定义 Hefra v0（单机多卡完备版）端到端下降管线的精确 Pass 顺序、数学规划规则、双门禁条件、单机多卡切分与显式 N 槽无环排程算法。

---

## 一、全链路 Pass 管线总览

```text
════════════════════ Stage 1（硬件无关，输出可独立落盘重载）════════════════════
  Pass 1.1  fhe-expand-and-inline       展开 fhe.nonlinear / poly_eval（留区间误差记录）+ 内联纯 fhe.region
  Pass 1.2  fhe-level-and-scale-plan    确定性全 DAG binary64(RN64) Scale/Level 规划 + custom_call 契约规划 + reinterpret_scale
  Gate 1A   verify-fhe-crypto-contract  【L0 门禁 1A】fhe 擦除前硬验 f64 Scale/结构/契约/安全 + 单遍三态轻量数值分析
  Pass 1.3  convert-fhe-to-rns          【L0 受信转换】fhe -> rns（含 custom_call 路线 A 标准 RNS / 研究态路线 B opaque_call）
  Pass 1.4  rns-collect-raw-blobs       收集、校验并按内容去重原始权重 -> raw_blobs/<sha256>.bin（保留 rns.encode_ckks）
  Emit 1.5  serialize-stage1-artifact   原子写出 program.rns.mlirbc + interface.json + raw_blobs/
  Gate 1B   verify-rns-artifact         【L0 门禁 1B】磁盘重载后验白名单、有序基、域、EVK/raw_ref 与 opaque_call 契约/授权

════════════════════ Stage 2（离线 AOT，单机多卡，外部 TOML 配置）══════════════
  Pass 2.1  hefra-inject-topology       注入校验后的 target（含拓扑）、profile、placement
  Pass 2.2  rns-to-flow-and-shard       rns -> flow（多卡 Limb/Digit/Batch 切分 + 逻辑 flow.encode_plain）
  Pass 2.3  flow-fuse-pointwise         【朴素融合】合并同卡同基连续逐元素多项式算子
  Pass 2.4a stream-plan-plain-encode    【编码策略决策】按明文选 offline_rns / coeff_gpu / online_gpu 并物化参数与核
  Pass 2.4b convert-flow-to-stream      值语义 -> 多卡多队列资源 + 显式 N 槽预取 + host_staged 展开
  Pass 2.5  stream-verify-and-pack      【关键安全门】含编码 load/dispatch/workspace 的最终提交图判环 + 峰值校验 + Arena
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
- **`fhe.nonlinear` 展开**：按 `(fn, profile, params)` 查不可变注册表，将配方实例化为有限、隔离、无副作用的纯 `fhe` SSA 子图（允许由多段 `fhe.poly_eval` 与受检基础 `fhe` 算术组成，例如复合 ReLU、牛顿迭代 `inv_sqrt`、缩域平方 `exp`；严禁捕获外部值、密文条件分支、递归或内嵌 `rns/flow/reinterpret_scale`）。展开时把 L0 管理的**区间前提与近似误差分析记录**锚定到真实输入/输出 SSA 边上留待 Gate 1A 核查；未知配方、重复冲突注册或残余未展开节点直接拒编；
  - `hefra.exp@1` 和 `hefra.inv_sqrt@1` 仅接受调用方提供的 `Recipe`。区间端点须有限且 `lo < hi`，逆平方根还要求 `lo > 0`。显式选择的 `domain` 必须与配方一致，Gate 1A 要求真实输入边的参考实槽区间包含于该域。拟合、近似误差上界 `approx_error` 及依据 `evidence` 由调用方提供；编译器记录指纹并计入误差预算，不自动拟合或证明拟合质量。
- **`fhe.poly_eval` 展开**：直接在 SSA 操作数上按既定明文/密文乘法树求值。仅在 DSL 显式选择 `normalize_domain=True` 时，追踪阶段先用 `fhe.mul_plain` 和 `fhe.add_plain` 构造 $t=\alpha x+\beta$，其中 $\alpha=2/(hi-lo)$，$\beta=-(hi+lo)/(hi-lo)$，再生成 `domain=[-1, 1]`、系数不变的 `fhe.poly_eval`。拒绝非有限系数或不可表示的仿射映射（含斜率舍入为零）。若 $\alpha=1$ 则省略乘法，若 $\beta=0$ 则省略加法；恒等映射和常数多项式不发射额外操作。非平凡乘法的层数、重缩放与明文编码误差由后续规划和 Gate 1A 按实际图计入。配方中的 `RecipeStep('poly_eval', ...)` 不隐式归一化；
- `fhe.region` 必须同时通过 `IsolatedFromAbove` + body 递归无副作用检查，随后内联替换 `fhe.yield`；`fhe.custom_call` 在此步保持原样并校验其注册语义契约存在（v0 仍拒绝未定链的任意 `bridge_to_rns`）。

### 2.3 Pass 1.2：`fhe-level-and-scale-plan`（确定性全 DAG `binary64` 规划）
1. **输入参数与目录选择（素数链必须在 Stage 1 定死，严禁拖到 Stage 2 再换链！）**：
   - 新建 `CryptoContext` 从审定参数目录中按实际深度选定工作素数全集 $B_*$、辅助基 $P$ 与有限有序层基表 `basis_at_level = [B_0, ..., B_L]`（所有素数互异奇素数且 $m \equiv 1 \pmod{2N}$，按实值审定）。v0 同时支持 **64-bit 单素数目录（$m < 2^{60}$）** 与 **GPU 32-bit 路线 B 双素数目录**（每层互补配对一对素数使乘积紧贴如 $2^{54}$ 或 $2^{58}$，底层 $B_0$ 按输出幅值/噪声留足 2~3 个素数）；同时预留非嵌套层表以兼容未来的 Cheddar 25–30 目录；
   - 支持**自底向上标称 Scale 阶梯** $S_\ell = \sqrt{F_\ell S_{\ell-1}}$（以推荐的顶层 $S_L$ 导出输入 `scale_bits`，避免连续平方把素数零头按 $2^k$ 放大；但若调用方显式固定了外部输入 `scale_bits`，不得静默篡改，须按实际输入重规划或报 `UNSAT`）；
   - 输入密文由 `interface.json` 固定输入 `level`、正有限 `f64` `scale`（规范 JSON 中写为 16 字符小写十六进制 `scale_bits`）及可选输入契约（如实槽有符号区间 `[lo, hi]` 或幅值上界 `max_abs_bound`，缺省取 profile 默认值）；绝不接受“运行时随便换一个任意 scale 密文硬跑”。
2. **一步逻辑 `RN64` 传播与 `encode` 克隆**：
   - 令相邻层跃迁 $\ell \to \ell - 1$ 的丢弃基 $D_\ell = B_\ell \setminus B_{\ell-1}$、新增基 $A_\ell = B_{\ell-1} \setminus B_\ell$。定义该步**逻辑有效除数**（按精确大整数比值一次性舍入到 IEEE 754 `binary64` round-to-nearest / ties-to-even，空积为 1）：
     $$f_\ell = \operatorname{RN64}\!\left(\frac{\prod_{m \in D_\ell} m}{\prod_{\tau \in A_\ell} \tau}\right)$$
   - 全程严格按**逐 IR 节点求值顺序**与该逻辑除数 $f_\ell$ 追踪每条 SSA 边的正有限 `f64` scale $s$（严禁用 $2^{40}$ 近似，严禁跨节点重结合，也**严禁将双素数尾删拆成两次 `RN64` 除法**导致与逻辑定义偏差；任何中间或结果 scale 变为非有限值或 `0`，立即作为**不可表示规划错误**拒编，不得降级为 `Unknown`）；
   - `fhe.mul` / `fhe.square`：先对齐两输入 `level`（高者按合法子集投影 `mod_drop`，非嵌套基走合法重缩放链到达共同基），张量积 scale 为 $p = \operatorname{RN64}(s_1 \cdot s_2)$；基线紧接 `fhe.relin` + `fhe.rescale_next`，输出 scale 为 $s = \operatorname{RN64}(p / f_\ell)$（底层 `rns.rescale_basis` 仍严格按精确整数素数舍入，绝不使用 `f_\ell` 近似整数除）；
   - `fhe.mul_plain(%ct, encode(%raw))`（在层 $\ell$，密文**实际** scale 为 $s$，目标稳态 scale 为 $T$）：
     - 反解明文编码 scale $U = \operatorname{RN64}(\operatorname{RN64}(f_\ell \cdot T) / s)$（稳态下 $U \approx f_\ell$ 为满精度大数，绝非低精度小乘数 `upscale`），**必须前向重算实际输出比特位** $s_{\text{actual}} = \operatorname{RN64}(\operatorname{RN64}(s \cdot U) / f_\ell)$（不得未经重算直接假设 $s_{\text{actual}} == T$；若与目标 $T$ 差 1 ULP 且在 `rel_tol` 内，后续按需插 `fhe.reinterpret_scale`，超容差则重规划）；
     - `fhe.add_plain / sub_plain` 直接按密文实际 scale $s$ 编码；
     - 同一 `fhe.encode` 被不同 `(level, scale_bits)` 消费者复用时自动克隆去重：**离线常量按 `(raw_hash, level, scale_bits)` 去重；动态入参按 `(ssa_value_id, level, scale_bits)` 去重**（严禁把两个同形、同 scale 的不同函数实参误合并！）；外来已编码 PT 冲突则直接拒编。
3. **不同深度与同层合流修复（小差距零开销视图 + 大差距“满精度明文 1 + Rescale” + 子集投影校验）**：
   - Stage 1 profile 显式给出相对容差权限 `rel_tol`（满足 $0 \le \text{rel\_tol} < 1$；`0` 表示仅允许比特精确相等，默认取极小值如 $8 \cdot 2^{-52}$ 以吸收 `RN64` 末位舍入，**严禁将 `rel_tol` 放宽到素数百分比跨度来掩盖不对齐**）。
   - **基可达性规则**：`fhe.mod_drop` 仅当目标基 $B_{\text{dst}} \subset B_{\text{src}}$ 为真子集时合法；若两层基非嵌套（如未来的 Cheddar 25–30 跳级），浅支必须沿合法 `mul_plain(1) + rescale_next` 跃迁链路到达目标层。
   - 设 `add / sub` 两输入为 $(\ell_1, s_1)$、$(\ell_2, s_2)$，记相对差距 $\delta = |s_1 - s_2| / \max(s_1, s_2)$：
     - **比特相等（$s_1 == s_2$）**：不同深且目标为真子集时直接 `mod_drop` 浅支到 $\ell_d$；
     - **微小差距（$\delta \le \text{rel\_tol}$）**：取共同目标 $t = \max(s_1, s_2)$（不同深且合法时先 `mod_drop` 浅支到 $\ell_d$），**仅对较小 scale 一侧在该次使用处**插入零开销视图 `fhe.reinterpret_scale(%small) {target_scale = t}`（不改原值与其他消费者，不消耗层级，底层余数零变动，误差分析中按 $E' \le rE + |r-1|M$ 记账，其中 $r = s/t \le 1$）；
     - **显著差距（$\delta > \text{rel\_tol}$）**：
       - 不同深（$\ell_s > \ell_d$，如 $x^4 + x$）：**绝不先 drop 到底层**，而是将浅支投影（或沿合法跃迁链步进）到 **$\ell_d + 1$**，乘以按 $U = \operatorname{RN64}(\operatorname{RN64}(f_{\ell_d+1} \cdot s_d) / s_s)$ 编码的**数值 1 明文 `encode(1, U)`**，再 `rescale_next`；前向重算 $s_{\text{actual}}$，相等则直连，差 1 ULP 且 $\le \text{rel\_tol}$ 补插 `fhe.reinterpret_scale`，否则重规划；
       - 同层（$\ell_L == \ell_R$）：若其中一支有未 drop 的 $\ell+1$ 上层前驱，退回该前驱做上述“乘编码 1 + rescale”；或若当前 $\ell > 0$ 且全图后继重算深度仍有余量，允许双方共消耗一层对齐；若已到底层 `ℓ = 0`、$U$ 跌穿精度底线或无合法修复路径，**立即报 `UNSAT` 拒编**（严禁静默改 metadata 或做低精度小乘数 `upscale`）。
4. **`fhe.custom_call` 契约式规划**：Pass 1.2 直接解释 L0 声明式 `#fhe.custom_contract`（输入要求、逻辑层/基跃迁规则——`preserve`/耗 $k$ 层/真子集投影、确定性 `RN64` 输出 Scale 规则、分量 `ncomp` 与必需 EVK 列表），按外图实际输入前向推导并冻结端口类型、`scale_bits` 及所需 EVK；外侧对齐与 `fhe.reinterpret_scale` 仅由规划器合法插入（v0 不引入未受检的任意规划回调，不将未验证 `bootstrap` 伪装为普通黑盒）。
5. **`fhe.bootstrap` 实验分解**：显式传入 [B4.6.0 `bootstrap_passes`](../boot/B4.6.0-strategy.md) 或兼容入口 `bootstrap_profile`，两者互斥。按目录、策略顺序在隔离模块上试规划全图；只有 `PlanningUnsat` 允许回退。可先按契约执行实际 `mod_drop`，升基入口仍须为 level 0 两分量密文。规划器以原生 FHE 子图前向计算可行目标层与 `scale_bits`，临时私有签名绑定冻结的策略计划；Gate 1A 独立复验内部边、外部签名、输入 SSA 与参考域。转换时绑定两个分量的 `INTT → mod_raise → NTT` 及离线复数 `rns.pt_ref`，在 Gate 1B 前完全内联。`dense` 与 `radix2` 使用独立配方指纹，进入 Stage 1 缓存键与工件。后者以 pow5 蝶形的循环对角线分解两次线性变换，每层累加后仅重缩放一次；精度切换必须由实际明文乘法和重缩放完成。无可用数值证书时保留理想参考域并将输出误差置为无界，禁止将刷新当成新鲜密文；本实验配方一律 `Unknown`。任意残余 `fhe.bootstrap` 仍由原生 Gate 1A 拒绝。
6. **重算与收敛**：按最终插入的对齐操作重算最大深度并复验参数链与 `basis_at_level` 目录。
7. **[固定 KeySwitch 规划](../boot/B4.6.1-keyswitch.md)**：在每次完整候选中，从应用、冻结的 Bootstrap FHE 子图及自定义契约收集真实需求。用 Context 的完整存储 Q、P、原始 digit 分区和 gadget 冻结方案及逐站点活动投影，不将密钥去重数当作切换次数。Gate 1A 重放 SSA；受检的原生转换使用临时 `hefra.keyswitch`，不改变外部 level 或 scale。Stage 1 缓存绑定实际计划；含密钥的新 `compile_stage1` 工件以可选 `keyswitch` 与模块 `hefra.keyswitch_plan_sha256` 双向绑定，Gate 1B 独立检查来源、切换方向、两路 ModDown 和输出。旧 v1 工件沿用原有校验。
8. **[紧凑源与多方案 KeySwitch](../boot/B4.6.2-keyswitch.md)**：上述为默认方案。显式 `evk_storage='compact'` 可按同一把密钥全部工作基的有序并集缩小源，保留原始行号。显式 `keyswitch_passes` 在全图候选内选择并冻结方案，变化方案仅允许有序 P 前缀和受检全局分区，要求独立生成、研究授权和两种 `Unknown`。`keyswitch.version=2` 记录策略、实现指纹和逐站点 Scheme；`rns.mod_up` 的 `hefra.digit_width` 只对变体出现，不能被忽略或跨分区 CSE。
9. **[跨 keyset 与稀疏升基](../boot/B4.6.3-sse.md)**：研究模板把 `ks0 → temporary @ Q2/P2`、两分量联合居中 `mod_raise`、`temporary → ks0 @ Qtop/full P` 作为不可拆分的受检区域。两端站点与应用一起冻结；入口只有宽 2 的单活动行，出口只有原分区。两端都对 `c₁` 切换，合并 `(c₀+v₀, v₁)`，不执行自同构。Gate 1B 禁止内部密文及裸多项式外泄。执行端只消费普通 RNS 下降结果。
10. **[S2C-first](../boot/B4.6.4-s2c-first.md)**：Q34/P9 研究提案在主密钥下执行 `Q6→Q2` 三组 S2C 而非提前投影。计划的 `pre_steps` 指向第一内部返回值，第二 CT 入参由闭合 SSE 的出口绑定。两侧独立核验，只有最终主密钥输出可见。`Q34→Q30` C2S 及双支密文 EvalMod、合并和最终真实乘法重缩放得到 `Q14@2^50`，保持双 `Unknown`。
11. **[实数投影](../boot/B4.6.5-real.md)**：仅显式 `real_projection=true` 允许 `Re(x)`，不匹配的策略不可行。Q43/P11 或 P12 研究计划在相同的 Q6→Q2 前半图及闭合 H32 SSE 后，执行 Q43→Q39 C2S、单实支 EvalMod、乘 −i、真实重缩放至 Q24（逻辑层 21，精确 `2^40`）。Gate 1B 核验计划投影标记、两次共轭连线、无旁路、真实层级、末端常量和恢复路径。仅收窄理想域，保留无界误差和双 `Unknown`。

### 2.4 Gate 1A：`verify-fhe-crypto-contract`（在 Pass 1.2 后、擦除 `fhe` 前执行）
Gate 1A 明确拆分为 **（A）硬性结构与安全校验（永不降级为警告）** 和 **（B）单遍三态轻量数值分析**：

- **（A）硬性结构与安全校验（独立于 Planner，任一失败即拒编并打印违规节点/边）**：
  1. 所有 `!fhe.ct / !fhe.pt` 及 `fhe.reinterpret_scale.target_scale` 的 `scale` 均为正有限 `f64`；每条 `add / sub / add_plain / sub_plain` 两侧 `ctx`、`keyset`、`level` 与 `f64` `scale` **比特级严格相等**（绝不在 MLIR 类型系统里引入传递的模糊 `approx_eq`）；
  2. 图中不得残余未展开的 `fhe.nonlinear`；每条 `fhe.mod_drop` 的目标基必须严格是源基的真子集（$B_{\text{target}} \subset B_{\text{src}}$）；`fhe.reinterpret_scale` 仅允许由受检规划 Pass 按有效 `rel_tol` 产生，且保持 `ctx/keyset/level/ncomp` 不变；对每条 `fhe.custom_call` 独立重放其声明契约的层跃迁、`RN64` Scale、EVK 与目录合法性；
  3. **Profile 显式准入规则（按配置执行，不伪称为“证明消息必坏”）**：
     - 稳态漂移带：仅针对**已 Rescale 后处于逻辑稳态的密文边**检查 $|\log_2 s - b_{\text{base}}| \le \delta_{\text{band}}$（如 $\pm 2\text{ bit}$），**不误拒**乘法后、Rescale 前合法的 $\sim 2 b_{\text{base}}$ 临时乘积，也不得对路线 B 双素数拆解出的物理半截态套用稳态带；
     - 明文编码精度底线：所有 `encode`（含合流修复用明文 1）的 $U$ 满足 $\log_2 U \ge b_{\min}$（如 $\ge 25\text{ bit}$），彻底杜绝低精度小乘数 `upscale`；
  4. **总公开模数安全检查**：按**全部受支持层级的素数并集与辅助基总模数 $\log_2(|B_*| \cdot |P|)$**、$N$ 与 `security_profile` 核对 128-bit 安全表（注意：非嵌套层基下 $|B_*|$ 可能大于任意单层 $|B_\ell|$）。

- **（B）单遍三态轻量数值分析（所有 `mod_drop`、明文 1 重缩放与 `fhe.reinterpret_scale` 已落地后运行）**：
  - **文件常量须有可信快照才能提供区间**。常规 `compile_stage1` 在规划前将 `path=` 存入内容寻址仓。试算和最终 Gate 1A 均按 `fhe.const_raw` 的 SSA 摘要取数，只接受普通文件中长度为 `8 * count` 的合法范围，校验 SHA-256 并拒绝非有限的小端 `f64`。同一份数据的区间、逐槽掩码和连续两次重缩放所需的全槽 1 证据均与 `data=` 一致。绑定内容缺失或损坏时拒绝。
  - 独立调用 `verify_fhe_crypto_contract(..., raw_store=...)` 可传 `ContentStore` 或已封口的 `PackWriter`。同时提供 `raw_sources` 时只读取其中列出的 ID，内联不可变字节优先。**裸路径仍按无界处理**，依赖该无界的自举输入仍被拒绝。v2 规划工件按原 `inline` 标记重放可见常量，保留原数值结论。
  - **可选的单变量范围精化**。调用方选择子图的两条密文边和划分。Gate 1A 不搜索边或切分点，也不接受输出范围声明。
    - `from hefra.stage1 import RangeRefinement`。直接校验用 `verify_fhe_crypto_contract(..., range_refinements=(RangeRefinement(x, y, pieces=12),))`，其中 `x, y` 是当前规划模块的两个 `ir.Value`。编译原生模块时使用源模块的 SSA 值。编译 `@fhe_func` 时用形参名或 `y = fhe.range_anchor(y, 'y')` 命名边，传 `compile_stage1(..., range_refinements=(RangeRefinement('x', 'y', splits=(0., .5, 1.)),))`。标注返回原密文，不产生计算。默认 `None` 或空序列沿用普通分析。
    - 每条不可变提示二选一。显式 `splits` 是严格递增、有限的 binary64 端点元组，至少两点。均分 `pieces=K` 要求整数 $K\ge 2$。每条最多 262144 段，全图累计最多 524288 段，类型、格式或预算非法直接拒绝。已规划输入必须先于输出且具有有限的实区间 $[l,h]$。显式端点必须覆盖两端，逐段取与该区间的非空闭交集。均分固定两端，内部按 binary64 最近偶数舍入逐步求 $t=i/K$。当 $l<0<h$ 时用 $l(1-t)+ht$，其余用 $l+(h-l)t$，乘加分开舍入。将结果钳入 $[p_{i-1},h]$，相邻闭段共享端点，允许零宽段。
    - 从规划后的输出反向沿所有操作数走到指定输入，必须到达该输入，且不经过其他块参数或非线性配方锚点。仅允许 `fhe.add/sub/neg/mul/square`、三种 `*_plain`、`mod_drop/rescale_next/relin/reinterpret_scale`、`encode/const_raw`。常量复用本次普通传播已认证的有限实界，编码包含紧凑张量的尾部补零。逐段按 SSA 顺序向外舍入，只有同一 SSA 自减才直接归零，管理操作透传理想参考值。
    - 将各段输出的最小下界和最大上界与普通输出区间取交集，同步收紧逐槽界。保留本边原有 $E$ 和精确系数证据，再检查容量并继续传播。子图内部各节点照常检查。边丢失、覆盖不全、依赖不合格、重算非有限或交集为空时，舍弃整条提示，保留普通检查及原拒绝诊断。既有常量认证错误和确定回绕仍直接拒绝。自举域通过后仍为 `Unknown`。
  - **自举输入参考域**：每个站点均要求理想参考值的 `max_abs <= max_abs_input`（上限至多为 1），研究授权也保留此检查。拒绝时以 `UNSAT: bootstrap input outside reference domain` 开头，给出函数体内从 0 起的自举序号、输入 SSA 和本站上限。有限界超域时列出实槽区间与 `max_abs`（复槽只列模长上界），并提示保守界超域本身不足以证明实际输入越界。上界为 `unknown/unbounded` 时，仅沿该输入的非有限模长依赖回溯，按块参数索引、再按操作顺序报告首个丢失有限界的 SSA 和原因。误差界无穷大不参与此回溯，域检查通过后数值结论仍可为 `Unknown`。
  - **单参考区间 + 误差不变量（无需维护第二套并行区间）**：对每条边统一以“除以当前实际 scale 后的槽值”为单位维护一个理想参考区间 $I$（对**显式声明为实槽**的参考值取有符号区间 $[lo, hi]$，未声明实槽或复槽退化为模长上界 $M$；绝不能仅凭 `max_abs_bound = 1` 擅自推断实槽！）与最大绝对误差标量 $E$，满足：在受检模型与前序无回绕前提下，理想参考值 $s \in I$ 且实际计算槽值 $c$ 满足 $|c - s| \le E$（对外可见边上 $s$ 是**源程序真值**；非线性配方展开体内部 $s$ 是该节点在配方输入源参考值上的精确值；$E$ 初始取输入契约误差界，仅新鲜密文取 fresh `E_init`；每个 `encode` 预留硬件无关 `E_enc_allow`）：
    - `add / sub`：按参考操作数做标准有符号区间算术（$M' = \max(|lo'|, |hi'|)$），**$E' = E_1 + E_2$**；
    - `mul / mul_plain`：参考区间乘法，**$E' = M_1 E_2 + M_2 E_1 + E_1 E_2$**（明文带自身 `E_enc_allow`）；
    - **`fhe.square`**：**仅对已声明实槽的理想参考值**利用实数平方非负性（如 $\operatorname{square}([-1, 1]) = [0, 1]$，避免误拒 $T_{16}$ 等有界 Chebyshev 电路），误差为 $2ME + E^2$；复槽按模长界 $M^2$ 传播；
    - **`fhe.reinterpret_scale`**（源 $s \to$ 目标 $t$，记 $r = s/t$，规划器选 $t = \max$ 时 $r \le 1$）：源程序参考值不变，**保持参考区间 $I' = I$**，解码电路值变为 $rc$，误差显式更新为 **$E' \le r E + |r - 1| M(I)$**；
    - `relin / rotate` 与 `rescale_next` 按审定 profile 在输出槽单位下各加一次逻辑误差增量（路线 B 双素数尾删无二次舍入额外噪声，按 1 次逻辑舍入计入并涵括 `RN64` 微小偏差）；`mod_drop` 不降低 $E$；
    - **`fhe.nonlinear` 锚定记录（出口同步切换区间与误差参考点）**：入口校验源参考区间 $I_{\text{in}} \subseteq D$（区分实槽区间与复模长界；即使展开体被折叠成常数也保留输入/输出锚点）；从真实 **$(I_{\text{in}}, E_{\text{in}})$**（非零误差）分析展开子图得出口 $(I_P, E_P)$ 并先验 $M(I_P)+E_P$ 容量；出口**同步把误差与参考区间一起切回原函数 $f$**：输出误差 $E_{\text{out}} = E_P + \epsilon$，输出源区间 $I_{\text{out}}$ 取经审定的 $f(I_{\text{in}})$（实槽无解析范围时保守取 $I_P + [-\epsilon, +\epsilon]$，两者皆有取交集；无法确立域包含或仅有经验界时，强制准入配方拒编、研究配方标 `Unknown` 告警放行）；
    - **`fhe.custom_call` 调用处误差传递与实现绑定**：仅当契约具备经审定的 **`numerical_transfer`**（代入调用处真实 $(I_{\text{in}}, E_{\text{in}})$ 检查扰动输入内部不回绕，并按输出逐个给出源区间与包含放大输入误差及本地噪声的总误差界，例如 20 次自加 `2^{20}x` 须放大输入误差 $2^{20}$ 倍）时，才可维持对应输出的安全证明（缺规则或不适用，或输入误差仅是上界且放大后超预算，一律将受影响输出标 `Unknown` 并向下传播，绝不因下游幅值小重标为 `Proven Safe`）。**路线 A** 须由该受检 RNS 模板满足该证明；**路线 B（`rns.opaque_call`）** 在 Stage 1 **绝不签发无条件 `Proven Safe`**——只在导入清单中持久化“待 Stage 2 核验 provider 字节审批”的悬置条件及依赖输出（Stage 1 单独对外先报 `Unknown`）。
  - 在每个受检层（含配方内部临时边、`mod_drop` 目标层与输出层），由 $M(I) + E$ 换算保守无符号系数界并与该层真实基容量 **$|B_\ell|/2$** 对比（特别守住底层 $|B_0|/2$ 容量，杜绝 54–58 bit 路线 B 下双 30-bit 素数底层装不下正常消息！），**按证据强度（而非超界幅度）**给出三种结论之一：
    1. **`Proven Safe`（静默通过）**：在声明输入契约与审定误差模型下，全图分析无溢出且未出现前序回绕，所有受检层保守系数界严格 $< |B_\ell|/2$ 且输出 $E \le E_{\max}$（相对审定模型的保守证明，非无条件概率保证）；
    2. **`Proven Broken`（硬拒编）**：存在可直接核实的确定性破坏证据（如已知未回绕常数编码系数 $u = \lfloor |B_0|/3 \rfloor$ 经加法直接产生 $2u > |B_0|/2$ 必回绕，或已证明必然可达的下界违背输出契约）；v0 不引入重型反例求解器；
    3. **`Unknown`（告警并放行）**：仅保守上界超标但无确定破坏证据——例如高次多项式区间相关性丢失（$T_3(x)=4x^3-3x$ 给出 $[-7, 7]$）、缺少输入边界，或 `Enc(0)` 连续自加仅知 $|e| \le E_0$ 导致 $2^k E_0 > E_{\max}$（表示“无法保证达标”，而非“证明每份样本必坏”）。仅在首个关键节点输出简明诊断告警，绝不刷屏；若分析自身发生溢出或无法排除前序回绕，**绝不得**标为 `Proven Safe`。

### 2.5 Pass 1.3 – 1.5 & Gate 1B（`rns` 转换、紧凑 `raw` 归集与磁盘交接）
- **Pass 1.3 (`convert-fhe-to-rns`)**：L0 受信转换器，严格按 [01-dialect-spec.md](./01-dialect-spec.md) 的整数定义展开 `rescale_basis`（单素数时可特化为 `rescale_last`；v0 执行实现 $A=\varnothing$ 的单素数与路线 B 双素数尾删，遇未启用的 $A\ne\varnothing$ 有理数重缩放须 fail-closed 拒编，绝不静默降级为 drop）、`mod_up`、`key_switch_inner`、`mod_down`、`pt_unpack` 以及 **`switch-first` 旋转**；`fhe.reinterpret_scale` 降为零设备指令（底层 RNS 多项式余数原封不动，仅将结果 `!rns.ct` 类型 `scale` 更新为 `target_scale`）；同时将所有 `fhe.const_raw` 转为 `rns.raw_ref`，将 `fhe.encode` 转为携带精确 `basis` 和正有限 `f64` `scale` 的 `rns.encode_ckks`（不提前做 RNS 膨胀）。对每条 **`fhe.custom_call`** 按注册 provider 二选一：
  - **路线 A（推荐标准路径）**：将冻结的 `(ctx, in/out basis, scale_bits, evks)` 注入受检 RNS 模板，直接展开为纯标准 `rns.*` 子图；
  - **路线 B（研究态 opt-in 路径，须显式开启研究授权）**：降为 L0 定义的逻辑导入 **`rns.opaque_call`**（序列化冻结端口、契约摘要、静态参数与必需 EVK，**零 `flow.*`/路径/SM/设备布局**；若无标准 RNS/CPU 基线兜底，工件显式标记为研究态，不冒充可移植发布工件）。
- **Pass 1.4 (`rns-collect-raw-blobs`)**：读取、校验并按 SHA-256 去重全部 `rns.raw_ref` 引用的原始权重（同一份 raw 权重被多个不同 `(level, scale_bits)` 的 `rns.encode_ckks` 使用时仅存一份），写入内容寻址的 `raw_blobs/<sha256>.bin`。
- **Emit 1.5 (`serialize-stage1-artifact`)**：原子写出自包含目录 `model.s1/`：
  - `program.rns.mlirbc`（仅允许 `builtin`、受限 `func`、`rns` 及静态张量/标量类型，**零 `fhe.*`、零 `flow.*`、零外部源文件路径、零设备信息**）；
  - `interface.json`（含 `CryptoContext`、`context_id`、`basis_at_level`、`encoder_convention`、I/O 契约——所有 scale 均序列化为 16 字符小写十六进制 `scale_bits`、实槽区间/`max_abs_bound`、Stage 1 `rel_tol` 策略、必需 EVK 列表及方向、可选 `rns.opaque_call` 导入清单含待 Stage 2 核验的数值一致条件与依赖输出列表及研究态标记——仍零二进制摘要与设备字段、外部同步宿主编排声明）；
  - `raw_blobs/<sha256>.bin`（仅当确有外部预编码明文输入时另附 `pt_blobs/`）。
- **Gate 1B (`verify-rns-artifact`)**：在 Stage 2 入口（从磁盘重载后）独立扫描全模块，核验方言白名单、有序 `#rns.basis`、`rns.drop_limbs` 子集投影、`poly_mul` 必在 `ntt` 域、`rescale_basis/rescale_last/mod_up/mod_down` 必在 `coeff` 域、`active_digit_ids` 无漏无重（保留原 `digit_id`）、EVK 方向、全部 `rns.raw_ref`（及可选 `rns.pt_ref`）在清单中的内容 ID/存在性/字节长度/类型匹配（**不重读 GB 级 payload 算 SHA-256**），以及全部 **`rns.opaque_call`** 的规范契约摘要、端口/EVK 匹配与研究态授权策略（拒绝未知导入、可执行属性载荷或非研究态混入）。
- **既有 PT 的 Stage 2 字宽选择**：同宽沿用原协议。若目标为 u32，允许将小端 u64 `pt_ref` 逐行无损缩宽，严格要求所用素数小于 `2³²`，实际长度、源摘要及每个规范余数均通过检查。目标内容重新寻址，保持 scale、槽序和基顺序；分片和 slab 用目标行宽与目标摘要。不得覆盖 `.s1`、截断高位或静默取模。

---

## 三、Stage 2 精确规格（单机多卡切分、N 槽判环与下降）

### 3.1 Pass 2.1 & 2.2：外部 TOML 配置注入 + 单机多卡切分（`rns → flow`）
- **验证后的 RNS 化简**：仅在 Gate 1A 和重载 Gate 1B 之后、Flow 融合之前处理纯 SSA；不能提前删除配方的数值分析锚点。CPU 和 CUDA 共用已选的 `canonicalize` / `cse` 和死代码清理，保留外部调用。`x-x` 以及实际所选 `pt` / `coeff` 表示全零的编码可传播精确零；`raw` 路线只识别紧凑载荷全零的摘要，不读载荷猜测量化结果。不得按浮点幅度阈值剪枝，同一常量须按各自 Scale 判定。
- **零值及挂载**：在相同多项式类型上化简加、减、乘、旋转及零输入的 KeySwitch；需要返回的零仍物化所有密文分量。精确零的 `INTT → rescale → NTT` 可改为目标基投影，保留 `ct_pack` 的输出类型和 Scale。仅为仍活跃的参数分配挂载；不同描述符共享物理内容的正确性不得依赖本化简。
- **配置注入与物理位宽选定**：Python 入口用标准库 `tomllib` 解析 `target.toml`（含设备与拓扑）、`profile.toml` 和可选 `placement.toml`。按[配置规范](./05-compiler-system-spec.md#22-配置格式toml-用于编辑json-用于工件与清单)校验后注入。Stage 2 按目标设备与**全部素数实值（含 $P$ 基）**确定物理存储格式 `residue_format`（`canonical_u32_le`，`elem_bytes = 4`；或 `canonical_u64_le`，`elem_bytes = 8`）：同一小素数 `CryptoContext` 可在 CPU 侧跑 `u64` 参考核、在 GPU 侧跑 `u32` 高速核并按素数 ID 100% 对拍；所有工作和辅助素数须分别满足所选格式的 $q<2^{32}$ 或 $q<2^{60}$，在窄化前按原值校验。`dual` 目录的配对规则及整个 $Q\|P$ 的安全预算不变。
- **`u32` 算术选择**：静态 CUDA 镜像按 $Q\|P$ 最宽素数编译一次，位宽档和核源码、头文件一起进入缓存键。最多 30 位时 NTT 正向蝶形可在 tile 内保留 $[0,4q)$、逆向保留 $[0,2q)$；31 位时逐步规范化；32 位时模加和 Montgomery 约减分别保留第 33、65 位进位。所有算子边界和两次 tile 启动之间仍为 $[0,q)$。NVPTX 融合逐输出基选择是否处理进位；独立 CUDA Runtime 的通用 RNS 接口始终支持完整 `u32`。不新增物理格式，不改变字节布局。见[算术边界与验收](../../handoffs/u32-primes.md)。
- **函数返回边界**：复用 Stage 1 `interface.outputs` 与 `rns.ct`。函数可按声明顺序返回一个或多个完整密文，各项独立保留分量数、有序基、Scale 和 Keyset。Stream/HAL 对每个返回位置传递逻辑长度，将对应底层 SSA（含别名及透传输入）保活到末尾；重复位置不能因 CSE 或相同跨度而被删去。显式 host pipeline 只调用一次 FHE 入口，按原顺序返回全部密文，最后可附一个独立宿主扩展结果。
- **当前 native CUDA 边界**：一个有序 TOML 域确定 rank 编号和显式 transport，不必给每个子集建域。不支持逐值 `placement.toml` 覆盖、NCCL 或隐式回退。按实际算法生成 HCG，随后校验有向 `peer_access`：目标流从源读，所需边是 `dst → src`（不是数据流向）。广播只需非根到根，`gather_limbs` 只需根到非空发送者，完整 AllGather / AllReduce 仍需全部有向边。每卡与 CPU 的双向链路仍必需。
- **当前 native CUDA 算法**：Rescale 仅给仍有工作行的 rank 发送每个被删素数，全部消费时保留广播。ModUp 直接读取本 rank 的行，跨卡只给活动 digit owner 送所选行；双卡 P2P 下同一 SSA 源若双向都有需求，可共享一次 AllGather，索引永不消费 padding。KeySwitch 的贡献者按 `active_digit_id % G` 去重，不能看本地 Q 是否为空。P2P 双分量、多个贡献者、`0 < |Q| < |Q∥P| ≤ 128` 时使用 HCG1 v2 `reduce_scatter_mod`：Q 按循环归属归约，P 给每个非空 Q 消费者完整归约；逐项精确模加，不做定宽整数回绕求和。其他情形保留广播或精确 `all_reduce_mod`。下列 NCCL、模式 B 和任意放置为前瞻设计，不是已启用路线。
- **三种一等公民多卡放置（规则式默认放置器 + `placement.toml` 覆盖）**：
  1. **按 Limb 切分**：把当前有序工作基 $B$ 划分为 $G$ 个互不相交的有序 `Q_slice` 分给 `@gpu0..@gpu_{G-1}`；
     - `poly_* / ntt / intt / automorphism / drop_limbs` 全本地零通信；
     - `rescale_basis` / `rescale_last`（输入已在 `coeff` 域，**严禁重复做 `intt`**！）：
       - 单素数 `rescale_last`：top-limb 所在卡直接经 `flow.collective(broadcast)` 按 `elem_format` 广播 canonical `a_top`，各接收卡各自按 $q_{\text{top}}$ 居中得到有符号 $t = \operatorname{center}_{q_{\text{top}}}(a_{\text{top}})$ 后完成 $(a_i - t) q_{\text{top}}^{-1} \bmod q_i$；
       - **路线 B 双素数尾删（$D=[p, q], A=\varnothing$）**：因数学上连续两次精确奇数居中除与一步除 $pq$ **逐余数比特等价**，v0 允许在 `flow` 层将其展开为连续两次单素数 `rescale_last`（两次串行广播，第二素数须使用第一次除 $p$ 更新后的余数，绝不暴露中间逻辑层、不重算逻辑 `scale_bits`；后续可插拔替换为单轮融合双素数核）；
     - `mod_up` / `mod_down`：通过 `flow.collective(all_gather)`（或 P2P gather）收集活动 digit 的源 limb 或完整 $P$ 基 → 各卡本地对自有目标 limb 做精确基转换。
  2. **Hybrid KeySwitch 多卡切分（核心不变量：对两个输出分量，每个 `(digit_id, target_prime_id)` 乘积必须恰好贡献一次，严禁同时切行和列漏算交叉项！）**：
     - **模式 A：Digit 切分 KS（v0 基线，输出归约型）**：
       - **入口**：从上游 limb 布局显式 `flow.dist.reshard`，使每个 digit owner 拿齐该块 $D_j^* \cap B$ 的完整**源 `coeff` limbs**（保留原始 `digit_id`），执行居中 `mod_up` 并在**全部有序活动目标 $B \| P$** 上做 NTT；加载 **`local_digits × (B ‖ P)`** 的全目标 EVK 行，本地算出两个完整 canonical partial `(u0_r, u1_r)`（分到 0 个 digit 的卡发**同形零缓冲**，严禁跳过 collective！）；
       - **归约与出口**：对两个完整 NTT partial 按对齐逻辑坐标 `(batch/ct, comp, target_limb, coeff)` 执行 **`flow.collective(all_reduce_mod)`**。**Verifier 必须按所选归约位宽 $W$ 与实际素数（含 $P$）重算溢出证明 $\sum_{r=0}^{G-1}(m - 1) \le 2^W - 1$**：
         - 满足时直走对应位宽 `ncclAllReduce(ncclUint32/64, ncclSum)` + 本地 `rns.mod_reduce`；
         - 若 `u32` 存 30-bit 素数且卡数超出 32-bit 安全界（如 8 卡单机）：走 **`u32 → 零扩展 u64` → `ncclAllReduce(ncclUint64, ncclSum)` → 本地 `rns.mod_reduce` 回窄 `u32`**，或走分块 `all_gather` + 本地模加（扩宽暂存缓冲计入显存峰值！）；`ReduceScatterMod` 可作等价优化但须补齐 `P` 并处理非等长填充裁切。归约后每卡保留 **`local_Q_slice` + 完整 `P`**（切 `Q` 绝不丢 `P`！），INTT 后对两个分量分别做 `mod_down`；
       - **峰值显存**：未分块时按真实元素字节数 `elem_bytes` 计入两个完整 partial `2 × batch × N × (|B| + |P|) × elem_bytes` + 源块重排 + 扩基/NTT + 通信收发/扩宽暂存 + 在途全目标 digit EVK 预取槽。
     - **模式 B：Limb 切分 KS（输入汇聚型）**：
       - 各目标 owner 取得**所有活动 digit 的源块**，本地 `mod_up` 到自有目标并 NTT，加载 **`all_digits × local_targets`** 的 EVK；无 digit 归约；若 `P` 复制计算则零 `P` 通信，若 `P` 分片计算（显式声明 `P_local` 布局）则在 `mod_down` 前必须 `AllGather(P)` 拿齐两个分量完整的 `P` 系数余数。
  3. **按独立密文 / Batch 并行**：不同样本/独立分支按 `#hefra.device.affinity` 分配到不同卡，跨卡边插入 `flow.tensor.transfer`（按可用链接选 `p2p` 或显式 `host_staged`）。
- **存活的明文编码节点**（所选离线编码结果可缓存复用）：`rns.encode_ckks` 映射为纯值语义 `flow.encode_plain`，结果携带目标多卡 `#hefra.dist.layout`（标记每张卡只需生成的 `Q_slice`）；**无需为编码新增任何跨卡 collective**（各非空切片卡独立生成本卡有序素数对应的 canonical bit-reversed NTT 明文）。
- **EVK 多 Span 展开**：`rns.evk_ref` 按所选 KS 模式严格展开对应的 `(digit_id, target_prime_id, comp)` 坐标与物理步长，生成多 Span 列表并合并连续段（传统前缀基自然合并为“Q 前缀 + P 尾”，非嵌套基自动兼容，严禁单一前缀假设）。
- **重算子、外部核与 `rns.opaque_call`（路线 B）链接**：
  - `ntt/intt/mod_up/mod_down/key_switch_inner/automorphism/rescale_last` 在 GPU 上优先绑定受契约校验（含 `binding_format`）的 `flow.extern_kernel`（预编译 CUBIN），在 CPU 上绑定参考核；外部 C++ 宿主函数由独立宿主编排声明降为同步 `flow.ext_call`（注：仅加速现有 RNS 已可表达子图时直接在 Stage 2 匹配替换，无需在 `fhe` 层建黑盒）；
  - **`rns.opaque_call` 链接、审批核验与多卡逐返回值布局边界**：
    - **链接与数值审批核验**：Stage 2 按 `(semantic_id, contract_sha256)` 逐调用点运行受信 selector。`CpuKernel` / `CudaKernel` 固定为走 Dispatch ABI 的 `flow.extern_kernel`；显式 `SyncHostFunction` 则产生 `stream.sync_host_call` → `hal.sync_host_call` → 同步 VM import。后者为一入一出同类型密文，逻辑形状 `[component][有序 basis][coefficient]`、canonical u32/u64。v1 仅限单设备完整宿主视图；v2 在 CPU 走隐式链，CUDA 在物理调度中产生一个跨 rank 的 `stream.sync_buffer_call` → `hal.sync_buffer_call`，以各 rank 的真实读写区间与完成依赖为操作数。等待上传、计算、fill、前次回调及通信的完整前沿，不等待无关参数预取；作者负责调用内传输与同步。不能隐式 gather、解密，或因设备绑定失败而改走宿主。缺失/不兼容绑定或未启研究授权直接报硬错误；同时拿实际打包的二进制字节、入口、契约/传递规则摘要、静态参数、目录、端口基/Scale、目标、`binding_format` 与算法相关 sidecar/表核对受信数值审批记录（ABI 兼容或自称不等于审批）：匹配仅解除实现一致条件（不能修复失败的调用处证明）；合法但无数值审批的研究态二进制仍允许运行，须将该调用、依赖它的输出及 Plan 总结论降为 `Unknown` 并记录于 Plan 元数据；
    - **多卡调用点的单设备前置条件**：根据每个输入端口的实际放置，检查其完整、有序的逻辑视图能否在指定执行卡上读取；每个返回值按自身类型及布局校验能否仅在该卡写入。满足则仅在该卡 dispatch 一次；否则在此调用点报错。不据 Plan 卡数拒编，也不默认 gather、拆回原布局、逐卡复制调用或退化为宿主外调。需要搬运时由调用方在黑盒之外显式安排，空分片不等于副本；不得在核内私藏跨卡通信。当前 native 导入 ABI 仅实现同类型一入一出密文。
    - **显存全账与解耦**：全部 gather 缓冲、输出/scratch/常驻表/同时读取的 EVK 槽数与 workspace 上界均入 `stream` 峰值与判环检查；后期在同一语义 ID 下补注册路线 A 的纯 `rns.*` 实现即可零改上层 FHE 源码平滑解耦并对拍。

### 3.2 Pass 2.3：`flow-fuse-pointwise`
- 合并同设备、同有序基、同 `domain` 的连续逐元素多项式算子（`poly_add/sub/neg/mul/madd` + `mod_reduce`）为单个 `flow.executable` + `flow.dispatch`，显式填满 `grid[3]`、`block[3]` 和 `dynamic_shared_bytes`（零值不作推断标记）。

### 3.3 Pass 2.4a：`stream-plan-plain-encode`（明文编码路线决策与物化）
在进入显存排程与打包前，为每个 `flow.encode_plain` 确定具体执行路线（受 CLI `--plain-encode=offline_rns|coeff_gpu|online_gpu|auto` 及可选每明文覆写控制；**动态入参明文 `is_const=false` 严禁走离线折叠**，只能走在线编码）：

| 路线 | 编译期物化产物 | 生成的 `stream` 动作 | 适用与安全约束 |
| :--- | :--- | :--- | :--- |
| **`offline_rns`** | 离线跑参考编码器生成该卡 `Q_slice` 的 NTT residues → `@pt` | `stream.param.load(@pt, pt_slot)`（零运行期计算） | 必做基线（M0 黄金标准）；低层（$L \le G$）或常驻高复用明文最优 |
| **`coeff_gpu`** | 编译机在单一参考编码器（按 `scale_bits` 的精确 `binary64` 实值缩放到精确舍入整数 $c_j$）处切开，存小端 `signed i64[N]`（$8N$ 字节）→ `@coeff` | `stream.param.load(@coeff, in_slot)` + GPU `mod_q + NTT` dispatch（仅生成本卡 `Q_slice`） | **高层大权重首选紧凑路线**，与 `offline_rns` **100% 逐 residue 比特一致**。离线编码器先以精确整数校验能否装进 `i64`（例如路线 B 在 57–58 bit 下幅值 $\ge 32\sim 64$ 的权重会超界，绝不经由溢出 `i64` 计算）：超宽时 `auto` 退回 `offline_rns`，强制 `coeff_gpu` 则报错拒绝（注：该回退仅解决存储溢出，不替代 Gate 1A 的底层 $|B_0|/2$ 密文容量检查） |
| **`online_gpu`** | 常量（`is_const=true`）复用 `model.s1/raw_blobs/` → `@raw`（$4N$ 字节）；**动态入参（`is_const=false`）直接接函数实参 `!stream.resource<external>`**（或其显式 H2D/广播副本，每编码卡拿到同一份完整 raw 槽输入） | 常量走 `stream.param.load(@raw, in_slot)`，动态入参走 `external` / H2D 缓冲 → GPU 完整 `IFFT + 缩放 + 舍入 + mod_q + NTT` dispatch（copy-ready → encode → consumers 与源保活均入提交图） | 极致传输压缩与动态明文唯一路径；按**解码槽最大绝对误差 `E_enc <= E_enc_allow`**（覆盖 IFFT/scale/mul/舍入及支持的 `N`/幅值/整数范围，不伪称无条件逐系数 ±1！）并保证**跨卡取模前得到完全相同的整数系数向量**；不达标时常量退回精确路线，动态入参直接拒编该 Plan；不破坏 `offline_rns / coeff_gpu` 的逐系数 bit-exact 门禁 |

- **`auto` 静态混用规则**：先过滤合法路线（检查 `i64` 范围、目标后端是否具备对应编码核、单步 workspace 是否装入显存），再用 `HwQuery.estimate_move_us` 与 `estimate_kernel_us` 基于**每卡实际 `Q_slice` 长度与实际准备次数**（非单纯 SSA 引用次数）逐份选择最省总时间/满足预算的路线（同一张多卡图内高层大权重自动选 `coeff_gpu`/`online_gpu`，低层 $L \le G$ 或常驻权重自动选 `offline_rns`）。

### 3.4 Pass 2.4b & 2.5：双/三队列资源调度 + 显式静态 N 槽判环 + 显存预算（`flow → stream`）

**当前 CUDA 异步实现（单卡可选，多卡必经）**：`compile_stage2(..., ir_dump_dir=...)` 在异步路径输出 `logical.stream.mlir`（逻辑绑定）、`scheduled.stream.mlir`（打包、物理 kernel 展开和调度后的提交）和 `scheduled.hal.mlir`。后两者是生成 VM 推理提交的依据，不是事后打印的模拟图。初始化和宿主 I/O 仍按 Session ABI 处理；物理 Stream 的 `!stream.timepoint` 入参代表输入上传完成，`timepoint_immediate` 用于不依赖上传的首次装载。单卡可用 `async_queues=True` 开启，或用 `param_copy_queue=q` 同时开启并指定支持的复制队列。

- **多卡密文输出**：循环分片只是内部布局。当前将第 `i` 项（从零计）放在 `i % G`，按分量用 `gather_limbs` 将有效行重排到该设备的连续 `[ncomp,L,N]` 区间。`L=1` 时所有分量已在 rank 0 连续，目标为 0 则直接使用，否则只发一次完整 Transfer。新空间在原 Arena 尾部按 64 字节对齐，同设备不重叠，跨设备可复用偏移；把每卡最大所需容量计入预算。收集操作在物理 Stream/HAL 上与其他操作共用依赖、通信组序号及最终 Fence；只读有效行，空发送和非根接收没有读写依赖。完成信号必须覆盖所有输出，不能靠调用方下载分片或拼接补全结果。
- **Transfer 依赖**：已放置的 `flow.tensor_transfer` 需提供等长连续的源/目的字节视图；布局规划器也可直接生成相同的物理记录。`stream.resource_transfer → hal.device_queue_transfer → hal.transfer_async` 不改变本地 copy 语义。按 `(rank, 根分配)` 收集传输端点划分半开区间，记录计算、全域组和每个传输目标队列上的最后读/写版本。RAW、WAR、WAW 必须有完成依赖（包括远端读者及 Arena 复用）；同一目标 FIFO，异目标不强加全域 tail。先去掉被传递覆盖的等待，再算 Fence 引用并合批；HAL 对实际 HDS/HCG 和 SSA 等待重验。同步 Buffer 调用和最终输出关闭所有计算及传输前沿，调用不等待无关预取。
- **先调度，再合批**：语义融合在物理展开之前。对每个通信组 C，按 `(rank, 根分配, 字节区间, RO/RW)` 检查实际 HDS 绑定和 HCG 收发范围。非根广播不读发送区；AllGather 写整个拼接区。扫描 C 前可独立的连续后缀和每卡 C 后至多 32 个 launch；跨过其他计算还须与其无 RAW、WAR、WAW 及槽版本冲突。遇到 fill 或下一组停止。直接复用原布局，scratch 别名不能靠改名消除。
- **例**：A 生产发送区，U 也读该区但另写结果，B 消费接收区。P2P 提交 `A → C → U → B`，`host_staged` 提交 `A → U → C → B`。两者中 C 都只等生产前沿和上组完成，不等 U；B 等 C 及本卡计算前沿。若 U 覆盖哪怕部分发送区，则必须等 C 的**整组**完成。每个 `(rank, slot)` 的新装载等旧版本的最后实际读者，消费者等正确版本；最终 join 覆盖全部 rank、装载和通信。
- **输入上传**：外部 `HOST_VIEW` 参数仍按“密文、rank”排列；VM 按 rank 分发，首个 `hal.upload_rank` 等待空槽 0，同 rank 后续输入按参数顺序依赖本 rank 的上次上传，不跨 rank 串接。rank 0 的尾点写槽 1，其余 rank 各自写临时槽 2，每个 rank 提交完输入就用 `hal.fence_join(1,1,2)` 折入槽 1。Join 只合并逻辑依赖，不阻塞宿主。进入物理调度时槽 1 覆盖全部输入、槽 2 可复用；参数预取仍可独立于上传。下载的同步语义不变。
- **编码边界**：同卡仅合并没有额外 wait 且中间信号无其他用户的连续 launch。相同 SSA wait 的相邻分派若仅供同一个 join 使用，可折成一个跨 rank 的 `hal.dispatch_range_async`。预计指令压力大时共享各卡生产前沿和独立计算前沿，不把 C 与 U 串起来。HAL 按 SSA 生存期复用每个 Session 的 512 个 Fence 槽，检查物理冲突、槽版本、通信顺序及终点覆盖。0 号槽表示空依赖或丢弃信号，1 号槽起初存上传依赖，最后存输出完成信号。最后一次读取后即可原位复用。限制的是跨 rank 同时存活的信号数（最多 511），不是累计提交数或每卡参数槽数。HVM1 仍为每类 64 个寄存器，8192 仅作调度压缩的启发式阈值；最终按整模块 262144 条实际指令验收。

- **HDS1 静态调度编码**：异步 CUDA 在物理提交顺序、参数槽、rank、队列、镜像和 HCK1 ordinal 确定后，以完整 v3 记录字节为键按首次出现顺序去重。若 `32 + 唯一记录总字节 + 4 × 位置数` 比合法 v3 严格更小，或只有 v4 可容纳，则写 v4；否则保留合法 v3。两者均超限时拒编。去重不改变 HVM1 中的位置、等待和参数装载。CPU v1 与同步 CUDA v2 路线不变。格式与兼容边界见 [Runtime §1](04-runtime-spec.md)。
- **分批独立于全表容量**：物理调度可有 2097152 个位置；每个 `hal.dispatch_range_async` 最多 262144 个位置，逐次累计记录最多 64 MiB。同卡合批达到预算时保留原 FIFO 依赖，跨卡合并会超限则保留原 join；初始化分批串接完成信号。全表的字节上限只计算实际存储的描述及索引，不能用展开后的总字节数拒绝可分批的计划。

**TODO — Phase 4：调度感知的显存分配（尚未实现）**

- [ ] 按每卡的队列依赖和整组通信完成点计算临时区的生存期，识别仅因复用同一段 scratch 而无法重叠的计算与通信。发送区的生存期须覆盖所有远端读者。
- [ ] 在每卡显存预算内比较两种布局：保留复用并串行执行，或为独立计算 U 分配不同区间，使其与通信 C 重叠。预算不足或无法证明安全时，保留原布局和等待边；不能消除真实数据依赖。
- [ ] 重新生成物理绑定并验证调度。用同一模型覆盖预算充足和受限两种情况，检查逐位正确性、每卡显存峰值、GPU 时间线重叠及稳态耗时，参照[当前验收基线](../../handoffs/cuda-async-scheduling.md)。

以下为更一般的规划目标。当前计算默认使用逻辑队列 0，参数复制默认用 1（不可用时用 0），Session P2P 用私有通信队列，**不是**公开队列 2。当前不对分片黑盒参数隐式 gather。

1. **队列划分**：每卡分配 `0=compute`、`1=copy`、`2=comm`（可映射到独立流或串行流）。
2. **显式静态 N 槽预取环（覆盖 `@evk` 与 `@raw/@coeff/@pt`）**：
   - CUDA 在简化后按真实 KeySwitch 读操作，按完整密钥身份和 `digit_id % G` 的 owner 汇总所需 digit 及有序目标基。嵌套 Q 链取该卡该 key 实际使用的最高层，保留完整 P；不按输出 Q 的分片位置截断目标基。以原始 digit、素数的目录顺序紧凑加载，对每个调用点重映射 digit、limb 下标及 stride。无活动 digit 的卡不加载该 key。`slot_bytes` 约束投影后的最大单卡字节数，不约束 EVK 源文件。此处完整 P 指选中方案的全部 P。CPU 按源文件的实际布局、原始 digit 与素数坐标取数；CUDA 从同一源进一步按真实用途投影。
   - `compile_stage2_cuda(..., parameter_residency="streaming")` 保留默认流式预取策略。`"resident"` 在投影和打包后为每个参数保留专用只读槽，仅在实际读取该参数的 rank 上于 Session 初始化时加载一次，不在推理图中加载或覆写。适用于单队列 HDS1 v2 和异步 v3/v4。槽数受 `num_slots` 和 4096 格式上限约束，单槽受 `slot_bytes` 约束，所有槽的每卡容量之和受可选的 `parameter_budget_bytes` 及目标显存剩余预算约束（不包括主机 staging）。显式常驻超限拒编，不静默改变策略。
   - `parameter_residency="auto"` 按每卡 `min(parameter_budget_bytes, memory_bytes - arena - workspace - persistent)` 离线决策（未给显式上限则仅用后者），同时遵守槽数上限。能全驻留则与 `resident` 相同；否则按打包后的使用频次、大小和序号决定优先级，为剩余参数预留可容纳同时读集合的流式槽。每个站点至多读取一个参数时，按流式槽内的连续使用段计次，不把同一明文 slab 的多次子视图读取算作多次上传；预算允许时分开 EVK 和明文槽，或对共享槽使用双缓冲。最低容量也不足时拒编。常驻槽和流式槽不重叠。它不查询部署机空闲显存，不保证最优命中率；需为驱动、其他进程等预留空间时请显式下调预算。CLI 对应 `hefra compile ... --parameter-residency auto --parameter-budget-bytes 402653184`（每卡 384 MiB 参数预算）。
   - 编译器根据每卡显存预算分配固定 $K$ 个 `!stream.resource<slot>`；
   - 每个 `stream.param.load(%dst_slot, %await_tp)` 显式绑定目标槽，其 `%await_tp` 必须 `join` 上一轮读取该槽的**全部**读者完成点（例如在线编码输入槽必须等最后一个读它的 encode dispatch 完才能覆写；PT 输出缓冲必须等所有密文消费者完才能复用）；
   - 在合法前提下将 `stream.param.load` 提前 1~2 步发射到 copy 队列 `[1]`，与 compute 队列 `[0]` 重叠。
3. **最终提交图无环检查（杜绝槽死锁！）**：
   - 将所有队列 FIFO 边、`load(evk/raw/coeff/pt) → dispatch → consumers` 边、跨卡/跨队列依赖边、以及 `old_reader → slot_overwrite` 边合并成最终提交有向图，运行拓扑排序判环；
   - 若因单次 `key_switch_inner` 同时读取行数超过槽数出现环：自动扩大槽布局，或将 `key_switch_inner` 拆成按 digit 分块累加 canonical partial（最后统一 `mod_down`）；若仍超出每卡显存预算则直接拒编该 Plan！
4. **每卡硬显存峰值校验、贪心 Arena 打包与 `dealloc` 下降语义**：
   - 按实际重叠生命周期计算每卡峰值：`external_io + persistent_tables(含 FFT/NTT 表) + K_prefetch_slots + transient_arena(含在线编码临时 workspace 与 PT 输出缓冲) + comm_buffers + library_workspace + safety_margin <= device_budget`（全机 pinned 池另算；禁止任何编码核在预算外临时动态申请大块 workspace）；
   - **`alloc / dealloc` 与输出所有权边界**：
     - 打包前，逻辑 `alloc / dealloc` 仅用于推导活跃区间；
     - 打包后，Arena `subview` 的**物理释放**被消除（复用关系已静态折算成偏移与跨队列显式依赖边，但句柄引用仍按常规 `ref_release` 清理）；根 Arena 与预取槽（`!stream.resource<slot>`）由 Session 启动第 4 步预分配并挂在 `vm.global.ref` 上，函数体内不再生成根 `alloc / dealloc`；
     - 函数入参为借用；返回给调用方的输出缓冲（`!stream.resource<external>`）与未打入根 Arena 的逃逸缓冲必须走独立 `hal.allocator.allocate / deallocate`，**严禁别名指向 Session 可复用的根 Arena 或预取槽**——VM 退栈前将输出的强引用移交调用方，仅当调用方与全部在途 `EventRecord::retained` 均释放后才真正物理回收；
   - `transient` 区间复用必须满足：**同队列 FIFO**，或跨队列存在显式 `happens-before` 依赖边（严禁仅凭线性 IR 位置复用跨队列区间！）；
   - `host_staged` 跨卡传输明确展开为 `D2H(src -> pinned_chunk) → chunk_ready → H2D(pinned_chunk -> dst) → chunk_free`。
5. **同步 `flow.ext_call` 展开**：在调用前强制插入必要分片 gather + D2H 拷贝 + `stream.timepoint.await`；返回的新 `HostView` 在后续异步 H2D 期间保持存活。

### 3.5 Pass 2.6 & 2.7（`stream → hal → vm`）与右侧 Native Codegen
- `stream.cmd.execute` → 一次性（one-shot）`hal.command_buffer` 录制与提交（显式传 `grid/block/smem`）；
- `stream.cmd.collective` → 单进程多卡成组调用 `hal.channel.collective_group`（按全局一致 `seq_id` 顺序）；
- `vm.rodata` 仅存轻量 `CryptoContext` 与素数种子；`vm.initializer` 按固定种子/原根派生并校验 NTT 与 BaseConv 常驻表。
- **右侧 Native Codegen**：
  - **CPU (`aot-cpu`)**：`linalg.generic` → `scf/vector/llvm` + 专用入口包装（把上游 `memref` 描述符适配为 [02-abi-spec.md](./02-abi-spec.md) 的 `HefraCpuKernelFn`），通过 LLVM `TargetMachine` 产 PIC `.o` 并离线链接成 `.so`（含导出表）；
  - **CUDA (`aot-cuda`)**：逐元素融合核（按 `residue_format` 支持 32-bit 的 64 位宽乘与 64-bit 的 128 位宽乘模约减 helper，并写入 `binding_format` 导出元数据）经 `linalg → gpu → nvvm → NVPTX` 产出 PTX，再由编译机锁定版 `ptxas` 离线编为目标精确 SM 的 `.cubin`；重算子直接校验并打包 `flow.extern_kernel` 的预编译 `.cubin`。
