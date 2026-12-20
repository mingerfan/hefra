# Astra-ArchReview｜E1–E4 编译再加速可行性评审

**裁决：冷编译先做 E1 的「两次验证、一次数值传播」，反复评测先复用已批准的 `.s1`，再做 E4 coeff Pack。不要直接删 D3 的第二次 Gate，不要新写 Q112，不要把 20 秒都算给 C2.5。**

评审锁定 `bf5e84e675f8d926576d93cc664feb54f623229d`。按要求只读核查代码、测试和现有记录；没有构建、运行编译或修改仓库。审查中外部 HEAD 已前进到 `f338d7d`，不并入基线。以下源码路径均相对仓库根；测量资料链接相对本报告。

## 1. 决策表

按本轮 ResNet-20 D3 的**可兑现节省 / 工程量 / 正确性与集成风险**排序。冷＝全新 Stage 1 + SM80 发布；热＝相同输入的独立进程重编，注明相对何种基线。秒数默认 `bf5e84e` J16，**除标为实测的原阶段外，净节省均为立项预算或条件算例，不是已测加速**。人日含实现与基本回归，不含排队、双卡大环及发布认证。

|序|决定|工作项|可兑现的量级 / 限制|工程量、风险|
|---|---|---|---|---|
|1|**做，立即**|E4 评测驱动按批准的 root 直接重开 `.s1`；复用同一工具链的静态 CUBIN 目录|若本来每轮重建，省掉实测 **179.205 s** 的 Stage 1；SM80 仍要独立验收。静态冷编 8.101 s，预计热省 6–8 s；已经命中的增量为 0|0.5–1 人日，低；只适合固定上游|
|2|**做，冷编第一**|E1 保留 final 结构/绑定验证，复用获胜 trial 数值结果|D3 上限 **36.612 s**，目标 20–30 s；若只优化无 Region 分支，本模型 **0 s**|5–9 人日，中高；先拆计时、双跑|
|3|**做**|E4 Stage 2 持久化 i64 coeff Pack，跨 SM 共用|全命中相对冷预编码目标 **16–23 s**，J8 约 28–35 s；冷路径可能略慢|5–9 人日，中；先可信本机|
|4|**做**|E1 单次编译内缓存 L0 纯模板构造、常量派生身份|冷约 **4–10 s** 待证，另看 RSS；不得重复记入 Gate 和 PT 首次编码|3–5 人日，低至中；先做不消除回调的版本|
|5|**做，正确性项**|E4 静态 CUBIN 传递依赖和真实工具身份|补键本身不提速，可能增开销；防止旧镜像误命中|2–4 人日，中；和第 1 项一起验|
|6|**做小实验**|E4/CPU：并行、按序交付已验证的 QP 快照；再决定是否存窄化结果|原阶段 14.952 s，首轮目标省 3–7 s；单独存窄化结果预期 0–3 s，也可能变慢|2–4 人日做流式对照，完整缓存另 4–7 人日|
|7|**推迟通用化**|E4 白名单 Stage 1 请求预索引；共享 PT 索引改造|对合格请求相对**已有 late hit**最多去掉约 62.832 s 的选案；当前动态 D3 默认 **0 s**。已有 PT 复用，先量共享缓存代价|预索引 6–12 人日，PT 优化 2–5 人日；高失效风险|
|8|**推迟**|E3 C2.5 单卡物理表直发；E4 整 slab CAS|C2.5 预计 **1–3 s**；slab 热约 0–3 s，按带宽可能负收益|各 6–12 / 4–8 人日；调度/数据完整性风险|
|9|**推迟**|E2 复用既有 CUDA 认证器的可选批后端|冷编仅在明确条件下可能省十余秒；全热几乎没有可替代算术，甚至倒退|3–5 人日测可行性；生产版约 3–6 人周，另有长期双平台成本|
|10|**推迟**|E3 S1-P1a 仅三个 C2S 私有体；整段 Bootstrap|前者约 1–3 s；后者假设敏感，约 3–8 s，均未实测|约 2–4 / 5–8+ 人周，高；须先有等价类审计|
|11|**否决本轮立项**|E1 整体向量化 `Map.apply`；删 D3 final Gate；任意 Python 回调预命中；另写 Q112；为编译速度上真 VM CALL|mask 单项先按 0–2 s 看；其余或违反契约，或收益对象错误|保留细计时、局部优化和长期架构议题|

**不能求和。** 直接复用 `.s1` 时，E1、Stage 1 预索引及 Stage 1 GPU 编码收益为零；coeff 命中也排除了同一批 E2 收益。J16 的一个实用热轮算例：上游已固定，SM80 原实测 94.010 s（含重开），减 coeff 16–23 s、静态镜像 6–8 s，约 **63–72 s**，尚未扣 QP、slab；首次生产 `.s1`、额外全量审计、冷文件系统和换内核导致的 miss 另算。若现有流水线已经只编 Stage 2，就不能再报省 179 s。

## 2. 计时证据和口径

- 用户给定的 [790ab25 主测及独立轻量复跑](../compiler_bench/compile_speedup_report.md)：188Server，N=65,536，D3，`canonical_u32_le`。**主测无内部探针**；下表前两列的子项是另一轮轻量复跑，绝不从主测减去复跑子项算 self。
- 审查期间已有 [bf5e84e 同机同模型复测](../compiler_bench_v2/compile_v2_report.md) 及 [B16 Stage 1](../compiler_bench_v2/results/B16-s1.json)、[SM80](../compiler_bench_v2/results/B16-80.json)、[B8 Stage 1](../compiler_bench_v2/results/B8-s1.json)、[SM80](../compiler_bench_v2/results/B8-80.json)。这是更接近实施起点的交叉校验，含粗粒度计时，每配置一次。不是此次审查发起的实验，也不是冷热 A/B。
- 两段口径＝`full.compile_graph` 的 `compile_s` + SM80 独立重开、冷 nvcc/ptxas、真实参数发布及写包。**不再加**夹具重载、单独重载或 SM70 plan-only。新 J16 `wall_s=185.746` 含额外重载，不能当作 Stage 1 的 179.205。整网用 225 个占位 EVK 身份，不是整网真卡验收；Q43 V100 烟测也不是离线 GPU 编码的验证。

|秒，整网|790 J8|790 J16|bf5 J8|bf5 J16|
|---|---:|---:|---:|---:|
|Stage 1 / SM80 主口径|292.259 / 126.415|270.546 / 103.997|182.820 / 105.347|179.205 / 94.010|
|两段合计|418.675|374.543|288.167|273.215|
|trace|14.197|14.404|17.713|18.203|
|`_select_plan` **含** trial|52.875|52.469|62.797|62.832|
|其中 trial Gate|28.008|27.531|37.629|37.093|
|final Gate|28.204|28.138|37.569|36.612|
|`convert_fhe_to_rns`|172.998|158.052|45.881|42.717|
|其中 `finish_templates` → 普通绑定 / QP 绑定|—|—|11.427 / 26.123|10.756 / 23.109|
|Stage 1 序列化|18.714|18.620|18.142|18.057|
|SM80 `stage_qp_plaintexts`|13.448|—|14.664|14.952|
|`simplify_rns` **含** `preencode_coeffs`|64.391 / 61.559|—|42.448 / 40.047|30.901 / 28.317|
|`finalize_cuda` / `_static_cuda` / `publish`|8.023 / 6.755 / 1.410|—|7.283 / 7.805 / 1.429|5.038 / 8.101 / 2.282|

旧 J16 没有取回 Stage 2 同档细分，不能把旧 J8 的 61.559 s 移植到新 J16。新 J16 两道 Gate 合计 73.706 s，占 27.0%，**最多消一遍**；选案扣 trial 是 25.739 s。旧新 Gate 相差明显，尚无同构建单因素证据能归因给 SIMD、Pack 或某一函数。两版整网均为 HDS1 v4、111,120 sites（1,695 init + 109,425 infer）、23,310 描述符；slab 108→52，非 EVK 共 6,712,197,120 B。旧版 SM80 和 P0 逐字节一致，不代表 `.s1` 根相等；新版分片不同，不能要求跨版 bundle 哈希相等。应在同一构建、相同缓存配置内验确定性。

## 3. E1｜复用数值传播，不复用授权

### 3.1 D3 第二次 Gate 不是一条重复语句

题中约第 376 行对应旧位置；`bf5e84e` 见 `python-core/stage1/native.py:141–207,292–425`。实际顺序是：

1. 每个 context / proposal / region / 自动 target 建独立 trial；`fhe_level_and_scale_plan` 生成新函数。`_native_c2s_plan.py:290–327` 的 `propose` 让候选在副本上 match，提取 Reference，检查 Witness 的线性项、PT 位移和 KS anchors；`spec.control(ctx, None, …)` 先生成**待实现**的定义。每站 `_update` 已改一次声明摘要。随后算 `bindings.origins`、全图 `plan_keyswitches`。
2. `native.py:188–191` 只有存在 Bootstrap trial 才跑完整 `verify_fhe_crypto_contract(..., warn=False)`。未通过的候选不能先执行 `implement`；只有 `PlanningUnsat` 可以换候选。普通无 trial 分支只有 `_hard_gate`，**没有可复用的完整 Analysis**。当前 `_select_plan` 甚至没有返回 trial 的分析结果。
3. `implement`（`_native_c2s_plan.py:261–289`）给每份唯一定义建立独立 RNS shell，验证真实 SSA、端口与实现摘要。`snapshot(main)==original` 只证明**扩展回调没有改主图**。随后是 L0 自己的写入：`Layer.control`（`_native_c2s.py:121–134`）把 `implementation_sha256` 放入 `definition_id` 的哈希；`_update` 以新 plan manifest 覆盖每个私有声明的 `_PROFILE`，`region_calls.definition_id` 跟着变；重建 `switches.sites`，把 pending scope 改到最终 symbol。**主函数算术 SSA 和调用端口通常不变，整个 Module、绑定表和 KS scope 确实改变。** 这一步不等于已把 54 个 RNS 调用插到主图；实体持久化在转换时。
4. 选案后还会形成最终 manifest、检查 storage、可能执行 `extra_passes` 和 `renumber`。本版 D3 明禁 extra passes，其他路径没有此保证。`cache_dir` 的现有 late hit 已在 `:396–400` 通过重验提前返回；miss 才在 `:401–403` 跑 final。`convert_fhe_to_rns:69–76` 还有 KS replay，但它不重做完整数值与诊断检查，不能拿来替代 final。

**合法复用条件：** 只把获胜 trial 的结果保存在同一次编译、同一个仍存活且未改写的 Module/Block 上。`_cpp_stage1.py:179–219` 的 bounds 以实际 `ir.Value` 为键，pending 也属于这次分析；同文本重新 parse、其他 Context、被替换的 SSA 都不能直接拿旧对象。必须证明实际操作数/使用、类型、属性、控制与区域顺序、输入 origins、完整上下文与安全策略、profile 与输入界逐位、raw 内容/形状/inline 性质、recipe anchors、custom-call 契约与授权、bootstrap 域及真实签名、KS 选择和影响误差的变更位图均相同。没有额外 pass、逃逸可写句柄或未界定回调的普通 Bootstrap 胜者，可在这些条件下直接重用；此快路本身不能覆盖 D3。不能以「都是 Unknown」「相同 Q6→Q24」「同一个 Python 对象」作为证明。

**D3 推荐设计：保留两个 Gate 入口，仅让 final 的数值传播有条件命中。**

- 先拆 `_begin_gate`、`_layout/result_type/materialize`、`plan_keyswitches(replay=…)`、C++ `hardGate`、数值遍历及 `_decode` 的独占时长。`_native_analysis.py:385–398,692–721`、`_cpp_stage1.py:106–177`、`src/Compiler/Stage1/Analyze.cpp:735–799` 显示一次计时包含上述多类工作。`cpp.analyze(hard=True)` 对带 sites/anchors 会退回，**不是现成的 D3 final 验证器**。不能把 36.612 s 全报作纯数值。
- 获胜 trial 保存编译内只读分析和冻结证据。final 仍运行注册 verifier、context/声明/使用顺序、`BootstrapSite.from_declaration`、来源、真实签名、Reference/Witness/实现和最终 KS 全表重放。只允许已核验的 pending→final 定义映射、对应声明摘要、scope 精确一一替换；独立比较其他字段、source ID、site 顺序、multiplicity、选择与主图 `changes` 不变。结合未改动的主函数与数值控制参数，才重用 bounds、pending、结论与首条诊断。`_layout`/`_recipes`/KS 结果应从最终对象重建，不能只比较旧快照与旧快照。`RealRefresh.cpp:24` 的 rewrite 是 no-op，对后续 D3 绑定不提供任何保证。
- 由于 trial `warn=False`，必须在原 final miss 位置按原条件**只发一次** `NumericWarning`，保留 warnings-as-errors、失败顺序、`Unknown` 和 conditional status。失败候选不发，已有 late hit 不新增。`_native_artifact.py:1255–1262` 消费 pending/结论/诊断，不能只返回布尔值。
- 无完整 trial、候选回退、extra pass/renumber、可变输入、重解析、非白名单扩展、控制不一致或无法证明身份：走原完整 final。验证已发现非法修改直接报错，不能用 fallback 抹去错误。不得把 `implement` 提到首道 Gate 之前、跳过安全检查或削弱 Gate 1B。`tests/test_cpp_c1_stage1.py:309–349` 明确计数 D3 两次 `verify_fhe_crypto_contract`；保留双入口，新增数值遍历计数与 shadow `same_analysis`，不靠删测试放行。

收益条件：若 final 的重验与证据比较耗 6–16 s，J16 净省约 20–30 s，旧 790 上界仅 28.138 s；若重验本身很重，先优化下述纯重放，不许为追秒数放宽等价条件。

### 3.2 18 站：能证明哪些秒数，不能证明哪些

**没有 `790ab25` 或 `bf5e84e` 这三个函数的独立计时。** 两轮计时器都没包到该粒度。唯一直接细分见 [P0 历史剖析，c7c2c0b](../p0_profile/p0_profile_report.md) 的 B1；下表是**历史 inclusive / self**，非新版实测：

|函数|历史次数|历史秒|为什么不能相加、乘 18 或外推|
|---|---:|---:|---|
|`BootstrapPlan.freeze`|18|22.068 / 0.068|含 build、两次 inspect、rewrite、快照、常量摘要|
|`S2CFirst.build`|18|11.188 / 3.688|在 freeze 内，含对角线、MLIR 发射和内部 hard gate|
|`BootstrapPlan.materialize`|54|37.066 / 0.046|两道 Gate 的 `result_type` 及转换时 `inline`；多处重放，非全在 convert|
|`_constants`|72|34.003 / 0.173|嵌在上面两类中；本版已有每编译 scope 的精确值缓存，不能再收回旧 34 s|

当前单个成功 trial、非 shadow 的 18/54 是调用链预期，不是本轮探针计数。`_native_bootstrap.py:161–184`、`_native_bootstrap_plan.py:116–215,275–300`、`_native_s2c_first.py:174–315` 可复核。KS walk 还会单独 parse `plan.body` 并 `region.replay`，不是每次 parse 都计入 materialize。**当前能实测约束的范围**：J16 选案扣 trial 只剩 25.739 s，里面还有外层规划、propose、KS 和 implement；`finish_templates` 39.623 s 扣两批绑定只剩 5.758 s。J16 普通 `bind_constants` 18 次合计 10.756，首次 6.683，后 17 次合计 **4.073 s**；J8 首次 7.407，后续合计 4.020 s。`bind_qp` 只有三次，J16 为 4.976 + 8.946 + 9.187 s。每站普通 199 引用，3,582 次只对应 199 份普通内容；另有 **158** 份 QP，由 3 份定义各绑定一次。重复普通绑定就算全免费，也拿不到首站和 QP 的 29.8 s。

**实施边界：**

- 首选在 `inspect_scope`/trial 内缓存 **rewrite 之前**的 L0 `S2CFirst.build` 快照字节、不可变 literals、理想表达式、常量摘要和纯布局。键含完整 context/N/有序 Q/P、输入端口 kind/domain/level/basis/keyset/ncomp/scale bits、目标、lift、内部 numeric profile、模板/投影/K/recovery/recipe 与实现版本。每次照跑站点 `check`。若缓存 rewrite 后的 body/schedule/keys/pre_steps，另须完整策略/选项/实现身份且明确纯；任意外部 pass 仍按原次数在新副本上执行并验签。`_series` 已有 LRU，`_constants` 已按 bytes 和 `<dd` 位串缓存一份，仍可能付出重复大 bytes 比较及 `stage_templates._key` 重哈希；进一步共享**不可变字节**可同时减少常驻内存，实测峰值再确认。
- `materialize` 不是反序列化而已：有 hard gate、`_inspect`、常量校验及 `Region.replay`。只可对完整冻结体与对应 proof 输入缓存纯检查结论，区分 propose/implemented 两种记录，不能跨可变字典共享授权。`detach`、annotate、转换、替换 uses、move 都会破坏对象，必须给每个消费者独立 IR。先不跳站点 witness/match/implement；D3 已按定义去重 implement。
- 逐站重新分配 `private_symbol/site_id`、声明与 plan digest、实际调用顺序/输入 `input_origins`、入口界、scope、SSA 映射、跨键 lift、全图 KS `site_id/source_value_id`、inner 顺序以及实例计数。`_native_keyswitch_plan.py:130–231` 的普通/跨键来源是全局 fresh，定义尾表的 source 则是局部 witness anchor，不能把后者错误地重新全局编号。可缓存局部关系，不能复用已绑定的第一站表。`full.py:174–220,235–253` 及历史 audit 中 18 个入口幅值并不相同。
- 第一个试验只计 build/diagonals、freeze 排除 build、materialize 按调用方、`_constants` 比较/哈希、region replay、KS walk、后 17 次普通 PT key 时间。历史 build 的 17/18 约 10.57 s **只是历史比例参考**。若新版本净省不足 3 s 且 RSS 不降，不扩展为跨进程模板缓存。

### 3.3 `packing.Map.apply`：不是一个 14 秒的 Python 数值循环

`benchmarks/resnet20_native/packing.py:26–58,68–78` 已经 `np.zeros` + 索引批量写权重，按需逐张生成。`Slots` 是 NumPy 参考执行；trace 用 DSL，`ops.encode` 建 IR，不是在这里跑离线 Q112。`python-core/dsl/native.py:258–277,345–395` 还做 f64 字节化、哈希、入库和 `const_raw/encode`；其余循环处理 baby 轮转复用、giant 组边界和顺序累加。14.404 s 是旧 **整个 trace**，新版是 18.203 s；P0 27 次 `Map.apply` self 24.118 s 也含未单独包围的 DSL 与 mask，不是 mask 独占。无法从现有材料断言哪一项第一。

不改计算顺序；一次堆叠 7,474 张满长 mask 就约 1.825 GiB，另有 bytes 副本与原始模型。先拆 `masks`、`_as_raw/const_raw`、store、MLIR emission；仅当纯 mask 超过约 3 s 才试按组小批 scatter 或预制不变索引。必须保持覆盖次序、±0、dtype、raw_id/哈希、轮转/累加与 rescale 顺序，核对 trace 和 `.s1`。**否决把整段向量化当成 14–18 s 收益。**

## 4. E2｜已有精确 CUDA 实现，缺的是合算的离线批处理

### 4.1 位精度可行，不能用近似 FFT 替换认证

`runtime/include/hefra_rt/rns_kernels.h:34–53,495–550,556–700` 为 CPU/CUDA 共用契约和实现。`runtime/src/rns_cpu.cpp:332–414,447–520` 已有 AVX2 与标量分派。输入按 binary64 位和最大指数归一化，pow5 槽位置和共轭补全固定；Q112 复数用两个有符号 128 位数。乘法按绝对值拆 56 位 limb，保留低乘积进位，再恢复符号向零截断；不能直接做溢出的 128×128 乘法，也不能把负奇数 `/2` 换成算术右移。每级蝶形归一化，注释给的误差界为 `E < 2 + 260 log₂N` 个 Q112 单位，N=65,536 是 16 级、界 4,162，**不是所有半整数都能由快路决定**。最终以精确 binary64 scale 做一次 nearest-even，歧义项用 128→4096 fractional bits 的有向包围；非有限、无效 scale、确定 i64 越界与无法认证要保持可区分的失败语义，不能返回近似值。

- `runtime/cuda/rns_cuda.cu:227–300,514–540,599–737` 已支持 `ONLINE_ENCODE`、`out1` i64 及 `COEFF_TO_NTT`，N 上限恰为 65,536，检查真实 SASS 和 context。按级发射 FFT，使用全局工作区；一份复数向量 **2 MiB**，不是塞进单块 shared memory。NTT 分 tile（至多 1,024 words），另需 roots、slot map、twiddle、模数表、pending、coeff、输出与重放缓冲。128 位展开、寄存器压力、慢路分歧和暂存分配影响吞吐，不是缺少数学算法。
- CUDA RNS API **同步返回**：每份至少 16 个 FFT 阶段，单这部分 7,474 份就是 119,584 次 launch；还分配工作区、回取状态并同步、按需 refine、做 NTT、再同步。`runtime/cuda/rns_dispatch_kernels.cu:46–47,551–574,608` 的静态 dispatch 是另一条入口：实数 pad，慢路 `im=nullptr`，`coeff_to_ntt` 单核只做系数映射，仍需后续 NTT；不能当作完整实/复离线 API。Phase 3 的 7,474 次、A800 **36.247 ms** 是推理内该单核，不是 7,474 次离线 FFT 的速度。
- `src/Compiler/Offline/Encode.cpp:85–199`：紧凑 real 零填充而非广播，complex 交错转平面。当前 Stage 2 coeff 任务用一个 prime，`out1` 才是要保存的 i64，`out` 的整行 NTT 被丢弃；CPU 可先试私有 coeff-only 快路，仍保留输入/上下文校验和原认证。QP 要证明容量与峰值、对联合 Q/P 做 `COEFF_TO_NTT` 重放且逐字节相等、逐行合法余数；标量走 APInt，不能强塞 i64。`Batch.cpp:134–186,299–345` 还承担去重、原序、最小错误 ordinal、SHA、**最终输出字节**全零检测和私有 FD 写入；不能用 raw 全零或单个模数下的零代替 i64 全零，也不能让失败批次发布半份索引。

### 4.2 I/O 与净收益：PCIe 不是唯一问题

|本模型一轮|主机→设备|设备→主机（最少有效结果）|
|---|---:|---:|
|Stage 2 应用 coeff|`7474 × 32768 × 8`，满槽上限 **1.825 GiB**|`7474 × 65536 × 8`，**3.649 GiB** i64，不是全 basis PT|
|Stage 1 三定义 QP|158 份 complex128 满槽约 **0.077 GiB**|`(32×54 + 63×53 + 63×52) × 65536 × 8` = **4,374,134,784 B = 4.074 GiB**；Stage 2 窄化后 2.037 GiB|

两行合计约 9.63 GiB。假设单向有效 10–12 GiB/s、串行传输，约 **0.80–0.96 s**，若只有 6 GiB/s 约 1.60 s；是条件算例，非 188 实测。未含首建表、额外回读、普通模板、pageable 中转、进程间复制、SHA、写盘与重放。若在主机比对第二份 QP，再多约 4.07 GiB；受控设备端逐字比较可以只回状态和一份输出。两阶段是独立进程，不能假定只付一次冷启动。`hefra_rns_cuda_metrics` 也不含调用者安排的 H2D/D2H。GPU 不能省掉 Stage 2 `stage_qp_plaintexts` 的源读取和验收。

**端到端预算：** 新 J16 可瞄准的两块 inclusive 只是 `28.317 + 23.109 = 51.426 s`（J8 为 66.170 s），包括不可卸载的主机工作；普通首站 6.683 s 另含 scalar/绑定，未计入。令 `f` 为实测可替代计算占比，`r` 为含 launch/同步的 GPU 对当前多核 CPU 的计算加速比，`H` 为新增启动、传输、跨进程和缓冲成本，净省 `51.426 f (1−1/r)−H`。例如 `f=0.60,r=3,H=3 s` 得 **17.6 s**，约占 273.215 s 的 6.4%；若 `f=0.4,r=1.3,H=5 s` 则**倒退约 0.25 s**。这些参数均未测，不能承诺固定收益。只做 coeff 时相同乐观参数也仅约 8.3 s；全热命中不应初始化 CUDA。优先 CPU/Pack/CAS，冷 miss 占比足够高再开 GPU 试验。

**部署与故障隔离：** 顶层 `CMakeLists.txt:90–96` 对 Python bundle 明确 `HEFRA_ENABLE_CUDA OFF`，不是简单加一个 enum 就能调设备版。保留无 driver 的默认 Wheel、CPU 完整路径和离线交叉编译；仅显式 opt-in 的独立、带版本的 worker/插件加载已批准的 CUDA runtime，避免把第二个同名 runtime/registry 注入 Python 进程，不依赖源码树。初始化前由调度侧排除 188Server **物理 GPU 0**，仅允许健康空闲 1/2/3 的完整 UUID，先绑定 `CUDA_VISIBLE_DEVICES` 再启动新进程，核验仅一张可见且 UUID/SM 一致；此时逻辑 0 不是物理 0。前后核对 volatile/aggregate uncorrected ECC=0，禁止回退到默认卡。无合格设备走 CPU；ECC/Xid/超时/设备丢失隔离进程，丢弃未提交结果，按策略整批 CPU 重做或明确失败；数据不合法、重放不等、shadow 差异不得静默掩盖。禁止与 Phase 4 真卡计时抢设备。

如要解锁：先用既有 API 做小范围**全链路**对照，分别测冷初始化、建表、同步、批宽、慢路率、显存、I/O、真实发布，比较 CPU scalar/AVX2/GPU 的 i64、u32/u64、zero、hash、错误及 QP root。覆盖 ±半整数、次正规、非有限、极端 scale、`INT64_MIN`、全零、短实槽、复槽、N=65,536、Q/P 和资源失败。已有 `runtime/tests/test_rns_cuda.cu:333–446,589–678` 很有价值，但不证明离线批处理已通过。建议只有冷编反复净省 ≥15 s、无热轮/CPU 退化且确有高 miss 负载才做持久 workspace、跨任务批维和批量状态回收。**否决第二套数值实现，推迟可选后端。**

## 5. E3｜物理 MLIR 和子程序都不是 20 秒的免费午餐

### 5.1 C2.5 的真实作用域

|阶段|790 J8 秒|bf5 J16 秒|当前在做什么|窄义 C2.5 能否消掉|
|---|---:|---:|---|---|
|`to_stream`|9.809|9.870|**逻辑** Flow→Stream；Python 扫参数引用、路由、canonical PT、打包控制，C++ 建 IR、活跃期与 arena，返回 bytecode 再 parse|否|
|`to_hal`|2.336|2.338|第一套**逻辑** Stream→HAL，已有原生路径|否|
|`_resolve`|0.912|0.911|从逻辑 HAL 实际操作数/符号重建绑定、结果与几何，非后面的 async `_resolve`|否|
|`plan_rank_sites`|1.996|1.954|rank、view、workspace/persistent、CUDA recipe 与站点展开|否，物理计划仍需生成|
|`scheduled_stream`|4.033|4.182|先 `schedule()` 建边、切批、wait、版本，再造**物理** Stream 骨架和 dispatch|只能省后半|
|`lower_schedule`|1.065|1.074|物理 HAL、capture/依赖验证、异步 VM 命令及队列|只能省物化/往返，不省证明义务|

旧版这六项约 20.15 s＝逻辑 **13.06** + 站点 **2.00** + 物理相关 **5.10**。新版 J16 物理两项 **5.256 s**（约总编译 1.9%）是这六项中可触及的**毛池**，不是净省；`_link_async_schedule` 在表外，另计才能申领。新版 J8 对应 5.237 s。`_cuda_bundle` 已含 `_resolve`、`finalize_cuda`、plan、scheduled、lower、镜像和 emit；不得再加父层。

源码证据：`python-core/stage2/native.py:199–304,490–566`、`_native_stream.py:175–189`、`_cpp_physical.py:104–214,258–349`。当前单卡 CUDA、reusable slots、无 externals、非强制单工作组、无逻辑 slot_bytes 时走原生 `C2L1`，否则有 Python oracle；不能说 9.8 s 都是 Python 造逻辑 op。`src/Compiler/Physical/{Entry,Logical,Index,Resolve,CudaPlan,Scheduled,HdsEmit}.cpp` 已分别承担多段工作。`_native_async_stream.py:136–171` 先在 Python 调 `schedule`，单卡、推理 ≥128 sites 且仅 load/dispatch 才让 `C2S1` 填充骨架；`_native_async_hal.py:68–76,265–488` 仍校验和下降，`C2V1` 是 capture 检查，不是表直发。

**最小可行版本**：保留逻辑 HAL 与 rank 计划，单卡 resident、静态、无外部调用/collective、无 dump 时，把已有 batches/terminal/sites/init/mappings 转成不可变调度表；独立 verifier 从实际 bindings 复算读写集、span/别名、param 版本与最后读者、FIFO/wait/signal/fence 生命周期、init 与 infer 覆盖、HDS range 限额及 queue。改 `native.py:143–196` 的 `_link_async_schedule`，它今天直接遍历 physical HAL，不能简单返回 `None`。沿用 HDS/VM 发射；dump 可重建，shadow 对拍，复杂路径显式回旧逻辑。不能用调度器自己填的 `read_slots` 证明自己。净省预期 1–3 s；先分别量 `schedule`、骨架、C2S1/parse、HAL、resolve/link。若目标是逻辑 13 s，应另案查 `_cpp_physical.stream` 的参数扫描/查表、C++ 构造与 bytecode 往返，不能挂名 C2.5。

### 5.2 S1-P1a ≠ HVM1 CALL

`_native_c2s.py:20–65,92–125` 在已重新验证的工件上做 54 次 `_clone`，每次新 SSA，包括 PT、EVK refs；检查绑定顺序、删除定义、用实例 marker 防跨区 CSE，再证封闭。**三份私有体只覆盖 C2S 三层，连 caller rescale 都不在私有体里**。18 次完整刷新不是 18 个现成的相同可调用子程序。

- **仅 C2S**：P0 `_clone` 54 次、24,462 ops、inclusive 0.715 s，等成本只留三次约 `0.715×17/18=0.675 s`，不是当前实测。新版四项取消/收缩/outline 合计约 0.915 s；`simplify_rns` 去掉 coeff 也只余 2.585 s，均是全图。按展开后约 17 万 op、约 23,103 个重复 body op 粗摊，若 15 s 的逻辑/站点工作完全按 op 比例分摊，也只约 2 s，且全局调度与重定位仍要做。故完整 P1a 先按 **1–3 s** 筛选；只改 clone 预计不足 1 s。不能按 54→3 去乘 QP、coeff、镜像或总编译时间。
- **整段 Bootstrap**：还需从 Gate 1B 可信边界证明 S2C、SSE 跨键/raise、三层 C2S、外部重缩放、EvalMod 和尾部恢复闭合；比较有序端口、常量、KS/EVK、scale、placement、scratch、alias、残差跨区活跃和同步。旧 6g 刷新约占推理站点 53%，不是当前融合后分布。若新版可复用的局部工作占 15–20 s 池的 30–50%，理论毛额约 4–9 s，重定位后暂按 **3–8 s**，证不出等价可为零。必须先重算新版各区等价类、拒绝原因和动态权重；不能从 Q6→Q24 同型直接推断，更不能预告 3 万 sites 或 5×。
- **P1a 正确落点**在 `expand_c2s` 前，每类独立单 host 子模块只做一次 C3/C2 局部 plan，外层依读写摘要做全局 liveness，按实例重绑定、重定位并平铺回原 HDS，保留真 caller 边界、动态次数、顺序及外层剩余用户。首版不改 Runtime，不承诺包缩小或推理更快。`VM_CODE` 在新 B8 audit 只有 7,569 B，HDS 已用 v4 字典；111,120 sites 不等于 111,120 条 VM 指令。
- **P1b 才是 VM CALL**。`runtime/include/hefra_rt/vm.h:110`、`runtime/src/vm.cpp:714,1083` 已有 CALL=14 和局部寄存器帧；没有自动重定位的设备 arena 栈帧。`_native_vm.build_vm`、`_native_emit.py:146–174` 假定单导出函数，`_link_async_schedule` 要求连续恰好覆盖一次，HDS subspan 已绝对绑定，RETURN 也不代表设备完成。真共享要处理固定帧或 D2D 桥接、调用/寄存器预算、跨调用 fence、静态存储和动态执行两套验收，且可能拆坏 Graph 捕获范围。本轮不立项。参见 `docs/roadmap/compiler-cpp-rewrite-plan.md` §5，不沿用旧 backlog 的乐观预测。

## 6. E4｜先明确缓存的是请求、派生值，还是发布布局

### 6.1 Stage 1：有 late cache，没有可授权的 request→result 证明

`native.py:250–344,384–438` 先 trace、host 与 inline、核 raw，再 `_select_plan`、运行 pass，最后才有 selected context、最终 plans/regions/KS 和 `stage1_key`。`_native_identity:110–128` 哈希 registration、CAPI、扩展 DSO，不等于所有 Python 生产者、配置和 runtime 编码实现的身份。`_check_cached:130–139` 依赖本次实际生成的最终计划；`_publish:81–107` 在命中时还验 QP、链接 payload/复制控制、必要时 repack、重开验证。**不能前移一行 `if dest.exists()` 就完事。** `full.py:84–104` 的整网夹具未启用共享 Stage 1 cache；共享模式 staging 走 `ContentStore` + `StatIndex`，私有模式才直接用 `PackWriter`，不能假定打开共享目录仍保有相同冷写成本。

1. **先做显式 pin**：固定模型、上游配置和已批准来源的 root，驱动直接向 Stage 2 交不可变 `.s1`，重开时核对预期 root、research 授权及 payload。避免每个 SM 反复 trace/选案；只有用户要重新执行源或校验候选时才走编译入口。这不是透明命中，源/权重/策略变了必须重新批准，不能让缓存目录自己声明“当前正确根”。
2. **预索引最早的通用安全位置**是 trace/host/expand、实际 raw 快照及请求规范化之后，选案之前；更早需要另一个受控、确定性源生产者协议。`request_sha` 按版本和命名空间绑定：规范化 IR 与 raw_id 映射、顺序、dtype/shape/长度/全 SHA、inline vs file，输入名和实际界、profile 全字段/浮点位串、host pipeline、按序候选 context 全配置/安全策略、recipe 和自定义 contract/实现、bootstrap/KS/passes/options/候选顺序、storage、D3 policy、research、v1/v2/neg、规划/分析/RN64/encoder 版本、构建/扩展/相关 Python 或已发布 producer 实现及影响语义的环境。不能预知的选中项、自动目标、最终 scope 属于**结果证据**，不能偷用首个 context 的选择。线程数和无语义差别的物理布局不必污染逻辑键，命中后仍尊重请求的布局。
3. **只对白名单、封闭、无副作用、可稳定版本化的生产者开启**。当前 D3 是 `TripleDouble()` Python 候选，任意 match/witness/implement、动态 recipe/host、未登记 pass 或可读任意外部状态的扩展都不得跳过；同名、`repr`、源码片段或 DSO 哈希都不证明纯度。`tests/test_region_c2s_lowering.py:593–629` 明确要求两轮都收到 decline/witness/implementation，坏实现即使已有缓存也必须拒绝。对当前模型，除非另立显式受控 producer 契约，预索引快路应禁用。
4. **命中仍核验**：受信记录 `request_sha → {final_stage1_key, root_digest, 选案/计划证据摘要, 版本}`，对请求重新派生可验证的 final key，核 storage/KS/plans/regions（含 witness）和绑定链，按版本走独立 verifier、`_check_cached` 等价检查及原发布重验。不能让期待值和实测值都抄自同一个 manifest。`cache.py:897–905` 的 root 哈希控制与引用，`ContentStore.validate:526–549` 主要核类型/长度/范围，**不是 payload SHA**。本地可信源才允许已有 `StatIndex` 的 racy-window 快路；不可信输入要稳定 FD 快照、读前后身份与长度检查、实际字节哈希，拒绝符号链接、重定向和同长篡改。共享/远端必须有独立批准根或认证索引并全验，摘要不能证明生产者授权。

当前命中仍会花 trace、选案、重开与发布。只增加受控预索引相对 late hit 的主要机会是 J16 的 **62.832 s（含 trial）**，不是再加 36.612 s、转换和序列化；后者本来已经绕过。`verify_rns_artifact`、`verify_qp_store` 等不能免费消失。直接 pin 与预索引是两条路径，不是叠加收益。

### 6.2 Stage 1 PT 与 Stage 2 coeff：复用已有组件，勿共享可变 Pack

**Stage 1 已有 PT 派生缓存。** `_native_offline.py:25–123,155–218` 在共享模式下用 `.offline-v1`、固定顺序 stripe 锁、只读记录、长度和 SHA；私有 Pack 仅按编译 scope 记已完成句柄。`_key` 已绑定 context、N、recipe、kind、Q/P、scale bits、宽度、布局、complex/replay、literal SHA。`stage_templates` 在发布前校验有序 QP root；`tests/test_cpp_s2_offline.py:261–291` 已覆盖 root 与不同 Stage 1 key 复用。`bind_qp` 同走此路。共享模式命中还可能逐站复读普通 PT 做 `verify_blob`，需计实际读取 GiB 和锁等待，**可能比私有 Pack 更慢**。优先做可信不可变快照的一次验证、句柄复用和按 ordinal 流式组包，不要新建第二套 QP 编码索引。首站普通 + 三定义 QP 实测池 29.792 s，热收益必扣验 SHA、组包、fsync；固定 `.s1` 时本项为零。

**Stage 2 真缺的是跨进程 coeff。** `native.py:519–525` 没把 `cache_dir` 传给 `ParamPlanner`；`_native_params.py:377–434,636–829` 只有 `_encodes/_coeff_zero/_payloads` 和私有 spool。`param_store_dir` 是目标发布，不是派生索引。`preencode_coeffs` 已按 route/raw SHA/scale 去重，批宽 ≤256；大批 native 输出仍用每 task 临时 FD，不等于 `.s1` 已 Pack 就已有 coeff Pack。`_native_simplify.py:21,99` 在死代码清理和分配 mount 前使用 `encodes_zero`，错误 zero flag 会**改图**。

建议最小实现：

- 仅在显式共享 `cache_dir` 下给 planner 独立命名空间，保持 plan-only、无目录、CPU 和 shadow 语义；同 SM 或不同 SM 都可复用同一确定性 i64 值。依 `cache.py:908–927` 的 `coeff_key` 绑定已验 raw SHA、dtype/shape、上下文（含 N）、slot_map、scale bits、编码约定/认证版本和 i64 LE；只在已证明 basis 无关的 coeff 路径省略目标 basis/SM。仍检查 route、basis、容量与源字节；不能把现在 `_coeff_batch` 才做的 `_raw_bytes` 核验移进 miss 分支。`raw` 和 `pt` 不能误走 coeff 命中。
- 派生键 → `{长度=N×8, 内容 SHA, 不可变 pack generation/extent}`；命中校源、区间和 payload SHA，zero 由核验后的内容或与固定长度全零摘要比对得到。按既有顺序回填 `_encodes`、`_coeff_zero`、descriptor、`_payloads`，只向 native 批后端交 misses，错误映射回原 ordinal，shadow 仍实算；先确认整个批次再可见。保持首次活跃使用才分配 ordinal。`_verified_bytes` 已接受 `BlobRange`，避免整包驻留或每命中一次展开文件；读/哈希若能合并就不要再做第三遍。
- `PackWriter:264–355` 是**新私有目录单写者**，不能让多进程追加同一 `pack-index.json`。各自临时 generation，固定顺序锁或按键仲裁，核 SHA 后 fsync 数据、封只读分片与索引、原子发布、最后发布派生映射并同步目录；同 key 不同 SHA 拒绝，竞态赢家也重验。版本化索引验 offset+length 溢出、重叠、目录逃逸、截断和悬垂，活动读者租约阻止 GC，崩溃后回收孤儿。分片有界，遵守内存、FD、io_depth，避免 7,474 个同步小文件。只在受信本机使用无签名映射，远端不能仅靠自洽 SHA 授权派生关系。
- **热收益条件**：若读取/校验约 1.825 GiB raw、3.649 GiB coeff、索引与回填共需 5–12 s，J16 省 `28.317−(5..12)`≈16–23 s，J8 省 28–35 s；保留后续 `finalize_cuda` 的原账。要求测冷填充、全热、部分权重改变、跨 SM、冷页缓存、并发重编。热 hit 成本若接近原算术就停，不能拿旧 61.559 s 作为承诺。

### 6.3 QP、slab 与静态镜像的边界

**QP staging 不是二次编码。** `_native_c2s.py:209–229` 按已复核定义和有序 root 取 158 个 handle，串行读取并 SHA-256 核验 u64 源；`_native_params.py:436–505` 让 worker 对每 limb 检 `max < q`，按目标宽度窄化、哈希，按序写一个私有快照。故 14.952 s 仍可能大半是串行源校验。建议沿用 `_cpp_stage1.py:245–283` 的有界并发思路，但要把**刚核过的同一份字节**交给消费方，不能验证后按名字重开；按原序报告首错，受内存和 I/O 深度约束。先量源读/hash、窄化、输出 hash 和 spool。只存 u32 副本仍须验证当前 u64 来源和派生关系，还多读 2.037 GiB；u64 目标更无第二次转码可省。若做 PT 缓存，普通 i64→PT 用 `pt_key` 加有序 prime IDs、域、格式和布局；QP/宽整数另以源摘要、批准 recipe/定义和有序根、Q/P、scale、预旋转、canonical/Replay 版本、目标宽度及布局建键，不伪造 i64 key，不允许取模掩盖坏 residue。

**slab CAS 排后。** `finalize_cuda:835–981` 按实际 first-use、投影、去重、rank slices、对齐与大小装配，plan-only 也验 payload；`publish:983+` 对已有目标核 SHA。J16 `5.038+2.282=7.320 s` 只是整个池，含预算/布局、必要验证和清理；现有目录命中也要读约 6.25 GiB。真要复用，键至少含有序 item 身份/内容/描述、切片、offset/length、rank/striping、宽度、padding/对齐、分片阈值及布局版本；内容 SHA 仍为 wire 身份，逻辑 layout 与物理文件分离。仅完整不可变 slab 可同盘硬链，不能把 `BlobRange` 所在整片当单对象。EVK 是授权内容 ID 和 mount 要求，不能从缓存代替供钥回调。108→52 的现成跨版实例正说明相同逻辑内容不保证相同分片。

**静态 CUBIN 已默认缓存。** `stage2/native.py:63–134,349–355`：`<cache_dir>/cuda-kernels`，未给目录则 `${XDG_CACHE_HOME:-~/.cache}/hefra/cuda-kernels`。已含 nvcc 和可选 `HEFRA_PTXAS` 解析路径/版本、参数（含 SM/适用的 `HEFRA_U32_BITS`）、`.cu`、sidecar、`rns_kernels.h`、`runtime.h`、存在时 `rns_u32.h`；命中核镜像 SHA 并重跑 `audit_cuda_cubin`。两轮评测故意用**每次独立空缓存**，所以出现 6.755 / 8.101 s。共享同一目录即可验证热收益，换 SM、改源码/sidecar 必 miss；不等于无需 nvcc、版本查询和 SDK，也不涵盖所有动态生成镜像。

补键重点：用实际编译参数解析预处理依赖闭包或不可变 SDK 内容清单；`runtime/include/hefra_rt/runtime.h:17–24` 的 `__has_include("hefra/DispatchABI.h")`、`ExtFunc.h` **连从缺失变存在也会改输入**，还包括 CUDA/system headers、include 顺序、宏及 nvcc 注入参数。仅复查上次命中的头列表抓不住新增遮蔽头。冻结或净化环境，绑定实际工具二进制/前端、隐式或显式 ptxas、两段完整 argv、目标/ABI/格式/审计版本；编译和 fingerprint 使用同一快照。索引并发无覆盖冲突、坏引用不加载、命中保持原审计。该改动是正确性投入，不应再额外记 8 s。

## 7. 与 Phase 4 C/D 并行及验收门禁

以 Graph/R3（`f338d7d`）和 Kernels/R1+R2a（`b728e25`）的写集为准；区分文件冲突与产物/性能依赖。

|任务|Graph：`runtime/src/c_api.cpp`、私有头、runtime CMake/测试|Kernels：dispatch `.cu/.meta`、Stage 2 fusion/kernels/VM/stream/async_schedule、`Physical/CudaPlan.cpp`|
|---|---|---|
|E1、Stage 1 pin/预索引|可并行|可并行；扩展/CAPI 重建改变指纹时重新确认上游 root，不能跨构建硬命中|
|E4 coeff、QP 读取、静态缓存补键|可并行|可并行开发 `cache.py`、`_native_params.py` 和 `stage2/native.py`，不改 kernel/sidecar；内核定版后重建镜像、检验 miss 和 bundle；同文件接线由一人集成|
|E2 worker 原型|只做独立 worker、不要改 runtime 共用构建与 ABI；不共享设备时段|`rns_cuda.cu` 与 `rns_dispatch_kernels.cu` 不是同文件；若复用 dispatch、改共用头、表或 meta 则串行。双卡基线不要与编译 GPU 同跑|
|E3 C2.5 / P1a / 真 CALL|理论可做只读归因；改变 range、静态常量、resident 或提交次数会影响捕获，需重验|**先冻结再实施**，直接或语义重叠 `_native_stream/_native_async_schedule/_native_vm`、站点拆分、workspace、`CudaPlan.cpp`。旧站点统计不能套到新融合|

建议三个串行验收点：

1. **先量清楚**：固定源码和 DSO、模型、工具链、输入、目标与缓存配置，J8/J16 至少三次独立进程，报中位数与范围、RSS、字节/文件/FD、冷填充与真热命中。另列细探针的 parent/self、候选数及 cache hit/miss；不要把 OS 页缓存当持久命中。Gate 与模板细计时是第一批必须补的证据。
2. **语义验收**：Python/native/shadow 对拍。重点回归 `tests/test_cpp_c1_stage1.py`、`test_region_c2s_lowering.py`、`test_b466_6g_multisite.py`、`test_cpp_s2_{offline,stage2}.py`、`test_cache.py`、`test_cpp_c2_physical.py`。增加改站点来源、scope、witness、签名、raw 同长篡改、伪 zero、错误 offset、换 SDK/工具/环境、动态回调、并发写冲突与断写恢复。相同构建、模式和目标下要求 MLIR verify、独立重开、完整 `.s1` 控制与 payload/Pack、参数与 `.hefra` 逐字节一致，原诊断和 `Unknown` 不变；不拿 `cache_key=None` 与开启缓存或不同 SM 互比整包。
3. **阶段放行**：先交付驱动 pin、冷热账、E1 安全复用与 coeff Pack；再由净秒数决定 QP/物理表/GPU 原型。Phase 4 合流后重做 SM70/80 静态镜像审计、Runtime verify/open、真实供钥的推理逐字比对和 Graph 捕获/回放覆盖。任何吞错、跳来源验证、改变回调次数或需要 GPU 才能导入 Wheel 的方案直接退回。
