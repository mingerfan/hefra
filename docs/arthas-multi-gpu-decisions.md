# Arthas 在 HEFRA 中能做哪些决策

**2026-12-20 · 源码快照**　HEFRA `feature/arthas-planner-hooks` @ `28b832d`。文中 P1、P2、P3 均指原生 ResNet-20 整网实验。接口扩展见[多 GPU 调度接口需求](arthas-multi-gpu-requirements.md)。

**当前 Arthas 可以选卡、选通信方式、分配参数槽预算，并局部调整计算与通信的相对时机。** 对同一张图的推理，Arthas 还不能指定某个 Boot 在哪张卡执行、某个中间值如何分片，或某次跨卡传输走哪条路径。HEFRA 的 Stage 2 根据配置生成物理任务和等待关系，Runtime 按编译包绑定设备并执行。

一个候选中的 **rank** 是 GPU 在有序设备列表中的位置，从 0 开始。**limb** 是数据在某个模数下的分量，**digit** 是密钥切换时的一组分解数据。调换两张物理卡可以交换它们承担的 rank，无法让一个 rank 单独接管指定的层。

## 1. 先分清三个卡数

| 问题 | 当前答案 | 核查位置 |
|---|---|---|
| 作业里能看到几张卡 | `--gpu-count` 接受 1–8。远端 SCNet 使用它申请资源，本机用它核对可见数量。P1 要求单卡，联合流程只对 P1 子进程限制可见性 | [连接配置](../arthas/planner/backend.py) · [设备预检](../arthas/plan_server/native_worker.py) |
| Arthas 会拿几张卡跑一个候选 | 原生 `resnet20_native` 只允许 **1 或 2** 张已分配的 A800 PCIe。通用 `bsgs_conv_block` 和 `resnet20_stage` 规则从单卡起步，可按可见数量提出 2、4、8 卡候选 | [原生候选解析](../arthas/planner/native_policy.py) · [通用规则](../arthas/planner/search.py) |
| HEFRA 底层允许多大的通信域 | 单机 CUDA 域检查接受 **2–64** 个成员，要求相同 SM 和设备限制。还要通过工作负载、通信、内存、指令容量和运行验证 | [目标校验](../python-core/stage2/_native_hw.py) · [执行包约束](../runtime/include/hefra_rt/bundle.h) |

例如，分配到 `gpu0,gpu1,gpu4,gpu5` 后，原生 P2 可以比较 `[gpu0,gpu1]` 与 `[gpu0,gpu4]`。外部策略也能提出 `[gpu4,gpu0]`，让 `gpu4` 成为逻辑 rank 0。一次原生四卡推理会先后受[候选解析](../arthas/planner/native_policy.py)、[服务端 bind](../arthas/plan_server/resnet20_native.py) 和[整网验证器](../benchmarks/resnet20_native/verify_gpu.py)的卡数约束。只改作业申请量无法开启四卡。

## 2. 从提案到执行

从 HEFRA 源码入口 `hefra arthas search` 或 [`arthas.planner.plan(PlanRequest(...))`](../arthas/planner/api.py) 显式启动。规划器已在 HEFRA 仓库内，普通编译不会调用它，当前发布 Wheel 不含该入口。

```text
应用 → Arthas 选择候选 → PlanServer.call 或 MCP
                         ├─ describe_target     核对分配、拓扑和设备身份
                         ├─ prepare_workload    绑定 .s1、输入、密钥和参考结果
                         ├─ compile             Stage 2 生成分片、通信、队列和执行包
                         └─ measure             Runtime 执行，核对输出并记录样本
     ← Arthas 拒绝、去重、复测、选优或保留对照 ← 实际计划与测量结果
```

| 原生入口 | 由 Arthas 决定 | 固定条件或输出 |
|---|---|---|
| `p1` | 执行单卡基线，和直接 CUDA 入口对照 | 固定全驻留、每卡 12 GiB 参数预算、异步队列、打包、`coeff`，无模型提案 |
| `p2` | 从首卡基线开始选择设备、通信和编译配置 | 使用 `arthas-hefra-decision/2`，输出阶段建议 `recommendation.json` |
| `p3` | 固定 P2 基础配置，先建立默认调度，再选择调度参数 | 使用 `arthas-hefra-decision/3`。单独运行需 `--base-config`，仅改 `options.schedule_policy` |
| `full` | 在同一分配中串联 P1、P2、P3 | P2、P3 各有独立试验预算。P2 选中同步执行时跳过 P3，P3 未确认改善时沿用已验证的 P2 结果 |
| `compare` | 首卡与前两卡 P2P 做固定配对对照 | 两组使用相同的基础选项，强制正式复测，不调用模型，也不扫描其他卡对 |
| `apply` | 重新绑定已选方案、重建参考并复验 | 读取 `selection.json`，核对源码、目标、Runtime、有序 UUID、输入和产物摘要，无新提案 |

原生 P2、P3 的候选可以来自 `rule`、`external` 或 `llm`。`full` 仅在这两个阶段使用所选策略。模型可依据设备、peer 能力、链路类别、历史样本、流量和失败原因给出候选或停止建议。Arthas 负责白名单、预算、去重、选优与复测。HEFRA 保留编译和执行校验权。详见[提案与反馈](../arthas/planner/native_policy.py)、[原生搜索](../arthas/planner/native_search.py)和[阶段交接](../arthas/planner/pipeline.py)。

**选优口径**　原生搜索优化单图稳态端到端延迟。初筛先测两次，差值除以较小值不超过 10% 时取较小值，否则补测一次取中位数。达到改善门槛后重新测量当前最优方案。正式确认默认交替测三轮，每轮中位数都至少降低 3% 才确认改善。只做初筛、验证失败或断连状态不明时不导出正式选择。

### 其他路径的适用范围

- **通用搜索**支持规则和外部 JSON。规则可比较卡数、跨 PCIe 交换机选卡、域通信、队列、打包和编码。原生整网的 P2/P3 测量协议单独实现。
- **[PlanServer 工具](../arthas/plan_server/README.md)** 支持 `/0` 基础决策、`/1` 代码插槽、`/2` 驻留和预算、`/3` 调度策略。通用决策还可引用目标、profile、placement 和通信域。`describe_artifact` 可返回值表与操作统计，`estimate` 仅估算部分 NTT 和基转换，缺少通信、拷贝和主机时间。`validate` 实际会完整编译。用户自有 `.s1` 可供编译分析，自动实测还需要输入、密钥和参考输出适配。
- **[B3 分段整网](../arthas/planner/b3.py)** 读取计划或请求一次模型建议，选择通信和打包，再对照单卡、双卡。七段之间有六次主机刷新，墙钟耗时不能与原生一次 Invoke、18 次 Boot 的稳态延迟混排。
- **[插槽流程](../arthas/planner/slotflow.py)** 可单独验证外部 CUDA Kernel、内置导出替换、Stage 2 Pass 和 batch 副本。batch 给接口输入分配样本，各副本运行同一单卡包，主要比较吞吐。原生整网绑定拒绝手写 placement、profile、自选通信域和代码插槽。
- 外层项目 `0f34aa1` 的 `core/plan_agent/actions.py` 定义了 `group_units`、`constrain`、`assign_placement`、`set_transfer_route` 等动作。HEFRA 接口目前只覆盖其中一部分意图。外层的 HEFT 放置和 RuntimePlan 不能直接传给这里的 `compile`。

## 3. 原生 P2 可以提交哪些配置

以下列出[规划器允许的输入](../arthas/planner/native_policy.py)及其[编译语义](../python-core/stage2/native.py)。`gpus` 和 `transport` 在候选顶层，打包决策时写入 `target`。其余选项位于 `options`。

| 决策 | 可提交的值 | 实际约束与核验方法 |
|---|---|---|
| 卡数、物理卡、rank 顺序 | `gpus` 为 1–2 个互异的物理 ID | 数组位置决定 rank。执行前把 GPU 编号映射到本次分配的 UUID。规则固定首卡，每类拓扑选一个代表伙伴，不穷举排列 |
| 通信 | 双卡 `transport=p2p` 或 `host_staged`，单卡省略 | 整个域统一选择。原生双卡 P2P 预检要求双向 peer 可用。链路类别和可访问性不能给出实测带宽 |
| 异步与打包 | `async_queues`、`pack_slabs` 为布尔值或 `null` | 多卡强制走异步路径。单卡打开打包也能触发异步。看 `cuda_plan.async_queues` 和 `pack_slabs` |
| 明文编码 | `auto`、`pt`、`coeff`、`raw` | 服务端把 `offline_rns`、`coeff_gpu`、`online_gpu` 分别映射到后三项。实际参数表示见 `logical_parameter_scopes` 和 `cuda_plan.parameter_scopes` |
| 参数驻留 | `parameter_residency=resident / auto / streaming` | 编译器决定具体常驻集合。`auto` 可能得到全驻留、部分驻留或流式计划。看各 rank 初始化和稳态加载字节 |
| 参数槽预算 | `parameter_budget_bytes` 为 1 B 至 80 GiB，默认 12 GiB | 同一上限逐卡应用，只计参数槽。还需为 arena、workspace 和持久表留空间 |
| 槽数与单槽容量 | `num_slots` 为 1–4096，`slot_bytes` 为 1 B 至 80 GiB，两者均可省略 | 前者限制槽数，后者限制单槽容量。报告的 `cuda_plan.slot_bytes` 是各槽容量之和，最大单槽看 `largest_slot_bytes` |
| 参数拷贝队列 | `param_copy_queue` 为 0、1、2 或省略 | 仅单卡异步，受设备队列数限制。原生规划器拒绝显式全驻留方案设置队列，实际有稳态加载时才有调优价值 |
| 逐点 NVPTX 融合 | `fuse_pointwise_nvptx` 为布尔值 | 仅受支持的单卡路径可启用该融合。多卡不会由此打开跨卡融合，检查 `fused_pointwise_launches` |

原生路径固定 CUDA、`canonical_u32_le`、研究模式和经过审计的 Stage 1 整网。更改 Boot 数量、level、scale、算法语义或密钥内容均超出此处的调度范围。Stage 2 另有 `stage2_fusions` 参数，当前 [PlanServer 决策格式](../arthas/plan_server/decision.py)没有将它开放为候选字段。

## 4. 原生 P3 能改变什么

[调度策略 v1](planner-hooks.md#schedule-policy) 只作用于异步 CUDA 推理，要求 `version=1`、`scope="inference"` 和至少一个控制项。默认对照省略整个策略。CPU、同步路径和 batch 副本不接受这一策略。

| 字段 | 取值 | 对执行计划的影响 |
|---|---|---|
| `prefetch_distance` | 0–64 | 以合批前的任务数限制参数加载可提前的距离。0 表示紧靠首个读者。全驻留时可能没有可移动的稳态加载 |
| `collective_lookahead` | 0–64，默认 32 | 限制集合通信附近寻找独立计算的范围。0 保留前后顺序。实际可移动任务由读写关系决定 |
| `collective_index` | 0–16383 | 与 `collective_lookahead` 同用，只改一条已有集合通信。编号是 HCG 通信表下标，表中还穿插点对点传输 |
| `pair_gathers` | 布尔值 | 将符合条件的双 rank 同源双向交换合并收集。P2P 默认开，主机中转默认关。保持 digit 归属 |
| `batch_limit` | 1–262144 | 限制**每个 rank 单次提交**的计算站点数。不限制最终的 VM range：等待条件相同的多个 rank 会合并为一条 `hal.dispatch_range_async`，其 `count` 是各 rank 之和，Runtime 执行时再按 rank 和队列分开提交。仍受字节、描述符和依赖限制，与输入样本批量无关 |

内置规则主要试 `batch_limit=256`、预取距离 0、前瞻 0、切换收集配对和组合项。按某条 HCG 记录调整前瞻需要外部或模型提案，规则不会逐条遍历。

**一个当前可表达的决策**　假设 P2 选定默认参数的 `[gpu0,gpu1]` P2P，默认计划中 HCG 1 是集合通信。向 P3 外部策略提供下列单行 JSON，可以只关闭这一处的前瞻。若 P2 改过预算或其他选项，需要把这些选项原样带回。

```json
{"candidate":{"gpus":["gpu0","gpu1"],"transport":"p2p","options":{"schedule_policy":{"version":1,"scope":"inference","collective_index":1,"collective_lookahead":0}}},"hypothesis":"检查这一处集合通信前后的独立计算是否影响整网延迟"}
```

**判断是否生效**　先在 `stage2_report.schedule` 查 `policy`、`inactive`、`changed_forks`、`moved_loads`、`split_batches`、`regrouped_sources` 和 `tasks_sha256`。核对 `batch_limit` 时看 `dispatch_ranges.rank_submission_max_sites`，不要看 `vm_range_max_sites`，后者可能因跨 rank 合并而超过上限。再核对 `schedule/tasks.jsonl`、实际包和参数摘要。修改分组后 HCG 编号可能变化。归档双卡计划中，仅计集合通信的零基序号 57 对应 HCG 67。不能把旧编号直接用于新计划。

## 5. HEFRA 仍在内部做哪些决策

| 环节 | HEFRA 当前行为 | Arthas 暂时无法表达的请求 |
|---|---|---|
| [数据和任务放置](../python-core/stage2/_native_multigpu.py) | G 张卡中，工作基的第 i 个 limb 归 rank `i % G`，有工作行的 rank 保留所需特殊基。digit 按 `d % G` 分派，输出 i 汇集到 `i % G` | 给某层或 Boot 指定子卡组，固定或分散独立算子，按值重排 limb、digit，选择输出汇集卡 |
| [值与布局](../python-core/stage2/_native_hw.py) | 能识别输入名、`v<k>[_<r>]`、`out<i>`。多卡协同路径拒绝按值指定 device、limb 或 digit 的 placement | 某值只在一张卡生成，下游切回分片布局，由编译器插入重分片 |
| [通信生成](../python-core/stage2/_native_communication.py) | 编译器根据参与者、目标和形状选择广播、收集、模归约、点对点传输等。现有 `reduce_scatter_mod` 只支持 P2P | 同交换机走 P2P、跨交换机走主机中转，按消息选择算法、分块、根或中继。Stage 2 当前拒绝 NCCL |
| [提交与同步](../python-core/stage2/_native_async_schedule.py) | 编译器维护各 rank 计算顺序，安排通信分叉、预取和合批。[HAL](../python-core/stage2/_native_async_hal.py) 检查等待、别名、槽版本和最终完成条件 | 只对一类消息或某个区域调整重叠，给独立任务选择顺序、计算队列或拷贝队列 |
| [显存与参数](../python-core/stage2/_native_residency.py) | HEFRA 计算热参数、投影、槽分配、生命周期和复用 | 不同卡使用不同预算，按层或参数组指定驻留、复制、流式加载和预取窗口 |
| [Runtime 与诊断](../arthas/plan_server/native_trace.py) | Runtime 管理实际队列、提交线程和事件。P3 可在复测后另采 CUPTI，多卡已有各 rank 活动和结束时间，逐阶段归因仍有限 | 在下一次提案前取得某次 Boot 的通信等待、关键路径和空闲原因，或在请求间选择常驻会话、流水线与副本组合 |

## 6. 已有哪些结果支撑这些判断

**真机对照**　[SCNet 作业 6948610](arthas-integration-plan.md#单卡和双卡-a800-实测) 在提交 `47e44a0` 上，用固定参数、固定卡对执行 B4.7.3 原生整网（不是 D3 配置），未调用在线模型。**当前代码上单卡更快**，旧快照（作业 6935331）中“双卡降低 9.67%”的结论已不适用。

| 指标 | 单卡 A800 | 双卡 A800 P2P | 含义 |
|---|---:|---:|---|
| 稳态 E2E | 3,475.36 ms | 4,324.22 ms | 双卡慢 24.4%，包含上传、计算、同步和下载。每配置 2 组取较小值，每组 18 次稳态调用 |
| 旧快照，同一取值规则 | 5,346.88 ms | 4,834.84 ms | 单卡现已降低 35.0%，双卡降低 10.6% |
| 初始化加首调中位数 | 6,037.99 ms | 8,464.09 ms | 只执行一次时，单卡同样更快 |
| GPU 任务数 | 122,727 | rank 0 为 143,658，rank 1 为 132,544 | 旧快照分别为 185,564、138,264 和 127,150 |
| 每次推理 P2P 流量 | 0 | 65,502,969,856 B | 与旧快照相同。需进一步定位通信和等待，不能从流量直接推断耗时 |

收益反转来自 Stage 2 融合的适用范围。默认启用的 `ks_digits`、`multi_mac`、`ntt_mod_down`、`ntt_rescale` 只支持单卡，目标为多卡时由 [`resolve_fusions`](../python-core/stage2/_native_fusion.py) 关闭。这些融合支持多卡之前，规则策略对这一工作负载应会保留单卡。

六个输入各 262,144 个 u32 逐字一致。原生流程使用 GPU 推理和独立明文参考，保留 `numerical_status=Unknown`。这组结果只验证了固定配置下的卡数选择，不能归因于 P3 或 LLM，也不能外推到 4 卡或 8 卡。

**离线调度对照**　以下计划在提交 `47e44a0` 上离线重编，选项与作业 6948610 相同。双卡 P2P 默认计划包含 7,836 次集合通信和 3,658 次点对点传输，任务清单摘要与该作业两套密钥的双卡编译记录一致（`ea9efffd5ecb…`）。各类操作的次数和流量也与作业会话记录一致。下表按一次 Invoke 统计，最后一列统计通信与独立计算共享前驱、随后合并的通信点。

| 操作 | 次数 | P2P 流量 | 有独立计算分支的通信点 |
|---|---:|---:|---:|
| `broadcast` | 5,469 | 14.14 GiB | 1,607 |
| `reduce_scatter_mod` | 1,197 | 34.91 GiB | 54 |
| `all_gather` | 1,168 | 11.06 GiB | 72 |
| `gather_limbs` | 2 | 0.5 MiB | 0 |
| 点对点 `transfer` | 3,658 | 0.89 GiB | 单独排序 |

旧快照（作业 6935331）的通信次数和流量与此相同，但等待边为 48,249，可并行分支为 889 个。旧的分支统计不适用于当前计划。

广播的可并行点最多，`reduce_scatter_mod` 的流量最大，适合分开做前瞻对照。将全局前瞻设为 0 后，等待边从 55,038 降到 41,174，计算批次从 21,437 降到 17,971，3,466 处 rank 与集合通信的相对关系改变，1,733 个可并行分支也随之消失。通信记录、参数摘要和每卡预留显存不变。实际重叠程度要看跟踪，延迟变化要看无跟踪复测。

**可编译性限制**　该整网默认双卡 `host_staged` 在追加第 16,385 条 HCG1 记录时超限。在 `47e44a0` 上重编仍被拒绝。显式设置 `pair_gathers=true` 会合并 1,168 个来源的收集，可以通过编译。默认方案无法用作同配置对照，因此不能报告 P3 调度加速。

归档保存在外层实验项目，独立 HEFRA 检出不包含这些文件。

- `output/arthas-hefra-a800-1v2-6948610/` 中的 `REPORT.md` 汇总当前结果，`compare/native/` 下的 `samples.csv`、`comparison.json` 和 `trials/001.json` 记录样本、正确性和通信量。
- `output/arthas-hefra-a800-1v2-6935331/` 保存旧快照的同类记录。
- `work/native-dualgpu-47e44a0-20261222/` 保存本节的离线重编。`summary.json` 汇总上述数字，`collectives.csv` 记录通信表编号和静态分支，`replan.py`、`export.py` 和 `analyze.py` 可复现。
- `output/arthas-hefra-native-p23-offline-20261219/REPORT.md` 和 `work/arthas-scheduling-study-IWcxdS5d/collectives.csv` 是旧快照的编译检查和分支统计。

## 7. 建议按什么顺序补齐

| 优先顺序 | 当前最难回答的问题 | 需要 HEFRA 开放的接口 | Arthas 侧工作 |
|---|---|---|---|
| 第一批 | 哪类通信延迟了最终输出，改动有没有命中 | 查询能力和计划来源，按通信类型或消息大小调整前瞻，关联变更报告和跟踪事件 | 在复测前取得独立诊断，先对照全局、仅广播、仅 `reduce_scatter_mod` 三种前瞻策略 |
| 第二批 | 四卡是否可行，同一通信组内能否按链路选路 | 扩展整网验证器、按组放置、分片转换、通信算法、逐边路由和容量诊断 | 基于真实拓扑提出卡组和布局，保留相同任务量的单卡及默认多卡参考 |
| 第三批 | 如何联合控制各卡显存、队列、并发和吞吐 | 逐 rank 预算、受约束队列、完整归因、持久会话、分片与副本组合 | 区分单次延迟、稳态延迟和吞吐目标，按资源约束选择并复验 |

所需功能见[给 HEFRA 开发者的接口清单](arthas-multi-gpu-requirements.md)。
