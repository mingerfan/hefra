# HEFRA 执行端口需求：把多 GPU 的策略选择交给 Arthas

**请 HEFRA 开放 4 个执行端口和 1 个查询口：digit 归属、密钥切换通信、区域执行方式、密文放置，以及能力与结构查询。** Arthas 负责选方法或算出分配，HEFRA 负责校验和执行。现在写死的规则全部保留，作为各端口的默认方法。不传新参数时，执行包应逐字节不变。

> 2026-12-24 · 需求草案，待 HEFRA 负责人确认 · 讨论和进度见 [#6](https://github.com/mingerfan/hefra/issues/6) · 基于 `main@35128ab`。本文在[原接口需求](arthas-multi-gpu-requirements.md)上新增内容。原文“沿用现有执行机制”的说法与本文不一致时，以本文为准。字段名是建议，可由 HEFRA 调整，语义请保留。

## 分工

这一分工对应[架构原则](architecture.md)第 3 节“分离机制与策略”。

| | 负责什么 | 例子 |
|---|---|---|
| **Arthas** | 策略：选哪种方法，算出什么分配 | 来源值 368 的 digit 归 rank 1，第 27 次密钥切换用 `reduce_scatter_mod` |
| **HEFRA** | 机制：提供方法，按给定分配正确执行 | 投影密钥、插入通信、生成等待、检查资源、拒绝非法组合 |

## 端口一览

| 端口 | Arthas 决定什么 | 现有规则，保留为默认方法 | 改动范围（读代码判断） | 批次 |
|---|---|---|---|---|
| **0　能力与结构查询** | 无，只读取 | — | 查询函数，Stage 1 元数据 | 第一批 |
| **A　digit 归属** | 每次分解的 digit 归哪张卡 | `cyclic`：第 d 个归 `d % G` | 仅编译器 | 第一批 |
| **B　密钥切换通信** | 每次密钥切换用哪种集合通信 | `auto`：按固定条件选择 | 仅编译器 | 第一批 |
| **C　区域执行方式** | 一段运算用单卡还是多卡 | `limb_cyclic`：全网按 limb 循环切分 | 编译器，含融合与每卡显存，可能涉及包格式 | 第二批 |
| **D　密文放置** | 每个密文在哪张卡上计算 | 无，多卡计划目前拒绝 | 编译器，含融合与每卡显存，可能涉及包格式 | 第二批 |

**第一批改动小**，用来确定端口形式。**第二批预计收益最大**，但需要先定设计。两批可以并行推进。

## 为什么需要这些端口

以下数据来自原生 ResNet-20（18 次 Boot，两张 A800，P2P）。

- **现在双卡比单卡慢。** 稳态延迟为 4,324 ms 对 3,475 ms（作业 6948610，提交 `47e44a0`）。每次推理跨卡传输 65.5 GB，约 1.15 万次通信。多卡计划还关闭了 5 种单卡融合。
- **按 limb 切分时，每次密钥切换都要跨卡通信。** 整个密文留在一张卡上就不需要，还可以使用单卡融合。对应端口 C、D。
- **digit 负载不均。** 2,381 次分解中有 1,194 次只有一个 digit，全部归 rank 0。与 digit 有关的计算行数，rank 0 占 56%。对应端口 A。
- **密钥切换占大部分流量。** `reduce_scatter_mod` 传 34.9 GiB，单 digit 的 `broadcast` 传 13.2 GiB，合计占 79%。对应端口 B。

端口 A、B 的收益有限：单 digit 的 `broadcast` 改为只传所需行，静态计算可少传 2.6 GiB，约占总流量的 4%。它们的主要价值是先把端口形式跑通。

## 通用约定

### 每个端口都是“默认方法 + 逐点覆盖”

- **`method`** 是 HEFRA 实现的一种方法，对全网生效。
- **`overrides`** 是 Arthas 算好的结果，只改列出的位置，其余位置仍用 `method`。

**这样，新的分配算法不需要改 HEFRA**，它的输出就是一份 `overrides`。只有出现新的执行机制时，例如一种新的密钥切换通信流程，HEFRA 才需要增加一个 `method`。

### 入口

端口 A、B、C 建议合成一个带版本的参数，做法参照 [`schedule_policy`](planner-hooks.md#schedule-policy)。端口 D 继续使用已有的 `placement.toml`。

```python
compile_stage2(s1, bundle, hw_query=target, report=report, execution_policy={
    "version": 1,
    "digit_owner":     {"method": "cyclic", "overrides": {"368": [1]}},
    "key_switch_comm": {"method": "auto",   "overrides": {"27": "reduce_scatter_mod"}},
    "regions":         {"method": "limb_cyclic",
                        "overrides": [{"first": 0, "end": 5891, "method": "single", "ranks": [0]}]},
})
```

前两项的编号取自 ResNet-20，分别是 `source_value_id` 和 `site_id`。区域的范围仅作示意。

### 行为

1. **省略即默认。** 省略整个参数或某个端口，结果与现在逐字节相同。
2. **不支持就报错。** 错误信息写明端口、位置和原因。请不要改用默认方法继续编译，否则 Arthas 会把默认结果误记成候选的成绩。
3. **不改变算术结果。** 任何合法取值的输出都与单卡逐位一致，`numerical_status` 的处理与 `schedule_policy` 相同。
4. **如实报告。** `report["execution"]` 返回每个端口实际使用的方法、覆盖数量，以及下文列出的统计。

## 端口 0　能力与结构查询

Arthas 需要在提交候选前知道当前版本支持什么，以及图里有哪些可以指定的位置。

**已经够用的**

- 每次密钥切换：`.s1` 的 `manifest.json` 中，`keyswitch.sites` 已列出 `site_id`、`source_value_id`、`active_digit_ids` 和密钥名。
- 每个值：[`value_table`](../python-core/stage2/_value_names.py) 已给出稳定名字 `v<k>`、类型和 limb 数。

**需要新增的**

1. **能力查询。** 返回当前构建支持的端口、方法和限制，形式可参照 [`hefra.slots`](../python-core/slots.py)。例如 `{"digit_owner": {"methods": ["cyclic"], "overrides": true, "min_ranks": 2}}`。
2. **区域标识。** `.s1` 会清除位置信息，外部看不出某个运算属于哪一层。ResNet-20 有 186,991 个值，只能从 36 个 `rns.mod_raise` 推测 18 次 Boot 的大致位置，看不出起止范围，也看不出卷积和 ReLU。请 Stage 1 在 manifest 中记录层和 Boot 对应的运算范围，例如 `{"name": "boot.0", "first": …, "end": …}`。

## 端口 A　digit 归属

**现在**　第 d 个 digit 从 ModUp、NTT 到密钥内积都在 rank `d % G` 上，密钥也按同一规则投影。规则分散在 [`_native_multigpu.py`](../python-core/stage2/_native_multigpu.py) 的 `_pair_gathers`、`_digit_up`、`_switch`、`plan_rank_sites`，以及 [`_native_params.py`](../python-core/stage2/_native_params.py) 的 `project_evk`。

**输入**　`overrides` 的键是 `source_value_id`，值按 `active_digit_ids` 的顺序列出每个 digit 的 rank。同一来源的多次旋转共用一次分解，所以按来源指定，而不是按密钥切换指定。

**HEFRA 需要做的**

- 上述各处改用同一份归属表。
- 把 `source_value_id` 带到 Stage 2 化简之后。如果化简把两个来源合并，而它们的归属不同，请报错并给出两个编号。

**拒绝**　编号不存在、长度不符、rank 越界、单卡或副本计划。

**报告**　每卡的 digit 数、每卡的密钥字节数、密钥槽总字节数。同一把密钥可能因此在两张卡上都要存，槽会变大，超出预算时沿用现有检查。

## 端口 B　密钥切换通信

**现在**　`_switch` 按固定条件选择：P2P、多张卡有贡献且 `0 < |Q| < |Q‖P| ≤ 128` 时用 `reduce_scatter_mod`，只有一张卡有贡献时用 `broadcast`，其余用 `all_reduce_mod`。

**输入**　`overrides` 的键是 `site_id`，值是下表中的方法名。`method` 也可以直接取这些名字，对全网生效。

| 方法 | 合法条件 | 现状 |
|---|---|---|
| `broadcast` | 只有一张卡有贡献 | 已实现 |
| `reduce_scatter_mod` | P2P，且 `0 < \|Q\| < \|Q‖P\| ≤ 128` | 已实现。单一贡献者时编译器不会生成，但[包格式检查](../runtime/src/bundle.cpp)只要求贡献者非空，看起来可以放开，未实测 |
| `all_reduce_mod` | 无额外条件 | 已实现 |
| `input_gather` | 待定 | **预留**。对应[规格](roadmap/v0/03-lowering-spec.md) 3.1 节的“模式 B：Limb 切分 KS” |

**拒绝**　不满足合法条件时，写明是哪一次密钥切换、缺哪个条件。

**报告**　每种方法的次数和字节数。

## 端口 C　区域执行方式

**现在**　全网使用同一组卡，全部按 limb 循环切分。[`resolve_fusions`](../python-core/stage2/_native_fusion.py) 在多卡时整体关闭 `ks_digits`、`multi_mac`、`ntt_mod_down`、`ntt_rescale` 和 `basis_conv`。

**输入**　每个区域是一段连续运算 `[first, end)`，编号与 `v<k>` 中的 k 相同。

| 方法 | 含义 |
|---|---|
| `limb_cyclic` | 现有做法，在 `ranks` 列出的卡之间循环切分 |
| `single` | 整段在 `ranks` 指定的一张卡上执行 |

**HEFRA 需要做的**

- 在区域边界，为仍然活跃的值插入重分片。
- **`single` 区域使用与单卡计划相同的融合。** 否则这一段会比纯单卡慢，端口就失去意义。
- 参数只加载到会用到它的卡。包格式目前只有一份 `slot_bytes`，各卡共用，请评估是否需要逐卡设置。

**拒绝**　区域重叠、越界，或方法不支持给定的卡数。首版可以只支持“全部卡”和“单卡”，不支持子卡组。

**报告**　每个区域的每卡任务数、边界传输字节数，以及实际启用的融合。

## 端口 D　密文放置

**现在**　规格 3.1 节已写明“规则式默认放置器 + `placement.toml` 覆盖”，[`hw.py`](../python-core/hw.py) 已能解析，值名也已能解析。只有 [`select_target`](../python-core/stage2/_native_hw.py) 在多卡计划中拒绝，`hefra.slots` 把它标为 `placement.value`、`proposed`。

**输入**　沿用现有格式，只针对类型为 `rns.ct` 的值。

```toml
schema_version = 1

[placements.v812]
device = "gpu1"
```

**期望语义**

- 产生这个密文的运算在指定卡上执行，中间多项式跟随它所属的密文。
- 运算的输入在另一张卡上时，HEFRA 自动插入传输。
- 没有列出的值由默认放置器决定。
- 允许把同一段前缀在两张卡上各算一遍，以减少传输。可以考虑用现有的 `kind = "replica"` 表达。首版可以先不支持。

**HEFRA 需要做的**　整个密文在一张卡上时使用单卡融合，并支持两张卡的参数和显存用量不同。

**报告**　每卡任务数、插入的传输次数和字节数。

## 暂不需要开放的部分

| 部分 | 原因 |
|---|---|
| 依赖与等待 | 由放置和通信推导，关系到正确性 |
| 密钥切分、明文切分 | 由 digit 归属和 limb 归属推导，单独开放会产生矛盾 |
| 特殊模数 P 的归属 | 每卡一份，ModDown 才不用通信 |
| Rescale、ModRaise 的通信 | 整网共 0.96 GiB，换算法的空间小 |
| 输出汇集到哪张卡 | 约 0.5 MiB |
| 执行队列 | 参数全驻留时没有稳态加载，目前没有可优化的对象 |

**以后可能需要**，这次不提要求：

- **limb 归属。** 让 limb 与 digit 对齐，可能省去 ModUp 的汇集（11.1 GiB），但低 level 时负载会失衡。Runtime 的 [`channel.h`](../runtime/include/hefra_rt/channel.h) 也按循环分片计算行数，改动较大。
- **按消息选择 P2P 或主机中转。** 目前整个计划只能用一种。

**已经开放、保持不变的**：选卡和顺序、全域传输方式、参数驻留与预算、`schedule_policy`、批次副本。

## 验收

1. **默认不变**：不传新参数，现有测试通过，执行包逐字节相同。端口 0 的区域标识可能改变 `.s1` 的摘要，请单独提交，不与这项比较混在一起。
2. **等价写法不变**：在 `overrides` 中把默认分配完整写一遍，执行包也逐字节相同。
3. **输出一致**：至少一种非默认取值，在真实双卡上与单卡逐位一致。
4. **拒绝有效**：上文每条拒绝条件都有测试，且不产生执行包。
5. **报告可信**：`report["execution"]` 的次数和字节数与 Runtime 实测计数一致。

第 1、2、4 项可以离线完成。第 3、5 项需要双卡，Arthas 侧可以用现有的 `measure` 流程协助。

## 请 HEFRA 确认

1. **用编号表还是 IR 属性？** 架构文档第 4 节不建议让作者按节点编号维护另一份计划表。Arthas 可能在独立进程或远端运行，只能传数据，所以本文用编号表作为边界格式。HEFRA 内部可以转成 IR 属性。这样是否合适？
2. **C 和 D 先做哪个？** `single` 区域等同于把区域内的密文都放在一张卡上。如果 D 先完成，C 的 `single` 可能不需要单独实现。
3. **编号能否保持？** `source_value_id`、`site_id` 和 `v<k>` 都来自化简前的图，化简后能否可靠对应？
4. **单卡区域的融合**能否按区域启用，还是需要先调整融合的执行时机？
5. **第一批**的参数名和版本号是否接受，预计由谁负责？

端口 A 在 Arthas 侧有一份原型补丁，只写了代码，没有编译或测试。如果有参考价值，可以提供。
