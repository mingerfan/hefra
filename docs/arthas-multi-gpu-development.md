# Arthas 多 GPU 决策开发说明

**Arthas 要新增一份“执行策略”，说明 digit、区域和密文放在哪张卡、用哪种通信。** 它由可替换的算法生成，经能力检查后随现有的决策文件发给 HEFRA，再按实测结果取舍。本文说明在哪里决策、改哪些文件、怎样对接。具体算法不在本文范围内，只规定算法的输入和输出，方便其他程序接入。

> 2026-12-24 · 基于 `main@35128ab` · 面向 Arthas 开发者和放置算法的作者。端口的字段和语义以[执行端口需求](arthas-execution-ports.md)为准，本文不重复。

## 当前状态

| 决策 | Arthas | HEFRA |
|---|---|---|
| 选卡和顺序、全域传输方式、驻留与预算、`schedule_policy` | 已支持 | 已支持 |
| 端口 A　digit 归属 | 待开发 | 待开放，第一批 |
| 端口 B　密钥切换通信 | 待开发 | 待开放，第一批 |
| 端口 C　区域执行方式 | 待开发 | 待开放，第二批 |
| 端口 D　密文放置 | 待开发 | 解析器已支持，多卡计划拒绝，第二批 |

**HEFRA 开放之前**，Arthas 可以生成、检查和保存执行策略，但不能编译或实测，因此不能声称有加速。

## 在哪里决策

```mermaid
flowchart LR
    F["① 收集事实<br/>机器、计算图、能力、历史结果"] --> A["② 算法<br/>可替换"]
    A --> P["③ 执行策略"]
    P --> C["④ 检查格式和能力"]
    C -->|HEFRA 支持| D["⑤ 写入决策文件"]
    C -->|不支持| W["记为待支持<br/>不提交、不计成绩"]
    D --> H["HEFRA 编译和运行"]
    H --> S["⑥ 按实测选优"]
    S --> F
```

| 步骤 | 做什么 | 代码位置 | 状态 |
|---|---|---|---|
| ① 收集事实 | 读取设备、链路、密钥切换清单、值表和能力 | [`plan_server/artifact.py`](../arthas/plan_server/artifact.py)、[`tools.py`](../arthas/plan_server/tools.py) | 扩展 |
| ② 算法 | 根据事实提出一个或多个执行策略 | `planner/placement/`（新建） | 新建，只定接口 |
| ③ 执行策略 | 统一的数据对象 | `planner/execution.py`（新建） | 新建 |
| ④ 检查 | 检查格式，比对 HEFRA 能力 | `planner/execution.py`（新建） | 新建 |
| ⑤ 决策文件 | 转成 HEFRA 接受的字段 | [`planner/search.py`](../arthas/planner/search.py)、[`plan_server/decision.py`](../arthas/plan_server/decision.py) | 扩展 |
| ⑥ 选优 | 初筛、复测、逐位核对 | [`planner/native_search.py`](../arthas/planner/native_search.py) | 沿用 |

**决策只发生在第 ② 步。** 其他步骤不做取舍，也不替算法修改结果。编译是否合法由 HEFRA 判断，Arthas 只检查格式和能力，不重复实现 HEFRA 的规则。

## 执行策略的数据对象

Arthas 内部用一个不可变对象保存，字段与 HEFRA 端口一一对应：

```json
{
  "version": 1,
  "digit_owner":     {"method": "cyclic", "overrides": {"368": [1]}},
  "key_switch_comm": {"method": "auto", "overrides": {"27": "reduce_scatter_mod"}},
  "regions":         {"method": "limb_cyclic", "overrides": []},
  "values":          {"v812": "gpu1"}
}
```

- **没有写的端口就是 HEFRA 默认**，不要把默认值补全，否则无法区分“没有决定”和“决定用默认”。
- **同一策略只有一种写法。** 序列化前排序并去掉空项，保证去重和摘要稳定。
- `values` 发送前转成 `placement.toml`，其余字段放进 `options.execution_policy`。
- rank 指 `target.gpus` 中的位置，不是物理编号。换一对卡时，同一策略仍然有效。

## 算法接口

```python
class PlacementAlgorithm(Protocol):
    name: str
    version: str

    def propose(self, facts: Facts, history: Sequence[Result]) -> Iterable[Proposal]:
        """按优先级给出候选，不编译、不测量、不访问网络。"""
```

**输入 `Facts`**，只读：

| 字段 | 内容 | 现在能否得到 |
|---|---|---|
| `devices`、`links` | 选中的卡、显存、链路类别、P2P 是否可用 | 能。带宽没有实测 |
| `key_switches` | 每次密钥切换的 `site_id`、`source_value_id`、digit、基的大小、密钥名 | 能，来自 `manifest.json` 的 `keyswitch.sites` |
| `values` | 每个值的名字、运算、类型、limb 数 | 能，来自 `value_table`，需要原生构建 |
| `regions` | 层和 Boot 的运算范围 | **不能**，等待端口 0 |
| `capabilities` | HEFRA 支持的端口、方法和限制 | **不能**，等待端口 0。取不到时按“都不支持”处理 |

**`history`** 是之前各候选的执行策略、耗时、传输量、每卡任务数和失败原因。

**输出 `Proposal`**：一份执行策略，加一句 `hypothesis`，说明预期改善什么。

**对算法的要求**

- 相同输入和种子给出相同结果。
- 只读 `Facts` 和 `history`，不自己打开文件，也不假设某个端口可用。
- 估算出的代价只用于排序，不写成实测结果。

### 其他程序怎样接入

| 方式 | 适合 | 做法 |
|---|---|---|
| Python 插件 | 在本仓库内开发的算法 | 实现上面的接口，在 `planner/placement/` 登记名字 |
| 独立进程 | 其他语言，或独立的研究程序 | 沿用现有 `--policy external` 的逐行 JSON 协议：Arthas 写出请求文件，程序回复一行候选 |

与现有 `--policy` 的关系：`rule` 在 P2 中调用选定的算法取得候选，`external` 和 `llm` 直接提交完整候选，其中可以包含执行策略。三者都经过同样的检查和测量。

第一版只提供一个名为 `default` 的算法，它不提出任何覆盖。这样可以先验证整条链路，再接入真正的算法。

### 给算法作者的起点数据

原生 ResNet-20，`.s1` 为 Q25→Q2 整网，双卡 P2P：

| 事实 | 数值 |
|---|---|
| 密钥切换 | 2,740 次，来自 2,381 次分解 |
| 每次分解的 digit 数 | 1 个：1,194 次；2 个：38 次；3 个：159 次；4 个：990 次 |
| 共用分解的旋转 | 2,354 次分解只用一次，其余 27 次分别用 7–26 次 |
| 密文值 | 33,372 个，图中共 186,991 个值 |
| 每次推理的跨卡流量 | 65.5 GB。`reduce_scatter_mod` 57%，`broadcast` 23%，`all_gather` 18%，点对点 1.5% |
| 默认归属下的 digit 计算行数 | rank 0 占 56%，rank 1 占 44% |

只有 1 个或 3 个 digit 的分解会造成双卡不均，共 1,353 次。

## 对接 HEFRA 要改的地方

以下文件都在 `arthas/` 下。

| 文件 | 改什么 |
|---|---|
| `plan_server/decision.py` | 新增 `arthas-hefra-decision/4`，是 `/3` 的超集，多一个 `options.execution_policy`，只检查类型和结构 |
| `planner/search.py` | `OPTION_KEYS` 加新字段。`Candidate.decision()` 在带有该字段时使用 `/4`，否则保持原版本，旧决策的摘要不变 |
| `planner/native_policy.py` | `parse_candidate` 的白名单、`observation` 的可选空间和反馈字段 |
| `planner/native_search.py` | `check_compile` 核对 `report["execution"]` 与请求一致，不一致按失败处理 |
| `plan_server/resnet20_native.py` | `bind` 目前拒绝 `placement`，端口 D 开放后放开。`bind` 和 `measure_native` 中判断版本的位置加上 `/4` |
| `plan_server/tools.py` | `prepared` 和 `compile_into` 中只认 `/3` 的判断加上 `/4`。其余选项已原样传给 `compile_stage2`，无需另加通道 |
| `plan_server/artifact.py` | `describe_artifact` 增加密钥切换摘要，并支持按范围读取值表。整张表近 19 万行，不能一次返回 |

**属于 P2，不属于 P3。** 执行策略会改变每张卡加载哪些密钥，而 P3 要求参数和基础配置不变。P2 选定之后，P3 照常在它之上调整 `schedule_policy`。

## 能力检查

| 情况 | 处理 |
|---|---|
| HEFRA 声明支持 | 正常编译和测量 |
| HEFRA 没有声明，或查询不到能力 | 记为 `pending_hefra`，保存策略，不提交，不占测量次数 |
| HEFRA 声明支持但编译拒绝 | 按现有流程记为 `refused`，保存原因，反馈给算法 |
| 编译成功，但报告与请求不一致 | 记为失败，不采用成绩 |

**任何情况下都不能删掉不支持的字段后继续测量。** 那样测到的是默认配置，却会记在新算法名下。

## 开发顺序

| 步骤 | 内容 | 依赖 HEFRA | 完成标准 |
|---|---|---|---|
| 1 | 执行策略对象：检查、规范化、序列化 | 否 | 往返一致，非法输入有明确报错 |
| 2 | `Facts`：读取密钥切换清单和值表 | 否 | 对 ResNet-20 得到上表的数字 |
| 3 | 算法接口、`default` 算法、外部协议 | 否 | 外部程序能提交策略并收到历史反馈 |
| 4 | 能力检查和 `pending_hefra` 状态 | 否 | 未支持的策略不会触发编译 |
| 5 | 决策格式 `/4` 和 PlanServer 通路 | 否，可用模拟的 HEFRA 测试 | 旧决策摘要不变，新字段能到达 `compile_stage2` |
| 6 | 接通端口 A、B | **第一批** | 双卡输出与单卡逐位一致，报告与请求一致 |
| 7 | 接通端口 C、D | **第二批** | 同上，并与单卡、默认双卡做正式对照 |

第 1–5 步现在就可以做。选优规则沿用现有协议：初筛两次取小，相差超过 10% 补测，正式复测每轮至少降低 3% 才入选。单卡对照始终保留。

## 不在 Arthas 内做的事

- 不修改 `python-core/`、`runtime/`、`src/`。缺少能力时，更新[执行端口需求](arthas-execution-ports.md)。
- 不生成依赖、等待和通信记录，也不计算显存地址。
- 不判断策略在密码学上是否正确。HEFRA 检查合法性，实测核对输出。

## 待定

- 双卡实测带宽。目前机器文件中的链路只有类别，代价估计需要先测一次。
- `/4` 是否同时用于通用负载，还是先只用于原生 ResNet-20。
- 端口 C 和 D 的先后，取决于 HEFRA 的答复。
