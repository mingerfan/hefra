# 基于 HEFRA 现有执行能力的多 GPU 自动调优调度器接口需求

**Arthas 按完整执行计划选卡，HEFRA 在算子内部按数据分片。** Arthas 选择候选配置并比较实测结果，HEFRA 的 Stage 2 负责生成分片、通信、队列和同步，Runtime 按计划执行。本次只需补充负载能力查询和远端任务明细读取，沿用现有执行机制。

## 当前多卡分配的粒度

| 决策位置 | 调度粒度 | 具体含义 |
|---|---|---|
| Arthas 选择协同执行设备 | 一份执行计划对应一组有序 GPU | [原生 ResNet-20](../arthas/plan_server/resnet20_native.py) 一次整网推理使用单卡或双卡，所有层和 Boot 共用该组设备。[通用搜索](../arthas/planner/search.py)可提出 2、4、8 卡候选，仍需具体负载通过编译和验证。 |
| HEFRA 分配计算数据 | 算子内部的 limb 和 digit | [Stage 2](../python-core/stage2/_native_multigpu.py) 在 G 张卡间循环分片。工作基的第 i 个模数分量（limb）归 `rank = i % G`，密钥切换的第 d 个分解组（digit）归 `rank = d % G`。编号从 0 开始。 |
| Arthas 调整执行时序 | 全局策略，最细可定位一条集合通信 | 可以单独调整该通信附近的计算前瞻范围。设备归属保持不变，无法单独给某层、某次 Boot 或某个内核指定 GPU。 |
| Arthas 选择数据并行副本 | 输入的批次索引与单卡副本 | [通用 Batch 测试](../arthas/planner/slotflow.py)中，每张参与卡各运行一份完整单卡执行包。当前用同一测试输入测并发吞吐量，原生 ResNet-20 未接入副本模式。 |

**双卡示例**　作业获得 8 张卡后，Arthas 可以用 `target.gpus=["gpu0","gpu4"]` 选择其中两张，依次对应 rank 0、1。[原生整网输入](../benchmarks/resnet20_native/verify_gpu.py)有 25 个有效工作 limb，GPU 0 负责偶数编号的 13 个，GPU 4 负责奇数编号的 12 个。上传时两侧补齐到相同长度。交换设备顺序会交换两卡承担的分片，整网仍由两卡共同执行。

## 双方如何对接

通过 `hefra arthas search` 或 [`arthas.planner.plan()`](../arthas/planner/api.py) 启动搜索。同进程直接调用 [`PlanServer.call(name, arguments)`](../arthas/plan_server/tools.py)，独立进程或远端由 [`PlanClient`](../arthas/planner/client.py) 通过 MCP 调用同一组工具。下图包含拟补充的负载限制和任务查询。

```mermaid
sequenceDiagram
    participant A as Arthas 调度器
    participant P as PlanServer
    participant C as HEFRA 编译器
    participant R as HEFRA Runtime
    A->>P: describe_target 传入目标机器
    P-->>A: 可见 GPU、拓扑与 P2P 能力
    A->>P: prepare_workload 传入负载和种子
    P->>C: Stage 1 生成或复用计算图
    C-->>P: .s1
    P-->>A: 工作负载 ID、编译输入与负载限制
    loop 比较候选方案
        alt 多卡协同
            A->>P: compile 提交有序 GPU、通信和调度选项
        else 多卡副本
            A->>P: compile 提交设备列表和批次映射
        end
        P->>C: Stage 2 校验并生成执行计划
        C-->>P: 执行包、调度报告或拒绝原因
        P-->>A: 实际配置、任务摘要、按需返回的明细或错误
        opt 编译通过且需要实测
            A->>P: measure 提交同一决策、负载 ID 和对照信息
            P->>R: 加载执行包并运行
            R-->>P: 输出、计时与传输量
            P-->>A: 校验结果、延迟或吞吐量
        end
    end
    Note over A,P: Arthas 复测优选方案并保存结果
```

## 接口参数

以下 7 类功能复用 4 个 [PlanServer 工具](../arthas/plan_server/README.md)。发送字段属于 `arguments`，返回字段属于 `result`。成功时 `ok=true`，调用失败时 `ok=false`，`errors[]` 给出 `stage`、`type`、`message` 和可选的 `field`。标为**拟增**的字段尚未实现。

### 设备与负载查询

| 工具 | Arthas → HEFRA | HEFRA → Arthas |
|---|---|---|
| `describe_target` | `target` 传机器 TOML 路径。原生搜索加 `benchmark="resnet20_native"`，通用搜索可加 `allocation=true`。两者互斥。 | `target` 返回目标配置。原生搜索另返 `environment.devices[]`（`physical_device`、`uuid`、`memory_mib`）、`environment.peers`（有向 P2P 可用性）和 `environment.topology`。通用查询按需返回 `visible_gpus`（设备 ID 到 UUID 的映射）。 |
| `prepare_workload` | `benchmark` 为负载名，可选 `variant`（对象）、`catalog`（参数集）和 `seed`（整数）。原生整网使用 `{}`、`rational`，种子取 17 或 23。 | `id` 标识工作负载。`s1`、`s1_sha256` 和 `evk_content_ids` 分别提供计算图路径、摘要和密钥标识文件路径，原生路径另返 `hefra.commit`。 |

**拟增**　由 `prepare_workload` 返回 `capabilities[]`。每项列出 `mode`（`single`、`cooperative` 或 `replicas`）、`gpu_counts`（允许的卡数列表）、`transports` 和 `schedule_controls`（可选传输方式和策略字段名列表）。Arthas 结合可见设备和链路条件筛选候选。

### 选卡与跨卡通信

**发送**　`compile` 接收 `decision`。Arthas 使用[内联格式](../arthas/plan_server/decision.py)，`decision.json` 放决策对象，`decision.files` 可选，按文件名传入文本。下文的 `target`、`options` 和 `placement` 都相对于 `decision.json`。

- [`Candidate.decision()`](../arthas/planner/search.py) 将 `prepare_workload` 返回的 `s1`、`s1_sha256` 填入 `s1.path`、`s1.sha256`，原样传入 `evk_content_ids`。原生搜索还传 `workload=id` 和 `hefra_commit=hefra.commit`。配置搜索的 `schema` 为 `arthas-hefra-decision/2`，固定配置调度为 `arthas-hefra-decision/3`。
- `target.base` 为机器 TOML 路径，`target.gpus` 是互不重复的物理 GPU ID 有序数组，长度决定卡数。多卡必传 `target.transport`，整个通信域选 `p2p` 或 `host_staged`（主机中转），单卡省略。

**返回**　`stage2_report.devices` 给出实际设备顺序。协同模式下，`stage2_report.cuda_plan` 的 `transport` 和 `launches_per_rank` 给出实际通信方式和各卡的计算启动次数。

### 参数显存与加载

通过 `compile` 的 `options` 调整参数开销，各卡使用同一预算。[原生搜索](../arthas/planner/native_policy.py)限制槽数为 1–4096，单槽及总预算各不超过 80 GiB。实际结果从 `stage2_report.cuda_plan` 读取。

| Arthas 发送字段 | 取值与控制作用 | HEFRA 返回字段 |
|---|---|---|
| `parameter_residency` | `resident` 全常驻、`auto` 自动选择、`streaming` 按需加载 | `parameter_residency` 为实际模式，可能是 `partial`。`initialization_parameter_bytes` 和 `steady_parameter_bytes` 分别列出各卡初始化和稳态加载字节数。 |
| `parameter_budget_bytes`、`num_slots`、`slot_bytes` | 正整数，分别限制每卡参数槽总字节数、槽数和单槽字节数。预算只覆盖参数槽。 | `slots` 为实际槽数，`slot_bytes` 为所有槽容量之和，`largest_slot_bytes` 为最大单槽容量，`reserved_vram_per_rank` 为每卡预留显存字节数。 |
| `pack_slabs` | 布尔值，控制参数打包 | `pack_slabs` 表示实际是否启用。 |

### 计算与通信调度

Arthas 固定选卡、通信和参数配置，通过 `compile` 的 `options.schedule_policy` 提交[异步推理策略](planner-hooks.md#schedule-policy)。默认对照省略该对象。指定时传 `version=1`、`scope="inference"` 和至少一个控制项。HEFRA 在 `stage2_report.schedule` 返回 `policy`、未生效项 `inactive` 及变更统计。

| Arthas 发送字段 | 取值与控制粒度 | HEFRA 返回的变更统计 |
|---|---|---|
| `prefetch_distance` | 整数 0–64，限制参数加载可提前的合批前任务数 | `moved_loads`，移动的加载数 |
| `collective_lookahead`、可选 `collective_index` | 在通信后查找 0–64 个任务内的独立计算，0 表示保留原顺序。省略编号时作用于全部集合通信。指定时须使用当前计划中有效的通信表下标 0–16383。 | `changed_forks`，计算与通信相对顺序发生变化的分支数 |
| `pair_gathers` | 布尔值，合并符合条件的双卡收集操作 | `regrouped_sources`，改变分组的来源数 |
| `batch_limit` | 整数 1–262144，限制每个 rank 一次计算提交包含的内核调用数，与输入样本数无关。跨 rank 合并后的 VM range 可以超过该值 | `split_batches`，因上限拆分的批次数。`max_batch_sites` 和 `dispatch_ranges.rank_submission_max_sites` 为每 rank 单次提交的实际最大值，`dispatch_ranges.vm_range_max_sites` 为合并后的最大值 |

### 编译计划查询

**发送**　沿用 `compile(decision)`，可选 `force=true` 强制重编译。Arthas 先核对编译结果，再决定是否实测。

**返回**　`decision_digest`、`cached`、`model`、`model_sha256`、`params` 分别给出决策摘要、缓存命中状态、执行包路径及摘要、参数目录。异步计划的 `stage2_report.schedule` 提供 `tasks`（按类型计数）、`waits`（等待边数）、`max_batch_sites`、`dispatch_ranges`、`tasks_sha256` 和 `examples`。原生调度导出的 `stage2_report.ir["tasks.jsonl"].file` 是服务端路径。

**拟增**　`compile` 可在 `decision` 外传 `task_page.offset`（从 0 开始的偏移量）和 `task_page.limit`（正整数条数）。HEFRA 从已有 [`tasks.jsonl`](../python-core/stage2/_schedule_policy.py) 返回 `task_page.available`、`task_page.items[]`、`task_page.next_offset`。未导出时 `available=false`，末页的 `next_offset=null`。

每条任务含 `id`、`kind`、`rank` 和直接依赖 `waits[]`。集合通信另含 `hcg`、`op`、`root`。**只有 `kind="collective"` 的 `hcg` 可填入 `collective_index`**，任务 `id` 仅用于识别任务和追踪依赖。

### 多卡副本配置

**发送**　通用 [Batch 路径](../arthas/planner/slotflow.py)使用 `arthas-hefra-decision/1`。除设备列表外，设置 `placement="placement.toml"`，在 `decision.files["placement.toml"]` 传入分配文件。下例将输入 `x` 的两个批次索引映射到两个 rank。

```toml
schema_version = 1
[placements.x]
domain = "gpu_mesh"
kind = "shard"
axis = "batch"
rank_map = [[0], [1]]
```

**返回**　`compile` 的 `stage2_report.replicas` 列出有输入映射的副本设备。`measure` 返回 `replicas`、`per_replica_median_ms`、`per_replica_errors` 和总吞吐量 `throughput_per_s`。副本模式与多卡协同分片、`schedule_policy` 互斥。

### 执行验证与反馈

**发送**　`measure` 必传与编译时相同的 `decision` 和 `workload`（`prepare_workload` 返回的 `id`）。可选 `devices`（有序物理设备 ID）、`warmup`（预热次数）、`repeats`（测量次数）和 `tolerance`（误差阈值）。原生整网固定 `warmup=1`、`repeats=3`、`tolerance=0.001`。

- 原生双卡配置用 `reference_digest` 引用同一工作负载已验证的单卡结果。调整调度策略时改用相同有序设备、参数和基础配置下的默认调度结果。该值取自对应对照测量返回的 `digest`。
- 原生搜索可传 `primary_only=true`，在种子 17 的首张输入上用 `screen=true` 初筛，或用 `trace=true` 单独采集[性能跟踪](../arthas/plan_server/native_trace.py)。两者互斥。

**返回**　Arthas 先检查 `passed`，失败时查看 `errors[]` 或误差记录。通过后用 `digest` 关联决策，读取最大误差 `max_abs_error`、耗时样本 `samples_ms`、中位数 `median_ms`、预留显存 `reserved_vram_bytes` 和传输量 `traffic_bytes`。协同执行比较稳态端到端延迟，副本执行比较 `throughput_per_s`。跟踪结果 `trace` 用于分析瓶颈，选优采用关闭跟踪后的复测结果。
