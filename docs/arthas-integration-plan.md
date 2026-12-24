# 在 HEFRA 仓库内完整调用 Arthas

**源码接入 · 2026-12-20 · 基于 `feature/arthas-planner-hooks` 的 `1fad9d7`。** [命令用法](../arthas/README.md) · [Python API](../arthas/planner/api.py) · [执行服务](../arthas/plan_server/README.md)

目标是只检出 HEFRA 就能从命令行或 Python 发起搜索，让 Arthas 提出方案，让 HEFRA 编译、执行、检查结果，再把通过复测的配置交给应用。应用下次使用该配置时可以跳过搜索和模型调用。

第一版覆盖现有 HEFRA 后端的通用搜索、原生 ResNet-20、可选 LLM、外部提案与回放、B3 分段实验和代码插槽。首个端到端验收对象是 **一次 Invoke、18 次原生 Boot 的完整 ResNet-20**。保留普通 `hefra compile`、`hefra run` 和现有 MCP 客户端的行为。

**验收范围**　控制器回归使用模拟 GPU 结果和模型回复，还覆盖真实本机 MCP 收发、参数拒绝和目标解析。离线 CUDA 编译只验证能生成执行计划。性能和正确性结论请以对应作业的原始测量、环境和复测报告为准。

### 单卡和双卡 A800 实测

**当前结论　`47e44a0` 上单卡更快。** 固定 B4.7.3 原生整网（**不是 D3 配置**）时，双卡 P2P 的稳态 E2E 比单卡慢 24.4%。早先“双卡降低 9.67%”测的是旧源码快照，不适用于当前代码。

| 稳态 E2E | 第 1 组 | 第 2 组 | 组间差 | 取值 | 旧快照按同一规则取值 | 变化 |
|---|---:|---:|---:|---:|---:|---:|
| 单卡 A800 | 3,475.36 ms | 3,487.39 ms | 0.35% | **3,475.36 ms** | 5,346.88 ms | -35.0% |
| 双卡 A800 P2P | 4,324.22 ms | 4,325.79 ms | 0.04% | **4,324.22 ms** | 4,834.84 ms | -10.6% |

2026-12-22 在 SCNet gpu9 作业 `6948610` 测得，源码为提交 `47e44a0`，未调用模型。旧快照来自作业 `6935331`，两次使用相同的两张卡（UUID 一致）和相同选项。

- **取值规则**　每个配置测 2 组，取较小值。两组相差超过较小值的 10% 时补测第 3 组，取中位数。本次没有补测。每组包含密钥种子 17、23 各三张图、每图三次稳态，取 18 个样本的中位数。第 1 组先单卡，第 2 组先双卡。这是本次作业脚本的规则，`compare` 命令仍按 `--confirm-rounds` 执行固定轮数。
- **计时口径**　从输入上传开始，到输出下载结束，含计算和卡间同步，不含编译、会话初始化、每个会话的首次调用、加解密和连接时间。初始化加首调的中位数，单卡为 6,037.99 ms，双卡为 8,464.09 ms。
- **收益为何反转**　Stage 2 默认启用的 `ks_digits`、`multi_mac`、`ntt_mod_down`、`ntt_rescale` 只支持单卡，目标为多卡时由 [`resolve_fusions`](../python-core/stage2/_native_fusion.py) 关闭。与旧快照相比，单卡的 GPU 任务数从 185,564 降到 122,727，双卡 rank 0 从 138,264 升到 143,658。双卡每次推理的 P2P 流量没有变化，仍为 65,502,969,856 字节。
- **正确性**　六个输入的双卡输出与单卡逐字一致，各 262,144 个 u32。最大复误差为 `1.65e-6`，尾槽最大模为 `1.10e-7`。编译器数值状态保持 `Unknown`。
- **适用范围**　只覆盖这一配置和这对卡。运行期间同一节点有其他用户的作业，没有做排除干扰的对照。

同一作业还在真卡上通过了 `external`、`override`、`pass`、`batch` 四类插槽，以及逐次检查输出的通用测量。`bsgs_conv_block` 按同一规则取值，单卡 49.82 ms，双卡 P2P 40.94 ms，因此双卡是否更快取决于工作负载，需要实测。正式复测保留了单卡对照。初筛与正式排名反转的情况在真卡上没有出现，仍由回放测试覆盖。

原始记录位于外层实验项目的 `output/arthas-hefra-a800-1v2-6948610/`，没有打入源码包。

<details>
<summary>历史结果　作业 6935331，2026-12-20，旧源码快照</summary>

源码为提交基线 `1fad9d7` 加当时尚未提交的本地修改，以作业归档的源码快照为准，不等于该提交本身，早于合入 main 的单卡融合。配置、输入和计时口径同上，采用固定三轮交替。

| 统计 | 单卡 A800 | 双卡 A800 P2P |
|---|---:|---:|
| 第 1 轮，先单卡 | 5,355.43 ms | 4,838.83 ms |
| 第 2 轮，先双卡 | 5,346.88 ms | 4,834.84 ms |
| 第 3 轮，先单卡 | 5,361.65 ms | 4,842.36 ms |
| 全部 54 次稳态 E2E 中位数 | 5,356.25 ms | 4,838.23 ms |
| 18 个会话分别求初始化加首调，再取中位数 | 7,728.26 ms | 8,801.58 ms |

当时双卡稳态延迟降低 9.67%，三轮均通过 3% 门槛。原始记录位于 `output/arthas-hefra-a800-1v2-6935331/`。

</details>

## 1. 使用方式

以下命令从外层项目根目录运行。单独检出 HEFRA 时，在该检出根目录把 `hefra/.venv/bin/hefra` 换成 `.venv/bin/hefra`。原生整网需要匹配的 A800 PCIe、HEFRA 原生构建、CUDA 工具链和 `HEFRA_RUNTIME_LIB`。

```bash
run="work/r20-$(date +%Y%m%d-%H%M%S)"
hefra/.venv/bin/hefra arthas search --benchmark resnet20_native \
  --phase full --policy rule --max-trials 16 --confirm-rounds 3 --out "$run/search"

hefra/.venv/bin/hefra arthas apply --selection "$run/search/selection.json" \
  --out "$run/verify"
```

第一条命令完成单卡对照、配置搜索、调度对比和结果导出。第二条命令在新目录中复用选定配置并重新验证。两条命令默认在本机运行，无需模型账号。`full` 中的 `--max-trials` 分别限制 P2 和 P3，每阶段含对照，复测次数单独计算。

| 入口 | 策略和用途 |
|---|---|
| `search --benchmark bsgs_conv_block` 或 `resnet20_stage` | 通用搜索，支持 `rule`、`external` |
| `search --benchmark resnet20_native --phase p1` | 单卡固定对照，始终跳过模型 |
| 原生整网的 `--phase p2`、`--phase p3`、`--phase full` | 搜索阶段支持 `rule`、`external`、`llm`。单独执行 P3 时用 `--base-config` 指向 P2 的 `recommendation.json` |
| 原生整网的 `--phase compare --gpu-count 2` | 固定参数和首卡，执行单卡与双卡 P2P 三轮交替对照，即使初筛双卡较慢也继续复测 |
| `b3` | 一次模型提案或读取 `--plan`，随后按固定规则完成单卡与双卡分段实验 |
| `slots` | 根据 `--scenarios` 和可选 `--sources` 执行插槽验证，产出待审材料 |

Python 入口与 CLI 共用一个实现。下面假定 HEFRA 源码根已加入独立 Python 3.12+ 环境的模块搜索路径。

```python
from pathlib import Path
from arthas.planner import PlanRequest, plan

result = plan(PlanRequest(
    benchmark="resnet20_native", phase="full", policy="rule",
    max_trials=16, confirm_rounds=3, out=Path("work/r20-python"),
))
if result.selection is None:
    raise RuntimeError(result.stop_reason)
print(result.status, result.selection, result.report)
```

## 2. 哪些代码可以直接复用

执行端和搜索控制器均已位于 HEFRA 仓库内。表中的“外层”指源码来源。单独检出时不读取这些路径。

| 能力 | 原有实现 | 接入方式 |
|---|---|---|
| 编译和测量 | [PlanServer.call](../arthas/plan_server/tools.py)、[MCP](../arthas/plan_server/mcp.py)、[决策解析](../arthas/plan_server/decision.py) 已支持 16 个标准工具及决策格式 `/0` 至 `/3` | 保留工具协议。让本机和远端使用同一套候选、判定与记录逻辑 |
| 原生整网 | [工作负载](../arthas/plan_server/workload.py)、[原生适配](../arthas/plan_server/resnet20_native.py)、[worker](../arthas/plan_server/native_worker.py) 已完成模型、输入、参考结果、运行和验证的绑定 | 迁入外层 `arthas/hefra/native.py`、`native_search.py`、`native_policy.py`，增加跨阶段编排 |
| GPU 与通信调度 | [Stage 2](../python-core/stage2/native.py) 已接收驻留、预算、拷贝队列和 [schedule_policy](planner-hooks.md#schedule-policy) | 保留 HEFRA 对分片、依赖、队列、等待和内存的校验。逐轮记录请求值与编译器实际采用的值 |
| 通用搜索 | 外层 `arthas/hefra/search.py` 已有 `Candidate`、`Trial`、`SearchState`、`RulePolicy`、`ExternalPolicy` 和 `run_search` | 迁入 `arthas/planner/search.py`，保留 `bsgs_conv_block`、`resnet20_stage`，补齐中断和复测失败处理 |
| 模型和连接 | 外层 `arthas/hefra/{__main__,client}.py`、`core/llm/` | 拆开参数解析、连接管理和模型适配，去掉双仓库路径、固定远端脚本及默认申请集群资源的假设 |
| B3 与插槽 | 外层 `arthas/hefra/{b3,b3_server,slotflow}.py`，仓库内已有[代码工具](../arthas/plan_server/codetools.py) | B3 三个工具放在服务端按需注册，客户端编排放在 planner。代码插槽与原生调度分开运行 |

外层的 Dacapo、Poseidon、RuntimePlan 逐 pass Agent 和性能仿真器保留原有用途。它们的数据结构与 HEFRA 的 Stage 2 决策不同。第一版使用现有 HEFRA 工作负载和原生测量结果。

## 3. 调用链和接口

```text
HEFRA CLI / Python 应用
        │ PlanRequest
        ▼
arthas.planner.plan ── 规则 / 外部 JSON / 可选 LLM
        │ 生成候选、检查字段、控制预算
        ▼
call(name, arguments) ── 本机 PlanServer.call 或 PlanClient → MCP stdio
        │
        ▼
PlanServer → 绑定工作负载 → Stage 2 编译 → Runtime 执行 → 正确性检查
        │
        └─ 实际计划、原始样本、错误 → 更新搜索状态 → 继续或导出选择
```

搜索在应用层显式启动。一次搜索可以编译多个候选，单次 `compile_stage2()` 只编译给定决策。编译器和 Runtime 均不回调规划器或模型。

| 接口 | 输入与输出 | 关键约束 |
|---|---|---|
| `plan(request, *, backend=None, llm=None) -> PlanResult` | `PlanRequest` 包含 benchmark、variant、phase、policy、machine、连接设置、预算、最小改善幅度、复测轮次、输出目录和可选基线 | CLI 与 Python 共用请求校验。默认 `local`、`rule`。调用方可注入后端和模型客户端测试 |
| `backend.call(name, arguments)` | 保持现有 `ok/tool/result` 或 `ok/tool/errors` 返回结构 | 本机直接调用，隔离进程和 SSH/Slurm 使用 MCP。仅连接层负责启动、关闭、超时与转发日志 |
| `PlanResult` | `status`、`stop_reason`、`baseline`、`candidate`、`confirmation`、`selection`、`report` 和每套密钥对应的产物引用 | 区分已确认改善、保留对照、仅筛选、失败和连接状态不明。后三种不发布正式选择 |
| `apply(selection, *, backend=None, out)` | 读取已选配置，在目标服务上重新绑定输入和工作负载，编译或复用缓存并验证 | 不再生成候选或调用 LLM。版本、设备或输入不一致时报告差异，禁止沿用旧测量结论 |

**原生整网的调用顺序**

1. 用 `describe_target` 预检机器，原生整网带上 `benchmark="resnet20_native"` 才会检查实际设备和 Runtime。单独解析 TOML 只证明配置可读。
2. 每套密钥调用一次 `prepare_workload`，由服务端提供工作负载 ID、Stage 1 摘要、输入和求值密钥引用。同一阶段的候选复用这些信息。规划器将其与经过检查的候选组合成决策。模型只能填写允许变化的候选字段。
3. 直接调用 `compile`。当前 `validate` 也会完整编译，常规搜索无需先执行它。检查返回的决策、包、参数和版本摘要，读取 `stage2_report.cuda_plan` 及适用的 `schedule`。
4. 调用 `measure`。先检查工具调用成功，再检查 `passed`、样本覆盖、设备和数值结果。原生整网按工作负载、包、参数、有序 GPU UUID 和 Runtime 摘要去重。主动复测和独立诊断不受去重影响。
5. 将实际驻留、传输量、显存、等待、时间、误差或拒绝类别写入记录，交给下一轮策略。连接状态不明时保存 `pending` 和作业标识，停止发新请求，核对服务端 `measurement.json` 后再决定是否重跑。

## 4. 分批实施与验收

以下列出各部分的实现和验收要求。P1、P2、P3 仅指原生整网的三个实验阶段。

### 第 1 批　保护目录，建立独立的源码入口

- [workspace.py](../arthas/plan_server/workspace.py) 的 `staged_in_hefra()` 只在构建期间占用 `arthas/<name>/`，结束后删除。目录已存在时，只接管本工作区上次中断留下且未改动的副本，其余一律拒绝，不覆盖已有文件。`_root()`、实际拷贝前的检查和 [check_merge_gate.py](../scripts/check_merge_gate.py) 的 `--role arthas` 同时保留 `planner` 和 `plan_server`。保证已有工作区也经过检查。
- 在 `arthas/planner/` 放纯 Python 控制器，使用源码模块名 `arthas.planner`。保持 [层注册](../python-core/layers.py) 中的 `default_enabled=False`、`packaged=False`、`auto_expose_py=False`。无需为此改 CMake 或注册新扩展层。
- 从项目根启动，显式把临时目录、服务工作区、日志和结果放入 `work/<运行名>/`。为独立检出补充 Git 忽略规则。调整 [serve_native.sh](../arthas/plan_server/serve_native.sh) 的工作目录来源，避免单仓库运行时默认写到检出目录的上级。

**验收**　覆盖打开、重置、加载、直接暂存和合并门禁。用临时目录内的已有文件检查两个保留目录内容不变。正常插槽仍能创建并通过原有路径检查。

### 第 2 批　迁入搜索控制器，打通本机与 MCP

- 迁入通用搜索、原生三个模块和 `client.py`。提取 `api.py`、`backend.py`、`__main__.py`。用同一 HEFRA 根目录定位源码、目标和版本，去掉 `ROOT / "hefra"` 的二次拼接。源码归档沿用 `HEFRA_COMMIT`，记录控制器与服务端版本和源码摘要。
- 本机默认创建 `PlanServer(workspace=...)`。保留 `sys.executable -m arthas.plan_server serve` 隔离模式和远端 MCP。SCNet 预设使用 SSH 别名 `scnet-ac7` 与 gpu9 机器文件，启动脚本显式传入。通用规则按实际分配的 GPU 过滤卡数和放置候选。
- 在 [python-core/__main__.py](../python-core/__main__.py) 的脚本构建分支之前增加源码态 `arthas` 分发。子进程通过 `sys.executable -P -m arthas.planner` 启动，模块路径指向当前 HEFRA 检出，保留调用方目录对相对路径的解释。测试从外层项目启动时不会误导入同名 `arthas` 包。安装态不查找源码树。
- 修正通用搜索的终止逻辑。断连后跳过后续复测，复测缺样或未过门槛时不能只凭 `incumbent` 非空就宣告成功。保留通用基准现有的预热一次、计时五次取中位数的口径。

**验收**　仅克隆 HEFRA，在外层 `core` 和 `arthas.hefra` 均不可导入的环境中，CLI 帮助、Python 调用和规则回放均可运行。两种连接方式返回相同的标准工具描述、目标解析及已知工具的参数拒绝。普通编译与运行命令不加载 planner。

现在就可以从外层项目根目录运行以下命令，核对执行端的 16 个工具。这里的 `-P` 和显式模块路径用于隔离外层同名包。此检查无需 GPU。

```bash
PYTHONPATH="$PWD/hefra" hefra/.venv/bin/python -BP -m arthas.plan_server \
  --workspace "$PWD/work/arthas-tools/plan" list
```

### 第 3 批　串联原生整网，导出可复用的结果

新增 `arthas/planner/pipeline.py` 编排 `--phase full`。在同一作业分配内，P1 用独立子进程，仅让该进程看到首张已分配的 GPU。P2、P3 共享一个服务连接，使用原分配的可见设备，核对首卡 UUID。P1 失败时立即停止。不能保证同一分配时停止联合对比，分步结果各自保留。

沿用现有的 [P1 单卡目标](../targets/1x_a800_pcie.toml) 和 [P2、P3 整机描述](../arthas/plan_server/machines/scnet_gpu9_8x_a800_pcie.toml)。整机描述列出八张卡，候选只能选择作业实际可见的一或两张卡。比较两种通信方式需要同一作业内至少两张可见卡。

| 阶段 | Arthas 做什么 | HEFRA 返回什么 | 通过条件 |
|---|---|---|---|
| P1 单卡 | 固定 B4.7.3，使用单卡目标、全驻留、12 GiB 参数槽预算，开启 `compare_direct`，不调用模型 | 同机原生入口和规划入口的会话、密文与明文参考检查结果 | 两套密钥、每套三张图，每图一次首调、三次稳态。每条路径共 18 个稳态样本 |
| P2 配置 | 使用决策 `/2`，从单卡对照开始，搜索一或两张 GPU、卡序、P2P 或经主机中转、驻留、预算、队列、打包和编码 | 实际设备、参数加载、传输、显存和耗时 | 双卡使用同一工作负载的单卡参考。确认后的候选或已验证对照写入 `recommendation.json` |
| P3 调度 | 使用 `/3`，固定 P2 配置，只修改 `options.schedule_policy` | 默认与候选调度的 IR、任务摘要、生效及未生效的控制项、耗时和可选跟踪 | 同一设备顺序、参数和输入下与默认调度逐字比较。未获稳定改善时沿用 P2 |

P3 的可调项为 `prefetch_distance`、`batch_limit`、`collective_lookahead`、`collective_index`、`pair_gathers`。`batch_limit` 限制每个 rank 的单次提交，不限制跨 rank 合并后的 VM range。HEFRA 生成实际分片和依赖图。若 P2 选中同步路径，记录 P3 不适用并保留 P2。默认主机中转曾在离线编译时超过 HCG1 容量，只有分组方案能编译时，记录可行性，不能报告同配置的调度加速。

**验收**　每张图对齐 262,144 个 u32，前十槽最大复误差和尾槽最大模均小于 `1e-3`。沿用 GPU 推理和独立明文参考，保留编译器的 `numerical_status=Unknown`。P2/P3 按下列规则选优。

- **初筛**用种子 17 的图 0。同一会话排除首调后测两次，差值除以较小值不超过 10% 时取较小值，否则补测一次取三次中位数。保留所有原始样本。
- **复测**在候选稳态端到端时间至少降低 3% 时立即重测当前最优。正式对照默认交替三轮，每轮每个方案使用密钥种子 17、23，各三张图、每图三次稳态。每轮中位数均达到门槛才确认改善。推荐从完成全部轮次、输出正确且每轮达标的候选中选，按各轮配对加速比的中位数排序，不沿用初筛名次。没有合格候选时保留对照。独立采集的跟踪时间不参与排名。
- **导出**前确认选中配置有完整双种子证据，只有初筛结果时补齐对照验证。`--confirm-rounds 0` 仅用于筛选。无有效对照、数值失败或连接状态不明时保留错误和样本，禁止发布未经验证的选择。

### 第 4 批　接入可选 LLM 与外部回放

- 提取外层 `core/llm/{base,providers,openai_compat}.py` 到 `arthas/planner/llm/`，保留轻量包入口，按需加载。沿用项目的 OpenAI 默认模型配置 `gpt-6.2-sol` 和显式 `--model` 覆盖。P2/P3 从提供方环境变量读取凭据。B3 支持显式 `--key-file` 指向已有 `API/api_key.txt`，使用 `--plan` 时跳过请求。
- 模型只接收白名单内的设备能力、可选参数、实际执行统计与归类后的失败原因。回复为 `candidate` 和理由，或 `stop`。Arthas 校验字段、去重、控制预算和选优。服务端再次校验。模型无权提交任意代码、工作区路径或等待边。
- 每轮记录请求、回复、模型版本、耗时和用量。模型凭据不写入记录，也不传给执行进程。非法和重复提案计入预算。模型失败必须显式标记，避免把规则结果计入 LLM 结果。

**验收**　先用模拟回复和 `--policy external --replay` 覆盖非法回复、停止、重复、断连及下一轮反馈。再在同一批设备、预算和测量规则下对比规则与在线模型，证明后续提案读取了前轮结果。回放提案时重新测量，旧时间不参与排名。

### 第 5 批　补齐 B3 和代码插槽

- 将 B3 控制器迁入 `arthas/planner/b3.py`，把 `b3_info`、`b3_prepare`、`b3_invoke` 迁入 `arthas/plan_server/b3.py`。默认服务仍列出 16 个工具。启用 B3 时让 `list_tools()` 和实际调用都读取实例注册表 `self.tools`，检查会话释放。
- 迁入 `arthas/planner/slotflow.py`，保留 `external`、`override`、`pass`、`batch` 四种场景。代码修改经过工作区、构建审计、逐位验证、测量和 `propose`，只生成待审材料。批量副本单独记录吞吐。原生整网继续禁止插槽和手写 placement。

**验收**　B3 在同一分配上完成单卡与双卡七段推理，保留六次主机刷新，逐段误差小于 `1e-7` 且最终 Top-1 与多项式参考一致。分段墙钟时间与原生整网稳态延迟分表报告。四类插槽分别检查成功与拒绝路径。

## 5. 从推荐配置到再次执行

| 文件 | 作用 |
|---|---|
| `p1/baseline.json`、`samples.csv`、`REPORT.md` | 保存同机对照、原始样本及误差 |
| `p2/`、`p3/` 中的 `state.json`、`trials/`、`recommendation.json` | 保存各轮提案、实际决策、编译报告、样本和阶段选择。P3 读取 P2 的 `candidate`，在当前服务上重新建立对照 |
| `selection.json` | 保存最终来源阶段、配置、确认状态、工作负载描述、版本、目标摘要、有序设备 UUID、Runtime 摘要及每套密钥的决策和产物引用 |
| `selected/<seed>/decision.json` | 每套密钥独立绑定工作负载、Stage 1、求值密钥、目标、选项和可选调度。编译包和参数库用服务端引用及摘要标识，远端路径不当作本地文件打开 |

`apply` 用当前服务重新准备工作负载，重建决策，并核验摘要。双卡先取得单卡参考，带调度策略时还要建立相同配置的默认调度参考。工作区变化时重新生成服务端引用，禁止直接复用旧 `reference_digest`。按选定配置执行整网，返回输出摘要、数值校验、实测样本、`.hefra` 包和参数库引用。回退 P3 时删除 `options.schedule_policy` 并重编默认调度。

当前 [hefra compile --plan](../python-core/cli.py) 接受目标 TOML 或 `cpu`，不能直接读取 `recommendation.json`。独立部署仍应满足 `hefra run` 对可信输入、允许导入项、包摘要和研究模式的要求。实验选择文件不授予执行权限。

## 6. 完成标准与交付边界

1. **独立检出**　在干净的 HEFRA 检出中运行迁入的五组控制器测试、PlanServer、合并门禁和调度测试，验证 CLI 和 Python 在相同回放下选出相同配置。旧外层入口可在独立变更中改为转发，保留一份搜索实现。
2. **真实执行**　分别保存原生 P1、P2 规则与在线模型、P3 默认与候选调度、B3 和插槽的原始记录。新进程用 `apply` 复验完整原生整网，模型调用计数为零。没有稳定收益时能准确返回对照也算通过。
3. **兼容性**　普通编译、运行、默认扩展发现和发布包行为不变。涉及构建或打包时按 [AGENTS.md](../AGENTS.md) 运行打包测试和 Wheel 验证。

**后续扩展**　支持用户自有 `.s1` 时，增加提供输入、密钥引用、参考输出及测量协议的工作负载适配器。单独的 `.s1` 可做编译分析，无法据此判定实测最优。扩展到其他 GPU 或安装包前，需处理当前 A800 预检、基准源码和 `tests/test_m2_multigpu_golden.py` 运行依赖，另行验证设备与发布兼容性。
