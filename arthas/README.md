# Arthas

[规划器](planner/api.py) 和 [PlanServer](plan_server/README.md) 都在 HEFRA 源码树内。Arthas 根据实测提出并选择配置，HEFRA 负责实际分片、调度、编译、运行和验证。普通编译不会加载规划器。完整接口和测量规则见[实施方案](../docs/arthas-integration-plan.md)。

## 快速开始

单独检出 HEFRA 后从检出根目录运行。在包含外层 Arthas 的项目根目录运行时，把下列命令的 `.venv/bin/hefra` 换成 `hefra/.venv/bin/hefra`。输出目录须为空或尚未创建。默认本机直调，无需配置模型。使用原生整网前按 [PlanServer 环境要求](plan_server/README.md) 配好 HEFRA 构建、CUDA、A800 PCIe 和 `HEFRA_RUNTIME_LIB`。

```bash
.venv/bin/hefra arthas --help
run="work/r20-$(date +%Y%m%d-%H%M%S)"
.venv/bin/hefra arthas search --benchmark resnet20_native --phase compare \
  --gpu-count 2 --confirm-rounds 3 --out "$run/compare"
.venv/bin/hefra arthas apply --selection "$run/compare/selection.json" --out "$run/verify"
```

`compare` 在同一分配上依次使用首卡和前两卡 P2P，固定全驻留、12 GiB 参数预算、异步队列和打包选项。每次调用执行完整的 ResNet-20，包含 18 个原生 Boot。两套密钥各三张图。正式测量每张图排除首调，再执行三次。三轮交替复测共 54 次稳态调用每组。每张图用单卡结果逐字核对双卡输出。初筛另记，首调、初始化、编译、加解密和诊断时间不计入稳态 E2E。

- 在 `SEARCH.md` 查看配对中位数，在 `comparison.json` 查看汇总，在 `samples.csv` 查看每次稳态执行的原始数据。完整的编译及测量记录保存在 `trials/`。
- 在 `result.json` 查看状态。原生 P2、P3、full 和 compare 只在确认改善或保留完整验证的对照时导出 `selection.json`。仅筛选、失败和断连均不导出。若出现 `transport_unknown`，请先检查 `state.json` 或 `baseline.json` 的 `pending` 和远端任务记录。
- `apply` 重新准备同一组输入和密钥，检查版本、设备顺序、Runtime、目标和产物摘要，重建本次执行的对照。它不会使用旧路径执行命令，也不会发起模型请求。新结果保存在 `verification.json` 和 `trials/`。

Slurm 可能在两次分配中给出同样的 GPU 编号和不同的 UUID。跨作业时，若 `apply` 报 `ordered GPU UUIDs changed`，请在新分配内重新确认配置。也可先申请双卡，在同一作业内执行上述两条本机命令。Python 调用可在同一连接中连续执行，示例如下。

```python
from pathlib import Path
from arthas.planner import Connection, PlanRequest, apply, plan
from arthas.planner.backend import connect

root = Path("work/r20-paired")
conn = Connection(remote="mcp", gpu_count=2)
with connect(conn, root, "compare") as server:
    request = PlanRequest(root / "search", phase="compare", connection=conn)
    result = plan(request, backend=server)
    if not result.selection:
        raise RuntimeError(result.stop_reason)
    verified = apply(result.selection, backend=server, connection=conn, out=root / "verify")
    print(verified.status, verified.report)
```

## 其他入口

| 命令 | 行为 |
|---|---|
| `search --phase p1` | 仅一张可见 A800。用固定配置对照 HEFRA 直接执行路径 |
| `search --phase p2` | 比较驻留、设备、通信和编译选项 |
| `search --phase p3 --base-config PATH` | 读取 P2 的 `recommendation.json`，固定配置后搜索调度。可附加 `--trace` |
| `search --phase full` | 共用一次分配串联 P1、P2、P3。每个搜索阶段独立应用 `--max-trials`。选中同步路径时跳过 P3 |
| `search --benchmark bsgs_conv_block` 或 `resnet20_stage` | 在实际可见的 GPU 上运行通用搜索，支持 `rule` 与 `external` |
| `b3 --plan PATH` | 读取含 `choice.transport`、`choice.pack_slabs` 和 `choice.hypothesis` 的计划。七段整网含六次主机刷新，墙钟口径单列。省略 `--plan` 将发起一次 OpenAI 规划，可指定 `--key-file` |
| `slots --scenarios external,override,pass,batch` | 验证插槽并生成待审材料。默认用模板，可用 `--sources override=目录` 等提供源码。batch 至少需要两张卡 |

每条命令都需指定 `--out`。在原生 P2、P3、full 中使用 `--policy llm` 才会在线生成候选。默认读取 `OPENAI_API_KEY` 并使用 `gpt-6.2-sol`，可用 `--provider` 和 `--model` 覆盖。`--policy external` 从标准输入逐行读 JSON。`--replay` 可指向 JSONL 或旧的 `external/` 目录，full 则指向含 `p2/external/` 和 `p3/external/` 的运行目录。回放仅复用提案，全部候选重新测量。示例提案为 `{"candidate":{"gpus":["gpu0","gpu1"],"transport":"p2p"}}`，结束时发送 `{"stop":"done"}`。

`--remote mcp` 启动隔离的本机服务。`--remote scnet-gpu9 --server-script /path/to/serve.sh` 经 SSH 别名 `scnet-ac7` 启动 Slurm 步骤，要求远端已部署源码并加载工具链。可指定 `--ssh-config`、`--gpu-count` 和 `--time-limit`。启动脚本只向 stdout 输出 MCP 消息。原生启动示例见 [serve_native.sh](plan_server/serve_native.sh)。B3 自定义启动脚本需执行 `python -m arthas.plan_server --b3 serve`。

从外层根目录使用 Python API 时可运行 `PYTHONPATH="$PWD/hefra" hefra/.venv/bin/python -BP`，再按[示例](../docs/arthas-integration-plan.md#1-使用方式)调用 `plan` 和 `apply`。在独立 HEFRA 检出中可用 `uv run --locked --with pytest python -m pytest -q arthas/planner/tests arthas/plan_server/tests tests/test_merge_gate.py` 运行不依赖在线模型的测试。

## 隔离方式

- **默认不参与构建**（`default_enabled=False`）：默认构建、`--extensions hoisted` 与 `--extensions packaged`
  都不包含本目录，也不监听本目录的变化。只有运行本目录下的脚本，或显式传入 `--extensions all` /
  `--extra-ext arthas/<name>` 时才会编译。
- **不进发布包**（`packaged=False`）：不随 Wheel 分发，也未加入 `MANIFEST.in`。
- **独立命名空间**：子目录 `arthas/<name>/` 映射为 `hefra.arthas.<name>`；C++ Pass 名必须以
  `arthas-<name-with-hyphens>-` 开头，宿主函数前缀为 `arthas_<name>_`，不会与其他层重名。
- **合并门禁**：benchmark 与 hoist 角色都不允许修改本目录；`--role arthas --target <name>` 只允许改
  `arthas/<name>/`（保留 `plan_server/` 和 `planner/`），有 C++ 源码时再按 `--extra-ext arthas/<name>` 构建一次。
- **插槽**：哪些地方可写、经什么挂接点进入 hefra、要过哪些门禁，见 hefra 发布的 `hefra.slots`
  （`python-core/slots.py`）和 [`docs/planner-hooks.md`](../docs/planner-hooks.md)。Arthas 经
  [`plan_server`](plan_server/README.md) 的代码工具写插槽，不直接改本目录以外的文件。

## 扩展用法

每个接入点放在独立子目录 `arthas/<name>/`（`<name>` 为合法的 Python/C++ 标识符，用下划线分隔），
C++ 扩展规则与 [`AGENTS.md`](../AGENTS.md) 第 2、3 节相同。

```bash
uv run --locked hefra arthas/<name>/run.py      # 在独立 Profile 中编译本目录扩展并运行
```

本层的 `auto_expose_py=False`：只含 `.py` 的子目录不会被当作扩展。需要导出成 `hefra.arthas.<name>`
子模块的 Python 文件，要在 `hefra_ext.py` 的 `ExtensionSpec(python_sources=...)` 中显式声明。
