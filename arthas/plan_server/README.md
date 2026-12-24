# plan_server：Arthas 调用 hefra Stage 2 的规划工具

从 HEFRA 源码直接运行搜索、单卡和双卡比较以及结果复验，见[规划器用法](../README.md)。默认服务提供 16 个标准工具。`python -m arthas.plan_server --b3 serve` 额外启用 `b3_info`、`b3_prepare`、`b3_invoke`，需要在同一连接中按此顺序调用，切换配置或关闭服务时释放分段会话。

通用搜索和插槽可在 `describe_target` 传入 `allocation=true` 查询按 CUDA 可见顺序排列的 SM80 物理卡号与 UUID。原生整网使用 `benchmark="resnet20_native"` 进行独立预检。联合流程在 P1 的 `describe_target` 与 `measure` 使用 `first_visible=true`，由服务发现首卡 UUID 并仅对 P1 子进程设置可见性。原生搜索保留原始分配。


设计见 Arthas 侧的《Arthas 旁路接入 hefra 设计方案》（P1–P4）；hefra 侧新增的挂接点见 [`docs/planner-hooks.md`](../../docs/planner-hooks.md)。

Arthas 在 hefra 外面做 Stage 2 决策（卡数、通信、配置），写成**决策文件**；这里的工具把决策交给
hefra 校验和编译，并把结果或 hefra 的拒绝原因原样返回。工具的描述和 MCP 同形，可以三种方式调用：
命令行一次一个、MCP stdio 服务、Python 进程内（需要 hefra 的环境，Python ≥ 3.12）。

本目录只有 `.py` 文件、没有 `hefra_ext.py`，arthas 层又是 `auto_expose_py=False`，所以 hefra 的构建
不会把它当成扩展，也不会编译它。

## 用法

在 hefra 检出目录、hefra 自己的环境里运行：

```bash
python -m arthas.plan_server list                         # 工具清单（MCP 工具描述）
python -m arthas.plan_server call describe_target --args '{"target": "hefra:targets/2x_v100_pcie.toml"}'
python -m arthas.plan_server call compile --args '{"decision": "path/to/decision"}'
python -m arthas.plan_server serve                        # MCP over stdio
```

`python` 指 hefra 的 `.venv/bin/python`（或 `uv run --locked python`）。`call` 在 stdout 只打印一个
JSON 结果，成功退出码 0、被拒绝 1；hefra 调用的 nvcc 等工具的输出被转到 stderr。

工作目录（派生的 target、内联决策、编译产物）默认是 `~/.cache/hefra-arthas-plan`，用
`--workspace` 或 `ARTHAS_PLAN_WORKSPACE` 改。

## 结果格式

```json
{"ok": true,  "tool": "compile", "result": {...}}
{"ok": false, "tool": "validate", "errors": [{"stage": "stage2", "type": "ValueError", "message": "..."}]}
```

`stage` 说明是哪一层拒绝的：

| stage | 含义 |
|---|---|
| `arguments` | 工具参数不对 |
| `decision` | 决策文件格式或字段不对，`field` 指出哪个字段 |
| `target` | hefra 的 `hw.load_query` 拒绝了 target / profile / placement |
| `stage2` | hefra Stage 2 拒绝了这个决策，也就是决策本身不合法 |
| `artifact` | `.s1` 读不了或没通过 Gate 1B |
| `runtime` | 编译通过，但运行时打开或执行失败（只有 `measure` 会返回） |
| `environment` | 这台机器编译或运行不了：没有原生构建、不是 Linux、没有 nvcc、找不到 CUDA 运行库等。与决策无关 |
| `internal` | 本服务的 bug |

## 决策文件

一个候选对应一个目录，里面有 `decision.json`，以及它引用的文件：

```json
{
  "schema": "arthas-hefra-decision/0",
  "s1": {"path": "/data/model.s1", "sha256": null},
  "target": {"base": "hefra:targets/4x_v100_pcie.toml", "gpus": ["gpu0", "gpu1"], "transport": "p2p"},
  "collective_domain": null,
  "placement": null,
  "profile": "profile.toml",
  "evk_content_ids": null,
  "options": {"encode_route": "auto", "num_slots": 8},
  "kernel_bindings": [],
  "provenance": {"proposer": "rule", "hypothesis": "两卡 p2p，8 个参数槽"}
}
```

- 相对路径相对于决策目录；`hefra:` 开头的相对于 hefra 检出目录。
- `target` 三种写法：
  - `"cpu"`：hefra 默认的单 CPU 计划（同 `hefra compile --plan cpu`），此时不能给 profile、placement、collective_domain。
  - 一个 target TOML 的路径。
  - 派生写法 `{"base", "gpus", "transport", "domain"}`：从整机 target 里挑出 GPU（按 rank 顺序），加一个集合通信域。
    卡数和通信方式就用这个表达。派生出的 TOML 写到工作目录，按内容寻址。
- 决策 `/0` 和 `/1` 的 `options` 支持以下字段。可空选项的 `null` 表示使用默认值。
  `residue_format`、`encode_route`（同 `--encode-route` 的七个值和别名）、`num_slots`、`slot_bytes`、
  `async_queues`、`pack_slabs`、`fuse_pointwise_nvptx`、`backend`、`device`。
- `kernel_bindings`、`kernel_overrides`、`stage2_passes` 见下一节（P3，schema /1）。
- `provenance` 只做记录，不进决策摘要。
- 决策摘要 = `.s1` 身份（manifest 和 bytecode 的摘要）+ 派生后 target 和其他引用文件的摘要 + 选项。

工具也接受内联写法 `{"json": {...decision.json...}, "files": {"profile.toml": "..."}}`，服务会把它写到
工作目录再处理。服务跑在远端时，Arthas 不用先传文件。

## 工具

| 工具 | 输入 | 输出 | 需要原生构建 |
|---|---|---|---|
| `describe_artifact` | `s1`，`ir`（默认 true） | 环的阶、各 level 的 limb 数、接口、EVK、raw 权重；`ir` 时再跑 Gate 1B 并统计算子 | 只读 manifest 不需要；IR 统计需要 |
| `describe_target` | `target`（三种写法），可选 `profile` | hefra 校验后的设备、链路、通信域；有 profile 时给出每 MiB 的拷贝和集合通信估计 | 不需要 |
| `validate` | `decision` | 决策摘要，或被拒绝的原因。第一版用完整编译到临时目录代替 dry-run | 需要，且 Stage 2 只能在 Linux |
| `compile` | `decision`，可选 `out`、`force` | `.hefra`、参数库、`inspect.json` 和摘要（rank、传输方式、调度点数、集合通信组数）；按决策摘要和 hefra 版本缓存。命中时重新核对参数清单和每个参数文件，缺失或损坏时报 `artifact` 错误。`force=true` 补回缺失文件；损坏的文件要先删除，或换新的 `out` | 同上；CUDA 还要 nvcc |
| `prepare_workload` | `benchmark`（`bsgs_conv_block`、`resnet20_stage`、`resnet20_native`、`custom_double`），可选 `variant`、`catalog`、`seed` | 生成测试数据、参考输出、Stage 1 和测试密钥，返回 workload id、`.s1` 路径和决策要引用的 `evk_content_ids` 路径 | 需要 |
| `measure` | `decision`、`workload`，可选 `devices`、`repeats`、`warmup`、`tolerance`、`runtime_lib` | 编译（走缓存）、加密、在指定物理卡（默认是决策里的 `gpus`，按 nvidia-smi 编号；批量放置时是全部副本）上运行、每次调用（含预热）后在计时区间外解密并比对；返回每次调用的耗时、中位数、各轮最大误差、是否通过、`failed_rounds`（出错的阶段、轮次和设备）、显存、传输字节和吞吐 | 需要，且要独立的 CUDA 运行库（`HEFRA_RUNTIME_LIB`） |
| `estimate` | `decision`（要带 profile） | 用 hefra 的代价表给 NTT 和基转换定价，并列出定不了价的算子。很粗：不含通信、拷贝和主机时间 | 需要 |

<a id="native-p1"></a>

## B4.7.3 原生 ResNet-20 单卡基线

使用 [整网复现环境](../../benchmarks/resnet20_native/README.md)，为两套密钥及独立对照预留充足的节点本地空间。
启动前加载 CUDA、编译器和 HEFRA 的 Python 环境，设置 `HEFRA_RUNTIME_LIB`。可用
`bash arthas/plan_server/serve_native.sh` 启动标准服务。它为每次运行在 `ARTHAS_NATIVE_WORK_ROOT`
（默认检出目录内的 `work/`）下创建独立的 `ARTHAS_PLAN_WORKSPACE` 和 `TMPDIR`。
`HEFRA_PYTHON` 默认使用检出目录的 `.venv/bin/python`。无 Git 的部署包需设置 `HEFRA_COMMIT` 为完整提交号。

1. 用 `describe_target` 传入 `{"target":"hefra:targets/1x_a800_pcie.toml","benchmark":"resnet20_native"}`。
   该预检加载原生扩展和 CUDA Runtime，核对唯一可见的 SM80 A800 PCIe 与驱动 UUID。逻辑设备为 `gpu0`。
   环境和工作负载中的 `cpu_golden=false` 表示本流程仅执行 GPU 推理，保留独立明文参考。
2. 每次 `prepare_workload` 指定 `benchmark="resnet20_native"` 和 `seed=17`（默认）或 `23`。
   只接受空变体和 `rational` 目录。两套密钥共用审计后的 Q25→Q2 整网。返回的 `stage1_root_digest`
   使用 HEFRA 的控制文件和原始数据引用，`s1_sha256` 使用 MCP 的 manifest 与字节码摘要。
3. 在决策顶层加 `workload`，填返回的 ID，固定 `s1.path`、`s1.sha256`、`evk_content_ids` 和上面的目标。
   可以传 `hefra_commit`。直接调用 `compile`，无需先 `validate`。服务端固定 u32、coeff、异步队列、
   slab 打包、全驻留及 12 GiB 参数槽预算，在绑定后的编译和执行中启用研究模式。工作负载、
   实际选项和版本都进入摘要。复用时重验包、参数清单、明文参数和求值密钥的文件内容。
4. `measure` 传相同决策和 `workload`。每张图独立打开 Session，记录首调和三次稳态。可设
   `primary_only=true` 只执行 17/0，或 `compare_direct=true` 用上游 CUDA 入口独立重编并同机复测。
   验证进程仅接收执行包，客户端解密时核对首十槽复误差及尾槽最大模均小于 `1e-3`。同机对照时
   逐字核对两条 GPU 路径每张图的 262,144 个 u32。检查结果以 `passed` 为准，编译器 `numerical_status` 保留 `Unknown`。

<a id="native-p23"></a>

## B4.7.3 配置搜索与调度对照

`arthas-hefra-decision/2` 允许 `parameter_residency` 取 `resident`、`auto`、`streaming`，
`parameter_budget_bytes` 指定每卡参数槽的字节预算。`param_copy_queue` 接受单卡异步执行的队列 0、1、2。
`arthas-hefra-decision/3` 额外接受 [`schedule_policy`](../../docs/planner-hooks.md#schedule-policy)。
省略策略字段即可重建对照。原生工作负载默认沿用 P1 参数，固定 u32、CUDA 后端和研究模式，
预算为正且不超过 80 GiB，禁止代码插槽、手写 placement 和批次复制。

1. `describe_target` 传 `benchmark="resnet20_native"` 与整机路径
   `hefra:arthas/plan_server/machines/scnet_gpu9_8x_a800_pcie.toml`。服务记录可见设备的实际 UUID、
   物理编号、双向 CUDA peer 能力、拓扑和每次测量前的时钟、温度及功耗。仅描述 TOML 时省略 `benchmark`。
2. 沿用 P1 的 `prepare_workload`，将返回的 ID、Stage 1 身份和 EVK 路径填入决策。
   下列片段以单卡部分驻留预取对照为例。双卡按 rank 顺序提供两个可见的物理 GPU 编号，
   加 `target.transport` 为 `p2p` 或 `host_staged`。单卡不传该项。

```json
{
  "schema": "arthas-hefra-decision/3",
  "target": {"base":"hefra:arthas/plan_server/machines/scnet_gpu9_8x_a800_pcie.toml","gpus":["gpu0"]},
  "options": {
    "parameter_residency":"auto",
    "parameter_budget_bytes":8589934592,
    "schedule_policy":{"version":1,"scope":"inference","prefetch_distance":0}
  }
}
```

3. `compile` 返回 `stage2_report.cuda_plan` 和异步路径的 `schedule`。原生 `/3` 对照和候选均将四份 IR、
   `tasks.jsonl` 留在编译包同级的 `schedule/`，报告包含路径、长度和 SHA-256。策略和版本进入编译缓存键。
4. 先测并验证单卡对照。双卡计划的 `measure.reference_digest` 必须引用同一工作负载、相同样本覆盖的单卡结果。
   调度候选引用同一组有序 UUID、相同选项和参数的默认调度结果。服务重新核验文件摘要，在客户端解密前逐字比较
   完整输出，失败时记录首个差异位置。`primary_only=true, screen=true` 在同一会话自适应采集两或三次稳态。
   正式复测关闭二者，每套密钥采集九次稳态。保留 `warmup=1, repeats=3, tolerance=0.001`。
5. `primary_only=true, trace=true` 单独跟踪第二次调用，不允许同时开启 `screen`。检查 `trace.status` 和
   `passed` 两个字段。单卡轨迹按物理 dispatch 归因，双卡轨迹列出每个 rank 的忙时和未归因时间。
   推理期间参数加载量与通信量分别来自 VM、HCG 和 Runtime 计数器的交叉核对。显存为每卡静态预留及运行时总量，
   不包含驱动上下文开销。

## 代码插槽（P3）与 hefra 新挂接点（P4）

改代码只写插槽。插槽清单优先用 hefra 自己发布的 `hefra.slots`（`python-core/slots.py`，`hefra-slots/1`，
P4 分支上才有）；没有时退回本目录 `slots.py` 里手写的 v0（`hefra-slots/0`，只含 f588497 已有的四类）。

| 工具 | 作用 |
|---|---|
| `list_slots` | 插槽清单（来源、缺失的挂接点）和已有工作区 |
| `describe_slot` | 一个插槽的挂接点、可写文件、门禁、限制、ABI 说明；kernel 替换列出全部可替换的内置导出及其 ABI |
| `open_workspace` | 按插槽模板新建（或重开）工作区 `arthas/<name>/`；`reset` 丢弃已有源码 |
| `read_workspace` | 工作区文件（含内容）、源码摘要、构建记录 |
| `write_source` | 写一个文件；只能写 `arthas/<name>/`，后缀按插槽限定 |
| `build` | CUDA 插槽：nvcc（遵守 `HEFRA_NVCC`/`HEFRA_PTXAS`）+ hefra 的 sidecar 和 CUBIN 审计；C++ 插槽：`hefra --extra-ext arthas/<name> --build-only` |
| `verify` | 外部 kernel：随机规范余数上的 kernel 单测（逐位）+ custom_double 整网；kernel 替换和 Stage 2 pass：同一密文分别过内置计划和候选计划，输出字逐位比对，再解密 |
| `compare` | 同一工作负载的两份决策，同一密文各跑一次，逐位比对输出字再解密 |
| `propose` | 打包待审：文件、相对模板的 diff、构建记录、最近一次 verify、hefra 合并门禁（arthas 角色）路径检查。不合并 |

工作区在 `<workspace>/slots/<name>/`（`src/` 是 Arthas 写的文件，`build/`、`verify/`、`propose/` 是证据），
不在 hefra 检出目录里：`serve.sh` 每次启动都会 rsync 覆盖检出目录。C++ 插槽只在构建和子进程编译期间拷到
`arthas/<name>/`，结束后删除。该目录已存在且不是本工作区留下的未改动副本时，构建以 `build` 错误停止，不覆盖。
两个工作区用同一个插槽名时须先后构建。

决策文件 `arthas-hefra-decision/1` 新增三个字段（/0 仍可用，但不能带插槽）：

```json
"kernel_bindings":  [{"workspace": "ext_double"}],                 // 外部 kernel：按 slot.json 的 semantic_id 绑定
"kernel_overrides": [{"workspace": "ovr_poly_add"}],               // 替换 slot.json 里 replaces 指定的内置导出
"stage2_passes":    [{"pipeline": "cse"}, {"workspace": "flow_mark"}]  // 已注册的 pass，或插槽里的 C++ pass
```

工作区的源码摘要进决策摘要，改了代码就是新决策。用到 C++ pass 的决策在子进程里编译
（`python -m hefra --extra-ext arthas/<name> <driver>`），因为每个进程只能加载一个原生 profile。
带外部 kernel、kernel 替换或自定义 pass 的包是研究计划（`Unknown`、research 位），`measure` 自动带 `allow_research`。
在决策里写上它们就是选择研究态。只有不带选项的 `cse` 和 `canonicalize` 保留原数值状态。自定义 pass 不能与外部
kernel 或 C2S 区域同用。

`placement` 指向的 TOML 现在按值名解析（`describe_artifact` 的 `values`：接口输入名、`v<k>[_<r>]`、`out<i>`），
未知的名字由 hefra 拒绝。`axis = "batch"`、`kind = "shard"` 放在接口输入上表示批量副本：编出单卡包，
`measure` 在每个副本 GPU 上各开一个线程同时跑，报告吞吐和重叠度。

工作负载 `custom_double`（`custom.py`）：`rescale(x*w1)` → 外部调用 `arthas.double@1`（y = 2x mod q）
→ `rescale(*w2)`，参考输出 `2*x*w1*w2`。外部 kernel 插槽的模板就实现这个调用，构建时按工作负载的素数表
生成 `arthas_primes.cuh`。

## 测试

```bash
python -m pytest arthas/plan_server/tests -q                           # 不需要原生构建
HEFRA_TEST_NATIVE=1 python -m pytest arthas/plan_server/tests -q       # P1 验收：Linux + 原生构建
HEFRA_TEST_NATIVE=1 HEFRA_TEST_PLAN_CUDA=1 python -m pytest arthas/plan_server/tests -q   # 再加 nvcc：两卡编译确定性
```

原生部分验证的是：同一决策编译两次 `.hefra` 逐字节相同；`p2p` 用在没有 peer access 的机器上时由
hefra Stage 2 拒绝；Gate 1B 与算子统计；代价估计。2026-12-10 在 SCNet gpu9（CentOS 7、8×A800）上 36 项
通过、2 项按设计跳过；macOS 上不需要原生构建的 33 项通过。

CUDA 12.2 的 ptxas 写出的 cubin 过不了 hefra 的审计，要用 hefra 的 `HEFRA_PTXAS` 换更新的 ptxas
（例如 CUDA 12.3 的），前端仍可用 12.2。

`machines/scnet_gpu9_8x_a800_pcie.toml` 描述 SCNet gpu9（8×A800 PCIe，全部 p2p），可作为派生写法的 `base`。

## 在 Slurm 集群的 GPU 节点上作为远端服务

Arthas 的 `--remote` 先 ssh 到集群登录节点，再用 `srun` 申请 GPU 作业步，运行集群上的启动脚本。
这个脚本同步源码、设好环境（gcc 12.2、CUDA 12.2、`HEFRA_PTXAS`、`HEFRA_RUNTIME_LIB`），然后
`exec python -m arthas.plan_server serve`。stdout 只走 MCP，其余输出都进 stderr。服务端的
通用 `measure` 每次计时新建运行时会话，只统计调用本身的耗时。原生整网按上面的协议复用会话。
