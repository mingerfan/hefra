# plan_server：Arthas 调用 hefra Stage 2 的规划工具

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
- `options` 只认这些键，字段名与 `compile_stage2` 参数一致，`null` 表示用 hefra 默认值：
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
| `compile` | `decision`，可选 `out`、`force` | `.hefra`、参数库、`inspect.json` 和摘要（rank、传输方式、调度点数、集合通信组数）；按决策摘要和 hefra 版本缓存 | 同上；CUDA 还要 nvcc |
| `prepare_workload` | `benchmark`（`bsgs_conv_block`、`resnet20_stage`），可选 `variant`、`catalog`、`seed` | 按 `benchmarks/<name>/run.py` 的方式生成测试数据和参考输出，编 Stage 1，用公开种子生成测试密钥；返回 workload id、`.s1` 路径和决策要引用的 `evk_content_ids` 路径 | 需要 |
| `measure` | `decision`、`workload`，可选 `devices`、`repeats`、`warmup`、`tolerance`、`runtime_lib` | 编译（走缓存）、加密、在指定物理卡（默认是决策里的 `gpus`，按 nvidia-smi 编号；批量放置时是全部副本）上运行、解密并比对；返回每次调用的耗时、中位数、误差、是否通过、显存、传输字节和吞吐 | 需要，且要独立的 CUDA 运行库（`HEFRA_RUNTIME_LIB`） |
| `estimate` | `decision`（要带 profile） | 用 hefra 的代价表给 NTT 和基转换定价，并列出定不了价的算子。很粗：不含通信、拷贝和主机时间 | 需要 |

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
不在 hefra 检出目录里：`serve.sh` 每次启动都会 rsync 覆盖检出目录。C++ 插槽构建前才拷到 `arthas/<name>/`。

决策文件 `arthas-hefra-decision/1` 新增三个字段（/0 仍可用，但不能带插槽）：

```json
"kernel_bindings":  [{"workspace": "ext_double"}],                 // 外部 kernel：按 slot.json 的 semantic_id 绑定
"kernel_overrides": [{"workspace": "ovr_poly_add"}],               // 替换 slot.json 里 replaces 指定的内置导出
"stage2_passes":    [{"pipeline": "cse"}, {"workspace": "flow_mark"}]  // 已注册的 pass，或插槽里的 C++ pass
```

工作区的源码摘要进决策摘要，改了代码就是新决策。用到 C++ pass 的决策在子进程里编译
（`python -m hefra --extra-ext arthas/<name> <driver>`），因为每个进程只能加载一个原生 profile。
带外部 kernel 或 kernel 替换的包是研究计划（`Unknown`、research 位），`measure` 自动带 `allow_research`。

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

Arthas 的 `--remote` 先 ssh 到集群登录节点，再用 `srun` 独占申请一个 GPU 作业步，运行集群上的启动脚本。
这个脚本同步源码、设好环境（gcc 12.2、CUDA 12.2、`HEFRA_PTXAS`、`HEFRA_RUNTIME_LIB`），然后
`exec python -m arthas.plan_server serve`。stdout 只走 MCP，其余输出都进 stderr。服务端的
`measure` 每次计时都是一个新的运行时会话：打开、调用一次、关闭；只统计调用本身的耗时。
