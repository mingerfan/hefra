# Hefra 快速交付计划：Llama-8B、私有优化与多 GPU

> **状态：施工提案，不是已实现的 API。** 核对基线 `main@0f02b47`。面向一名开发者和多个独立 Workspace。实际开工以本轮固定的 `BASE` 为准。本文不授予写权限，不改变 [AGENTS.md](../../AGENTS.md) 的角色、验证和发布要求。

## 0. 开工只看这一页

**第一版交付：能编译固定形状的 32 层模型、能在私有 Benchmark 里替换实现、能让两个 GPU 实际协作。** 不把自动并行、通用数学证明、完整自回归生成或多卡加速比承诺放在交付前面。

**给唯一开发者的操作路径**：接受 §1 默认范围或写出例外 → 按 §5 一次性分配 Workspace 和角色 → 只看 I 的 §6.3 验收表，决定是否合入 `main`。中途只裁决范围、权限或资源预算变化。提交、测试和阻塞证据随 Git 本地交付标签走，不用人肉转发。未指定 GPU 或权重时先做离线和夹具验收，不因此停工。

| Workspace | 任务 | 第一份能单独验收的成果 | 角色 |
|---|---|---|---|
| **A** | Unsafe、Stage 2 插入点、同 ABI 换核 | 私有 Pass 改变最终执行计划，未授权调用被拒 | 库设计 |
| **W** | 大权重分片读取、打包与编码输入 | 真实尺寸 Linear 权重按窗口读取，与小型直接读结果一致 | 库设计 |
| **T** | 可复用子程序、参数实例、模型清单 | 一个程序主体、两套不同权重、两个正确且不同的结果 | 库设计 |
| **G** | 显式双卡接入与设备端交接 | 两卡实际读写并传输，能对拍、计数、清理 | 库设计 |
| **L** | `benchmarks/llama8b/` 模型与独立参考 | 固定模型规格、一个可核对的 Linear、缩小版 Block | Benchmark，仅 `llama8b` |
| **I** | 串行集成、跨模块测试、统一报告 | 一条可复跑的验收命令和一个候选提交 | 库设计，限集成 |

**推荐同时启动 A/W/T/G/L；I 在首批提交出现后开始集成。** 若只能同时跑三个 Agent，先 **W/T/L**，完成 W 或 T 后接 **G/A**。有 GPU 预约窗口时提前启动 G。I 是另一个 Agent，不要求增加第二名人类开发者。代码可以并行，重型 LLVM 构建、大模型编译和同一 GPU 的性能测试排队执行。

```text
W：权重窗口 ─────────┐
T：子程序与实例 ─────┼─→ I：组合测试 → L：接真实接口 → I：32 层验收
L：模型与参考 ───────┘                  ↑
A：私有 Pass / 换核 ───→ 独立小图验收 ───┤ 不阻塞 W/T/L 的结构编译
G：双卡 / 设备交接 ────→ 独立双卡验收 ───┘ 不等全模型到位才测通信
```

**第一优先级是“同一个 Linear 主体，两套权重，结果不同且正确”。** 先用小尺寸证明可执行，再将读入、打包和编译放大到真实尺寸。不要等到整网才发现代码依赖权重值。

## 1. 什么算交付

默认范围：单机、同构 SM70 或 SM80，先单卡再双卡；`batch=1`，固定短序列 Prefill（建议 `S=8`），静态图。以所选 checkpoint 配置为准，典型 8B 测试形状为 32 层、隐藏维 4096、FFN 14336、32 个查询头、8 个 KV 头。记录模型版本、词表、输入输出、打包、近似算子及误差阈值。没有合法可用的真实权重时使用确定性合成夹具，不下载或提交模型资产。

| 编号 | 通过标准 | 不代表 |
|---|---|---|
| **M0 最小闭环** | 微型算子真实编译、执行、独立对拍；另测 `4096×4096` Linear 的实际读入、打包、编译成本 | 真实尺寸已完成密文执行，除非单列证据 |
| **M1 模板复用** | 两个不同参数实例顺序执行，再回到首实例；与独立参考一致；结构相同且不依赖权重值时只编译一次主体 | 可以给任意旧 `.hefra` 换权重 |
| **M2 模型编译** | 真实形状 32 层、输入端、末端 Norm 和 LM Head 均进入清单；每个不同特化实际生成可重载的 `.hefra`；逐实例解析端口、实现与权重绑定，缺任何一项均不得报通过 | 仅输出 JSON、重复一行占位符或用缩小尺寸代替整网 |
| **M3 私有优化** | 只改私有目录即可接入一个改变实际计划的 Pass、一个同 ABI CUDA 替换；分别报告离线与真机对拍 | 任意新算子自动获得后端支持 |
| **M4 多卡接入** | 一个真实子图使用两张 GPU，至少一条明确的跨卡依赖；记录两卡工作、传输字节、结果和关闭状态 | D3 全网多卡、跨 Session 零拷贝或比单卡快 |
| **M5 完整发布与前向** | 分开记录：①真实 8B 权重全部流式处理并绑定；②真实尺寸 Block 密文执行；③完整固定长度前向并核对 logits；④双卡整网 | KV Cache、连续 Decode、分类质量或数值认证 |

本轮先交 **M0–M4**，M5 按已有权重、算子实现、显存和机时逐项推进。M2 必须区分 `structure-only`（仅形状/未绑定）、`compiled-fixture`（合成数据、真实编译）和 `linked-real`（真实参数及实现齐全）。前者不通过 M2；后两者均需在新进程重载并逐项检查，发布真实权重另计 M5。每项注明 `native`、`external` 或 `mixed`。若需求硬性规定全原生、全密文 8B 推理，必须在开工时将 M5 列为硬门槛，不能用外调或模型结构替代。

## 2. 共同约定：只冻结交接所需的最小接口

以下是本轮**拟定的内部接口**，不是对外稳定 API。各线先用自己的小夹具工作，不等其他分支、不复制另一条线的实现。跨线只依赖下表，不依赖另一 Workspace 的文件路径、构建目录、Python 对象或未提交代码。

| 生产者 → 消费者 | 约定 | 不变量 |
|---|---|---|
| W → T/L | `hefra.stage1._weight_resource`：`load_weights(directory)` 返回 `dict[str, WeightRef]`；`iter_tiles(ref, *, max_bytes)` | `weights.json` 为 `{version: 1, tensors: [...]}`，每项 `id, shape, dtype, offset, nbytes, sha256`；偏移相对同目录 `weights.bin`，摘要覆盖该张量原始字节。源路径仅在本地解析。按顺序返回 `(元素起点, bytes)`；小端、行主序、整元素，不跨张量 |
| L → T/I | L 提供 `model` 字典：`version=1, inputs[], outputs[], instances[], transfers[]` | 实例按拓扑序给出 `id, spec, bindings, inputs, outputs, device`；`bindings` 为角色名到权重 ID；`inputs/outputs` 是有序逻辑值名，允许残差旁路。`spec` 含算子版本、形状、端口、布局和目标，不含实例路径 |
| T → L/I | `hefra.stage2._model_plan`：`build_plan(model, *, weights, compile_body, bind_instance)` 返回可写入 `model.json` 的字典 | `weights` 按 ID 查资源；`compile_body(spec)` 每个特化一次，`bind_instance(body, instance, weights)` 每实例一次。前者返回含 `uri, sha256` 的工件引用，后者返回角色到具体资源引用的映射。URI 相对发布根，失败不发布半成品 |
| A → L/I | `compile_stage2_cuda(..., rns_passes=(), flow_passes=(), kernel_overrides=None, report=None)` | 研究调用另传 `allow_research=True`，默认仍为 `False`。Pass 串或核替换描述用 `hefra.stage2._unsafe.Unsafe(value, reason=..., implementation_id=...)` 包裹。`report` 为调用者传入的字典 |
| G → T/L/I | `hefra.stage2._device_chain`：`plan_transfers(model, *, target)` 返回 `transfers[]` | L 指定实例 `device`（如 `gpu0`），G 按边生成 `value, src, dst, transport`，T 核对。只接受目标明确支持的路线；未实现返回 `unsupported`，不静默走 CPU。此表不等于已完成传输 |

**共同端口**至少标识上下文、密钥域、CT/PT、分量数、环维、字宽、有序 basis、域、精确 scale bits、布局及分片。不同设备但相同数学端口不等于物理上可直接消费。**T 产出模型清单，L 提供模型输入和运行脚本，I 用集成测试连接两者**，不要做两套格式。

**所有线共用的首个用例**：固定输入 `x`，`q0` 和 `q1` 复用同一 `Linear` 特化，分别绑定 `w0` 和 `w1`，输出 `y0` 和 `y1`。先同卡、`transfers=[]`；再测 `q0 → q1` 串联，把第二个输入改为 `y0`、设备改为 `gpu1`，显式列出 `y0: gpu0 → gpu1`。前者测换权重，后者测跨卡，不能互相抵扣。

首轮模板默认为**不依赖权重值的粗粒度计算**。由 L 显式划分 `Linear / RMSNorm / Attention / FFN`，选用已有 `fhe.custom_call` Route B、`kernel_bindings`、`SyncHostFunction.ports` 或原生实现。`WeightRef` 不是 PT 端口，原始字节不能伪装为已编码多项式。**先不改 `.s1`、`.hefra` 或 HVM1 格式**，模型清单是多个既有子程序的编排层。

## 3. Unsafe：把算法责任交给作者，不把错误藏起来

- **不增加全局 `verify=False`**。保留现有默认路径；研究项必须在修改点显式标记，并经编译、执行两端授权。记录 Pass 顺序、插入点、原因、实现版本/摘要、实际命中数和产物身份。产物沿用研究标志及 `Unknown`；不能只在日志标记，不能把旧 `Verified` 结论复制到新程序。
- **作者负责**新数学算法、近似误差、第三方核算术及优化收益。允许未认证实现走已有研究接口，不要求每个新算法先有专用 Witness。原生代码受信任；`unsafe` 不是沙箱，也不证明用户代码没有越界。
- **核心保留** MLIR 结构、端口与上下文、必要的密码参数约束、读写范围、别名与生命周期、依赖与完成、设备/镜像 ABI、工件完整性及独立授权。与现有 Gate 冲突时换边界或拒绝，不放宽旧工件读取规则。
- **优先减少重复工作**：同一不可变模板只分析一次，复用既有系数/镜像缓存；按阶段统计重载、校验、编码、发布、峰值 RSS。修改 IR 后重建失效的资源分析。不要先删校验再推测性能收益。当前 D3 已支持[固定上游复编译](../compiler-cache-runbook.md)，改模型、策略或 Stage 1 生产者则重新编译和批准。
- **最低测试**：每次优化执行 `module.operation.verify()` 和输出对拍。同算法要求完整密文逐余数相等；改变近似或舍入时用独立明文参考、预设容差及边界输入。默认路径回归、未授权拒绝、坏输入拒绝、失败清理必须保留。未测的硬件不能写成通过。

## 4. 各 Workspace 任务卡

下列写集是**本轮上限**，相对于仓库根。`*` 只匹配指明前缀。每条库级线可另写自己的 `docs/roadmap/mvp-<小写代号>.md` 记录已实现接口；禁止多人改本计划、同一个 README、公共导出文件或依赖锁。确需跨界时按 §6 处理。凡涉及黑盒先读[作者契约](../black-box-author.md)和[绑定指南](../external-kernels.md)；重复编译前先读[缓存规范](../compiler-cache-runbook.md)。

### A — Unsafe 与 Stage 2 私有优化

**写集**：`python-core/stage2/{native.py,_unsafe.py,_kernel_override.py,_native_emit.py,_schedule_policy.py,_native_async_schedule.py}`、`tests/test_mvp_a_*.py`、`tests/fixtures/mvp_a/`。独占 Stage 2 总入口。先用 `git show 1fad9d7:docs/planner-hooks.md` 查看 `origin/feature/arthas-planner-hooks` 方案，选择性移植并复测，不整分支合并。

1. **A1**：先做一个 Flow Hook（内置 pointwise 融合后、PT staging 和 `to_stream` 前），再做 RNS Hook（`simplify_rns` 后、EVK 请求冻结前）。首版禁止改变公开签名、引入新资源/导入、跨已冻结边界或不受支持的布局；无法守住某组合就明确拒绝。每次编译只执行一次选定流水线，记录实际前后差异。
2. **A2**：只支持一个已有 CUDA 导出被同 ABI 镜像替换。核对 SM、绑定、访问、对齐、常量、block、共享内存及别名，零命中报错。不要同时开发通用新算子、任意 HAL 改写或调度插件。
3. **验收**：用现有私有 Pass 或测试夹具证明最终 dispatch 确实改变且输出正确；覆盖无授权、坏签名、错误镜像、空配置不回归。若旧 wire 无法正确携带研究状态，缩小首版到已支持的 CUDA 组合，禁止伪造外调。
4. **A3，余量项**：若已有代码易于复用，再移植一个 `schedule_policy` 控制量（如 `batch_limit`）。让私有策略能改变分批并在报告看见差异，由编译器重建依赖、检查容量。不要让作者直接写 Fence 或接管 VM。

### W — 权重资源与有界读入

**写集**：`python-core/stage1/_weight_resource.py`、`tests/test_mvp_w_*.py`、`tests/fixtures/mvp_w/`。不改 `cache.py`、DSL 和 `ParamPlanner`。先做外部资源适配层，不改整个原生编码器。

1. **W1**：`weights.bin + weights.json`，按上述 `WeightRef` 定位；支持 `f16/bf16/f32`，按需分块转为编码器所需的 `f64`。用标准库/现有 NumPy，暂不向核心引入 PyTorch 或 safetensors。原始数据完整性与派生缓存身份分开。
2. **W2**：提供逐块交付给打包器的示例，复用现有编码/Pack 能力；测整张量一次性加载与固定窗口两种路径的 wall、读取量、临时盘和峰值 RSS。换权重、布局、scale 或编码器版本不得误用旧编码。
3. **验收**：真实形状 `4096×4096`、非零 offset、尾块、截断、摘要错误、跨块转换；1/4/32 份资源逐份消费，不把整模型保存在列表。只有 C++/GPU 真实消费才标为已编码/运行，不能以读取成功代替。

### T — 模板特化与实例链接

**写集**：`python-core/stage2/{_model_plan.py,_model_link.py}`、`tests/test_mvp_t_*.py`、`tests/fixtures/mvp_t/`。独占模型清单与链接器；不碰 `stage2/native.py`、VM、Runtime。

1. **T1**：模型清单含版本、模板及其产物摘要、实例序列、完整端口、参数映射、目标和显式传输。检查缺失定义、环、残差旁路、端口不一致、未绑定实现和不可达传输。支持 1/2/4/32 层的编译次数与内存统计。
2. **T2**：特化键覆盖结构、上下文、输入输出、布局、编译实现与选项、目标及任何影响代码的权重特征。**程序复用 ≠ 参数复用**：首版只复用真正不依赖权重内容的主体，外部实现通过受控实例绑定读取私有权重。原生路径有常量折叠、零检测和固定挂载摘要，不能直接换文件或改包内摘要。无法判定时分特化并报告原因。
3. **首条可执行路径**：由 T 提供小型测试驱动。若用预注册 v3 实现，可在独立进程中为同一 symbol 绑定已核验的只读 `user_data`，再打开同一包；注册表是进程级，不能假定按 Session 隔离。嵌入式镜像没有这条传参路径。私有资源另核验身份与生命周期，编译产物、挂载及导入仍独立批准。
4. **验收**：先用计数回调证明去重与失效，再用真实 `.hefra`、不同权重运行 `A → B → A`。不得依赖进程全局可变的“当前层号”。记录每个特化的 HDS 站点、表大小、VM 指令数、参数槽和宿主结果大小；超限优先切小程序，不上调上限。两份 JSON 指向同一未使用权重的空函数不算通过。

### G — 多 GPU 接入与设备端衔接

**写集**：`runtime/include/hefra_rt/runtime.h`、`runtime/src/c_api.cpp`、`runtime/src/mvp_g_*`、`runtime/tests/test_mvp_g_*`、`runtime/CMakeLists.txt`、`python-core/stage2/_device_chain.py`、`tests/test_mvp_g_*.py`、`tests/fixtures/mvp_g/`。独占本轮 Runtime 改动。

1. **G0，先交接入点**：提供显式放置到传输表的适配器和单测；另复用现有 Ranked Plan、P2P 与 v3 多端口接口，固定双卡、小图，证明一个私有实现确实在两张卡上工作。站点只调用一次，作者完成内部传输，并在成功、失败返回前同步。先记录哪些已有能力足够，避免无必要的 ABI 改动。
2. **G1，独立增量**：先做单机、同步、单输入单输出、同布局的两个子程序串接；同设备先允许 D2D 复制，再做显式 P2P。新接口必须有独立所有权、设备身份、完成状态与释放规则。不得保留回调借用指针、泄露 Session Arena 或跨实例使用 Fence。现有公开 Invoke 返回宿主视图，不能冒称已经支持设备直连。
3. **验收**：与单卡参考逐余数对拍，反转设备映射、更换输入复跑；记录每卡工作量、中间 H2D/D2H、D2D、P2P，以及关闭后资源。只有中间宿主流量为零才可称设备直连。无 GPU 可交离线计划和负例，M4 留待真卡。G1 卡住不阻塞 G0 或 M2。

不同时重构 [Runtime 异构执行队列](runtime-heterogeneous-execution.md)。当前原生 D3 的 QP 明文限制、`EmbedP` 局部布局及单卡融合不能通过删除单设备判断解决；完整 D3 多卡单独立项。

### L — Llama-8B 私有 Benchmark

**写集**：仅 `benchmarks/llama8b/`，含本地测试、输入生成器、`run.py`、README、必要的 `hefra_ext.py`。不依赖其他 Benchmark 的代码、构建产物或数据；借鉴实现按 AGENTS 标注来源。

1. **L1，不等底座**：固定配置和种子，独立 NumPy 参考；做缩小版 Linear、带残差的 Block、真实尺寸 Linear 的输入与权重形状。先用现有接口跑一条真实小图。明确 Embedding、RoPE、归一化、Attention、SwiGLU、LM Head 的实现归属、近似和缺口。没有实现就写 `missing`，不以 identity 代替。
2. **L2，第二轮接线**：从 I 提供的固定集成提交新开分支。L 写模型专属的 `compile_body` / `bind_instance`、最小顺序 Runner 和私有优化示例，调用 W/T；A/G 已合入时接其入口，否则由 I 先跑独立测试，后续仍由 L 在私有目录补齐。先 Linear → Attention → 单 Block → 2/4 层，再编译 32 层，按规格记录端口、刷新、分段和资源。首版允许显式宿主衔接并计量；明文参考不能充当密文推理。
3. **验收**：`run.py` 无参数只跑廉价确定性 smoke，不联网、不要求真实权重或 GPU。另提供 `--case linear|block|model`、`--layers`、`--weights`、`--report-json` 等显式入口，README 给出复现命令及未支持项。权重、密钥、缓存和输出留在仓库外。

### I — 唯一集成者

**写集**：`tests/test_mvp_integration*.py`、`docs/roadmap/mvp-i.md`、涉及已合入行为的 `docs/roadmap/v0/` 规格。可在自己的集成分支合入已交付提交，不替其他线重写功能，不改 `main`。如需统一公共导出、改构建/打包或其他共享文件，先列出最小增量，另获对应授权。

- 建立一套独立小夹具，验证 W→T 参数切换、A→最终计划、G→设备流量、L→实例清单。用一个测试入口或命令清单代替人类逐份运行。
- 归并路径检查、测试、硬件和性能结果；只向开发者输出一份报告：**哪些可合、哪些待验、哪些必须拍板**。全量性能测试只在固定集成提交上排队跑。

## 5. 创建 Workspace 与派工

### 5.1 最少管理：把下面一段交给一个集成 Agent

适用于能从不同目录启动独立 Agent 的环境。以下是**下一轮派工模板**，不是让阅读本文的 Agent 自动执行。只有人类明确发出委派后才开工。

```text
按 docs/roadmap/llama8b-parallel-mvp.md 执行。采用 §1 默认范围，未提供真实权重或 GPU 就标待验。
你负责 I，授权按 §5 创建本轮本地 Worktree、分支与交付标签，并在 I 树集成、测试和更新规格。
请按 §5.3 分派独立 Agent：A/W/T/G 各获其任务卡限定的库级维护授权，L 只获 llama8b Benchmark 授权。
先交各线最小可验收成果；收到首轮成果后按 §6 固定 BASE2，再分派 L2。你负责检查每条线的交付，
不让我转发进度。不能开子任务时只给我缺少的 Workspace 与对应启动词。不得推送、修改主树文件或合入 main。
最终只给我一份 §6.3 汇总；需改变范围、越过写集或占用未授权机器时才找我裁决。
```

### 5.2 创建 Workspace（Bash，整轮只执行一次）

若手工分派，由开发者执行以下脚本，再在各目录使用 §5.3；已交给 I 则不要重复执行。起点是当前 `HEAD`，先确认是预期版本。**只有已提交内容会进入新 Worktree**；脚本另存本计划快照，即使它尚未提交也可分发。

```bash
set -euo pipefail
umask 077
ROOT=$(git rev-parse --show-toplevel)
BASE=$(git -C "$ROOT" rev-parse HEAD)
RUN="llama-mvp-$(date +%Y%m%d-%H%M%S)"
WS="$(dirname "$ROOT")/$RUN"
mkdir "$WS"
cp "$ROOT/docs/roadmap/llama8b-parallel-mvp.md" "$WS/PLAN.md"
printf '%s\n' "$BASE" > "$WS/BASE"
for lane in A W T G L I; do
  git -C "$ROOT" worktree add -b "$RUN/$lane" "$WS/$lane" "$BASE"
done
printf '工作区=%s\n基线=%s\n' "$WS" "$BASE"
```

`PLAN.md` 的相对链接按仓库内 `docs/roadmap/` 解析。每个 Agent 从自己的 Workspace 根目录运行；`.venv`、`build/`、`.deps/`、临时目录和输出不得指向其他 Workspace 的可写目录。先 `uv sync --locked`；需要原生编译的树按 [README](../../README.md) 执行 `uv run --locked ./scripts/init`，不能复制 `ready.lock` 冒充初始化。优先 W/T 的纯 Python 测试和 G 的独立 Runtime 测试；大型原生回归由 I 统一安排，不让所有 Agent 同时全量构建 LLVM。

### 5.3 单线启动词

**每个任务复制下面一段，替换代号和角色即可**（A/W/T/G 为库设计，L/L2 为 Benchmark，I 用后一段）：

```text
你负责 Hefra 本轮 <代号> 线，角色为 <库设计 Agent，明确授权本任务卡所列库级改动 / Benchmark Agent，仅 llama8b>。
先读 AGENTS.md、../PLAN.md 的 §1–3、§4 对应任务卡及 §6。只在当前 Workspace 和任务卡写集内修改，
先交最小可独立测试的第一步，接口按 §2。无依赖时用本地小夹具，不改其他线，不等待其他 Agent。
允许在当前分支本地提交并按 §6.1 打本线本地交付标签，禁止推送、合并 main、改其他工作区或自行扩权。
交付按 §6.3 模板，列出提交 SHA、复现命令和通过/未验收项。遇到跨界阻塞先交可用子集及最小请求。
```

```text
你是 Hefra 本轮 I 线库设计与集成 Agent。读 AGENTS.md 和 ../PLAN.md。授权在本集成分支按 §4-I、§6
进行本地合并、跨线测试、创建 L2 工作区和规格同步。只接纳明确交付且写集合法的提交，不抓取他人未提交改动。
不替其他线重构，不推送、不更新 main。交付一个集成 SHA、一份验收表、可复现命令和最多三项待我裁决的问题。
```

## 6. 合并、验收与阻塞处理

### 6.1 每条线独立交付

每个子任务一个可回退的提交，交付后不改写已交付历史。若必须改共享文件，给出 `文件:入口 / 所需变化 / 不改的影响 / 可选退路`，由 I 汇总，不自行跨写集。下列命令在各自树根、同一个 Bash 会话执行。

```bash
set -euo pipefail
RUN=$(basename "$(dirname "$PWD")")
LANE=$(basename "$PWD")
BASE=$(<../BASE)
if [[ $LANE == L2 ]]; then BASE=$(<../BASE2); fi
git merge-base --is-ancestor "$BASE" HEAD
git diff --check "$BASE"...HEAD
git diff --name-status --no-renames "$BASE"...HEAD
git status --short
```

L 线提交前可加 `--working-tree --paths-only` 检查未跟踪文件；提交后必须在**仅含本轮 L 改动的分支**执行完整门禁：

```bash
uv run --locked python scripts/check_merge_gate.py \
  --role benchmark --target llama8b --base-ref "$BASE" --run-benchmarks
```

`check_merge_gate.py` 当前只有 `benchmark` 和 `hoist` 两种角色。库级线不伪装为 Hoist，由 I 对照写集复核 diff，并按影响范围跑回归。以下命令用于集成树已有 MVP 测试后；若尚未新增测试，去掉对应通配符。不把跳过原生测试当作通过。

```bash
# 已初始化的集成树：既有原生回归 + 已合入的 MVP 测试
HEFRA_TEST_NATIVE=1 HEFRA_JOBS=4 uv run --locked --with pytest python -m pytest -q \
  tests/test_mvp_*.py tests/test_stage1_native.py tests/test_stage2_fusion_policy.py \
  tests/test_stage2_external_cuda.py tests/test_stage2_sync_host_buffers.py \
  tests/test_stage2_parameter_identity.py tests/test_compile_d3_pipeline.py \
  tests/test_stage2_multigpu.py tests/test_stage2_transfers.py

# G：独立 CPU Runtime；CUDA 另建目录并显式设置目标架构，在有权限的设备上验收
cmake -S runtime -B build/mvp-rt -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/mvp-rt -j 4
ctest --test-dir build/mvp-rt --output-on-failure
```

涉及 L0 构建或打包时，另按 AGENTS §5 执行 `tests/test_packaging.py` 和 `uv run --locked python scripts/build_wheel.py --verify`。多卡参照[异步调度验收](../handoffs/cuda-async-scheduling.md)，跨设备传输和延迟分开报告。

**交付标记**：同仓库的 Worktree 共享 Git 引用。作者把 §6.3 摘要写入本线带注释的本地标签（下例替换说明文字），I 读取标签即可得到固定 SHA 和证据。首行用 `READY`、`PARTIAL` 或 `BLOCKED`；后二者不自动进入候选。后续补交用 `v2` 等新标签，不覆盖旧标签、不推送。

```bash
test -z "$(git status --porcelain)"
git tag -a "$RUN/$LANE/v1" HEAD -F - <<'REPORT'
READY / 替换为本线实际状态与范围
按 §6.3 填写基线、复现命令、通过与未验收项目。
REPORT
```

### 6.2 集成顺序与第二轮

1. I 在 `I/` 运行下列命令收集交付。复核 `BASE` 祖先、两端路径、提交历史、测试与未验项，不按移动分支头盲合。优先 W → T → L1，A/G 可独立插入；只在 I 分支逐个 `git merge --no-ff <已复核SHA>` 并做冒烟。冲突或回归时中止本次合并或回退对应合并提交，不强推、不重置作者分支。

   ```bash
   RUN=$(basename "$(dirname "$PWD")")
   git for-each-ref --format='%(refname:short) %(*objectname) %(contents)' "refs/tags/$RUN/"
   ```

2. **W/T/L1 能组合就启动 L2**，不等 A/G 的硬件报告。I 在通过小图测试的干净集成树中执行一次下列命令，然后按 §5.3 启动 L2。L2 仅改 `benchmarks/llama8b/`，用 `BASE2` 作门禁基线。不要反向合入旧 L 分支再对最初 `BASE` 跑门禁。

   ```bash
   test -z "$(git status --porcelain)" && test ! -e ../BASE2 &&
     git worktree add -b "$RUN/L2" ../L2 HEAD && git rev-parse HEAD > ../BASE2
   ```

3. I 合入 L2，按 M0–M5 跑集成验收。A2、G1、真实权重或双卡未就绪时，保留可复跑用例并标记 `BLOCKED`；允许先交付编译子集，但不得把部分通过写成整体验收成功。
4. 开发者只审核最终候选。如果 `main` 已变化，先在 I 分支整合新基线并重跑受影响测试。开发者确认后再合入主线；不自动删除任何 Workspace 或实验记录。

### 6.3 统一交付格式

I 的最终报告首行写 **候选 SHA / 建议合入范围 / 尚缺的硬门槛**，然后每个 M 编号一行：`状态 | 证据位置 | 未覆盖项 | 是否影响合入`。对外只列需裁决的例外，以下明细随各线标签保留。

```text
线 / BASE / HEAD / 可合入提交：
已完成：M编号 + 实际覆盖（结构 / 已编译 / 已链接 / 真机执行）
复现：最短命令；测试 passed / skipped / failed；硬件和工具链
正确性：参考、容差或逐余数、负例、资源清理
成本：冷编译 S1/S2、固定上游复编、峰值 RSS/临时盘、模板编译次数/实例数
GPU（如适用）：每卡预留、H2D/D2H/P2P、首调/稳态、是否含初始化
未完成 / 阻塞 / 需要开发者决定：没有就写“无”
```

性能对照使用同一模型、目标、权重和计时窗口。**不要把旧 ResNet-20 的时间外推到 Llama。** 对照入口见 [ResNet-20 原生整网](../../benchmarks/resnet20_native/README.md)、[编译测量](compiler-acceleration/README.md)、[V100 推理测量](../basis-conv.md)。

## 7. 工期不足时先砍什么

按顺序暂缓：全局自动搜索、多节点/NCCL、异构队列重构、动态 Shape 与 Decode、任意 HAL/VM 插件、通用 Region 证明、D3 多卡性能移植。保留**模型编译、权重切换、私有优化、真实双卡小图、默认路径回归**。如果人手只够维护一套实现，就复用现有 `.s1 → .hefra → Runtime`，不要并行开发第二套执行引擎。
