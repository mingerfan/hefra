# A-min：私有 RNS 融合演示与可独立回退的 Stage 2 入口

基线 `31aacd22a540e9744fd1154451323b4905c692e5`。本任务以独立的 A-min 任务包中 `PLAN.md` 为验收详表，`START.md` 为角色和写集约束，`REPLAY.md` 仅说明历史原型。原型、缓存和历史实验结果不是发布批准或本轮测试。遵守 [仓库规范](../../AGENTS.md) 和[缓存操作规范](../compiler-cache-runbook.md)。

## D0：不修改核心即可交付

`benchmarks/rns_fusion_demo` 用现有 DSL 编写四槽测试公式 `x * A + y * B`，只作功能测试。`build(case)` 返回模型、上下文、profile。`late` 先加再 Rescale，`late_low` 将编码尺度降一位，`early` 先分别 Rescale 再加。三者的输出尺度位分别为 `426fffffffe21000`、`425fffffffe21000`、`426fffffffe21000`，Rescale 分量计数为 2、2、4。`too_low` 必须被拒绝。每个合法策略仅生成一次 `.s1`，独立重开并验证，原件与载荷不变。

私有原生 `bench-rns-fusion-demo-contract` 只在同一 host 块内把单用、无额外属性、精确类型相同的乘加改写成原生 MADD；优先右边，不合法时尝试左边。`bench-rns-fusion-demo-first` 仅改写首个合法站点。不得跨调度或私有函数边界。D0 只走现有 Flow `extra_passes`，不探测或依赖 D1。默认入口必须在无研究授权下实际验证 IR 和输出，显式 `--allow-research` 才走作者路径；测试驱动与 Benchmark 分离。

门禁 00–04：检查逐提交写集、扩展卫生、真实注册、MLIR verify 及 Benchmark 合并门禁。对同一策略的关闭融合、仅作者、仅内置三种 Stage 2 做 CPU 两组输入逐字对照（每轮 32 个 u64 与独立整数参考全等，解密误差有限且小于 `1e-7`，无泄漏），另做三组顺序对照各两次。SM80 真实离线发布，解析非初始化的 HDS 调用而非文本计数；两种 late 的 mul/add/madd 从 4/2/0 变为 2/0/2，launch 从 21 变 19，early 均为 4/2/0、29 次。这不代表 GPU 实测速或快于内置。验证编译和运行授权、错误 pin、无命中研究态、共享/多用/属性冲突，以及缺项、非有限误差、单字和非末轮错误等负例。相关原有测试不改预期。

## D1：仅新增 `compile_stage2(..., rns_passes=())`

> 以下为 A-min 初版验收边界，非现行限制。D1 Open 已开放 KeySwitch 和展开的 Bootstrap，现行接口见 [Stage 2 RNS Pass](../stage2-rns-passes.md)。

CPU/CUDA 通过原有 options 传入。仅接受 list/tuple 的非空 MLIR pipeline 字符串。省略、空列表、空元组均沿用默认路径，不扫描、不追加报告字段或 IR，产物及参数字节不变。非空请求必须显式 `allow_research is True`，包括无命中与 `cse`；产物保持 `Unknown` 和研究标志，执行仍需独立授权。单传授权不改变产物。原生代码必须可信，该接口不是沙箱或数学等价证明。

时机：`simplify_rns` 完成 → 本次工作模块依次运行各 pipeline 一次 → `evk_content_ids(request)`（如有）→ 原生消除与融合 → 原 Flow `extra_passes` → 既有发布。两阶段状态取并集。仅请求时报告 `rns_passes`，指定 IR 目录时写 `rns.before.mlir`、`rns.after.mlir`。不改变 Flow 报告。不得手工重跑内置流程或改写制品。出错不调用后续供给，不发布最终包和参数 manifest，不更改输入；不承诺无预编码或缓存。

只支持普通 v1 RNS、CPU 或单张 CUDA。作者 Pass 运行前拒绝 batch 副本、Boot/Region、进口或外部绑定、EVK/KeySwitch、kernel overrides。每条 pipeline 前后检查单 host 单块、符号、签名、精确类型、上下文和受保护属性；保留 `raw_ref/pt_ref/encode_ckks` 全部来源、类型、属性、重数和实际绑定。拒绝额外函数、调用、Flow、私有 Region 等；仅允许原生可降低的 RNS 算术，结合 MLIR 和适用的 RNS artifact 校验。不得以相同签名或打印名代替结构检查。

门禁 10–12：同环境对照无请求与空请求，实编两种 late 的 SSA 输入归属从 `--` 经作者 `R-` 到默认内置兜底 `RL`；early 在新入口有两个 host add，原 Flow 已不可见。须在真实 CPU 和 SM80 编译中验证，不能单凭 `RL` 或独立 PassManager 试验判定。三个策略各做两次 CPU 对拍。含非法参数、未知 Pass、越界修改、禁用组合、真实原生拒绝与发布/供给边界的负例。

## 集成与回退

C 负责入口，D 负责私有 Benchmark，V 负责独立验收并拆成 D0、D1 两个提交。集成者按固定提交先独立验证 D0，再叠加 D1；重型验证串行，第二轮对编号问题复现修复，第三轮仅限未解决的阻塞项。必测未运行或跳过不能判为通过。只能交付 `D0+D1`、`D0_ONLY` 或 `BLOCKED`；未通过 D1 时保留独立 D0。不得改动 Runtime、ABI、工件格式、分片、调度、构建、默认信任规则，不扩展为通用插件或规划框架。
