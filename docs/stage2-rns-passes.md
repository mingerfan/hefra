# Stage 2：在内置融合前运行 RNS Pass

`compile_stage2(..., *, rns_passes=())` 在本次编译重新打开的工作模块上运行已注册的 MLIR pipeline。`compile_stage2_cpu` 和 `compile_stage2_cuda` 通过现有 `**options` 传入。适合在 host RNS 操作被融合或移入 Flow executable 前改写算术，再由原有融合处理剩余站点。若要改写融合后的 Flow，仍用 `extra_passes`。

下面的例子假设当前 profile 已注册 `cse` 和 `canonicalize`，输入已获独立批准，调用者也已批准本次研究编译。它不要求 `cse` 必须改动 IR。

```python
from hefra.stage2 import compile_stage2_cpu

report = {}
compile_stage2_cpu(
    s1, out / 'model.hefra', expected_stage1_sha256=approved_root,
    param_store_dir=out / 'params', ir_dump_dir=out / 'ir', report=report,
    rns_passes=['cse'], extra_passes=('builtin.module(canonicalize)',),
    allow_research=True,
)
```

- 仅接受 list 或 tuple，每项为非空、非全空白的 MLIR pipeline 字符串。可写 Pass 名、逗号分隔的流水线或完整的 `builtin.module(...)`。不接受单个字符串、生成器或 Python 回调。扩展须事先在本次编译所用的 profile 注册；不自动加载。
- 省略、`[]`、`()` 均不进入新路径：不新增图扫描、IR、报告字段或产物标记。仅授予编译权限不会改变产物。原 `extra_passes` 的信任规则不变。
- **非空请求一律要求 `allow_research is True`**，即便仅 `cse` 或没有命中。两个阶段的研究状态取并集，包的数值状态为 `Unknown`，带研究位。运行时还需独立的研究授权和原有的摘要、挂载等校验；编译授权不传递给执行端。

## 时机与可观察性

重新打开并校验 `.s1`，按原规则检查可选的批准摘要和载荷。`simplify_rns` 完成后，按给定顺序对工作模块执行每项一次；随后才调用 `evk_content_ids(request)`（若为回调），再执行原生 NTT 消除、MADD 等融合和 Flow outline、原 `extra_passes`，最后走既有的降低与发布。不要关闭或重跑内置流水线来模拟这个时机。

请求成功时，`report['rns_passes']` 为按顺序执行的原始字符串列表。示例中 `report['extra_passes']` 只含 Flow 的 `builtin.module(canonicalize)`，不会因 RNS 的研究状态而新增 Flow 的 `research_passes`。指定 `ir_dump_dir` 时，`rns.before.mlir` 和 `rns.after.mlir` 分别是整个新入口前、后的实际模块；`logical.flow.mlir` 仍在 Flow 阶段之后。报告不证明优化命中；检查操作数的 SSA 定义和真实执行输出。

## 单卡 CUDA：同时替换静态 Kernel

`rns_passes` 决定融合哪些边，[`kernel_overrides`](planner-hooks.md#replacing-a-static-cuda-export-compile_stage2kernel_overrides) 则在调度后按**静态导出名**替换所有匹配的 launch（包括初始化）。二者可同时使用，但替换不区分作者和内置融合，也不按 SSA 站点选择。NVPTX 生成的区域不是静态导出。即使作者没有改动 IR，只要最终计划仍使用目标静态导出，替换就会生效；反之，任一请求的导出未命中均报错。

要把多个算术操作变成一次自写核发射，可在 `rns_passes` 中整理单用边，让内置 outline 建立区域，再用 `extra_passes` 按实际函数体命名。`flow_overrides` 按该 **Flow 符号**绑定等型多输入、单输出逐点实现，发生在调度前；共享符号的所有 dispatch 一起生效。未绑定区域仍走原路径。见 [DOT2](../benchmarks/rns_fusion_demo/README.md#四输入-dot2-区域) 和 [区域 ABI](planner-hooks.md#binding-a-pointwise-flow-region-compile_stage2flow_overrides)。

`report['kernel_overrides']` 记录各导出的重定向次数，不是作者 Pass 命中次数。见[双站点示例](../benchmarks/rns_fusion_demo/README.md#在内置融合前改写并替换-cuda-核)。镜像、目标 SM、sidecar 与同 ABI 检查沿用原路径；它们发生在供给回调和调度之后，失败不会发布包或参数清单，但不能撤销已发生的回调。运行前还须独立审查新 CUBIN、部署包及参数，不能沿用旧包批准。

## 适用边界

只支持普通 v1 RNS、CPU 或单张 CUDA。不得有 batch 副本、Bootstrap、私有 Region、EVK/KeySwitch、导入或外部 host 调用。不要传 `kernel_bindings` 或 `host_view_contracts`（即便是空映射），也不支持动态 host trace 或 host summary。`kernel_overrides`、`flow_overrides` 为空相当于未请求替换；非空仅限 CUDA。所有输出须放在不可变 `.s1` 之外。没有 RNS 请求时不加这些限制。

每项 pipeline 前后均检查同一个边界；相邻项共用中间检查点，后项不能修补前项的越界。检查包括：

1. MLIR verify、单一顶层 host 函数和单块、静态返回；模块及函数全部属性（含上下文、交接摘要、设备归属、符号和函数类型），以及实参和返回操作数的精确 MLIR 类型保持不变。
2. `raw_ref`、`pt_ref`、`encode_ckks` 和 `pt_unpack` 按出现次序保留全部属性、精确类型与重数。对每个编码和解包沿真实 SSA 回溯到参数定义或相应的 host 输入；编码必须直接来自 `raw_ref`。两个同型来源互换也会被拒绝。
3. 允许原生多项式算术、NTT/INTT、降基和 Rescale、自动同构、模约减及 CT 装拆，不允许新增 SSA 类型、函数、调用、嵌套区域、Flow 操作或未支持的属性。复用 Gate 1B 派生检查（含 `hefra-verify-rns-artifact`）检查类型、基序和转换合法性。编译器添加的 `flow.affinity` 在每个检查点单独比对，仅在复用可移植检查时临时移除并恢复。此检查不重新签发 Stage 1 数值结论。

RNS pipeline 的参数、解析、执行或上述检查失败即停止，不调用后面的供给回调，不发布最终包和参数 `manifest.json`；不改写调用方的模块或磁盘输入。简化阶段可能已经预编码、写入派生缓存，诊断 IR 也可能留下。请使用新输出目录，遵守[缓存规范](compiler-cache-runbook.md)；不要只按 `.s1` 摘要复用外层整包计划。

**原生 Pass 必须可信。** 检查点不是沙箱，也不检查一项复合 pipeline 内的瞬时状态。即使接口和参数不变，算术仍可能错误；作者须用独立参考和真实输入对拍。见 [A-min 契约](roadmap/a-min.md)。
