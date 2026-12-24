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

## 改写 KeySwitch 和 Bootstrap

作者看到的是**完整工作图**。例如，可以在不同旋转之间共享分解，也可以在刷新内部改写 `mod_up → ntt` 的使用边。私有 C2S 调用在简化前已经展开；各调用的隔离标记只在内置简化期间有效。下面用现有原生 Pass 提前消除逆变换，保留内置融合处理剩余站点：

```python
from hefra.stage2 import compile_stage2_cuda

compile_stage2_cuda(
    s1, out / 'model.hefra', expected_stage1_sha256=approved_root,
    hw_query='targets/1x_a800_pcie.toml', residue_format='canonical_u32_le',
    rns_passes=('func.func(hefra-rns-cancel-inverse{mode=auto})',),
    evk_content_ids=provide_evks, param_store_dir=out / 'params',
    allow_research=True,
)
```

所有作者 pipeline 合起来是一次变换。可以引入临时表示、增加中间类型、重排或删除参数使用、替换整个密钥计算。交回时须通过 MLIR 验证，仍是具有原符号、签名、上下文和目标的单块静态 host，返回密文，只留下后端能降低的原生 RNS。不会重放 Stage 1 的规划、要求保留原始 SSA 来源或冻结算法。**交换同型 KeySwitch 输出可以编译，但结果可能错误。** 原生代码必须可信，接口检查不是沙箱。

- 交回时先清理无用的纯 RNS 计算链，再解析剩余 EVK 视图。可以换用另一条真实的资源绑定，不能借一个名字虚报另一种密钥或越出存储范围。Full 包含完整目录，Compact 按冻结的实际文件覆盖解析；文件可能比当前使用范围大。
- 如传回调，仍在内置融合之前调用一次，即使 `request['evks']` 为空。`evks` 表示当前引用；有 `evk_sources` 时它描述对应的已验证来源，不能按使用次数分配密钥文件。后续 Flow `extra_passes` 只能使用能解析且已获供给的资源，不会触发第二次回调。需要新权重或新密钥存储时，应重新生成和审核上游输入。
- Raw/PT 使用已存在的载荷和对应的存储行；编码仍需直接引用 `raw_ref`。C2S 的 QP 载荷沿用已校验的暂存，不按路径重新读取。

## 执行范围与对拍

支持 v1 RNS、CPU 或单张 CUDA，不支持 batch 副本、隔离测量入口 `c2s0_only`、导入、外部 host 调用、动态 host trace 或 host summary。不要传 `kernel_bindings` 或 `host_view_contracts`（即便是空映射）。所有输出放在不可变 `.s1` 之外。没有 RNS 请求时不加这些限制。

作者阶段或存活 EVK 解析失败时不调用供给；后续参数链接、降低、镜像等错误不能撤销已发生的回调。失败不发布最终包或参数 `manifest.json`，但可能留下诊断 IR、预编码或派生缓存。请使用新输出目录，遵守[缓存规范](compiler-cache-runbook.md)。

可选用[独立 verifier](verify-results.md) 比较已保存的结果。保位改写逐个输出用 `raw`；从两侧的可信记录分别取比较标识，确保涵盖输入密文、密钥、数值约定及输出布局（含分量、域和有序基）。仅标签相同不证明记录真实，裸文件也不携带这些信息。改变舍入或近似方法时，在持钥客户端导出解密值，用 `numeric` 对照同一任务的明文参考。这里比较的是双精度数值，整数逐位核对应使用 `raw`。容差由应用决定。

若同时换核，增加一组只改 RNS、仍用内置核的对照。结果正确与优化是否命中是两个问题；有限样本不改变 `Unknown`。
