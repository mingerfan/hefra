# Stage 1：用 MLIR Pass 或手写 DSL 规划 Scale 和 Bootstrap

`compile_stage1(..., planning=Planning(...))` 在应用图展开后、内置尺度规划和 Boot 实例化前运行。作者读写真实 FHE MLIR，既不返回节点编号表，也不需要继承 Python Planner。**省略 `planning` 保持原来的编译路径。** 参见 [可运行的 Benchmark](../benchmarks/planning_demo/README.md)、[C++ 示例](../benchmarks/planning_demo/Planning.cpp) 和 [C++ 辅助头](../include/hefra/Planning.h)。

## 从一个模型开始

在包含 `benchmarks/planning_demo` 扩展的进程中：

```python
from hefra.bench.planning_demo import register_passes
from hefra.bench.planning_demo.model import build
from hefra.stage1 import Planning, compile_stage1

register_passes()
model, context, profile = build()  # x * A + y * B，不预选 Rescale 位置
artifact = compile_stage1(
    model, 'late.s1', context=context, profile=profile,
    planning=Planning(passes=['bench-planning-demo-scale{policy=late}'],
                      scale='strict', boot='strict'),
    allow_research=True,
)
```

`passes` 是已注册 MLIR 模块 Pass 名称或 `builtin.module(...)` 管道字符串的有序 list/tuple。可以只写一个联合 Pass，也可以顺序组合多个 Pass。非空管道（含 `cse` 和无命中）需要显式 `allow_research=True`。原生代码必须可信，不是隔离沙箱。只有实际执行到的应用规划管道运行，默认不要求命中。编译授权不批准任何运行包。

| `Planning` | 作者交付图以后，核心可以做什么 |
|---|---|
| `scale='assist'`（默认） | 填空缺输入、按用途确定未指定的编码、选择普通乘后管理、对齐未封闭的分支。显式倍率不被默认倍率覆盖。 |
| `scale='strict'` | 仅按确定运算和唯一消费约束推导类型。要求密文输入给定 Level 和 Scale，明文乘法必须有倍率；不补乘后管理、对齐、尺度视图或修复。一份未定的 Encode 若在不同层消费，需要作者自行拆分。 |
| `boot='assist'`（默认） | 只对**已经存在**且没有固定出口的刷新搜索目标层，不是自动布点器。 |
| `boot='strict'` | 每个实际刷新都要有明确的目标层（属性或结果类型）。没有刷新也合法。 |

`Planning()` 和 `planning=None` 不等价：前者启用新按使用边处理的补全规则，后者是原有行为。两个轴独立。例如 `Planning(passes=['bench-planning-demo-refresh{target=2}'], boot='strict')` 固定刷新位置和目标，Scale 仍由内置策略补全。这个例子需要适配的刷新目录和 `bootstrap_passes`，不能使用加权和小目录。

### 不写 Pass：半手动和全手动

```python
from hefra.dsl import fhe, fhe_func

@fhe_func(logN=3, input_bounds={'x': .5})
def assisted(x: fhe.Ciphertext):
    return fhe.bootstrap(fhe.rescale_next(fhe.relin(x*x)))

# 在支持该入口的目录上编译，用 Planning() 允许搜索出口。
# 完全手动时，入口也固定。示例中的 context、profile 必须支持该 Boot。
s = context.ladder(profile.bottom_scale)[1]
port = f'!fhe.ct<ctx=@ctx0, keyset=@ks0, ncomp=2, level=1, scale={s:.17e}:f64>'

@fhe_func(logN=3, input_types=[port], input_bounds={'x': .5})
def manual(x):
    return fhe.bootstrap(fhe.rescale_next(fhe.relin(x*x)), target_level=2)

policy = Planning(scale='strict', boot='strict')
```

没有规划 Pass 且 `scale='strict'` 时，编译器以 `model.trace(manual=True)` 的语义构图，普通消费和返回不暗插 Relin/Rescale。允许 `CT3 + CT3 → CT3` 再统一 Relin；`(x*y)*z` 的第二次乘法要求 CT2，必须自己先 Relin。若高阶多项式展开需要引入管理操作，请显式展开或使用规划管道。外部 `(module, raw_sources)` 也可直接提交，调用者应补齐输入约束与 Host 元数据；其已有管理操作视为作者给定，不能恢复一次旧 Trace 之前的意图。

**有规划 Pass 时**，Trace 和展开先生成可验证的初始图，允许保留为满足分量约束而产生的默认管理链。Pass 可识别和替换这些链。`strict` 表示接管流水线交付的**整张图**，不要求为保留的链逐节点签字；它不保证每个初始操作都由作者重建过。若要比较不同 Boot 位置，请不要先在源中固定该位点。

## C++ 写法与单边选择

按 [扩展注册规范](../AGENTS.md) 使用 `HEFRA_REGISTER_PASSES` 与 `mlir::Pass::Option`。编译期扩展可包含 `hefra/Planning.h`，不用生成的 FHE ODS 头。`hefra::planning::view(module)` 在此阶段返回临时 `DictionaryAttr`：

- `version=1`，`scale` 和 `boot_mode` 为策略字符串；`context` 是当前候选的 `CryptoContext.to_dict()`，`profile` 为数值字段，`inputs` 按入口顺序给出 `real_interval` 或 `max_abs_bound` 和 `error`；
- `ladder` 和 `divisors` 为按逻辑层索引的 f64 数组；`divisors[0]=1` 只为对齐索引，**不允许从 0 层 Rescale**。全图策略可不采用默认阶梯。结果尺度由编译器按实际节点 RN64 重算；
- `boot` 仅在当前有刷新合同时存在，含 `strategy`、`input_level`、`max_target`、`max_abs_input`、`real_projection`。它不是已实例化的出口尺度或数值证书。

`inspect(type)` 获取真实类型字段，未定字段为 `UnitAttr`。`portType(ctx, keyset, level, scale, ncomp)` 可生成类型（空 keyset 表示 PT），使用该函数的扩展在 `hefra_ext.py` 声明 `MLIRAsmParser`。改写参数或返回类型应同步 `func.func` 签名。`inferred(op)` 识别编译器预先插入的管理链。保留源显式操作及其固定字段、原始明文和调用契约；临时 `hefra.pin` 由编译器维护，不要改写。

通常插入操作就能表达意图。例如闭合的加法归约后有一次 Rescale，`assist` 可让上游明文乘法不再各自提前 Rescale。只有想表达**该使用边故意不插管理**时才用：

```cpp
hefra::planning::seal(ret->getOpOperand(0));
```

`return p, p` 中 `p` 为 `mul_plain` 时，封闭第一条返回边可同时保留原始乘积和第二条边的普通管理结果。不是全局替换 producer；也不跳过验证。若两条输入边都封闭，不能通过自动对齐掩盖冲突。`strict` 已禁止补全，不需显式封闭。

## 调度、回溯与正确性边界

1. 展开应用图，然后按上下文、分解策略等候选顺序运行规划流水线。`bootstrap_passes` 是 [Bootstrap 实现候选](roadmap/boot/B4.6.0-strategy.md)，不是布点 Pass，仍与 `bootstrap_profile` 互斥。Stage 1 `extra_passes` 是原有规划后入口，不能挽救规划期间的 UNSAT。
2. 有作者管道且提供了实现候选时，即使源图无 Boot 也准备合同，以便插入首个刷新。实际未放置则不产生虚假分解。没提供实现且插入刷新会报错。若当前候选不适用，调用 `hefra::planning::decline(module, reason)` 并返回；`signalPassFailure()` 表示硬错误。普通零命中不代表拒绝候选。
3. 整条作者流水线只在交接时做一次 MLIR 验证，不在每个子 Pass 重跑数值分析。自动目标搜索从规划结果恢复，每次尝试在真实入口就绪后才冻结分解与下游密钥计划，不重复执行应用规划 Pass。若出口不同会要求不同拓扑，改用联合 Pass 固定目标，或在外部比较多个请求。不要跨候选保存 MLIR 句柄或依赖可变全局状态。
4. 必要结构、精确尺度、真实资源、数值分析与工件检查仍执行。依现有条件复用试规划报告，不把缓存当作授权。缓存区分补全策略、管道、实现及实际结果。现有 Gate 验证的是**交付程序**，不是任意算术改写相对于原模型的等价证明。源 pin 用于防止固定决定被遗失或覆盖，不是 SSA 全图等价检查。作者仍需独立对拍。不得擅引入实部投影，未认证刷新仍为 `Unknown`，不重置为新鲜误差。没有新增 Runtime 标志、工件格式或通用 `Unsafe` 豁免。

## 复测

初始化后，遵循[缓存与批准规范](compiler-cache-runbook.md)，在源码根目录运行：

```sh
export HEFRA_TEST_NATIVE=1 HEFRA_COMPILER_BACKEND=native CUDA_VISIBLE_DEVICES=''
uv run --locked --with pytest python -m pytest -q tests/test_stage1_planning.py
uv run --locked --with pytest hefra --extra-ext benchmarks/planning_demo \
    tests/test_planning_passes.py --allow-research
uv run --locked hefra benchmarks/planning_demo/run.py --allow-research
```

专项测试比较三种手写 `.s1`、真实 Boot 整数参考、全手动与联合 Pass、共享结果单边管理、回溯次数和失败不发布。小环仅用于功能验证。执行端需独立审核根、包和参数身份，不能从待执行包自取批准。
