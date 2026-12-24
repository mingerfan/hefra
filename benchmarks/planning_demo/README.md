# A1：同一份加权和，三种尺度计划

`model.build()` 返回 `(model, context, profile)`。唯一的 DSL 是 `x * A + y * B`，不选编码倍率、不插管理链。参数和权重沿用 `benchmarks/rns_fusion_demo/model.py`，本目录不导入该 Benchmark。N=8、四槽、`test-only-ternary`，两个 CT2 输入的界均为 0.5，`bottom_scale=2**40`。这是功能夹具，不是安全参数或性能基准。

在已初始化的可信源码树根目录，按[缓存操作规范](../../docs/compiler-cache-runbook.md)准备临时目录：

```sh
export CUDA_VISIBLE_DEVICES='' HEFRA_COMPILER_BACKEND=native OPENBLAS_NUM_THREADS=1
# 内置规划 smoke，不注册或运行作者管道
uv run --locked hefra benchmarks/planning_demo/run.py
# 仅在审阅并授权本次研究后使用；可追加 --out <全新目录> 保留 .s1
uv run --locked hefra benchmarks/planning_demo/run.py --allow-research
```

研究模式调用 `register_passes()`，对同一个 `model` 逐个执行 `compile_stage1(..., planning=Planning(passes=('bench-planning-demo-scale{policy=early}',), scale='strict'), allow_research=True)`，只替换 `policy`。原生 Pass 在展开后、默认补全前操作真实 SSA；原生代码必须可信，研究授权不是部署批准。

| policy | 位置 | 逻辑 `fhe.rescale_next` | 降低后分量 `rns.rescale_last` | 输出 `scale_bits` |
|---|---|---:|---:|---|
| `early` | 两个乘积各自重缩放，再相加 | 2 | 4 | `426fffffffe21000` |
| `late` | 两个乘积相加后重缩放 | 1 | 2 | `426fffffffe21000` |
| `late_low` | 同 `late`，编码尺度减半 | 1 | 2 | `425fffffffe21000` |
| `too_low` | 同 `late`，编码尺度降至四分之一 | — | — | 必须被稳态漂移检查拒绝且不发布 |

`Planning.cpp` 只匹配单块、两个单用输入、两个未定编码和单用乘积汇入一个返回加法的图；不覆盖已固定的输入或编码。它从临时模块属性 `hefra.planning` 读取逻辑阶梯和除数；缺少视图会报错。顶层 `L` 的 CT 输入和函数签名取 `ladder[L]`；PT 类型及 `fhe.encode` 属性取 `level=L` 和 `divisors[L] * (ladder[L-1] / factor) / ladder[L]`，`factor` 分别为 1、1、2、4。其余端口由核心确定性推导。

每个成功方案只编译一次，单进程串行，不测速、不执行 Runtime。脚本用 `verify_rns_artifact` 独立重开 `.s1` 并执行 `module.operation.verify()`，核对根摘要、输入输出端口和分量计数。沿重载后的 RNS SSA 读取真实权重并计算两分量的全部四槽，对照独立公式 `x*A + y*B`，要求复误差有限且 `< 1e-7`。输入分量是常数多项式 `x=(0.125,-0.375)` 和 `y=(-0.3125,0.1875)`，不是加密样本；在这个小例子中有符号整数不会回绕，NTT/INTT 只改变表示。此检查复用库内编码器，不能替代独立密文或 CPU 后端验收。

## 单独测试 Boot 布点

同一扩展还注册了 `bench-planning-demo-refresh`，它只改 `func.return` 的最后一条消费边，不替换其他共享用途。`return x` 的 CT2 可直接插入首次 `fhe.bootstrap`。若末端是 `x**4` 等直接返回的 CT3 乘积，则先在该边显式插入 `relin → rescale_next`，再对 CT2 刷新。示例选项：

```python
# 需要另给有足够深度的 Boot 上下文、模型和 bootstrap_passes 分解候选。
planning = Planning(passes=('bench-planning-demo-refresh{target=1}',), boot='strict')
```

`target` 是逻辑层；省略或 `-1` 时不写 `target_level`，可用 `boot='assist'` 搜索出口。该 Pass 不选择分解或实部投影；加权和的小上下文不用于此实验，`run.py` 也不隐式运行它。对直接返回 `x*x` 且输入未固定的单用平方，Pass 从刷新合同倒推输入层与倍率，显式安排 Relin、Rescale 和刷新。`bench-planning-demo-keep` 另示范在同一明文乘积 `return p, p` 时只封闭第一个返回操作数。

[Stage 1 规划指南](../../docs/stage1-planning.md)说明候选、手写模式和验证边界。运行包含 Boot 整数参考、联合规划和共享消费边的专项测试：

```sh
HEFRA_TEST_NATIVE=1 uv run --locked --with pytest hefra --extra-ext benchmarks/planning_demo \
    tests/test_planning_passes.py --allow-research
```
