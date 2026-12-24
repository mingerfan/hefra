# 四槽加权和：谁融合了哪条边？

`model.py` 用 DSL 写 `x ⊙ A + y ⊙ B`。`build(case)` 返回模型、上下文与 profile；没有规划器插件或核心改动。N=8、四槽、`test-only-ternary`、两个 CT2 输入、三条 Q limb 输入、两条输出、无 EVK。**仅作功能演示，不提供安全性、精度认证或性能结论。**

在已初始化的可信源码树根目录，按[缓存规范](../../docs/compiler-cache-runbook.md)准备独立临时目录。以下命令不需 GPU：

```sh
export CUDA_VISIBLE_DEVICES='' HEFRA_COMPILER_BACKEND=native HEFRA_JOBS=4 OPENBLAS_NUM_THREADS=1
uv run --locked hefra benchmarks/rns_fusion_demo/run.py
# 只在已审阅并允许本次研究实验后：
uv run --locked hefra benchmarks/rns_fusion_demo/run.py --allow-research
uv run --locked hefra benchmarks/rns_fusion_demo/test_patterns.py --allow-research
```

每次调用按顺序编译各策略一次，独立重开 `.s1`，对照端口和 `rescale_last`，各 CPU Stage 2 共用同一目录；每轮检查根摘要和所有文件字节。无参数生成 OFF 与内置两个非研究计划。`--allow-research` 才追加作者计划。固定 `canonical_u64_le`、`encode_route='coeff'`，关闭 `multi_mac`、`ntt_rescale` 与 `ntt_mod_down`，OFF/作者 `madd='off'`、内置 `madd='static'`。这里比较不同改写，不测时；单进程串行，每计划一组固定输入、一次逻辑输出检查，无预热或循环测速。

| 策略 | Rescale 位置 | 输出 scale bits | 分量次数 | OFF / 内置 / 作者 |
|---|---|---|---:|---|
| `late` | 两项相加后 | `426fffffffe21000` | 2 | `--` / `LL` / `RR` |
| `late_low` | 同上，明文尺度减半 | `425fffffffe21000` | 2 | `--` / `LL` / `RR` |
| `early` | 两项分别做，再相加 | `426fffffffe21000` | 4 | 均已 outline |
| `too_low` | 明文尺度降两位 | 超出漂移界，必须拒绝且不发布 | — | — |

## 改写与可见性

`hefra_ext.py` 声明 `model.py`；脚本从 `hefra.bench.rns_fusion_demo` 调用 `register_passes()`。`Fuse.cpp` 的三个宿主算术 Pass 只扫描唯一公开的顶层单块 `func.func`，不进入私有函数、嵌套区域或 `flow.executable`，不把乘法移过调度、调用或其他非 RNS 边界。只认无额外属性、类型完全一致的原生 `rns.poly_mul → rns.poly_add` 直接边。乘积须单用；在加法处插入 `rns.poly_madd`，重定向加法的所有消费者。

- `bench-rns-fusion-demo-contract` 先试右乘积，不合格再试左乘积。`bench-rns-fusion-demo-first` 在首个合法站点后停止。`test_patterns.py` 使用真实 PassManager 检验方向、回退、分叉/多用、属性、类型转换、宿主及调度边界；不是发布编译的替代品。
- `run.py` 只接现有 Flow `extra_passes=(PASS,)`，此时内置融合与 outline **已完成**。两位分别表示分量 0、1，沿 SSA 回溯 `ct_unpack` 到输入 `x`（L）或 `y`（R），`-` 表示未融合。late 两组即使 MADD 数量相同，吸收的边也不同。early 的两个 host add 已变成两次 dispatch，不能按共享函数体中的 add 定义数推断执行次数。
- 作者路径即使没有命中也必须是 `Unknown` 且带研究标志。原生扩展是可信代码，不是沙箱。研究授权不等于部署批准。

## 在内置融合前改写并替换 CUDA 核

`madd.cu` 是一个独立的 u64 乘加实现，沿用静态库的模数表和原位别名约定。`madd.meta.json` 只声明 ABI，不是融合计划。它不参与默认扩展构建；在仓库根目录，用可信工具链单独为目标 GPU 编译：

```sh
nvcc -std=c++17 --cubin -arch=sm_80 benchmarks/rns_fusion_demo/madd.cu -o "$OUT/madd.cubin"
```

假设 `out` 指向上述新目录，`s1` 为已批准的 `late` 交接，当前进程以 `--extra-ext benchmarks/rns_fusion_demo` 构建，且已获本次研究编译许可：

```python
from hefra.bench.rns_fusion_demo import register_passes
from hefra.bench.rns_fusion_demo.model import FIRST
from hefra.stage2.native import KernelOverride, compile_stage2_cuda

register_passes()
report = {}
compile_stage2_cuda(
    s1, out / 'model.hefra', expected_stage1_sha256=approved_root,
    hw_query='targets/1x_a800_pcie.toml', encode_route='coeff',
    param_store_dir=out / 'params', ir_dump_dir=out / 'ir',
    rns_passes=(FIRST,), kernel_overrides={
        'hefra_poly_madd_u64': KernelOverride(
            out / 'madd.cubin', 'demo_madd_u64', 'benchmarks/rns_fusion_demo/madd.meta.json'),
    }, allow_research=True, report=report,
)
assert report['kernel_overrides'] == {'hefra_poly_madd_u64': 2}
```

`FIRST` 只改一个分量，内置融合补齐另一个：`-- → R- → RL`。两处最终都使用同一静态导出，故都换核。`early` 没有该导出，指定替换会报错。以下离线测试自行编译 CUBIN，交叉比较内置/作者融合与内置/作者核四组真实包，解码调度和镜像，但不执行 GPU 程序：

```sh
HEFRA_TEST_NATIVE=1 HEFRA_COMPILER_BACKEND=native uv run --locked --with pytest hefra \
  --extra-ext benchmarks/rns_fusion_demo tests/run_rns_demo_tests.py \
  --allow-research -q tests/test_rns_kernel_override.py
```

实际部署还须独立批准包、镜像和参数，并在同一输入密文上逐字对拍。ABI 一致不能证明算术正确。详见 [RNS Pass 契约](../../docs/stage2-rns-passes.md)。

## 四输入 DOT2 区域

对 `late` 或 `late_low` 而言，每个密文分量都有 `xᵢ*A + yᵢ*B`。`DOT2` 只在两个直接乘积都单用且恰有四个不同输入时，把左乘下沉到加法前，右乘和加法收缩为 MADD。相邻的 `MUL → MADD` 会被内置 Flow Pass 一起 outline。`NAME_DOT2` 检查函数体和操作数顺序，将唯一匹配的私有 executable 和引用改名为 `demo_dot2`。两个分量各 dispatch 一次，后面的跨 limb Rescale 保持原样。

在仓库根目录单独编译（`OUT` 为新目录）：

```sh
nvcc -std=c++17 --cubin -arch=sm_80 benchmarks/rns_fusion_demo/dot2.cu -o "$OUT/dot2.cubin"
```

和上例一样，先批准 `s1` 并为这次研究编译授权。在以 `--extra-ext benchmarks/rns_fusion_demo` 构建的新进程中：

```python
from hefra.bench.rns_fusion_demo import register_passes
from hefra.bench.rns_fusion_demo.model import DOT2, NAME_DOT2
from hefra.stage2 import KernelOverride, compile_stage2_cuda

register_passes()
report = {}
compile_stage2_cuda(
    s1, out / 'model.hefra', expected_stage1_sha256=approved_root,
    hw_query='targets/1x_a800_pcie.toml', encode_route='coeff',
    param_store_dir=out / 'params', ir_dump_dir=out / 'ir',
    rns_passes=(DOT2,), extra_passes=(NAME_DOT2,),
    flow_overrides={'demo_dot2': KernelOverride(
        out / 'dot2.cubin', 'demo_dot2_u64', 'benchmarks/rns_fusion_demo/dot2.meta.json')},
    async_queues=False, pack_slabs=False, allow_research=True, report=report,
)
assert report['flow_overrides'] == {'demo_dot2': 2}
```

[区域 ABI](../../docs/planner-hooks.md#binding-a-pointwise-flow-region-compile_stage2flow_overrides) 为 `(x, A, y, B, mods, out; N)`。前五个指针只读，输出不与输入重叠。每线程处理一个 limb 中的一个系数。`dot2.cu` 先相加两个未完全约减的 Montgomery 乘积，再一起转回规范表示；依赖 u64 模数 `< 2^60`，不能拿去处理 u32。

去掉 `flow_overrides` 即可复用同一函数体作对照。这个配置下，关闭 `fuse_pointwise_nvptx` 时仍展开成两个 MUL 和两个 MADD（共 19 次非初始化发射）；启用且构建支持 NVPTX 时为两次 `demo_dot2`（共 17 次）。手写实现不要求 NVPTX，发射两次 `demo_dot2_u64`（共 17 次）。这是本夹具的计划计数，不是加速比。`early` 没有这种区域，请求绑定会报错。

以下离线测试从源代码编译并检查 SSA、真实包中各站点的镜像、模数表和输入输出绑定，不执行候选部署。用已初始化的 `HEFRA_PROFILE=aot-cuda` 可同时覆盖 NVPTX 对照：

```sh
HEFRA_TEST_NATIVE=1 HEFRA_COMPILER_BACKEND=native uv run --locked --with pytest hefra \
  --extra-ext benchmarks/rns_fusion_demo tests/run_rns_demo_tests.py \
  --allow-research -q tests/test_rns_dot2.py
```

## 输出检查与独立批准

默认 smoke 真正编译 CPU 包，检查包状态，对重开的 RNS 和编译器实际输出的 `logical.flow.mlir` 做 `module.operation.verify()`。为避免从刚生成的包自行授信，默认**不加载执行包**。脚本沿两份 IR 的 SSA 和实际 dispatch 参数求值，按摘要读取并校验权重。`x` 的两个分量取常数多项式 `(0.125, -0.375)`，`y` 取 `(-0.3125, 0.1875)`，按输入尺度取整；不是加密输入。在这个特例中直接保留有符号整数系数，NTT/INTT 只改变表示，末模数舍入按整数执行。要求同策略输出系数逐项一致；再按 pow5 槽位分别求值，与槽公式比较，所有复误差有限且 `< 1e-7`。

如需对这组简化输入另做 CPU Runtime 核对：

1. 用 `--out <全新目录>` 保留供审查的 `.s1`、`<case>/<variant>/model.hefra`、`params` 和 `ir`。未指定 `--out` 时自动清理。独立审查构建、输入、参数和包，另存可信 JSON：键为 `late/off`、`late/builtin` 等全部所选组合，值为对应批准包的 SHA-256 十六进制串；研究模式另需每个 `<case>/author`。**不要从待执行包或同目录数据自动提取批准或 allowlist。**
2. 同一受信环境中新进程运行相同命令，改用 `--cpu-pins <独立批准.json>`，不要复用输出目录。每个新编译包必须匹配外部 pin，才按固定内置导入清单调用一次 `run_cpu_bundle`；作者包还需显式 `--allow-research`。逐字比较全部 32 个 u64，检查执行和关闭后零存活分配。工具链或内容变化导致不匹配时停止，重新独立审查。

这些检查共享库内编码及 NTT 实现，**不能替代**[独立验收](../../docs/roadmap/a-min.md)的两组真实密文、逐余数 Oracle、解密、顺序与授权负例，以及 SM80 离线 HDS 站点核对。离线 launch 数不是 GPU 时延，也不表示快于内置。
