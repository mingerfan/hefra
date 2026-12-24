# Hefra

基于 **Python + C++ + 官方 MLIR Python 绑定** 的轻量级编译器实验与扩展框架。LLVM/MLIR 由 [`deps.lock`](deps.lock) 固定为
23.1.6，初始化时下载源码，日常运行只走本地增量构建。Python 负责组件选择、扩展自动发现和程序启动；
方言注册、Pass 实现与官方 MLIR 运行时仍是 C++。

## 自动构建与运行

需要 C/C++17 编译器、CMake ≥ 3.25、Ninja、Python ≥ 3.12 及其开发头文件，以及 uv。
在 `hefra/` 中运行：

```bash
uv sync --locked
uv run --locked ./scripts/init                  # 首次使用或依赖变化时
uv run --locked hefra --build-only              # 检查初始化凭据并增量构建默认 Profile
uv run --locked hefra examples/cse_demo/run.py  # 构建并运行示例脚本
```

`hefra` 启动器要求显式传入脚本路径或 `--build-only`（无参数时会输出用法并以状态码 2 退出）。其他用法：

```bash
uv run --locked hefra path/to/script.py         # 构建后在同进程运行指定脚本
uv run --locked hefra --build-only              # 只构建，不运行
uv run --locked hefra --build-only path/to/run.py  # 预构建该脚本对应的独立扩展 Profile
```

直接调用 `uv run python` 不会在脚本启动前构建，但首次使用 `hefra.mlir` 或扩展子包会自动触发默认 Profile 的构建检查。Ninja 在
没有改动时不重复编译，构建失败不启动程序或加载旧扩展。`HEFRA_JOBS` 可设置并行度（默认 2）。

### 采集 Runtime 时间线

在脚本或目录前加 `profile`，自动准备带插桩的 Runtime，在子进程执行原程序，检查采集完整性并生成可离线打开的 `index.html`：

```bash
uv run --locked hefra profile benchmarks/bsgs_conv_block --backend cpu --small
uv run --locked hefra profile --segment stage2a benchmarks/resnet20_staged --backend cuda --target targets/2x_v100_pcie.toml
uv run --locked hefra profile view capture.pftrace  # 仅离线转换，无需 GPU 或 Trace Processor
```

Profiler 选项放在目标前；目标后仍是原参数。B1–B3 默认排除预热，完整 B3 自动分七段。仅执行 MLIR Pass 或 `plain` 模拟不会产生 Runtime Trace。详见[采集模式、独立部署与时间线操作](docs/runtime-profiler.md)。

### 初始化和锁文件

- `./scripts/init` 调用 CMake 下载并校验官方归档，解包所需源码到 `.deps/llvm-project-23.1.6/`，
  首次配置 `build/llvm/`。它不构建整个 LLVM；具体 targets 仍由启动时选择。
- `.deps/ready.lock` 只在初始化全部成功后原子写入，记录已应用的 `deps.lock` 摘要，不提交到 Git。
  `--check` 只比较这两个小文件；缺失或不匹配直接拒绝启动，不扫描源码、不下载、不重新配置 LLVM。
  `uv.lock` 只负责 Python 依赖，和这两份文件分开。
- 凭据只表示成功初始化过，不验证之后的本地修改。Ninja 仍会处理源码变化和增量编译。手动清理
  `build/llvm/` 后重跑 `uv run --locked ./scripts/init`；如果托管源码损坏，先把
  `.deps/llvm-project-23.1.6/` 移开再重跑。不要手工补写凭据。初始化规则变更且需要重新初始化时，在 `deps.lock` 中提升 `recipe`。
- 从旧的 `llvm-project/` 流程迁移，或切换到另一个 LLVM 源码版本时，先把旧的 `build/llvm/`
  移开：CMake 缓存含原有绝对路径。初始化不会覆盖旧源码或原有构建树。

### 将手写核链接进 `.hefra`

研究态 `fhe.custom_call` 和保留定型 FHE 的内建算子可在 Stage 2 通过 `kernel_bindings` 逐调用点选择实现。`SyncHostFunction.ports` 支持静态多输入、多输出 CT/PT，一次借用所有 rank 的分片；`CpuKernel` / `CudaKernel` 仍是单设备 dispatch。无需修改 CMake，不静默回退。参见[外部核链接指南](docs/external-kernels.md)、[黑盒作者契约](docs/black-box-author.md)和[独立 butterfly 示例](benchmarks/buffer_butterfly/README.md)。

可选的 [Poseidon GPU 适配器](apis/poseidon/README.md#显式构建与部署) 可通过 `make -C apis/poseidon install` 安装，再执行 `source build/poseidon/env.sh`。该命令独立获取并构建固定版本的上游库，不是默认构建或使用 Hefra Wheel 的前置步骤。

## 选择 MLIR 组件

在 [`python-core/_build/components/`](python-core/_build/components/) 中维护上游方言、Pass 的声明，内容只包括
名称、上游 CMake target、头文件以及 C++ 类型或工厂函数。新增符合规范的描述模块会被自动发现；
不需要在 C++ 中再维护一份上游注册名单。默认启用全部已声明项，也可以按次选择：

```bash
uv run --locked hefra --dialects arith,func --passes cse examples/cse_demo/run.py
uv run --locked hefra --dialects none --passes none --build-only
```

省略选项表示该类别全选；`none` 表示不选。未知名称在启动构建前被拒绝。默认产物在
`build/release/`，显式选择的构建放在 `build/profiles/`，共用 `build/llvm` 的增量构建缓存。
组件开关控制 Hefra 的**直接依赖和注册**，不重写上游库的内部构建粒度。例如 `canonicalize`
和 `cse` 共用 `MLIRTransforms`，只选 `cse` 时仍会构建该 target，但不会注册 `canonicalize`。
官方核心绑定还需要少量固定的基础库（如 `MLIRCAPIFunc` 和 `MLIRTransformUtils`），但链接到的
库不等于开启的方言或 Pass：不选 `func` 时不会注册它，也不会打包它的 Python 方言包装。

## 使用官方 MLIR Python API

从 `hefra.mlir` 导入官方 `ir`、`passmanager` 和 `rewrite`。它们来自同一个受当前组件配置控制的构建包，
不使用环境中其它独立安装的 `mlir`，也不要在两套运行时之间交换原生对象。`create_context()`
为 Context 附加所选方言；同一 Python 进程只加载一个组件配置。解析、打印和执行 Pass 直接使用
官方 API。需要官方方言构造器时，可以调用
`hefra.mlir.dialect_module("arith").ConstantOp`。

```python
from hefra.mlir import create_context, ir, passmanager, rewrite

with create_context() as ctx:
    module = ir.Module.parse("module {}")
    passmanager.PassManager.parse("builtin.module(cse)").run(module.operation)
    print(module)
```

这段代码需要启用 `cse`（默认启用）。`_mlir` 和 `_hefraRegistration` 都依赖同一个
`libHefraPythonCAPI`，因此共享注册表。只打包官方核心和所选方言的包装，不构建或加载上游
`RegisterEverything`。

纯 Python 下降（Lowering）可直接使用 `hefra.mlir.rewrite` 暴露的 `RewritePatternSet`、`PatternRewriter`、
`ConversionTarget`、`TypeConverter`、`apply_patterns_and_fold_greedily`、`apply_partial_conversion`
与 `apply_full_conversion`，并通过 `PassManager.add(py_pass)` 与内置 C++ Pass 混排（注意 MLIR 23.1.6
不支持克隆 Python Pass，含 Python Pass 的流水线需 `ctx.enable_multithreading(False)` 并在顶层模块运行）。

### 公共库 API 稳定性边界

- **Public API（作为库对外稳定）**：`hefra.__version__`、`hefra.mlir`（`ir`、`passmanager`、`rewrite`、`create_context`、`dialect_module`）、`hefra.ext.<name>`（含 C++ 源码的扩展提供 `register_passes()`，纯 Python 扩展直接导出其 Python 子模块）、`UnsupportedComponentError`、`UnsupportedExtensionError`。
- **Internal API（不保证兼容）**：`hefra._build` 是源码构建工具，`hefra._native` 和 `hefra._mlir` 是原生绑定与运行时的内部实现。未标记 `packaged=True` 的层（如 `benchmarks/`、`examples/`）同样不是公共库接口。

### 生成代码的边界

[`cmake/Components.cmake`](cmake/Components.cmake) 在 **配置阶段**调用 `python -B -m hefra._build.generate`。
Jinja2 根据当前组件、扩展层注册表与扩展选择生成文件到构建目录的 `generated/`，内容不变不重写：

- `components.cmake`：上游 target 与选中方言列表，用于增量构建 LLVM/MLIR 和链接 Hefra。
- `DialectRegistration.inc`：上游方言的类型引用及注册入口。
- `PassRegistration.inc`：上游 Pass 名称和工厂函数表，用于注册和准入检查。
- `extensions.cmake`、`extensions-watch.cmake`、`bundle_manifest.json`、`ext/<slug>/Bindings.cpp`、`ext_python/<pkg>/<name>/__init__.py`：选中扩展的独立 `OBJECT` 编译规则、按层作用域生成的 `CONFIGURE_DEPENDS` 目录监听、供安装态读取的可移植 `_bundle_manifest.json`、源码与 `nm` 符号隔离检查目标、薄 nanobind 注册胶水以及 Python 子模块包装。

生成物不包含 IR 实现或 Pass 算法，也不提交到 Git。上游 LLVM/MLIR 的 TableGen 产物是另一条生成链，不受此变动影响。

## 示例、扩展与 Benchmarks

[`examples/cse_demo/`](examples/cse_demo/README.md) 展示如何把上游 `cse`、目录内自动发现的 C++ Pass
`cse-demo-mark` 和本地 Python Pass 放进同一条流水线：

```bash
uv run --locked hefra --dialects arith,func --passes cse examples/cse_demo/run.py
```

扩展按单一注册表 [`python-core/layers.py`](python-core/layers.py) 中的 `LAYERS`（`LayerSpec`）自动发现并动态映射为 `hefra.<package>.<name>`，无需手改 CMake、静态子包壳子或传 `-D` 开关（详见 [`AGENTS.md`](AGENTS.md)）。如需给仓库内新的顶层固定目录（如 `experiments/`）提供自动发现与自动编译能力，只需在 `python-core/layers.py` 中追加一行 `LayerSpec(...)`（若该目录也需纳入源码分发 `sdist`，再同步加到 [`MANIFEST.in`](MANIFEST.in)）：

- [`extensions/`](extensions/README.md)：Hoist 沉淀下来的公共优化（`default_enabled=True, packaged=True`），默认自动发现、随发布 Wheel 打包，并映射为 `hefra.ext.<name>`。
- [`benchmarks/`](benchmarks/README.md) 与 `examples/` 并列（`default_enabled=False, packaged=False`）：默认不进入基础构建与发布包；通过 `hefra <layer>/<name>/run.py` 运行时自动发现并在独立 Profile 中编译本目录扩展，分别映射为 `hefra.bench.<name>` 与 `hefra.example.<name>`。可用 `--extensions all` / `--extensions packaged` / `--extensions none` 或 `--extra-ext` 覆盖选择。

C++ 扩展使用 [`include/hefra/Extension.h`](include/hefra/Extension.h) 的 `HEFRA_REGISTER_PASSES(registry)` 注册，
构建期自动生成 nanobind 绑定并执行源码与 `nm` 符号隔离检查；脚本仍须显式调用 `register_passes()` 才会注册到全局 `PassRegistry`。
自动回归检查放在 `tests/`。

[Stage 1 规划入口](docs/stage1-planning.md)允许在内置补全前用原生 Pass 或手写 DSL 独立接管 Scale 和 Bootstrap。可从[同一加权和的三种尺度策略](benchmarks/planning_demo/README.md)开始。

[Stage 2 RNS Pass](docs/stage2-rns-passes.md) 可以改写单设备完整计算图，包括 KeySwitch 内部和展开的 Bootstrap。编译器不证明改写等价；可用[独立结果核对工具](docs/verify-results.md)逐字比较密文，或比较客户端已解密的数值。

## 手写代码组织

源码在 `python-core/`，安装后仍通过 `import hefra` 使用。CMake 生成组件和扩展注册代码时也使用该项目的 editable 安装，所以手动配置前应先 `uv sync --locked`。

```text
python-core/                   # 构建、组件/扩展自动发现与代码生成、官方 MLIR 入口；导入名为 hefra
extensions/                    # Hoist 公共优化扩展（默认自动发现 -> hefra.ext.<name>）
benchmarks/                    # 正式测量用例与并行优化工作负载（作用域自动发现 -> hefra.bench.<name>）
examples/                      # 轻量级用法展示（与 benchmarks 并列 -> hefra.example.<name>）
include/hefra/                 # C++ 注册接口与 Extension.h 扩展注册宏
src/
├── Bindings/                  # 官方 MLIR Python 绑定的方言与 Pass 注册桥接
├── Dialect/Registration.cpp   # 调用生成的上游注册入口，亦可注册本地方言
└── Transforms/Passes.cpp      # 调用生成的表注册上游 Pass
```

新增 Hefra 自己的 Dialect 时，在 `src/Dialect/` 实现，并在手写的 `registerDialects()` 中额外
`registry.insert<YourDialect>()`；对应源文件或 target 加到 CMake。上游注册生成器不负责实现或
生成本地方言。`hefraCompiler` 不包含 Python 头文件，由共享运行时 `libHefraPythonCAPI` 链接；
Python 注册扩展只链接共享运行时，不单独链接 C++ 核心或静态 MLIR。

## 单轨编译与测试分层（M0 / M1 / M2 / B1–B3）

`hefra.dsl` 直接追踪原生 MLIR。`hefra compile model.py --stage1-only -o model.s1` 生成 `program.rns.mlirbc`；
`hefra compile model.s1 --target cpu --param-store params -o model.hefra` 生成内嵌 CPU ELF 的 HDS1/HVM1 包；
传入 `--plan targets/<1x_a800_pcie|1x_v100_pcie|2x_v100_pcie|3x_v100_pcie>.toml` 可离线编译单卡或多卡自描述 CUDA `.hefra`。不会把 CUDA 或多设备请求静默回退到 CPU，也不将 `p2p` 降级为 `host_staged`。含 KeySwitch 的模型须用 `--evk-content-ids` 提供逻辑键名到已置备 EVK 内容 SHA-256 的 JSON 映射。
固定上游反复编译时可给 `hefra compile model.s1 --target …` 加 `--stage1-sha256 <已批准的根摘要>`，独立重开并核对所有载荷。CUDA 另加 `--cache-dir <可信本机目录>` 可跨进程复用 i64 系数和同工具链的静态 CUBIN；一次性编译可省略以避免系数缓存写盘。根摘要取自可信的 Stage 1 发布记录，不是单个清单文件的哈希。见[复用边界与实测](docs/roadmap/compiler-acceleration/README.md)。

异步 CUDA 计划内嵌 `HCK1` 和 `HDS1`，多卡按需带 `HCG1` 集合通信表。调度描述去重能节省空间或原表超过 v3 容量时，编译器会选择 HDS1 v4；部署 v4 包前须先更新 Runtime。`hefra inspect model.hefra --json` 无需加载 ELF / cubin，即可查看逻辑调度点数、存储的描述数及表大小等元数据。部署时向 `hefra.stage2.run_cpu_bundle` / `run_cuda_bundle` / `run_multigpu_bundle` 单独提供可信包摘要、import 白名单及所需的参数挂载，无需 `.s1`。
CUDA 编译时按每个 Key 和 rank 实际使用的 Level、digit 裁剪 EVK 传输，挂载仍使用完整原文件和原摘要。多卡投影包需要支持 `rank_spans` 的新版 Runtime。`--parameter-residency streaming`（默认）在推理时预取；`resident` 在 Session 打开时加载全部静态参数，复用同一 Session 时不再传输这些参数；`auto` 在预算内优先常驻热点，其余流式预取。用 `--parameter-budget-bytes` 限制每卡参数槽总容量（不含计算缓冲区）。Python 对应 `compile_stage2_cuda(..., parameter_residency='auto', parameter_budget_bytes=768 << 20)`，预算在编译时确定，不探测部署机剩余显存。

CUDA Graph 默认关闭（不设置 `HEFRA_CUDA_GRAPH` 或设为 `off` / `0`）。显式 `auto` / `on` / `1` 仍仅在满足准入条件时尝试，`HEFRA_TRACE_GPU=1` 优先禁用。A800 和 V100 曾在预热后的捕获阶段报 CUDA 900；[显式开启仍有此风险](docs/roadmap/v0/04-runtime-spec.md#13-session-调用并发输出所有权与正常关闭生命周期)。

主机侧的[参数文件 staging](docs/roadmap/v0/04-runtime-spec.md#参数文件的自适应-staging)由 Runtime 在打开 Session 时独立选择，无需重新编译。支持并行提交的多卡 CUDA 计划在推理期文件流量足够时，默认使用每卡 8 或 64 MiB 锁页缓冲和每 Session 共享的 4 个读取线程；单卡、全常驻、小流量或无法静态估算时沿用原 Plan。C API 可查询实际配置、强制原共享环、指定分块和线程数，或直接挂载已锁页的不可变参数。

旧的 `hefra.single_track` S0 Python demo 已退役；新编译请走 `hefra.stage1` / `hefra.stage2` 或上述 CLI。本次清理不改变 C++ runtime 的旧包读取支持。

B1–B3（`benchmarks/{bsgs_conv_block,resnet20_stage,resnet20_staged}/run.py`）全部走单轨原生 MLIR → `.hefra` → C++ HVM1（`--backend plain|cpu|cuda --target targets/... --cache-dir ...`），并支持经由 `tests/test_m2_multigpu_golden.py --export-multigpu / --verify-exported` 在离线无编译器、无 `numpy` 的多卡主机上以纯系统 `python3 -IS` + 独立 CUDA `libhefra_runtime.so` 验证。

单卡异步和多卡 CUDA 共用[物理 Stream → HAL → VM 调度](docs/roadmap/v0/03-lowering-spec.md)（§3.4）。`compile_stage2(..., ir_dump_dir=...)` 可查看实际提交依赖。Session 的 P2P 集合通信可在 GPU 完成前返回；`host_staged` 仍阻塞提交线程，编译器会先提交安全的独立计算。多卡验收可用 `--m2-ranks 4 8 --m2-compute` 导出独立计算与广播案例，验证时加 `--repeat 7 --report-json results.json` 记录预热后的样本和中位数。静态依赖允许并行不代表真机必然重叠，见[复测命令、时间线和新旧对照](docs/handoffs/cuda-async-scheduling.md)。

- **无 MLIR 层**：不设置 `HEFRA_TEST_NATIVE`。Oracle、硬件配置、缓存、CLI 参数/路径、打包及单轨静态守卫无需构建 LLVM。
- **原生编译器层**：初始化后运行默认 Profile，设置 `HEFRA_TEST_NATIVE=1`；验证真实 Dialect/Pass、Stage 1 字节码、CPU/CUDA/多卡离线 AOT 和原生 VM 结果。
- **[Runtime Profiler](docs/runtime-profiler.md)**：`hefra profile` 采集 C++ 调度事件与可选 CUPTI 设备活动，输出原生 Perfetto Trace 和离线交互时间线；普通构建默认裁剪插桩。
- **GPU 黄金验收层**：设置 `HEFRA_TEST_M1_GPU=1` / `HEFRA_TEST_M2_GPU=1` / `HEFRA_TEST_M2_MULTIGPU=1` 及 `HEFRA_RUNTIME_LIB=/path/to/libhefra_runtime.so`，或使用 `--export-multigpu` / `--verify-exported` 跨主机离线验证。

```bash
uv run --locked --with pytest python -m pytest tests/ -q
HEFRA_JOBS=4 uv run --locked hefra --build-only
HEFRA_TEST_NATIVE=1 HEFRA_JOBS=4 uv run --locked --with pytest python -m pytest \
  tests/test_{dialects,mlir_passes,native,hw_cpp,stage1_native,m0_golden,cli_e2e,benchmarks_stage1_native,stage2_cuda,stage2_multigpu,m2_multigpu_golden}.py
```

## 手动构建与测试

已运行 `./scripts/init` 时，可用以下命令显式配置、构建和测试。可在配置时传入
`-DHEFRA_DIALECTS=arith,func -DHEFRA_PASSES=cse`，选择规则与启动器一致；空值恢复全选。

```bash
./scripts/init --check
uv sync --locked
uv run --locked cmake --preset release -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake -DLLVM_BUILD_DIR=build/llvm -DHEFRA_BUILD_DIR=build/release -DJOBS=2 -P cmake/BuildMLIR.cmake
cmake --build --preset release
uv run --locked python -B -m unittest discover -s tests
# 在默认（全选）构建后同时检查真实 Python 扩展：
HEFRA_TEST_NATIVE=1 HEFRA_EXPECT_PROFILE=default uv run --locked python -B -m unittest discover -s tests -p test_native.py
```

还可以从独立进程验证精简配置与示例扩展：

```bash
HEFRA_TEST_NATIVE=1 HEFRA_EXPECT_PROFILE=cse uv run --locked hefra --passes cse tests/test_native.py
HEFRA_TEST_NATIVE=1 HEFRA_EXPECT_PROFILE=empty uv run --locked hefra --dialects none --passes none tests/test_native.py
HEFRA_TEST_NATIVE=1 HEFRA_EXPECT_PROFILE=example uv run --locked hefra --extensions examples/cse_demo tests/test_native.py
```

如果还没配置上游，请先运行 `uv run --locked ./scripts/init`。默认 `release` preset 从 `build/llvm`
寻找 LLVM/MLIR CMake 包；手动调用 CMake 使用其他构建目录时可覆盖
`LLVM_DIR` 和 `MLIR_DIR`。clangd 默认使用 `build/release/compile_commands.json` 和
`build/llvm/compile_commands.json`。

## 本地 Wheel 打包与安装态验证

面向 PyPI 分发时，Hefra 区分两种运行态：

- **开发态（Editable Checkout）**：`hefra._build` 自动检查 `.deps/ready.lock` 并按需触发 CMake/Ninja 增量编译。
- **安装态（Prebuilt Wheel）**：包内的 `hefra._native` 根据 `_mlir/_bundle_manifest.json` 加载预编译运行时与扩展，不依赖源码树、CMake 或 Ninja。Wheel 按清单带上运行所需的 Python 模块，不包含 `hefra._build` 或其模板。C++ 重编参数禁用，但仍可通过 `hefra.mlir.{ir, passmanager, rewrite}` 编写纯 Python 下降与 Pass 编排。

使用 [`scripts/build_wheel.py`](scripts/build_wheel.py) 可在本地构建仅包含 `packaged=True` 层与第三方许可证声明（LLVM/MLIR、nanobind）的 PEP 427 二进制 Wheel，并在发布到 `dist/` 前完成 `RECORD`、符号链接、ELF `RPATH/DT_NEEDED` 与隔离环境（无源码树、空 `PATH`）纯 Python Lowering 冒烟校验；同时 [`_build_backend.py`](_build_backend.py) 保留极速 editable 安装，并阻止通用 `pip wheel .` / `python -m build` 误产出不含原生运行时的空壳纯 Python Wheel：

```bash
uv run --locked python scripts/build_wheel.py --verify
```

注意：`--verify` 负责**本机完整性与隔离运行验证**，不等价于 PyPI 跨发行版便携认证。正式发布 Linux PyPI Wheel 时，请在 `manylinux_2_28` 容器环境中构建本机标签 Wheel，再通过 `auditwheel repair` 审计依赖并签发 `manylinux` 标签（或先在发布构建中关闭 `LLVM_ENABLE_ZSTD=OFF` 消除 `libzstd.so.1` 依赖，并用 `--check-manylinux-deps` 预检）。
