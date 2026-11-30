# Hefra

一个小型 **Python + C++ + MLIR** Demo。LLVM/MLIR 由 [`deps.lock`](deps.lock) 固定为
23.1.6，初始化时下载源码，日常运行只走本地增量构建。Python 管理组件选择和程序启动；
方言、IR 和 Pass 的实际逻辑仍是 C++。

## 自动构建与运行

需要 C/C++17 编译器、CMake ≥ 3.25、Ninja、Python ≥ 3.12 及其开发头文件，以及 uv。
在 `hefra/` 中运行：

```bash
uv sync --locked
uv run --locked ./scripts/init                  # 首次使用或依赖变化时
uv run --locked hefra                           # 检查初始化凭据，增量构建并运行
```

也可以直接运行 `uv run --locked hefra`；Hefra 会在调用 CMake 前做同样的检查。其他用法：

```bash
uv run --locked hefra --native-demo       # 运行原生 C++ Demo
uv run --locked hefra path/to/script.py   # 构建后运行指定脚本
uv run --locked hefra --build-only        # 只构建，不运行
```

脚本可通过 `HEFRA_EXECUTABLE` 获取本次构建的原生可执行文件路径。直接调用 `uv run python`
不会在脚本启动前构建，但首次使用 `hefra` 的原生 API 会自动触发同样的构建检查。Ninja 在
没有改动时不重复编译，构建失败不启动程序或加载旧扩展。`HEFRA_JOBS` 可设置并行度（默认 2）。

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

## 选择 MLIR 组件

在 [`python-core/components/`](python-core/components/) 中维护上游方言、Pass 的声明，内容只包括
名称、上游 CMake target、头文件以及 C++ 类型或工厂函数。新增符合规范的描述模块会被自动发现；
不需要在 C++ 中再维护一份上游注册名单。默认启用全部已声明项，也可以按次选择：

```bash
uv run hefra --dialects arith,func --passes cse examples/hello.py
uv run hefra --dialects none --passes none --build-only
```

省略选项表示该类别全选；`none` 表示不选。未知名称在启动构建前被拒绝。默认产物在
`build/release/`，显式选择的构建放在 `build/profiles/`，共用 `build/llvm` 的增量构建缓存。
组件开关控制 Hefra 的**直接依赖和注册**，不重写上游库的内部构建粒度。例如 `canonicalize`
和 `cse` 共用 `MLIRTransforms`，只选 `cse` 时仍会构建该 target，但不会注册 `canonicalize`。
官方核心绑定还需要少量固定的基础库（如 `MLIRCAPIFunc` 和 `MLIRTransformUtils`），但链接到的
库不等于开启的方言或 Pass：不选 `func` 时不会注册它，也不会打包它的 Python 方言包装。

## 使用官方 MLIR Python API

从 `hefra.mlir` 导入官方 `ir` 和 `passmanager`。它们来自同一个受当前组件配置控制的构建包，
不使用环境中其它独立安装的 `mlir`，也不要在两套运行时之间交换原生对象。`create_context()`
为 Context 附加所选方言；同一 Python 进程只加载一个组件配置。解析、打印和执行 Pass 直接使用
官方 API。需要官方方言构造器时，可以调用
`hefra.mlir.dialect_module("arith").ConstantOp`。

```python
from hefra.mlir import create_context, ir, passmanager

with create_context():
    module = ir.Module.parse("module {}")
    passmanager.PassManager.parse("builtin.module(cse)").run(module.operation)
    print(module)
```

这段代码需要启用 `cse`（默认启用）。`_mlir` 和 `_hefraRegistration` 都依赖同一个
`libHefraPythonCAPI`，因此共享注册表。只打包官方核心和所选方言的包装，不构建或加载上游
`RegisterEverything`。这不影响独立进程中的 C++ CLI。

### 生成代码的边界

[`cmake/Components.cmake`](cmake/Components.cmake) 在 **配置阶段**调用 `python -m hefra.generate`。
Jinja2 根据当前选择只生成三份文件到构建目录的 `generated/`，内容不变不重写：

- `components.cmake`：同一份上游 target 列表，用于增量构建 LLVM/MLIR 和链接 Hefra。
- `DialectRegistration.inc`：上游方言的类型引用及注册入口。
- `PassRegistration.inc`：上游 Pass 名称和工厂函数表，用于注册和准入检查。

生成物不包含 Python 绑定、IR 实现或 Pass 算法，也不提交到 Git。上游 LLVM/MLIR 的 TableGen
产物是另一条生成链，不受此变动影响。

## 示例与 Benchmarks

[`examples/cse_demo/`](examples/cse_demo/README.md) 展示如何把上游 `cse`、案例专用 C++ Pass
`hefra-mark` 和案例本地 Python Pass 放进同一条流水线：

```bash
uv run --locked hefra --example-passes --dialects arith,func --passes cse examples/cse_demo/run.py
```

C++ 示例 Pass 默认不构建、不注册；`--example-passes` 使用独立构建配置，脚本仍须显式注册。
Python Pass 只加入当前 `PassManager`。这个示例验证两条 `arith.muli` 合并成一条，但不计时。
[`benchmarks/`](benchmarks/README.md) 留给可重复、可比较的测量；自动回归检查放在 `tests/`。

## 手写代码组织

源码在 `python-core/`，安装后仍通过 `import hefra` 使用。CMake 生成组件注册代码时也使用该项目的 editable 安装，所以手动配置前应先 `uv sync --locked`。

```text
python-core/                   # 构建、组件配置、官方 MLIR 入口；导入名为 hefra
examples/                      # 功能展示、示例 Pass 和说明
benchmarks/                    # 正式测量用例
include/hefra/                 # C++ 接口
src/
├── Bindings/                  # 只提供方言和 Pass 注册桥接
├── IR/                        # 上下文、解析、验证和文本输出
├── Dialect/Registration.cpp   # 调用生成的上游注册入口，亦可注册本地方言
└── Transforms/
    ├── Passes.cpp             # 调用生成的表注册上游 Pass
    └── PassPipeline.cpp       # C++ 流水线入口
```

新增 Hefra 自己的 Dialect 时，在 `src/Dialect/` 实现，并在手写的 `registerDialects()` 中额外
`registry.insert<YourDialect>()`；对应源文件或 target 加到 CMake。上游注册生成器不负责实现或
生成本地方言。`hefraCompiler` 不包含 Python 头文件，由原生 Demo 和 Python 共享运行时使用；
Python 注册扩展只链接共享运行时，不单独链接 C++ 核心或静态 MLIR。

## 手动构建与测试

已运行 `./scripts/init` 时，可用以下命令显式配置、构建和测试。可在配置时传入
`-DHEFRA_DIALECTS=arith,func -DHEFRA_PASSES=cse`，选择规则与启动器一致；空值恢复全选。

```bash
./scripts/init --check
uv sync --locked
uv run --locked cmake --preset release -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake -DLLVM_BUILD_DIR=build/llvm -DHEFRA_BUILD_DIR=build/release -DJOBS=2 -P cmake/BuildMLIR.cmake
cmake --build --preset release
ctest --preset release
uv run python -m unittest discover -s tests
# 在默认（全选）构建后同时检查真实 Python 扩展：
HEFRA_TEST_NATIVE=1 uv run python -m unittest discover -s tests
```

还可以从独立进程验证两个精简配置：

```bash
uv run --locked hefra --passes cse tests/check_mlir_profile.py
uv run --locked hefra --dialects none --passes none tests/check_mlir_profile.py
```

如果还没配置上游，请先运行 `uv run --locked ./scripts/init`。默认 `release` preset 从 `build/llvm`
寻找 LLVM/MLIR CMake 包；手动调用 CMake 使用其他构建目录时可覆盖
`LLVM_DIR` 和 `MLIR_DIR`。clangd 默认使用 `build/release/compile_commands.json` 和
`build/llvm/compile_commands.json`。
