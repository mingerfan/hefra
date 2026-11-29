# Hefra

一个小型 **Python + C++ + MLIR** Demo。Hefra 使用团队维护的本地 LLVM/MLIR 源码（当前基线
23.1.6），不下载或更新上游源码。Python 管理组件、启动增量构建，并通过薄绑定调用 C++；
方言、IR 和 Pass 的实际逻辑仍然是 C++。

## 自动构建与运行

需要 C/C++17 编译器、CMake ≥ 3.25、Ninja、Python ≥ 3.12 及其开发头文件。先把团队的
LLVM checkout 放到 `hefra/llvm-project/`，或把 `HEFRA_LLVM_SOURCE` 指向同时包含 `llvm/`
和 `mlir/` 的源码树根目录。在 `hefra/` 中运行：

```bash
uv sync
uv run hefra                     # 增量构建，再运行 Python Demo
uv run hefra --native-demo       # 改为运行原生 C++ Demo
uv run hefra path/to/script.py   # 构建后运行指定脚本
uv run hefra --build-only        # 只构建，不运行
```

脚本可通过 `HEFRA_EXECUTABLE` 获取本次构建的原生可执行文件路径。直接调用 `uv run python`
不会在脚本启动前构建，但首次使用 `hefra` 的原生 API 会自动触发同样的构建检查。Ninja 在
没有改动时不重复编译，构建失败不启动程序或加载旧扩展。`HEFRA_JOBS` 可设置并行度（默认 2）。
切换 LLVM 源码树时，请先移走现有 `build/llvm`。

## 选择 MLIR 组件

在 [`python/hefra/components/`](python/hefra/components/) 中维护上游方言、Pass 的声明，内容只包括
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

### 生成代码的边界

[`cmake/Components.cmake`](cmake/Components.cmake) 在 **配置阶段**调用 `python -m hefra.generate`。
Jinja2 根据当前选择只生成三份文件到构建目录的 `generated/`，内容不变不重写：

- `components.cmake`：同一份上游 target 列表，用于增量构建 LLVM/MLIR 和链接 Hefra。
- `DialectRegistration.inc`：上游方言的类型引用及注册入口。
- `PassRegistration.inc`：上游 Pass 名称和工厂函数表，用于注册和准入检查。

生成物不包含 Python 绑定、IR 实现或 Pass 算法，也不提交到 Git。上游 LLVM/MLIR 的 TableGen
产物是另一条生成链，不受此变动影响。

## 手写代码组织

```text
include/hefra/                 # C++ 接口
src/
├── Bindings/NativeModule.cpp  # Python 绑定，不再单独嵌套 Python/ 目录
├── IR/                        # 上下文、解析、验证和文本输出
├── Dialect/Registration.cpp   # 调用生成的上游注册入口，亦可手写注册本地方言
├── Transforms/
│   ├── Passes.cpp             # 调用生成的表注册上游 Pass
│   └── PassPipeline.cpp       # 校验请求，执行 MLIR PassManager
└── Examples/HelloIR.cpp       # 构造最小 Hello World IR
```

新增 Hefra 自己的 Dialect 时，在 `src/Dialect/` 实现，并在手写的 `registerDialects()` 中额外
`registry.insert<YourDialect>()`；对应源文件或 target 加到 CMake。上游注册生成器不负责实现或
生成本地方言。`hefraCompiler` 不包含 Python 头文件；原生 Demo 和 Python 扩展都链接它。

## 手动构建与测试

已有 `build/llvm` 时，可用以下命令显式配置、构建和测试。可在配置时传入
`-DHEFRA_DIALECTS=arith,func -DHEFRA_PASSES=cse`，选择规则与启动器一致；空值恢复全选。

```bash
uv sync
uv run cmake --preset release -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake -DLLVM_BUILD_DIR=build/llvm -DHEFRA_BUILD_DIR=build/release -DJOBS=2 -P cmake/BuildMLIR.cmake
cmake --build --preset release
ctest --preset release
uv run python -m unittest discover -s tests
# 在默认（全选）构建后同时检查真实 Python 扩展：
HEFRA_TEST_NATIVE=1 uv run python -m unittest discover -s tests
```

如果还没配置上游，推荐先用 `uv run hefra --build-only`，它会配置本地源码并构建所需 targets。
默认 `release` preset 从 `build/llvm` 寻找 LLVM/MLIR CMake 包；使用其他构建目录时可覆盖
`LLVM_DIR` 和 `MLIR_DIR`。clangd 默认使用 `build/release/compile_commands.json` 和
`build/llvm/compile_commands.json`。
