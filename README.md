# Hefra

一个小型 **Python + C++ + MLIR** Demo。固定使用稳定版 **LLVM/MLIR 23.1.6**，
由 Python 在运行前调用 CMake/Ninja，确保使用当前本地源码构建的组件。

不实现 MLIR 依赖管理器：Python 描述模块只记录允许的组件、上游 target 和注册入口。
Jinja2 统一生成 CMake 输入和 C++ 注册代码，传递依赖、头文件依赖及增量编译全部交给
上游 CMake/Ninja。`pyproject.toml` 管理 Python 包、Jinja2 依赖和 `hefra` 命令入口。

## 环境

- Linux、C/C++17 编译器（GCC 或 Clang）
- CMake >= 3.25、Ninja
- Python >= 3.12 及开发头文件，例如 Debian/Ubuntu 的 `python3-dev`
- 推荐使用 uv 管理开发环境；也支持 `python3 -m pip install -e .`
- 首次安装 Python 依赖、下载 LLVM/MLIR 源码需要网络

## Neovim / clangd

项目的 [`.clangd`](.clangd) 将 C++ 语言服务器指向 CMake 的真实编译数据库：

- 本项目源码：`build/release/compile_commands.json`。
- `.deps/` 下的 LLVM/MLIR 源码及生成头文件：`.deps/llvm-build/compile_commands.json`。

首次使用先执行 `uv sync`、`uv run hefra --build-only`，生成编译数据库及 `Components.h` 等头文件。
不要手动补一套 `-I` 路径，也不要把缺失头文件的诊断整体关闭。如果已有构建，但编辑器仍显示
`Python.h` / MLIR 头文件找不到、`mlir` / `PyObject` 未定义，重启语言服务器：
Neovim 0.12+ 使用 `:lsp restart clangd`；旧版 nvim-lspconfig 使用 `:LspRestart clangd`。
无需删除构建目录或重编整个 LLVM。

## 一条命令运行

在 `hefra/` 目录中：

```bash
uv sync
uv run hefra
```

`uv sync` 以 editable 方式安装 Python 包和 Jinja2，不编译 LLVM/MLIR。
`uv run hefra` 才进行运行前的原生构建检查。默认运行 `examples/hello.py`，无需手动调用 CMake：

```bash
uv run hefra examples/hello.py
uv run hefra --build-only
uv run python -m hefra
```

也支持普通虚拟环境：

```bash
python3 -m pip install -e .
hefra
```

兼容原有源码入口：`uv run python run.py`。如果使用未安装依赖的系统 Python，
请先安装项目，避免在原生构建阶段才发现缺少 Jinja2。

启动器始终先构建检查，再加载原生扩展、运行用户程序。所有构建状态提示使用英文，
CMake/Ninja 输出实时转发，不等到编译结束才一起显示：

```text
[hefra] Checking local MLIR sources before loading native code...
[hefra] [1/4] Configuring LLVM/MLIR...
[hefra] [2/4] Building MLIR components (incremental)...
[build 12/80 |  15%] Building CXX object ...
[hefra] [3/4] Configuring the Python extension...
[hefra] [4/4] Building the Python extension (incremental)...
[hefra] Build checks passed. Native MLIR is ready.
[hefra] Running hello.py...
```

没有变化时仍检查两个构建树，但不执行编译或链接，并显示：

```text
ninja: no work to do.
[hefra] No compilation needed.
```

编译错误会保留工具的原始诊断，启动器返回非零状态，并显示
`Program was not started.`。不会因为旧 `.so` 仍存在而回退运行旧产物。

## Demo 做了什么

Demo 使用真实的 `arith`、`func` 方言和两个真实 MLIR Pass：

- `canonicalize` 将 `20 + 22` 折叠为 `arith.constant 42`。
- `cse` 将两个相同的 `arith.muli` 合并为一个。

```python
from hefra.dialects import arith, func
from hefra import run_passes

print(arith.name, func.name)
optimized_ir = run_passes(ir_text, ["canonicalize", "cse"])
```

`hefra.dialects` 是带准入检查的轻量入口，不是整套上游 ODS Python bindings。
当前 IR 通过文本交给真实 MLIR 解析、验证和执行 Pass，不模拟优化结果，也不改写系统的
`mlir` 包或全局 Python import 行为。

也可以直接使用源包；第一次受支持的 API 调用会自动完成同样的构建检查：

```bash
uv run python examples/hello.py
uv run python -c 'from hefra import build_hello_ir; print(build_hello_ir())'
```

## 组件准入与构建粒度

组件的唯一维护来源是 [`python/hefra/components/`](python/hefra/components/) 下的 Python 模块：

```text
components/
├── core.py          # CoreSpec：直接使用的核心 targets
├── arith.py         # DialectSpec
├── func.py          # DialectSpec
└── transforms.py    # PassSpec：canonicalize、cse
```

每个公开模块导出 `COMPONENTS` 元组或列表，例如：

```python
from hefra.component_spec import DialectSpec

COMPONENTS = (
    DialectSpec(
        name="arith",
        target="MLIRArithDialect",
        header="mlir/Dialect/Arith/IR/Arith.h",
        cpp_type="mlir::arith::ArithDialect",
    ),
)
```

新增 `.py` 文件会被自动发现，不需要修改模块导入清单。重复名称、缺失 `COMPONENTS`、
非法 target/头文件/C++ 符号会主动报错。描述文件是可信的 Python 源码，不是沙箱：
只声明数据，不导入原生扩展、不触发构建或执行其他有副作用的操作。

当前允许的组件：

| 允许的能力 | 直接请求的上游 target |
| --- | --- |
| 核心 IR、解析器、PassManager | `MLIRIR`、`MLIRParser`、`MLIRPass` |
| `arith` | `MLIRArithDialect` |
| `func` | `MLIRFuncDialect` |
| `canonicalize`、`cse` | 共享 `MLIRTransforms` |

同一个 target 只请求一次。其传递依赖由上游处理，不写入我们的清单。
`builtin` 由 MLIR Context 自带，不需要单独请求。

首版在运行前准备**清单中全部允许的少量组件**，而不是等运行到任意位置再增编并覆盖
已加载的 `.so`。这避免了静态链接库无法热加载的问题；不等于构建整个 MLIR。

不支持的请求在入口立即拒绝，不会运行对应 Pass：

```python
from hefra.dialects import gpu  # UnsupportedComponentError
run_passes(ir_text, ["symbol-dce"])  # UnsupportedComponentError
```

- 方言导入和 Pass 请求都由 Python 检查清单。
- Pass 请求是名字列表，不接受绕过检查的任意流水线文本。
- 原生层再次检查 Pass 名称；IR 解析器拒绝未注册方言，不开启 unregistered dialects。
- 不调用 `registerAllDialects()` 或 `registerAllPasses()`。
- 未知请求在发生时拒绝；任意运行中动态导入无法在程序第一行之前全部预知。

## Python 描述、Jinja2 与构建的一致性

Python 收集一份组件快照，两份固定模板渲染出两类产物：

```text
components/*.py
    ↓ 同一份数据
Jinja2 + StrictUndefined
    ├── build/release/generated/components.cmake
    └── build/release/generated/Components.h
```

模板位于 [`python/hefra/templates/`](python/hefra/templates/)，不在 Python 中拼接 CMake/C++
代码，也不通过 `-D` 传递另一份组件列表。CMake 配置时调用同一个 Python 生成器，再 include
生成的 `.cmake` 文件；描述和模板的新增、修改、删除由标准 CMake 机制触发重新配置。

生成文件不进入 Git。内容不变就不重写，避免更新时间戳造成无意义重编；模板缺少变量时
`StrictUndefined` 立即报错。可以只生成文件，不编译：

```bash
uv run python -m hefra.generate --output-dir build/release/generated
```

- 无效 target：上游构建或 CMake 配置失败。
- 无效头文件、类型、Pass 工厂：编译失败。
- 声明名字与实际方言 namespace / Pass argument 不匹配：原生初始化失败。
- 扩展内嵌的快照与当前 Python 描述不一致：不发布扩展缓存，并拒绝运行用户程序。
  该检查在扩展初始化后进行，不保证初始化副作用尚未发生。
- 构建失败：不启动用户程序。

原生扩展从编译时嵌入的值直接构造 Python 字典 `component_snapshot`，运行时按字典内容
比较，不进行 JSON 序列化或反序列化。`llvm-version.json` 仅固定 LLVM 下载版本和源码
SHA-256，与组件描述无关。

原生扩展只在首次使用前加载；同一进程后续调用不重复构建。不支持在已加载 MLIR 的
进程中修改清单、热重载扩展或自动更新源码；修改后请启动新进程。

## 修改 MLIR 源码

默认源码在 `.deps/llvm-project-23.1.6.src/`，脚本复用已有源码，绝不自动重置或覆盖它。
修改已有构建图中的 `.cpp`、`.h` 或 CMake 规则后，再运行 `uv run hefra` 即会增量构建。
“最新”指当前本地源码，不代表自动下载上游新版本。

长期开发推荐使用自己的 Git checkout / fork：

```bash
# 初次切换源码树时只清理构建产物，不删除源码。
rm -rf .deps/llvm-build build/release

HEFRA_LLVM_SOURCE=/absolute/path/to/llvm-project uv run hefra
```

`HEFRA_LLVM_SOURCE` 指向同时包含 `llvm/`、`mlir/` 等目录的仓库根目录。不存在时直接报错，
不会偷偷下载替代源码。支持本地未提交修改。LLVM 与 MLIR 必须来自匹配的 23.1.6 源码配置。

如果新增上游 `.cpp`，仍需将它纳入上游 CMake 构建规则；Python 不猜测新文件归属。
修改组件注册入口时，更新对应 Python 描述中的 `header`、`cpp_type` 或 `factory` 即可。
内置组件的实际 source/target 仍由上游 CMake 定义，不需要在描述中复制传递依赖关系。

并行度默认 2，可调整：

```bash
HEFRA_JOBS=4 uv run hefra
```

构建阶段有文件锁，防止两个构建器同时写同一构建树。不支持一边修改、重建原生扩展，
一边让另一个进程长期使用同一份扩展；需要此类工作流时应使用独立工作树/构建目录。

## 测试

```bash
# 不触发真实构建的标准库单元测试
uv run python -m unittest discover -s tests -v

# 首次运行完成后，同时检查真实原生扩展与优化结果
HEFRA_TEST_NATIVE=1 uv run python -m unittest discover -s tests -v
# 或：
ctest --preset release
```

已实际验证：修改上游 `ArithDialect.cpp` 会触发重编及扩展重链；在该文件中注入编译错误时，
即使旧扩展存在也会阻止 Demo 启动。验证后源码已恢复。无改动运行不会编译或链接。

`pyproject.toml` 使用 Hatchling 构建 Python 包，版本取自 `hefra.__version__`，`uv.lock` 固定
Python 依赖。描述模块和 Jinja2 模板均包含在 Python 包中。

当前原生构建工作流要求 editable 源码 checkout；支持 `uv sync` / `pip install -e .`。
`uv build` 可以生成 Python 包，但它不是包含 LLVM/MLIR 的独立二进制 wheel，脱离源码树运行时
会明确报错，不会在虚拟环境内创建一套错误的构建目录。不要直接加载私有 `_native` 绕过检查。

## 控制体积与清理

- `MinSizeRel`、`-g0`，链接时剥离调试信息；关闭 LTO。
- 启用函数/数据分段和链接垃圾回收。
- 只构建清单所列 targets 及其传递依赖，不构建 `all`、`mlir-opt`、全量 Python bindings
  或单体 `libMLIR.so`。
- 不复制完整安装 SDK，不安装 aggregate objects。
- 首次下载校验 SHA-256，解压后删除压缩包；跳过无关子项目、测试、示例和基准源码。
- `.deps/`、`build/`、`install/` 和二进制文件不进入 Git。

```bash
du -sh .deps/* build/release

# 仅清理项目产物
rm -rf build

# 清理依赖构建产物，保留修改过的 MLIR 源码
rm -rf .deps/llvm-build build
```

不要随意删除 `.deps/`：默认可编辑源码也位于其中。删除整个目录前，请先保存自己的源码修改。
