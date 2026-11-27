# Hefra

一个小型 **Python + C++ + MLIR** Demo。固定使用稳定版 **LLVM/MLIR 23.1.6**，
由 Python 在运行前调用 CMake/Ninja，确保使用当前本地源码构建的组件。

不实现 MLIR 依赖管理器：内部清单只记录允许的组件、上游 target 和注册入口，
传递依赖、头文件依赖及增量编译全部交给上游 CMake/Ninja。

## 环境

- Linux、C/C++17 编译器（GCC 或 Clang）
- CMake >= 3.25、Ninja
- Python >= 3.12 及开发头文件，例如 Debian/Ubuntu 的 `python3-dev`
- 首次下载源码需要网络

## 一条命令运行

在 `hefra/` 目录中：

```bash
python3 run.py
```

不需要先手动运行 CMake。默认运行 `examples/hello.py`；也可以指定自己的程序：

```bash
python3 run.py examples/hello.py
python3 run.py --build-only
```

等价的 Python 模块入口：

```bash
PYTHONPATH="$PWD/python" python3 -m hefra
```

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
PYTHONPATH="$PWD/python" python3 examples/hello.py
PYTHONPATH="$PWD/python" python3 -c \
  'from hefra import build_hello_ir; print(build_hello_ir())'
```

## 组件准入与构建粒度

唯一的内部入口清单是 [`python/hefra/components.json`](python/hefra/components.json)：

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

## 清单、CMake 与注册代码的一致性

CMake 读取同一个 JSON，自动生成链接列表和一小段原生注册代码；不需要另外手写一份
组件开关或依赖列表。

- 无效 target：上游构建或 CMake 配置失败。
- 无效头文件、类型、Pass 工厂：编译失败。
- 声明名字与实际方言 namespace / Pass argument 不匹配：原生初始化失败。
- 扩展内嵌的清单与当前 JSON 不一致：不发布扩展缓存，并拒绝运行用户程序。
  该检查在扩展初始化后进行，不保证初始化副作用尚未发生。
- 构建失败：不启动用户程序。

原生扩展只在首次使用前加载；同一进程后续调用不重复构建。不支持在已加载 MLIR 的
进程中修改清单、热重载扩展或自动更新源码；修改后请启动新进程。

## 修改 MLIR 源码

默认源码在 `.deps/llvm-project-23.1.6.src/`，脚本复用已有源码，绝不自动重置或覆盖它。
修改已有构建图中的 `.cpp`、`.h` 或 CMake 规则后，再运行 `python3 run.py` 即会增量构建。
“最新”指当前本地源码，不代表自动下载上游新版本。

长期开发推荐使用自己的 Git checkout / fork：

```bash
# 初次切换源码树时只清理构建产物，不删除源码。
rm -rf .deps/llvm-build build/release

HEFRA_LLVM_SOURCE=/absolute/path/to/llvm-project python3 run.py
```

`HEFRA_LLVM_SOURCE` 指向同时包含 `llvm/`、`mlir/` 等目录的仓库根目录。不存在时直接报错，
不会偷偷下载替代源码。支持本地未提交修改。LLVM 与 MLIR 必须来自匹配的 23.1.6 源码配置。

如果新增上游 `.cpp`，仍需将它纳入上游 CMake 构建规则；Python 不猜测新文件归属。
修改组件注册入口时，更新 JSON 中对应的 header/type/factory 即可。

并行度默认 2，可调整：

```bash
HEFRA_JOBS=4 python3 run.py
```

构建阶段有文件锁，防止两个构建器同时写同一构建树。不支持一边修改、重建原生扩展，
一边让另一个进程长期使用同一份扩展；需要此类工作流时应使用独立工作树/构建目录。

## 测试

```bash
# 不触发真实构建的标准库单元测试
PYTHONPATH="$PWD/python" python3 -m unittest discover -s tests -v

# 首次运行完成后，同时检查真实原生扩展与优化结果
HEFRA_TEST_NATIVE=1 PYTHONPATH="$PWD/python" python3 -m unittest discover -s tests -v
# 或：
ctest --preset release
```

已实际验证：修改上游 `ArithDialect.cpp` 会触发重编及扩展重链；在该文件中注入编译错误时，
即使旧扩展存在也会阻止 Demo 启动。验证后源码已恢复。无改动运行不会编译或链接。

当前是源码开发模板，不提供 wheel / `pip install`，也不使用旧的构建树 Python 包或安装目录
作为受支持入口。请从 `run.py` 或源包启动，勿直接加载私有 `_native` 绕过构建检查。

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
