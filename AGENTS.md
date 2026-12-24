# AGENTS.md — Hefra 多 Agent 开发与扩展规范

## 0. 设计原则与开发决策

开始架构设计、功能开发或代码评审前，先读 [Hefra Philosophy](docs/philosophy.md) 和 [Architecture and Engineering Principles](docs/architecture.md)。Hefra 的目标是让研究者只实现自己关心的创新部分，复用其余能力。

1. **L0 提供能力，L1 沉淀成果，L2 探索可能。**
2. **隔离的是工程修改范围，而不是研究能力。** 代码归属不取决于算法离硬件有多近。
3. **分离机制与策略。** 提供可复用的机制，不把默认算法固化为强制规则。
4. **研究者对自己的算法负责，框架对自身提供的能力负责。**
5. **区分执行契约与算法正确性。** 若风险仅是作者的算法算错，优先通过独立对拍发现，不把它变成编译限制。
6. **先有真实需求，后有公共抽象；先有实验验证，后有公共沉淀。**
7. **优先复用现有机制。** 新增接口或检查前，先考虑能否删除不必要的限制，避免重复验证和默认路径的额外开销。
8. **当 L2 无法完成某项研究时，先定位是否存在 L0 能力缺口。** 公共底座的改动另行委派，不混入局部实验。

这些原则指导工程决策，不改变下述文件修改权限、执行授权与验收要求。

**编写或评审 FHE 黑盒时**，先读 [黑盒作者契约](docs/black-box-author.md) 和 [Stage 2 绑定示例](docs/external-kernels.md)。`SyncHostFunction` 每个调用点只执行一次；借用设备 Buffer 时，作者负责内部传输和返回前同步，包括出错路径。契约不扩大下述写权限。

**反复编译或复测时**，先读[编译缓存临时操作规范](docs/compiler-cache-runbook.md)。缓存、独立批准的 `.s1` 与逐轮输出分开；不得以缓存命中替代校验或授权。

本仓库采用 **三层单向架构 + 自动发现构建**，支持多个 Agent 在不同分支/Workspace 并行优化 Benchmark，并定期串行沉淀（Hoist）公共优化。

```text
L0 基础设施层（由库设计 Agent 维护）  CMakeLists.txt  cmake/  include/  src/  python-core/  pyproject.toml
L1 公共优化沉淀层（Hoist 区）  extensions/<opt_name>/           -> hefra.ext.<opt_name>
L2 并列应用层（隔离区）        benchmarks/<bench_name>/         -> hefra.bench.<bench_name>
                              examples/<demo_name>/            -> hefra.example.<demo_name>
```

---

## 1. 角色与文件修改边界

按用户明确委派的任务确定角色。以下写权限和禁令按角色适用，不叠加：Benchmark Agent 与 Hoist Agent 不得自行把任务升级为库级改造；同一 Agent 只有在另获库级设计或维护委派后，才可按库设计 Agent 的权限行事。

### Benchmark Agent（并行优化期）
- **写权限**：**仅限**分配给自己的 `benchmarks/<bench_name>/` 目录。
- **禁止修改**：`CMakeLists.txt`、`cmake/`、`include/`、`src/`、`python-core/`、`extensions/`、`pyproject.toml`、`scripts/` 以及其他 `benchmarks/` 目录。
- **读权限**：全仓库可读。可以阅读 `extensions/` 复用公共优化，也可以参考其他 `benchmarks/` 的思路，必要时通过 `hefra --extra-ext benchmarks/<other> benchmarks/<own>/run.py` 做临时对比 Profile，确认有收益后再复制到自己的目录并按需特化（**不得**在提交的代码中保留对其他 `benchmarks/` 的运行时或构建期依赖）。
- **合并前门禁**：运行 `uv run --locked python scripts/check_merge_gate.py --role benchmark --target <bench_name> --base-ref <base> --run-benchmarks`。

### Hoist Agent（串行沉淀期）
- **写权限**：`extensions/`、`tests/` 及涉及切换引用的 `benchmarks/` 目录。
- **禁止修改**：`CMakeLists.txt`、`cmake/`、`include/`、`src/`、`python-core/`、`pyproject.toml`、`scripts/`（`extensions/` 自动发现，无需修改核心构建文件）。
- **准入与验收**：
  1. 优先提取被多个 Benchmark 借鉴或重复实现的优化；
  2. 用 MLIR `Pass::Option<T>` 保留不同 Benchmark 的差异化参数；
  3. 补充最小回归测试，并在删除原 Benchmark 私有副本前，对所有受影响的 Benchmark 验证正确性与性能无退化（性能基线比对由各 Benchmark 自身脚本或其基线记录负责）；
  4. `extensions/` 在 `python-core/layers.py` 中标记为 `packaged=True`（会随发布 Wheel 一起分发），沉淀代码不得引入 `pyproject.toml` 未声明的运行期依赖，也不得依赖仓库相对路径或 `benchmarks/`、`examples/` 下的文件；
  5. 执行合并门禁 `uv run --locked python scripts/check_merge_gate.py --role hoist --base-ref <base> --run-benchmarks`（内含 `--extensions hoisted --build-only` 验证全部 L1 扩展共存链接；凡改动 `extensions/` 时自动对全部 Benchmark 跑构建/正确性回归）。

### 库设计 Agent（Library Design Agent，库级设计与维护）
- **职责**：代表整个库演进公共架构、接口、配置契约、构建与发布链路。可在用户授予的任务范围内跨 L0/L1/L2 修改文件，包括核心源码、构建脚本、`pyproject.toml`、锁文件、测试、文档及本规范。
- **权限**：上面两类 Agent 的目录写入限制和 L0 修改禁令不适用于此角色；涉及共享底座的改动按维护任务单独推进，不混入局部 Benchmark 优化。
- **验收**：角色权限不豁免三层依赖方向、扩展卫生和 §5 的发布约束。新增运行期依赖须正式声明并同步锁文件；修改公共行为时同步规格与回归测试，按影响范围运行验证。触及构建或打包时执行 §5 的对应验证。

---

## 2. 扩展目录与局部声明规范

- 目录名 `<name>` 必须是合法的非关键字 Python/C++ 标识符（`[A-Za-z][A-Za-z0-9_]*`，使用下划线而非连字符）。
- 仅含简单 C++ Pass 时可零配置：直接把 `.cpp` 放入目录即可自动发现。
- 如需声明额外上游 MLIR target/dialect/pass、暴露 Python 子模块或记录来源，在目录根创建 `hefra_ext.py`：

```python
from hefra.extension_spec import ExtensionSpec

EXTENSION = ExtensionSpec(
    # sources=None 时自动发现本目录全部 *.cpp
    # mlir_targets=("MLIRArithDialect",),   # 需要额外上游 MLIR target 时本地声明，勿改公共文件
    # dialects=(...), passes=(...),         # 需要额外上游 DialectSpec / PassSpec 时本地声明
    derived_from="benchmarks/other_bench/Pass.cpp",  # 借鉴自其他 benchmark 时注明来源
)
```

---

## 3. C++ 扩展卫生规则（配套构建期硬门禁）

所有扩展的 `.cpp` 均经由构建期源码检查与 `nm` 符号隔离审计，违规会直接中断构建：

1. **统一注册入口**：每个含 C++ 源码的扩展目录必须且只能在一个 `.cpp` 中使用 `#include "hefra/Extension.h"` 的 `HEFRA_REGISTER_PASSES(registry)` 宏注册 Pass，**禁止**手写 `NB_MODULE` 或静态 `mlir::PassRegistration<...>`。
2. **严格符号命名空间隔离**：
   - 单文件内部辅助类、Pass 实现、辅助函数一律放入匿名命名空间 `namespace { ... }` 或声明为 `static`；
   - 跨 `.cpp` 共享的符号**必须**放入本扩展专属命名空间 `namespace HEFRA_EXT_NAMESPACE { ... }`（等价于 `hefra_ext::<ext|bench|example>::<name>`）；
   - 禁止在全局命名空间、核心 `hefra::` 或任意保留上游命名空间（`mlir`、`llvm`、`std` 等）中定义符号或重新打开这些命名空间（`using namespace mlir;` 允许，`namespace mlir { ... }` 禁止）。
3. **禁止全局命令行选项**：严禁使用 `llvm::cl::opt` / `cl::list` / `cl::bits` / `cl::alias` 或 `using namespace llvm::cl`，可调参数一律使用 MLIR `mlir::Pass::Option<T>`。
4. **弱符号与模板同样受隔离审计**：所有 `inline` 函数、类模板、辅助结构体也必须放入匿名命名空间或 `HEFRA_EXT_NAMESPACE`，`nm` 审计同时拦截泄露的强符号与弱符号。
5. **Pass 名称前缀**：
   - `extensions/<name>/` 默认要求前缀 `<name-with-hyphens>-`；
   - `benchmarks/<name>/` 默认要求前缀 `bench-<name-with-hyphens>-`；
   - `examples/<name>/` 默认要求前缀 `<name-with-hyphens>-`。
   - 注册时运行时会自动校验前缀与重名，冲突将抛出异常。
6. **头文件与文件边界私有化**：仅在自身目录内包含本地 `.h`（禁止 `..`、绝对路径、`#include_next` 或指向扩展目录外的符号链接）。

---

## 4. 来源标注与 Benchmark 纪律

- 从其他 Benchmark 复制或改写优化时，在 `.cpp` 文件头注明 `// Derived from: benchmarks/<other>/<file>` 及改动点，并在 `hefra_ext.py` 中填写 `derived_from`，便于后续 Hoist Agent 识别同源优化。
- 遵循 `benchmarks/README.md`：每次优化必须运行 `module.operation.verify()` 与输出正确性比对；构建、导入和 IR 解析不计入 Pass 执行耗时。

---

## 5. 扩展层注册与 PyPI / 库兼容红线（L0 & L1 公共层）

1. **单一扩展层注册表**：所有顶层自动发现目录统一在 `python-core/layers.py` 的 `LAYERS`（`LayerSpec`）中声明，通过动态子包查找器映射为 `hefra.<package>.*`；**禁止**在 `cmake/Components.cmake`、`extensions.cmake.j2`、`check_extension.py` 或静态壳子目录中再次硬编码目录名。顶层扩展层目录本身也不得是符号链接。
2. **运行期禁止假设源码树或构建工具存在**：对外运行期路径（`hefra.mlir`、`hefra.ext.*` 及 `hefra._native.loader.load_native()` 的安装态分支）不得读取 `CMakeLists.txt`、`deps.lock`、`.deps/`，也不得调用 `cmake` / `ninja` / `git`。安装态组件与扩展元数据统一来自构建期生成的 `_mlir/_bundle_manifest.json`（含 Python ABI 元数据）。`hefra._build` 及其模板仅用于源码构建，不打入预编译 Wheel；安装态路径不得导入它。
3. **区分 Public API 与 Internal API**：
   - **Public API（对外稳定）**：`hefra.__version__`、`hefra.mlir`（`ir`、`passmanager`、`rewrite`、`create_context`、`dialect_module`）、`hefra.ext.<name>`（含 C++ 源码的扩展提供 `register_passes()`，纯 Python 扩展直接导出其 Python 子模块）、`UnsupportedComponentError`、`UnsupportedExtensionError`。
   - **Internal API（不保证兼容）**：`hefra._build`、`hefra._native`、`hefra._mlir` 内部布局、`packaged=False` 的实验/基准/示例层。
4. **`packaged=True` 层必须完全自包含**：标记为 `packaged=True` 的层会通过 `--extensions packaged` 编入发布 Wheel，只能使用标准库与 `pyproject.toml` `[project].dependencies` 中声明的运行期依赖，禁止包含符号链接、引用 `packaged=False` 层或硬编码仓库路径；`ExtensionSpec.derived_from` 必须使用仓库相对 POSIX 路径。`packaged=False` 的本地实验、样例和工具可使用单独管理的开发依赖（例如 PyYAML），但发布代码不得隐式依赖它们。
5. **CMake 安装规则、许可证与无宿主机路径泄漏**：新增任何安装态所需产物都必须配置 `install(... COMPONENT HefraPythonModules)`，禁止在生成文件、`_bundle_manifest.json` 或安装后的 ELF `RPATH/RUNPATH` 中残留宿主机绝对路径或非 `$ORIGIN` 路径；Wheel 必须随包附带 LLVM/MLIR 与 nanobind 许可证声明；不要破坏 `_build_backend.py` 防止空壳纯 Python Wheel 的保护，也不要破坏 `MLIR_BINDINGS_PYTHON_NB_DOMAIN=hefra` / `MLIR_PYTHON_PACKAGE_PREFIX=hefra._mlir.` 隔离。改动 L0 构建或打包链路后，应运行 `tests/test_packaging.py` 与 `python scripts/build_wheel.py --verify` 回归校验（正式 Linux 发包前还须在 `manylinux_2_28` 容器中经 `auditwheel repair` 认证）。
