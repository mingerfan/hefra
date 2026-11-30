# AGENTS.md — Hefra 多 Agent 开发与扩展规范

本仓库采用 **三层单向架构 + 自动发现构建**，支持多个 Agent 在不同分支/Workspace 并行优化 Benchmark，并定期串行沉淀（Hoist）公共优化。

```text
L0 基础设施层（只读底座）      CMakeLists.txt  cmake/  include/  src/  python-core/  pyproject.toml
L1 公共优化沉淀层（Hoist 区）  extensions/<opt_name>/           -> hefra.ext.<opt_name>
L2 并列应用层（隔离区）        benchmarks/<bench_name>/         -> hefra.bench.<bench_name>
                              examples/<demo_name>/            -> hefra.example.<demo_name>
```

---

## 1. 角色与文件修改边界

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
  4. 执行合并门禁 `uv run --locked python scripts/check_merge_gate.py --role hoist --base-ref <base> --run-benchmarks`（内含 `--extensions hoisted --build-only` 验证全部 L1 扩展共存链接；凡改动 `extensions/` 时自动对全部 Benchmark 跑构建/正确性回归）。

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
