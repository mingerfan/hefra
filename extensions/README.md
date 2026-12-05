# 公共优化沉淀层（Extensions）

这里存放从 [`benchmarks/`](../benchmarks/) 中经多个工作负载验证有效后，通过串行 Hoist 流程沉淀下来的公共 C++ / Python 优化扩展。

- 本目录下的子目录 `extensions/<name>/` 在 [`python-core/layers.py`](../python-core/layers.py) 中标记为 `default_enabled=True, packaged=True`，会被构建系统**默认自动发现**并随发布 Wheel 一起分发，暴露为 Python 子模块 `hefra.ext.<name>`。
- 既支持零配置 C++ 扩展（放置使用 `#include "hefra/Extension.h"` 与 `HEFRA_REGISTER_PASSES(registry)` 的 `.cpp` 文件），也支持零配置纯 Python 扩展（直接放置公共 `*.py` 模块），或通过可选的 `hefra_ext.py`（`ExtensionSpec`）声明额外上游 MLIR targets、Dialect/Pass、来源标注等。
- 由于本层会随 PyPI Wheel 发布，运行期代码只能依赖标准库及 `pyproject.toml` `[project].dependencies` 中声明的包，不得依赖源码仓库相对路径或 `benchmarks/`、`examples/` 下的文件。
- 命名空间、符号隔离、兼容红线与 Hoist 流程约束见 [`AGENTS.md`](../AGENTS.md)。可使用 `uv run --locked hefra --extensions hoisted --build-only` 单独校验本层全部扩展的共存编译与链接。
