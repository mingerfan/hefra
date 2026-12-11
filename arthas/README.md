# Arthas

Arthas 接入 Hefra 的独立层，在 [`python-core/layers.py`](../python-core/layers.py) 中注册为
`LayerSpec(directory="arthas", package="arthas", ...)`。与 `benchmarks/`、`examples/` 并列，但互不依赖。

## 隔离方式

- **默认不参与构建**（`default_enabled=False`）：默认构建、`--extensions hoisted` 与 `--extensions packaged`
  都不包含本目录，也不监听本目录的变化。只有运行本目录下的脚本，或显式传入 `--extensions all` /
  `--extra-ext arthas/<name>` 时才会编译。
- **不进发布包**（`packaged=False`）：不随 Wheel 分发，也未加入 `MANIFEST.in`。
- **独立命名空间**：子目录 `arthas/<name>/` 映射为 `hefra.arthas.<name>`；C++ Pass 名必须以
  `arthas-<name-with-hyphens>-` 开头，宿主函数前缀为 `arthas_<name>_`，不会与其他层重名。
- **合并门禁**：benchmark 与 hoist 角色都不允许修改本目录；`--role arthas --target <name>` 只允许改
  `arthas/<name>/`（不含 `plan_server/`），有 C++ 源码时再按 `--extra-ext arthas/<name>` 构建一次。
- **插槽**：哪些地方可写、经什么挂接点进入 hefra、要过哪些门禁，见 hefra 发布的 `hefra.slots`
  （`python-core/slots.py`）和 [`docs/planner-hooks.md`](../docs/planner-hooks.md)。Arthas 经
  [`plan_server`](plan_server/README.md) 的代码工具写插槽，不直接改本目录以外的文件。

## 用法

每个接入点放在独立子目录 `arthas/<name>/`（`<name>` 为合法的 Python/C++ 标识符，用下划线分隔），
C++ 扩展规则与 [`AGENTS.md`](../AGENTS.md) 第 2、3 节相同。

```bash
uv run --locked hefra arthas/<name>/run.py      # 在独立 Profile 中编译本目录扩展并运行
```

本层的 `auto_expose_py=False`：只含 `.py` 的子目录不会被当作扩展。需要导出成 `hefra.arthas.<name>`
子模块的 Python 文件，要在 `hefra_ext.py` 的 `ExtensionSpec(python_sources=...)` 中显式声明。
