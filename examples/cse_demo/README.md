# CSE 与混合 Pass 流水线

在 Hefra 仓库根目录运行：

```bash
uv run --locked hefra --example-passes --dialects arith,func --passes cse examples/cse_demo/run.py
```

`input.mlir` 里的函数返回两条相同乘法的结果。示例用官方 `PassManager` 在同一个模块上依次执行：

1. 上游 `cse`：把两条仍在使用的 `arith.muli` 合并成一条。
2. 本目录的 C++ Pass `hefra-mark`：写入 `hefra.marked`。
3. `passes.py` 的 Python Pass：检查前两步的结果并写入 `demo.checked`。

预期输出 `arith.muli count: 2 -> 1`，模块上同时出现 `demo.checked` 和 `hefra.marked`。本示例不计时。

`--example-passes` 在独立构建配置中编译本示例的 C++ Pass 和小型注册扩展。扩展与官方绑定共用 Hefra 的 MLIR 运行时，且只在脚本显式调用 `register_passes()` 时注册 `hefra-mark`。默认构建不包含它。Python Pass 由 `PassManager.add()` 加入当前流水线，不全局注册；当前上游版本不支持克隆 Python Pass，本示例在顶层模块运行并关闭多线程。
