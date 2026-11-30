# CSE 与混合 Pass 流水线

在 Hefra 仓库根目录运行：

```bash
uv run --locked hefra --dialects arith,func --passes cse examples/cse_demo/run.py
```

`input.mlir` 里的函数返回两条相同乘法的结果。示例用官方 `PassManager` 在同一个模块上依次执行：

1. 上游 `cse`：把两条仍在使用的 `arith.muli` 合并成一条。
2. 本目录自动发现的 C++ Pass `cse-demo-mark`：写入 `hefra.marked`。
3. `passes.py` 的 Python Pass：检查前两步的结果并写入 `demo.checked`。

预期输出 `arith.muli count: 2 -> 1`，模块上同时出现 `demo.checked` 和 `hefra.marked`。本示例不计时。

本目录不需要手写 CMake 文件或 nanobind 绑定代码：通过 `hefra examples/cse_demo/run.py` 启动时，构建系统会自动发现 `MarkModule.cpp`，在独立 Profile 中编译并校验符号隔离，再映射为子模块 `hefra.example.cse_demo`。脚本显式调用 `cse_demo.register_passes()` 后才将 `cse-demo-mark` 注册到全局 `PassRegistry`。默认构建不包含示例扩展。Python Pass 由 `PassManager.add()` 加入当前流水线，不全局注册；当前上游版本不支持克隆 Python Pass，本示例在顶层模块运行并关闭多线程。
