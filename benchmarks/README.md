# Benchmarks

这里留给可重复运行、能横向比较的工作负载，同时也是多 Agent 并行探索编译优化的隔离实验层（与 [`examples/`](../examples/) 并列）。

- 每个 benchmark 放在独立子目录 `benchmarks/<name>/`（目录名使用合法 Python/C++ 标识符，用下划线分隔）。
- 通过 `uv run --locked hefra benchmarks/<name>/run.py` 启动时，构建系统会自动发现并仅在独立 Profile 中编译本目录的 C++ 扩展（无需修改 `CMakeLists.txt` 或传 `-D` 开关），并映射为 `hefra.bench.<name>`。
- 需要临时试跑其他 benchmark 的优化做对比 Profile 时，可附加 `--extra-ext benchmarks/<other>`。
- 采集 Runtime 时间线：`uv run --locked hefra profile benchmarks/<name> --backend cpu --small`（B1–B3）。也可传完整脚本路径；CUDA 用原 `--backend cuda --target ...`。B3 默认采集每个样本各段预热后的实际调用，`profile --segment stage2a ...` 只录选中段，不跳过其他段的计算。结果在 `build/profiler/benchmarks/<name>/`；编译 Pass 或 `plain` 模拟不含 Runtime 调用。详见 [Profiler 指南](../docs/runtime-profiler.md)。
- 新增 benchmark 时，将输入或输入生成器、运行脚本和基线配置放在自己的子目录，注明正确性检查、输入规模、线程数、重复次数和测量范围。若测量 Pass 耗时，不要把构建、导入或 IR 解析混入计时。多 Agent 隔离与 Hoist 规范见 [`AGENTS.md`](../AGENTS.md)。
