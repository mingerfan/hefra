# 编译加速：实测与评审

**[E1 / E4 整网结果与复测命令](e1_e4/README.md)** · [机器可读数据](e1_e4/results.json)。J16，同机基线 269.736 s；一次性编译 214.601 s，首次填充跨轮缓存 223.903 s。固定上游、完整发布的热轮中位数 56.628 s（三次），不能当作从源图冷编译。真卡验证的 CUDA Graph 限制见报告。

## 历史记录

以下为 E1/E4 实施前的独立测量，按时间排列；评审中的秒数预算不是实测。主口径为 `N=65536`、ResNet-20 D3 的 Stage 1 编译 + 单 SM80 编译（含独立校验和参数发布）。不计额外夹具重载、供钥、GPU 推理或构建工具链。各版探针、缓存和并发不同，不能将跨版差值直接归因给单项改动。

| 版本 | 内容 | 记录 |
|---|---|---|
| `c7c2c0b` | P0 分段剖析，明确编码、I/O 和验证成本 | [报告](p0_profile/p0_profile_report.md) · [数据](p0_profile/p0_profile_report.json) |
| `790ab25` | C1/C2/C3/S2 与多线程，J16 374.543 s | [报告](compiler_bench/compile_speedup_report.md) · [数据](compiler_bench/compile_speedup_report.json) |
| `bf5e84e` | SIMD、Pack 与去重复哈希，J8 288.167 s、J16 273.215 s | [报告](compiler_bench_v2/compile_v2_report.md) · [数据](compiler_bench_v2/compile_v2_report.json) |
| `bf5e84e` | 冷编译 E1、重复编译 E4 的优先级与边界；E2/E3 暂缓 | [评审](e1_e4_review/review_e1_e4.md) |

归档自本地实验目录，保留三套 JSON 和评审引用的四个分段记录。主机用户目录、GPU UUID 已替换为占位符，评审中的两条临时任务链接改为实际提交号。原始测量值、产物摘要与历史结论不变。早期设计见[改写计划](../compiler-cpp-rewrite-plan.md)和[性能备忘](../compiler-performance-backlog.md)。
