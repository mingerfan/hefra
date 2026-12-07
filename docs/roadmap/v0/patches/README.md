# v0 Patches（实施期增量修订）

本目录记录 v0 蓝图（`../*.md`）在落地过程中发现的**未覆盖情况、硬件适配与实施分期修订**。规则：

- 实现与蓝图冲突时，先在此新增/更新 patch，再改代码；patch 一经合入即与原文同等效力，后续 patch 可覆盖前序 patch。
- 每个 patch 写明：动机（触发的真实问题）、修订内容、影响的原文条款、验收方式。
- 不在此记录纯实现细节（那属于代码注释或 PR 描述）。

| Patch | 主题 | 状态 |
| :--- | :--- | :--- |
| [P00](./P00-implementation-staging.md) | 实施分期：v0-alpha 执行路径与 Benchmark 阶梯 B0–B4 | 生效 |
| [P01](./P01-v100-pcie-host-staged.md) | 4×V100（无 NVLink）拓扑：PCIe P2P / host-staged 集合通信后端 | 生效 |
| [P02](./P02-b3-staged-refresh.md) | B3 分段刷新 ResNet-20 的测试夹具边界 | 生效 |
| [P03](./P03-hardware-verification-report.md) | v0 真机验收与 B1–B3 实测报告（A800 + 3×V100） | 已实测 |
