# v0 Patches（实施期增量修订）

本目录记录 v0 蓝图（`../*.md`）在落地过程中发现的**未覆盖情况、硬件适配与明确范围裁决**。规则：

- 实现与蓝图冲突时，先在此新增/更新 patch，再改代码；已过时的过渡 patch 必须删除，不留误导性旧假设；
- 每个 patch 写明：动机、修订内容、影响的原文条款、验收方式；
- 绝不用 patch 放行架构核心红线（单一真实 MLIR IR、进程唯一 `HefraHostFnRegistry`、自描述 HVM1 `.hefra`、Dispatch ABI 校验）。

| Patch | 主题 | 状态 |
| :--- | :--- | :--- |
| [P01](./P01-v100-pcie-host-staged.md) | 4×V100（无 NVLink/无 NCCL）拓扑：PCIe P2P / host-staged 集合通信后端与 NCCL 边界 | 生效 |
| [P02](./P02-b3-staged-refresh.md) | B3 分段刷新 ResNet-20 的测试夹具边界 | 生效 |
| [P03](./P03-hardware-verification-report.md) | 硬件算术与 Reference Bridge 基线实测报告（A800 + 3×V100，非最终编译态 M2 门禁） | 基线记录 |
| [P04](./P04-single-track-mlir-and-path2-scope.md) | 单轨原生 MLIR 收口方案（Path 2）与 NVPTX 可选能力裁决（取代旧 P00） | 生效 |

另见：[acceptance_matrix.md](./acceptance_matrix.md)（严格区分**组件通过 / Reference Bridge 硬件基线 / 最终单轨发布路径**三栏，避免假绿）。
