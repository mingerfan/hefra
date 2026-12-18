# P03. 硬件算术与 Reference Bridge 基线实测报告（A800 + 3×V100）

> **口径声明（按 P04 严格区分）**：本文记录的是 **组件级测试** 与 **Reference Bridge（`runtime_bridge.py` 直调 `hefra_rns_cuda()`）** 在真实 A800 / 3×V100 硬件上的算术与跨卡通信基线，证明了密码学内核、同密文 PCIe P2P / `host_staged` 多卡归约与 B1–B3 数值精度的可行性；**它不等价于最终发布路径的“单轨 MLIR → 自描述 HVM1 `.hefra` → 异步多队列 VM”过线**（见 [P04](./P04-single-track-mlir-and-path2-scope.md) 与 [acceptance_matrix.md](./acceptance_matrix.md)）。

## 1. 实测硬件与环境

| 节点 | GPU / SM | 实测拓扑与工具链 | 备注 |
| :--- | :--- | :--- | :--- |
| **`qdai`** | 1× NVIDIA A800 80GB PCIe LC (`sm_80`) | CUDA 11.8, Python 3.12.7, CMake 4.5.1, LLVM/MLIR 23.1.6 (`default` + `aot-cuda` `Native;NVPTX`) | 承担 L0 原生构建、Wheel 打包门禁、`sm_70`/`sm_80` CUBIN 生成与单卡 M1 / B1–B3 |
| **`188Server`** | 4× Tesla V100-SXM2-32GB (`sm_70`)，实测 3 卡健康 | CUDA 12.2, `nvlink` 全部 inactive，两两 `PIX`（同 PCIe switch），无 NCCL；`/opt/conda/bin/python` 3.12.4 + NumPy 2.4.0 | 物理 GPU 0 存在未复位硬件 ECC 报错（`ecc.errors.uncorrected.volatile.total = 1`），多卡验收使用 3 张健康 V100（`CUDA_VISIBLE_DEVICES=1,2,3`） |

## 2. 自动化门禁与单元测试总览

- **L0 编译系统 / 6 原生 MLIR Dialect / C++ Pass / Stage 1 / Stage 2 / CLI / Codegen / 缓存 / 防偏不变量**（`qdai` 三步独立进程全量实测）：
  - 全量 Python / 编译器 / Stage1 / Stage2 / CLI / ABI / HFR0-HVM1 原生 VM / `sm_70`+`sm_80` `.cubin` Codegen 套件：全部通过（0 失败）；
  - 原生 MLIR 6 Dialect（119 Op）+ C++ Pass（Gate 1A/1B、`convert-fhe-to-rns`、`flow-fuse-pointwise`）套件（`HEFRA_TEST_NATIVE=1`）：全部通过；
  - 隔离 Wheel 打包校验（含 L1 纯宿主函数扩展 `extensions/hefra_host_summary/` 三层审计、`$ORIGIN` RPATH、无源码隔离安装注册与调用）：通过（`scripts/build_wheel.py --verify`）。
- **独立 C++/CUDA Runtime (`runtime/`)**：
  - `qdai` A800 (`sm_80`)：6/6 全部通过（`test_rns_cpu`, `test_vm_abi`, `test_fence_pool`, `test_channel`, `test_bundle_param`, `test_rns_cuda` 至 $N=65536$）；
  - `188Server` 3×V100 (`sm_70`, `CUDA_VISIBLE_DEVICES=1,2,3`)：6/6 全部通过（`test_channel` 实机通过 `P01 p2p ranks: 2 1 0` 与 `P01 host_staged ranks: 2 1 0`）。
- **M0 / M1 / M2 真机密码学对拍 (`tests/test_m1_m2_gpu_runtime.py`)**：
  - `188Server` 3×V100：31/31 通过（含 2 卡与 3 卡 × `cuda_multi_p2p` & `cuda_multi_staged` × `u64` & `u32` 路线 B 跨卡双素数对的同一密文非对角 EVK 非零 Limb+Digit KeySwitch，与 CPU M0 与大整数 Oracle **逐余数 bit-exact 一致**；4 卡用例因 GPU 0 硬件 ECC 故障跳过）。

## 3. B1 / B2 / B3 真实 CKKS 端到端实测数据（$N=32768, S=16384$）

| Benchmark | 硬件 & 后端 | 目录 | 卡数 | 最大绝对误差（vs 明文多项式参考） | 稳态耗时 (s) | 冷启动 (ms) | H2D (GB) | D2H (GB) | P2P (GB) | 峰值显存 (MB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** (`16×32×32`, depth 4, 38 rot) | A800 `cuda` | `u64` | 1 | `3.519e-09` | 3.03 | 296 | 0.21 | 0.003 | 0 | 251 |
| **B1** (`16×32×32`, depth 4, 38 rot) | A800 `cuda` | `u32` | 1 | `2.574e-12` | 5.29 | 315 | 0.24 | 0.003 | 0 | 298 |
| **B1** (`16×32×32`, depth 4, 38 rot) | V100 `cuda` | `u64` | 1 | `3.519e-09` | 4.46 | 2689 | 0.21 | 0.003 | 0 | 251 |
| **B1** (`16×32×32`, depth 4, 38 rot) | 2×V100 `p2p` | `u64` | 2 | `3.519e-09` | 4.87 | 3055 | 0.32 | 0.003 | 0.22 | 294 |
| **B1** (`16×32×32`, depth 4, 38 rot) | 2×V100 `staged` | `u64` | 2 | `3.519e-09` | 6.37 | 1623 | 0.53 | 0.32 | 0 | 293 |
| **B1** (`16×32×32`, depth 4, 38 rot) | 3×V100 `p2p` | `u32` | 3 | `2.574e-12` | 10.71 | 2964 | 0.47 | 0.003 | 0.60 | 395 |
| **B2** (2 BasicBlocks, depth 12, 152 rot) | A800 `cuda` | `u64` | 1 | `2.151e-09` | 10.07 | 348 | 1.44 | 0.001 | 0 | 750 |
| **B2** (2 BasicBlocks, depth 12, 152 rot) | A800 `cuda` | `u32` | 1 | `1.345e-12` | 21.08 | 402 | 1.60 | 0.001 | 0 | 811 |
| **B2** (2 BasicBlocks, depth 12, 152 rot) | V100 `cuda` | `u64` | 1 | `2.151e-09` | 14.83 | 2932 | 1.44 | 0.001 | 0 | 750 |
| **B2** (2 BasicBlocks, depth 12, 152 rot) | 2×V100 `p2p` | `u64` | 2 | `2.151e-09` | 23.46 | 2927 | 1.88 | 0.001 | 1.18 | 875 |
| **B2** (2 BasicBlocks, depth 12, 152 rot) | 2×V100 `staged` | `u64` | 2 | `2.151e-09` | 25.24 | 3033 | 3.06 | 1.88 | 0 | 875 |
| **B3** (完整 20 层 ResNet-20, 1686 rot, 12779 pt) | A800 `cuda` | `u64` | 1 | `3.383e-09` | 179.08 | 342 | 23.18 | 0.20 | 0 | 967 |
| **B3** (完整 20 层 ResNet-20, 1686 rot, 12779 pt) | A800 `cuda` | `u32` | 1 | `1.534e-12` | 400.03 | 392 | 24.68 | 0.22 | 0 | 1078 |
| **B3** (完整 20 层 ResNet-20, 1686 rot, 12779 pt) | V100 `cuda` | `u64` | 1 | `3.383e-09` | 242.37 | 1716 | 23.18 | 0.20 | 0 | 967 |
| **B3** (完整 20 层 ResNet-20, 1686 rot, 12779 pt) | 2×V100 `p2p` | `u64` | 2 | `3.383e-09` | 346.88 | 2474 | 29.25 | 0.20 | 13.96 | 1129 |
| **B3** (完整 20 层 ResNet-20, 1686 rot, 12779 pt) | 2×V100 `staged` | `u64` | 2 | `3.383e-09` | 358.60 | 2224 | 43.21 | 22.59 | 0 | 1129 |

**关键观察**：
1. 同一模型在 **A800 单卡、V100 单卡、2×V100 P2P、2×V100 host-staged、3×V100 P2P** 间最大绝对误差精确到末位完全一致（`u64` `3.383e-09`，`u32` `1.534e-12`），验证了多卡 Limb 切分与 Digit KeySwitch 归约的零数值偏差。
2. 路线 B `u32` 双素数（54–58 bit 复合缩放）在所有负载上比 40-bit `u64` 高出约 3 个数量级精度（`~1e-12` vs `~3e-9`）。
3. 多卡在当前朴素同步调度器下主要受 PCIe 跨卡同步与 EVK/明文传输主导（符合 P00 v0-alpha 朴素基线预期），后续可在 L1 `extensions/` 中叠加多卡异步重叠、EVK 常驻/静态预取与算子融合进一步压低时延。

## 4. 已知边界与后续待补（诚实列明）
1. **NCCL 后端**：`188Server` 未安装 `libnccl`，本次多卡真机验收覆盖了 P01 的 `p2p` 与 `host_staged` 两条后端；`nccl` 后端待具备 NCCL 的多卡机补测。
2. **`manylinux` `auditwheel` 认证**：本次已在 `qdai` 通过本地 `scripts/build_wheel.py --verify`（含 `$ORIGIN` RPATH 与隔离安装调用）；正式 PyPI 发包前需在 `manylinux_2_28` 容器中过 `auditwheel repair`。
3. **B3 性质**：按 P02，B3 的段间刷新在测试驱动中完成（非交互式 FHE 完整 ResNet-20 属于后续 [B4](../../boot/README.md)，不在本报告验收范围内）。
