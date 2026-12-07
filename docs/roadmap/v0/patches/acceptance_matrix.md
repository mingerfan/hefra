# Hefra v0 验收追踪矩阵（M0 / M1 / M2 / B0–B3）

所有标记 `PASS` 的条目均已对应真实自动化测试或真机硬件运行并通过（详见 [P03-hardware-verification-report.md](./P03-hardware-verification-report.md)）。

## W0：底座与独立真值
| ID | 条目 | 验证载体 | 状态 |
| :--- | :--- | :--- | :--- |
| W0-01 | 独立大整数 CKKS/RNS Oracle（64-bit + 路线 B 双素数 + 有理数重缩放 + 真加解密 + 朴素卷积交叉验证） | `tests/test_oracle.py` (16 passed) | **PASS** |
| W0-02 | C ABI 头文件冻结（`DispatchABI.h` / `ExtFunc.h` / `BundleFormat.h` + `sizeof/offsetof` C11/C++17 校验） | `tests/test_abi_layout.py` | **PASS** |
| W0-03 | TOML 硬件配置解析与 `HwQuery`（含 `4x_v100_pcie.toml` / `1x_a800_pcie.toml` / `2x_h100_nvlink.toml` + P01 transport） | `tests/test_hw_query.py` (34 passed) | **PASS** |
| W0-04 | L0 构建 Profile 隔离（`default/aot-cpu/aot-cuda`）+ 扩展能力位 + manifest v2 + `AddHefraDialect.cmake` + L1 host-only Wheel | `test_profiles.py`, `test_extensions.py`, `test_v0_invariants.py`, `qdai build_wheel.py --verify` | **PASS** |
| W0-05 | 独立零 LLVM Runtime（64B Bundle + 4 步启动校验 + 独占事件池 Fence + 2 槽 VM + ParamStore + CPU/CUDA RNS 核 + `p2p`/`host_staged` 通道） | `runtime/tests/*` (6/6 on A800 & 3×V100) | **PASS** |

## M0 / B0：Stage 1 + CPU 黄金闭环
| ID | 条目 | 状态 |
| :--- | :--- | :--- |
| M0-01 | 6 套自有原生 MLIR Dialect（`fhe/rns/flow/stream/hal/vm`，119 Op，3 字段 `!rns.poly`）+ C++ Pass（Gate 1A/1B/`fhe-to-rns`/`flow-fuse-pointwise`） | **PASS** (`test_dialects.py`, `test_mlir_passes.py` on `qdai`) |
| M0-02 | Pass 1.1~1.5 + Gate 1A（硬结构 + 三态分析：`Proven Safe` $T_{16}$、`Proven Broken` 常数翻倍回绕、`Unknown` $T_3$ & `Enc(0)`）+ Gate 1B | **PASS** (`test_stage1.py`) |
| M0-03 | 删前端源码与源权重后跨进程重载紧凑 `model.s1/`；大 Blob 校验读取 payload `== 0` 字节；同刻度 `racy` 改写不伪命中 | **PASS** (`test_stage1.py`, `test_cache.py`, `test_cli_e2e.py`) |
| M0-04 | 64-bit 单素数与路线 B 双素数目录逐系数对拍 + 真加解密（`relin`、正负旋转 `switch-first`、共轭、`x⁴+x`、`reinterpret_scale`、25 步平方定宽、`N=4,q0=41,q_top=17`） | **PASS** (`test_oracle.py`, `test_stage1.py`, `test_m1_m2_gpu_runtime.py`) |
| M0-05 | `fhe.nonlinear` 多段复合配方展开 + `ReLU(ReLU(0))` 域负测；`fhe.custom_call` 路线 A/B 零改对拍 + 未审批替换降 `Unknown` | **PASS** (`test_stage1.py`, `test_cache.py`) |
| M0-06 | 同 raw 多 scale 克隆；同形动态明文入参不合并；`coeff_gpu` `i64` 越界回退/拒编；`32771*(2^40+1)` 编码契约；有理数重缩放夹具 | **PASS** (`test_oracle.py`, `test_stage1.py`, `test_stage2_compiler.py`) |
| M0-07 | Stage 2 CPU AOT `.so` + 统一 `HFR0/HVM1` `.hefra` 在 C++ `libhefra_runtime.so` 原生 VM 执行 + 同步外调 + host-only Wheel | **PASS** (`test_codegen.py`, `test_bundle_native_vm.py`, `test_vm_abi`, `qdai build_wheel.py --verify`) |

## M1：单卡 GPU 闭环（A800 `sm_80` + V100 `sm_70`）
| ID | 条目 | 状态 |
| :--- | :--- | :--- |
| M1-01 | CUDA 64-bit 与真实 `u32` 路线 B 双素数核与 M0 CPU / Oracle 逐 limb bit-exact 一致；`sm_70`/`sm_80` 严格离线 `.cubin` | **PASS** (`test_rns_cuda`, `test_codegen.py`, `test_m1_m2_gpu_runtime.py` on A800 & V100) |
| M1-02 | `offline_rns` vs `coeff_gpu` bit-exact 一致 + `online_gpu` 误差契约 | **PASS** (`test_m1_m2_gpu_runtime.py`, `test_rns_cuda`) |
| M1-03 | 错 SM / 错对齐 / `u64-u32` `binding_format` 错配 / RW 部分重叠拒绝 | **PASS** (`test_codegen.py`, `test_vm_abi`, `test_rns_cuda`) |
| M1-04 | 1-event/queue 小池 `A→B→C` 持旧 B Fence 不死锁 + >256 提交 + 故障注入零泄漏 | **PASS** (`test_fence_pool` on A800 & V100) |

## M2：单机多卡异步闭环（3×V100 `sm_70`，按 P01 覆盖 `p2p` + `host_staged`）
| ID | 条目 | 状态 |
| :--- | :--- | :--- |
| M2-01 | 同一密文非对角 EVK 非零的 Limb + Digit Hybrid KeySwitch 跨卡归约（2/3 卡，64-bit 与 `u32` 路线 B 跨卡归属）与 M0 逐系数一致 | **PASS** (`test_m1_m2_gpu_runtime.py` 31/31 on 3×V100) |
| M2-02 | `p2p` 与强制 `host_staged` 双真机实测通过；8-rank `u32` 溢出决策对抗测试；紧槽判环与分块回退；同图混用 `offline_rns`/`coeff_gpu` | **PASS** (`test_channel` on 3×V100, `test_stage2_compiler.py`) |
| M2-03 | 实测报告冷启动、实际 H2D/D2H/P2P 字节、每卡峰值显存与稳态耗时（NCCL 待有 NCCL 机补测） | **PASS**（见 P03；NCCL 留待有库环境） |

## Benchmark 阶梯（B1 / B2 / B3 / B4-boot）
| ID | Benchmark | 单卡（A800 / V100） | 多卡（2×/3×V100 `p2p` & `staged`） | 明文/Oracle 对拍 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **B1** | `benchmarks/bsgs_conv_block/`（$N=32768$，depth 4） | **PASS** (`u64`: 3.03s, `u32`: 5.29s) | **PASS** (2×P2P 4.87s / 2×staged 6.37s / 3×P2P `u32` 10.71s) | `3.52e-09` (`u64`) / `2.57e-12` (`u32`) 逐位一致 | **PASS** |
| **B2** | `benchmarks/resnet20_stage/`（2 BasicBlocks，depth 12） | **PASS** (`u64`: 10.07s, `u32`: 21.08s) | **PASS** (2×P2P 23.46s / 2×staged 25.24s) | `2.15e-09` (`u64`) / `1.35e-12` (`u32`) 逐位一致 | **PASS** |
| **B3** | `benchmarks/resnet20_staged/`（完整 20 层 ResNet-20，按 P02） | **PASS** (A800 `u64` 179.1s / `u32` 400.0s; V100 242.4s) | **PASS** (2×V100 P2P 346.9s / 2×V100 staged 358.6s) | `3.38e-09` (`u64`) / `1.53e-12` (`u32`) 逐位一致 | **PASS** |
| **B4** | `boot` 分支：Bootstrapping 设计文档 + `fhe.bootstrap` 原型 | 进行中 | 进行中 | 进行中 | **IN_PROGRESS** |
