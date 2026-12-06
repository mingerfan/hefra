# Hefra v0 验收追踪矩阵（M0 / M1 / M2 / B0–B3）

持续更新：仅当对应真实测试/真机运行通过并可复现时标记 `PASS`。严禁伪造或降级抵扣。

## W0：底座与独立真值
| ID | 条目 | 验证载体 | 状态 |
| :--- | :--- | :--- | :--- |
| W0-01 | 独立大整数 CKKS/RNS Oracle（64-bit + 路线 B 双素数 + 有理数重缩放 + 真加解密 + 朴素卷积交叉验证） | `tests/test_oracle.py` | IN_PROGRESS |
| W0-02 | C ABI 头文件冻结（`DispatchABI.h` / `ExtFunc.h` / `BundleFormat.h` + `sizeof/offsetof` C11/C++17 校验） | `tests/test_abi_layout.py` | IN_PROGRESS |
| W0-03 | TOML 硬件配置解析与 `HwQuery`（含 `4x_v100_pcie.toml` / `1x_a800_pcie.toml` / `2x_h100_nvlink.toml` + P01 transport） | `tests/test_hw_query.py` | IN_PROGRESS |
| W0-04 | L0 构建 Profile 隔离（`default/aot-cpu/aot-cuda`）+ 扩展能力位（`has_passes/has_host_funcs/has_cuda_kernels`）+ manifest v2 + `AddHefraDialect.cmake` | `tests/test_profiles.py`, `test_extensions.py`, `test_generate.py`, `test_packaging.py` | IN_PROGRESS |
| W0-05 | 独立 Runtime（64B Bundle + 4 步启动校验 + 独占事件池 Fence + 2 槽 VM + ParamStore + CPU/CUDA RNS 核 + `p2p`/`host_staged` 通道） | `runtime/tests/*` | IN_PROGRESS |

## M0 / B0：Stage 1 + CPU 黄金闭环
| ID | 条目 | 状态 |
| :--- | :--- | :--- |
| M0-01 | `fhe` / `rns` 自有 MLIR Dialect（TableGen ODS + Python 绑定，3 字段 `!rns.poly`） | PENDING |
| M0-02 | Pass 1.1~1.5 + Gate 1A（硬结构 + 三态分析：`Proven Safe` $T_{16}$、`Proven Broken` 常数翻倍回绕、`Unknown` $T_3$ & `Enc(0)`）+ Gate 1B | PENDING |
| M0-03 | 删前端源码与源权重后跨进程重载紧凑 `model.s1/`；大 Blob 校验读取 payload `== 0` 字节；同刻度 `racy` 改写不伪命中 | PENDING |
| M0-04 | 64-bit 单素数与路线 B 双素数目录逐系数对拍 + 真加解密（`relin`、正负旋转 `switch-first`、共轭、`x⁴+x` 跨深度合流、`reinterpret_scale`、25 步平方定宽、`N=4,q0=41,q_top=17`） | PENDING |
| M0-05 | `fhe.nonlinear` 多段复合配方展开 + `ReLU(ReLU(0))` 域负测；`fhe.custom_call` 路线 A/B 零改对拍 + 未审批替换降 `Unknown` | PENDING |
| M0-06 | 同 raw 多 scale 克隆；同形动态明文入参不合并；`coeff_gpu` `i64` 越界回退/拒编；`32771*(2^40+1)` 编码契约；有理数重缩放夹具 | PENDING |
| M0-07 | Stage 2 CPU AOT + 2 槽 VM（非连续寄存器、`in==out` 同槽、callee 半途失败零泄漏）+ 同步 `flow.ext_call` + host-only Wheel | PENDING |

## M1：单卡 GPU 闭环（A800 `sm_80` / V100 `sm_70`）
| ID | 条目 | 状态 |
| :--- | :--- | :--- |
| M1-01 | CUDA 64-bit 与真实 `u32` 路线 B 双素数核与 M0 CPU / Oracle 按素数 ID 逐 limb bit-exact 一致 | PENDING |
| M1-02 | `offline_rns` vs `coeff_gpu` bit-exact 一致 + `online_gpu` `E_enc <= E_enc_allow` 契约 | PENDING |
| M1-03 | 错 SM / 错对齐 / `u64-u32` `binding_format` 错配 / RW 部分重叠拒绝 | PENDING |
| M1-04 | 延迟 D2H 同步外调不早读；1-event/queue 小池 `A→B→C` 持旧 B Fence 不死锁 + >256 提交 + 故障注入零泄漏 | PENDING |

## M2：单机多卡异步闭环（4×V100 `sm_70`，按 P01 覆盖 `p2p` + `host_staged`）
| ID | 条目 | 状态 |
| :--- | :--- | :--- |
| M2-01 | 同一密文非对角 EVK 非零的 Limb + Digit Hybrid KeySwitch 跨卡归约（64-bit 与 `u32` 路线 B 跨卡归属）与 M0 逐系数一致 | PENDING |
| M2-02 | `p2p` 路线与强制 `host_staged` 路线双真机实测通过；8-rank `u32` 溢出决策对抗测试；紧槽判环与分块回退；同图混用 `offline_rns`/`coeff_gpu` | PENDING |
| M2-03 | 报告冷启动、实际 H2D 字节、每卡峰值显存与稳态耗时 | PENDING |

## Benchmark 阶梯（B1 / B2 / B3 / B4-boot）
| ID | Benchmark | 单卡（A800 / V100） | 4×V100 多卡 | 明文/Oracle 对拍 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| B1 | `benchmarks/bsgs_conv_block/`（BSGS 卷积 + 多项式激活 + 残差，$N=2^{15}\sim 2^{16}$） | PENDING | PENDING | PENDING | PENDING |
| B2 | `benchmarks/resnet20_stage/`（ResNet-20 真实 BasicBlock/Stage，纯 Leveled） | PENDING | PENDING | PENDING | PENDING |
| B3 | `benchmarks/resnet20_staged/`（完整 20 层 ResNet-20，按 P02 分段刷新，单卡 + 4×V100） | PENDING | PENDING | PENDING | PENDING |
| B4 | `boot` 分支：Bootstrapping 设计文档 + `fhe.bootstrap` 原型（若 10:00 前完成 B3） | — | — | — | PENDING |
