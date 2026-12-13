# B4.5：大环 Bootstrap 子电路

`run.py` 实际编译和执行 **Rotate / Conjugate（含 KeySwitch）**，`encrypted_evalmod.py` 单独执行 **密文 EvalMod**。两者都不是完整刷新计时。`fft.py` 和 `evalmod.py` 是独立的明文电路设计实验；没有修改 Stage 1 对 `fhe.bootstrap` 的准入，也没有将样本误差当成证书。

## 复现密文测试

在仓库根目录执行。默认跑 N=65536、最高层的单步左旋；所有用例先验证 `.s1` 独立重载、MLIR verifier、密钥种类和原始 digit、实际输入输出层与 scale，再执行 CPU HVM1。输入为 `Random(41)` 产生的满槽复数（各坐标均匀采样于 `[-0.5,0.5]`），用公共测试种子 17 和 nonce=level 生成带噪密文。所有输出在客户端解密，对比循环切片或复共轭，要求最大复数槽绝对误差 `<1e-7`。确定性测试密钥和噪声**不可用于部署**。

```sh
uv run --locked hefra benchmarks/ckks_bootstrap/run.py
# 复用可信的本地密钥文件；加 --level 0 可验证低层投影，仍使用完整 EVK。
uv run --locked python benchmarks/ckks_bootstrap/run.py --cache-dir build/b45/cache \
    --n 65536 32768 --cases rotate reuse conjugate bank
HEFRA_TEST_NATIVE=1 OPENBLAS_NUM_THREADS=1 uv run --locked python -m unittest benchmarks.ckks_bootstrap.test_rotation
```

- `rotate`：`+1`，`reuse`：依赖链上连续 8 次 `+1`，`conjugate`：一次共轭。这三种图返回**全输入基**的两个密文分量，`reuse` 不是直接旋转 `+8`。
- `bank`：同一输入的所有 `±2^i`，半圈只用一把密钥。`grouped`：单独执行五层合并后串行 BSGS 所需的 8 个生成步长，**并不执行带权 FFT**。两种图都在指定层完成切换，再把每个结果 `mod_drop` 到 level 0 返回，避免超过累积 64 MiB HOST_VIEW 限制。`--level 0` 无需再投影。
- `--profile rotation`：Q 从底向上为一个 60 位素数和 51 位尾素数，P 为 59 位素数。三组等宽 digit。`candidate`：下文 25 层方案的独立旋转压力测试。模数均按 `1 mod 2N` 从大到小确定，要求 P 的乘积超过每个 digit，并实际执行 Hefra 的 `128-bit-ternary` Q‖P 预算检查。该门禁不等同于对密钥分布、完整刷新或端到端安全性的审计。

| N / profile | Q / P 素数数 | digit 数 | Q‖P 位数 / 预算 | 单 EVK | 旋转组 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 65536 / rotation | 24 / 8 | 3 | 1705 / 1770 | 96 MiB | bank：29 把，2784 MiB |
| 32768 / rotation | 12 / 4 | 3 | 857 / 881 | 24 MiB | bank：27 把，648 MiB |
| 65536 / candidate | 28 / 3 | 10 | 1767 / 1770 | 310 MiB | grouped：8 把，2480 MiB |

## CUDA 验收与计时

```sh
# 使用支持目标架构的 CUDA 工具链。目录需为空，TOML 文件名需互异。
uv run --locked python benchmarks/ckks_bootstrap/run.py --cache-dir build/b45/cache \
    --n 65536 32768 --cases rotate reuse conjugate bank --export-dir /tmp/b45-rot \
    --targets targets/1x_v100_pcie.toml targets/2x_v100_pcie.toml targets/2x_v100_pcie_staged.toml \
              targets/3x_v100_pcie.toml targets/3x_v100_pcie_staged.toml
# 候选链：另用空目录，把 --n 和 --cases 两组参数替换为：
# --profile candidate --n 65536 --cases rotate reuse conjugate grouped

# 部署机：仅复制可信导出包，先用完整 UUID 限定获准的设备；无需编译器、私钥或解密客户端。
python3 -IS /tmp/b45-rot/verify.py --runtime-lib "$HEFRA_RUNTIME_LIB" --repeat 3 --report-json rot.json
```

EVK 文件较大，建议将 `TMPDIR` 和 `--cache-dir` 放在同一块有充足空间的磁盘。发布时绑定参数摘要；部署时检查输入、CPU 金标和 bundle 摘要，每次调用逐余数比对全部逻辑输出，检查通信计数和 Session 关闭后的资源。每个图和拓扑使用一个 Session，预热一次，稳态默认三次。`steady_exec_ms` 为执行中位数，包含输入上传、参数读取/上传、调度和结果收集，不含末端输出下载。`steady_end_to_end_ms` 包含输出下载。CPU 日志 `cpu_call_ms` 是单次验收时间，**不是**稳态数据。编译、密钥准备（单进程）、加解密均在调用计时外。

`--phase-timing` 另开诊断 Session（需 `BUILD_TESTING=ON` Runtime）在输入上传后同步。`compute_ms` 仍含 EVK 加载和通信，不能当作纯 Kernel 时间。`param_h2d_bytes` 从总 H2D 扣除 host-staged 集合传输与带填充的输入分片；仅有 EVK 的旋转图同时报告 `evk_h2d_bytes`。显存为各 rank 预留量合计，不是单卡峰值。基线未限制 CPU Runtime 的内部线程；GPU 按目标文件使用每卡 3 条逻辑队列。

### V100 基线

物理卡 1/2/3，经完整 UUID 限定。两种环度的 rotation（rotate、reuse、conjugate、bank）与 65536 的 candidate（rotate、reuse、conjugate、grouped）各跑 5 种拓扑。**60/60 用例、240 次正常调用及另 240 次分阶段调用**的全部返回值与 CPU 逐余数一致；关闭后零残留分配。两种 profile 的最大复数槽误差分别为 `7.23e-11` 以下和 `2.83e-13` 以下。下表为最高层、满槽，`steady_exec_ms`（毫秒）。每个数字来自固定输入的一次 3 样本中位数，不是硬件峰值或安全性证明。

| N / profile | 操作 | 单卡 | 双卡 P2P / staged | 三卡 P2P / staged |
| --- | --- | ---: | ---: | ---: |
| 65536 / rotation | +1 | 28.44 | 59.49 / 82.95 | 105.64 / 123.09 |
| 32768 / rotation | +1 | 8.54 | 15.33 / 22.46 | 26.15 / 31.59 |
| 65536 / candidate | +1 | 89.43 | 170.98 / 191.32 | 264.90 / 270.63 |
| 65536 / rotation | 29 路 bank | 621.14 | 1152.86 / 1879.87 | 1788.22 / 2981.41 |
| 32768 / rotation | 27 路 bank | 142.08 | 275.51 / 467.90 | 422.87 / 715.23 |
| 65536 / candidate | 8 路 grouped | 500.21 | 941.65 / 1158.80 | 1512.88 / 1862.50 |

单卡同一把密钥连转 8 次，上表三组参数分别为 49.85、13.40、118.34 ms。一次与八次的 EVK 上传字节数相同：每次调用分别为 96、24、310 MiB。这表明图内复用有效，不表示跨调用常驻。65536 / rotation 的 bank 在 1/2/3 卡上每次总 EVK H2D 为 2784/5568/8352 MiB；三卡 P2P 还需约 5611 MiB 卡间流量。多卡在这组图上未加速。

## 明文候选方案（非 HVM1）

```sh
OPENBLAS_NUM_THREADS=1 uv run --locked python benchmarks/ckks_bootstrap/fft.py
OPENBLAS_NUM_THREADS=1 uv run --locked python benchmarks/ckks_bootstrap/evalmod.py
```

- `fft.py`：合并 1–5 层 pow5 蝶形，按 `D_j R_j E_k R_k = D_j (R_j E_k) R_(j+k)` 合成循环对角线。对 BSGS 的公开权重先反向旋转，再比较直接旋转与同钥串行 baby / Horner giant。正逆变换分别对拍独立 NumPy FFT 嵌入，不只检查互逆。N=65536，5+5+5 分组单向为 3 层、158 条对角线，直接 155 次旋转降至 38 次；串行调度把 38 把旋转密钥换成 8 把，代价是更长的依赖链、额外噪声和较少的同源 hoisting 机会。该计数不含双通道边界与 EvalMod。
- `evalmod.py`：按完整三元密钥进位界 `(N+1)/2` 归一化，截断复指数的 Chebyshev–Bessel 展开到 63 次，平衡树 6 层，再平方 13 次（32768 为 12 次）。逐一遍历整数进位和 5 个归一化系数偏移；另对随机满槽向量两通道独立注入均匀整数进位。后者是合成压力样本，非 RLWE 分布。65536 的明文槽误差约 `2e-6`，**不含任何 HE 误差**。
- 候选 Q 位宽自底向上为 `60 + 2×50 + 3×43 + 22×59`，P 为 `3×60`。若 3+6+13+3 层均能按计划对齐，65536 剩两个工作层、3 位预算余量。32768 即使少一次平方仍需约 1708 位，超过 881 位，拒绝构造该密文参数。本目录不提供生产 Bootstrap 配方。

## 加密的 19 层 EvalMod 探针

```sh
uv run --locked python benchmarks/ckks_bootstrap/encrypted_evalmod.py --cache-dir build/b45/cache
# CUDA 导出同样追加 --export-dir 和 --targets，部署入口仍为 verify.py。
```

这张图直接加密**一个实系数通道**的合成相位，入口在假设三层 C2S 之后的 level 24，scale 为 `2^59`；不是实际 ModRaise 的输出。使用测试密钥种子 17、nonce 73、NumPy `default_rng(41)`，`K=(65536+1)/2`，`R=q₀/2^50`。32,768 个槽分别装 `(I + x/R)/K`，I 为 `[-32768, 32768]` 内整数，x 为 `[-1,1]` 内的归一化系数，包含两个端点和零进位。评估端只有密文、公共系数和一把重线性化密钥。

实部、虚部分开求值，共享 `2T_m` 幂树，采用 `2T_{2m}=(2T_m)^2−2`。每个合并点把低支乘以与 `2T_m` 同 scale 的明文 1，与高支的密文乘积相加后共用一次 rescale。两路经过 13 次复数平方后都在 level 5 返回。`.s1` 重载验证两路真实 scale bits；没有额外投影或通过改标签对齐。返回后，客户端分别检查余弦、正弦及 `R·sin(2πx/R)/(2π)` 对 x 的误差。最后一个因子只用于外部误差测量，未在图中实现 S2C。

固定样本上，普通 `T_m` 递推的系数最大误差为 `3.22e-5`；改成 `2T_m` 后为 `9.77e-6`（RMS `2.50e-6`），正余弦最大误差 `6.91e-8`。这已接近探针的 `1e-5` 系数阈值，**不能推断完整刷新后的槽误差**。容量分析仍报 `Unknown`。还需验证加密的两次线性变换、真实进位、误差合成和连续刷新。

V100 同上 5 种拓扑，**5/5 通过**，20 次正常调用和 20 次分阶段调用，两路输出均与 CPU 逐余数一致，关闭后零残留分配。下表只计一个实通道，106 次 KeySwitch 共用一把 310 MiB 的 EVK；每卡每次另上传 36 MiB 系数。多卡计划均有 427 组集合通信。`compute_ms` 来自独立诊断调用，不能从正常调用中直接相减。

| V100 | 执行 / 端到端 (ms) | 诊断 compute (ms) | 参数 H2D 合计 (MiB) | 预留显存合计 (MiB) |
| --- | ---: | ---: | ---: | ---: |
| 单卡 | 460.07 / 465.86 | 451.88 | 346 | 1222 |
| 双卡 P2P | 1212.11 / 1222.10 | 1185.98 | 692 | 3506 |
| 双卡 staged | 2335.00 / 2340.43 | 2325.35 | 692 | 3506 |
| 三卡 P2P | 3229.56 / 3242.62 | 3187.17 | 1038 | 4757 |
| 三卡 staged | 3262.57 / 3268.22 | 3169.55 | 1038 | 4757 |
