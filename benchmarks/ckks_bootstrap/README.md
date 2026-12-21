# CKKS 刷新：策略示例与大环实验

## B4.6.6 Step 6f-2：显式 Region 与三层 C2S Double Hoisting

[双卡实测与复现](q43-c2s-6f2-results.md) · [逐次数据及独立 CUPTI](q43-c2s-6f2-results.json) · [边界契约](../../docs/roadmap/boot/B4.6.6-6f-region-boundary.md)

`q43_6f2.py` 对比完整 `Q6 → Q24` 实支刷新：Standard/v1、仅 L0 `DoubleHoist()`、三层 `TripleDouble()`。两种候选均通过 `region_candidates` 显式选择，需 `allow_research=True`。旧实验性平铺 `plan.region` 工件须重编；无 Region 的 Standard/v1 不迁移。`SIGNED512` 只用于结构与算术测试，不是生产 DFT。

## B4.6.5：Q43/P11 单实支刷新，P12 对照

[误差、性能与复现](q43-results.md) · [真机记录](q43-results.csv) · [原生投影契约](../../docs/roadmap/boot/B4.6.5-real.md)

`q43.py` 显式请求 `fhe.bootstrap(x, target_level=21, real_projection=True)`，从 `Q6@2^40` 刷新到 `Q24@2^40`。默认 K17/D30 主样本最大误差 `8.03e-4`；`--k 12` 是可能出现大幅外推错误的 D22 对照。`q43_twice.py` 在一次 CPU 调用内用真实漂移后的 scale 再刷新。**单实支计算 Re(x)，不能替代下面的复数恒等刷新。** 均为 `Unknown` 的研究方案。

## B4.6.4：Q34/P9 满槽复数刷新

[数值、真机与复现](q34-results.md) · [16 个配置](q34-results.csv) · [原生编译契约](../../docs/roadmap/boot/B4.6.4-s2c-first.md)

`q34.py` 通过 `fhe.bootstrap` 和 `bench-ckks-bootstrap-s2c` 完整刷新 32768 个复数槽。输入 `Q6@2^40`，输出 `Q14@2^50`，同一 `.s1` 在 CPU 上核对 u32/u64 的所有 PT、EVK、输入和输出。默认 K17/R512 主样本最大槽误差 `8.02e-6`；`--recovery 128` 为 K16 对照。两者均需显式研究授权，状态为 `Unknown`，不提供生产安全或全域精度承诺。

## B4.6.3：跨密钥切换与稀疏升基

[真机测量与复现](sse-results.md) · [104 个配置](sse-results.csv) · [进位尾部与低阶 EvalMod](sse-analysis.md) · [L0 契约](../../docs/roadmap/boot/B4.6.3-sse.md)

`sse.py` 在 N=65536 对比直接升基和 H32 的封闭 `切入 → ModRaise → 切回`。样本最大绝对进位从 251 降至 7–8，代价是两次额外 KeySwitch。**这不是完整刷新**。`ks_matrix.py --cases sse_dense sse_radix2 --policies compact adaptive` 另在 N=8/1024 通过原生 `fhe.bootstrap` 连续刷新两次，两把跨密钥 EVK 均可复用。只作研究，数值和条件状态仍为 `Unknown`。

## B4.6.2：紧凑 EVK 与可变 KeySwitch

[策略 Pass](ks-pass.md) · [完整测量与复现](ks-results.md) · [160 个真机配置](ks-results.csv) · [编译契约](../../docs/roadmap/boot/B4.6.2-keyswitch.md)

`ks_matrix.py` 对比全量、无损紧凑和六个 L2 原生策略。Q43/P11 仅用于 Q6 时，EVK 源由 216 减到 17 MiB，CUDA 已投影的 17 MiB 加载量不变。改 P 或 digit 必须独立生成密钥。N=65536 完整刷新固定源由 3100 减到 2717 MiB，本轮没有看到明显稳态加速，最大槽误差仍约 `2.315e-3`。

## B4.6.1R：同步 main 后的执行基线

- [真机报告、驻留与锁页复现](baseline.md)：V100、A800、N=65536 完整刷新与连续刷新、分片通信及独立 CUPTI 时间线。下文 **B4.5 各表均为同步前历史数据**，不代表当前加载量或运行时间。
- [全宽 u32 / u64](wide.md)：Q34/P9、Q43/P11、P12 的真实算术、参数、CPU 与 GPU 对拍。这些是 32 位素数的独立原语探针，不是对 59/60 位刷新图直接改格式。

`run.py`、`strategy_demo.py`、`encrypted_evalmod.py` 导出时可加 `--parameter-residency streaming|resident|auto`、`--parameter-budget-bytes`（每卡）和 `--num-slots`。新导出包的 `verify.py --pinned` 改用已校验的完整锁页源，普通文件仍为默认。`--phase-timing` 单独使用，不与 `--pinned` 混跑。报告记录实际初始化和推理加载，不根据 `auto` 字符串猜测是否常驻。

## B4.6.0：共享旋转链的 MLIR Strategy

`BootstrapChain.cpp` 使用自动发现和 `HEFRA_REGISTER_PASSES`，不用修改核心注册表。`strategy_demo.py` 将同一批 N=8 的四个复数槽分别交给 `hefra-bootstrap-dense`、`bench-ckks-bootstrap-chain`。后者在隔离的 FHE 模板内以共享的 `R₁ → R₁ → R₁` 前缀替代同源的 `R₁、R₂、R₃`，保留 43 次 KeySwitch，逻辑 EVK 从 5 把减至 3 把。添加 `{chain=false}` 可关闭改写。外部策略的编译及 `.s1` 重载须显式 `allow_research=True`，但无运行期扩展、黑盒或客户端交互。

```sh
uv run --locked hefra benchmarks/ckks_bootstrap/strategy_demo.py
# 可选：按目标 SM 分别在空目录生成部署包，先做 CPU 全槽误差检查。
uv run --locked hefra benchmarks/ckks_bootstrap/strategy_demo.py \
  --export-dir /tmp/b46-demo --targets targets/{1x_v100_pcie,2x_v100_pcie,2x_v100_pcie_staged}.toml
# 部署机上先限定已获授权的空闲 GPU，然后运行：
python3 -IS /tmp/b46-demo/verify.py --runtime-lib /path/to/libhefra_runtime.so \
  --repeat 3 --report-json /tmp/demo-results.json
```

CPU 最大复数槽误差分别 `5.63234e-7`、`5.63311e-7`。两种电路产生的密文不同，各自对拍其 CPU 密文；**密钥更少不代表更快**。真机结果和 [B4.6.0 契约](../../docs/roadmap/boot/B4.6.0-strategy.md) 一并记录。玩具环度、公开确定性测试密钥，数值未认证。

## B4.5：大环 CKKS 刷新实验

`run.py --profile candidate --cases refresh` 执行 **N=65536、32768 个复数槽、非交互式完整刷新**。`twice` 在同一次调用内刷新、计算四次方、再次刷新。两个图均为 Benchmark 私有实验，不是已注册的 `BootstrapProfile`。普通 `fhe.bootstrap` 的准入未改，数值与条件状态均为 `Unknown`。本页的误差、资源和计时来自固定样本，不是证书。

## 25 层完整电路

```sh
# 临时目录和可信缓存宜放在本地磁盘，预留至少 25 GiB 磁盘空间。
mkdir -p build/b45/tmp
export TMPDIR="$PWD/build/b45/tmp" OPENBLAS_NUM_THREADS=1
uv run --locked python benchmarks/ckks_bootstrap/run.py --profile candidate \
    --cache-dir build/b45/cache --cases c2s s2c refresh twice
# 只导出单次刷新图（应使用支持 SM70 的编译工具链）
uv run --locked python benchmarks/ckks_bootstrap/run.py --profile candidate \
    --cache-dir build/b45/cache --cases refresh --export-dir /tmp/b45-refresh \
    --targets targets/1x_v100_pcie.toml
# 在部署机上先通过完整 UUID 限定空闲的获准设备。分阶段计时需 BUILD_TESTING=ON。
python3 -IS /tmp/b45-refresh/verify.py --runtime-lib "$HEFRA_RUNTIME_LIB" \
    --repeat 3 --phase-timing --report-json refresh.json
```

`encrypted_fft.py` 在原生 MLIR 上构造带类型的 FHE SSA，执行 Gate 1A 和普通 FHE→RNS 转换。用现有 CPU `ONLINE_ENCODE` 在**编译期**将复数对角线和多项式常量编码为 NTT `rns.pt_ref`，不接触私钥。用现有 `rns.mod_raise` 将两个中心化分量从底层提升到顶层。重新验证、序列化、通过 Gate 1B 独立重载。只有一个 level 0 密文输入；无黑盒、无 Bootstrap VM 指令、无中间客户端调用。这里生成的是显式算术电路，并未让公共编译器接受大环刷新请求。

1. `0 → 27 → 24`：ModRaise 后，三组各五层的逆蝶形使用串行 BSGS，38 次旋转、158 项 PT；分摊归一化和真实 scale 切换到 `2^59`。
2. `24 → 5`：共轭分离两个实通道。每通道直接用一个**复数**密文求 63 次 Chebyshev–Bessel 近似（6 层）和 13 次平方，再取正弦。`−i` 是 scale 1 的精确单项式 `−X^(N/2)`，两个因子 1/2 分别合入 C2S 和 S2C。不同于下文将正余弦分开计算的诊断图。
3. `5 → 2`：合并双通道，正蝶形再用 38 次旋转和 158 项 PT，输出 `2^50`。共 177 次 KeySwitch（76 旋转、3 共轭、98 重线性化），10 把 EVK。
4. `twice`：用两次平方、重线性化和 rescale 回到 level 0，第二次提升直接消费四次方的两分量和真实漂移 scale；同时返回三个检查点。共 356 次 KeySwitch，复用这 10 把 EVK。CPU 明确选择 12 GiB 计划上限，默认 8 GiB 离线目标装不下该图；没有改动运行时或 Q‖P 预算。

输入为 `default_rng(41)` 生成的满槽复数，实部与虚部独立均匀采样于 `[-0.5,0.5]`，密钥种子 17，nonce 82（独立 S2C 用 81）。`c2s` 单测从真实底层密文开始；客户端用两素数基重建精确相位，对比位逆序配对系数，观测到最大绝对进位 258。`s2c` 单测输入由独立 NumPy 逆嵌入计算并加密，**不是**对 `c2s` 输出进行客户端转换。完整图与原始输入、理想四次方比较。样本拒绝阈值：C2S 归一化相位 `1e-11`、独立 S2C 槽 `1e-6`、完整图各输出槽 `1e-2`。完整图尚未达到 `1e-5`；尤其不能把归一化系数误差当成解码槽误差。

| CPU HVM1 | 最大绝对误差 | PT 去重后 MiB | 单次验收调用 s |
| --- | --- | ---: | ---: |
| C2S 含 ModRaise | `1.42e-13`（归一化相位；折回系数约 `4.76e-6`） | 2117.5 | 8.76 |
| S2C | `5.13e-9` | 410.5 | 1.61 |
| refresh | `2.315e-3`，RMS `7.33e-4` | 3437.5 | 27.66 |
| twice：刷新 / 四次方 / 再刷新 | `2.315e-3` / `2.195e-3` / `2.860e-3` | 4768.5 | 56.10 |

**V100 单卡完整刷新**：物理卡 3，1 次预热 + 3 次稳态，另开相同次数的诊断 Session，8 次均与已解密检查的 CPU 密文逐余数一致，关闭后零残留分配。执行中位数 **2286.16 ms**，含下载 **2289.03 ms**（按延迟倒数约 0.437 次刷新/s，14315 槽/s，非并发吞吐）。每次 H2D 包含 1 MiB 输入、3100 MiB EVK 和 3437.5 MiB PT，D2H 为 3 MiB；预留显存 5130.16 MiB。独立分阶段上传/计算/下载中位数为 1.37 / 2209.56 / 1.34 ms，计算仍含参数传输。该图不含四次方，不等于纯 GPU 算术时间。当时尚未验证多卡或 A800，后续实测见 [B4.6.1R](baseline.md)。

## 复现密文旋转测试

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

固定样本上，普通 `T_m` 递推的系数最大误差为 `3.22e-5`；改成 `2T_m` 后为 `9.77e-6`（RMS `2.50e-6`），正余弦最大误差 `6.91e-8`。这已接近探针的 `1e-5` 系数阈值，**不能推断完整刷新后的槽误差**。容量分析仍报 `Unknown`。两次线性变换、真实进位、误差合成和连续刷新的独立实验见页首。

V100 同上 5 种拓扑，**5/5 通过**，20 次正常调用和 20 次分阶段调用，两路输出均与 CPU 逐余数一致，关闭后零残留分配。下表只计一个实通道，106 次 KeySwitch 共用一把 310 MiB 的 EVK；每卡每次另上传 36 MiB 系数。多卡计划均有 427 组集合通信。`compute_ms` 来自独立诊断调用，不能从正常调用中直接相减。

| V100 | 执行 / 端到端 (ms) | 诊断 compute (ms) | 参数 H2D 合计 (MiB) | 预留显存合计 (MiB) |
| --- | ---: | ---: | ---: | ---: |
| 单卡 | 460.07 / 465.86 | 451.88 | 346 | 1222 |
| 双卡 P2P | 1212.11 / 1222.10 | 1185.98 | 692 | 3506 |
| 双卡 staged | 2335.00 / 2340.43 | 2325.35 | 692 | 3506 |
| 三卡 P2P | 3229.56 / 3242.62 | 3187.17 | 1038 | 4757 |
| 三卡 staged | 3262.57 / 3268.22 | 3169.55 | 1038 | 4757 |
