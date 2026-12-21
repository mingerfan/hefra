# B4.6.4：32768 个复数槽的非交互式刷新

[原生配方与信任边界](../../docs/roadmap/boot/B4.6.4-s2c-first.md) · [16 个真机配置及摘要](q34-results.csv) · [前一版完整刷新](ks-results.md) · [独立 SSE 研究](sse-results.md)

**K17/R512 在主样本上的最大复数槽误差为 `8.0195e-6`。** 单次调用从 Q6、logical level 3、`2^40` 出发，经过 S2C → H32 切入 → 联合居中升基 → 切回 → C2S → 双支密文 EvalMod → 合并，在 Q14、logical level 11 返回，真实 scale bits 是 `4310000000000000`（`2^50`）。两端均是 `ks0` 的两分量密文。无客户端中途参与，不是把 B4.6.3 的升基原语当刷新。

## 数值

- N=65536，Q34/P9，P2 切入、固定原分区切回，主秘密为测试客户端的稠密三元样本（seed 17、实际重量 43724），不是历史 H192。`numpy.random.default_rng(41)` 先生成所有实部，再生成所有虚部，均匀 `[-.5,.5]`；前四槽换成四个角点，随后四个换为零，nonce 43。每个倍率独立走 `fhe.bootstrap` 和 `bench-ckks-bootstrap-s2c`，不是手工拼接的 RNS 图。两种倍率使用同一输入密文和同一批 12 把 EVK。
- 两个配方各用**同一 `.s1`** 编译两种宽度。实际输入 786432、输出 1835008 个余数；两种格式的输入、359 个 PT、12 个 EVK、全部 CPU 输出逐字扩宽一致，scale bits 完全相同。GPU 按各自的 CPU HVM1 全余数结果验收。误差比较在客户端解密后进行，不把跨格式一致性当精度证明。

| 配方（D30/DA3） | 最大复误差 | RMS | 最大实部 / 虚部 | 四角最大 / 零槽最大 | 理想正弦曲率 / 相对正弦剩余误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| K16/R128 | 7.0971e-5 | 2.6822e-5 | 5.051e-5 / 5.062e-5 | 7.097e-5 / 5.294e-7 | 7.099e-5 / 1.558e-6 |
| K17/R512 | 8.0195e-6 | 2.0886e-6 | 6.170e-6 / 6.507e-6 | 4.598e-6 / 1.332e-6 | 4.437e-6 / 5.083e-6 |

理想正弦逐实分量为 `R sin(2πx/R)/(2π)`。表末是相对输入、相对实际解密值的两个独立全槽最大复距离，不能直接相加当实测误差。R128 主要受正弦曲率限制；R512 明显减轻曲率，但对相位噪声更敏感。剩余项同时含多项式逼近、对角线编码、切换、重缩放等影响，未宣称它全来自某一种运算。K 与 R 一并改变，不是单因子实验。

额外固定同一把主秘密，K17/R512 CPU 满槽压力样本如下。`corners` 重复四角，`zeros` 全零；其余为同样含角点和零的混合输入。没有删异常值。`--automatic` 在 seed 23 的槽输入选中 level 11，双宽结果与显式目标相同。另测入口 scale `426fffffffffffff`（略低于 `2^40`）、首选 radix2 不可用后回退、目标 10 和缓存重载，返回真实 `Q13@2^50`，不是再次加密。

| 槽模式 | nonce | 最大误差 | RMS |
| --- | ---: | ---: | ---: |
| zeros | 44 | 4.6686e-6 | 1.2516e-6 |
| corners | 45 | 9.0737e-6 | 4.6027e-6 |
| mixed，槽 seed 23 | 46 | 7.4193e-6 | 2.0896e-6 |
| mixed，槽 seed 71 | 47 | 6.8606e-6 | 2.0914e-6 |

另用双宽 CLI 重跑 `corners`，K16/R128 最大误差 `7.2146e-5`，K17/R512 复现上表结果。这些样本通过 `<1e-4`、`<1e-5` 两档门槛，不代表所有密钥或全部准入输入有该精度。H32 在底层不回绕时允许 `|I|=16`；K16 不覆盖所有非零端点残差。模数并集在 1770 bit 预算内，但稀疏秘密、双向相关 EVK 和实际失败概率未独立认证。数值与条件状态均 `Unknown`。测试密钥可公开复现，不用于部署。

## 真机方法

与 [1R](baseline.md) 同一 Runtime，普通文件挂载、async、每卡参数槽预算 8192 MiB。每个配置新开 Session，首调一次，稳态三次取中位数，全部比对，关闭后分配、隔离、当前显存和验证读取计数为零。16 配置共 **64 次常规调用**，另四个单卡驻留配置独立采样 CUPTI，不把 trace 延迟混入表。V100 使用空闲物理 2、2/3；A800 限 Slurm `gpu9`。作业 6910761 完成 u64 三个常规配置并保存结果，随后独立 trace 的空闲检查因上一轮利用率采样未清空而退出；6911148 重新申请并完成该 trace。6911174、6911184 完成 u32 单卡和双卡。传输时用系数或常数压缩并在远端离线还原 NTT，按内容摘要检查实际完整 PT、EVK 和 CPU 夹具；**执行时没有 PT 压缩**。部署 verifier 只需随包 M2 API、标准库和独立 Runtime。

时间单位为 ms。执行段含实际输入、推理期间的参数上传和通信，第二个数字再含输出下载，不含编译、EVK 准备、验包和 Session 初始化。CSV 同时记录初始化、首调、MAD、源/加载/通信、显存和摘要。三次采样不能支持细小差异的统计结论。

| 完整刷新 | V100 执行 / 含下载 | A800 执行 / 含下载 |
| --- | ---: | ---: |
| K16/R128 u32 resident | 344.01 / 348.73 | 249.92 / 253.84 |
| K16/R128 u64 resident | 561.53 / 567.30 | 374.81 / 378.67 |
| K17/R512 u32 resident | **344.04 / 350.51** | **250.93 / 254.59** |
| K17/R512 u64 resident | 561.70 / 574.39 | 376.38 / 380.36 |
| K17/R512 u32 streaming | 803.76 / 807.09 | 690.80 / 692.52 |
| K17/R512 u64 streaming | 1781.98 / 1787.59 | 1234.96 / 1238.02 |
| K17/R512 u32 resident ×2 P2P | 697.03 / 708.07 | 242.24 / 245.05 |
| K17/R512 u32 resident ×2 host-staged | 1793.98 / 1797.06 | 1546.45 / 1547.89 |

- 单卡 u32/u64 分别 914/1828 MiB EVK、1792.5/3585 MiB PT、42/77 个驻留槽，初始化加载 2706.5/5413 MiB，稳态参数 H2D 为 0。输入 3/6、下载 7/14 MiB。预留 3453.85/6907.70 MiB。流式改为 14 个槽、预留 1789.35/3450.70 MiB，每次重新加载全部参数。K17/R512 u32 驻留初始化 V100/A800 848.28/722.77，首调执行 361.83/248.09。
- 两卡 u32 的 EVK 按实际 digit 投影成 458:456 MiB；每卡加载完整 1792.5 MiB PT slab，合计初始化 4499 MiB。每卡预留约 3146.82 MiB。P2P 每次 3001.75 MiB，其中 86 次 ReduceScatterMod 占 1990 MiB（66.3%）；host-staged 下/上行 3870.25/4234.75 MiB。V100 两卡约慢一倍，A800 P2P 只比单卡缩短约 3.5% 的执行段，且初始化更贵。
- 与 Q28/P3 相比，逻辑 KeySwitch 从 177 次降至 125 次，其中 relin 从 98 次降至 44 次，rot、conj 保持 76、3 次，另增 2 次 cross。唯一 EVK 从 10 把增至 12 把，但 u64 EVK 从 2717 降至 1828 MiB；PT 从 3437.5 增至 3585 MiB，参数合计从 6154.5 降至 5413 MiB。
- 旧 Q28/P3 无 SSE 固定 compact，u64 resident、同一代 Runtime 的 V100/A800 为 745.28/483.30，最大误差 `2.315e-3`，仅剩 logical level 2。新 K17/R512 同宽为 561.70/376.38，约 1.33×/1.28×；换 u32 后相对旧图约 2.17×/1.93×。两图入口层、数值范围、nonce、模数、分解、输出层不同；是完整方案的对照，不声称 SSE 单独带来这些收益。也不能直接对比另一个系统不同秘密分布与执行栈的历史延迟。
- 本地首次显式 Stage 1（含 PT 编码）约 16 s；表中 `s1_reload_s` 是 GPU 导出前复用已生成工件的重载时间，CLI 从头运行则该字段包含生成和重载。密钥准备混合冷生成和缓存复核，CPU 计时不是 GPU 稳态。K17/R512 CPU 编译 u32/u64 约 15.0/6.1 s，单次 Runtime 调用 22.63/17.81 s，含 Session 的墙钟约 23.33/19.16 s。CPU 缩宽多了真实格式转换及文件发布；不能从 GPU 的 u32 加速外推 CPU。

## 独立 CUPTI 分段

`q34_trace.py` 解码匹配 bundle 的 HVM1 初始化、HDS1 活跃缓冲区版本和跨密钥方向；从真实依赖切分，按调用点与 GPU 活动关联，不按时间等分。四份均有 8015 个 kernel、两次 I/O 复制，零掉事件、未关联活动、未分类 kernel 或 kernel 重叠。表为所选第二次 Invoke 的 GPU kernel 区间并集（ms），不含复制和主机等待。计数固定为 `1658 / 22 / 14 / 37 / 2227 / 4036 / 21`。

| GPU | S2C | 切入 | 升基 | 切回 | C2S | 双支 EvalMod | 合并 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V100 u32 | 20.502 | 0.142 | 0.416 | 2.752 | 128.907 | 183.103 | 0.430 | 336.252 |
| A800 u32 | 15.994 | 0.145 | 0.312 | 1.955 | 87.611 | 129.418 | 0.288 | 235.723 |
| V100 u64 | 34.914 | 0.213 | 0.642 | 4.479 | 214.273 | 295.696 | 0.737 | 550.953 |
| A800 u64 | 22.445 | 0.186 | 0.450 | 3.026 | 137.154 | 197.872 | 0.443 | 361.577 |

A800 u32 中 EvalMod 的共享、实支和虚支分别约 2.21、63.54、63.67 ms；C2S 和 EvalMod 合计约 92%。双向切换及升基约 1%，不能以其孤立微基准代表完整刷新。优先研究变换和多项式开销，单实支需另立输入契约。

## 复现

从仓库根执行。使用足够大的磁盘 `TMPDIR`，不要将多 GiB 的临时 PT 落在小 tmpfs。CUDA 导出需目标兼容的编译工具；一次按一个 SM 和一种驻留策略分包，输出目录必须为空。

```bash
uv run --locked hefra benchmarks/ckks_bootstrap/q34.py \
  --recovery 128 512 --cache-dir /data/q34-cache --report-json /data/q34.json
uv run --locked hefra benchmarks/ckks_bootstrap/q34.py \
  --automatic --pattern corners --nonce 45 --cache-dir /data/q34-cache
uv run --locked hefra benchmarks/ckks_bootstrap/q34.py \
  --recovery 512 --cache-dir /data/q34-cache --export-dir /data/q34-sm70 \
  --targets targets/{1x_v100_pcie,2x_v100_pcie,2x_v100_pcie_staged}.toml \
  --parameter-residency resident --parameter-budget-bytes 8589934592
```

A800 单卡使用 `targets/1x_a800_pcie.toml`；双卡同 [B4.6.2](ks-results.md) 在编译端用 `_m2_target` 生成 SM80 的 P2P 或 host-staged TOML。上述 CLI 每次都实际跑双宽 CPU，并且为所选目标导出两宽；本次双卡真机只执行 u32，用 `--case` 选择。授权并检查 GPU 后，从独立部署目录执行：

```bash
python3 -ISu verify.py --runtime-lib /path/libhefra_runtime.so --repeat 3 \
  --case q34_r512_u32_1x_v100_pcie --report-json results.json
HEFRA_TRACE_INVOKE=2 HEFRA_TRACE_GPU=1 HEFRA_TRACE_EVENTS=1048576 \
  HEFRA_TRACE_FILE="$PWD/refresh.pftrace" python3 -ISu verify.py \
  --runtime-lib /path/libhefra_runtime.so --repeat 1 \
  --case q34_r512_u32_1x_v100_pcie --report-json trace-results.json
```

分析时回到编译端运行 `uv run --locked python -m benchmarks.ckks_bootstrap.q34_trace refresh.pftrace /data/q34-sm70/q34_r512_u32/1x_v100_pcie/model.hefra`。trace 不带 bundle 摘要，必须配对实际使用的文件。CSV 的聚合记录在 case 名中额外标记了驻留策略。
