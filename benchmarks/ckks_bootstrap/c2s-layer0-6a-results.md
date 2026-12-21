# B4.6.6 / 6a：Q43/P11 的 C2S 首层 Single Hoisting

[实验脚本](c2s_layer0_hoist.py) · [部署核验](verify_c2s_layer0.py) · [CPU、HDS1 和逐次真机记录](c2s-layer0-6a-results.json) · [6b 整数 Oracle](../../tests/test_region_c2s_oracle.py)

**结论：建议继续 6c–6e 的受检首层试验，不直接推广到多层。** 仅把 baby 改成直旋，单卡稳态执行延迟只下降 0.02% / 0.65%（A800 / V100）；在同一算法内共享分解才是主要收益。相对串行基线，Single 分别节省 23.69% / 23.27%，代价是每个 Session 多驻留 648 MiB；短会话未必受益。

## 比较边界

基线 `e512b81`，固定 N=65536、32768 个 pow5 槽、Q43/P11（11/11/11/10）、ks0，物理 Q43 是逻辑层 39。脚本从 `S2CFirst(1.,32,17)` 的实际 typed FHE 模板提取第一层，保留 32 个复数对角线 PT 的原始字节、预旋转、倍率与加法顺序。4 桶 × 8 项，baby 步长单位 1024，3 次 giant `+8192` Horner。**计时包仅一个双分量 Q43 输入、一个双分量 Q43 输出**。独立 CPU 包接续真实的两路 `rescale_last`（删 1038745601 至 Q42），不计入区域计时。没有 QP PT、跨区共享或新 Runtime 指令。

| 方案 | baby | Stage 1 ModUp | 实发 ModUp / ModDown | INTT / NTT | Garner | 推理 launch | 唯一旋转 key / u32 MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| A | 7 次串行 +1024 | 40 | 40 / 20 | 30 / 60 | 60 | 530 | 2 / 216 |
| B | 7 次同源直旋，禁止分解 CSE | 40 | 40 / 20 | 30 / 60 | 60 | 530 | 8 / 864 |
| C | 同 B，默认精确 CSE | 40 | 16 / 20 | 24 / 36 | 36 | 422 | 8 / 864 |

- 额外用原版 `q43.compile_graph(..., 'q43p11', 17)` 构建完整工件 `70728d15…`。在 `manifest['pt_blobs']` 里按 `len(port['basis']) == 43` 取出的 32 条记录（含 SHA、顺序、端口）与链式、直旋两份工件逐项相等；拼接 32 个二进制摘要再取 SHA-256 得 `0ef1f726…`。A 的 Galois 元素顺序与完整工件的 `evks[40:50]` 相同。此交叉核对不计时。
- A、C 使用原版 Stage 2。B/C 共用同一份 `.s1`（`e31c11b1…`）、密钥、PT 和输入。Stage 1 在每次 switch 各生成一条 c1 INTT 和四条 `ModUp → NTT`。默认 `simplify_rns` 的 `canonicalize,cse` 已能共享这些纯算子。B 是消融：仅在私有编译函数命名空间中，在验证后、简化期间给每个分解源 INTT 加不同的临时属性，随即删除；不改变 L0 文件或全局函数，不禁用其他 CSE。B 不是另一个发布选项。
- 检查原始 RNS、简化后 Flow，另从两个 SM 的 HVM1 调度和 HDS1 版本化缓冲区恢复实际依赖。C 有 4 个 digit NTT 值各喂给 **7** 个 inner，另外 12 个各用一次；A/B 各 40 个仅用一次。三者均为 10 次 KS、40 个 digit inner、20 个自同构、32 个 PT unpack、64 次多项式乘法。INTT/NTT 按完整变换计，每个在此后端各发射 rows、cols 两个 kernel。C 减少 60% 的 ModUp，但推理 launch 仅减少 108/530（20.4%）。另有 209 个初始化 dispatch，不计入推理；两卡各 Session 的 Runtime `dispatch_submissions` 均等于 `209 + 10 × 推理 launch`，即 5509 / 5509 / 4429。
- 每把 EVK `2×4×54×65536×4 = 108 MiB`。驻留 key 集合增至四倍，**不是**每次读取的逻辑 EVK 字节也增至四倍。`key_switch_inner` 每个 digit 读取两个分量的 54 行，均为 `40×27 = 1080 MiB/Invoke`，A 复用相同 key 的次数更多。三者 PT 皆为 344 MiB，7 个 slab。逻辑读取量不是测得的 HBM 流量或缓存命中率。

## CPU 精度与阶段耗时

采用公开确定性测试密钥 seed 17、nonce 43、slot seed 41 的 `q34.samples(..., 'mixed')`，含四个复数角点和四个零。为了隔离本层，在模板的实际入口倍率新鲜加密；**不**把该样本当作带 H32 进位的真实 SSE 输出。独立明文参考直接做五层未合并的逆蝶形，不使用对角表或 BSGS。比较复数绝对误差（含虚部），样本门槛 `1e-6`。

| 方案 | Q43 最大误差 / RMS | 外置 rescale 后最大误差 | CPU u32 / u64 单次 Invoke ms | EVK 准备 u32 / u64 s | CPU 编译 u32 / u64 s | CUDA 编译 SM80 / SM70 s |
|---|---|---:|---:|---:|---:|---:|
| A | 2.233112e-9 / 6.276575e-10 | 2.233112e-9 | 1854 / 2041 | 1.42 / 1.57 | 2.86 / 1.46 | 2.47 / 2.45 |
| B | 2.233390e-9 / 6.276538e-10 | 2.233390e-9 | 1944 / 2486 | 4.32 / 4.80 | 2.98 / 1.52 | 1.79 / 1.78 |
| C | 2.233390e-9 / 6.276538e-10 | 2.233390e-9 | 1427 / 1683 | 0.42 / 0.79 | 3.05 / 1.48 | 1.77 / 1.74 |

- 双宽逐余数核对输入、区域输出（各 5,636,096 字）、外置 rescale 输出（5,505,024 字）、全部 PT 和 EVK。B/C 还直接比较输出密文；A 与 B/C 对应不同的带噪计算，不要求密文相同。RN64 bits：输入 `439f69f18a3f6940`，PT `424f88dfd9b8bd7b`，区域出口 `45fef50000800000`，外置 rescale 后 `4420000000000000`（2⁶⁷）。没有改写 scale。
- 两次本地构建的六份 CUDA bundle 摘要及 CPU 输入、输出、尾部摘要一致。表和 JSON 的 host 计时取第二次，独立空 EVK 目录、按 A→B→C 顺序；B 复用 A 两把，C 只校验缓存。Stage 1 构图、编码、序列化和复验合计 A 2.80 s、B 2.84 s，C 复用 B。编译含 IR dump 与参数发布，非单个 pass 耗时；离线工具可能命中 PTX 缓存。CPU 为默认几何、Runtime 工作线程池上限 16，单次结果仅用于对拍，不是稳态速度估计。

## 单卡 u32 驻留真机

每卡 3 轮、每轮 3 个独立 Session，顺序 ABC、BCA、CAB。每次开会话后首调单列，随后 9 次；稳态取每方案 27 次合并的中位数与未缩放 MAD，初始化与首调取三次中位数。预先验包、文件摘要检查和 Python 输出比对不计入。`exec` 是 Runtime Invoke 墙钟扣除末端下载，**包括输入上传**，非纯 kernel 时间；`E2E` 含下载，不含 Session 初始化。每次 H2D、D2H 各 21.5 MiB，无集体通信。每卡参数预算 2 GiB，普通文件挂载，非 pinned。

| GPU / 方案 | 初始化 ms | 首调 exec / E2E ms | 稳态 exec ± MAD ms | 稳态 E2E ± MAD ms | Runtime 峰值 MiB |
|---|---:|---:|---:|---:|---:|
| A800 A | 273.05 | 33.318 / 38.121 | 33.240 ± .020 | 37.425 ± .040 | 1045.03 |
| A800 B | 360.02 | 33.314 / 37.554 | 33.234 ± .041 | 37.424 ± .058 | 1693.03 |
| A800 C | 373.84 | 25.448 / 29.721 | 25.367 ± .012 | 29.564 ± .036 | 1693.03 |
| V100 A | 358.08 | 47.902 / 58.161 | 48.316 ± .317 | 59.528 ± 1.401 | 1045.03 |
| V100 B | 483.16 | 47.081 / 54.803 | 48.003 ± .485 | 57.850 ± 1.151 | 1693.03 |
| V100 C | 467.84 | 36.528 / 43.884 | 37.071 ± .389 | 47.290 ± 1.159 | 1693.03 |

- A800 80GB PCIe LC：`A800_XN`、`gpu9` 单卡，Slurm `6914269`，UUID `GPU-0fe038d4-23e3-ab02-9702-81feb2664783`。A→B 的 exec 只下降 **0.02%**，小于组内 MAD；B→C 下降 **23.67%**。C 相对 A 节省 **7.873 ms（23.69%，1.310×）**，含下载节省 7.861 ms（21.00%）。
- Tesla V100-SXM2-32GB：`188Server`，只选空闲且 ECC 正常的物理卡 2，绑定完整 UUID `GPU-0768eaf5-15f4-6cca-f263-141df9bae9c6`。A→B 的 exec 下降 **0.65%**，差值与组内波动相当；B→C 下降 **22.77%**。C 相对 A 节省 **11.245 ms（23.27%，1.303×）**，含下载节省 12.239 ms（20.56%）。不把 I/O 波动归因于旋转优化。
- 峰值为 Runtime 对该 Session 的设备根缓冲区预留，等于运行中检查到的 `current_vram_bytes`，不含驱动上下文、其他进程或主机 staging。两卡均为 arena 404.25、workspace 32.25、持久表 48.53 MiB，参数槽 560 / 1208 / 1208 MiB。初始化实际装载 A 587,202,560 B（9 次）、B/C 1,266,679,808 B（15 次），稳态参数 H2D 为 0。两卡主表共 18 个 Session、180 次 Invoke，均与各自 CPU u32 Golden 逐余数一致，关闭后 `current_vram_bytes`、`live_allocations`、`quarantined`、`validation_bytes_read` 全为零。
- 预检及重跑：一张空闲 V100 在创建上下文时报未纠正 ECC，未进入推理；A800 首次运行因 Anaconda libstdc++ 缺 `GLIBCXX_3.4.30` 未能载入 Runtime。均不计入。健康 V100 的较早一轮完整对拍也通过，但本地传输脚本在返回后截空 JSON，故单列控制台留下的 9 个 Session 中位数（`sm70_earlier_session_medians_only`），不与有完整逐次记录的重跑混算。该轮 A/B/C 的 Session 中位数再取中位数为 48.416 / 47.622 / 37.314 ms。所有远端临时目录均已清理。

## 决策

1. **长驻留用 C；短会话保留 A。** B 没有可观的稳态优势，却已支付新增 EVK 成本。用 `初始化中位数 + 首调 E2E 中位数 + (次数−1) × 稳态 E2E 中位数` 估算，C 多付的初始化约 100.79 / 109.76 ms，在 A800 / V100 约第 **13 / 9** 次调用抵消。不含离线密钥准备、部署或验包。初始化只有 3 个样本，且 A800 首轮 A/B 分别高达 1109 / 791 ms，不能当成冷启动承诺。
2. **值得做首层 Double 的验证和对照，不代表已经证明 Double 更快。** C 仍有 20 个分量 ModDown；Double 预计降至 5 个，但 digit ModUp 同为 16，并需 QP 乘加、10 把 key、1080 MiB EVK 和 432 MiB PT。相对 C 再增 304 MiB 参数，且改变舍入点。建议先在 6c–d 闭合来源、同桶投影、QP PT 和重载核验，再以 C 为 6e 基线做双宽、双卡型逐余数和精度/显存/延迟对比；若实测没有净收益，优先优化现有 ModDown、NTT 和基转换。这里没有把首层节省比例外推到整次刷新、EvalMod 或网络。

## 6b：独立小环门禁

`tests/test_region_c2s_oracle.py` 的主路径只用 Python 整数，不调用 Hefra 编译器、Runtime 或 NTT。另用 `tests/oracle` 的纯 Python 分 limb NTT 算术，在相同带噪密文和 EVK 上对三种算法分别逐余数核对。N=32，4 桶 × 4 项，Q 为四素数 68 bit、P 为两素数、两个 HYBRID digit。使用负循环卷积、带噪 RLWE 密文、切向逆自同构秘密的带噪 EVK；独立核对逐行 EVK 相位、CRT 投影、pow5 方向、每个乘积及最终明文。每项误差按 PT 系数 1-范数放大，单次 inner 噪声预算为 `N Σ floor(Dⱼ/2) / P`（Dⱼ 为 digit 模积），c1 舍入再付 `||s||₁ floor(P/2) / P`，双分量另计 c0。先证无回绕再比较整数，不把算法间的舍入差异当作失败。

Reference / Single / Double 的 digit ModUp 为 12 / 8 / 8，分量 ModDown 为 12 / 12 / 5。Double 保留同桶 c0，仅从 c1 投影并重新分解，零桶直接合入，最后一次双投影。固定种子 3、17、71 中，最终解密相位相对理想多项式的最大系数误差按算法分别为 48981 / 23736 / 15353（输出倍率 2³⁴）；这是小环样本，不是 Q43 槽误差或算法优劣的证明。

规格检查从实际执行的 Double 表达式反向恢复带重数的 `(来源, 净槽移, PT 身份, PT 净槽移)`，对照独立展开的串行 Horner。保留合法的整桶求和重排和模 16 等价步长。互换两个非零桶的步长、EVK、两路自同构并重算所有摘要，能通过局部检查，仍因净项不符被拒。另测同型来源、错桶、错位 PT、P 倍数、非规范 Q/P 行、digit、方向、投影、域、倍率和 QP 逃逸等。它不是 Gate 1B 或通用 RNS 翻译验证器。

## 回归记录

- 下列独立 Oracle 命令 **40 passed**。在 `HEFRA_TEST_NATIVE=1` 下另以完整 Q43 工件跑过 `tests/test_s2c_real.py`，包括重绑定投影负例，4 项通过。
- `check_merge_gate.py --role benchmark --target ckks_bootstrap --base-ref e512b81 --run-benchmarks` 显式传入本次 4 个 L2 文件（专项授权的 Oracle 不属于该角色的路径门禁）：单元测试 256 项、跳过 104 项、无失败；hoisted 共存构建与原 `run.py` 回归均通过。

## 复现

在源码树根目录，使用启用 `canonicalize,cse` 的默认构建、可用的离线 CUDA 12 工具链（`HEFRA_NVCC`、`HEFRA_PTXAS`）和足够大的 `TMPDIR`。导出目录必须为空，缓存与导出分开。

```bash
uv run --locked --with pytest python -m pytest -q tests/test_region_c2s_oracle.py
HEFRA_JOBS=4 uv run --locked --offline hefra --build-only
uv run --locked --offline python benchmarks/ckks_bootstrap/c2s_layer0_hoist.py \
  --cache-dir "$TMPDIR/cache" --report-json "$TMPDIR/host.json" \
  --export-dir "$TMPDIR/pack" --targets targets/1x_a800_pcie.toml targets/1x_v100_pcie.toml
```

只验 CPU 可省略 `--export-dir` 和 `--targets`。将可信导出包送到临时目录，在包目录执行（完成后取回 JSON 并清理）。A800 加载 `anaconda3/2023.09 compiler/gcc/12.2.0 nvidia/cuda/12.2`，并显式预加载 GCC 12 的 libstdc++（仅 module load 仍可能命中 Anaconda 的旧版本）。V100 先核实空闲且无未纠正 ECC 错误，`$UUID` 为完整的 `GPU-…`。`$RT` 指向各机的 CUDA Runtime DSO。

```bash
srun -p dzagexclu12 -w gpu9 --gres=gpu:1 --time=00:15:00 \
  env LD_PRELOAD=/public/software/compiler/gcc-12.2.0/lib64/libstdc++.so.6 \
  python3 -ISu verify_c2s_layer0.py --runtime-lib "$RT" --sm 80 --rounds 3 --repeat 9 --report-json sm80.json
CUDA_VISIBLE_DEVICES="$UUID" python3 -ISu verify_c2s_layer0.py \
  --runtime-lib "$RT" --sm 70 --rounds 3 --repeat 9 --report-json sm70.json
```

所有结果限研究用途，`numerical_status` 与 `conditional_status` 均为 `Unknown`。小环、样本精度和全局 Q‖P 位数均不证明安全性、尾部误差或完整刷新质量。
