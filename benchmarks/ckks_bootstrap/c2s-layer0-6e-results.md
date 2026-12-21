# B4.6.6 / 6e：Q43/P11 首层 Double Hoisting 实测

[构建与 CPU Golden](c2s_layer0_double_exec.py) · [单卡验包与实测](verify_c2s_layer0_double.py) · [统计脚本](summarize_c2s_layer0_double.py) · [原始逐次记录与汇总 JSON](c2s-layer0-6e-results.json) · [6a 基线](c2s-layer0-6a-results.md) · [回归](../../tests/test_region_c2s_exec.py)

**建议进入 6f，按层验证后再决定 6g，不因本层结果直接替换全网策略。** 与同场 C 相比，D 的稳态 exec 在 A800 / V100 分别减少 **26.27% / 21.67%**，含下载仍减少 **22.59% / 21.13%**。三轮同卡对照方向一致。代价是每会话多驻留 **304 MiB 参数**、Runtime 峰值多 **407.25 MiB**。有足够显存的常驻首层值得继续推广验证；不支持把 Phase 3 融合作为本层继续实验的前置条件，也没有证明短会话或所有层均应使用 D。

## 边界与工作量

基于 `b5fc38b`。N=65536，32768 个 pow5 槽，Q43/P11，HYBRID 11/11/11/10，ks0。输入/输出均为双分量 Q43 NTT 密文。4 桶 × 8 项，步长单位 1024。沿用 6a 的 A（串行）、C（直旋 + 共享分解）原脚本，重做双宽 CPU 和双 SM 包；A/C 的输入、区域输出、外置 rescale 输出各自 SHA-256 均与 6a 一致。**速度比主表用同场 C，不把不同批次的测量混算。**

D 从 `compile_stage1(..., region_candidates=[DoubleHoist()], allow_research=True)` 完整生成真实工件 `c1fecd84…`，非占位 PT。Stage 2 每次重开并通过 Gate 1B，在简化前沿 `verify_lifts` 的实际 SSE 出口调用相同的 `recover`。研究选项 `c2s0_only=True` 只把这段 SSA 的入口 CT 换作参数，出口为真实 rescale 前的 pack；不产生裁剪版 Stage 1 工件。全图路径临时区分区内定义，CSE 后复查 CT 边界和所有内部使用，再移除标记。单卡路径之外的 QP PT 分片尚未定义，显式拒绝多 rank。

- `HEFRA_RNS_EMBED_P=17` 仅追加到直接 RNS ABI，80 B / `indices` 偏移 24 不变。B 行逐行乘 `∏P mod q`，P 行全零。CPU AOT 特化常量；CUDA 对有序 Montgomery radix 表累乘，并在最后恢复 canonical 值。无需 ModUp、重构、NTT 或倍率调整。HVM1 继续用现有 HAL 调度和 HDS1 绑定，不增设 VM opcode；CUDA 静态入口 `hefra_embed_p_u{32,64}`，2 个常量、4 个绑定、禁止就地写。
- QP 明文没有额外 P 倍数。只从 `consume_qp_plaintexts` 取逐件核验的不可变快照，检查规范余数后写入私有暂存，不按原路径二次取数。32 个 PT 的 Q 前缀逐件等于 A/C；D 覆盖 C 的全部 8 把 EVK，再加两把 giant key。非零桶只投影 c1 并重分解，保留该桶 c0，末尾双分量投影；不把不对称状态装入 CT。

| 方案 | ModUp / ModDown | INTT / NTT | Garner | EmbedP | 推理 launch | EVK 把数 / MiB | PT MiB / slab |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 40 / 20 | 30 / 60 | 60 | 0 | 530 | 2 / 216 | 344 / 7 |
| C | 16 / 20 | 24 / 36 | 36 | 0 | 422 | 8 / 864 | 344 / 7 |
| D | 16 / 5 | 6 / 18 | 21 | 2 | 322 | 10 / 1080 | 432 / 8 |

从 HVM1 推理范围和展开的 HDS1 实际记录计数。各方案另有 209 次初始化 dispatch；每个 Session 的 Runtime `dispatch_submissions` 分别为 5509、4429、3429，即 `209 + 10 × 推理 launch`。每个完整变换有 rows / cols 两次发射。D 比 C 少 36 个变换、15 次 Garner 和 15 次 ModDown，多两次 EmbedP，净少 100 次发射（23.70%）。C/D 均有四个 digit 各扇出 7 次，其余 12 个各用一次。三者均有 40 个 digit inner、20 次自同构、32 次 PT unpack、64 次乘法、72 次加法；D 把更多运算移到 54 行。EVK **驻留**不同，按逻辑 inner 端口计算的读取量仍均为 1080 MiB/Invoke，未测 HBM 流量或单核耗时。

## CPU 双宽、独立参考与倍率

与 6a 同样使用公开测试密钥 seed 17、nonce 43、`q34.samples(41, 'mixed')`，含四个复角点和四个零。在真实入口倍率新鲜加密，不是带稀疏升基进位的 SSE 样本。独立明文参考做五层未合并逆蝶形，不调用 BSGS 或对角表构造。另一个 CPU 包对各自 Q43 输出执行真实两路 `rescale_last`，删除 1038745601 至 Q42，不计入区域时间。表中误差是复数模长，包含虚部。

| 方案 | Q43 最大 / RMS | Q42 最大 | CPU Invoke u32 / u64 ms | EVK 准备 u32 / u64 s | CPU 编译 u32 / u64 s | CUDA 编译 SM80 / SM70 s |
|---|---:|---:|---:|---:|---:|---:|
| A | 2.233112e-9 / 6.276575e-10 | 2.233112e-9 | 2029 / 2225 | 1.59 / 1.73 | 2.96 / 1.67 | 2.01 / 2.38 |
| C | 2.233390e-9 / 6.276538e-10 | 2.233390e-9 | 3364 / 1741 | 4.76 / 6.40 | 3.51 / 1.98 | 2.05 / 2.59 |
| D | 2.233213e-9 / 6.276546e-10 | 2.233213e-9 | 1610 / 4595 | 2.18 / 3.82 | 4.09 / 4.55 | 4.78 / 3.53 |

- 每个算法 u32 扩宽后与 u64 的输入、Q43 输出（各 5,636,096 字）、Q42 输出（5,505,024 字）、全部 EVK 和 PT 逐余数一致。不同算法的旋转、噪声和舍入点不同，不比较密文字节。D 的 u32 输入 / 输出 / 尾部摘要前缀为 `6dc28410` / `7a5294a6` / `c09e6abf`。RN64 bits：入口 `439f69f18a3f6940`，PT `424f88dfd9b8bd7b`，出口 `45fef50000800000`，尾部 `4420000000000000`（2⁶⁷）。GPU 验包固定相同端口倍率，Invoke 只传密文余数，不声称设备另行返回倍率。
- D 完整工件单独构建约 24.36 s（进程墙钟，含启动与重载）；本次 host JSON 的 `D_reopen` 为复用该完整工件重新验控的 0.238 s，不是构建时间。A/C 局部工件各 2.63 / 2.57 s。CPU 计时只取一次，主机有内存压力，**不用来判定 CPU 性能优劣**。编译含参数和 IR dump，按 A→C→D 复用已校验 EVK 与离线缓存，不是独立冷启动或单 pass 耗时。曾因本地磁盘不足中断，正式记录使用工作区内私有 tmpfs 作临时目录，部署仍是普通文件挂载。
- N=64 test-only 复用同一素数目录、前 32 个样本。区域双宽均对独立逆蝶形最大误差 `4.478523e-11`；用 6b 相同投影规则、独立 Python 整数 CRT/逐 limb NTT、实际带噪输入与 EVK 对拍全部 5504 个输出余数。另跑**完整** Q6→Q24 bootstrap，双宽逐字一致，`max |y−Re(x)| = 8.028752e-4`，含 R32 正弦曲率，不能与首层误差混用。

## 同场单卡 u32 驻留

两台各只用一张卡，3 轮独立 Session 顺序 **ACD、CDA、DAC**；每个 Session 首调单列，其后 9 次稳态。初始化和首调为三个值的中位数，稳态为合并 27 次中位数 ± 未缩放 MAD。`exec` 为 Invoke 墙钟扣除最终下载，含输入上传；`E2E` 含下载，不含初始化、预验包和 Python 对拍。普通文件挂载，非 pinned，参数槽预算 2 GiB/卡，未使用 CUDA Graph 或新融合。

| 卡 / 方案 | 初始化 ms | 首调 exec / E2E ms | 稳态 exec ± MAD ms | 稳态 E2E ± MAD ms | Runtime 峰值 MiB |
|---|---:|---:|---:|---:|---:|
| A800 A | 415.01 | 33.586 / 37.823 | 33.515 ± .021 | 37.662 ± .027 | 1045.03 |
| A800 C | 900.36 | 25.843 / 30.057 | 25.653 ± .019 | 29.805 ± .030 | 1693.03 |
| A800 D | 836.91 | 19.063 / 23.303 | **18.915 ± .007** | **23.072 ± .028** | 2100.28 |
| V100 A | 311.43 | 46.866 / 54.727 | 48.113 ± .819 | 58.657 ± 2.173 | 1045.03 |
| V100 C | 531.30 | 37.274 / 46.271 | 37.220 ± .280 | 47.370 ± .796 | 1693.03 |
| V100 D | 555.34 | 28.324 / 35.629 | **29.155 ± .599** | **37.362 ± 1.542** | 2100.28 |

| D 对照 | 省 exec ms / 降幅 / 加速 | 省 E2E ms / 降幅 / 加速 | 中位数模型回本调用数 | 逐轮配对估算 |
|---|---:|---:|---:|---:|
| A800 vs C | 6.738 / 26.27% / 1.356× | 6.733 / 22.59% / 1.292× | 1 | 31、1、26 |
| A800 vs A | 14.600 / 43.56% / 1.772× | 14.590 / 38.74% / 1.632× | 29 | 34、29、18 |
| V100 vs C | 8.066 / 21.67% / 1.277× | 10.008 / 21.13% / 1.268× | 3 | 8、8、3 |
| V100 vs A | 18.959 / 39.40% / 1.650× | 21.295 / 36.30% / 1.570× | 12 | 14、12、14 |

- 按 `初始化 + 首调 E2E + (n−1) × 稳态 E2E` 取 D 不慢于对照的最小正整数 n；分别代入各项中位数和每轮对应 Session 值。**不能据 A800 的 1 次宣称冷启动优势**：C 初始化三次为 1104、900、317 ms，D 为 1310、837、488 ms。差异受文件缓存、顺序和机器状态影响，逐轮配对相对 C 至多约 31 / 8 次。回本估算不含离线制钥、构建、部署与校验。V100 上传下载波动不应归为投影优化。
- 历史 6a A/C exec 为 A800 `33.240 / 25.367`、V100 `48.316 / 37.071` ms。本轮 C 相对历史分别高 1.13% / 0.40%。若只以历史值为分子，D 对历史 C 为 1.341× / 1.272×，对历史 A 为 1.757× / 1.657×。
- Runtime 设备根预留（不含驱动、主机 staging、其他进程）：A/C/D 参数槽 560 / 1208 / 1512 MiB，arena 404.25 / 404.25 / 512.75 MiB，workspace 32.25 / 32.25 / 27 MiB，持久表均 48.53 MiB。**预算只限制参数，D 总预留超过 2 GiB。** 初始化 9 / 15 / 18 次文件加载；稳态参数 H2D 为零，每次密文 H2D、D2H 各 21.5 MiB，无集体通信。18 个 Session、180 次 Invoke 全部与各自 CPU u32 Golden 逐字相等；关闭后 `current_vram_bytes`、`live_allocations`、`quarantined`、`validation_bytes_read` 全为零。
- A800_XN：Slurm `6916199`，`gpu9`，`GPU-d1478fd5-11f8-819b-4814-12f6f88fe0fa`；188Server：Tesla V100-SXM2-32GB 物理 2，`GPU-0768eaf5-15f4-6cca-f263-141df9bae9c6`，空闲、ECC 开启、未纠正 volatile/aggregate 均 0，完整 UUID 下 `cuCtxCreate`、同步和销毁通过，测试后仍为 0。两端均从本次 `runtime/` 新目录构建，DSO SHA-256 见 JSON，取回文件后核对摘要并清理了两个远端目录。

## 决策与复现

继续 6f 时先对下一层及反向 S2C 单独重验 Witness、QP PT、同桶投影、舍入误差和参数预算。只有在整图驻留或流式开销、全链解密精度均可接受时才推进 6g。若新增 EVK/PT 导致反复装载，保留 C；短会话也要考虑 A。Phase 3 可优先研究剩余基转换、NTT 和 QP 乘加流量，不能从此实验推断融合收益或整网加速。研究工件 `numerical_status` 和 `conditional_status` 均为 `Unknown`，不是密钥安全、尾部误差或刷新精度保证。

本地默认构建，设 `TMPDIR` 为有足够空间的独立临时目录；`HEFRA_NVCC` 指向此次同步的 SDK（本次用 188Server CUDA 12.2.140 前端），`HEFRA_PTXAS` 为本地 12.9.86，PTX 仅作离线中间文件。SM70/80 CUBIN 均经未放宽的 `audit_cuda_cubin`；再次编译 D 两个 bundle 与部署包逐字相同。

```bash
HEFRA_JOBS=4 uv run --locked --offline hefra --build-only
uv run --locked --offline python -m benchmarks.ckks_bootstrap.c2s_layer0_double_region "$TMPDIR/q43.s1" --q43
uv run --locked --offline python -m benchmarks.ckks_bootstrap.c2s_layer0_double_exec \
  --region-s1 "$TMPDIR/q43.s1" --cache-dir "$TMPDIR/cache" --report-json "$TMPDIR/host.json" \
  --export-dir "$TMPDIR/pack" --targets targets/1x_a800_pcie.toml targets/1x_v100_pcie.toml
```

两端仅同步各自 SM 的包目录及共享参数、脚本和 manifest。分别 `cmake -S runtime -B rt -DCMAKE_BUILD_TYPE=Release -DHEFRA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$SM` 并构建 `test_rns_cpu test_rns_cuda`。A800 使用 GCC 12.2、CUDA 12.2.91；登录节点 glibc 2.17，构建期临时头用 Linux `SYS_memfd_create` 和标准 seal 定义补齐声明，保留原密封调用；旧 ELF 头补 `EM_CUDA=190`、`SHF_COMPRESSED=2048`，无驱动登录节点链接测试程序时允许 DSO 留待运行节点解析 `libcuda.so.1`。在各自新临时目录执行：

```bash
# A800 加载 anaconda3/2023.09 compiler/gcc/12.2.0 nvidia/cuda/12.2
srun -p dzagexclu12 -w gpu9 --gres=gpu:1 --time=00:15:00 \
  env LD_PRELOAD=/public/software/compiler/gcc-12.2.0/lib64/libstdc++.so.6 \
  python3 -ISu pack/verify_c2s_layer0_double.py --sm 80 --runtime-lib rt/libhefra_runtime.so --report-json sm80.json
# V100 先做空闲、ECC、cuCtxCreate 预检，UUID 为完整 GPU-…
CUDA_VISIBLE_DEVICES="$UUID" python3 -ISu pack/verify_c2s_layer0_double.py \
  --sm 70 --runtime-lib rt/libhefra_runtime.so --report-json sm70.json
# 取回两份 JSON 后在本地汇总
python benchmarks/ckks_bootstrap/summarize_c2s_layer0_double.py \
  "$TMPDIR/host.json" sm80.json sm70.json results.json
```

回归：`HEFRA_TEST_NATIVE=1`、`HEFRA_Q43_S1` 指向完整 D 工件，运行 `test_region_c2s_{exec,lowering,oracle}`、`test_stage2_{ks_storage,pt_width}`、`test_s2c_real` 共 **157 passed**。另含 `test_stage2_cuda.py` 离线部分合计 **168 passed**，未选其 6 项本地 GPU oracle。独立 Runtime CTest **9/9**；两台实际 GPU 上本次 DSO 的 `test_rns_cpu`、`test_rns_cuda` 都通过（双宽，N 至 65536）。另用基线 `b5fc38b` 的 Stage 2 Python 源码生成无区域 `x+x` 双宽 CPU HFR0，与当前生成物逐字相同，在新 Runtime 成功重放。
