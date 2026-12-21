# B4.6.1R：原生 CKKS 刷新执行基线

**结论。** 在本次 N=65536、32768 个复数槽的固定样本上，全驻留后单卡刷新执行中位数 V100 **718.08 ms**、A800 **483.12 ms**。A800 双卡 P2P 为 **433.77 ms**，八卡反而增加到 **2206.92 ms**。固定密钥投影与驻留已解决这组图的稳态 EVK 上传问题；单卡接下来应看 NTT 和 KeySwitch 算术，多卡应看分片归约。不要用这些时间预测改变 P、digit、密钥分布或配方后的速度。

本报告对应[同步后计划](../../docs/roadmap/boot/B4.6.2-plan.md)的 1R，基于 `d09917d`，含 `origin/main@abc33bc` 与 MLIR wrapper 生命周期修复。只改 Benchmark，不改编译规则、Runtime、CUDA 或密钥生成。大环仍是 B4.5 私有白盒图，**不是**公共 `fhe.bootstrap` 新增配方。未实现紧凑 EVK 源、可变 P、SSE 或 ResNet-20。所有刷新仍为 `Unknown`。

## 验收口径

- 与新包匹配的独立 Release Runtime，CUDA 12.2、SM70/SM80 原生镜像，`BUILD_TESTING=ON`，Profiler/CUPTI 编入但常规调用不启用。模型用 CUDA 12.2 生成 PTX、12.9 `ptxas` 汇编。V100-SXM2 32 GiB 只用空闲物理 2/3，全 UUID 限定；物理 1 有其他作业，三卡包只离线。A800 80 GB PCIe LC 按 Slurm 分配，`gpu9` 作业 `6910457`（回放）、`6910467`（大环单卡与诊断）、`6910474`（连续刷新、双卡）、`6910479`（八卡）、`6910480`（全宽），均 `COMPLETED 0:0`。TOML 名字不是设备实测型号或链路带宽。
- 常规每配置一个 Session，首调一次、稳态三次，**每次逐余数比较全部 CPU 输出**；检查 Runtime 实测流量与 HVM1、HCG1 对应，关闭后 `live_allocations=current_vram_bytes=quarantined=0`。32 项基础回放、16 项小环驻留/挂载、35 项大环、[52 项全宽原语](wide.md)，共 **135 个配置、540 次调用**。按测试行统计，包含相同程序在不同预算或挂载方式下的重复对照。另有 4 组阶段诊断（普通和分阶段 Session 各 4 次），2 组 CUPTI（各 2 次），不混入常规样本。
- `steady_exec_ms` 含输入、参数读取与上传、提交、通信和结果收集，不含末端 D2H。`steady_end_to_end_ms` 另含输出下载，不含客户端、传输到服务器或 Session 打开。下表均为中位数，MAD 为三次执行与中位数的绝对偏差的中位数，不是置信区间。服务器和文件系统不同，尤其 A800 用共享存储，流式耗时不宜跨机比较算力。
- 编译端按同一 `.s1`、输入、CPU 金标、EVK 和物理格式更换 Stage 2 选项。各拓扑 PT 可按 rank 重排，不能按文件名推断数学差异。传输部署包时可复用相同文件或从测试种子重建 EVK；PT 在部署前恢复为完整文件。实际运行前按 SHA-256 检验。不存在 GPU 压缩消费或中间客户端刷新。

## 1. 同步前后的小环回放

`N=1024`，一次调用 `0 → Boot → 2 → x⁴ → 0 → Boot → 1`，默认 streaming。三个 CPU 输出与旧版相同，最大槽误差依次 `3.749e-8 / 3.624e-8 / 4.084e-8`。单位 ms，旧列取 `b802258` 历史真机，并非同一天的配对测量。

| 拓扑 | V100 旧 → 新 | A800 旧 → 新 |
| --- | ---: | ---: |
| 单卡 | 95.49 → 88.84 | 93.18 → 100.72 |
| 双卡 P2P | 339.64 → 121.25 | 412.90 → 154.88 |
| 双卡 staged | 501.04 → 506.97 | 624.28 → 608.09 |
| 八卡 P2P | — | 6704.46 → 612.21 |
| 八卡 staged | — | 2254.71 → 2222.25 |

双卡 P2P 实测总 H2D / 卡间字节为 `134807552 / 130613248`；八卡 `238026752 / 918888448`，均与同步后静态预测相同。八卡 HCG 有 2858 条 transfer，158 条分片归约；不是 2858 次所有类型的 DMA 总数。八卡 staged 的集合 D2H / H2D 为 `681893888 / 712286208` B。新八卡虽较旧 P2P 快，仍慢于新单卡。

其余基础回放：u32/u64 ModRaise，V100 单/双卡、A800 单/双/八卡，多卡覆盖两种传输；N=8 Dense/Chain，V100 单/双卡、A800 单卡。N=8 单卡 CUDA 实际加载如下（B）：

| 图 | 完整 EVK 源 | streaming 初始化 / 每次 | resident 初始化 / 每次 | auto 两槽初始化 / 每次 | 两槽推理中重复加载 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 161920 | 0 / 175552 | 175552 / 0 | 23360 / 457856 | 305664 |
| Chain | 97152 | 0 / 110784 | 110784 / 0 | 23360 / 263552 | 176128 |

上表加载包含 23360 B 其他参数。V100 单/双卡 P2P 上另对 resident（每卡预算 200000 B）、两槽 auto 分别验证文件与锁页，加载计划及总 H2D 不变。两槽时驻留其他参数，密钥反复重载；这与不限槽不是同等预算。不限槽且预算 200000 B 时 auto 与 resident 的单卡程序相同；Dense 显式 resident 只给 110784 B 时在编译端拒绝，未改为流式。

## 2. 大环单卡

`N=65536`，u64。前三行 Q24/P8，同一把密钥串行八次或同源 29 把密钥；后两行 Q28/P3，25 层刷新。每格为 **执行 / 含下载**，单位 ms。

| 图 | V100 文件流式 | V100 文件驻留 | A800 文件流式 | A800 文件驻留 |
| --- | ---: | ---: | ---: | ---: |
| rotate | 34.63 / 53.58 | 6.85 / 14.60 | 18.05 / 24.22 | 4.98 / 9.63 |
| reuse | 56.19 / 65.00 | 27.52 / 35.71 | 30.80 / 35.74 | 19.59 / 24.24 |
| bank | 616.80 / 631.38 | 57.40 / 82.82 | 2358.89 / 2370.80 | 38.06 / 45.47 |
| refresh | 1944.10 / 1945.42 | 718.08 / 725.53 | 6987.17 / 6987.93 | 483.12 / 487.69 |
| twice | — | 1463.68 / 1468.25 | — | 975.60 / 977.32 |

`refresh` 只执行一次原生刷新，177 次逻辑切换。`twice` **同一调用**真实执行 `0 → Boot → 2 → x⁴ → 0 → Boot → 2`，356 次切换、三个输出；不是两次独立计时相加或并发吞吐。四次方结果 scale bits `4310000002f7fff4`，不是入口 `4310000000000000`，第二次刷新消费前者。三个最大复数槽误差 `0.00231470 / 0.00219435 / 0.00285915`，尚未达到 `1e-5`。两卡型单卡连续图各驻留 7485.5 MiB、预留 10631.66 MiB，稳态输入/输出 1/7 MiB；执行 MAD 分别 13.69 / 0.02 ms。

编译机记录（秒，单次观察，磁盘缓存与并行工作影响时间）：`refresh` Stage 1 + 重载 21.74、10 把测试 EVK 冷准备 13.23、CPU 编译 11.60、CPU 调用 28.69、SM70 流式编译 12.77；`twice` 分别 40.91、1.45（同密钥缓存复核）、11.57、63.07、228.30。不能把缓存复核记成冷生成。两图完整参数源分别 6537.5 / 7868.5 MiB，其中 EVK 均为 3100 MiB。

### 完整 refresh 的参数调度

| 单卡与挂载 | 初始化 ms | 首调执行 ms | 稳态执行 ms（MAD） | 每卡参数槽 / 总预留 MiB | 初始化 / 每次参数 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| V100 streaming 文件 | 241 | 1885 | 1944.10 (18.27) | 2844.5 / 4747.16 | 0 / 6154.5 |
| V100 resident 文件 | 1606 | 719 | 718.08 (0.38) | 6154.5 / 8057.16 | 6154.5 / 0 |
| V100 auto 8 GiB 文件 | 1552 | 719 | 718.22 (0.03) | 6154.5 / 8057.16 | 6154.5 / 0 |
| V100 auto 3 GiB 文件 | 874 | 1332 | 1328.41 (1.83) | 3033 / 4935.66 | 2970.5 / 3184 |
| V100 streaming 锁页 | 118 | 1037 | 1031.42 (0.38) | 2844.5 / 4747.16 | 0 / 6154.5 |
| V100 resident 锁页 | 681 | 738 | 719.92 (0.28) | 6154.5 / 8057.16 | 6154.5 / 0 |
| V100 auto 3 GiB 锁页 | 378 | 947 | 941.84 (0.03) | 3033 / 4935.66 | 2970.5 / 3184 |
| A800 streaming 文件 | 260 | 11160 | 6987.17 (4.85) | 2844.5 / 4747.16 | 0 / 6154.5 |
| A800 resident 文件 | 7361 | 483 | 483.12 (0.02) | 6154.5 / 8057.16 | 6154.5 / 0 |
| A800 auto 3 GiB 文件 | 3167 | 4898 | 3804.22 (854.78) | 3033 / 4935.66 | 2970.5 / 3184 |
| A800 streaming 锁页 | 128 | 701 | 701.07 (0.02) | 2844.5 / 4747.16 | 0 / 6154.5 |
| A800 resident 锁页 | 560 | 484 | 482.89 (0.00) | 6154.5 / 8057.16 | 6154.5 / 0 |

- V100 等预算：8 GiB 下 streaming / resident / auto 分别 1875.55 / 718.08 / 718.22 ms；3 GiB 下 streaming / auto 为 1869.94 / 1328.41 ms。前表 V100 streaming 未另设预算，三份 streaming `.hefra` 逐字节相同。8 GiB auto 和 resident 也逐字节相同。3 GiB auto 在初始化加载 14 项（含全部 2717 MiB 投影 EVK），推理加载 57 项，并非全驻留。
- 锁页必须先分配并读入、校验**完整 6537.5 MiB 源**，这部分不在 Session 初始化内。V100 三组前置耗时 24.13 / 24.63 / 24.45 s，A800 两组 13.82 / 23.44 s，含首设备上下文准备。锁页时 Runtime `file_bytes_read=0` 不等于 H2D 为零。驻留后换锁页基本不影响稳态。不能按稳态收益推断单次部署更快。
- 同步前 V100 的 2286.16 ms 包含完整 3100 MiB EVK。同步后每次流式 EVK 2717 MiB、其他参数 3437.5 MiB；另有 1 MiB 输入、3 MiB 输出。resident 只是把 71 项加载移至初始化。**EVK 文件仍未缩小**，原始 3100→2717 MiB 的差别不能再计入 2a 的稳态收益。

## 3. 多卡完整 refresh，文件驻留

所有 rank 合计加载量与通信用 MiB。预留是 Runtime 计划的每卡资源，不是 `nvidia-smi` 进程峰值。列中的 P2P 与 staged 对应不同部署包，二者稳态参数上传均为零。

| 拓扑 | 执行 P2P / staged ms | 含下载 P2P / staged ms | 每卡预留 P2P / staged | 打开时参数 | 每次 P2P | 每次 staged D2H / H2D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V100 ×2 | 1366.14 / 3173.97 | 1370.95 / 3176.63 | 7007.10 / 7007.10 | 9592 | 6137 | 8293 / 8462 |
| A800 ×2 | 433.77 / 2730.42 | 434.74 / 2731.45 | 7007.10 / 7007.10 | 9592 | 6137 | 8293 / 8462 |
| A800 ×8 | 2206.92 / 14315.73 | 2208.56 / 14317.28 | 5967.04 / 5991.05 | 29221.5 | 45195 | 31863 / 32997 |

双卡 EVK 初始化各 1475 / 1242 MiB，八卡 `[590,357,295,295,295,295,295,295]`，合计仍为 2717 MiB。其他参数涉及多卡副本，八卡合计 26504.5 MiB。八卡每次 P2P 的 **42665 / 45195 MiB** 来自 177 条 `ReduceScatterMod`，占 94.4%，另有 2788 条 transfer。这是调度分类与总通信计数器核对后的**字节占比**，不是耗时占比。A800 双卡比单卡少约 49 ms，但 Session 打开本次为 14.34 s；不要只按卡数选择部署方式。

## 4. 阶段诊断和独立 Profiler

文件流式 / 驻留的上传、计算、下载中位数（ms）：V100 `1.77 / 2179.68 / 1.45` 和 `1.36 / 718.60 / 8.37`；A800 `1.24 / 6570.57 / 0.79` 和 `1.22 / 482.02 / 4.51`。诊断边界会同步，流式 compute 包含参数文件和上传，不与正常计时相加减。

独立全驻留 CUPTI 各录预热后的一个 Invoke：各 78706 个事件，零丢失、零未关联活动；`profile_outputs.render(..., gpu=True)` 无完整性问题。两者均 **13112 个 kernel，2 次拷贝、4 MiB**。下表为设备区间而非正常计时，NTT 含正逆变换的行、列 kernel，ModUp 还含两次共享实现的 ModRaise；分类不把所有 NTT 都算作 KeySwitch。

| 单卡 | Trace Invoke ms | kernel 时间并集 | NTT + INTT | 1133 次 inner | 1135 次 ModUp | 354 次 ModDown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V100 | 737.94 | 704.91 | 351.26 | 129.75 | 58.76 | 29.66 |
| A800 | 499.78 | 464.17 | 254.88 | 62.78 | 45.49 | 23.32 |

**后续选型**：先用 2a 验证紧凑文件、直接生成与 CPU 索引的无损性，看准备和存储；2b–d 再比较影响 NTT、inner 及多卡归约的可变 P/digit、同源复用和分解策略。不要把文件变小、单次投影和跨调用驻留视为三次相同的延迟收益。

## 最小复现

在仓库根目录，CUDA 编译器须支持目标 SM。大图用有充足空间的磁盘临时目录，每次用新的空导出目录。用 `--cases twice` 单独复现连续图；`--profile rotation --cases rotate reuse bank` 复现前三个图。不同预算/模式分别导出，比较 `stage1_digest`、输入、CPU 输出、EVK 摘要及 scale bits。小环和 ModRaise 的导出命令见[同步计划](../../docs/roadmap/boot/B4.6.2-plan.md)。

```bash
mkdir -p build/boot-r/tmp
export TMPDIR="$PWD/build/boot-r/tmp" OPENBLAS_NUM_THREADS=1
uv run --locked python benchmarks/ckks_bootstrap/run.py --profile candidate --cases refresh \
  --cache-dir build/boot-r/cache --export-dir build/boot-r/resident \
  --parameter-residency resident --parameter-budget-bytes 8589934592 \
  --targets targets/1x_v100_pcie.toml targets/2x_v100_pcie.toml targets/2x_v100_pcie_staged.toml
# 3 GiB 混合：--parameter-residency auto --parameter-budget-bytes 3221225472
uv run --locked hefra benchmarks/ckks_bootstrap/strategy_demo.py --export-dir build/boot-r/two \
  --parameter-residency auto --num-slots 2 --targets targets/1x_v100_pcie.toml
```

单卡 A800 用 `targets/1x_a800_pcie.toml`。上述大环多卡 SM80 用现有 M2 测试工具生成同样的测试 mesh（不是运行期依赖）：

```bash
PYTHONPATH=tests uv run --locked python - <<'PY'
from pathlib import Path
from test_m2_multigpu_golden import _m2_target
for ranks in (2, 8):
    for transport in ('p2p', 'host_staged'):
        print(_m2_target(Path('build/boot-r'), 80, ranks, transport))
PY
```

在部署机单独构建 Runtime（示例 SM70，A800 改为 80）。锁页需 CUDA Driver、足够主机内存及系统锁页额度，不自动回退。以下假定已按授权绑定空闲设备，`pack` 为完整可信包；普通验证只需标准库和独立库，不依赖源码树。阶段诊断需 `BUILD_TESTING`，独立追踪还需 [CUPTI 与本版 Profiler](../../docs/runtime-profiler.md)。

```bash
cmake -S runtime -B build/rt -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DHEFRA_ENABLE_CUDA=ON -DBUILD_TESTING=ON -DHEFRA_ENABLE_PROFILER=ON -DHEFRA_ENABLE_CUPTI=ON
cmake --build build/rt --target hefra_runtime -j4
pack=build/boot-r/resident
verify=(python3 -ISu "$pack/verify.py" --case n65536_refresh_1x_v100_pcie \
  --runtime-lib build/rt/libhefra_runtime.so)
"${verify[@]}" --repeat 3 --report-json file.json
"${verify[@]}" --repeat 3 --pinned --report-json pinned.json
"${verify[@]}" --repeat 3 --phase-timing --report-json phases.json
HEFRA_TRACE_INVOKE=2 HEFRA_TRACE_EVENTS=1048576 HEFRA_TRACE_GPU=1 HEFRA_TRACE_FILE="$PWD/refresh.pftrace" \
  "${verify[@]}" --repeat 1 --report-json instrumented.json
```

`planned_init_by_rank` / `planned_infer_by_rank` 是按 HVM1 中每条 `param.load_slot_async*` 和源 `spans` / `rank_spans` 计算的分项，不是假造的单卡硬件计数器；与 Runtime 总字节及加载数核对。`reload_bytes` 是同一阶段内同一 `(rank, 参数序号)` 首次之后的重复读取。`slot_bytes_per_rank` 限制的是投影槽容量总和，不含 arena、workspace、persistent tables 或主机锁页源。
