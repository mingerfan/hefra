# 单机 CUDA 异步调度：复测与结果解释

实现契约见 [Stage 2 §3.4](../roadmap/v0/03-lowering-spec.md) 和 [Runtime §1.3、§三](../roadmap/v0/04-runtime-spec.md)。下面区分三个问题：编译器是否允许重叠，通信是否真的异步，最终是否更快。

前两组历史数据是 **VM 单线程提交**，比较的是同步与异步通信。后文单独比较同一异步包在单线程与[多线程提交（Runtime §2.4）](../roadmap/v0/04-runtime-spec.md)下的表现。

当前多卡包在设备端完成密文归集，`steady_exec_ms` 包含归集与等待，不含最终下载；`steady_end_to_end_ms` 保留含下载的口径。下文历史测量基于当时的分片返回 ABI 和 `invocation_wall_ns`，不可直接与新主指标比较。新接口与验收见 [arranger 接入记录](arranger-compat.md)。

## 复测

```bash
# 编译机：使用目标 SM 的工具链。输出目录须为空，跨编译器版本不要共用缓存。
uv run --locked python tests/test_m2_multigpu_golden.py --export-multigpu wide \
  --target-sm 80 --wrong-sm 70 --m2-ranks 4 8 --m2-compute --m2-outputs --no-fuse
uv run --locked python tests/test_m2_multigpu_golden.py --export-multigpu b1 \
  --target-sm 70 --targets 2x_v100_pcie --suite b1 --catalogs single --no-fuse

# 分别将 wide、b1 复制到相应机器。LIB 是独立 Release CUDA Runtime 的路径。
python3 -IS wide/test_m2_multigpu_golden.py --verify-exported wide \
  --runtime-lib "$LIB" --repeat 7 --report-json wide.json
python3 -IS b1/test_m2_multigpu_golden.py --verify-exported b1 \
  --runtime-lib "$LIB" --repeat 15 --report-json b1.json
nsys profile --trace=cuda --sample=none --cpuctxsw=none --export=sqlite -o b1-trace \
  python3 -IS b1/test_m2_multigpu_golden.py --verify-exported b1 --runtime-lib "$LIB" --repeat 3
```

- 对 V100 的 M2 验收使用 `--target-sm 70 --wrong-sm 80 --m2-compute`，省略 `--m2-ranks` 以覆盖默认的 2/3 卡和 1/2 卡预取。`--case` 仅用于单案例 profiling，会跳过负向打开检查。
- `m2_compute` 从最终 HVM1 回放 Fence 槽版本，检查 U、C 互不依赖且共同先于最后的加法；检查 `host_staged` 时还要求 U 先于 C 提交。它不是耗时断言。`test_session_multi_gpu` 另有反向门闩：生产者等候独立 kernel 开门，而 VM 在连续三次 P2P 调用之后才提交开门 kernel。若恢复宿主等待或丢失整组完成信号，测试会失败。
- 从 Nsight 导出的 SQLite 取 `CUPTI_ACTIVITY_KIND_MEMCPY.copyKind=10` 的 P2P 区间，与 `CUPTI_ACTIVITY_KIND_KERNEL` 中同一传输源卡或目标卡上 `shortName` 对应 `StringIds.value='hefra_coeff_to_ntt_u64'` 的区间求交。把所有非空交集按开始时间排序、跨卡合并重叠区间后再求总长度，不累计匹配对数，不把归约内部 `add_partial` 算成独立计算。

## 一次双 V100 实测（B1，N=32768，P2P）

基线 `169ac27` 与新编译器分别从空缓存生成包。两包的 CUBIN 和参数索引摘要相同，均为 3811 个 HDS 站点、100 次集合通信；HVM1 从 559 条变为 891 条。使用同一验证脚本，按旧、新、新、旧顺序各开一个 Session，每次预热 1 次后采样 15 次。计时取 `invocation_wall_ns` 增量，含 VM、传输和结束 drain，不含构建、open、初始化和解密。交叉组合各另测一轮。

| 编译器 | Runtime | 稳态样本数 | 中位数（ms） |
|---|---|---:|---:|
| 旧 | 旧 | 30 | 293.18 |
| 新 | 旧 | 15 | 287.24 |
| 旧 | 新 | 15 | 143.26 |
| 新 | 新 | 30 | 139.24 |

四组最大绝对误差均为 `3.709e-9`；每次 P2P 为 `359137280` B，Session 两卡合计预留 `576199488` B（不是进程峰值）。旧版两轮中位数分别为 304.05、254.17 ms，新版为 139.64、138.85 ms。只凭这次测量不能给调度器单独归因一个固定百分比。

单独抓取的时间线（含预热，各 4 次调用）中，上述 P2P 与 NTT 的去重相交时长从 0 增至 5.262 ms，新版三次稳态分别为 1.238、1.536、1.170 ms。交叉测试表明，端到端收益主要来自取消逐组宿主等待，不能把节省的全部时间解释为 DMA 与 kernel 重叠。

## 其余边界

V100 和 A800 共 34 个矩阵案例，每例 1 次预热、7 次稳态均与 CPU 和整数 Oracle 逐位相同。4/8 卡按真实分片验收，不代表更多卡必然更快。例如 8×A800 的小尺寸 `m2_01_u64` 实测 P2P 38.71 ms，`host_staged` 15.00 ms；而 `m2_compute_u64` 为 8.48 和 9.40 ms。通信方式由 Plan 指定，不自动切换。

大模型 `test_full_n32768_scaling[stage3b-2]` 是离线编译和包校验，不是 GPU 性能数据。它有 62607 个 HDS 站点、956 次集合通信；共享前沿和安全合批后共 6132 条 HVM1 指令，低于当时的 8192 条限制。后续扩容与实测见 [arranger 兼容性验收](arranger-compat.md)。

## 多线程提交复测（相同 HVM1，仅替换 Runtime）

对照为 `a140e8e` 的单线程异步 Runtime。两侧均用 CUDA 12.2 构建 Release，按上面的验证命令在同机同一份导出包上执行 **旧、新、新、旧**，每轮新开 Session，预热 1 次。矩阵每轮 `--repeat 11`，B1 每轮 `--repeat 15`；下表分别合并同一版本的 22 或 30 个稳态样本再取中位数。差值是耗时变化，负值表示更快。新版本同时调整了空闲事件复用及 Progress 轮询间隔，不能把差值单独归因于线程数。

| 设备 | 用例 | 传输 | 单线程 ms | 多线程 ms | 变化 |
|---|---|---|---:|---:|---:|
| 8×A800 | `m2_compute_u64` | P2P | 8.198 | 5.927 | −27.7% |
| 8×A800 | `m2_compute_u32` | P2P | 8.658 | 5.932 | −31.5% |
| 8×A800 | `m2_compute_u64` | host_staged | 9.353 | 5.613 | −40.0% |
| 8×A800 | `m2_compute_u32` | host_staged | 8.689 | 6.036 | −30.5% |
| 8×A800 | `m2_01_u64` | P2P | 34.377 | 33.030 | −3.9% |
| 8×A800 | `m2_01_u32` | P2P | 35.093 | 35.151 | +0.2% |
| 2×V100 | `m2_compute_u64` | P2P | 2.087 | 2.979 | +42.8% |
| 3×V100 | `m2_compute_u64` | P2P | 2.533 | 3.195 | +26.1% |
| 2×V100 | B1 `single` | P2P | 143.485 | 149.201 | +4.0% |

- A800 使用 Slurm 单节点 8 卡，覆盖 4/8 卡 16 例。V100 机器共 4 卡，GPU 0 报 `CUDA_ERROR_ECC_UNCORRECTABLE`，用 `CUDA_VISIBLE_DEVICES=1,2,3` 覆盖 1/2/3 卡 18 例。两端 CUDA CTest 均为 9/9；上述 34 例逐位正确、每端 6 个负向打开检查均通过。新旧稳态传输字节数相同，B1 最大绝对误差均为 `3.709e-9`。
- A800 15/16 例中位数降低；V100 仅 7/18 例降低（含不启用 Worker 的单卡对照）。`host_staged` 的集合通信仍然同步；该路径加速不能解释为通信线程收益。小卡数 P2P 不应假定可加速。
- 另抓双 V100 B1 的 Nsight Systems 时间线（预热加 3 次稳态）。从首个 H2D 到最后一个 D2H，`cuLaunchKernel` 的 14076 次调用分布在两个提交线程，4888 次 `cudaMemcpyPeerAsync` 和 4496 次归约核 `cudaLaunchKernel` 都在同一独立通信线程，`cuEventQuery` 在第四个线程；基线的计算和通信调用共用同一线程。这验证了线程分工，不是 GPU 并行度的证明。

### V100 退化定位：CPU 调频与按 rank 串行的首尾传输

`188Server` 是双路 Xeon E5-2650 v4，GPU 位于 NUMA 0，CPU 使用 `intel_cpufreq` / `schedutil`。复用上述两个 Release 库和导出包，将**整个测试进程**限制在物理核 0–11，`set_mempolicy(MPOL_BIND, {0})` 约束新分配的内存；不要求文件页缓存或驱动分配都在该节点。用 `uclampset -m 0`（默认）和 `-m 1024`（提高本进程调度利用率下限，不是锁频）各测两轮。顺序为默认旧/新、提高新/旧，再反序；每轮新 Session，预热 1 次。下表取无 profiler、无插桩的 `invocation_wall_ns` 增量中位数，每格矩阵 162 次，B1 26 次。与上表的放置及样本数不同，不能跨表相减。

| P2P 用例 | 默认旧 → 新 ms | 耗时变化 | 提高下限旧 → 新 ms | 耗时变化 |
|---|---:|---:|---:|---:|
| 2×V100 `m2_compute_u64` | 1.929 → 2.837 | +47.1% | 1.875 → 2.089 | +11.4% |
| 3×V100 `m2_01_u64` | 2.245 → 3.240 | +44.3% | 2.157 → 2.243 | +4.0% |
| 2×V100 B1 `single` | 137.114 → 140.520 | +2.5% | 136.489 → 138.132 | +1.2% |

**为什么拆线程会变慢？** 单线程连续提交，拆开后每个 Worker 短时工作、等待前驱、睡眠，单核利用率变低。该机器上仅改变调度提示就消除了两个矩阵案例约 76% 和 91% 的新旧绝对差距。另在提交点插入 2048 次串行依赖整数加法作为 CPU 执行速度探针：双卡上传处直接提交、默认 Worker、提高下限 Worker 的中位耗时分别为 722、1860、986 ns；三卡通信处为 750、1675、838 ns。探针不是硬件频率计，调度提示也可能影响任务放置。证据支持 CPU 调频/调度是主要放大因素，不能从 CUDA API 变慢直接推断驱动内部锁竞争，也不能据此把 A800 和 V100 的差异只归因于 GPU 型号。

**双卡 `m2_compute` 的时间花在哪里？** 在新代码的直接提交和 Worker 路径使用相同的 50 µs 轮询及事件复用策略，单独用宿主时间戳分段（两轮各 71 次稳态，无 Nsight）。分界是最后一次输入 `cuMemcpyHtoDAsync` 返回、第一次输出 `cuMemcpyDtoHAsync` 进入，不是 DMA 完成点；各段独立取中位数，不能精确相加。

| 路径 | 开始至上传返回 ms | 中段 ms | 输出至结束 ms | 总计 ms |
|---|---:|---:|---:|---:|
| 直接提交 | 0.474 | 0.861 | 0.612 | 1.953 |
| Worker | 1.269 | 0.617 | 0.960 | 2.823 |

- 另用 Nsight Systems 抓取 7 次稳态。每次两卡合计 78 个 kernel 和 2 次 P2P，kernel 累计设备时间 0.291 → 0.290 ms，P2P 0.022 → 0.022 ms。从首个 H2D 开始到最后一个 D2H 结束，扣除跨卡合并的 kernel 和 memcpy 区间，两卡都没有这两类活动的时间从 1.809 增至 2.293 ms。Profiler 会扰动提交，只用这组数据区分设备工作与间隙，不用它估算无插桩时的退化百分比。
- 中段反而缩短。`python-core/stage2/_native_vm.py` 的 `hal.upload_rank` 从第二次上传起都等待槽 1，再覆盖槽 1，独立 rank 之间也要等上一张卡发布；`runtime/src/c_api.cpp` 的 `view_io()` 对每次下载立即 `await`，下一张卡不能提前提交。普通 HostView 用可分页内存，`Async` 也可能耗费显著的宿主拷贝时间。最终 `drain()` 在这两条路径上中位数均不足 2 µs，并不是差距所在。
- **仅限诊断的反事实实验，未改正式语义**：在已确认输入独立、下载仅用于最终返回的矩阵样例中，同卡上传保持 FIFO，跨卡上传后 Join，下载全部发出再由 invoke 收尾等待。固定 CPU/内存的两轮测试中，双卡默认 Worker 降到 **1.780 ms**，提高调度下限后为 **1.488 ms**；三卡分别为 2.838、2.030 ms。输出逐位一致，传输字节不变。I/O 和 CPU 调度的收益重叠，不能相加。正式实现应由编译器证明独立性，在任何宿主消费、跨阶段复用和返回前保证完成，不能全局忽略 `wait` 或删除 `await`。
- **三卡小消息**：每次只有 7936 B P2P，却有 124 次 peer copy。独立插桩测得 6 个通信组的宿主 enqueue 回调耗时合计中位数从 1.056 增至 1.618 ms；只有一个后台线程按原顺序提交全部任务时，端到端为 2.289 ms，接近直接提交的 2.261 ms，而每卡 Worker 加通信线程为 3.167 ms。这里主要是频繁的小提交，单改首尾 I/O 不够。
- **B1**：每次有 100 个通信组、110 次 staging 分块。另一组插桩中，参数源读入 staging 的累计宿主时间约 81 → 93 ms，而等待旧 staging 读者累计仅 0.028 → 0.071 ms；这些时间与设备执行、其他线程重叠，不能直接当成端到端损失。单独扩事件池 64 → 256 没有稳定收益。尚不能把剩余差距归因于单个锁或 CUDA 驱动。
- **其他对照**：双卡 `m2_compute` 单轮 41 次稳态中，Worker 默认 2.791 ms，轮询从 50 改回 1000 µs 为 2.763 ms，关闭同设备事件优先复用为 2.817 ms。两项均未复现约 0.9 ms 的差距；不能由此断言长尾或其他负载不受影响。

`uclampset` 仅用于诊断，不应由库修改宿主机策略。当前证据不支持为解决这次退化而引入通用 Ready Queue。

## 独立计算计时与并行上传

上文的宿主 API 分段只用于定位问题，**不是**排除首尾 DMA 后的计算耗时。当前版本使用 `-DBUILD_TESTING=ON` 构建测试 Runtime，**在验证端**加 `--phase-timing`：

```bash
uv run --locked python tests/test_m2_multigpu_golden.py --export-multigpu timed \
  --target-sm 70 --wrong-sm 80 --m2-compute --no-fuse
python3 -IS timed/test_m2_multigpu_golden.py --verify-exported timed \
  --runtime-lib "$LIB" --phase-timing --repeat 21 --report-json timed.json
```

- 正常 Session 的 `invoke_ms` 等于 `steady_end_to_end_ms`，来自预热后 `invocation_wall_ns` 的增量；`steady_exec_ms` 来自 `execution_ns` 的增量，仍含输入上传。两者不插入新同步。
- 诊断时另开 Session，执行**同一包、同一完整入口**。验证器只接受本测试的直线程序，检查上传前缀及其 Join、唯一终端下载。私有测试入口在最后一个输入上传后 drain 并打点；正式接口在结果就绪后才计下载。每个诊断样本以本次 `execution_ns` 增量扣除本次从入口到输入 drain 完成的时间，得到 `compute_ms`；绝不拿不同调用的中位数相减。保留尾部 VM 收尾、drain、设备归集、EVK/参数读取与传输、通信和等待，不是 kernel 用时之和。
- `upload_ms` 截至输入 drain 完成；`download_ms` 是本次终端下载阶段。逐次复核完整输出、总流量、分派数、参数加载及读取量。各阶段保留 `*_samples_ms`，多段 CKKS 按段取中位数再求和。诊断同步切断了上传与预取的重叠，**不可相加还原正常 `invoke_ms`**。
- 以下两组及旧版 ResNet-20 数据来自 `69f43c0`：当时在导出端加 `--phase-timing`，通过另一个 `*.phases.hefra` 的三个同步入口测量，`steady_exec_ms` 当时等于 `invoke_ms`。新 ABI 要求完整结果一次交付，不再生成部分入口。

### 先比较提交策略，再只替换上传依赖

两次实验各按 A/B/B/A 顺序重开 Session，丢弃每个 Session 首轮，合并两轮取中位数。V100 使用健康卡 1/2/3，CPU 0–11、内存绑定 NUMA 0、默认调频；A800 使用单节点 Slurm。每格 V100 矩阵 42 个样本、A800 矩阵 30 个、B1 26 个。以下均为 P2P，负数代表耗时降低。

**第一组：固定原始串行上传包，比较 `a140e8e` 和多线程 Runtime。** A800 16/16、V100 11/18 个矩阵用例的独立计算中位数降低（V100 含单卡对照）。两版的 Progress 轮询、事件复用也有差异。之前双卡 `0.861 → 0.617 ms` 的宿主提交间隔不代表实际计算加速 28%。

| 用例 | 直接提交 `compute_ms` | Worker `compute_ms` | 变化 |
|---|---:|---:|---:|
| 2×V100 `m2_compute_u64` | 0.983 | 0.946 | −3.7% |
| 3×V100 `m2_01_u64` | 2.202 | 2.634 | +19.7% |
| 2×V100 B1 `single` | 142.933 | 149.786 | +4.8% |
| 8×A800 `m2_compute_u64` | 5.461 | 4.543 | −16.8% |
| 8×A800 `m2_compute_u32` | 6.337 | 4.698 | −25.9% |

**第二组：固定 Worker Runtime，比较串行上传与[逐 rank 上传后 Join](../roadmap/v0/03-lowering-spec.md)。** 重新编译后，除 HVM1/HIM1 外各节摘要、上传之后的调度和下载调用均一致。独立上传用时在全部 33 个多卡矩阵用例和 B1 中降低。单卡代码未变，不把波动算作优化。两组对照独立采样，不跨组相减。

| 用例 | `upload_ms` 前 → 后 | 变化 | `invoke_ms` 前 → 后 | 变化 |
|---|---:|---:|---:|---:|
| 2×V100 `m2_compute_u64` | 1.429 → 0.967 | −32.3% | 2.861 → 2.250 | −21.4% |
| 3×V100 `m2_compute_u64` | 1.460 → 0.739 | −49.4% | 3.427 → 2.517 | −26.6% |
| 2×V100 B1 `single` | 0.935 → 0.647 | −30.8% | 146.043 → 144.790 | −0.9% |
| 8×A800 `m2_compute_u64` | 1.832 → 0.940 | −48.7% | 6.472 → 6.041 | −6.7% |
| 8×A800 `m2_compute_u32` | 1.314 → 0.576 | −56.2% | 6.088 → 5.523 | −9.3% |
| 4×A800 `m2_01_u64` | 0.191 → 0.138 | −27.9% | 8.615 → 9.821 | +14.0% |

上传更快不保证整次调用都更快。最后一例单独交叉复测，每版 4 轮、每轮 81 次稳态，上传仍降低（0.200 → 0.144 ms），`invoke_ms` 仍增加（8.691 → 9.369 ms，+7.8%），原因尚未确定。矩阵 34 例均逐位一致，两台机器各 6 项负向打开检查通过，B1 最大绝对误差 `3.709e-9`。

## 大负载：完整 B3 ResNet-20

[分段 ResNet-20](../../benchmarks/resnet20_staged/README.md)，`N=32768`、`S=16384`、`single/u64`、激活次数预算 3、`--no-fuse`，默认种子的一张 32×32 合成图片。七段均在 CUDA Session 上执行，六次刷新使用上一段实际解密结果。下表对每段分别合并稳态样本取中位数，再将七段相加，单位秒。`compute` 由独立分段包测得，包含参数加载和通信；`invoke` 另测原包，包含每段输入输出。**均不含六次宿主刷新、编译、打开、预热和校验，不是整图交互墙钟时间**。

双卡同一 P2P 包（已并行上传），仅换 `a140e8e` 与 Worker Release 库，按旧、新、新、旧顺序，每轮每段预热 1 次、稳态 2 次，每版每段共 4 个样本。V100 限 CPU 0–11、NUMA 0、默认调频，使用健康卡 1/2；A800 走 Slurm `gpu9` 两卡、16 CPU，挂载文件先复制到节点本地 tmpfs，避免共享文件系统干扰。两端都保留运行期参数读入和 H2D，不跨机器归因于 GPU 型号。

| 硬件 | `compute` 直接 → Worker | 变化 | `invoke` 直接 → Worker | 变化 |
|---|---:|---:|---:|---:|
| 2×A800 | 8.592 → 7.690 | −10.5% | 8.614 → 7.692 | −10.7% |
| 2×V100 | 10.522 → 10.855 | +3.2% | 10.548 → 10.782 | +2.2% |

A800 七段计算中位数都下降，`stage2a`、`stage3a`、`stage3b` 分别省 223、202、200 ms。V100 最大的计算增量是 `stage3b`（+135 ms），不能用首尾传输解释。双卡两版逐段密文 SHA-256 一致，最大绝对误差 `4.2223e-9`；CKKS 与多项式明文 top-1 均为 4，精确 ReLU 为 2。此测试不衡量训练模型准确率。

**增加线程与增加 GPU 是两个问题。** 当前库的单卡路径仍直接提交；每段预热 1 次、稳态 3 次，A800 单卡任务分配 8 CPU。单卡默认 `compute` 为 A800 3.942 s、V100 4.263 s。另将单卡 `stage2a`、`stage3a` 的参数槽上限从默认计划实际分配的 61 调成与双卡相同的 28，分别测得 4.412 s、4.796 s；此时双卡 Worker 的耗时仍是单卡的 1.74、2.26 倍。单卡默认与限槽时每图参数 H2D 分别是 13.616、16.257 GiB，说明限制参数槽会增加重载，但不是双卡负扩展的全部解释。所有配置的逐段密文摘要一致。

双卡每图七段外部输入合计 38 MiB，输出 7 MiB；**另有 32.406 GiB 的参数 H2D**（EVK 26.465 GiB，明文 5.941 GiB）。按 HVM1 加载序列和 PARAM_INDEX 计算的流量与运行期文件读量、H2D 计数一致。3413 个集合通信组实际传输 18.873 GiB P2P，其中 1702 个 `AllReduceMod` 占 15.888 GiB（84.2%）。字节数不是耗时占比，不能直接推算缓存或通信优化的收益。

**编译边界**：默认双卡计划在 `stage2a` 超出 64 个 Fence 槽。本次只给 `prepare_segment` 的 `stage2a`、`stage3a` 传 `num_slots=28`，限制的是每卡参数槽，不是修改 VM 限制。其余段默认。更宽的尝试未进入执行：3×V100（`num_slots=18`）与 4×A800（13）的 `stage2a` 分别有 11181、14881 个 VM 块操作；8×A800 默认 `stem-stage1a` 已有 8435 个，均超过 8192 的编码前检查。4 卡改为 14 个参数槽则先触及 Fence 槽上限。这些是给定计划的编译结果，不是多卡性能数据。
