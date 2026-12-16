# Hefra Runtime Profiler

从一次 `hefra_session_invoke` 看 VM 发出了什么、哪个任务为什么还不能提交、设备实际上在执行什么。采集、关联及原生 Perfetto `.pftrace` 导出都在独立 C++ Runtime 内完成。Python 负责启动、选择要记录的调用及事后分析，不在调度热路径上。

## 一条命令采集

下文的 `hefra` 在源码树中可写作 `uv run --locked hefra`。运行脚本前按 [README](../README.md) 初始化源码环境。先用小规模 CPU 模型试跑：

```bash
hefra profile benchmarks/bsgs_conv_block --backend cpu --small
hefra profile --trace-only benchmarks/resnet20_stage/run.py --backend cpu --small --blocks 2
hefra profile benchmarks/resnet20_staged --backend cpu --small
```

`profile` 选项放在**目标前**，目标后的参数原样传入。目录自动选择 `run.py`，脚本复用 `hefra` 的扩展发现与构建，可在目标前给 `--dialects`、`--passes`、`--extensions`、`--extra-ext`。不要求为新 Benchmark 或 Example 登记入口。`plain`、`examples/cse_demo` 等仅做 NumPy 模拟或 MLIR Pass 的程序没有 Runtime 调用，不能生成时间线。

```bash
# 使用原程序所需的硬件配置、编译配置、可见 GPU 和 Slurm 分配。以下例子需要两张可用 V100。
hefra profile -o results/b1 benchmarks/bsgs_conv_block --backend cuda --target targets/2x_v100_pcie.toml
hefra profile --mode runtime benchmarks/resnet20_stage --backend cuda --target targets/2x_v100_pcie.toml
hefra profile --segment stage2a benchmarks/resnet20_staged --backend cuda --target targets/2x_v100_pcie.toml

# 任意脚本或外部命令：普通脚本由 hefra 启动；-- 后的程序直接运行，不经过 shell。
hefra profile --invoke 2 path/to/inference.py --model model.hefra
hefra profile --device cuda -- python inference.py
hefra profile --trace-only -- ./my_instrumented_application

# 已导出的完整双卡 B3 包，只需可信的部署包和 Runtime，无需在部署节点编译模型。
hefra profile --events 1048576 -o results/b3 -- python3 -IS tests/test_m2_multigpu_golden.py \
  --verify-exported "$PACK" --case b3-2x_v100_pcie-single --repeat 1
```

- **调用选择**：普通程序默认录第一条已准入 Invoke。`--invoke N` 从 1 开始跨 Session 计数，含预热，并关闭自动分段。B1–B3 公用 Driver 默认只录每个样本各段预热后的那次调用，预热数沿用目标的 `--warmup`。当前 `-IS` 部署验证器在一次预热后录每段第一次常规调用，不录额外重复或 phase probe。多 case 包要指定 `--case` 或 `--invoke`。
- **分段**：B3 的 `stem-stage1a`、`stage1b`、`stage2a`、`stage2b`、`stage3a`、`stage3b`、`head` 各有独立时间线。`--segment NAME` 只改变记录范围，其他段仍执行，段间仍用上段实际输出 refresh。`--segment` 与 `--invoke` 互斥。总览显示的调用序号包含预热；Trace 内的 `invocation` 只计启用了记录路径的调用。总览的 Invoke 合计**不是**端到端推理延迟。
- **模式**：`--mode auto` 默认 CPU 录主机、CUDA 加 CUPTI。`runtime` 仅录主机，不依赖 CUPTI；`full` 要求 CUDA 与 CUPTI，不静默降级。启动器根据 `--backend`、`--plan`、CUDA 参数及部署库等提示选择环境；无法推断时默认 CPU。可用 `--device cpu|cuda` 明确提示，它不替应用选择设备或后端。仅对子进程注入环境，保留工作目录、`CUDA_VISIBLE_DEVICES` 和 `HEFRA_PROFILE`。
- **源码构建**：CPU 使用独立的 `build/profiles/` 缓存，与 VM 和 Host 注册表共享一个 Runtime。CUDA 优先使用受信任的 `--runtime-lib` 或 `HEFRA_RUNTIME_LIB`，否则用 CMake、nvcc 增量构建 `build/profiler/cuda-sm…/` 下的独立库。架构按 `--sm`、目标 TOML、CUDA Driver 可见设备依次选择。自动构建会为子进程补齐已有的 Toolkit 库目录。外部程序须自行链接带插桩的 Runtime 或支持 `HEFRA_RUNTIME_LIB`，启动器不会注入或替换任意进程已链接的库。
- **Wheel**：离线查看无需源码、编译器、Toolkit 或 Trace Processor。普通 Wheel 默认不带 CPU 插桩；可用 `HEFRA_ENABLE_PROFILER=1 uv run --locked python scripts/build_wheel.py --verify` 单独构建带 CPU 采集能力的 Wheel。能力由 `_bundle_manifest.json` 声明。CUDA 采集在安装态须提供匹配的预编译 Runtime 和运行库。普通 Wheel 仍可启动已插桩的外部命令。`hefra profile doctor` 列出环境与可加载库，不执行模型或验证硬件兼容性。

### 查看、复查与分享

```bash
hefra profile list benchmarks/bsgs_conv_block  # 默认输出目录下的历史结果，最新在前
hefra profile view benchmarks/bsgs_conv_block --open  # 从最近一次的原始数据重新生成
hefra profile view results/b3                 # 整个目录（包括 --trace-only 的结果）
hefra profile view model.pftrace -o model.html
```

默认写入当前工作目录下的 `build/profiler/<层>/<目标>/<UTC 时间>/`，独立脚本和外部命令分别归在 `scripts/`、`commands/`。`list` 与按目标执行的 `view` 也从这里查找。清理 `build/` 前请备份需要保留的报告，或用 `-o` 指定其他新目录或空目录，不覆盖旧结果。直接双击 `index.html` 即可，无需再次转换；`--open` 可自动打开。单次报告只需分享该 HTML，多段请同时保留同目录各 `trace-0001.html` 等文件。`trace.pftrace`（多段为 `trace-0001.pftrace` 等）是原始数据，`metadata.json` 记录运行状态，`segments.json` 是可选的采集计划，`summary.json` 含分段纳秒数、拷贝字节、事件数、重叠和完整性。`--trace-only` 仍会逐段解析、校验并生成 JSON，只跳过 HTML。

默认阅读器只接受 Hefra 写出的 Perfetto 子集，纯标准库，不下载工具。可用 `--processor /path/to/trace_processor_shell` 改走官方 SQL 导入路径。应用失败会保留已有 Trace 并传播退出码；缺段、没有实际调用、选错调用、丢事件、未关联设备活动或 CUPTI 失败均不会报成功。转换出错可修正后用 `view` 重试；单段缺失时可独立打开已有 `.pftrace`。Runtime 记录不足用 `--events N` 增大容量；它不改变 CUPTI 缓冲。Trace、HTML 和 JSON 含执行结构、操作名称、时间与字节数，请按诊断数据保管。

## 独立 Runtime：CPU 测试与手工采集

在仓库根目录执行。默认构建不包含 Profiler。下面的 CTest 用模拟设备运行真正的 Submit / Comm / Progress 线程，**没有模拟 GPU 时间**。

```bash
cmake -S runtime -B build/trace -DCMAKE_BUILD_TYPE=Release \
  -DHEFRA_ENABLE_PROFILER=ON -DBUILD_TESTING=ON
cmake --build build/trace -j4
ctest --test-dir build/trace --output-on-failure
# workers.pftrace / failure.pftrace / overflow.pftrace 由 test_profile_* 生成。
# 在 Linux 上也可录一次普通 CPU Session：
HEFRA_TRACE_FILE="$PWD/build/trace/cpu.pftrace" \
  ctest --test-dir build/trace -R '^test_session_cpu$' -V
```

用 `hefra profile view build/trace/workers.pftrace`，或将文件拖入 [Perfetto UI](https://ui.perfetto.dev/)（可[离线部署](https://perfetto.dev/docs/visualization/embedding-the-ui)）。以下是可选的 [Trace Processor](https://perfetto.dev/docs/analysis/trace-processor) 兼容脚本与回归测试，已验证 `trace_processor_shell` v59.1，要求支持 `query --format csv` 和 SQLite JSON 函数。

```bash
export HEFRA_TRACE_PROCESSOR=/absolute/path/to/trace_processor_shell
python3 scripts/profile_report.py build/trace/workers.pftrace \
  --processor "$HEFRA_TRACE_PROCESSOR" -o build/trace/workers.html
# 可选：export HEFRA_TRACE_CHROMIUM=/absolute/path/to/chromium 以测试浏览器交互。
HEFRA_TRACE_TEST_BUILD=build/trace uv run --locked python -m unittest discover -s tests -p 'test_profile*.py'
```

## 选择统计范围

打开报告默认定位到**完整 Invoke**，不是整份 Trace 的跨度。顶部切换阶段，或框选时间线后点「按当前窗口统计」；也可点旁边的铅笔图标「输入区间」，输入相对首条记录的起止纳秒（限定在 Invoke 内，左闭右开）。选定后统计范围固定，定位 Job、放大、平移和「全览」只改视图；再点「完整 Invoke」恢复。灰色区间不计入所选范围。

| 范围 | 计时边界 |
| --- | --- |
| 初始化 | 从 `hefra_session_open` 入口到成功交付 Session 前，包括校验、候选尝试、分配和初始化。仅记录主机时间；「VM 初始化」是成功候选执行 `vm_initialize` 至已有 `drain` 返回的**子区间**。不含应用侧准备、外部加解密或预热。 |
| 完整 Invoke | 与 `hefra_session_inspect_timing()` 的 `end_to_end_ns` 单次增量相同，包含上传、计算、等待、最终下载和收尾，不含 Profiler 启停和导出。 |
| 输入上传 | 连续 `hal.upload` / `hal.upload_rank` 及其间的 `hal.fence_join` 为一批。调用开头的批次从 Invoke 开始，后续批次从该批首个上传调用开始。取所有相关 CPU 拷贝或 CUPTI H2D 的最晚结束；没有设备记录时取对应票据 `Complete`，只表示**主机观察上界**。不使用提交返回或 `Publish`。不含参数传输和 RNS 回写。 |
| 结果下载 | `hal.download_results` 在已有 `await` 和 `drain` 后、`hal.download_like[_rank]` 在等待前驱后开始，起点表示主机已确认结果就绪。包括输出分配、拷贝及等待拷贝完成。一次调用有多次结果下载时取各段并集，不吞掉中间执行。 |
| Execution | 完整 Invoke 减去上述下载区间，与 `execution_ns` 单次增量相同。**等待计算和 Gather 完成仍属于 Execution**，不能减去整个下载 import。 |
| 去上传 / 下载 | Execution 再去掉上传区间，仍可能包含参数读取、传输、调度、等待与收尾，不是纯 Kernel 时间。若其他卡已经开始计算，上传区间中的 Kernel 也被排除，报告另列其并集时长。 |

- 顶部按所选区间并集重算 Kernel、Transfer、重叠、并行度、各卡覆盖和空白等统计。时长按边界裁剪，同一条设备记录跨多段只数一次；字节只计完整落入范围且字节数已知的拷贝，不按时间比例猜测。仅有主机记录时显示 VM、等待、CPU 和读取的时间并集。初始化没有设备采集，**不计作 GPU 空白**。
- 窗口并行度取所选范围与可见窗口的交集；「最长气泡」只在所选范围内查找两端都保留的完整气泡。原始事件、调度依赖和「传输与调度分析 · 全程」保留完整上下文，便于追到范围外的前驱。
- 新 Trace 的 `05 Phases` 轨道包含 `Session open`、`VM initialization`、`Input upload` 和 `Download`。同一 Session 多次采集会引用同一次初始化，**不要重复累加**；初始化与 Invoke 间的空档可能有预热、其他调用和采集准备，不代表空闲。`summary.json` 的 `captures[].phases` 保存每个范围的 `ranges`、`ns`、`source`，下载的 `result_ready_ns` 为各次就绪位置，时间坐标均相对首条记录。`runtime` 表示 Runtime 计时边界，`copy` 表示上传按拷贝完成划界，`completion` 表示用了主机观察上界。自定义范围仅存在于当前 HTML 页面。
- **旧 Trace 仅提供观测范围**（`legacy_copy`）：只扣除可关联到输入或结果调用的实际 CPU / GPU 拷贝并集，不能还原分配、提交、同步等主机开销，不等于 Runtime 的 Execution 或下载计时。缺少证据时相应按钮不可用；不会补造初始化、就绪点或上传完成点。失败、丢记录或设备归因异常时不推导 I/O 阶段。用 `hefra profile view` 即可离线重建，无需重跑模型。

## 操作时间线

离线 HTML 使用 Material 3 Expressive 界面，字体、图标和脚本均内嵌。导航栏可切换「时间线」「设备」「调度分析」「带宽」，也可切换深浅色或查看快捷键。多段报告从 `index.html` 进入任一段后，可在页首返回总览或跳到上一段、下一段。HTML 内部按列存储事件、复用重复字符串，浏览器打开时还原；`.pftrace` 和 `summary.json` 格式不变。

| 操作 | 鼠标 / 触控板 | 键盘 |
| --- | --- | --- |
| 缩放 | 框选；`Ctrl` / `⌘` + 滚轮以指针为中心缩放；双击全览 | `W` / `S` 放大 / 缩小 |
| 横移 | 放大后在时间轴或轨道上 `Shift` + 滚轮、触控板横滑、`Shift` + 拖动，或拖动概览条 | `←` / `→` 或 `A` / `D`，按住 `Shift` 每次移半屏；`Home` / `End` 跳到首尾 |
| 上下翻轨道 | 普通滚轮，独立于时间缩放与横移 | — |
| 给轨道腾出空间 | 折叠指标条或切换「高密行高」 | `M` 收起 / 展开指标条，`V` 切换行高 |
| 定位任务 | 点选事件，按 Flow 跳前驱，点「完整 Job」查看对应任务的记录跨度 | `/` 输入 `Job 3326` 或 `Call 3302` 后回车；纯数字优先找 Job。`Esc` 离开输入框或取消选中 |

- 「调度细节」显示票据、等待和 API。点选 Job 查看 FIFO 排队、等前驱发布、就绪到出队的分解。**橙色箭头**仅标记把队首就绪时间推迟到最后的 Publish；灰色虚线表示更早满足的发布依赖。它们不是端到端关键路径。
- 「传输与调度分析」显示流量、队列水位、VM 调用和参数加载耗时；点击聚合行定位时长最长的一次。选中 `param.load_slot_async` 可同时高亮同一 Call 的读取、Issue 和设备传输，查看各分块大小。`Transfer Submit` 是主机提交，与 `GPU` 下的 `Transfer` 分开。
- 在重叠指标的下拉框切换口径，粉色时间带和「最长重叠」随之更新。全局、同卡、仅跨卡的百分比分母均为**所有设备传输的时间并集**；指定 GPU 时分母仅用该卡传输时间。「读取 ∩ 计算」是 `pread` 与任意设备 Kernel 的交集，分母为读取时间并集。分子和分母都裁剪到顶部所选统计范围，不受单独缩放影响。

### 按方向和传输量查带宽

在 GPU 轨道上悬停或点选一次 Transfer，可看到路径、字节数、设备执行耗时和**该次有效带宽**。点击导航栏「带宽」或顶部拷贝量卡片，按**物理方向 × 单次传输字节数**查看次数、累计传输量、累计与平均耗时、平均带宽。可筛选具体路径（如 `CPU → GPU 0`、`GPU 1 → GPU 0`），点次数展开逐次明细，按耗时从长到短列出；点速率跳回该次拷贝。表格跟随当前统计范围，只有完整落入范围的拷贝参与均值。原有「传输与调度分析 · 全程」另按用途和 P2P 逻辑 Rank 对显示全程平均带宽。

- `H2D` 为 CPU → GPU，`D2H` 为 GPU → CPU，`P2P` 为 GPU 间拷贝，`D2D` 为 GPU 卡内拷贝。按 CUPTI 记录区分，Host Staged 的两个方向分别计入 D2H、H2D，不伪装成直连 P2P。传输量用 KiB / MiB 显示（悬停看精确字节），分组不舍入。
- 单次有效带宽 = 字节数 ÷ 设备耗时（ns），数值单位为十进制 **GB/s**。组平均 = 总字节数 ÷ 各次设备耗时之和；例如两次 100 B 拷贝分别耗时 10 ns、30 ns，平均为 5 GB/s。即使并发也分别计时，不用时间并集作分母，不是链路总吞吐或硬件峰值。
- 只使用 `30 GPU` 的实际 Memcpy，缺字节数、零字节或零耗时不计算带宽。不把异步提交、CUDA API、等待、Kernel 远端读取请求当成传输样本。只有主机记录时无法推算 GPU 带宽。已有 CUPTI Trace 重新执行 `hefra profile view` 即可，无需重跑。
- `summary.json` 的 `captures[].bandwidth_by_size` 保存完整 Invoke 的分组，字段为 `direction`、`size_bytes`、`count`、`total_bytes`、`duration_ns` 和 `avg_gb_s`。多段报告的总览页和 JSON 顶层 `bandwidth_by_size` 按全部样本的字节数和耗时重新合并，不平均各段的速率。

### A 为什么现在才执行？

旧 `.pftrace` 用 `hefra profile view` 重新生成即可，不改采集协议。要看设备启动时间必须有 CUPTI；仅主机记录也能查 Job 的提交依赖。

1. 点 GPU 上的 Kernel / Transfer，或按 `/` 搜索 Job 再点「分析首个设备活动」。一个批次可能发射多次，**以实际选中的活动为准**。点 VM 调用可跳到它发出的 Job。没有指定目标时，「最长发布等待」定位整个 Invoke 中 `wait_publish_ns` 最大的 Worker Job，不一定是启动最迟或对总时长影响最大的 Job。
2. 「展开上游依赖」从当前 Job 逐层列出真实的 `Publish → Take`（Direct 为 `Publish → Submit`）票据，另列推迟到达队首的同 FIFO 前项。后者不一定是数据生产者。相同 Job 只向上展开一次，保留多张票据，长链分批显示。点票据、同流前项、前驱设备活动可跳转，「返回上一步」恢复现场。只有推迟队首就绪的最后发布才标为「最后发布」。**不要沿链相加**，各任务的等待可能同时发生。
3. 看「为什么此时执行」色条。它把本次观测的入队至设备启动（Direct 从提交起，无 Job 从关联的发射起）切成不重叠的区间。先取 FIFO、等发布、就绪待取，再看发射前的宿主工作（可含同批前面各次发射、事件池等待）及 CUDA API；无匹配 API 时退到关联的 Launch / Transfer Submit。设备在调用返回前已启动时截到启动点。悬停色块可看起止时间与纳秒数。
4. 返回后仍未启动？检查同一设备、Context、Stream 上尚未结束的前项。跨流只在 `StreamWaitEvent` 的源 `(queue, epoch)` 匹配真实发布依赖、目标队列匹配且两端都能唯一对应单票据单流 Job 时，才使用前驱最后一条观测活动的结束时间。两种约束重叠只算一次。多票据集合不拿整组最晚结束时间代替某个 rank 的 Event。未覆盖的尾段显示「未解释间隙」。

这是**已观测时间的分段，不是理论最早时刻或可回收的加速量**。不会把 `Publish`、Progress 观察到的 `Complete` 或 `StreamWaitEvent` 的主机调用时长当作 GPU 完成点或硬件等待时长。没有编译期数据 DAG、完整的设备同步事件和硬件计数器，不能从空白推断资源争用、SM 空闲或调度错误。

### 看并行度、查气泡

- 点击导航栏「设备」收起统计卡片与主机轨道。横向缩放或平移会重算「窗口并行度」；均值是按时间加权的活动数量，峰值只计正时长区间。曲线按像素取最大值保留窄峰，悬停显示光标处的实际值。「定位峰值」放大当前窗口达到峰值的最长连续区间。上方统计卡仍按选定的范围计算。
- 「计算卡数」只看有 Kernel 的不同 GPU；「并发 Kernel」按实际 Kernel 条数，不去重同卡；「活跃卡数」还计入 Transfer。「就绪待取队首」只数 `[T_ready, Take)` 内的 Worker 队首，不等于 DAG 中可并行任务数。`≥2 Kernel` 是窗口内至少两个 Kernel 同时执行的时间占比（可跨卡）；「全卡空白」指所有卡都没有记录到 Kernel 或 Transfer 的时间。窗口均限于 Invoke 内，区间左闭右开。
- **点击 GPU 轨道中的空白**，或选卡后点「最长气泡」和右侧的下一处箭头，按所选范围内的完整气泡时长排序定位。气泡是同卡所有流的 Kernel / Transfer 并集的两个相邻区间之间的空白，排除首尾。黄色高亮区间以右侧首次活动为分析对象，色条只分解气泡内的时间；上方 Job 排队数仍是完整 Job。若该 Job 尚未入队，列出其间重叠最多的宿主读取或等待，点击跳到最长重叠实例；时间重合不证明因果。
- 「传输与调度分析」中可看各卡计算覆盖、含首尾的空白、最长气泡，以及计算均衡度（各卡 Kernel 时间并集长度的均值 / 最大值）。`summary.json` 的 `captures[].parallelism` 给出全程指标与 `per_gpu` 分项。缺设备数据或检测到丢记录、归因失败等异常时不推导并行度和气泡。展示时可在单份时间线的文件名后加 `#devices`、`#diagnosis`、`#bandwidth`、`#bubble-longest` 或 `#wait-longest` 直接进入对应视图。

## 独立 Runtime：手工 CUDA 采集

```bash
# 以 CUDA 12.2 / V100 为例，其他硬件请替换 SM。只需调度时去掉 CUPTI 开关。
cmake -S runtime -B build/trace-gpu -DCMAKE_BUILD_TYPE=Release \
  -DHEFRA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DHEFRA_ENABLE_PROFILER=ON -DHEFRA_ENABLE_CUPTI=ON
cmake --build build/trace-gpu --target hefra_runtime -j4

# 指向已经导出的、受信任的 M2 验证包；机器上须能找到匹配的 libcupti.so。
# 先通过 CUDA_VISIBLE_DEVICES 选择可用 GPU。验证器会预热一次。
HEFRA_TRACE_FILE="$PWD/model.pftrace" HEFRA_TRACE_INVOKE=2 HEFRA_TRACE_GPU=1 \
  python3 -IS tests/test_m2_multigpu_golden.py --verify-exported "$PACK" \
    --runtime-lib "$PWD/build/trace-gpu/libhefra_runtime.so" \
    --case m2_compute_u64_2x_p2p --repeat 1
python3 scripts/profile_report.py model.pftrace --processor "$HEFRA_TRACE_PROCESSOR" \
  -o model.html --title 'Hefra · M2 Compute / 2 × V100'
```

| 运行时变量 | 行为 |
| --- | --- |
| `HEFRA_TRACE_FILE` | 未设置或为空时不采集。设置为可写文件路径，父目录须存在；用新路径以免误读旧结果。不同于选择编译配置的 `HEFRA_PROFILE`。 |
| `HEFRA_TRACE_INVOKE` | 从 1 起，默认 1。单次模式每个进程只选择一次已准入的调用，跨 Session 计数，不是按模型或导出函数计数。 |
| `HEFRA_TRACE_SERIES=1` | 显式串行模式，忽略 `HEFRA_TRACE_INVOKE`。只在要录的调用前设置全新 `HEFRA_TRACE_FILE`，预热时移除。驱动必须串行修改环境并保留预占文件直至调用返回。并发采集或复用路径会被拒绝。 |
| `HEFRA_TRACE_EVENTS` | 默认 262144 个 64 B 记录（16 MiB），向上取整到 256 的倍数，上限 8388608。跨线程共享容量，线程各自领块。耗尽后丢记录，不阻塞计算。 |
| `HEFRA_TRACE_GPU=1` | 仅 CUDA Plan 且显式请求时 `dlopen` CUPTI；启动失败退回主机记录，检查 stderr 与 `Invoke.debug.gpu_error`。CPU 构建不需要 CUDA 头文件或库。 |

**边界**：CUPTI Activity 是进程级的。请在独占 CUDA 采集的进程中运行，不与 Nsight、其他 CUPTI 客户端或无关的 CUDA 提交者并用。设备活动只捕获选中调用，不覆盖初始化或外部加解密。Session 打开时只保存四个主机时间戳，选中调用时一并导出；不会为了分段在上传后插入 `drain`。使用与构建时相匹配的 Toolkit；在 CUDA 12.2 和 13.5 上验证过。回调使用 256 × 1 MiB 的有界原始缓冲区；结束后 flush、解码并 `cuptiFinalize`。使用已有 drain，不插入额外 CUDA 同步、计时 Event 或依赖。**当前导出在调用线程内同步完成**，启动和导出在 `invocation_wall_ns` 之外，但在 C API 返回之前。导出期间会分配额外内存；不要按采集缓冲大小估算整个进程的峰值。原型不适合长时间连续录制。

## 如何解释 Trace

- `00 Session`：`Invoke` 的 `debug.status`、`runtime_dropped`、`gpu_dropped`、`gpu_unattributed` 应为零；检查 `gpu_error` 和 `cupti`。有丢失或未归因活动的统计不完整。`reserved_bytes` 是计划保留量，不是实时显存带宽或使用峰值。`rank_N_ordinal` 是进程内设备编号，可能已由 CUDA 重映射。
- `01–06`：VM import 的动态 `call`、函数号和 PC，Host 等待、参数 `pread`、错误及恢复。`Await` 可能嵌套在 `Staging reuse` 中，不能相加。记录的是调用区间，并不证明线程全程休眠或发生磁盘 I/O。
- 启用[并行参数读取](roadmap/v0/04-runtime-spec.md#有界并行参数读取可选)后，`03 Parameter reads` 中 `background=1` 的 `pread` 仍关联发起它的 VM `call`，但可以并行、也可能晚于该 import 返回。加载时间拆分只从 VM 时长扣除同步读取；后台累计为各线程时长之和，读取与计算的重叠按时间并集。`Staging reuse` 是 VM 等待旧 DMA 释放块，`Staging fill` 是提交 Worker 检查新数据已填充（含立即就绪的情形）。三者可能重叠，不能相加估计可节省时间。
- `10–12`：直接提交、每卡 Submit Worker、独立 Comm Worker、CPU 执行。一个 `call` 可生成多个 `job`，批次内用 `site` 区分 HDS 站点。P2P 的集合操作和点对点传输共用一个 Comm FIFO。每个集合调用对应一个 Job、多张 `(queue, epoch)` 票据；独立 `hal.transfer_async` 只在目标通信流上发一张票据，同时保护源读和目的写。
- `20–25`：`Issue → Take → Submit → Publish → Complete → Release`。直接路径不虚构 FIFO。`Publish` 是宿主可见，`Complete` 是 Progress/CPU 观察到完成，`Release` 是释放命令后的退役；尚有 `pins` 时事件不能立即复用。`StreamWaitEvent` 是主机提交调用，不代表 GPU 阻塞时长。Flow 表示因果关联，不等于等待。
- `26 / 30`：执行提交的线程推入 `origin`，通过 CUPTI external ID 和 `correlation` 关联作用域内的 Driver API 及实际并发 Kernel、Memcpy。只显示匹配的活动，不把整个进程的 CUDA 工作算入 Session。主机和 CUPTI 使用同一 `steady_clock` 时基。没有 Memset 专用轨、GPU 硬件计数器、OS 调度信息或逐指令 CKKS 源码映射。
- `40`：主机实际拷贝调用。独立记录 `transport`、`src/dst`、`purpose`、`bytes` 以及可选 `sequence`、`parameter/slot/evk`。Host staging 分开计 D2H 和 H2D；本卡 D2D 不属于 P2P。EVK 只读描述符，不读密钥内容；`Raw` 不推断成明文。`PointToPoint` 的 `transfer_id` 是 HCG1 表下标，不是集合 `sequence`。`01 VM` 显示逻辑端点，`40` 显示各实际拷贝端点；例如 host_staged 的一条边会拆成 `R2 → Host` 和 `Host → R0`。**不要把 40 与 30 相加**。GPU 拷贝量不是总 HBM 或链路流量。
- `50–53`：FIFO 实际深度（不含已取任务）、已发布未完成票据、共享池空闲事件数、按用途累计的提交字节。完整样本可以在 Perfetto 中按时间查询。

**如何核对新计划的 P2P 流量。** `ReduceScatterMod` 通过目标卡上的 Kernel 直接读取远端操作数，不会产生对应的 Memcpy。`25 Launch Comm` 记录每个归约核的 `dst`、`remote_sources` 和 `remote_bytes`（所有远端来源合计）；`26` 和 `30` 可携带同一 `origin` 的注解，不能重复计数。HTML 分开列出 P2P 拷贝和远端读取请求。对成功且完整的 Session P2P 采集，按相同 Invoke 范围核对：

- `summary.json` 的 `p2p_submitted_bytes`（`40` 的 P2P 拷贝）加 `remote_operand_bytes`（`25` 的远端请求）对应 Runtime 的 `collective_p2p_bytes` 增量，不代表 PCIe/NVLink 实测流量。
- `copy_bytes` 只统计 `30 GPU` 上的实际 Memcpy，包含 H2D、D2H、本地 D2D 和 P2P 拷贝，不包含远端读取请求。`Kernel ∩ Transfer` 也只把这些拷贝当作 Transfer；归约核执行中包含访存，不能将 Kernel 时间视为纯算术时间。

无丢失时，`Take` 的 `fifo_ns`、`wait_publish_ns`、`ready_to_take_ns` 分别对应以下三个区间。`T_head=max(Issue, 同一 FIFO 前次 Take)`，`T_ready=max(T_head, 所有依赖的 Publish)`。`Issue → T_head → T_ready → Take` 分解的是任务排队时间；`WaitPublish` 期间 Worker 可能在处理另一条队列。最后一段也不能单独归因于 OS 唤醒。各队列并行，应避免把这些区间相加当作端到端损失。

```sql
-- Perfetto SQL：CUPTI 确认的各用途物理拷贝。另加 src / dst 可得方向矩阵。
SELECT extract_arg(s.arg_set_id, 'debug.transport') AS route,
       extract_arg(s.arg_set_id, 'debug.purpose') AS purpose,
       extract_arg(s.arg_set_id, 'debug.evk') AS evk, count(*) AS copies,
       sum(extract_arg(s.arg_set_id, 'debug.bytes')) / 1048576.0 AS MiB
FROM slice s JOIN track t ON t.id = s.track_id
WHERE t.name GLOB '30 GPU *' AND extract_arg(s.arg_set_id, 'debug.kind') = 'copy'
GROUP BY 1, 2, 3 ORDER BY 5 DESC;
```

## 完整 ResNet-20 的分段实测

双 V100、CUDA 12.2、P2P、`N=32768`，用上面的 B3 导出包命令采集 **HCG1 v1 旧计划**。七次 CUPTI 启停均成功，记录丢失和未关联 GPU 活动均为零。与多项式参考逐段比较，最大绝对误差 `4.223e-9` 以内。以下是这一次采集，不是性能基线：

| Segment | Invoke（ms） | 事件 | GPU Kernel | GPU Transfer | Trace / HTML（MiB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| stem-stage1a | 545.006 | 99,587 | 14,808 | 5,271 | 19.4 / 22.4 |
| stage1b | 835.817 | 139,266 | 21,220 | 8,027 | 27.4 / 31.7 |
| stage2a | 1,594.382 | 233,671 | 34,117 | 11,949 | 45.8 / 53.2 |
| stage2b | 1,757.852 | 315,865 | 49,230 | 16,079 | 62.5 / 72.5 |
| stage3a | 2,496.311 | 306,398 | 43,536 | 13,693 | 59.8 / 69.6 |
| stage3b | 4,077.809 | 518,611 | 81,202 | 24,207 | 102.6 / 119.9 |
| head | 118.500 | 27,264 | 3,684 | 1,149 | 5.2 / 6.0 |

合计 1,640,662 条事件、247,797 次 Kernel、80,375 次 GPU 拷贝。输出事件包括 CUPTI 和派生区间，不能依据它直接推算 Runtime 缓冲需求。报告逐段生成，浏览器只在点开某段时加载其数据；单段仍是整体读入，超大段建议保留原始 Trace 用 SQL 分析。

另一次对照在同一新版 Runtime 上分别采集旧包和重新规划的 HCG1 v2 包。双卡七段的 P2P 计数从 18.500 GiB 降至 12.331 GiB，后者包含 **2.927 GiB 拷贝 + 9.404 GiB 归约核远端读取请求**。所有类型的 GPU Memcpy 从 80,375 次降至 13,215 次。仅换 Runtime 不会重写旧包的通信计划。性能对照方法和其他卡数见[调度交接记录](handoffs/cuda-async-scheduling.md)。

## 双 V100 的一份 B1 样本

B1（BSGS 卷积块，`b1-2x_v100_pcie-single`），CUDA 12.2，Release，预热后录第一次稳态调用。物理卡 1/2 由 UUID 限定，图上是进程内 GPU 0/1。最大绝对误差 `3.709e-9`。Trace Processor v59.1 读回 33142 个区间/瞬时事件、31939 条 Flow、4767 个计数样本，无丢失、未关联活动或导入错误。以下是**该份 Trace** 而非多轮中位数：

- 154.340 ms 内有 492 个任务、592 张票据、4643 次 Kernel（3519 个 HDS 站点调用和 1124 次归约核）与 1515 次拷贝。Kernel 时间并集 22.369 ms，Transfer 时间并集 71.556 ms，交集 5.317 ms（占传输活跃时间的 7.43%）。其中 3.752 ms 至少有一张卡同时计算和传输，另外 1.566 ms 仅在不同卡间重叠（分别四舍五入）。重叠不是节省的时间。
- EVK 上传 315 MiB（Rotation 294、Relin 21），Raw 76.5 MiB，输入 3 MiB，输出 0.5 MiB。P2P 342.5 MiB（AllReduceMod 281、AllGather 56.5、Broadcast 5），本地 D2D 另有 342.5 MiB。每方向、每用途的主机拷贝与设备活动字节一致。
- 两条计算 FIFO 峰值均为 64，VM 因 FIFO 满等待 6 次共 3.792 ms；空闲事件最低 55/64，不能归因于事件池耗尽。110 次 `pread` 累计 97.196 ms，Staging 重用检查只占 0.103 ms。前者可与 GPU 重叠，不是可直接消除的延迟。

独立开销试验：同一 B1 包，四种模式每轮各开新进程，正反交替 6 轮，每进程预热 1 次、稳态 4 次，只比较第 4 次调用（含预热编号）。下表是 6 个样本的中位数。调用方用 Python `perf_counter_ns` 包住单次 C ABI 调用，不含之后的结果校验；24 份密文摘要相同。采样规模较小，不能据此承诺开销上限。

| 模式 | Runtime 计时 (ms) | 调用方含导出 (ms) |
| --- | ---: | ---: |
| 编译裁剪 | 144.559 | 144.579 |
| 编入但未开启 | 145.168 | 145.192 |
| 主机采集 | 145.013 | 205.457 |
| 主机 + CUPTI | 150.966 | 353.082 |

同步解析和写文件仍重。若要在服务里持续使用，应优先把导出移出返回路径，并对内存和丢失策略做长模型压力测试。
