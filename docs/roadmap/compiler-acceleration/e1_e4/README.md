# E1 / E4：ResNet-20 D3 编译与真卡验收

[机器可读数据](results.json) · [实施前评审](../e1_e4_review/review_e1_e4.md) · [复用契约](../../v0/05-compiler-system-spec.md#33-原生编译器-e1e4-的复用边界)

**只编一次，不开系数缓存；同一个上游需要反复编译时，保留批准的 `.s1`，显式指定私有缓存目录。** 首次写盘有成本，不应把直接使用已编译 `.s1` 的时间算成从源图冷编译的时间。

## 同机结果

`188Server`，Xeon E5-2650 v4，48 个逻辑 CPU，`HEFRA_JOBS=16`、`HEFRA_CPU_SIMD=auto`，Python 3.12.13，nvcc 12.2 + 显式 ptxas 12.9。编译进程不暴露 GPU。使用相同原生 DSO、完整 `N=65536` / 18 个 Bootstrap 的 D3 图，seed 17，225 个已实际生成的 EVK 内容 ID，单卡 SM80、u32、`coeff`、异步、常驻、16 GiB 参数预算。不是历史报告中占位 EVK 的结果。

| 路径 | Stage 1 (s) | SM80 含发布 (s) | 合计 (s) | 对基线 |
|---|---:|---:|---:|---:|
| `e181dfb`（归档提交，代码同 `b728e25`） | 175.003 | 94.734 | 269.736 | — |
| `6d31707` + `ae36f54`，一次性，空静态镜像缓存，不建系数缓存 | 127.912 | 86.689 | **214.601** | −20.4% |
| 同版，空缓存，首次建立系数 Pack 和静态镜像 | 127.912 | 95.991 | **223.903** | −17.0% |

计时为 `full.compile_graph(..., d3=True)` 返回的 `compile_s` 与 `compile_stage2_cuda` 墙钟时间之和。Stage 2 包含独立重开、校验、参数落盘和写包。**不含**构建、额外夹具重载、供钥、导出、传输或推理。表内按未四舍五入的数据求和。两条新冷路径共用同一次 Stage 1；冷数据各取一次，未清 OS 页缓存，部分轮次带函数计时探针，不能把阶段差值认定为某一项优化的净收益。这里不外推 J8 或其他模型的表现。

**固定上游，热轮中位数 56.628 s**（三次新进程分别 56.764 / 56.628 / 55.803 s）。每次使用独立输出目录，完整发布参数库和 SM80 包；没有通过已有参数库走 plan-only。相对旧 SM80 阶段 94.734 s 少 40.2%，相对新一次性 SM80 阶段 86.689 s 少 34.7%。若原来每轮从源图开始，269.736 / 56.628 = 4.76×，其中包含跳过固定的 Stage 1，**不是**对变化模型的加速比。

## 时间花在哪里

- **Stage 1**：保留两次主图 Gate 1A（35.584 s 和 5.002 s），主图 HFA1 请求为一次完整分析、一次 hard-only。试算的数值传播 30.871 s。最终 Gate 重新核对 SSA、输入及绑定，重放 KS 和 C2S，实现等价时才重用不可变数值报告。S2C 只重用改写前快照，策略和检查仍逐站执行。总计省 47.091 s，包含模板复用与其他阶段的波动。`HEFRA_E1_REUSE=0` 可做对照。
- **Stage 2**：大 QP 明文按有界窗口预取并按原序消费，仍核对每份不可变快照。首次填充的 `preencode_coeffs` 为 42.981 s（其中 30 个原生批次共 21.361 s）。7,474 条 i64 编码形成 30 个 Pack，含索引共 3,919,006,848 B。写缓存比一次性路径多花 9.302 s；机械盘上同步发布与下一批编码并行，不能把 `_commit`、`_finish`、`run_batch` 等嵌套或重叠计时相加。
- **热轮**：三轮均未向 native 提交任何系数编码任务。各分段中位数：重开 `.s1` 6.538 s、pin 全载荷验证 4.167 s、QP 4.016 s、系数输入与命中验证 6.295 s、`to_stream` 9.909 s、`finalize_cuda` 4.650 s、静态 CUDA 0.566 s（首次为 8.738 s）。进一步降低热编译耗时应先看 lowering 和校验/搬运，不宜再把 FFT 当成命中路径的热点。
- **换目标**：另测 SM70 plan-only，基线 92.135 s，固定 `.s1` 后 60.724 s。复用了全部系数，未复用 SM80 镜像；SM70 首次独立编译、审计静态镜像用时 7.684 s。该轮与小型 GPU 测试部分重叠，仅作兼容性记录，不能计入主口径。
- **复用范围**：不缓存已经授权的 Plan，也不复用 EVK、目标布局或终态参数分配。静态 CUBIN 热查仍须有 SDK、编译工具、预处理与审计。系数缓存是可信本机的数据，摘要只检查完整性，不能用自洽的外部缓存授权编译。清理时先停止读写者。

## 产物与真卡

- 比较基准与新产物的每个文件及其内容：`.s1` 69 个文件、7,557,556,317 B；CUDA 参数库 53 个文件、6,712,648,405 B；SM80 `.hefra` 8,280,874 B；SM70 `.hefra` 8,286,634 B。每个目标只与自身的基准比较。根摘要为 `e50e3d22e7c40410421176ef671639969b0057df016df7f2027b258e9e89e5e0`；数值结论仍是 `Unknown`。
- `A800_XN` 的 `dzagexclu12/gpu9` 经 Slurm 只分配 **1 张 A800**；`188Server` 仅用健康的物理 **V100 2**，按完整 UUID 绑定单卡，前后核对未纠正 ECC，未使用物理卡 0。两端从同一源码构建 CUDA Runtime。A800 端用原有 RHEL 7 兼容声明和 ELF 常量编译；合成测试数据无损重建后核对全部 277 个挂载。两端均使用与最终发布逐字节相同的整网包及参数。
- **限制：A800 默认 CUDA Graph 模式未通过**。调用时 `cuStreamGetCtx(stream, &owner)` 返回 `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED (900)`。未修改 Runtime，改以 `HEFRA_CUDA_GRAPH=off` 验证编译产物。两卡各执行一次预热和两次重复，逐次及跨卡的完整 1,048,576 B 密文均一致，关闭后无存活分配或隔离资源。客户端独立解密，对多项式参考的最大复数误差 `1.635e-6`，尾部 `9.032e-8`；实际/多项式/ReLU 的 top-1 分别为 `4/4/2`。这是一个合成样本的正确性检查，不是 CPU Golden 对拍、Graph 性能验收或分类准确率测评。

本地 22 个相关测试模块：438 passed、9 skipped、189 subtests passed，6 条既有数值告警。另在 188Server 的 CUDA 12.2 环境跑通 Q43 真实 QP、SM70/80 离线编译和真实 nvcc 缓存测试（6 passed），以及单 V100 的 6 个 `test_gpu_oracle` 用例，覆盖本地因架构或真卡环境跳过的路径。无需修改部署 ABI 或 Runtime 源码。

`results.json` 中的 `comparison` 对各子树按相对路径排序，`inventory_sha256` 是按顺序拼接每个 `路径 + NUL + 文件内容` 的校验摘要，单文件使用路径 `.`。这是测试清单，不是 Stage 1 批准摘要或包的 SHA-256。`timings` 中 `n/s/first/last` 表示调用次数、累计墙钟秒数、首次和末次耗时；`rss_kib` 为各独立进程的峰值，包含夹具逻辑。

## 复测

按[整网说明](../../../../benchmarks/resnet20_native/README.md)准备工具链和目标。以下命令在独立目录按步启动新进程，`$work` 和 `$cache` 应为本机私有目录。若只测一次，把 `--cache-dir` 去掉；要测冷静态镜像需另设空 `XDG_CACHE_HOME`。不要把常规 `compile_stage1(cache_dir=...)` 的晚命中当作这里的直接交接。

```bash
export HEFRA_JOBS=16 HEFRA_CPU_SIMD=auto CUDA_VISIBLE_DEVICES=''
full() { uv run --locked python -m benchmarks.resnet20_native.run_full "$@"; }
full stage1 "$work" --d3
full prepare "$work" --workers 8 --samples 1 --seed 17
full cuda "$work" --sm 80 --seed 17 --cache-dir "$cache"

# APPROVED_ROOT 来自独立保存、按上游输入与策略批准的 Stage 1 发布记录。
# 每次另建目录，防止命中已有参数库、只计 plan-only；同文件系统上可硬链接只读输入。
for i in 1 2 3; do
    dst="$work/hot$i"
    mkdir -p "$dst/seed17"
    cp -al "$work/model.s1" "$dst/model.s1"
    cp "$work/stage1.json" "$dst/"
    cp "$work/seed17/prepare.json" "$dst/seed17/"
    full cuda "$dst" --sm 80 --seed 17 --cache-dir "$cache" --stage1-sha256 "$APPROVED_ROOT"
    cmp "$work/seed17/sm80.hefra" "$dst/seed17/sm80.hefra"
    diff -qr "$work/seed17/cuda-params" "$dst/seed17/cuda-params"
done
full cuda "$dst" --sm 70 --seed 17 --plan-only --cache-dir "$cache" --stage1-sha256 "$APPROVED_ROOT"
```
