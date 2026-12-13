# 单机 CUDA 异步调度：复测与结果解释

实现契约见 [Stage 2 §3.4](../roadmap/v0/03-lowering-spec.md) 和 [Runtime §1.3、§三](../roadmap/v0/04-runtime-spec.md)。下面区分三个问题：编译器是否允许重叠，通信是否真的异步，最终是否更快。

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
